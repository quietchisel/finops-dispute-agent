"""Anti-split-brain fenced PostgreSQL checkpointer for LangGraph (ADR-0001).

Wraps ``langgraph-checkpoint-postgres`` via single-connection transactional
delegation so every checkpoint write (``aput`` and ``aput_writes``) atomically
verifies ``(job_id, fencing_epoch)`` against ``audit.agent_jobs`` with a
``FOR SHARE`` row lock before persisting into ``langgraph.*``.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    DeltaChannelHistory,
)
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.postgres.base import BasePostgresSaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from psycopg import AsyncConnection
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool

from finops_agent.worker.queue import FencingError

# Leading double underscores ensure LangGraph's `get_checkpoint_metadata` skips
# these keys instead of leaking operational fencing metadata into `checkpoints.metadata`.
FENCING_JOB_ID_KEY = "__finops_job_id"
FENCING_EPOCH_KEY = "__finops_fencing_epoch"

_FORBIDDEN_SETUP_ERROR = (
    "Runtime schema setup is forbidden; run offline SQL migrations via finops_agent.db.migrate."
)

_SET_LANGGRAPH_SEARCH_PATH_SQL = "SET LOCAL search_path TO langgraph"
_PG_BIGINT_MAX = (1 << 63) - 1

_VERIFY_FENCING_SQL = """
SELECT 1
FROM audit.agent_jobs
WHERE job_id = %s
  AND fencing_epoch = %s
  AND ('conv:' || account_id::text || ':' || conversation_id::text) = %s
  AND status = 'running'
  AND lease_until >= NOW()
FOR SHARE
"""


@dataclass(frozen=True, slots=True)
class FencingContext:
    """Validated worker lease fencing credentials bound to a graph execution."""

    job_id: uuid.UUID
    fencing_epoch: int
    thread_id: str = ""

    def to_configurable(self) -> dict[str, Any]:
        """Build configurable entries carrying this fencing context."""
        return {
            FENCING_JOB_ID_KEY: str(self.job_id),
            FENCING_EPOCH_KEY: self.fencing_epoch,
        }


def extract_fencing_context(config: RunnableConfig | Mapping[str, Any] | None) -> FencingContext:
    """Strictly extract and validate fencing credentials and ``thread_id`` from ``config``.

    Fails closed by raising :class:`FencingError` whenever ``config``,
    ``configurable``, ``thread_id``, or either fencing key is missing or malformed.
    """
    if not isinstance(config, Mapping):
        raise FencingError("Missing config mapping with worker fencing credentials.")

    raw_configurable = config.get("configurable")
    if not isinstance(raw_configurable, Mapping):
        raise FencingError("Missing configurable mapping with worker fencing credentials.")

    configurable = cast(Mapping[str, Any], raw_configurable)
    thread_id = _parse_thread_id(configurable.get("thread_id"))
    raw_job_id = configurable.get(FENCING_JOB_ID_KEY)
    raw_epoch = configurable.get(FENCING_EPOCH_KEY)

    job_id = _parse_job_id(raw_job_id)
    fencing_epoch = _parse_fencing_epoch(raw_epoch)
    return FencingContext(
        job_id=job_id,
        fencing_epoch=fencing_epoch,
        thread_id=thread_id,
    )


def _parse_thread_id(raw_thread_id: Any) -> str:
    if isinstance(raw_thread_id, str) and raw_thread_id.strip():
        return raw_thread_id
    raise FencingError("Missing or invalid thread_id in configurable.")


def _parse_job_id(raw_job_id: Any) -> uuid.UUID:
    if isinstance(raw_job_id, uuid.UUID):
        return raw_job_id
    if isinstance(raw_job_id, str):
        cleaned = raw_job_id.strip()
        if cleaned:
            try:
                return uuid.UUID(cleaned)
            except ValueError as exc:
                raise FencingError(f"Invalid {FENCING_JOB_ID_KEY}: expected UUID string.") from exc
    raise FencingError(f"Missing or invalid {FENCING_JOB_ID_KEY} in configurable.")


def _parse_fencing_epoch(raw_epoch: Any) -> int:
    # Reject booleans explicitly because `isinstance(True, int)` is True in Python.
    if (
        isinstance(raw_epoch, bool)
        or not isinstance(raw_epoch, int)
        or raw_epoch < 0
        or raw_epoch > _PG_BIGINT_MAX
    ):
        raise FencingError(
            f"Missing or invalid {FENCING_EPOCH_KEY}: expected 64-bit non-negative integer."
        )
    return raw_epoch


class FencedAsyncPostgresSaver(BasePostgresSaver):
    """Async PostgreSQL checkpointer with same-transaction ``FOR SHARE`` lease fencing.

    Inherits :class:`BasePostgresSaver` so LangGraph recognizes it as a valid
    checkpointer, preserves string channel version generation
    (``get_next_version``), supports ``with_allowlist()`` shallow-copy serde
    propagation, and can be instantiated outside an active event loop.
    """

    def __init__(
        self,
        pool: AsyncConnectionPool[Any],
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self._pool = pool

    def setup(self) -> None:
        """Forbid runtime DDL creation; schemas must be applied via offline migrations."""
        raise RuntimeError(_FORBIDDEN_SETUP_ERROR)

    async def asetup(self) -> None:
        """Forbid async runtime DDL creation; schemas must be applied via offline migrations."""
        raise RuntimeError(_FORBIDDEN_SETUP_ERROR)

    def _bind_tx_saver(self, conn: AsyncConnection[Any]) -> AsyncPostgresSaver:
        """Construct a lightweight per-transaction delegate sharing ``conn`` and ``self.serde``."""
        return AsyncPostgresSaver(cast(AsyncConnection[DictRow], conn), serde=self.serde)

    async def _prepare_fenced_transaction(
        self,
        conn: AsyncConnection[Any],
        fencing: FencingContext,
    ) -> None:
        async with conn.cursor() as cur:
            await cur.execute(_SET_LANGGRAPH_SEARCH_PATH_SQL)
            await cur.execute(
                _VERIFY_FENCING_SQL,
                (fencing.job_id, fencing.fencing_epoch, fencing.thread_id),
            )
            if await cur.fetchone() is None:
                raise FencingError(
                    "Checkpoint write fenced out: active lease not held for "
                    f"job_id={fencing.job_id} fencing_epoch={fencing.fencing_epoch} "
                    f"thread_id={fencing.thread_id}."
                )

    async def _set_langgraph_search_path(self, conn: AsyncConnection[Any]) -> None:
        async with conn.cursor() as cur:
            await cur.execute(_SET_LANGGRAPH_SEARCH_PATH_SQL)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Atomically verify the active job lease and persist a checkpoint."""
        fencing = extract_fencing_context(config)
        async with self._pool.connection() as conn, conn.transaction():
            await self._prepare_fenced_transaction(conn, fencing)
            tx_saver = self._bind_tx_saver(conn)
            next_config = await tx_saver.aput(config, checkpoint, metadata, new_versions)
        raw_next_configurable = next_config.get("configurable")
        merged_configurable: dict[str, Any] = (
            dict(raw_next_configurable) if raw_next_configurable is not None else {}
        )
        merged_configurable.update(fencing.to_configurable())
        merged_config = cast(RunnableConfig, dict(next_config))
        merged_config["configurable"] = merged_configurable
        return merged_config

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Atomically verify the active job lease and persist intermediate writes."""
        fencing = extract_fencing_context(config)
        async with self._pool.connection() as conn, conn.transaction():
            await self._prepare_fenced_transaction(conn, fencing)
            tx_saver = self._bind_tx_saver(conn)
            await tx_saver.aput_writes(config, writes, task_id, task_path=task_path)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Fetch a checkpoint tuple inside a transaction scoped to ``langgraph``."""
        async with self._pool.connection() as conn, conn.transaction():
            await self._set_langgraph_search_path(conn)
            tx_saver = self._bind_tx_saver(conn)
            return await tx_saver.aget_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List matching checkpoint tuples without holding a connection across yields."""
        async with self._pool.connection() as conn, conn.transaction():
            await self._set_langgraph_search_path(conn)
            tx_saver = self._bind_tx_saver(conn)
            items = [
                item
                async for item in tx_saver.alist(
                    config,
                    filter=filter,
                    before=before,
                    limit=limit,
                )
            ]
        for item in items:
            yield item

    @staticmethod
    async def adelete_thread_in_conn(conn: AsyncConnection[Any], thread_id: str) -> None:
        """Delete all checkpoint rows for ``thread_id`` directly on the caller's transaction."""
        async with conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM langgraph.checkpoint_writes WHERE thread_id = %s",
                (thread_id,),
            )
            await cur.execute(
                "DELETE FROM langgraph.checkpoint_blobs WHERE thread_id = %s",
                (thread_id,),
            )
            await cur.execute(
                "DELETE FROM langgraph.checkpoints WHERE thread_id = %s",
                (thread_id,),
            )

    async def adelete_thread(self, thread_id: str) -> None:
        """Physically delete all checkpoint rows for ``thread_id`` in one transaction."""
        async with self._pool.connection() as conn, conn.transaction():
            await self._set_langgraph_search_path(conn)
            tx_saver = self._bind_tx_saver(conn)
            await tx_saver.adelete_thread(thread_id)

    async def aget_delta_channel_history(
        self,
        *,
        config: RunnableConfig,
        channels: Sequence[str],
    ) -> Mapping[str, DeltaChannelHistory]:
        """Read delta channel history inside a transaction scoped to ``langgraph``."""
        async with self._pool.connection() as conn, conn.transaction():
            await self._set_langgraph_search_path(conn)
            tx_saver = self._bind_tx_saver(conn)
            return await tx_saver.aget_delta_channel_history(
                config=config,
                channels=channels,
            )


__all__ = [
    "FENCING_EPOCH_KEY",
    "FENCING_JOB_ID_KEY",
    "FencedAsyncPostgresSaver",
    "FencingContext",
    "extract_fencing_context",
]
