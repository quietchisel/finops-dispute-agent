"""Edge-case PG16 integration tests for migration 0004 and FencedAsyncPostgresSaver."""

from __future__ import annotations

import uuid
from typing import Any, cast

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, empty_checkpoint
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.db import (
    FENCING_EPOCH_KEY,
    FENCING_JOB_ID_KEY,
    FencedAsyncPostgresSaver,
    FencingContext,
    extract_fencing_context,
)
from finops_agent.db.migrate import resolve_migrations_dir
from finops_agent.worker import FencingError, PGJobQueue


class _IntegrationEnv(BaseSettings):
    """Test-only settings loader reading CI env vars or local .env."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
    )

    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    agent_db: str = Field(default="finops_agent", alias="POSTGRES_DB")
    superuser: str = Field(default="postgres", alias="POSTGRES_SUPERUSER")
    superuser_password: SecretStr = Field(
        default=SecretStr(""), alias="POSTGRES_SUPERUSER_PASSWORD"
    )
    agent_user: str = Field(default="agent_app", alias="POSTGRES_USER")
    agent_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")


def _load_dsns() -> tuple[str, str]:
    env = _IntegrationEnv()

    def _dsn(user: str, password: str) -> str:
        return make_conninfo(
            host=env.postgres_host,
            port=env.postgres_port,
            dbname=env.agent_db,
            user=user,
            password=password,
            connect_timeout=5,
        )

    return (
        _dsn(env.superuser, env.superuser_password.get_secret_value()),
        _dsn(env.agent_user, env.agent_password.get_secret_value()),
    )


def _unique_ids() -> tuple[int, int]:
    raw = uuid.uuid4().int
    return (int(raw % 500_000) + 30_000, int((raw >> 24) % 900_000_000) + 2_000_000)


def _fenced_cfg(
    thread_id: str,
    job_id: uuid.UUID,
    epoch: int,
    *,
    checkpoint_id: str | None = None,
) -> RunnableConfig:
    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "checkpoint_ns": "",
        **FencingContext(job_id, epoch).to_configurable(),
    }
    if checkpoint_id is not None:
        configurable["checkpoint_id"] = checkpoint_id
    return {"configurable": configurable}


def _sample_checkpoint(
    *, step_value: int, payload: dict[str, Any]
) -> tuple[Checkpoint, CheckpointMetadata, dict[str, str | int | float]]:
    checkpoint = empty_checkpoint()
    checkpoint["v"] = 4
    checkpoint["channel_values"] = {"step_value": step_value, "complex_payload": payload}
    checkpoint["channel_versions"] = {
        "step_value": f"{step_value:032}.0000000000000001",
        "complex_payload": f"{step_value:032}.0000000000000002",
    }
    metadata: CheckpointMetadata = {"source": "loop", "step": step_value}
    return checkpoint, metadata, dict(checkpoint["channel_versions"])


async def _insert_chatwoot_job(
    dsn: str, *, delivery_id: str, account_id: int, conversation_id: int, message_id: int
) -> uuid.UUID:
    async with (
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO audit.agent_jobs (
                delivery_id, account_id, conversation_id, message_id,
                event_type, status, payload_sha256, redacted_payload
            )
            VALUES (%s, %s, %s, %s, 'message_created', 'queued', %s, '{}'::jsonb)
            RETURNING job_id
            """,
            (delivery_id, account_id, conversation_id, message_id, "e" * 64),
        )
        row = await cur.fetchone()
        assert row is not None
        return row[0] if isinstance(row[0], uuid.UUID) else uuid.UUID(str(row[0]))


async def _cleanup_db(admin_dsn: str, *, delivery_ids: list[str], thread_ids: list[str]) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            if thread_ids:
                q = sql.SQL("DELETE FROM langgraph.{} WHERE thread_id = ANY(%s)").format(
                    sql.Identifier(table)
                )
                await cur.execute(q, (thread_ids,))
        if delivery_ids:
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE job_id IN "
                "(SELECT job_id FROM audit.agent_jobs WHERE delivery_id = ANY(%s))",
                (delivery_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE delivery_id = ANY(%s)", (delivery_ids,)
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_0004_raw_sql_replay_idempotent_and_checkpoint_migrations_denied_to_agent_app() -> (
    None
):
    admin_dsn, agent_dsn = _load_dsns()
    sql_path = resolve_migrations_dir() / "0004_langgraph_checkpoints_and_job_priority.sql"
    raw_sql = sql_path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")

    # Direct raw SQL replay on an already-migrated database must succeed cleanly.
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=False) as admin_conn,
        admin_conn.transaction(),
        admin_conn.cursor() as cur,
    ):
        await cur.execute(raw_sql)
        await cur.execute("SELECT v FROM langgraph.checkpoint_migrations ORDER BY v")
        assert [int(r[0]) for r in await cur.fetchall()] == list(range(10))

    # agent_app must be denied SELECT, INSERT, UPDATE, and DELETE on checkpoint_migrations.
    async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn:
        for statement in (
            "SELECT v FROM langgraph.checkpoint_migrations LIMIT 1",
            "INSERT INTO langgraph.checkpoint_migrations (v) VALUES (999)",
            "UPDATE langgraph.checkpoint_migrations SET v = 999 WHERE v = 0",
            "DELETE FROM langgraph.checkpoint_migrations WHERE v = 0",
        ):
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with agent_conn.cursor() as cur:
                    await cur.execute(statement)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_rejects_thread_mismatch_malformed_configs_and_sync_calls() -> (
    None
):
    admin_dsn, agent_dsn = _load_dsns()
    account_id, conv_a = _unique_ids()
    conv_b = conv_a + 1
    delivery_id = f"thread-bind-{uuid.uuid4()}"
    thread_a = f"conv:{account_id}:{conv_a}"
    thread_b = f"conv:{account_id}:{conv_b}"
    thread_other_acct = f"conv:{account_id + 1}:{conv_a}"

    # Unit-level extract_fencing_context checks: None, non-mapping, missing thread_id, BIGINT overflow.
    valid_uuid = str(uuid.uuid4())
    for invalid_cfg in (
        None,
        cast(Any, "not-a-mapping"),
        {"configurable": None},
        {"configurable": {FENCING_JOB_ID_KEY: valid_uuid, FENCING_EPOCH_KEY: 1}},
        {
            "configurable": {
                "thread_id": "   ",
                FENCING_JOB_ID_KEY: valid_uuid,
                FENCING_EPOCH_KEY: 1,
            }
        },
        {"configurable": {"thread_id": 123, FENCING_JOB_ID_KEY: valid_uuid, FENCING_EPOCH_KEY: 1}},
        {
            "configurable": {
                "thread_id": thread_a,
                FENCING_JOB_ID_KEY: valid_uuid,
                FENCING_EPOCH_KEY: 1 << 63,
            }
        },
    ):
        with pytest.raises(FencingError):
            extract_fencing_context(invalid_cfg)

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_a,
            message_id=401,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=2, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            saver = FencedAsyncPostgresSaver(pool)
            job = await queue.claim_next_job("worker-bind", lease_seconds=60)
            assert job is not None

            cp, meta, vers = _sample_checkpoint(step_value=1, payload={"scope": "check"})

            # Sync methods must fail closed with NotImplementedError.
            with pytest.raises(NotImplementedError):
                saver.get_tuple({"configurable": {"thread_id": thread_a}})
            with pytest.raises(NotImplementedError):
                saver.put(_fenced_cfg(thread_a, job.job_id, job.fencing_epoch), cp, meta, vers)

            # None config and BIGINT-overflow epoch fail closed before hitting PostgreSQL.
            with pytest.raises(FencingError):
                await saver.aput(cast(Any, None), cp, meta, vers)
            with pytest.raises(FencingError):
                await saver.aput(
                    _fenced_cfg(thread_a, job.job_id, 1 << 63),
                    cp,
                    meta,
                    vers,
                )

            # Lease belonging to thread_a cannot write checkpoints or writes for thread_b / other acct.
            for bad_thread in (thread_b, thread_other_acct, "arbitrary-non-conv-thread"):
                with pytest.raises(FencingError):
                    await saver.aput(
                        _fenced_cfg(bad_thread, job.job_id, job.fencing_epoch), cp, meta, vers
                    )
                with pytest.raises(FencingError):
                    await saver.aput_writes(
                        _fenced_cfg(
                            bad_thread,
                            job.job_id,
                            job.fencing_epoch,
                            checkpoint_id=cp["id"],
                        ),
                        [("ch", "val")],
                        task_id="task-mismatch",
                    )

            assert await saver.aget_tuple({"configurable": {"thread_id": thread_b}}) is None
            assert (
                await saver.aget_tuple({"configurable": {"thread_id": thread_other_acct}}) is None
            )
    finally:
        await _cleanup_db(
            admin_dsn,
            delivery_ids=[delivery_id],
            thread_ids=[thread_a, thread_b, thread_other_acct],
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_chaining_allowlist_delta_history_and_pipeline_recovery() -> None:
    admin_dsn, agent_dsn = _load_dsns()
    account_id, conv_id = _unique_ids()
    delivery_id = f"edges-chain-{uuid.uuid4()}"
    thread_id = f"conv:{account_id}:{conv_id}"

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=402,
        )

        # Single-connection pool guarantees pipeline error recovery reuses the exact same socket.
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=1, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            saver = FencedAsyncPostgresSaver(pool)
            job = await queue.claim_next_job("worker-edges", lease_seconds=60)
            assert job is not None

            # 1. Chained aput(): next_config preserves __finops_* keys without leaking to metadata.
            cp1, meta1, vers1 = _sample_checkpoint(step_value=1, payload={"stage": "first"})
            cfg1 = _fenced_cfg(thread_id, job.job_id, job.fencing_epoch)
            next_cfg1 = await saver.aput(cfg1, cp1, meta1, vers1)

            next_configurable = next_cfg1.get("configurable", {})
            assert next_configurable.get(FENCING_JOB_ID_KEY) == str(job.job_id)
            assert next_configurable.get(FENCING_EPOCH_KEY) == job.fencing_epoch
            assert next_configurable.get("checkpoint_id") == cp1["id"]

            cp2, meta2, vers2 = _sample_checkpoint(step_value=2, payload={"stage": "second"})
            next_cfg2 = await saver.aput(next_cfg1, cp2, meta2, vers2)
            assert next_cfg2.get("configurable", {}).get("checkpoint_id") == cp2["id"]
            assert next_cfg2.get("configurable", {}).get(FENCING_EPOCH_KEY) == job.fencing_epoch

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT metadata FROM langgraph.checkpoints WHERE thread_id = %s",
                    (thread_id,),
                )
                rows = await cur.fetchall()
                assert len(rows) == 2
                for (raw_meta,) in rows:
                    meta_dict = cast(dict[str, Any], raw_meta)
                    assert FENCING_JOB_ID_KEY not in meta_dict
                    assert FENCING_EPOCH_KEY not in meta_dict

            # 2. with_allowlist() shallow clone preserves fencing enforcement.
            cloned = cast(
                FencedAsyncPostgresSaver,
                saver.with_allowlist([("finops_agent.tests", "AllowedType")]),
            )
            assert isinstance(cloned, FencedAsyncPostgresSaver)
            cp3, meta3, vers3 = _sample_checkpoint(step_value=3, payload={"stage": "cloned"})
            with pytest.raises(FencingError):
                await cloned.aput(
                    _fenced_cfg(thread_id, job.job_id, job.fencing_epoch + 99),
                    cp3,
                    meta3,
                    vers3,
                )
            next_cfg3 = await cloned.aput(next_cfg2, cp3, meta3, vers3)
            assert next_cfg3.get("configurable", {}).get("checkpoint_id") == cp3["id"]

            # 3. aget_delta_channel_history() executes cleanly under scoped langgraph search_path.
            delta_empty = await saver.aget_delta_channel_history(
                config={"configurable": {"thread_id": thread_id}},
                channels=[],
            )
            assert delta_empty == {}
            delta_hist = await saver.aget_delta_channel_history(
                config={"configurable": {"thread_id": thread_id}},
                channels=["step_value"],
            )
            assert "step_value" in delta_hist
            assert delta_hist["step_value"].get("writes") == []

            # 4. Pipeline SQL exception rolls back cleanly and single pooled connection stays usable.
            cp_bad, meta_bad, vers_bad = _sample_checkpoint(step_value=4, payload={"bad": True})
            bad_ns_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": None,
                    **FencingContext(job.job_id, job.fencing_epoch).to_configurable(),
                }
            }
            with pytest.raises(psycopg.errors.NotNullViolation):
                await saver.aput(bad_ns_cfg, cp_bad, meta_bad, vers_bad)

            # Reuse the exact same single pooled connection for a subsequent valid write & read.
            cp5, meta5, vers5 = _sample_checkpoint(step_value=5, payload={"recovered": True})
            next_cfg5 = await saver.aput(next_cfg3, cp5, meta5, vers5)
            assert next_cfg5.get("configurable", {}).get("checkpoint_id") == cp5["id"]
            latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert latest is not None and latest.checkpoint["id"] == cp5["id"]
            assert latest.checkpoint["channel_values"]["complex_payload"] == {"recovered": True}
    finally:
        await _cleanup_db(admin_dsn, delivery_ids=[delivery_id], thread_ids=[thread_id])
