"""Live PG16 integration tests for migration 0004 and FencedAsyncPostgresSaver."""

from __future__ import annotations

import asyncio
import operator
import uuid
from typing import Annotated, Any, Literal, Protocol, TypedDict, cast

import psycopg
import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, empty_checkpoint
from langgraph.graph import END, START, StateGraph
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
)
from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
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
    mcp_core_user: str = Field(default="mcp_core_app", alias="MCP_CORE_DB_USER")
    mcp_core_password: SecretStr = Field(default=SecretStr(""), alias="MCP_CORE_DB_PASSWORD")


def _load_dsns() -> tuple[_IntegrationEnv, str, str, str]:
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
        env,
        _dsn(env.superuser, env.superuser_password.get_secret_value()),
        _dsn(env.agent_user, env.agent_password.get_secret_value()),
        _dsn(env.mcp_core_user, env.mcp_core_password.get_secret_value()),
    )


def _unique_ids() -> tuple[int, int]:
    raw = uuid.uuid4().int
    return (int(raw % 500_000) + 10_000, int((raw >> 24) % 900_000_000) + 1_000_000)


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
            (delivery_id, account_id, conversation_id, message_id, "a" * 64),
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


class _MiniGraphState(TypedDict):
    count: int
    events: Annotated[list[dict[str, Any]], operator.add]


class _CompiledMiniGraph(Protocol):
    async def ainvoke(
        self,
        input: _MiniGraphState,
        config: RunnableConfig | None = None,
        *,
        durability: Literal["sync", "async", "exit"] | None = None,
    ) -> _MiniGraphState: ...


def _compile_mini_graph(
    nodes: list[tuple[str, Any]],
    edges: list[tuple[Any, Any]],
    checkpointer: FencedAsyncPostgresSaver,
) -> _CompiledMiniGraph:
    builder = cast(Any, StateGraph(_MiniGraphState))
    for name, fn in nodes:
        builder.add_node(name, fn)
    for src, dst in edges:
        builder.add_edge(src, dst)
    return cast(_CompiledMiniGraph, builder.compile(checkpointer=checkpointer))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_0004_migration_idempotency_langgraph_tables_and_privilege_matrix() -> None:
    env, admin_dsn, agent_dsn, mcp_dsn = _load_dsns()
    migrations_dir = resolve_migrations_dir()

    first = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)
    second = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)
    assert "0004_langgraph_checkpoints_and_job_priority" in (first.applied + first.skipped)
    assert second.applied == ()
    assert "0004_langgraph_checkpoints_and_job_priority" in second.skipped

    probe_thread = f"priv-probe-{uuid.uuid4()}"
    try:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute("SELECT v FROM langgraph.checkpoint_migrations ORDER BY v")
            assert [int(row[0]) for row in await cur.fetchall()] == list(range(10))

            await cur.execute(
                "SELECT tablename, tableowner FROM pg_tables "
                "WHERE schemaname = 'langgraph' ORDER BY tablename"
            )
            assert dict(await cur.fetchall()) == {
                "checkpoint_blobs": env.superuser,
                "checkpoint_migrations": env.superuser,
                "checkpoint_writes": env.superuser,
                "checkpoints": env.superuser,
            }

            await cur.execute(
                "SELECT column_name, is_nullable, column_default FROM information_schema.columns "
                "WHERE table_schema = 'langgraph' AND ("
                "(table_name = 'checkpoint_writes' AND column_name = 'task_path') OR "
                "(table_name = 'checkpoint_blobs' AND column_name = 'blob'))"
            )
            col_info = {str(r[0]): (str(r[1]), r[2]) for r in await cur.fetchall()}
            assert col_info["blob"][0] == "YES"
            assert col_info["task_path"][0] == "NO" and "''" in str(col_info["task_path"][1])

            await cur.execute(
                "SELECT indexname FROM pg_indexes WHERE schemaname = 'langgraph' AND indexname IN "
                "('checkpoints_thread_id_idx', 'checkpoint_blobs_thread_id_idx', "
                "'checkpoint_writes_thread_id_idx') ORDER BY indexname"
            )
            assert [str(r[0]) for r in await cur.fetchall()] == [
                "checkpoint_blobs_thread_id_idx",
                "checkpoint_writes_thread_id_idx",
                "checkpoints_thread_id_idx",
            ]

        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn:
            async with agent_conn.cursor() as cur:
                await cur.execute(
                    "INSERT INTO langgraph.checkpoints "
                    "(thread_id, checkpoint_ns, checkpoint_id, checkpoint, metadata) "
                    "VALUES (%s, '', 'cp-1', '{}'::jsonb, '{}'::jsonb)",
                    (probe_thread,),
                )
                await cur.execute(
                    "SELECT checkpoint_id FROM langgraph.checkpoints WHERE thread_id = %s",
                    (probe_thread,),
                )
                assert await cur.fetchone() == ("cp-1",)
                await cur.execute(
                    "UPDATE langgraph.checkpoints SET metadata = '{\"ok\": true}'::jsonb "
                    "WHERE thread_id = %s AND checkpoint_id = 'cp-1'",
                    (probe_thread,),
                )
                await cur.execute(
                    "DELETE FROM langgraph.checkpoints WHERE thread_id = %s", (probe_thread,)
                )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with agent_conn.cursor() as cur:
                    await cur.execute("CREATE TABLE langgraph.forbidden_ddl (id INT)")
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with agent_conn.cursor() as cur:
                    await cur.execute("TRUNCATE TABLE langgraph.checkpoints")

        async with await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as mcp_conn:
            for table in (
                "checkpoints",
                "checkpoint_blobs",
                "checkpoint_writes",
                "checkpoint_migrations",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    async with mcp_conn.cursor() as cur:
                        q = sql.SQL("SELECT 1 FROM langgraph.{} LIMIT 1").format(
                            sql.Identifier(table)
                        )
                        await cur.execute(q)
    finally:
        await _cleanup_db(admin_dsn, delivery_ids=[], thread_ids=[probe_thread])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_forbids_setup_and_fails_closed_on_invalid_config() -> None:
    _, _, agent_dsn, _ = _load_dsns()
    thread_id = f"invalid-fencing-{uuid.uuid4()}"

    async with AsyncConnectionPool(
        conninfo=agent_dsn, min_size=1, max_size=2, kwargs={"autocommit": True}
    ) as pool:
        saver = FencedAsyncPostgresSaver(pool)
        with pytest.raises(RuntimeError, match="Runtime schema setup is forbidden"):
            saver.setup()
        with pytest.raises(RuntimeError, match="Runtime schema setup is forbidden"):
            await saver.asetup()

        checkpoint, metadata, versions = _sample_checkpoint(step_value=1, payload={"k": "v"})
        valid_uuid = str(uuid.uuid4())
        base_cfg = {"thread_id": thread_id, "checkpoint_ns": ""}
        bad_configs: list[RunnableConfig] = [
            {},
            {"configurable": base_cfg},
            {"configurable": {**base_cfg, FENCING_JOB_ID_KEY: "not-a-uuid", FENCING_EPOCH_KEY: 1}},
            {"configurable": {**base_cfg, FENCING_JOB_ID_KEY: 12345, FENCING_EPOCH_KEY: 1}},
            {"configurable": {**base_cfg, FENCING_JOB_ID_KEY: valid_uuid, FENCING_EPOCH_KEY: -1}},
            {"configurable": {**base_cfg, FENCING_JOB_ID_KEY: valid_uuid, FENCING_EPOCH_KEY: True}},
            {"configurable": {**base_cfg, FENCING_JOB_ID_KEY: valid_uuid, FENCING_EPOCH_KEY: "1"}},
        ]

        for bad_config in bad_configs:
            with pytest.raises(FencingError):
                await saver.aput(bad_config, checkpoint, metadata, versions)
            write_cfg: RunnableConfig = {
                "configurable": {
                    **dict(bad_config.get("configurable", {})),
                    "checkpoint_id": checkpoint["id"],
                }
            }
            with pytest.raises(FencingError):
                await saver.aput_writes(write_cfg, [("ch", "val")], task_id="task-1")

        assert await saver.aget_tuple({"configurable": {"thread_id": thread_id}}) is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_blocks_split_brain_writes_after_lease_takeover() -> None:
    _, admin_dsn, agent_dsn, _ = _load_dsns()
    account_id, conv_id = _unique_ids()
    delivery_id = f"split-brain-{uuid.uuid4()}"
    thread_id = f"conv:{account_id}:{conv_id}"

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=101,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            saver = FencedAsyncPostgresSaver(pool)

            job_a = await queue.claim_next_job("worker-a", lease_seconds=0.35)
            assert job_a is not None and job_a.fencing_epoch == 1

            cp1, meta1, vers1 = _sample_checkpoint(step_value=1, payload={"owner": "worker-a"})
            cfg_a = _fenced_cfg(thread_id, job_a.job_id, job_a.fencing_epoch)
            saved_cfg1 = await saver.aput(cfg_a, cp1, meta1, vers1)
            assert saved_cfg1.get("configurable", {}).get("checkpoint_id") == cp1["id"]

            await asyncio.sleep(0.45)
            job_b = await queue.claim_next_job("worker-b", lease_seconds=60)
            assert job_b is not None and job_b.job_id == job_a.job_id and job_b.fencing_epoch == 2

            # Stale Worker A (epoch=1) is fenced out on both aput() and aput_writes().
            cp_stale, meta_stale, vers_stale = _sample_checkpoint(
                step_value=2, payload={"owner": "zombie-a"}
            )
            with pytest.raises(FencingError):
                await saver.aput(cfg_a, cp_stale, meta_stale, vers_stale)
            with pytest.raises(FencingError):
                await saver.aput_writes(
                    _fenced_cfg(
                        thread_id, job_a.job_id, job_a.fencing_epoch, checkpoint_id=cp1["id"]
                    ),
                    [("stale_channel", {"ghost": True})],
                    task_id="stale-task",
                )

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT checkpoint_id FROM langgraph.checkpoints WHERE thread_id = %s",
                    (thread_id,),
                )
                assert [str(r[0]) for r in await cur.fetchall()] == [cp1["id"]]
                await cur.execute(
                    "SELECT COUNT(*) FROM langgraph.checkpoint_writes WHERE thread_id = %s",
                    (thread_id,),
                )
                w_row = await cur.fetchone()
                assert w_row is not None and int(w_row[0]) == 0

            # Active Worker B (epoch=2) writes cleanly.
            cp2, meta2, vers2 = _sample_checkpoint(step_value=2, payload={"owner": "worker-b"})
            await saver.aput(
                _fenced_cfg(thread_id, job_b.job_id, job_b.fencing_epoch, checkpoint_id=cp1["id"]),
                cp2,
                meta2,
                vers2,
            )
            await saver.aput_writes(
                _fenced_cfg(thread_id, job_b.job_id, job_b.fencing_epoch, checkpoint_id=cp2["id"]),
                [("valid_channel", {"owner": "worker-b"})],
                task_id="valid-task",
            )
            latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert latest is not None and latest.checkpoint["id"] == cp2["id"]
            assert latest.checkpoint["channel_values"]["complex_payload"] == {"owner": "worker-b"}
            assert latest.pending_writes == [("valid-task", "valid_channel", {"owner": "worker-b"})]
    finally:
        await _cleanup_db(admin_dsn, delivery_ids=[delivery_id], thread_ids=[thread_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_for_share_blocks_concurrent_epoch_takeover_toctou() -> None:
    _, admin_dsn, agent_dsn, _ = _load_dsns()
    account_id, conv_id = _unique_ids()
    delivery_id = f"for-share-{uuid.uuid4()}"
    thread_id = f"conv:{account_id}:{conv_id}"

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=201,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=2, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            saver = FencedAsyncPostgresSaver(pool)
            job = await queue.claim_next_job("worker-a", lease_seconds=60)
            assert job is not None and job.fencing_epoch == 1

            async with (
                await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as holder_conn,
                await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as updater_conn,
            ):
                # Direction 1: FOR SHARE lock blocks concurrent epoch advancement.
                async with holder_conn.transaction():
                    async with holder_conn.cursor() as cur:
                        await cur.execute(
                            """
                            SELECT 1 FROM audit.agent_jobs
                            WHERE job_id = %s AND fencing_epoch = %s
                              AND status = 'running' AND lease_until >= NOW()
                            FOR SHARE
                            """,
                            (job.job_id, job.fencing_epoch),
                        )
                        assert await cur.fetchone() == (1,)

                    with pytest.raises(psycopg.errors.LockNotAvailable):
                        async with updater_conn.transaction(), updater_conn.cursor() as ucur:
                            await ucur.execute("SET LOCAL lock_timeout = '150ms'")
                            await ucur.execute(
                                "UPDATE audit.agent_jobs SET fencing_epoch = fencing_epoch + 1 WHERE job_id = %s",
                                (job.job_id,),
                            )

                # Direction 2: In-flight epoch takeover blocks aput() on FOR SHARE until commit,
                # after which aput() raises FencingError with zero dirty writes.
                cp, meta, vers = _sample_checkpoint(step_value=1, payload={"race": "blocked"})
                stale_cfg = _fenced_cfg(thread_id, job.job_id, job.fencing_epoch)
                async with updater_conn.transaction():
                    async with updater_conn.cursor() as ucur:
                        await ucur.execute(
                            """
                            UPDATE audit.agent_jobs
                            SET fencing_epoch = fencing_epoch + 1, lease_owner = 'worker-takeover'
                            WHERE job_id = %s
                            """,
                            (job.job_id,),
                        )
                    aput_task = asyncio.create_task(saver.aput(stale_cfg, cp, meta, vers))
                    await asyncio.sleep(0.15)
                    assert not aput_task.done()

                with pytest.raises(FencingError):
                    await aput_task

            assert await saver.aget_tuple({"configurable": {"thread_id": thread_id}}) is None
    finally:
        await _cleanup_db(admin_dsn, delivery_ids=[delivery_id], thread_ids=[thread_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fenced_checkpointer_stategraph_durability_sync_e2e_and_delete_thread() -> None:
    _, admin_dsn, agent_dsn, _ = _load_dsns()
    account_id, conv_id = _unique_ids()
    delivery_id = f"graph-e2e-{uuid.uuid4()}"
    thread_id = f"conv:{account_id}:{conv_id}"

    def _step_one(state: _MiniGraphState) -> dict[str, Any]:
        return {"count": state["count"] + 1, "events": [{"node": "step_one", "n": 1}]}

    def _step_two(state: _MiniGraphState) -> dict[str, Any]:
        return {"count": state["count"] + 2, "events": [{"node": "step_two", "n": 2}]}

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=301,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            saver = FencedAsyncPostgresSaver(pool)
            graph = _compile_mini_graph(
                [("step_one", _step_one), ("step_two", _step_two)],
                [(START, "step_one"), ("step_one", "step_two"), ("step_two", END)],
                saver,
            )

            job = await queue.claim_next_job("worker-graph", lease_seconds=60)
            assert job is not None
            run_config: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    **FencingContext(job.job_id, job.fencing_epoch).to_configurable(),
                }
            }

            result_1 = await graph.ainvoke(
                {"count": 0, "events": []}, config=run_config, durability="sync"
            )
            assert result_1["count"] == 3 and len(result_1["events"]) == 2

            latest = await saver.aget_tuple({"configurable": {"thread_id": thread_id}})
            assert latest is not None and latest.checkpoint["channel_values"]["count"] == 3
            history = [
                item async for item in saver.alist({"configurable": {"thread_id": thread_id}})
            ]
            assert len(history) >= 3

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT metadata FROM langgraph.checkpoints WHERE thread_id = %s", (thread_id,)
                )
                meta_rows = await cur.fetchall()
                assert len(meta_rows) >= 3
                for (raw_meta,) in meta_rows:
                    meta_dict = cast(dict[str, Any], raw_meta)
                    assert FENCING_JOB_ID_KEY not in meta_dict
                    assert FENCING_EPOCH_KEY not in meta_dict

            result_2 = await graph.ainvoke(
                {"count": 10, "events": [{"node": "resume_input", "n": 0}]},
                config=run_config,
                durability="sync",
            )
            assert result_2["count"] == 13 and len(result_2["events"]) == 5

            # Mid-graph lease loss under durability="sync" aborts before next node executes.
            next_node_executed = False

            async def _revoke_lease(state: _MiniGraphState) -> dict[str, Any]:
                async with pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE audit.agent_jobs SET fencing_epoch = fencing_epoch + 1, "
                        "lease_owner = 'worker-preempt' WHERE job_id = %s",
                        (job.job_id,),
                    )
                return {"count": state["count"] + 1, "events": [{"node": "revoke", "n": 9}]}

            def _forbidden_next(state: _MiniGraphState) -> dict[str, Any]:
                nonlocal next_node_executed
                next_node_executed = True
                return {"count": state["count"] + 100, "events": [{"node": "forbidden", "n": 99}]}

            fence_graph = _compile_mini_graph(
                [("revoke", _revoke_lease), ("forbidden", _forbidden_next)],
                [(START, "revoke"), ("revoke", "forbidden"), ("forbidden", END)],
                saver,
            )
            with pytest.raises(FencingError):
                await fence_graph.ainvoke(
                    {"count": 0, "events": []}, config=run_config, durability="sync"
                )
            assert not next_node_executed

            await saver.adelete_thread(thread_id)
            assert await saver.aget_tuple({"configurable": {"thread_id": thread_id}}) is None
            async with pool.connection() as conn, conn.cursor() as cur:
                for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                    await cur.execute(
                        sql.SQL("SELECT COUNT(*) FROM langgraph.{} WHERE thread_id = %s").format(
                            sql.Identifier(table)
                        ),
                        (thread_id,),
                    )
                    cnt_row = await cur.fetchone()
                    assert cnt_row is not None and int(cnt_row[0]) == 0
    finally:
        await _cleanup_db(admin_dsn, delivery_ids=[delivery_id], thread_ids=[thread_id])
