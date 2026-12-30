"""Live PG16 adversarial regression tests for red-team findings F-01 through F-04."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx
import psycopg
import pytest
from cryptography.fernet import Fernet
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, empty_checkpoint
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.api.approvals import (
    OPERATOR_ID_HEADER_NAME,
    ApprovalServiceError,
    record_proposal_decision,
)
from finops_agent.api.webhooks import purge_resolved_conversation
from finops_agent.config import Settings
from finops_agent.db.checkpointer import (
    FENCING_EPOCH_KEY,
    FENCING_JOB_ID_KEY,
    FencedAsyncPostgresSaver,
)
from finops_agent.mcp.context import FinOpsContext, build_finops_context_headers
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault
from finops_agent.worker.queue import PGJobQueue
from finops_agent.worker.watchdog import expire_overdue_proposals

MCP_CONTEXT_SECRET = "9" * 64
FIXED_NOW = 1_766_568_000


class _IntegrationEnv(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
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


def _dsn(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


def _unique_ids() -> tuple[int, int]:
    raw = uuid.uuid4().int
    return int(raw % 400_000) + 300_000, int((raw >> 24) % 700_000_000) + 12_000_000


def _build_settings(env: _IntegrationEnv, *, fernet_key: str) -> Settings:
    kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "POSTGRES_HOST": env.postgres_host,
        "POSTGRES_PORT": env.postgres_port,
        "POSTGRES_DB": env.agent_db,
        "POSTGRES_USER": env.agent_user,
        "POSTGRES_PASSWORD": env.agent_password,
        "DB_CONNECT_TIMEOUT_SECONDS": 5,
        "MCP_CONTEXT_HMAC_SECRET": SecretStr(MCP_CONTEXT_SECRET),
        "PII_VAULT_FERNET_KEY": SecretStr(fernet_key),
    }
    return Settings(**kwargs)


async def _assert_agent_app(pool: AsyncConnectionPool[Any]) -> None:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT current_user")
        row = await cur.fetchone()
    assert row is not None and str(row[0]) == "agent_app"


def _agent_pool(
    agent_dsn: str, *, min_size: int = 1, max_size: int = 4
) -> AsyncConnectionPool[Any]:
    return AsyncConnectionPool(
        conninfo=agent_dsn,
        min_size=min_size,
        max_size=max_size,
        check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True},
    )


async def _exec(dsn: str, query: Any, params: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
    async with (
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(query, params)
        return await cur.fetchone() if cur.description is not None else None


async def _seed_proposal(
    agent_dsn: str,
    *,
    account_id: int,
    conversation_id: int,
    risk_level: str = "L2",
    status: str = "pending",
    expires_at: datetime | None = None,
) -> uuid.UUID:
    pid = uuid.uuid4()
    req = 2 if risk_level == "L3" else 1
    exp = expires_at or (datetime.now(UTC) + timedelta(hours=12))
    await _exec(
        agent_dsn,
        """
        INSERT INTO audit.hitl_proposals (
            proposal_id, account_id, conversation_id, core_account_id,
            tool_name, risk_level, required_approvals, amount_cents,
            proposal_hash, payload_json, status, expires_at
        )
        VALUES (%s, %s, %s, 'ACC-REM-01', 'issue_dispute_adjustment',
                %s, %s, 150000, %s, '{}'::jsonb, %s, %s)
        """,
        (pid, account_id, conversation_id, risk_level, req, "c" * 64, status, exp),
    )
    return pid


async def _seed_job(
    agent_dsn: str,
    *,
    account_id: int,
    conversation_id: int,
    message_id: int,
    status: str = "queued",
) -> uuid.UUID:
    row = await _exec(
        agent_dsn,
        """
        INSERT INTO audit.agent_jobs (
            delivery_id, account_id, conversation_id, message_id,
            event_type, status, payload_sha256, redacted_payload
        )
        VALUES (%s, %s, %s, %s, 'message_created', %s, %s, '{}'::jsonb)
        RETURNING job_id
        """,
        (f"rem-{uuid.uuid4().hex[:12]}", account_id, conversation_id, message_id, status, "b" * 64),
    )
    assert row is not None
    return row[0] if isinstance(row[0], uuid.UUID) else uuid.UUID(str(row[0]))


async def _cleanup(
    admin_dsn: str,
    *,
    account_id: int,
    proposal_ids: list[uuid.UUID],
    thread_like: str,
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        if proposal_ids:
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)", (proposal_ids,)
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)", (proposal_ids,)
            )
        for stmt in (
            "DELETE FROM audit.audit_events WHERE thread_id LIKE %s",
            "DELETE FROM audit.pii_vault WHERE session_id LIKE %s",
            "DELETE FROM langgraph.checkpoint_writes WHERE thread_id LIKE %s",
            "DELETE FROM langgraph.checkpoint_blobs WHERE thread_id LIKE %s",
            "DELETE FROM langgraph.checkpoints WHERE thread_id LIKE %s",
        ):
            await cur.execute(stmt, (thread_like,))
        await cur.execute("DELETE FROM audit.agent_jobs WHERE account_id = %s", (account_id,))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_f01_l3_four_eyes_cannot_be_bypassed_by_header_spoof() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    proposal_ids: list[uuid.UUID] = []

    try:
        l3_pid = await _seed_proposal(
            agent_dsn, account_id=account_id, conversation_id=conv_id, risk_level="L3"
        )
        proposal_ids.append(l3_pid)

        app = create_app(
            settings=_build_settings(env, fernet_key=Fernet.generate_key().decode("ascii")),
            preload_tokenizer=False,
            clock=lambda: float(FIXED_NOW),
        )
        async with app.router.lifespan_context(app):
            await _assert_agent_app(app.state.agent_pool)
            alice_ctx = FinOpsContext(
                account_id=account_id,
                conversation_id=conv_id,
                thread_id=thread_id,
                job_id=uuid.uuid4(),
                fencing_epoch=1,
                operator_role="l3_supervisor",
                operator_id="sup-alice",
                clearance_level=3,
                ts=FIXED_NOW,
            )
            alice_headers = build_finops_context_headers(alice_ctx, MCP_CONTEXT_SECRET)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                r1 = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=alice_headers,
                    json={"decision": "approved"},
                )
                assert r1.status_code == 200
                assert r1.json()["proposal_status"] == "pending"

                # Replay Alice's signed context with forged header sup-bob -> 403
                spoof_headers = {**alice_headers, OPERATOR_ID_HEADER_NAME: "sup-bob"}
                r_spoof = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=spoof_headers,
                    json={"decision": "approved"},
                )
                assert r_spoof.status_code == 403
                assert r_spoof.json()["error_code"] == "OPERATOR_ID_MISMATCH"

                # Confirm proposal is still pending with only 1 approval
                async with app.state.agent_pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute(
                        "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s",
                        (l3_pid,),
                    )
                    row = await cur.fetchone()
                    assert row is not None and str(row[0]) == "pending"
    finally:
        await _cleanup(
            admin_dsn, account_id=account_id, proposal_ids=proposal_ids, thread_like=thread_id
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_f02_concurrent_claim_next_job_vs_purge_no_deadlock() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"

    try:
        async with _agent_pool(agent_dsn, min_size=2, max_size=8) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
            vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=24)

            for iteration in range(8):
                await _seed_job(
                    agent_dsn,
                    account_id=account_id,
                    conversation_id=conv_id,
                    message_id=iteration + 1,
                )

                async def _claim(i: int = iteration) -> Any:
                    return await queue.claim_next_job(f"worker-f02-{i}")

                async def _purge(i: int = iteration) -> Any:
                    return await purge_resolved_conversation(
                        pool,
                        vault,
                        account_id=account_id,
                        conversation_id=conv_id,
                        delivery_id=f"deliv-f02-{i}",
                    )

                results = await asyncio.gather(_claim(), _purge())
                assert results[1].thread_id == thread_id

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT COUNT(*) FROM audit.agent_jobs
                    WHERE account_id = %s AND conversation_id = %s
                      AND status IN ('queued', 'running')
                    """,
                    (account_id, conv_id),
                )
                row = await cur.fetchone()
                # Final purge must have terminated any queued/running jobs unless claim won after.
                assert row is not None and int(row[0]) <= 1
    finally:
        await _cleanup(admin_dsn, account_id=account_id, proposal_ids=[], thread_like=thread_id)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_f03_approved_proposal_revoked_and_concurrent_race_clean() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")
    account_id, conv_id = _unique_ids()
    proposal_ids: list[uuid.UUID] = []

    try:
        async with _agent_pool(agent_dsn, min_size=2, max_size=8) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
            vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=24)

            # (a) Already-approved unexecuted proposal is revoked to 'expired' on resolved.
            approved_pid = await _seed_proposal(
                agent_dsn,
                account_id=account_id,
                conversation_id=conv_id,
                risk_level="L2",
                status="approved",
            )
            proposal_ids.append(approved_pid)
            res_a = await purge_resolved_conversation(
                pool,
                vault,
                account_id=account_id,
                conversation_id=conv_id,
                delivery_id="deliv-f03-a",
            )
            assert res_a.expired_proposals == 1

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, executed_at FROM audit.hitl_proposals WHERE proposal_id = %s",
                    (approved_pid,),
                )
                row_a = await cur.fetchone()
                assert row_a is not None
                assert str(row_a[0]) == "expired"
                assert row_a[1] is None

            # (b) Concurrent decision / watchdog vs purge leaves zero live queued control jobs
            # and zero unrevoked approved proposals.
            for idx in range(5):
                race_conv = conv_id + idx + 1
                pid = await _seed_proposal(
                    agent_dsn,
                    account_id=account_id,
                    conversation_id=race_conv,
                    risk_level="L2",
                    status="pending",
                    expires_at=datetime.now(UTC) - timedelta(seconds=1),
                )
                proposal_ids.append(pid)
                ctx = FinOpsContext(
                    account_id=account_id,
                    conversation_id=race_conv,
                    thread_id=f"conv:{account_id}:{race_conv}",
                    job_id=uuid.uuid4(),
                    fencing_epoch=1,
                    operator_role="l2_operator",
                    operator_id=f"op-race-{idx}",
                    clearance_level=2,
                    ts=FIXED_NOW,
                )

                async def _decide(p: uuid.UUID = pid, c: FinOpsContext = ctx, i: int = idx) -> None:
                    try:
                        await record_proposal_decision(
                            pool,
                            queue,
                            ctx=c,
                            proposal_id=p,
                            operator_id=f"op-race-{i}",
                            decision="approved",
                            now=datetime.now(UTC) - timedelta(seconds=10),
                        )
                    except ApprovalServiceError:
                        return None

                async def _watch() -> None:
                    await expire_overdue_proposals(pool, queue, batch_size=20)

                async def _close(rc: int = race_conv, i: int = idx) -> None:
                    await purge_resolved_conversation(
                        pool,
                        vault,
                        account_id=account_id,
                        conversation_id=rc,
                        delivery_id=f"deliv-f03-race-{i}",
                    )

                await asyncio.gather(_decide(), _watch(), _close())
                # If decision/watchdog won strictly after close completed, re-closing is idempotent.
                await purge_resolved_conversation(
                    pool,
                    vault,
                    account_id=account_id,
                    conversation_id=race_conv,
                    delivery_id=f"deliv-f03-settle-{idx}",
                )

                async with pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute(
                        "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s",
                        (pid,),
                    )
                    pr = await cur.fetchone()
                    assert pr is not None and str(pr[0]) != "approved"

                    await cur.execute(
                        """
                        SELECT COUNT(*) FROM audit.agent_jobs
                        WHERE account_id = %s AND conversation_id = %s
                          AND job_kind IN ('approval_resume', 'approval_expire')
                          AND status = 'queued'
                        """,
                        (account_id, race_conv),
                    )
                    jr = await cur.fetchone()
                    assert jr is not None and int(jr[0]) == 0
    finally:
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            proposal_ids=proposal_ids,
            thread_like=f"conv:{account_id}:%",
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_f04_audit_insert_failure_rolls_back_entire_closure_tx() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    fn_name = f"fail_audit_f04_{uuid.uuid4().hex[:8]}"
    trig_name = f"trg_{fn_name}"
    proposal_ids: list[uuid.UUID] = []

    try:
        job_id = await _seed_job(
            agent_dsn, account_id=account_id, conversation_id=conv_id, message_id=1
        )
        pid = await _seed_proposal(
            agent_dsn, account_id=account_id, conversation_id=conv_id, status="approved"
        )
        proposal_ids.append(pid)

        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'running',
                        lease_owner = 'w-f04',
                        lease_until = NOW() + INTERVAL '5 minutes',
                        fencing_epoch = 1
                    WHERE job_id = %s
                    """,
                    (job_id,),
                )

            vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=24)
            async with pool.connection() as conn:
                await vault.redact_and_store(conn, thread_id, "联系 13800138000")

            saver = FencedAsyncPostgresSaver(pool)
            cfg = cast(
                RunnableConfig,
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": "",
                        FENCING_JOB_ID_KEY: str(job_id),
                        FENCING_EPOCH_KEY: 1,
                    }
                },
            )
            cp: Checkpoint = empty_checkpoint()
            cp["channel_values"] = {"messages": ["atomic"]}
            cp["channel_versions"] = {"messages": "1"}
            meta: CheckpointMetadata = {"source": "input", "step": 1, "parents": {}}
            saved_cfg = await saver.aput(cfg, cp, meta, {"messages": "1"})
            await saver.aput_writes(saved_cfg, [("messages", ["atomic"])], task_id="t1")

            async with (
                await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
                admin_conn.cursor() as cur,
            ):
                await cur.execute(
                    sql.SQL(
                        "CREATE FUNCTION audit.{fn}() RETURNS trigger LANGUAGE plpgsql AS $$ "
                        "BEGIN "
                        "IF NEW.thread_id = {tid} "
                        "AND NEW.event_type = 'conversation_resolved_purged' THEN "
                        "RAISE EXCEPTION 'simulated_audit_failure'; "
                        "END IF; "
                        "RETURN NEW; "
                        "END; $$"
                    ).format(fn=sql.Identifier(fn_name), tid=sql.Literal(thread_id))
                )
                await cur.execute(
                    sql.SQL(
                        "CREATE TRIGGER {trg} BEFORE INSERT ON audit.audit_events "
                        "FOR EACH ROW EXECUTE FUNCTION audit.{fn}()"
                    ).format(trg=sql.Identifier(trig_name), fn=sql.Identifier(fn_name))
                )

            with pytest.raises(psycopg.errors.RaiseException, match="simulated_audit_failure"):
                await purge_resolved_conversation(
                    pool,
                    vault,
                    account_id=account_id,
                    conversation_id=conv_id,
                    delivery_id="deliv-f04-fail",
                )

            # Every table touched by closure must be rolled back untouched.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, fencing_epoch FROM audit.agent_jobs WHERE job_id = %s",
                    (job_id,),
                )
                j_row = await cur.fetchone()
                assert j_row is not None and str(j_row[0]) == "running" and int(j_row[1]) == 1

                await cur.execute(
                    "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s", (pid,)
                )
                p_row = await cur.fetchone()
                assert p_row is not None and str(p_row[0]) == "approved"

                await cur.execute(
                    "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s", (thread_id,)
                )
                v_row = await cur.fetchone()
                assert v_row is not None and int(v_row[0]) == 1

                for count_sql in (
                    "SELECT COUNT(*) FROM langgraph.checkpoints WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_blobs WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_writes WHERE thread_id = %s",
                ):
                    await cur.execute(count_sql, (thread_id,))
                    c_row = await cur.fetchone()
                    assert c_row is not None and int(c_row[0]) >= 1
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                sql.SQL("DROP TRIGGER IF EXISTS {trg} ON audit.audit_events").format(
                    trg=sql.Identifier(trig_name)
                )
            )
            await cur.execute(
                sql.SQL("DROP FUNCTION IF EXISTS audit.{fn}()").format(fn=sql.Identifier(fn_name))
            )
        await _cleanup(
            admin_dsn, account_id=account_id, proposal_ids=proposal_ids, thread_like=thread_id
        )
