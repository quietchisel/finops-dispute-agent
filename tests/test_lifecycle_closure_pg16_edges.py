"""Live PG16 integration tests for resolved-conversation closure fencing and purge."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx
import psycopg
import pytest
from cryptography.fernet import Fernet
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import Checkpoint, CheckpointMetadata, empty_checkpoint
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.api.webhooks import compute_chatwoot_signature
from finops_agent.config import Settings
from finops_agent.db.checkpointer import (
    FENCING_EPOCH_KEY,
    FENCING_JOB_ID_KEY,
    FencedAsyncPostgresSaver,
)
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault
from finops_agent.worker.queue import FencingError

WEBHOOK_SECRET = hashlib.sha256(b"finops-closure-pg16-edges-secret").hexdigest()
MCP_CONTEXT_SECRET = "f" * 64
FIXED_NOW = 1_766_568_000


class _IntegrationEnv(BaseSettings):
    """Test-only loader reading CI env vars or local .env."""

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


def _unique_account_and_convs() -> tuple[int, int, int]:
    raw = uuid.uuid4().int
    account_id = int(raw % 400_000) + 180_000
    conv_target = int((raw >> 24) % 700_000_000) + 8_000_000
    return account_id, conv_target, conv_target + 1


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
        "CHATWOOT_WEBHOOK_SECRET": SecretStr(WEBHOOK_SECRET),
        "CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS": 300,
        "PII_VAULT_FERNET_KEY": SecretStr(fernet_key),
    }
    return Settings(**kwargs)


def _signed_webhook_headers(raw_body: bytes, *, delivery_id: str) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-Chatwoot-Timestamp": str(FIXED_NOW),
        "X-Chatwoot-Signature": compute_chatwoot_signature(WEBHOOK_SECRET, FIXED_NOW, raw_body),
        "X-Chatwoot-Delivery": delivery_id,
    }


async def _assert_current_user_is_agent_app(pool: AsyncConnectionPool[Any]) -> None:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT current_user")
        row = await cur.fetchone()
    assert row is not None
    assert str(row[0]) == "agent_app"


async def _seed_proposal(
    agent_dsn: str,
    *,
    account_id: int,
    conversation_id: int,
    expires_at: datetime,
) -> uuid.UUID:
    proposal_id = uuid.uuid4()
    async with (
        await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO audit.hitl_proposals (
                proposal_id, account_id, conversation_id, core_account_id,
                tool_name, risk_level, required_approvals, amount_cents,
                proposal_hash, payload_json, status, expires_at
            )
            VALUES (
                %s, %s, %s, 'ACC-CLOSE-01', 'issue_dispute_adjustment',
                'L2', 1, 95000, %s, '{}'::jsonb, 'pending', %s
            )
            """,
            (proposal_id, account_id, conversation_id, "d" * 64, expires_at),
        )
    return proposal_id


async def _seed_chatwoot_job(
    agent_dsn: str,
    *,
    delivery_id: str,
    account_id: int,
    conversation_id: int,
    message_id: int,
) -> uuid.UUID:
    async with (
        await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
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
        raw = row[0]
        return raw if isinstance(raw, uuid.UUID) else uuid.UUID(str(raw))


async def _cleanup_all(
    admin_dsn: str,
    *,
    account_id: int,
    proposal_ids: list[uuid.UUID],
    thread_ids: list[str],
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        if proposal_ids:
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                (proposal_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                (proposal_ids,),
            )
        if thread_ids:
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE thread_id = ANY(%s)",
                (thread_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE session_id = ANY(%s)",
                (thread_ids,),
            )
            await cur.execute(
                "DELETE FROM langgraph.checkpoint_writes WHERE thread_id = ANY(%s)",
                (thread_ids,),
            )
            await cur.execute(
                "DELETE FROM langgraph.checkpoint_blobs WHERE thread_id = ANY(%s)",
                (thread_ids,),
            )
            await cur.execute(
                "DELETE FROM langgraph.checkpoints WHERE thread_id = ANY(%s)",
                (thread_ids,),
            )
        await cur.execute(
            "DELETE FROM audit.agent_jobs WHERE account_id = %s",
            (account_id,),
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resolved_webhook_fences_worker_purges_vault_and_checkpoints_idempotently() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")
    account_id, conv_target, conv_other = _unique_account_and_convs()
    target_thread = f"conv:{account_id}:{conv_target}"
    other_thread = f"conv:{account_id}:{conv_other}"
    proposal_ids: list[uuid.UUID] = []

    try:
        j_target_1 = await _seed_chatwoot_job(
            agent_dsn,
            delivery_id=f"deliv-run-{uuid.uuid4().hex[:8]}",
            account_id=account_id,
            conversation_id=conv_target,
            message_id=101,
        )
        j_target_2 = await _seed_chatwoot_job(
            agent_dsn,
            delivery_id=f"deliv-q-{uuid.uuid4().hex[:8]}",
            account_id=account_id,
            conversation_id=conv_target,
            message_id=102,
        )
        j_other = await _seed_chatwoot_job(
            agent_dsn,
            delivery_id=f"deliv-other-{uuid.uuid4().hex[:8]}",
            account_id=account_id,
            conversation_id=conv_other,
            message_id=201,
        )

        p_target = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_target,
            expires_at=datetime.now(UTC) + timedelta(hours=20),
        )
        p_other = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_other,
            expires_at=datetime.now(UTC) + timedelta(hours=20),
        )
        proposal_ids.extend([p_target, p_other])

        app = create_app(
            settings=_build_settings(env, fernet_key=fernet_key),
            preload_tokenizer=False,
            clock=lambda: float(FIXED_NOW),
        )
        async with app.router.lifespan_context(app):
            pool: AsyncConnectionPool[Any] = app.state.agent_pool
            await _assert_current_user_is_agent_app(pool)

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'running',
                        lease_owner = 'worker-inflight',
                        lease_until = NOW() + INTERVAL '5 minutes',
                        fencing_epoch = 1
                    WHERE job_id = %s
                    """,
                    (j_target_1,),
                )
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'running',
                        lease_owner = 'worker-other',
                        lease_until = NOW() + INTERVAL '5 minutes',
                        fencing_epoch = 1
                    WHERE job_id = %s
                    """,
                    (j_other,),
                )

            vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=72)
            async with pool.connection() as conn:
                await vault.redact_and_store(conn, target_thread, "手机 13800138000")
                await vault.redact_and_store(conn, other_thread, "手机 13900139000")

            saver = FencedAsyncPostgresSaver(pool)
            target_cfg = cast(
                RunnableConfig,
                {
                    "configurable": {
                        "thread_id": target_thread,
                        "checkpoint_ns": "",
                        FENCING_JOB_ID_KEY: str(j_target_1),
                        FENCING_EPOCH_KEY: 1,
                    }
                },
            )
            other_cfg = cast(
                RunnableConfig,
                {
                    "configurable": {
                        "thread_id": other_thread,
                        "checkpoint_ns": "",
                        FENCING_JOB_ID_KEY: str(j_other),
                        FENCING_EPOCH_KEY: 1,
                    }
                },
            )
            cp1: Checkpoint = empty_checkpoint()
            cp1["channel_values"] = {"messages": ["hello"]}
            cp1["channel_versions"] = {"messages": "1"}
            meta: CheckpointMetadata = {"source": "input", "step": 1, "parents": {}}
            saved_target_cfg = await saver.aput(target_cfg, cp1, meta, {"messages": "1"})
            await saver.aput_writes(saved_target_cfg, [("messages", ["hello"])], task_id="task-1")
            await saver.aput(other_cfg, empty_checkpoint(), meta, {})

            # Confirm all 3 langgraph tables have rows for target_thread before closure
            async with pool.connection() as conn, conn.cursor() as cur:
                for sql_count in (
                    "SELECT COUNT(*) FROM langgraph.checkpoints WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_blobs WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_writes WHERE thread_id = %s",
                ):
                    await cur.execute(sql_count, (target_thread,))
                    r_pre = await cur.fetchone()
                    assert r_pre is not None and int(r_pre[0]) >= 1

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for ignored_status in ("open", "pending", "snoozed", "closed"):
                    raw_ign = json.dumps(
                        {
                            "event": "conversation_status_changed",
                            "id": conv_target,
                            "account_id": account_id,
                            "status": ignored_status,
                        }
                    ).encode("utf-8")
                    r_ign = await client.post(
                        "/webhooks/chatwoot",
                        content=raw_ign,
                        headers=_signed_webhook_headers(
                            raw_ign,
                            delivery_id=f"deliv-ign-{ignored_status}-{uuid.uuid4().hex[:6]}",
                        ),
                    )
                    assert r_ign.status_code == 200
                    assert r_ign.json()["status"] == "ignored"

                raw_res = json.dumps(
                    {
                        "event": "conversation_status_changed",
                        "id": conv_target,
                        "account_id": account_id,
                        "status": "resolved",
                    }
                ).encode("utf-8")
                r_res = await client.post(
                    "/webhooks/chatwoot",
                    content=raw_res,
                    headers=_signed_webhook_headers(
                        raw_res, delivery_id=f"deliv-res-1-{uuid.uuid4().hex[:6]}"
                    ),
                )
                assert r_res.status_code == 200
                body = r_res.json()
                assert body["status"] == "cleaned"
                assert body["thread_id"] == target_thread
                assert body["terminated_jobs"] == 2
                assert body["expired_proposals"] == 1
                assert body["purged_pii_rows"] == 1

                # Stale in-flight worker MUST hit FencingError and write zero zombie checkpoints
                with pytest.raises(FencingError):
                    await saver.aput(target_cfg, empty_checkpoint(), meta, {})

                # Duplicate resolved webhook succeeds idempotently
                r_dup = await client.post(
                    "/webhooks/chatwoot",
                    content=raw_res,
                    headers=_signed_webhook_headers(
                        raw_res, delivery_id=f"deliv-res-2-{uuid.uuid4().hex[:6]}"
                    ),
                )
                assert r_dup.status_code == 200
                dup_body = r_dup.json()
                assert dup_body["status"] == "cleaned"
                assert dup_body["terminated_jobs"] == 0
                assert dup_body["expired_proposals"] == 0
                assert dup_body["purged_pii_rows"] == 0

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT job_id, status, fencing_epoch, lease_owner, lease_until
                    FROM audit.agent_jobs
                    WHERE job_id = ANY(%s)
                    """,
                    ([j_target_1, j_target_2, j_other],),
                )
                job_states = {str(r[0]): r for r in await cur.fetchall()}
                assert job_states[str(j_target_1)][1] == "failed"
                assert int(job_states[str(j_target_1)][2]) == 2
                assert job_states[str(j_target_1)][3] is None
                assert job_states[str(j_target_1)][4] is None
                assert job_states[str(j_target_2)][1] == "failed"
                assert int(job_states[str(j_target_2)][2]) == 1
                assert job_states[str(j_other)][1] == "running"

                await cur.execute(
                    "SELECT proposal_id, status FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                    ([p_target, p_other],),
                )
                p_states = {str(r[0]): str(r[1]) for r in await cur.fetchall()}
                assert p_states[str(p_target)] == "expired"
                assert p_states[str(p_other)] == "pending"

                await cur.execute(
                    "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                    (target_thread,),
                )
                r_pii_t = await cur.fetchone()
                assert r_pii_t is not None and int(r_pii_t[0]) == 0

                await cur.execute(
                    "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                    (other_thread,),
                )
                r_pii_o = await cur.fetchone()
                assert r_pii_o is not None and int(r_pii_o[0]) == 1

                for sql_count in (
                    "SELECT COUNT(*) FROM langgraph.checkpoints WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_blobs WHERE thread_id = %s",
                    "SELECT COUNT(*) FROM langgraph.checkpoint_writes WHERE thread_id = %s",
                ):
                    await cur.execute(sql_count, (target_thread,))
                    r_cp = await cur.fetchone()
                    assert r_cp is not None and int(r_cp[0]) == 0

                await cur.execute(
                    "SELECT COUNT(*) FROM langgraph.checkpoints WHERE thread_id = %s",
                    (other_thread,),
                )
                r_cp_o = await cur.fetchone()
                assert r_cp_o is not None and int(r_cp_o[0]) >= 1

                await cur.execute(
                    """
                    SELECT payload
                    FROM audit.audit_events
                    WHERE thread_id = %s
                      AND event_type = 'conversation_resolved_purged'
                    """,
                    (target_thread,),
                )
                audit_rows = await cur.fetchall()
                assert len(audit_rows) == 2
                for (payload_doc,) in audit_rows:
                    assert "13800138000" not in json.dumps(payload_doc)
    finally:
        await _cleanup_all(
            admin_dsn,
            account_id=account_id,
            proposal_ids=proposal_ids,
            thread_ids=[target_thread, other_thread],
        )
