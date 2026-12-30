"""Live PG16 integration tests for internal HITL approval API and four-eyes governance."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.api.approvals import OPERATOR_ID_HEADER_NAME
from finops_agent.config import Settings
from finops_agent.mcp.context import (
    FinOpsContext,
    OperatorRole,
    build_finops_context_headers,
)
from finops_agent.worker.queue import JOB_KIND_APPROVAL_RESUME

MCP_CONTEXT_SECRET = "e" * 64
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


def _unique_tenants() -> tuple[int, int, int]:
    raw = uuid.uuid4().int
    acct_a = int(raw % 400_000) + 50_000
    acct_b = acct_a + 1
    conv_id = int((raw >> 24) % 700_000_000) + 2_000_000
    return acct_a, acct_b, conv_id


def _build_settings(env: _IntegrationEnv) -> Settings:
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
        "PII_VAULT_FERNET_KEY": SecretStr(Fernet.generate_key().decode("ascii")),
    }
    return Settings(**kwargs)


def _headers(
    *,
    account_id: int,
    conversation_id: int,
    role: OperatorRole,
    operator_id: str | None = None,
) -> dict[str, str]:
    ctx = FinOpsContext(
        account_id=account_id,
        conversation_id=conversation_id,
        thread_id=f"conv:{account_id}:{conversation_id}",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role=role,
        operator_id=operator_id,
        clearance_level=3,
        ts=FIXED_NOW,
    )
    out = build_finops_context_headers(ctx, MCP_CONTEXT_SECRET)
    if operator_id is not None:
        out[OPERATOR_ID_HEADER_NAME] = operator_id
    return out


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
    risk_level: str = "L2",
    status: str = "pending",
    expires_at: datetime | None = None,
    amount_cents: int = 80_000,
) -> uuid.UUID:
    proposal_id = uuid.uuid4()
    required_approvals = 2 if risk_level == "L3" else 1
    eff_expires = expires_at or (datetime.now(UTC) + timedelta(hours=24))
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
                %s, %s, %s, 'ACC-CORE-01', 'issue_dispute_adjustment',
                %s, %s, %s, %s, '{"secret_leak_check": "never_returned"}'::jsonb, %s, %s
            )
            """,
            (
                proposal_id,
                account_id,
                conversation_id,
                risk_level,
                required_approvals,
                amount_cents,
                "a" * 64,
                status,
                eff_expires,
            ),
        )
    return proposal_id


async def _cleanup(
    admin_dsn: str,
    *,
    proposal_ids: list[uuid.UUID],
    account_ids: list[int],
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
        if account_ids:
            thread_prefixes = [f"conv:{aid}:%" for aid in account_ids]
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE thread_id LIKE ANY(%s)",
                (thread_prefixes,),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE account_id = ANY(%s)",
                (account_ids,),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hitl_list_proposals_tenant_isolation_filtering_and_role_gate() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    acct_a, acct_b, conv_id = _unique_tenants()
    proposal_ids: list[uuid.UUID] = []

    try:
        p_a_pending = await _seed_proposal(
            agent_dsn, account_id=acct_a, conversation_id=conv_id, risk_level="L2"
        )
        p_a_approved = await _seed_proposal(
            agent_dsn,
            account_id=acct_a,
            conversation_id=conv_id + 1,
            risk_level="L3",
            status="approved",
        )
        p_b_pending = await _seed_proposal(
            agent_dsn, account_id=acct_b, conversation_id=conv_id, risk_level="L2"
        )
        proposal_ids.extend([p_a_pending, p_a_approved, p_b_pending])

        app = create_app(
            settings=_build_settings(env),
            preload_tokenizer=False,
            clock=lambda: float(FIXED_NOW),
        )
        async with app.router.lifespan_context(app):
            await _assert_current_user_is_agent_app(app.state.agent_pool)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # Default status='pending' scoped strictly to acct_a
                resp = await client.get(
                    "/internal/hitl/proposals?limit=10",
                    headers=_headers(
                        account_id=acct_a, conversation_id=conv_id, role="system_admin"
                    ),
                )
                assert resp.status_code == 200
                body = resp.json()
                returned_ids = [item["proposal_id"] for item in body["proposals"]]
                assert returned_ids == [str(p_a_pending)]
                assert "payload_json" not in body["proposals"][0]
                assert "secret_leak_check" not in resp.text
                assert body["proposals"][0]["approved_count"] == 0

                # Explicit status='approved' filter
                resp_app = await client.get(
                    "/internal/hitl/proposals?status=approved",
                    headers=_headers(
                        account_id=acct_a, conversation_id=conv_id, role="l2_operator"
                    ),
                )
                assert resp_app.status_code == 200
                assert [p["proposal_id"] for p in resp_app.json()["proposals"]] == [
                    str(p_a_approved)
                ]

                # agent_worker forbidden -> 403
                resp_worker = await client.get(
                    "/internal/hitl/proposals",
                    headers=_headers(
                        account_id=acct_a, conversation_id=conv_id, role="agent_worker"
                    ),
                )
                assert resp_worker.status_code == 403
    finally:
        await _cleanup(admin_dsn, proposal_ids=proposal_ids, account_ids=[acct_a, acct_b])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hitl_l2_single_approval_and_l3_four_eyes_flow_on_pg16() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    acct_a, acct_b, conv_id = _unique_tenants()
    proposal_ids: list[uuid.UUID] = []

    try:
        l2_pid = await _seed_proposal(
            agent_dsn, account_id=acct_a, conversation_id=conv_id, risk_level="L2"
        )
        l3_pid = await _seed_proposal(
            agent_dsn,
            account_id=acct_a,
            conversation_id=conv_id + 1,
            risk_level="L3",
            amount_cents=600_000,
        )
        proposal_ids.extend([l2_pid, l3_pid])

        app = create_app(
            settings=_build_settings(env),
            preload_tokenizer=False,
            clock=lambda: float(FIXED_NOW),
        )
        async with app.router.lifespan_context(app):
            await _assert_current_user_is_agent_app(app.state.agent_pool)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # 1. L2 single approval by l2_operator -> approved + atomic resume job
                r_l2 = await client.post(
                    f"/internal/hitl/proposals/{l2_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id,
                        role="l2_operator",
                        operator_id="op-l2-01",
                    ),
                    json={"decision": "approved", "reason": "联系手机13800138000已核实"},
                )
                assert r_l2.status_code == 200
                l2_body = r_l2.json()
                assert l2_body["proposal_status"] == "approved"
                assert l2_body["approved_count"] == 1
                assert l2_body["required_approvals"] == 1
                assert l2_body["resume_job_id"] is not None

                # Already approved -> 409
                r_l2_again = await client.post(
                    f"/internal/hitl/proposals/{l2_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id,
                        role="l3_supervisor",
                        operator_id="sup-l3-99",
                    ),
                    json={"decision": "approved"},
                )
                assert r_l2_again.status_code == 409
                assert r_l2_again.json()["error_code"] == "PROPOSAL_NOT_PENDING"

                # 2. L3 role-escalation attempt by l2_operator -> 403
                r_l3_esc = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id + 1,
                        role="l2_operator",
                        operator_id="op-l2-01",
                    ),
                    json={"decision": "approved"},
                )
                assert r_l3_esc.status_code == 403
                assert r_l3_esc.json()["error_code"] == "INSUFFICIENT_OPERATOR_ROLE"

                # 3. L3 1st supervisor approval -> stays pending, NO resume job enqueued
                r_l3_1 = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id + 1,
                        role="l3_supervisor",
                        operator_id="sup-l3-01",
                    ),
                    json={"decision": "approved", "reason": "first signoff"},
                )
                assert r_l3_1.status_code == 200
                l3_1_body = r_l3_1.json()
                assert l3_1_body["proposal_status"] == "pending"
                assert l3_1_body["approved_count"] == 1
                assert l3_1_body["required_approvals"] == 2
                assert l3_1_body["resume_job_id"] is None

                # 4. Same supervisor repeating L3 approval -> 409 DUPLICATE_OPERATOR_DECISION
                r_l3_dup = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id + 1,
                        role="l3_supervisor",
                        operator_id="sup-l3-01",
                    ),
                    json={"decision": "approved"},
                )
                assert r_l3_dup.status_code == 409
                assert r_l3_dup.json()["error_code"] == "DUPLICATE_OPERATOR_DECISION"

                # Verify no resume job exists yet for L3 proposal
                async with app.state.agent_pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute(
                        "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = %s",
                        (f"approval_resume:{l3_pid}",),
                    )
                    row = await cur.fetchone()
                    assert row is not None and int(row[0]) == 0

                # 5. 2nd distinct supervisor approves L3 -> approved + atomic resume job
                r_l3_2 = await client.post(
                    f"/internal/hitl/proposals/{l3_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id + 1,
                        role="l3_supervisor",
                        operator_id="sup-l3-02",
                    ),
                    json={"decision": "approved", "reason": "second signoff"},
                )
                assert r_l3_2.status_code == 200
                l3_2_body = r_l3_2.json()
                assert l3_2_body["proposal_status"] == "approved"
                assert l3_2_body["approved_count"] == 2
                assert l3_2_body["resume_job_id"] is not None

            # Verify DB state: jobs, priority=0, message_id IS NULL, and zero raw PII in audit
            async with app.state.agent_pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT delivery_id, job_kind, priority, message_id, redacted_payload
                    FROM audit.agent_jobs
                    WHERE delivery_id = ANY(%s)
                    ORDER BY delivery_id
                    """,
                    ([f"approval_resume:{l2_pid}", f"approval_resume:{l3_pid}"],),
                )
                jobs = await cur.fetchall()
                assert len(jobs) == 2
                for _deliv, kind, prio, msg_id, payload in jobs:
                    assert kind == JOB_KIND_APPROVAL_RESUME
                    assert prio == 0
                    assert msg_id is None
                    assert payload["status"] == "approved"

                # Raw phone number from L2 reason must be redacted in hitl_approvals & audit_events
                await cur.execute(
                    "SELECT comment FROM audit.hitl_approvals WHERE proposal_id = %s",
                    (l2_pid,),
                )
                comment_row = await cur.fetchone()
                assert comment_row is not None
                assert "13800138000" not in str(comment_row[0])
                assert "PII:PHONE_" in str(comment_row[0])
    finally:
        await _cleanup(admin_dsn, proposal_ids=proposal_ids, account_ids=[acct_a, acct_b])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hitl_rejection_expired_and_cross_tenant_404_on_pg16() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    acct_a, acct_b, conv_id = _unique_tenants()
    proposal_ids: list[uuid.UUID] = []

    try:
        rej_pid = await _seed_proposal(
            agent_dsn, account_id=acct_a, conversation_id=conv_id, risk_level="L3"
        )
        exp_pid = await _seed_proposal(
            agent_dsn,
            account_id=acct_a,
            conversation_id=conv_id + 1,
            risk_level="L2",
            expires_at=datetime.now(UTC) - timedelta(minutes=5),
        )
        proposal_ids.extend([rej_pid, exp_pid])

        app = create_app(
            settings=_build_settings(env),
            preload_tokenizer=False,
            clock=lambda: float(FIXED_NOW),
        )
        async with app.router.lifespan_context(app):
            await _assert_current_user_is_agent_app(app.state.agent_pool)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # 1. Cross-tenant access -> 404 without leaking existence
                r_cross = await client.post(
                    f"/internal/hitl/proposals/{rej_pid}/decisions",
                    headers=_headers(
                        account_id=acct_b,
                        conversation_id=conv_id,
                        role="l3_supervisor",
                        operator_id="sup-other-tenant",
                    ),
                    json={"decision": "approved"},
                )
                assert r_cross.status_code == 404
                assert r_cross.json()["error_code"] == "PROPOSAL_NOT_FOUND"

                # 2. Missing proposal -> identical 404
                r_missing = await client.post(
                    f"/internal/hitl/proposals/{uuid.uuid4()}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id,
                        role="l3_supervisor",
                        operator_id="sup-l3-01",
                    ),
                    json={"decision": "approved"},
                )
                assert r_missing.status_code == 404
                assert r_missing.json()["error_code"] == "PROPOSAL_NOT_FOUND"

                # 3. Expired pending proposal -> 409 PROPOSAL_EXPIRED
                r_exp = await client.post(
                    f"/internal/hitl/proposals/{exp_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id + 1,
                        role="l2_operator",
                        operator_id="op-l2-01",
                    ),
                    json={"decision": "approved"},
                )
                assert r_exp.status_code == 409
                assert r_exp.json()["error_code"] == "PROPOSAL_EXPIRED"

                # 4. Rejection immediately transitions to 'rejected' & enqueues approval_resume
                r_rej = await client.post(
                    f"/internal/hitl/proposals/{rej_pid}/decisions",
                    headers=_headers(
                        account_id=acct_a,
                        conversation_id=conv_id,
                        role="l3_supervisor",
                        operator_id="sup-l3-01",
                    ),
                    json={"decision": "rejected", "reason": "insufficient evidence"},
                )
                assert r_rej.status_code == 200
                rej_body = r_rej.json()
                assert rej_body["proposal_status"] == "rejected"
                assert rej_body["resume_job_id"] is not None

            async with app.state.agent_pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s",
                    (rej_pid,),
                )
                row = await cur.fetchone()
                assert row is not None and str(row[0]) == "rejected"

                await cur.execute(
                    """
                    SELECT job_kind, priority, redacted_payload
                    FROM audit.agent_jobs
                    WHERE delivery_id = %s
                    """,
                    (f"approval_resume:{rej_pid}",),
                )
                job_row = await cur.fetchone()
                assert job_row is not None
                assert str(job_row[0]) == JOB_KIND_APPROVAL_RESUME
                assert int(job_row[1]) == 0
                assert job_row[2]["status"] == "rejected"

                # Expired proposal must NOT have any approval_resume job
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = %s",
                    (f"approval_resume:{exp_pid}",),
                )
                exp_job = await cur.fetchone()
                assert exp_job is not None and int(exp_job[0]) == 0
    finally:
        await _cleanup(admin_dsn, proposal_ids=proposal_ids, account_ids=[acct_a, acct_b])
