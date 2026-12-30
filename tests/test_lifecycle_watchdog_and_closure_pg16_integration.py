"""Live PG16 integration tests for 24h HITL watchdog and approval-vs-watchdog race."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.approvals import ApprovalServiceError, record_proposal_decision
from finops_agent.mcp.context import FinOpsContext
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    PGJobQueue,
)
from finops_agent.worker.watchdog import expire_overdue_proposals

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
    account_id = int(raw % 400_000) + 120_000
    conv_target = int((raw >> 24) % 700_000_000) + 5_000_000
    return account_id, conv_target, conv_target + 1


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
    risk_level: str = "L2",
    status: str = "pending",
) -> uuid.UUID:
    proposal_id = uuid.uuid4()
    required_approvals = 2 if risk_level == "L3" else 1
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
                %s, %s, %s, 'ACC-WATCH-01', 'issue_dispute_adjustment',
                %s, %s, 95000, %s, '{}'::jsonb, %s, %s
            )
            """,
            (
                proposal_id,
                account_id,
                conversation_id,
                risk_level,
                required_approvals,
                "d" * 64,
                status,
                expires_at,
            ),
        )
    return proposal_id


async def _cleanup_watchdog_fixtures(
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
            "DELETE FROM audit.agent_jobs WHERE account_id = %s",
            (account_id,),
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_watchdog_expires_overdue_proposals_atomically_and_idempotently() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, conv_1, conv_2 = _unique_account_and_convs()
    proposal_ids: list[uuid.UUID] = []
    now = datetime.now(UTC)

    try:
        overdue_1 = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_1,
            expires_at=now - timedelta(hours=2),
        )
        overdue_2 = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_2,
            expires_at=now - timedelta(minutes=10),
        )
        future_p = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_2,
            expires_at=now + timedelta(hours=12),
        )
        proposal_ids.extend([overdue_1, overdue_2, future_p])

        async with AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=1,
            max_size=4,
            check=AsyncConnectionPool.check_connection,
            kwargs={"autocommit": True},
        ) as pool:
            await _assert_current_user_is_agent_app(pool)
            queue = PGJobQueue(pool)

            # Batch size = 1 expires oldest overdue first
            first_batch = await expire_overdue_proposals(pool, queue, batch_size=1, now=now)
            assert first_batch == [str(overdue_1)]

            second_batch = await expire_overdue_proposals(pool, queue, batch_size=50, now=now)
            assert second_batch == [str(overdue_2)]

            # Idempotent third pass expires nothing
            third_batch = await expire_overdue_proposals(pool, queue, batch_size=50, now=now)
            assert third_batch == []

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT proposal_id, status FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                    (proposal_ids,),
                )
                status_map = {str(r[0]): str(r[1]) for r in await cur.fetchall()}
                assert status_map[str(overdue_1)] == "expired"
                assert status_map[str(overdue_2)] == "expired"
                assert status_map[str(future_p)] == "pending"

                await cur.execute(
                    """
                    SELECT delivery_id, job_kind, priority, message_id
                    FROM audit.agent_jobs
                    WHERE delivery_id = ANY(%s)
                    """,
                    ([f"approval_expire:{overdue_1}", f"approval_expire:{overdue_2}"],),
                )
                expire_jobs = await cur.fetchall()
                assert len(expire_jobs) == 2
                for _deliv, kind, prio, msg_id in expire_jobs:
                    assert kind == JOB_KIND_APPROVAL_EXPIRE
                    assert prio == 0
                    assert msg_id is None

                await cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM audit.audit_events
                    WHERE thread_id = ANY(%s)
                      AND event_type = 'hitl.proposal_expired'
                    """,
                    ([f"conv:{account_id}:{conv_1}", f"conv:{account_id}:{conv_2}"],),
                )
                ev_row = await cur.fetchone()
                assert ev_row is not None and int(ev_row[0]) == 2
    finally:
        await _cleanup_watchdog_fixtures(
            admin_dsn,
            account_id=account_id,
            proposal_ids=proposal_ids,
            thread_ids=[f"conv:{account_id}:{conv_1}", f"conv:{account_id}:{conv_2}"],
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_approval_vs_watchdog_race_serializes_cleanly() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, conv_id, _ = _unique_account_and_convs()
    proposal_ids: list[uuid.UUID] = []
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=5)
    future_watchdog_now = expires_at + timedelta(seconds=5)

    try:
        pid = await _seed_proposal(
            agent_dsn,
            account_id=account_id,
            conversation_id=conv_id,
            expires_at=expires_at,
            risk_level="L2",
        )
        proposal_ids.append(pid)

        async with AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=2,
            max_size=6,
            check=AsyncConnectionPool.check_connection,
            kwargs={"autocommit": True},
        ) as pool:
            await _assert_current_user_is_agent_app(pool)
            queue = PGJobQueue(pool)
            ctx = FinOpsContext(
                account_id=account_id,
                conversation_id=conv_id,
                thread_id=f"conv:{account_id}:{conv_id}",
                job_id=uuid.uuid4(),
                fencing_epoch=1,
                operator_role="l2_operator",
                clearance_level=2,
                ts=FIXED_NOW,
            )

            async def _run_approval() -> str:
                try:
                    res = await record_proposal_decision(
                        pool,
                        queue,
                        ctx=ctx,
                        proposal_id=pid,
                        operator_id="op-race-1",
                        decision="approved",
                        now=now,
                    )
                    return res.proposal_status
                except ApprovalServiceError as exc:
                    return f"conflict:{exc.error_code}"

            async def _run_watchdog() -> list[str]:
                return await expire_overdue_proposals(
                    pool, queue, batch_size=50, now=future_watchdog_now
                )

            approval_outcome, watchdog_expired = await asyncio.gather(
                _run_approval(),
                _run_watchdog(),
            )

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s",
                    (pid,),
                )
                row = await cur.fetchone()
                assert row is not None
                final_status = str(row[0])

                await cur.execute(
                    """
                    SELECT job_kind, delivery_id
                    FROM audit.agent_jobs
                    WHERE account_id = %s AND conversation_id = %s
                    """,
                    (account_id, conv_id),
                )
                jobs = await cur.fetchall()

            assert len(jobs) == 1
            if final_status == "approved":
                assert approval_outcome == "approved"
                assert str(pid) not in watchdog_expired
                assert str(jobs[0][0]) == JOB_KIND_APPROVAL_RESUME
            else:
                assert final_status == "expired"
                assert approval_outcome == "conflict:PROPOSAL_NOT_PENDING"
                assert str(pid) in watchdog_expired
                assert str(jobs[0][0]) == JOB_KIND_APPROVAL_EXPIRE
    finally:
        await _cleanup_watchdog_fixtures(
            admin_dsn,
            account_id=account_id,
            proposal_ids=proposal_ids,
            thread_ids=[f"conv:{account_id}:{conv_id}"],
        )
