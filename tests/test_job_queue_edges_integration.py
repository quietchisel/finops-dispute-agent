"""Edge-case PG16 integration tests for job queue FIFO backoff, validation, and control jobs."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg.pq import TransactionStatus
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.worker import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    PGJobQueue,
)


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


def _unique_account_and_convs(count: int = 3) -> tuple[int, list[int]]:
    raw = uuid.uuid4().int
    account_id = int(raw % 500_000) + 40_000
    base_conv = int((raw >> 24) % 800_000_000) + 3_000_000
    return account_id, [base_conv + idx for idx in range(count)]


async def _insert_chatwoot_job(
    dsn: str,
    *,
    delivery_id: str,
    account_id: int,
    conversation_id: int,
    message_id: int,
    created_at: datetime | None = None,
) -> uuid.UUID:
    async with (
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO audit.agent_jobs (
                delivery_id, account_id, conversation_id, message_id,
                event_type, status, payload_sha256, redacted_payload, created_at
            )
            VALUES (
                %s, %s, %s, %s, 'message_created', 'queued', %s, '{}'::jsonb, COALESCE(%s, NOW())
            )
            RETURNING job_id
            """,
            (delivery_id, account_id, conversation_id, message_id, "f" * 64, created_at),
        )
        row = await cur.fetchone()
        assert row is not None
        raw_id = row[0]
        return raw_id if isinstance(raw_id, uuid.UUID) else uuid.UUID(str(raw_id))


async def _insert_pending_proposal(dsn: str, *, account_id: int, conversation_id: int) -> uuid.UUID:
    proposal_id = uuid.uuid4()
    expires_at = datetime.now(UTC) + timedelta(hours=24)
    async with (
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn,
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
                %s, %s, %s, 'acct_core_edge_001', 'issue_dispute_adjustment',
                'L2', 1, 12000, %s, '{"reason": "edge-test"}'::jsonb, 'pending', %s
            )
            """,
            (proposal_id, account_id, conversation_id, "a" * 64, expires_at),
        )
    return proposal_id


async def _cleanup_fixtures(
    admin_dsn: str, *, delivery_ids: list[str], proposal_ids: list[uuid.UUID]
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
        if delivery_ids:
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE job_id IN "
                "(SELECT job_id FROM audit.agent_jobs WHERE delivery_id = ANY(%s))",
                (delivery_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE delivery_id = ANY(%s)", (delivery_ids,)
            )


class _FailingAuditCursor:
    """Thin cursor proxy raising on audit.audit_events INSERT to verify real PG rollback."""

    def __init__(self, real_cursor: Any) -> None:
        self._real = real_cursor

    async def execute(self, query: Any, params: Any = None) -> Any:
        if isinstance(query, str) and "INSERT INTO audit.audit_events" in query:
            raise RuntimeError("simulated_audit_insert_failure")
        return await self._real.execute(query, params)

    async def fetchone(self) -> Any:
        return await self._real.fetchone()


class _FailingAuditConnProxy:
    """Delegates real PG transactions while injecting a failure on the second INSERT."""

    def __init__(self, real_conn: psycopg.AsyncConnection[Any]) -> None:
        self._real = real_conn

    @property
    def info(self) -> Any:
        return self._real.info

    def transaction(self) -> Any:
        return self._real.transaction()

    @asynccontextmanager
    async def cursor(self) -> AsyncGenerator[_FailingAuditCursor, None]:
        async with self._real.cursor() as cur:
            yield _FailingAuditCursor(cur)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_backoff_blocks_same_conv_overtaking_preserves_fifo_and_unblocks_other_conv() -> None:
    admin_dsn, agent_dsn = _load_dsns()
    account_id, convs = _unique_account_and_convs(3)
    conv_ctrl, conv_fifo, conv_other = convs[0], convs[1], convs[2]

    deliv_ctrl = f"fifo-ctrl-{uuid.uuid4()}"
    deliv_ctrl_msg = f"fifo-ctrl-msg-{uuid.uuid4()}"
    deliv_m1 = f"fifo-m1-{uuid.uuid4()}"
    deliv_m2 = f"fifo-m2-{uuid.uuid4()}"
    deliv_other = f"fifo-other-{uuid.uuid4()}"
    delivery_ids = [deliv_ctrl, deliv_ctrl_msg, deliv_m1, deliv_m2, deliv_other]
    now = datetime.now(UTC)

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool, default_max_attempts=3)

            # Part A: backing-off approval_resume (priority=0) blocks normal msg on same conv.
            ctrl_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_ctrl,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=deliv_ctrl,
            )
            assert ctrl_id is not None
            msg_behind_ctrl = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_ctrl_msg,
                account_id=account_id,
                conversation_id=conv_ctrl,
                message_id=601,
                created_at=now - timedelta(seconds=10),
            )
            claimed_ctrl = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_ctrl is not None and claimed_ctrl.job_id == ctrl_id
            assert (
                await queue.fail_job(
                    claimed_ctrl.job_id,
                    "worker-fifo",
                    claimed_ctrl.fencing_epoch,
                    "transient resume timeout",
                    retry_delay_seconds=0.8,
                )
                is True
            )

            # Normal message on conv_ctrl MUST NOT overtake backing-off approval_resume.
            assert await queue.claim_next_job("worker-fifo", lease_seconds=30) is None

            # Cross-conversation job is NOT blocked by backing-off conv_ctrl.
            other_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_other,
                account_id=account_id,
                conversation_id=conv_other,
                message_id=602,
            )
            claimed_other = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_other is not None and claimed_other.job_id == other_id
            await queue.complete_job(
                claimed_other.job_id, "worker-fifo", claimed_other.fencing_epoch
            )

            await asyncio.sleep(0.9)
            claimed_ctrl_2 = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_ctrl_2 is not None and claimed_ctrl_2.job_id == ctrl_id
            await queue.complete_job(
                claimed_ctrl_2.job_id, "worker-fifo", claimed_ctrl_2.fencing_epoch
            )
            claimed_behind = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_behind is not None and claimed_behind.job_id == msg_behind_ctrl
            await queue.complete_job(
                claimed_behind.job_id, "worker-fifo", claimed_behind.fencing_epoch
            )

            # Part B: backing-off M1 blocks newer M2 in the same conversation (strict FIFO).
            m1_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_m1,
                account_id=account_id,
                conversation_id=conv_fifo,
                message_id=611,
                created_at=now - timedelta(seconds=5),
            )
            m2_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_m2,
                account_id=account_id,
                conversation_id=conv_fifo,
                message_id=612,
                created_at=now,
            )
            claimed_m1 = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_m1 is not None and claimed_m1.job_id == m1_id
            assert (
                await queue.fail_job(
                    claimed_m1.job_id,
                    "worker-fifo",
                    claimed_m1.fencing_epoch,
                    "transient m1 error",
                    retry_delay_seconds=0.8,
                )
                is True
            )

            # M2 must wait in FIFO order while M1 is backing off.
            assert await queue.claim_next_job("worker-fifo", lease_seconds=30) is None

            await asyncio.sleep(0.9)
            claimed_m1_retry = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_m1_retry is not None and claimed_m1_retry.job_id == m1_id
            await queue.complete_job(
                claimed_m1_retry.job_id, "worker-fifo", claimed_m1_retry.fencing_epoch
            )
            claimed_m2 = await queue.claim_next_job("worker-fifo", lease_seconds=30)
            assert claimed_m2 is not None and claimed_m2.job_id == m2_id
            await queue.complete_job(claimed_m2.job_id, "worker-fifo", claimed_m2.fencing_epoch)
    finally:
        await _cleanup_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=[])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_time_param_validation_dead_letter_and_expired_running_with_pending_proposal() -> (
    None
):
    admin_dsn, agent_dsn = _load_dsns()
    account_id, convs = _unique_account_and_convs(2)
    conv_dlq, conv_expired = convs[0], convs[1]

    deliv_dlq = f"edge-dlq-{uuid.uuid4()}"
    deliv_exp = f"edge-exp-pending-{uuid.uuid4()}"
    delivery_ids = [deliv_dlq, deliv_exp]
    proposal_ids: list[uuid.UUID] = []

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            bad_leases: list[Any] = [
                True,
                False,
                0,
                -1,
                float("nan"),
                float("inf"),
                float("-inf"),
                86401.0,
            ]
            for bad in bad_leases:
                with pytest.raises(ValueError):
                    PGJobQueue(pool, default_lease_seconds=bad)

            queue = PGJobQueue(pool, default_max_attempts=2)
            dummy_id = uuid.uuid4()
            for bad in bad_leases:
                with pytest.raises(ValueError):
                    await queue.claim_next_job("worker-val", lease_seconds=bad)
                with pytest.raises(ValueError):
                    await queue.renew_lease(dummy_id, "worker-val", 1, lease_seconds=bad)

            bad_delays: list[Any] = [
                True,
                False,
                -0.1,
                -1,
                float("nan"),
                float("inf"),
                float("-inf"),
                86401.0,
            ]
            for bad in bad_delays:
                with pytest.raises(ValueError):
                    await queue.fail_job(dummy_id, "worker-val", 1, "err", retry_delay_seconds=bad)

            # fail_job transitions directly to dead_letter once attempt_count reaches max_attempts.
            dlq_job_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_dlq,
                account_id=account_id,
                conversation_id=conv_dlq,
                message_id=701,
            )
            j1 = await queue.claim_next_job("worker-dlq", lease_seconds=30)
            assert j1 is not None and j1.job_id == dlq_job_id
            assert (
                await queue.fail_job(
                    j1.job_id,
                    "worker-dlq",
                    j1.fencing_epoch,
                    "fatal error",
                    max_attempts=1,
                    retry_delay_seconds=60.0,
                )
                is True
            )
            assert await queue.claim_next_job("worker-dlq", lease_seconds=30) is None
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM audit.agent_jobs WHERE job_id = %s", (dlq_job_id,)
                )
                assert await cur.fetchone() == ("dead_letter",)
                await cur.execute(
                    "SELECT event_type FROM audit.audit_events WHERE job_id = %s", (dlq_job_id,)
                )
                assert await cur.fetchone() == ("worker.job_dead_lettered",)

            # Expired running chatwoot_message + pending proposal converges via max_attempts.
            exp_job_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_exp,
                account_id=account_id,
                conversation_id=conv_expired,
                message_id=702,
            )
            c1 = await queue.claim_next_job("worker-exp-1", lease_seconds=0.3)
            assert c1 is not None and c1.job_id == exp_job_id and c1.attempt_count == 1

            prop_id = await _insert_pending_proposal(
                agent_dsn, account_id=account_id, conversation_id=conv_expired
            )
            proposal_ids.append(prop_id)

            await asyncio.sleep(0.4)
            c2 = await queue.claim_next_job("worker-exp-2", lease_seconds=0.3)
            assert c2 is not None and c2.job_id == exp_job_id and c2.attempt_count == 2

            await asyncio.sleep(0.4)
            assert await queue.claim_next_job("worker-exp-3", lease_seconds=30) is None
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, attempt_count, last_error "
                    "FROM audit.agent_jobs WHERE job_id = %s",
                    (exp_job_id,),
                )
                assert await cur.fetchone() == (
                    "dead_letter",
                    2,
                    "lease_expired_max_attempts_exceeded",
                )
    finally:
        await _cleanup_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=proposal_ids)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enqueue_control_job_contract_redaction_timezone_and_idle_conn_atomicity() -> None:
    admin_dsn, agent_dsn = _load_dsns()
    account_id, convs = _unique_account_and_convs(1)
    conv_id = convs[0]

    deliv_redacted = f"ctrl-redact-{uuid.uuid4()}"
    deliv_commit = f"ctrl-commit-{uuid.uuid4()}"
    deliv_rollback = f"ctrl-rollback-{uuid.uuid4()}"
    delivery_ids = [deliv_redacted, deliv_commit, deliv_rollback]

    sample_phone = "13812345678"
    sample_card = "6222021234567890128"

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=2, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)

            # Missing delivery_id raises TypeError; blank/None delivery_id raises ValueError.
            with pytest.raises(TypeError):
                await cast(Any, queue.enqueue_control_job)(
                    account_id=account_id,
                    conversation_id=conv_id,
                    job_kind=JOB_KIND_APPROVAL_RESUME,
                )
            for bad_deliv in ("", "   ", None):
                with pytest.raises(ValueError):
                    await queue.enqueue_control_job(
                        account_id=account_id,
                        conversation_id=conv_id,
                        job_kind=JOB_KIND_APPROVAL_RESUME,
                        delivery_id=cast(Any, bad_deliv),
                    )

            # Naive datetime for available_at must raise ValueError.
            with pytest.raises(ValueError, match="timezone-aware"):
                await queue.enqueue_control_job(
                    account_id=account_id,
                    conversation_id=conv_id,
                    job_kind=JOB_KIND_APPROVAL_EXPIRE,
                    delivery_id=f"ctrl-naive-{uuid.uuid4()}",
                    available_at=datetime(2026, 12, 29, 12, 0, 0),
                )

            # Nested PII strings are redacted while preserving non-string numbers/booleans/None.
            redacted_job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=deliv_redacted,
                payload={
                    "note": f"客户手机 {sample_phone}",
                    "nested": {
                        "cards": [f"卡号 {sample_card}", 42, True, False, None, 3.5],
                        "approved": True,
                        "amount_cents": 15000,
                    },
                },
                available_at=datetime.now(UTC) + timedelta(seconds=60),
            )
            assert redacted_job_id is not None

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT redacted_payload FROM audit.agent_jobs WHERE job_id = %s",
                    (redacted_job_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                stored = cast(dict[str, Any], row[0])
                serialized = str(stored)
                assert sample_phone not in serialized
                assert sample_card not in serialized
                assert "PII:PHONE_" in stored["note"]
                nested = cast(dict[str, Any], stored["nested"])
                cards = cast(list[Any], nested["cards"])
                assert "PII:BANK_CARD_" in str(cards[0])
                assert cards[1:] == [42, True, False, None, 3.5]
                assert nested["approved"] is True and nested["amount_cents"] == 15000

            # External IDLE autocommit=True connection commits both tables atomically...
            async with await psycopg.AsyncConnection.connect(
                agent_dsn, autocommit=True
            ) as ext_conn:
                assert ext_conn.info.transaction_status == TransactionStatus.IDLE
                committed_id = await queue.enqueue_control_job(
                    account_id=account_id,
                    conversation_id=conv_id,
                    job_kind=JOB_KIND_APPROVAL_RESUME,
                    delivery_id=deliv_commit,
                    conn=ext_conn,
                )
                assert committed_id is not None
                assert ext_conn.info.transaction_status == TransactionStatus.IDLE

                # ...and rolls back audit.agent_jobs if audit.audit_events INSERT fails.
                failing_proxy = _FailingAuditConnProxy(ext_conn)
                with pytest.raises(RuntimeError, match="simulated_audit_insert_failure"):
                    await queue.enqueue_control_job(
                        account_id=account_id,
                        conversation_id=conv_id,
                        job_kind=JOB_KIND_APPROVAL_EXPIRE,
                        delivery_id=deliv_rollback,
                        conn=cast(Any, failing_proxy),
                    )
                assert ext_conn.info.transaction_status == TransactionStatus.IDLE

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = %s",
                    (deliv_commit,),
                )
                assert await cur.fetchone() == (1,)
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.audit_events WHERE job_id = %s",
                    (committed_id,),
                )
                assert await cur.fetchone() == (1,)
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = %s",
                    (deliv_rollback,),
                )
                assert await cur.fetchone() == (0,)
    finally:
        await _cleanup_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=[])
