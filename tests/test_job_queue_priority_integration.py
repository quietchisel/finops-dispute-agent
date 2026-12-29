"""Live PG16 integration tests for job queue priority, HITL deferral, and backoff."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.worker import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    JOB_KIND_CHATWOOT_MESSAGE,
    PGJobQueue,
)


class _IntegrationEnv(BaseSettings):
    """Test-only settings loader reading CI env vars or local .env."""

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


def _conninfo(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


def _unique_account_and_convs(count: int = 3) -> tuple[int, list[int]]:
    raw = uuid.uuid4().int
    account_id = int(raw % 500_000) + 20_000
    base_conv = int((raw >> 24) % 800_000_000) + 1_000_000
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
            (delivery_id, account_id, conversation_id, message_id, "b" * 64, created_at),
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
                %s, %s, %s, 'acct_core_001', 'issue_dispute_adjustment',
                'L2', 1, 10000, %s, '{"reason": "test"}'::jsonb, 'pending', %s
            )
            """,
            (proposal_id, account_id, conversation_id, "c" * 64, expires_at),
        )
    return proposal_id


async def _cleanup_queue_fixtures(
    admin_dsn: str, *, delivery_ids: list[str], proposal_ids: list[uuid.UUID]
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
        if delivery_ids:
            await cur.execute(
                """
                DELETE FROM audit.audit_events
                WHERE job_id IN (
                    SELECT job_id FROM audit.agent_jobs WHERE delivery_id = ANY(%s)
                )
                """,
                (delivery_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE delivery_id = ANY(%s)",
                (delivery_ids,),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_partial_unique_index_and_check_constraints_on_agent_jobs() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, convs = _unique_account_and_convs(1)
    conv_id = convs[0]

    delivery_msg_1 = f"uniq-msg-1-{uuid.uuid4()}"
    delivery_msg_dup = f"uniq-msg-dup-{uuid.uuid4()}"
    delivery_ctrl_1 = f"ctrl-resume-1-{uuid.uuid4()}"
    delivery_ctrl_2 = f"ctrl-resume-2-{uuid.uuid4()}"
    delivery_ids = [delivery_msg_1, delivery_msg_dup, delivery_ctrl_1, delivery_ctrl_2]

    try:
        await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=delivery_msg_1,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=501,
        )
        with pytest.raises(psycopg.errors.UniqueViolation) as exc_info:
            await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=delivery_msg_dup,
                account_id=account_id,
                conversation_id=conv_id,
                message_id=501,
            )
        assert exc_info.value.diag.constraint_name == "uq_agent_jobs_message_event"

        # Multiple NULL-message_id control jobs with identical event_type coexist cleanly.
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=2, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            ctrl_id_1 = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                payload={"proposal_id": str(uuid.uuid4()), "decision": "approved"},
                delivery_id=delivery_ctrl_1,
                event_type="approval_resume",
            )
            ctrl_id_2 = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                payload={"proposal_id": str(uuid.uuid4()), "decision": "approved"},
                delivery_id=delivery_ctrl_2,
                event_type="approval_resume",
            )
            assert ctrl_id_1 is not None and ctrl_id_2 is not None and ctrl_id_1 != ctrl_id_2

            dup_ctrl = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=delivery_ctrl_1,
            )
            assert dup_ctrl is None

        invalid_rows: list[tuple[str, int | None, str, int]] = [
            ("unknown_kind", 701, "message_created", 10),
            (JOB_KIND_CHATWOOT_MESSAGE, 702, "message_created", -1),
            (JOB_KIND_CHATWOOT_MESSAGE, None, "message_created", 10),
            (JOB_KIND_APPROVAL_RESUME, 703, "approval_resume", 0),
            (JOB_KIND_APPROVAL_RESUME, None, "approval_resume", 10),
            (JOB_KIND_APPROVAL_EXPIRE, None, "approval_expire", 1),
        ]
        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
            for idx, (job_kind, msg_id, event_type, priority) in enumerate(invalid_rows):
                with pytest.raises(psycopg.errors.CheckViolation):
                    async with conn.cursor() as cur:
                        await cur.execute(
                            """
                            INSERT INTO audit.agent_jobs (
                                delivery_id, account_id, conversation_id, message_id,
                                event_type, job_kind, priority, status, payload_sha256
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, 'queued', %s)
                            """,
                            (
                                f"bad-chk-{idx}-{uuid.uuid4()}",
                                account_id,
                                conv_id,
                                msg_id,
                                event_type,
                                job_kind,
                                priority,
                                "d" * 64,
                            ),
                        )
    finally:
        await _cleanup_queue_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=[])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pending_proposal_defers_messages_allows_control_jobs_and_blocks_overlap() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, convs = _unique_account_and_convs(2)
    conv_paused, conv_other = convs[0], convs[1]
    other_account_id = account_id + 1

    deliv_paused_msg = f"defer-paused-{uuid.uuid4()}"
    deliv_other_conv = f"defer-other-conv-{uuid.uuid4()}"
    deliv_other_acct = f"defer-other-acct-{uuid.uuid4()}"
    deliv_resume = f"defer-resume-{uuid.uuid4()}"
    deliv_expire = f"defer-expire-{uuid.uuid4()}"
    delivery_ids = [
        deliv_paused_msg,
        deliv_other_conv,
        deliv_other_acct,
        deliv_resume,
        deliv_expire,
    ]
    proposal_ids: list[uuid.UUID] = []

    try:
        proposal_id = await _insert_pending_proposal(
            agent_dsn, account_id=account_id, conversation_id=conv_paused
        )
        proposal_ids.append(proposal_id)

        paused_job_id = await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=deliv_paused_msg,
            account_id=account_id,
            conversation_id=conv_paused,
            message_id=101,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)

            # Normal message on paused conversation stays queued while proposal is pending.
            assert await queue.claim_next_job("worker-1", lease_seconds=60) is None

            # Messages on a different conversation OR different account are NOT deferred.
            other_conv_job = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_other_conv,
                account_id=account_id,
                conversation_id=conv_other,
                message_id=102,
            )
            other_acct_job = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_other_acct,
                account_id=other_account_id,
                conversation_id=conv_paused,
                message_id=103,
            )
            claimed_1 = await queue.claim_next_job("worker-1", lease_seconds=60)
            claimed_2 = await queue.claim_next_job("worker-2", lease_seconds=60)
            assert claimed_1 is not None and claimed_2 is not None
            assert {claimed_1.job_id, claimed_2.job_id} == {other_conv_job, other_acct_job}
            await queue.complete_job(claimed_1.job_id, "worker-1", claimed_1.fencing_epoch)
            await queue.complete_job(claimed_2.job_id, "worker-2", claimed_2.fencing_epoch)

            # approval_resume (priority=0) is NOT blocked by pending proposal.
            resume_job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_paused,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                payload={"proposal_id": str(proposal_id)},
                delivery_id=deliv_resume,
            )
            assert resume_job_id is not None

            claimed_resume = await queue.claim_next_job("worker-1", lease_seconds=60)
            assert claimed_resume is not None
            assert claimed_resume.job_id == resume_job_id
            assert claimed_resume.job_kind == JOB_KIND_APPROVAL_RESUME
            assert claimed_resume.priority == 0 and claimed_resume.message_id is None

            # Running job still enforces strict per-conversation serialization against control jobs.
            expire_job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_paused,
                job_kind=JOB_KIND_APPROVAL_EXPIRE,
                payload={"proposal_id": str(proposal_id)},
                delivery_id=deliv_expire,
            )
            assert expire_job_id is not None
            assert await queue.claim_next_job("worker-2", lease_seconds=60) is None

            await queue.complete_job(
                claimed_resume.job_id, "worker-1", claimed_resume.fencing_epoch
            )
            claimed_expire = await queue.claim_next_job("worker-2", lease_seconds=60)
            assert claimed_expire is not None and claimed_expire.job_id == expire_job_id
            await queue.complete_job(
                claimed_expire.job_id, "worker-2", claimed_expire.fencing_epoch
            )
            assert await queue.claim_next_job("worker-1", lease_seconds=60) is None

            # Transition proposal out of pending -> deferred chatwoot_message is now eligible.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "UPDATE audit.hitl_proposals SET status = 'approved' WHERE proposal_id = %s",
                    (proposal_id,),
                )
            claimed_msg = await queue.claim_next_job("worker-1", lease_seconds=60)
            assert claimed_msg is not None and claimed_msg.job_id == paused_job_id
            assert claimed_msg.job_kind == JOB_KIND_CHATWOOT_MESSAGE
            assert claimed_msg.priority == 10 and claimed_msg.message_id == 101
            await queue.complete_job(claimed_msg.job_id, "worker-1", claimed_msg.fencing_epoch)
    finally:
        await _cleanup_queue_fixtures(
            admin_dsn, delivery_ids=delivery_ids, proposal_ids=proposal_ids
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_priority_zero_preempts_older_priority_ten_same_and_cross_conversation() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, convs = _unique_account_and_convs(3)
    conv_same, conv_low, conv_high = convs[0], convs[1], convs[2]

    deliv_same_low = f"prio-same-low-{uuid.uuid4()}"
    deliv_same_high = f"prio-same-high-{uuid.uuid4()}"
    deliv_cross_low = f"prio-cross-low-{uuid.uuid4()}"
    deliv_cross_high = f"prio-cross-high-{uuid.uuid4()}"
    delivery_ids = [deliv_same_low, deliv_same_high, deliv_cross_low, deliv_cross_high]
    earlier = datetime.now(UTC) - timedelta(seconds=30)

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)

            # Same conversation: newer priority=0 preempts older priority=10.
            same_low_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_same_low,
                account_id=account_id,
                conversation_id=conv_same,
                message_id=201,
                created_at=earlier,
            )
            same_high_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_same,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=deliv_same_high,
            )
            assert same_high_id is not None

            first = await queue.claim_next_job("worker-prio", lease_seconds=60)
            assert first is not None and first.job_id == same_high_id and first.priority == 0
            await queue.complete_job(first.job_id, "worker-prio", first.fencing_epoch)

            second = await queue.claim_next_job("worker-prio", lease_seconds=60)
            assert second is not None and second.job_id == same_low_id and second.priority == 10
            await queue.complete_job(second.job_id, "worker-prio", second.fencing_epoch)

            # Cross conversation: newer priority=0 on conv_high preempts older priority=10 on conv_low.
            cross_low_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_cross_low,
                account_id=account_id,
                conversation_id=conv_low,
                message_id=202,
                created_at=earlier,
            )
            cross_high_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_high,
                job_kind=JOB_KIND_APPROVAL_EXPIRE,
                delivery_id=deliv_cross_high,
            )
            assert cross_high_id is not None

            cross_first = await queue.claim_next_job("worker-prio", lease_seconds=60)
            assert cross_first is not None and cross_first.job_id == cross_high_id
            assert cross_first.priority == 0 and cross_first.conversation_id == conv_high
            await queue.complete_job(cross_first.job_id, "worker-prio", cross_first.fencing_epoch)

            cross_second = await queue.claim_next_job("worker-prio", lease_seconds=60)
            assert cross_second is not None and cross_second.job_id == cross_low_id
            assert cross_second.priority == 10 and cross_second.conversation_id == conv_low
            await queue.complete_job(cross_second.job_id, "worker-prio", cross_second.fencing_epoch)
    finally:
        await _cleanup_queue_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=[])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_fail_job_backoff_available_at_cooldown_and_immediate_zero_delay() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id, convs = _unique_account_and_convs(2)
    conv_backoff, conv_ready = convs[0], convs[1]

    deliv_backoff = f"backoff-a-{uuid.uuid4()}"
    deliv_ready = f"backoff-b-{uuid.uuid4()}"
    delivery_ids = [deliv_backoff, deliv_ready]

    try:
        backoff_job_id = await _insert_chatwoot_job(
            agent_dsn,
            delivery_id=deliv_backoff,
            account_id=account_id,
            conversation_id=conv_backoff,
            message_id=301,
        )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool, default_max_attempts=4)

            claimed_1 = await queue.claim_next_job("worker-backoff", lease_seconds=30)
            assert claimed_1 is not None and claimed_1.job_id == backoff_job_id
            assert claimed_1.attempt_count == 1

            failed_ok = await queue.fail_job(
                claimed_1.job_id,
                "worker-backoff",
                claimed_1.fencing_epoch,
                "transient upstream timeout",
                retry_delay_seconds=0.8,
            )
            assert failed_ok is True
            assert await queue.claim_next_job("worker-backoff", lease_seconds=30) is None

            ready_job_id = await _insert_chatwoot_job(
                agent_dsn,
                delivery_id=deliv_ready,
                account_id=account_id,
                conversation_id=conv_ready,
                message_id=302,
            )
            claimed_ready = await queue.claim_next_job("worker-backoff", lease_seconds=30)
            assert claimed_ready is not None and claimed_ready.job_id == ready_job_id
            await queue.complete_job(
                claimed_ready.job_id, "worker-backoff", claimed_ready.fencing_epoch
            )

            await asyncio.sleep(0.9)
            claimed_2 = await queue.claim_next_job("worker-backoff", lease_seconds=30)
            assert claimed_2 is not None and claimed_2.job_id == backoff_job_id
            assert claimed_2.attempt_count == 2 and claimed_2.fencing_epoch == 2

            # Default retry_delay_seconds=0.0 makes the job immediately eligible again.
            assert (
                await queue.fail_job(
                    claimed_2.job_id,
                    "worker-backoff",
                    claimed_2.fencing_epoch,
                    "immediate retry error",
                )
                is True
            )
            claimed_3 = await queue.claim_next_job("worker-backoff", lease_seconds=30)
            assert claimed_3 is not None and claimed_3.job_id == backoff_job_id
            assert claimed_3.attempt_count == 3
            await queue.complete_job(claimed_3.job_id, "worker-backoff", claimed_3.fencing_epoch)
    finally:
        await _cleanup_queue_fixtures(admin_dsn, delivery_ids=delivery_ids, proposal_ids=[])
