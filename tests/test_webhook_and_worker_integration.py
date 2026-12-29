"""Live PG16 integration tests for Chatwoot webhook intake and serialized async worker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import defaultdict
from typing import Any, cast

import httpx
import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.api.webhooks import compute_chatwoot_signature
from finops_agent.config import Settings
from finops_agent.worker import AsyncJobWorker, JobRecord, PGJobQueue

WEBHOOK_SECRET = hashlib.sha256(b"finops-webhook-integration-test").hexdigest()
VALID_ID_CARD = "11010519491231002X"
VALID_BANK_CARD = "6222-0202-0011-2233-453"
VALID_BANK_CARD_PLAIN = "6222020200112233453"
VALID_PHONE = "13800138000"
FW_COMMA = "\uff0c"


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


def _agent_settings(env: _IntegrationEnv, fernet_key: str) -> Settings:
    return Settings(
        APP_ENV="test",
        DATABASE_URL=SecretStr(""),
        POSTGRES_HOST=env.postgres_host,
        POSTGRES_PORT=env.postgres_port,
        POSTGRES_DB=env.agent_db,
        POSTGRES_USER=env.agent_user,
        POSTGRES_PASSWORD=env.agent_password,
        DB_CONNECT_TIMEOUT_SECONDS=3,
        CHATWOOT_WEBHOOK_SECRET=SecretStr(WEBHOOK_SECRET),
        CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS=300,
        PII_VAULT_FERNET_KEY=SecretStr(fernet_key),
    )


def _make_webhook_request(
    *,
    delivery_id: str,
    conversation_id: int,
    message_id: int,
    content: str,
    sender_name: str = "张三",
    account_id: int = 1,
) -> tuple[bytes, dict[str, str]]:
    payload: dict[str, Any] = {
        "event": "message_created",
        "id": message_id,
        "content": content,
        "content_type": "text",
        "message_type": "incoming",
        "private": False,
        "account": {"id": account_id},
        "inbox": {"id": 7},
        "conversation": {"id": conversation_id},
        "sender": {
            "id": 500 + message_id,
            "name": sender_name,
            "contact_type": "customer",
        },
        "content_attributes": {},
        "additional_attributes": {},
    }
    raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ts = int(time.time())
    headers = {
        "Content-Type": "application/json",
        "X-Chatwoot-Timestamp": str(ts),
        "X-Chatwoot-Signature": compute_chatwoot_signature(WEBHOOK_SECRET, ts, raw_body),
        "X-Chatwoot-Delivery": delivery_id,
    }
    return raw_body, headers


async def _cleanup_deliveries(
    admin_dsn: str,
    delivery_ids: list[str],
    session_ids: list[str],
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
        admin_conn.cursor() as cur,
    ):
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
        if session_ids:
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE session_id = ANY(%s)",
                (session_ids,),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_webhook_intake_e2e_redacts_pii_atomically_under_200ms() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 100_000
    delivery_id = f"e2e-pii-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"
    content = (
        f"我是张三{FW_COMMA}身份证 {VALID_ID_CARD}{FW_COMMA}银行卡 {VALID_BANK_CARD}{FW_COMMA}"
        f"手机号 {VALID_PHONE}{FW_COMMA}交易流水 TXN2026122400099881 重复扣款。"
    )

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                # Warm up the connection pool via /healthz before timing intake latency.
                health = await client.get("/healthz")
                assert health.status_code == 200

                raw_body, headers = _make_webhook_request(
                    delivery_id=delivery_id,
                    conversation_id=conversation_id,
                    message_id=101,
                    content=content,
                    sender_name="张三",
                )
                started = time.perf_counter()
                response = await client.post(
                    "/webhooks/chatwoot", content=raw_body, headers=headers
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "enqueued"
        assert body["delivery_id"] == delivery_id
        job_id = uuid.UUID(body["job_id"])
        assert elapsed_ms < 200.0, f"Webhook intake latency {elapsed_ms:.1f}ms exceeded 200ms SLA"

        # Inspect all 3 audit tables as unprivileged agent_app and confirm 0 plaintext PII.
        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT status, account_id, conversation_id, message_id, redacted_payload
                FROM audit.agent_jobs
                WHERE job_id = %s
                """,
                (job_id,),
            )
            job_row = await cur.fetchone()
            assert job_row is not None
            assert job_row[0] == "queued"
            assert job_row[1] == 1
            assert job_row[2] == conversation_id
            assert job_row[3] == 101
            raw_redacted = job_row[4]
            assert isinstance(raw_redacted, dict)
            redacted_payload = cast(dict[str, Any], raw_redacted)
            redacted_content = str(redacted_payload["redacted_content"])
            assert "PII:PERSON_1" in redacted_content
            assert "PII:ID_CARD_1" in redacted_content
            assert "PII:BANK_CARD_1" in redacted_content
            assert "PII:PHONE_1" in redacted_content
            assert "TXN2026122400099881" in redacted_content
            assert "<" not in redacted_content
            assert ">" not in redacted_content
            assert redacted_payload["pii_count"] == 4

            await cur.execute(
                """
                SELECT event_type, actor, thread_id, payload
                FROM audit.audit_events
                WHERE job_id = %s
                """,
                (job_id,),
            )
            event_rows = await cur.fetchall()
            assert len(event_rows) == 1
            assert event_rows[0][0] == "webhook.message_enqueued"
            assert event_rows[0][1] == "chatwoot_webhook"
            assert event_rows[0][2] == session_id

            await cur.execute(
                """
                SELECT placeholder, pii_type, value_hmac, ciphertext
                FROM audit.pii_vault
                WHERE session_id = %s
                """,
                (session_id,),
            )
            vault_rows = await cur.fetchall()
            assert len(vault_rows) == 4

            serialized_all = json.dumps(
                {
                    "job": redacted_payload,
                    "events": [r[3] for r in event_rows],
                    "vault": [(r[0], r[1], r[2], r[3]) for r in vault_rows],
                },
                ensure_ascii=False,
            )
            for secret in (
                "张三",
                VALID_ID_CARD,
                VALID_BANK_CARD,
                VALID_BANK_CARD_PLAIN,
                VALID_PHONE,
            ):
                assert secret not in serialized_all
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_id], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_webhook_concurrent_duplicate_delivery_deduplicates_atomically() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 200_000
    delivery_id = f"dup-race-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"
    raw_body, headers = _make_webhook_request(
        delivery_id=delivery_id,
        conversation_id=conversation_id,
        message_id=202,
        content=f"重复投递测试 手机 {VALID_PHONE}",
    )

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                responses = await asyncio.gather(
                    *[
                        client.post("/webhooks/chatwoot", content=raw_body, headers=headers)
                        for _ in range(5)
                    ]
                )

        assert all(resp.status_code == 200 for resp in responses)
        statuses = [resp.json()["status"] for resp in responses]
        assert statuses.count("enqueued") == 1
        assert statuses.count("duplicate") == 4

        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = %s",
                (delivery_id,),
            )
            assert await cur.fetchone() == (1,)

            await cur.execute(
                """
                SELECT COUNT(*)
                FROM audit.audit_events
                WHERE job_id IN (
                    SELECT job_id FROM audit.agent_jobs WHERE delivery_id = %s
                )
                """,
                (delivery_id,),
            )
            assert await cur.fetchone() == (1,)
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_id], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_workers_serialize_same_conversation_burst_and_parallelize_distinct_conversations() -> (
    None
):
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    base_conv = int(uuid.uuid4().int % 1_000_000_000) + 300_000
    burst_conv = base_conv
    parallel_conv_a = base_conv + 1
    parallel_conv_b = base_conv + 2

    delivery_ids: list[str] = []
    session_ids = [
        f"conv:1:{burst_conv}",
        f"conv:1:{parallel_conv_a}",
        f"conv:1:{parallel_conv_b}",
    ]

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        # Enqueue 5 rapid messages for burst_conv plus 1 each for parallel_conv_a & parallel_conv_b.
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for msg_num in range(1, 6):
                    did = f"burst-{burst_conv}-{msg_num}-{uuid.uuid4()}"
                    delivery_ids.append(did)
                    body, headers = _make_webhook_request(
                        delivery_id=did,
                        conversation_id=burst_conv,
                        message_id=msg_num,
                        content=f"Double-text message #{msg_num}",
                    )
                    resp = await client.post("/webhooks/chatwoot", content=body, headers=headers)
                    assert resp.status_code == 200
                    assert resp.json()["status"] == "enqueued"

                for conv_id, label, msg_id in (
                    (parallel_conv_a, "par-a", 1001),
                    (parallel_conv_b, "par-b", 1002),
                ):
                    did = f"{label}-{conv_id}-{uuid.uuid4()}"
                    delivery_ids.append(did)
                    body, headers = _make_webhook_request(
                        delivery_id=did,
                        conversation_id=conv_id,
                        message_id=msg_id,
                        content=f"Parallel conversation {label}",
                    )
                    resp = await client.post("/webhooks/chatwoot", content=body, headers=headers)
                    assert resp.status_code == 200
                    assert resp.json()["status"] == "enqueued"

        # Instrumentation for strict per-conversation serialization & cross-conversation parallelism.
        active_per_conv: dict[int, int] = defaultdict(int)
        max_active_per_conv: dict[int, int] = defaultdict(int)
        burst_order: list[int] = []
        completed_count = 0
        all_done = asyncio.Event()

        par_a_entered = asyncio.Event()
        par_b_entered = asyncio.Event()
        parallel_overlap_observed = False

        async def handler(job: JobRecord) -> None:
            nonlocal completed_count, parallel_overlap_observed
            conv_id = job.conversation_id
            active_per_conv[conv_id] += 1
            if active_per_conv[conv_id] > max_active_per_conv[conv_id]:
                max_active_per_conv[conv_id] = active_per_conv[conv_id]
            try:
                if conv_id == burst_conv:
                    assert job.message_id is not None
                    burst_order.append(job.message_id)
                    await asyncio.sleep(0.06)
                elif conv_id == parallel_conv_a:
                    par_a_entered.set()
                    try:
                        await asyncio.wait_for(par_b_entered.wait(), timeout=2.0)
                        parallel_overlap_observed = True
                    except TimeoutError:
                        pass
                elif conv_id == parallel_conv_b:
                    par_b_entered.set()
                    try:
                        await asyncio.wait_for(par_a_entered.wait(), timeout=2.0)
                        parallel_overlap_observed = True
                    except TimeoutError:
                        pass
            finally:
                active_per_conv[conv_id] -= 1
                completed_count += 1
                if completed_count >= 7:
                    all_done.set()

        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=2,
            max_size=10,
            open=False,
        )
        await pool.open(wait=True)
        try:
            queue = PGJobQueue(pool)
            workers = [
                AsyncJobWorker(
                    queue,
                    handler,
                    worker_id=f"live-worker-{idx}",
                    concurrency=1,
                    lease_seconds=10,
                    heartbeat_seconds=3,
                    poll_interval_seconds=0.03,
                )
                for idx in range(3)
            ]
            for worker in workers:
                await worker.start()
            try:
                await asyncio.wait_for(all_done.wait(), timeout=15.0)
                # Allow workers to finish persisting complete_job transactions.
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    async with pool.connection() as conn, conn.cursor() as cur:
                        await cur.execute(
                            """
                            SELECT COUNT(*)
                            FROM audit.agent_jobs
                            WHERE delivery_id = ANY(%s)
                              AND status = 'completed'
                            """,
                            (delivery_ids,),
                        )
                        row = await cur.fetchone()
                        if row == (7,):
                            break
                    await asyncio.sleep(0.05)
            finally:
                for worker in workers:
                    await worker.stop()

            assert max_active_per_conv[burst_conv] == 1
            assert burst_order == [1, 2, 3, 4, 5]
            assert parallel_overlap_observed is True

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM audit.agent_jobs
                    WHERE delivery_id = ANY(%s) AND status = 'completed'
                    """,
                    (delivery_ids,),
                )
                assert await cur.fetchone() == (7,)

                await cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM audit.audit_events
                    WHERE event_type = 'worker.job_completed'
                      AND job_id IN (
                          SELECT job_id FROM audit.agent_jobs WHERE delivery_id = ANY(%s)
                      )
                    """,
                    (delivery_ids,),
                )
                assert await cur.fetchone() == (7,)
        finally:
            await pool.close()
    finally:
        await _cleanup_deliveries(admin_dsn, delivery_ids, session_ids)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_zombie_worker_lease_expiry_and_fencing_epoch_anti_split_brain() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 400_000
    delivery_id = f"zombie-fence-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                body, headers = _make_webhook_request(
                    delivery_id=delivery_id,
                    conversation_id=conversation_id,
                    message_id=1,
                    content="Anti-split-brain fencing test",
                )
                resp = await client.post("/webhooks/chatwoot", content=body, headers=headers)
                assert resp.status_code == 200
                expected_job_id = uuid.UUID(resp.json()["job_id"])

        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=1,
            max_size=4,
            open=False,
        )
        await pool.open(wait=True)
        try:
            queue = PGJobQueue(pool)

            # 1. Worker A claims with a short 0.4s lease -> fencing_epoch = 1.
            job_a = await queue.claim_next_job("worker-a", lease_seconds=0.4)
            assert job_a is not None
            assert job_a.job_id == expected_job_id
            assert job_a.fencing_epoch == 1
            assert job_a.lease_owner == "worker-a"
            assert job_a.attempt_count == 1

            # While lease is active, Worker B cannot reclaim.
            assert await queue.claim_next_job("worker-b", lease_seconds=90) is None

            # 2. Wait for Worker A's lease to genuinely expire in PostgreSQL.
            await asyncio.sleep(0.6)

            # 3. Worker B reclaims the expired job -> fencing_epoch = 2.
            job_b = await queue.claim_next_job("worker-b", lease_seconds=90)
            assert job_b is not None
            assert job_b.job_id == expected_job_id
            assert job_b.fencing_epoch == 2
            assert job_b.lease_owner == "worker-b"
            assert job_b.attempt_count == 2

            # 4. Zombie Worker A wakes up with stale fencing_epoch=1 -> ALL mutations rejected.
            assert (
                await queue.renew_lease(
                    expected_job_id,
                    "worker-a",
                    fencing_epoch=1,
                    lease_seconds=90,
                )
                is False
            )
            assert (
                await queue.complete_job(
                    expected_job_id,
                    "worker-a",
                    fencing_epoch=1,
                )
                is False
            )
            assert (
                await queue.fail_job(
                    expected_job_id,
                    "worker-a",
                    fencing_epoch=1,
                    error_message="zombie failure",
                )
                is False
            )

            # Verify Worker B's state is completely untouched.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT status, lease_owner, fencing_epoch
                    FROM audit.agent_jobs
                    WHERE job_id = %s
                    """,
                    (expected_job_id,),
                )
                assert await cur.fetchone() == ("running", "worker-b", 2)

                await cur.execute(
                    """
                    SELECT COUNT(*)
                    FROM audit.audit_events
                    WHERE job_id = %s AND event_type <> 'webhook.message_enqueued'
                    """,
                    (expected_job_id,),
                )
                assert await cur.fetchone() == (0,)

            # 5. Worker B renews and completes with fencing_epoch=2 -> succeeds.
            assert (
                await queue.renew_lease(
                    expected_job_id,
                    "worker-b",
                    fencing_epoch=2,
                    lease_seconds=90,
                )
                is True
            )
            assert (
                await queue.complete_job(
                    expected_job_id,
                    "worker-b",
                    fencing_epoch=2,
                )
                is True
            )

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT status, lease_owner, lease_until, fencing_epoch
                    FROM audit.agent_jobs
                    WHERE job_id = %s
                    """,
                    (expected_job_id,),
                )
                assert await cur.fetchone() == ("completed", None, None, 2)

                await cur.execute(
                    """
                    SELECT event_type, actor
                    FROM audit.audit_events
                    WHERE job_id = %s AND event_type = 'worker.job_completed'
                    """,
                    (expected_job_id,),
                )
                assert await cur.fetchall() == [("worker.job_completed", "worker-b")]
        finally:
            await pool.close()
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_id], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_worker_fail_job_requeues_then_dead_letters_and_redacts_error_pii() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 500_000
    delivery_id = f"dlq-test-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                body, headers = _make_webhook_request(
                    delivery_id=delivery_id,
                    conversation_id=conversation_id,
                    message_id=1,
                    content="Dead-letter test",
                )
                resp = await client.post("/webhooks/chatwoot", content=body, headers=headers)
                assert resp.status_code == 200
                expected_job_id = uuid.UUID(resp.json()["job_id"])

        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=1,
            max_size=4,
            open=False,
        )
        await pool.open(wait=True)
        try:
            queue = PGJobQueue(pool)

            # Attempt 1 fails -> re-queued (< max_attempts=2)
            first = await queue.claim_next_job("worker-err", lease_seconds=30)
            assert first is not None and first.job_id == expected_job_id
            assert (
                await queue.fail_job(
                    first.job_id,
                    "worker-err",
                    first.fencing_epoch,
                    error_message=f"Transient error for phone {VALID_PHONE}",
                    max_attempts=2,
                )
                is True
            )

            # Attempt 2 fails -> dead_letter (== max_attempts=2)
            second = await queue.claim_next_job("worker-err", lease_seconds=30)
            assert second is not None and second.job_id == expected_job_id
            assert second.attempt_count == 2
            assert (
                await queue.fail_job(
                    second.job_id,
                    "worker-err",
                    second.fencing_epoch,
                    error_message=f"Terminal error for phone {VALID_PHONE}",
                    max_attempts=2,
                )
                is True
            )

            # Dead-lettered job is not re-claimed.
            assert await queue.claim_next_job("worker-err", lease_seconds=30) is None

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, last_error FROM audit.agent_jobs WHERE job_id = %s",
                    (expected_job_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                assert row[0] == "dead_letter"
                assert VALID_PHONE not in str(row[1])
                assert "PII:PHONE_1" in str(row[1])

                await cur.execute(
                    """
                    SELECT event_type
                    FROM audit.audit_events
                    WHERE job_id = %s
                    ORDER BY created_at ASC
                    """,
                    (expected_job_id,),
                )
                events = [r[0] for r in await cur.fetchall()]
                assert events == [
                    "webhook.message_enqueued",
                    "worker.job_failed",
                    "worker.job_dead_lettered",
                ]
        finally:
            await pool.close()
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_id], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_poison_pill_expired_running_job_dead_letters_and_unblocks_conversation() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 600_000
    delivery_poison = f"poison-{uuid.uuid4()}"
    delivery_next = f"next-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                body1, headers1 = _make_webhook_request(
                    delivery_id=delivery_poison,
                    conversation_id=conversation_id,
                    message_id=6001,
                    content="Poison pill job",
                )
                r1 = await client.post("/webhooks/chatwoot", content=body1, headers=headers1)
                assert r1.status_code == 200
                poison_job_id = uuid.UUID(r1.json()["job_id"])

                body2, headers2 = _make_webhook_request(
                    delivery_id=delivery_next,
                    conversation_id=conversation_id,
                    message_id=6002,
                    content="Follow-up queued job",
                )
                r2 = await client.post("/webhooks/chatwoot", content=body2, headers=headers2)
                assert r2.status_code == 200
                next_job_id = uuid.UUID(r2.json()["job_id"])

        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=1,
            max_size=4,
            open=False,
        )
        await pool.open(wait=True)
        try:
            queue = PGJobQueue(pool, default_max_attempts=2)

            # Attempt 1 claims poison job with short lease, then crashes (lease expires).
            c1 = await queue.claim_next_job("worker-crash-1", lease_seconds=0.3)
            assert c1 is not None and c1.job_id == poison_job_id and c1.attempt_count == 1
            await asyncio.sleep(0.45)

            # Attempt 2 reclaims poison job (attempt_count == max_attempts == 2), then crashes.
            c2 = await queue.claim_next_job("worker-crash-2", lease_seconds=0.3)
            assert c2 is not None and c2.job_id == poison_job_id and c2.attempt_count == 2
            await asyncio.sleep(0.45)

            # Expired lease cannot be resurrected by renew_lease even before takeover (P1-4).
            assert (
                await queue.renew_lease(
                    poison_job_id,
                    "worker-crash-2",
                    fencing_epoch=c2.fencing_epoch,
                    lease_seconds=30,
                )
                is False
            )

            # Next claim atomically dead-letters poison job AND claims follow-up queued job!
            claimed_next = await queue.claim_next_job("worker-healthy", lease_seconds=30)
            assert claimed_next is not None
            assert claimed_next.job_id == next_job_id
            assert claimed_next.attempt_count == 1
            assert (
                await queue.complete_job(
                    claimed_next.job_id, "worker-healthy", claimed_next.fencing_epoch
                )
                is True
            )

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT status, lease_owner, lease_until, last_error, fencing_epoch
                    FROM audit.agent_jobs
                    WHERE job_id = %s
                    """,
                    (poison_job_id,),
                )
                row = await cur.fetchone()
                assert row == (
                    "dead_letter",
                    None,
                    None,
                    "lease_expired_max_attempts_exceeded",
                    c2.fencing_epoch + 1,
                )

                await cur.execute(
                    """
                    SELECT event_type, actor
                    FROM audit.audit_events
                    WHERE job_id = %s AND event_type = 'worker.job_dead_lettered'
                    """,
                    (poison_job_id,),
                )
                assert await cur.fetchall() == [("worker.job_dead_lettered", "worker-healthy")]
        finally:
            await pool.close()
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_poison, delivery_next], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_multi_account_same_conversation_id_executes_concurrently() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    shared_conv = int(uuid.uuid4().int % 1_000_000_000) + 700_000
    delivery_acct1 = f"acct1-{uuid.uuid4()}"
    delivery_acct2 = f"acct2-{uuid.uuid4()}"
    session_ids = [f"conv:1:{shared_conv}", f"conv:2:{shared_conv}"]

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                for acct_id, did in ((1, delivery_acct1), (2, delivery_acct2)):
                    body, headers = _make_webhook_request(
                        delivery_id=did,
                        conversation_id=shared_conv,
                        message_id=7001,
                        content=f"Account {acct_id} shared conversation",
                        account_id=acct_id,
                    )
                    resp = await client.post("/webhooks/chatwoot", content=body, headers=headers)
                    assert resp.status_code == 200
                    assert resp.json()["status"] == "enqueued"

        acct1_entered = asyncio.Event()
        acct2_entered = asyncio.Event()
        overlap_observed = False

        async def handler(job: JobRecord) -> None:
            nonlocal overlap_observed
            if job.account_id == 1:
                acct1_entered.set()
                await asyncio.wait_for(acct2_entered.wait(), timeout=3.0)
                overlap_observed = True
            elif job.account_id == 2:
                acct2_entered.set()
                await asyncio.wait_for(acct1_entered.wait(), timeout=3.0)
                overlap_observed = True

        pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=2,
            max_size=6,
            open=False,
        )
        await pool.open(wait=True)
        try:
            queue = PGJobQueue(pool)
            worker = AsyncJobWorker(
                queue,
                handler,
                worker_id="multi-acct-worker",
                concurrency=2,
                lease_seconds=10,
                heartbeat_seconds=3,
                poll_interval_seconds=0.02,
            )
            await worker.start()
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    async with pool.connection() as conn, conn.cursor() as cur:
                        await cur.execute(
                            """
                            SELECT COUNT(*)
                            FROM audit.agent_jobs
                            WHERE delivery_id = ANY(%s) AND status = 'completed'
                            """,
                            ([delivery_acct1, delivery_acct2],),
                        )
                        if await cur.fetchone() == (2,):
                            break
                    await asyncio.sleep(0.05)
            finally:
                await worker.stop()

            assert overlap_observed is True
        finally:
            await pool.close()
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_acct1, delivery_acct2], session_ids)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_webhook_replay_with_fresh_delivery_id_deduplicates_on_message_identity() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 800_000
    message_id = int(uuid.uuid4().int % 1_000_000_000) + 800_000
    delivery_first = f"replay-msg-1-{uuid.uuid4()}"
    delivery_second = f"replay-msg-2-{uuid.uuid4()}"
    session_id = f"conv:1:{conversation_id}"

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                body1, headers1 = _make_webhook_request(
                    delivery_id=delivery_first,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    content=f"重放测试 手机 {VALID_PHONE}",
                )
                body2, headers2 = _make_webhook_request(
                    delivery_id=delivery_second,
                    conversation_id=conversation_id,
                    message_id=message_id,
                    content=f"重放测试 手机 {VALID_PHONE}",
                )

                resp1 = await client.post("/webhooks/chatwoot", content=body1, headers=headers1)
                resp2 = await client.post("/webhooks/chatwoot", content=body2, headers=headers2)

        assert resp1.status_code == 200
        assert resp1.json()["status"] == "enqueued"
        assert resp2.status_code == 200
        assert resp2.json() == {"status": "duplicate", "delivery_id": delivery_second}

        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                """
                SELECT COUNT(*)
                FROM audit.agent_jobs
                WHERE account_id = 1 AND message_id = %s AND event_type = 'message_created'
                """,
                (message_id,),
            )
            assert await cur.fetchone() == (1,)

            await cur.execute(
                "SELECT COUNT(*) FROM audit.audit_events WHERE thread_id = %s",
                (session_id,),
            )
            assert await cur.fetchone() == (1,)

            await cur.execute(
                "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                (session_id,),
            )
            assert await cur.fetchone() == (1,)
    finally:
        await _cleanup_deliveries(admin_dsn, [delivery_first, delivery_second], [session_id])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_webhook_concurrent_opposite_order_pii_deliveries_have_zero_deadlocks() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")

    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 900_000
    base_msg_id = int(uuid.uuid4().int % 1_000_000_000) + 900_000
    session_id = f"conv:1:{conversation_id}"
    delivery_ids: list[str] = []
    requests: list[tuple[bytes, dict[str, str]]] = []

    for idx in range(10):
        did = f"pii-race-{idx}-{uuid.uuid4()}"
        delivery_ids.append(did)
        if idx % 2 == 0:
            content = f"身份证 {VALID_ID_CARD} 手机 {VALID_PHONE} 卡号 {VALID_BANK_CARD}"
        else:
            content = f"卡号 {VALID_BANK_CARD} 手机 {VALID_PHONE} 身份证 {VALID_ID_CARD}"
        requests.append(
            _make_webhook_request(
                delivery_id=did,
                conversation_id=conversation_id,
                message_id=base_msg_id + idx,
                content=content,
            )
        )

    app = create_app(settings=_agent_settings(env, fernet_key))
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://testserver"
            ) as client:
                responses = await asyncio.gather(
                    *[
                        client.post("/webhooks/chatwoot", content=raw_body, headers=headers)
                        for raw_body, headers in requests
                    ]
                )

        assert all(resp.status_code == 200 for resp in responses)
        assert all(resp.json()["status"] == "enqueued" for resp in responses)

        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT COUNT(*) FROM audit.agent_jobs WHERE delivery_id = ANY(%s)",
                (delivery_ids,),
            )
            assert await cur.fetchone() == (10,)

            await cur.execute(
                "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                (session_id,),
            )
            assert await cur.fetchone() == (3,)
    finally:
        await _cleanup_deliveries(admin_dsn, delivery_ids, [session_id])
