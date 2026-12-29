"""Unit tests for Chatwoot webhook verification, echo filtering, and worker fencing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from finops_agent.api.app import create_app
from finops_agent.api.health import EXPECTED_SCHEMAS, DatabaseHealth
from finops_agent.api.webhooks import (
    ParsedChatwootMessage,
    WebhookIntakeResult,
    compute_chatwoot_signature,
)
from finops_agent.config import Settings
from finops_agent.privacy import PIIVault, PrivacyError
from finops_agent.worker import AsyncJobWorker, JobRecord, PGJobQueue

WEBHOOK_SECRET = hashlib.sha256(b"finops-webhook-unit-test").hexdigest()
FIXED_NOW = 1_766_568_000.0


def _fernet_key() -> str:
    return Fernet.generate_key().decode("ascii")


def _sample_contact_payload(**overrides: Any) -> dict[str, Any]:
    """Build a verified Chatwoot v4.21.0-ce incoming message payload.

    Matches ``Contact#webhook_data`` where ``sender`` omits ``type`` and emits
    ``contact_type`` instead.
    """
    payload: dict[str, Any] = {
        "event": "message_created",
        "id": 1001,
        "content": "我想申诉昨天的一笔扣费",
        "content_type": "text",
        "message_type": "incoming",
        "private": False,
        "account": {"id": 1, "name": "FinOps Demo"},
        "inbox": {"id": 2, "name": "Web Widget"},
        "conversation": {"id": 42},
        "sender": {
            "id": 77,
            "name": "张三",
            "contact_type": "customer",
        },
        "content_attributes": {},
        "additional_attributes": {},
    }
    payload.update(overrides)
    return payload


def _signed_headers(
    raw_body: bytes,
    *,
    secret: str = WEBHOOK_SECRET,
    timestamp: int | str = int(FIXED_NOW),
    delivery_id: str | None = "deliv-001",
    signature_override: str | None = None,
) -> dict[str, str]:
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "X-Chatwoot-Timestamp": str(timestamp),
        "X-Chatwoot-Signature": (
            signature_override
            if signature_override is not None
            else compute_chatwoot_signature(secret, timestamp, raw_body)
        ),
    }
    if delivery_id is not None:
        headers["X-Chatwoot-Delivery"] = delivery_id
    return headers


def _make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "CHATWOOT_WEBHOOK_SECRET": SecretStr(WEBHOOK_SECRET),
        "CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS": 300,
        "PII_VAULT_FERNET_KEY": SecretStr(_fernet_key()),
    }
    base.update(overrides)
    return Settings(**base)


@pytest.mark.asyncio
async def test_webhook_accepts_valid_hmac_on_non_canonical_raw_bytes() -> None:
    captured: list[ParsedChatwootMessage] = []
    fake_job_id = uuid.uuid4()

    async def fake_intake(
        message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        captured.append(message)
        return WebhookIntakeResult(
            status="enqueued",
            delivery_id=message.delivery_id,
            job_id=fake_job_id,
        )

    app = create_app(
        settings=_make_settings(),
        webhook_intake_handler=fake_intake,
        clock=lambda: FIXED_NOW,
    )

    # Deliberately non-canonical whitespace, indentation, and key ordering.
    raw_body = (
        b'{\n  "private" : false , "message_type":  "incoming",\n'
        b'  "sender": { "contact_type": "customer", "id": 77, "name": "\xe5\xbc\xa0\xe4\xb8\x89" },\n'
        b'  "conversation": { "id": 42 }, "account": { "id": 1 },\n'
        b'  "id": 1001, "content": "hello dispute", "event": "message_created"\n}'
    )
    headers = _signed_headers(raw_body, delivery_id="deliv-raw-bytes-1")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 200
    assert response.json() == {
        "status": "enqueued",
        "job_id": str(fake_job_id),
        "delivery_id": "deliv-raw-bytes-1",
    }
    assert len(captured) == 1
    assert captured[0].account_id == 1
    assert captured[0].conversation_id == 42
    assert captured[0].message_id == 1001
    assert captured[0].sender_name == "张三"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("header_overrides", "expected_status"),
    [
        ({"X-Chatwoot-Signature": "sha256=" + "0" * 64}, 401),
        ({"X-Chatwoot-Signature": ""}, 401),
        ({"X-Chatwoot-Timestamp": ""}, 401),
        ({"X-Chatwoot-Timestamp": "not-a-unix-ts"}, 401),
        ({"X-Chatwoot-Timestamp": "-12345"}, 401),
    ],
)
async def test_webhook_rejects_invalid_or_missing_auth_headers(
    header_overrides: dict[str, str],
    expected_status: int,
) -> None:
    app = create_app(settings=_make_settings(), clock=lambda: FIXED_NOW)
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    headers = _signed_headers(raw_body)
    headers.update(header_overrides)
    for key, val in list(headers.items()):
        if val == "":
            del headers[key]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == expected_status


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delta_seconds", "expected_status"),
    [
        (-301, 401),
        (301, 401),
        (-299, 200),
        (299, 200),
    ],
)
async def test_webhook_replay_skew_guard_enforces_300s_boundary(
    delta_seconds: int,
    expected_status: int,
) -> None:
    async def fake_intake(
        message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        return WebhookIntakeResult(
            status="enqueued",
            delivery_id=message.delivery_id,
            job_id=uuid.uuid4(),
        )

    app = create_app(
        settings=_make_settings(),
        webhook_intake_handler=fake_intake,
        clock=lambda: FIXED_NOW,
    )
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    ts = int(FIXED_NOW) + delta_seconds
    headers = _signed_headers(raw_body, timestamp=ts, delivery_id=f"deliv-skew-{delta_seconds}")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == expected_status


@pytest.mark.asyncio
async def test_webhook_rejects_body_over_256kib_both_content_length_and_chunked() -> None:
    app = create_app(settings=_make_settings(), clock=lambda: FIXED_NOW)
    oversized = b"x" * (262_144 + 1)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. With standard Content-Length header
        resp_sized = await client.post(
            "/webhooks/chatwoot",
            content=oversized,
            headers=_signed_headers(oversized),
        )
        assert resp_sized.status_code == 413

        # 2. Chunked stream (no Content-Length header)
        async def chunk_stream() -> AsyncIterator[bytes]:
            chunk = b"a" * 65_536
            for _ in range(5):
                yield chunk

        resp_chunked = await client.post(
            "/webhooks/chatwoot",
            content=chunk_stream(),
            headers={
                "Content-Type": "application/json",
                "X-Chatwoot-Timestamp": str(int(FIXED_NOW)),
                "X-Chatwoot-Signature": "sha256=" + "a" * 64,
                "X-Chatwoot-Delivery": "deliv-chunked",
            },
        )
        assert resp_chunked.status_code == 413


@pytest.mark.asyncio
async def test_webhook_returns_400_for_missing_delivery_malformed_json_or_missing_fields() -> None:
    app = create_app(settings=_make_settings(), clock=lambda: FIXED_NOW)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Missing X-Chatwoot-Delivery
        valid_body = json.dumps(_sample_contact_payload()).encode("utf-8")
        resp_no_delivery = await client.post(
            "/webhooks/chatwoot",
            content=valid_body,
            headers=_signed_headers(valid_body, delivery_id=None),
        )
        assert resp_no_delivery.status_code == 400

        # Blank X-Chatwoot-Delivery
        resp_blank_delivery = await client.post(
            "/webhooks/chatwoot",
            content=valid_body,
            headers=_signed_headers(valid_body, delivery_id="   "),
        )
        assert resp_blank_delivery.status_code == 400

        # Malformed JSON
        bad_json = b"{not-valid-json"
        resp_bad_json = await client.post(
            "/webhooks/chatwoot",
            content=bad_json,
            headers=_signed_headers(bad_json, delivery_id="deliv-bad-json"),
        )
        assert resp_bad_json.status_code == 400

        # Non-object JSON
        list_json = b"[1, 2, 3]"
        resp_list_json = await client.post(
            "/webhooks/chatwoot",
            content=list_json,
            headers=_signed_headers(list_json, delivery_id="deliv-list-json"),
        )
        assert resp_list_json.status_code == 400

        # Missing required fields on actionable incoming message
        incomplete = _sample_contact_payload()
        del incomplete["conversation"]
        incomplete_bytes = json.dumps(incomplete).encode("utf-8")
        resp_incomplete = await client.post(
            "/webhooks/chatwoot",
            content=incomplete_bytes,
            headers=_signed_headers(incomplete_bytes, delivery_id="deliv-incomplete"),
        )
        assert resp_incomplete.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_secret",
    [
        None,
        SecretStr(""),
        SecretStr("   "),
        SecretStr("replace_with_chatwoot_webhook_hmac_secret"),
    ],
)
async def test_webhook_fails_closed_503_when_secret_unset_or_placeholder(
    bad_secret: SecretStr | None,
) -> None:
    app = create_app(
        settings=_make_settings(CHATWOOT_WEBHOOK_SECRET=bad_secret),
        clock=lambda: FIXED_NOW,
    )
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    headers = _signed_headers(raw_body)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_webhook_fails_closed_503_when_fernet_key_unset() -> None:
    app = create_app(
        settings=_make_settings(PII_VAULT_FERNET_KEY=None),
        clock=lambda: FIXED_NOW,
    )
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    headers = _signed_headers(raw_body)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload_override", "expected_reason"),
    [
        ({"event": "conversation_status_changed"}, "unsupported_event"),
        ({"event": "message_updated"}, "unsupported_event"),
        ({"message_type": "outgoing"}, "non_incoming_message"),
        ({"message_type": "activity"}, "non_incoming_message"),
        ({"private": True}, "private_or_invalid_visibility"),
        ({"private": "false"}, "private_or_invalid_visibility"),
        ({"private": None}, "private_or_invalid_visibility"),
        ({"sender": {"id": 9, "type": "user", "name": "Agent"}}, "agent_or_bot_sender"),
        ({"sender": {"id": 10, "type": "agent_bot", "name": "Bot"}}, "agent_or_bot_sender"),
        ({"sender": {"id": 505, "name": "Service User"}}, "service_user_sender"),
        ({"content_attributes": {"agent_trace_id": "trace-abc"}}, "agent_echo_content_attribute"),
        (
            {"additional_attributes": {"emitted_by": "finops_agent"}},
            "agent_echo_additional_attribute",
        ),
    ],
)
async def test_webhook_echo_and_non_actionable_events_return_200_ignored_with_zero_writes(
    payload_override: dict[str, Any],
    expected_reason: str,
) -> None:
    intake_calls = 0

    async def fail_if_called(
        _message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        nonlocal intake_calls
        intake_calls += 1
        raise AssertionError("DB intake must not be called for ignored events")

    app = create_app(
        settings=_make_settings(AGENT_SERVICE_USER_ID=505),
        webhook_intake_handler=fail_if_called,
        clock=lambda: FIXED_NOW,
    )
    payload = _sample_contact_payload(**payload_override)
    raw_body = json.dumps(payload).encode("utf-8")
    headers = _signed_headers(raw_body, delivery_id=f"deliv-ignore-{expected_reason}")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 200
    assert response.json() == {"status": "ignored", "reason": expected_reason}
    assert intake_calls == 0


@pytest.mark.asyncio
async def test_healthz_works_when_webhook_and_vault_secrets_are_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def ok_probe() -> DatabaseHealth:
        return DatabaseHealth(
            connected=True,
            database="finops_agent",
            schemas=list(EXPECTED_SCHEMAS),
        )

    monkeypatch.setenv("AGENT_SERVICE_USER_ID", "")
    settings_kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "CHATWOOT_WEBHOOK_SECRET": None,
        "PII_VAULT_FERNET_KEY": None,
    }
    settings = Settings(**settings_kwargs)
    assert settings.agent_service_user_id is None
    app = create_app(settings=settings, db_probe=ok_probe)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_async_worker_cancels_in_flight_job_immediately_when_heartbeat_fenced_out() -> None:
    """Verify heartbeat fencing aborts zombie execution and never calls complete/fail."""
    now = datetime.now(UTC)
    sample_job = JobRecord(
        job_id=uuid.uuid4(),
        delivery_id="deliv-fenced-unit",
        account_id=1,
        conversation_id=88,
        message_id=1,
        event_type="message_created",
        status="running",
        fencing_epoch=1,
        lease_owner="worker-z",
        lease_until=now,
        attempt_count=1,
        payload_sha256="a" * 64,
        redacted_payload={},
        last_error=None,
        created_at=now,
        updated_at=now,
    )

    complete_called = False
    fail_called = False
    handler_cancelled = False

    class _FakeQueue(PGJobQueue):
        def __init__(self) -> None:
            self._claimed = False

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: float | None = None,
        ) -> JobRecord | None:
            if self._claimed:
                return None
            self._claimed = True
            return sample_job

        async def renew_lease(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            lease_seconds: float | None = None,
        ) -> bool:
            return False

        async def complete_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
        ) -> bool:
            nonlocal complete_called
            complete_called = True
            return True

        async def fail_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            error_message: str,
            max_attempts: int | None = None,
            retry_delay_seconds: float = 0.0,
        ) -> bool:
            nonlocal fail_called
            fail_called = True
            return True

    async def long_handler(_job: JobRecord) -> None:
        nonlocal handler_cancelled
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            handler_cancelled = True
            raise

    worker = AsyncJobWorker(
        _FakeQueue(),
        long_handler,
        worker_id="worker-z",
        concurrency=1,
        lease_seconds=0.2,
        heartbeat_seconds=0.05,
        poll_interval_seconds=0.05,
    )
    processed = await worker.run_once()

    assert processed is True
    assert handler_cancelled is True
    assert complete_called is False
    assert fail_called is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_delivery_id",
    [
        "deliv-1 with spaces",
        "deliv-1;injected=true",
        "a" * 129,
        "deliv/../../etc",
        "deliv-1\tlog_forge",
    ],
)
async def test_webhook_rejects_malformed_delivery_id_with_400_and_zero_log_injection(
    bad_delivery_id: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app(settings=_make_settings(), clock=lambda: FIXED_NOW)
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    headers = _signed_headers(raw_body, delivery_id=bad_delivery_id)

    caplog.set_level(logging.WARNING)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_delivery_id"}
    assert bad_delivery_id not in caplog.text


@pytest.mark.asyncio
async def test_webhook_contact_with_same_id_as_service_user_is_not_ignored() -> None:
    captured: list[ParsedChatwootMessage] = []

    async def fake_intake(
        message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        captured.append(message)
        return WebhookIntakeResult(
            status="enqueued",
            delivery_id=message.delivery_id,
            job_id=uuid.uuid4(),
        )

    app = create_app(
        settings=_make_settings(AGENT_SERVICE_USER_ID=505),
        webhook_intake_handler=fake_intake,
        clock=lambda: FIXED_NOW,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        for sender_obj, did in (
            ({"id": 505, "name": "张三", "contact_type": "customer"}, "deliv-contact-505-a"),
            (
                {"id": 505, "name": "张三", "type": "contact", "contact_type": "customer"},
                "deliv-contact-505-b",
            ),
        ):
            payload = _sample_contact_payload(sender=sender_obj)
            raw_body = json.dumps(payload).encode("utf-8")
            resp = await client.post(
                "/webhooks/chatwoot",
                content=raw_body,
                headers=_signed_headers(raw_body, delivery_id=did),
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "enqueued"

    assert len(captured) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_content", [None, "", "   \t\n  "])
async def test_webhook_attachment_only_or_blank_content_returns_200_ignored(
    empty_content: str | None,
) -> None:
    async def fail_if_called(
        _message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        raise AssertionError("DB intake must not be called for attachment-only messages")

    app = create_app(
        settings=_make_settings(),
        webhook_intake_handler=fail_if_called,
        clock=lambda: FIXED_NOW,
    )
    payload = _sample_contact_payload(content=empty_content)
    raw_body = json.dumps(payload).encode("utf-8")
    headers = _signed_headers(raw_body, delivery_id="deliv-attachment-only")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 200
    assert response.json() == {
        "status": "ignored",
        "reason": "empty_or_attachment_only_message",
    }


@pytest.mark.asyncio
async def test_webhook_catches_privacy_error_and_returns_sanitized_503() -> None:
    secret_phone = "13800138000"

    async def failing_intake(
        _message: ParsedChatwootMessage,
        _vault: PIIVault,
    ) -> WebhookIntakeResult:
        raise PrivacyError(f"vault failure for {secret_phone}")

    app = create_app(
        settings=_make_settings(),
        webhook_intake_handler=failing_intake,
        clock=lambda: FIXED_NOW,
    )
    raw_body = json.dumps(_sample_contact_payload()).encode("utf-8")
    headers = _signed_headers(raw_body, delivery_id="deliv-privacy-err")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert response.status_code == 503
    assert response.json() == {"detail": "privacy_vault_unavailable"}
    assert secret_phone not in response.text


@pytest.mark.asyncio
async def test_worker_heartbeat_fails_closed_on_persistent_db_error_before_lease_deadline() -> None:
    """Persistent renew_lease errors must cancel job_task fail-closed before lease expiry."""
    now = datetime.now(UTC)
    sample_job = JobRecord(
        job_id=uuid.uuid4(),
        delivery_id="deliv-renew-err",
        account_id=1,
        conversation_id=89,
        message_id=1,
        event_type="message_created",
        status="running",
        fencing_epoch=1,
        lease_owner="worker-err",
        lease_until=now,
        attempt_count=1,
        payload_sha256="a" * 64,
        redacted_payload={},
        last_error=None,
        created_at=now,
        updated_at=now,
    )

    handler_cancelled = False
    complete_called = False
    fail_called = False

    class _OutageQueue(PGJobQueue):
        def __init__(self) -> None:
            self._claimed = False

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: float | None = None,
        ) -> JobRecord | None:
            if self._claimed:
                return None
            self._claimed = True
            return sample_job

        async def renew_lease(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            lease_seconds: float | None = None,
        ) -> bool:
            raise OSError("database connection reset")

        async def complete_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
        ) -> bool:
            nonlocal complete_called
            complete_called = True
            return True

        async def fail_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            error_message: str,
            max_attempts: int | None = None,
            retry_delay_seconds: float = 0.0,
        ) -> bool:
            nonlocal fail_called
            fail_called = True
            return True

    async def slow_handler(_job: JobRecord) -> None:
        nonlocal handler_cancelled
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            handler_cancelled = True
            raise

    worker = AsyncJobWorker(
        _OutageQueue(),
        slow_handler,
        worker_id="worker-err",
        concurrency=1,
        lease_seconds=0.25,
        heartbeat_seconds=0.06,
        poll_interval_seconds=0.05,
    )
    processed = await asyncio.wait_for(worker.run_once(), timeout=1.0)

    assert processed is True
    assert handler_cancelled is True
    assert complete_called is False
    assert fail_called is False


@pytest.mark.asyncio
async def test_worker_inner_cancelled_error_fails_job_without_killing_slot() -> None:
    """An inner CancelledError raised by the handler fails the job and keeps the slot alive."""
    now = datetime.now(UTC)
    jobs = [
        JobRecord(
            job_id=uuid.uuid4(),
            delivery_id=f"deliv-slot-survive-{idx}",
            account_id=1,
            conversation_id=90 + idx,
            message_id=idx,
            event_type="message_created",
            status="running",
            fencing_epoch=1,
            lease_owner="worker-slot",
            lease_until=now,
            attempt_count=1,
            payload_sha256="b" * 64,
            redacted_payload={},
            last_error=None,
            created_at=now,
            updated_at=now,
        )
        for idx in (1, 2)
    ]

    failed_ids: list[uuid.UUID] = []
    completed_ids: list[uuid.UUID] = []
    second_done = asyncio.Event()

    class _TwoJobQueue(PGJobQueue):
        def __init__(self) -> None:
            self._idx = 0

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: float | None = None,
        ) -> JobRecord | None:
            if self._idx >= len(jobs):
                return None
            item = jobs[self._idx]
            self._idx += 1
            return item

        async def renew_lease(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            lease_seconds: float | None = None,
        ) -> bool:
            return True

        async def complete_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
        ) -> bool:
            completed_ids.append(job_id)
            if job_id == jobs[1].job_id:
                second_done.set()
            return True

        async def fail_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            error_message: str,
            max_attempts: int | None = None,
            retry_delay_seconds: float = 0.0,
        ) -> bool:
            failed_ids.append(job_id)
            return True

    async def flaky_handler(job: JobRecord) -> None:
        if job.job_id == jobs[0].job_id:
            raise asyncio.CancelledError("inner subtask cancelled")

    worker = AsyncJobWorker(
        _TwoJobQueue(),
        flaky_handler,
        worker_id="worker-slot",
        concurrency=1,
        lease_seconds=2.0,
        heartbeat_seconds=0.5,
        poll_interval_seconds=0.02,
    )
    await worker.start()
    try:
        await asyncio.wait_for(second_done.wait(), timeout=2.0)
    finally:
        await worker.stop()

    assert failed_ids == [jobs[0].job_id]
    assert completed_ids == [jobs[1].job_id]


@pytest.mark.asyncio
async def test_worker_stop_awaits_fenced_job_task_cleanup_with_no_orphan() -> None:
    """stop() must await in-flight job_task cleanup even when fenced_event is already set."""
    now = datetime.now(UTC)
    sample_job = JobRecord(
        job_id=uuid.uuid4(),
        delivery_id="deliv-no-orphan",
        account_id=1,
        conversation_id=95,
        message_id=1,
        event_type="message_created",
        status="running",
        fencing_epoch=1,
        lease_owner="worker-orphan",
        lease_until=now,
        attempt_count=1,
        payload_sha256="c" * 64,
        redacted_payload={},
        last_error=None,
        created_at=now,
        updated_at=now,
    )

    cleanup_started = asyncio.Event()
    cleanup_finished = False

    class _FenceQueue(PGJobQueue):
        def __init__(self) -> None:
            self._claimed = False

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: float | None = None,
        ) -> JobRecord | None:
            if self._claimed:
                return None
            self._claimed = True
            return sample_job

        async def renew_lease(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            lease_seconds: float | None = None,
        ) -> bool:
            return False

        async def complete_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
        ) -> bool:
            return True

        async def fail_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            error_message: str,
            max_attempts: int | None = None,
            retry_delay_seconds: float = 0.0,
        ) -> bool:
            return True

    async def slow_cleanup_handler(_job: JobRecord) -> None:
        nonlocal cleanup_finished
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cleanup_started.set()
            await asyncio.sleep(0.08)
            cleanup_finished = True
            raise

    worker = AsyncJobWorker(
        _FenceQueue(),
        slow_cleanup_handler,
        worker_id="worker-orphan",
        concurrency=1,
        lease_seconds=0.25,
        heartbeat_seconds=0.05,
        poll_interval_seconds=0.02,
    )
    await worker.start()
    await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)
    await worker.stop()

    assert cleanup_finished is True


@pytest.mark.asyncio
async def test_worker_chained_handler_pii_and_fail_job_db_error_logs_zero_plaintext_pii(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When handler raises with PII and fail_job also fails, logs must contain zero PII."""
    secret_id = "11010519491231002X"
    secret_phone = "13800138000"
    now = datetime.now(UTC)
    sample_job = JobRecord(
        job_id=uuid.uuid4(),
        delivery_id="deliv-pii-chain",
        account_id=1,
        conversation_id=96,
        message_id=1,
        event_type="message_created",
        status="running",
        fencing_epoch=1,
        lease_owner="worker-pii",
        lease_until=now,
        attempt_count=1,
        payload_sha256="d" * 64,
        redacted_payload={},
        last_error=None,
        created_at=now,
        updated_at=now,
    )

    fail_called = asyncio.Event()

    class _FailErrorQueue(PGJobQueue):
        def __init__(self) -> None:
            self._claimed = False

        async def claim_next_job(
            self,
            worker_id: str,
            lease_seconds: float | None = None,
        ) -> JobRecord | None:
            if self._claimed:
                return None
            self._claimed = True
            return sample_job

        async def renew_lease(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            lease_seconds: float | None = None,
        ) -> bool:
            return True

        async def complete_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
        ) -> bool:
            return True

        async def fail_job(
            self,
            job_id: uuid.UUID,
            worker_id: str,
            fencing_epoch: int,
            error_message: str,
            max_attempts: int | None = None,
            retry_delay_seconds: float = 0.0,
        ) -> bool:
            # Verify error_message passed to fail_job is already sanitized.
            assert secret_id not in error_message
            assert secret_phone not in error_message
            fail_called.set()
            raise RuntimeError(f"secondary DB failure leaking {secret_phone}")

    async def pii_raising_handler(_job: JobRecord) -> None:
        raise ValueError(f"Handler failed for ID {secret_id} phone {secret_phone}")

    caplog.set_level(logging.DEBUG)
    worker = AsyncJobWorker(
        _FailErrorQueue(),
        pii_raising_handler,
        worker_id="worker-pii",
        concurrency=1,
        lease_seconds=2.0,
        heartbeat_seconds=0.5,
        poll_interval_seconds=0.02,
    )
    await worker.start()
    try:
        await asyncio.wait_for(fail_called.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
    finally:
        await worker.stop()

    assert secret_id not in caplog.text
    assert secret_phone not in caplog.text
    for record in caplog.records:
        assert secret_id not in record.getMessage()
        assert secret_phone not in record.getMessage()
        assert record.exc_info is None
