"""Unit regression tests for red-team findings F-01, F-05, and F-06."""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import threading
import time
import uuid
from typing import Any, ClassVar, cast

import httpx
import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr, ValidationError

import finops_agent.api.webhooks as webhooks_module
from finops_agent.api.app import create_app
from finops_agent.api.approvals import OPERATOR_ID_HEADER_NAME
from finops_agent.api.webhooks import compute_chatwoot_signature
from finops_agent.config import Settings
from finops_agent.mcp.context import (
    FinOpsContext,
    build_finops_context_headers,
)
from finops_agent.observability import shutdown_langfuse_client

MCP_CONTEXT_SECRET = "d" * 64
WEBHOOK_SECRET = hashlib.sha256(b"finops-remediation-unit-secret").hexdigest()
FIXED_NOW = 1_766_568_000


def _unit_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "MCP_CONTEXT_HMAC_SECRET": SecretStr(MCP_CONTEXT_SECRET),
        "CHATWOOT_WEBHOOK_SECRET": SecretStr(WEBHOOK_SECRET),
        "CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS": 300,
        "DB_CONNECT_TIMEOUT_SECONDS": 4,
        "PII_VAULT_FERNET_KEY": SecretStr(Fernet.generate_key().decode("ascii")),
    }
    base.update(overrides)
    return Settings(**base)


def test_f01_finops_context_operator_id_backcompat_and_normalization() -> None:
    job_id = uuid.UUID("11111111-2222-4333-8444-555555555555")
    ctx_legacy = FinOpsContext(
        account_id=10,
        conversation_id=20,
        thread_id="conv:10:20",
        job_id=job_id,
        fencing_epoch=2,
        operator_role="agent_worker",
        clearance_level=1,
        ts=FIXED_NOW,
    )
    expected_legacy = json.dumps(
        {
            "account_id": 10,
            "clearance_level": 1,
            "conversation_id": 20,
            "fencing_epoch": 2,
            "job_id": str(job_id),
            "operator_role": "agent_worker",
            "thread_id": "conv:10:20",
            "ts": FIXED_NOW,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    assert ctx_legacy.operator_id is None
    assert ctx_legacy.canonical_json_bytes() == expected_legacy
    assert b"operator_id" not in ctx_legacy.canonical_json_bytes()

    ctx_signed = FinOpsContext(
        account_id=10,
        conversation_id=20,
        thread_id="conv:10:20",
        job_id=job_id,
        fencing_epoch=2,
        operator_role="l3_supervisor",
        operator_id="  Sup-Alice  ",
        clearance_level=3,
        ts=FIXED_NOW,
    )
    assert ctx_signed.operator_id == "sup-alice"
    parsed = json.loads(ctx_signed.canonical_json_bytes().decode("utf-8"))
    assert parsed["operator_id"] == "sup-alice"

    for bad_op in ("", "   ", "bad space", "bad/slash", "x" * 129):
        with pytest.raises(ValidationError):
            FinOpsContext(
                account_id=10,
                conversation_id=20,
                thread_id="conv:10:20",
                job_id=job_id,
                fencing_epoch=2,
                operator_role="l3_supervisor",
                operator_id=bad_op,
                clearance_level=3,
                ts=FIXED_NOW,
            )


@pytest.mark.asyncio
async def test_f01_replayed_context_with_modified_operator_header_rejected() -> None:
    app = create_app(
        settings=_unit_settings(),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    pid = uuid.uuid4()
    alice_ctx = FinOpsContext(
        account_id=1,
        conversation_id=42,
        thread_id="conv:1:42",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role="l3_supervisor",
        operator_id="sup-alice",
        clearance_level=3,
        ts=FIXED_NOW,
    )
    spoof_headers = build_finops_context_headers(alice_ctx, MCP_CONTEXT_SECRET)
    spoof_headers[OPERATOR_ID_HEADER_NAME] = "sup-bob"

    legacy_ctx = FinOpsContext(
        account_id=1,
        conversation_id=42,
        thread_id="conv:1:42",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role="l3_supervisor",
        clearance_level=3,
        ts=FIXED_NOW,
    )
    unsigned_headers = build_finops_context_headers(legacy_ctx, MCP_CONTEXT_SECRET)
    unsigned_headers[OPERATOR_ID_HEADER_NAME] = "sup-bob"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_mismatch = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=spoof_headers,
            json={"decision": "approved"},
        )
        assert r_mismatch.status_code == 403
        assert r_mismatch.json()["error_code"] == "OPERATOR_ID_MISMATCH"

        r_missing_signed = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=unsigned_headers,
            json={"decision": "approved"},
        )
        assert r_missing_signed.status_code == 403
        assert r_missing_signed.json()["error_code"] == "MISSING_SIGNED_OPERATOR_ID"


def test_f05_shutdown_unregisters_atexit_and_acquires_lock_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    blocker = threading.Event()
    unregistered: list[Any] = []
    lock_events: list[str] = []

    class _TrackingLock:
        def __enter__(self) -> None:
            lock_events.append("enter")

        def __exit__(self, *_exc: Any) -> None:
            lock_events.append("exit")

    instances_map: dict[str, Any] = {}

    class _FakeResources:
        _lock: ClassVar[_TrackingLock] = _TrackingLock()
        _instances: ClassVar[dict[str, Any]] = instances_map

        def __init__(self, public_key: str) -> None:
            self.public_key = public_key

        def shutdown(self) -> None:
            return None

    res = _FakeResources("pk-timeout-test")
    instances_map[res.public_key] = res

    class _BlockingClient:
        _resources = res

        def flush(self) -> None:
            blocker.wait(timeout=5.0)

        def shutdown(self) -> None:
            blocker.wait(timeout=5.0)

    def _fake_unregister(fn: Any) -> None:
        unregistered.append(fn)

    monkeypatch.setattr(atexit, "unregister", _fake_unregister)

    started = time.monotonic()
    try:
        result = shutdown_langfuse_client(_BlockingClient(), timeout_seconds=0.15)
        elapsed = time.monotonic() - started
        assert result is False
        assert elapsed < 1.0
        assert res.shutdown in unregistered
        assert len(unregistered) >= 2
        assert res.public_key not in instances_map
        assert lock_events == ["enter", "exit"]
    finally:
        blocker.set()


@pytest.mark.asyncio
async def test_f06_temp_pool_open_honors_timeout_and_closes_on_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    open_kwargs: list[dict[str, Any]] = []
    closed_count = 0

    class _CancellingPool:
        @staticmethod
        async def check_connection(_conn: Any) -> None:
            return None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def open(self, **kwargs: Any) -> None:
            open_kwargs.append(kwargs)
            raise asyncio.CancelledError

        async def close(self) -> None:
            nonlocal closed_count
            closed_count += 1

    monkeypatch.setattr(webhooks_module, "AsyncConnectionPool", _CancellingPool)

    router = webhooks_module.create_chatwoot_webhook_router(
        settings=_unit_settings(DB_CONNECT_TIMEOUT_SECONDS=4),
        pool_holder=[],
        conninfo="postgresql://agent_app:pw@127.0.0.1:5432/finops_agent",
        clock=lambda: float(FIXED_NOW),
    )
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    payload = {
        "event": "conversation_status_changed",
        "id": 99,
        "account_id": 1,
        "status": "resolved",
    }
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "X-Chatwoot-Timestamp": str(FIXED_NOW),
        "X-Chatwoot-Signature": compute_chatwoot_signature(WEBHOOK_SECRET, FIXED_NOW, raw_body),
        "X-Chatwoot-Delivery": "deliv-f06-cancel",
    }

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        with pytest.raises(asyncio.CancelledError):
            await client.post("/webhooks/chatwoot", content=raw_body, headers=headers)

    assert open_kwargs == [{"wait": True, "timeout": 4.0}]
    assert closed_count == 1

    conn_timeouts: list[Any] = []

    class _FakeCursor:
        rowcount = 0

        async def __aenter__(self) -> _FakeCursor:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

        async def execute(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        async def fetchone(self) -> tuple[Any, ...]:
            return (0,)

        async def fetchall(self) -> list[tuple[Any, ...]]:
            return []

    class _FakeTx:
        async def __aenter__(self) -> _FakeTx:
            return self

        async def __aexit__(self, *_exc: Any) -> None:
            return None

    class _FakeConn:
        def transaction(self) -> _FakeTx:
            return _FakeTx()

        def cursor(self) -> _FakeCursor:
            return _FakeCursor()

    class _TimeoutRecordingPool:
        @staticmethod
        async def check_connection(_conn: Any) -> None:
            return None

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def open(self, **kwargs: Any) -> None:
            return None

        def connection(self, timeout: float | None = None) -> Any:
            conn_timeouts.append(timeout)

            class _CM:
                async def __aenter__(self) -> _FakeConn:
                    return _FakeConn()

                async def __aexit__(self, *_exc: Any) -> None:
                    return None

            return _CM()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(webhooks_module, "AsyncConnectionPool", _TimeoutRecordingPool)

    from finops_agent.privacy.vault import FernetVaultCipher, PIIVault

    vault = PIIVault(FernetVaultCipher(Fernet.generate_key().decode("ascii")), ttl_hours=72)
    fake_pool = _TimeoutRecordingPool()
    await webhooks_module.purge_resolved_conversation(
        cast(Any, fake_pool),
        vault,
        account_id=1,
        conversation_id=99,
        delivery_id="deliv-f06-conn-timeout",
        connect_timeout_seconds=4.0,
    )
    assert conn_timeouts == [4.0]
