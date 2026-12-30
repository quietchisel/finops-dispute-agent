"""Unit tests for HITL approval security/validation, closure filtering, and lifecycle hooks."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections.abc import MutableMapping
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from psycopg_pool import AsyncConnectionPool
from pydantic import SecretStr

import finops_agent.api.app as app_module
from finops_agent.api.app import create_app
from finops_agent.api.approvals import (
    OPERATOR_ID_HEADER_NAME,
    ProposalDecisionRequest,
    is_allowed_internal_host,
    validate_operator_id,
)
from finops_agent.api.webhooks import (
    ConversationClosureResult,
    ParsedConversationClosure,
    compute_chatwoot_signature,
)
from finops_agent.config import Settings
from finops_agent.mcp.context import (
    FinOpsContext,
    OperatorRole,
    build_finops_context_headers,
)
from finops_agent.observability import shutdown_langfuse_client
from finops_agent.privacy import PIIVault
from finops_agent.worker.watchdog import expire_overdue_proposals

MCP_CONTEXT_SECRET = "c" * 64
WEBHOOK_SECRET = hashlib.sha256(b"finops-closure-unit-secret").hexdigest()
FIXED_NOW = 1_766_568_000


def _unit_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "MCP_CONTEXT_HMAC_SECRET": SecretStr(MCP_CONTEXT_SECRET),
        "CHATWOOT_WEBHOOK_SECRET": SecretStr(WEBHOOK_SECRET),
        "CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS": 300,
        "PII_VAULT_FERNET_KEY": SecretStr(Fernet.generate_key().decode("ascii")),
    }
    base.update(overrides)
    return Settings(**base)


def _make_ctx(
    *,
    account_id: int = 1,
    conversation_id: int = 42,
    operator_role: OperatorRole = "l2_operator",
    operator_id: str | None = None,
    ts: int = FIXED_NOW,
) -> FinOpsContext:
    return FinOpsContext(
        account_id=account_id,
        conversation_id=conversation_id,
        thread_id=f"conv:{account_id}:{conversation_id}",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role=operator_role,
        operator_id=operator_id,
        clearance_level=2,
        ts=ts,
    )


def _signed_hitl_headers(
    *,
    role: OperatorRole = "l2_operator",
    operator_id: str | None = "op-001",
    ts: int = FIXED_NOW,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    headers = build_finops_context_headers(
        _make_ctx(operator_role=role, operator_id=operator_id, ts=ts),
        MCP_CONTEXT_SECRET,
    )
    if operator_id is not None:
        headers[OPERATOR_ID_HEADER_NAME] = operator_id
    if extra:
        headers.update(extra)
    return headers


def _signed_webhook_headers(
    raw_body: bytes,
    *,
    timestamp: int = FIXED_NOW,
    delivery_id: str = "deliv-closure-1",
) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "X-Chatwoot-Timestamp": str(timestamp),
        "X-Chatwoot-Signature": compute_chatwoot_signature(WEBHOOK_SECRET, timestamp, raw_body),
        "X-Chatwoot-Delivery": delivery_id,
    }


def test_is_allowed_internal_host_validates_exact_and_port_patterns() -> None:
    allowed = ("127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*", "[::1]:*", "agent:*")
    assert is_allowed_internal_host("127.0.0.1", allowed)
    assert is_allowed_internal_host("127.0.0.1:8000", allowed)
    assert is_allowed_internal_host("LOCALHOST:8080", allowed)
    assert is_allowed_internal_host("[::1]:8000", allowed)
    assert is_allowed_internal_host("agent:8000", allowed)
    assert not is_allowed_internal_host("evil.example.com", allowed)
    assert not is_allowed_internal_host("127.0.0.1:99999", allowed)
    assert not is_allowed_internal_host("127.0.0.1:0", allowed)
    assert not is_allowed_internal_host("127.0.0.1:abc", allowed)
    assert not is_allowed_internal_host("testserver", allowed)
    assert not is_allowed_internal_host("", allowed)


def test_proposal_decision_request_forbids_extra_fields() -> None:
    req = ProposalDecisionRequest(decision="approved", reason="verified")
    assert req.decision == "approved"
    assert req.reason == "verified"

    with pytest.raises(ValueError):
        ProposalDecisionRequest.model_validate(
            {"decision": "approved", "operator_id": "spoofed-op"}
        )


def test_validate_operator_id_rejects_missing_and_malformed() -> None:
    assert validate_operator_id("  op_l3:01@finops  ") == "op_l3:01@finops"
    for bad in (None, "", "   "):
        with pytest.raises(Exception) as exc_info:
            validate_operator_id(bad)
        assert getattr(exc_info.value, "status_code", None) == 401
    for bad in ("op with space", "op\nnewline", "x" * 129, "op/slash"):
        with pytest.raises(Exception) as exc_info:
            validate_operator_id(bad)
        assert getattr(exc_info.value, "status_code", None) == 400


@pytest.mark.asyncio
async def test_hitl_internal_security_rejects_missing_tampered_expired_proxy_and_host() -> None:
    prod_app = create_app(
        settings=_unit_settings(APP_ENV="production"),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    valid_headers = _signed_hitl_headers(role="l2_operator")

    transport = httpx.ASGITransport(app=prod_app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://127.0.0.1:8000",
        follow_redirects=False,
    ) as client:
        # Missing context -> 401
        r_missing = await client.get("/internal/hitl/proposals")
        assert r_missing.status_code == 401

        # Expired (>30s skew) -> 403
        expired_headers = _signed_hitl_headers(ts=FIXED_NOW - 31)
        r_expired = await client.get("/internal/hitl/proposals", headers=expired_headers)
        assert r_expired.status_code == 403
        assert r_expired.json()["error_code"] == "CONTEXT_TIMESTAMP_EXPIRED"

        # Tampered signature -> 403
        tampered = dict(valid_headers)
        tampered["X-FinOps-Context-Signature"] = "0" * 64
        r_tampered = await client.get("/internal/hitl/proposals", headers=tampered)
        assert r_tampered.status_code == 403

        # Proxy headers -> 403 even with valid signature
        for header_name, header_val in (
            ("X-Forwarded-For", "203.0.113.10"),
            ("Forwarded", "for=198.51.100.7"),
            ("X-Real-IP", "10.0.0.1"),
            ("X-Forwarded-Host", "evil.example.com"),
            ("X-Forwarded-Proto", "https"),
        ):
            r_proxy = await client.get(
                "/internal/hitl/proposals",
                headers={**valid_headers, header_name: header_val},
            )
            assert r_proxy.status_code == 403
            assert r_proxy.json()["error_code"] == "PROXY_HEADER_FORBIDDEN"

        # Disallowed Host (evil or testserver in production) -> 421
        for bad_host in ("evil.example.com", "testserver"):
            r_host = await client.get(
                "/internal/hitl/proposals",
                headers={**valid_headers, "Host": bad_host},
            )
            assert r_host.status_code == 421
            assert r_host.json()["error_code"] == "INVALID_HOST_HEADER"

        # Origin header forbidden -> 403
        r_origin = await client.get(
            "/internal/hitl/proposals",
            headers={**valid_headers, "Origin": "https://evil.example.com"},
        )
        assert r_origin.status_code == 403
        assert r_origin.json()["error_code"] == "ORIGIN_FORBIDDEN"


@pytest.mark.asyncio
async def test_hitl_rejects_duplicate_context_and_operator_headers_at_asgi_layer() -> None:
    app = create_app(
        settings=_unit_settings(),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    valid = _signed_hitl_headers(role="l2_operator")

    async def _send_raw(extra_headers: list[tuple[bytes, bytes]]) -> tuple[int, dict[str, Any]]:
        status_code = 0
        body_chunks: list[bytes] = []
        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/internal/hitl/proposals",
            "raw_path": b"/internal/hitl/proposals",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"x-finops-context", valid["X-FinOps-Context"].encode("ascii")),
                (
                    b"x-finops-context-signature",
                    valid["X-FinOps-Context-Signature"].encode("ascii"),
                ),
                *extra_headers,
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message: MutableMapping[str, Any]) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            elif message["type"] == "http.response.body":
                body_chunks.append(bytes(message.get("body", b"")))

        await app(scope, receive, send)
        return status_code, json.loads(b"".join(body_chunks).decode("utf-8"))

    dup_ctx_status, dup_ctx_body = await _send_raw(
        [(b"x-finops-context", valid["X-FinOps-Context"].encode("ascii"))]
    )
    assert dup_ctx_status == 403
    assert dup_ctx_body["error_code"] == "DUPLICATE_CONTEXT_HEADERS"

    dup_op_status, dup_op_body = await _send_raw(
        [
            (b"x-finops-operator-id", b"op-1"),
            (b"x-finops-operator-id", b"op-2"),
        ]
    )
    assert dup_op_status == 403
    assert dup_op_body["error_code"] == "DUPLICATE_OPERATOR_HEADER"


@pytest.mark.asyncio
async def test_hitl_routes_enforce_role_query_bounds_and_extra_forbid() -> None:
    app = create_app(
        settings=_unit_settings(),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    pid = uuid.uuid4()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # agent_worker blocked on GET & POST -> 403
        worker_headers = _signed_hitl_headers(role="agent_worker")
        r_list_worker = await client.get("/internal/hitl/proposals", headers=worker_headers)
        assert r_list_worker.status_code == 403

        r_dec_worker = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=worker_headers,
            json={"decision": "approved"},
        )
        assert r_dec_worker.status_code == 403

        # system_admin cannot submit decisions -> 403
        r_dec_admin = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=_signed_hitl_headers(role="system_admin"),
            json={"decision": "approved"},
        )
        assert r_dec_admin.status_code == 403

        # Query validation: limit outside 1..100 or invalid status -> 422
        l2_headers = _signed_hitl_headers(role="l2_operator")
        assert (
            await client.get("/internal/hitl/proposals?limit=0", headers=l2_headers)
        ).status_code == 422
        assert (
            await client.get("/internal/hitl/proposals?limit=101", headers=l2_headers)
        ).status_code == 422
        assert (
            await client.get("/internal/hitl/proposals?status=bogus", headers=l2_headers)
        ).status_code == 422

        # extra="forbid" on decision body -> 422
        r_extra = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=l2_headers,
            json={"decision": "approved", "extra_field": 1},
        )
        assert r_extra.status_code == 422

        # Missing signed operator ID -> 403
        r_no_op = await client.post(
            f"/internal/hitl/proposals/{pid}/decisions",
            headers=_signed_hitl_headers(role="l2_operator", operator_id=None),
            json={"decision": "approved"},
        )
        assert r_no_op.status_code == 403
        assert r_no_op.json()["error_code"] == "MISSING_SIGNED_OPERATOR_ID"

        # Without a DB pool, authorized request fails closed with 503
        r_no_db = await client.get("/internal/hitl/proposals", headers=l2_headers)
        assert r_no_db.status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("conv_status", ["open", "pending", "snoozed", "closed"])
async def test_webhook_conversation_status_changed_ignores_non_resolved_statuses(
    conv_status: str,
) -> None:
    closure_calls = 0

    async def fail_if_called(
        _closure: ParsedConversationClosure,
        _vault: PIIVault,
    ) -> ConversationClosureResult:
        nonlocal closure_calls
        closure_calls += 1
        raise AssertionError("Cleanup must not run for non-resolved statuses")

    app = create_app(
        settings=_unit_settings(),
        webhook_closure_handler=fail_if_called,
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    payload = {
        "event": "conversation_status_changed",
        "id": 42,
        "account_id": 1,
        "status": conv_status,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/webhooks/chatwoot",
            content=raw_body,
            headers=_signed_webhook_headers(raw_body, delivery_id=f"deliv-{conv_status}"),
        )

    assert resp.status_code == 200
    assert resp.json() == {"status": "ignored", "reason": "non_resolved_conversation_status"}
    assert closure_calls == 0


@pytest.mark.asyncio
async def test_webhook_conversation_status_changed_resolved_triggers_closure_handler() -> None:
    captured: list[ParsedConversationClosure] = []

    async def fake_closure(
        closure: ParsedConversationClosure,
        _vault: PIIVault,
    ) -> ConversationClosureResult:
        captured.append(closure)
        return ConversationClosureResult(
            account_id=closure.account_id,
            conversation_id=closure.conversation_id,
            thread_id=closure.session_id,
            terminated_jobs=2,
            expired_proposals=1,
            purged_pii_rows=3,
        )

    app = create_app(
        settings=_unit_settings(),
        webhook_closure_handler=fake_closure,
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    payload = {
        "event": "conversation_status_changed",
        "id": 77,
        "account_id": 5,
        "status": "resolved",
    }
    raw_body = json.dumps(payload).encode("utf-8")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/webhooks/chatwoot",
            content=raw_body,
            headers=_signed_webhook_headers(raw_body, delivery_id="deliv-resolved-77"),
        )

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "cleaned",
        "delivery_id": "deliv-resolved-77",
        "thread_id": "conv:5:77",
        "terminated_jobs": 2,
        "expired_proposals": 1,
        "purged_pii_rows": 3,
    }
    assert len(captured) == 1
    assert captured[0].account_id == 5
    assert captured[0].conversation_id == 77


def test_shutdown_langfuse_client_handles_none_success_error_and_timeout() -> None:
    assert shutdown_langfuse_client(None) is True

    calls: list[str] = []

    class _OkClient:
        def flush(self) -> None:
            calls.append("flush")

        def shutdown(self) -> None:
            calls.append("shutdown")

    assert shutdown_langfuse_client(_OkClient(), timeout_seconds=1.0) is True
    assert calls == ["flush", "shutdown"]

    err_calls: list[str] = []

    class _ErrClient:
        def flush(self) -> None:
            raise RuntimeError("network unreachable")

        def shutdown(self) -> None:
            err_calls.append("shutdown")

    assert shutdown_langfuse_client(_ErrClient(), timeout_seconds=1.0) is False
    assert err_calls == ["shutdown"]

    blocker = threading.Event()

    class _HangingClient:
        def flush(self) -> None:
            blocker.wait(timeout=5.0)

        def shutdown(self) -> None:
            blocker.wait(timeout=5.0)

    started = time.monotonic()
    try:
        assert shutdown_langfuse_client(_HangingClient(), timeout_seconds=0.15) is False
        elapsed = time.monotonic() - started
        assert elapsed < 1.0
    finally:
        blocker.set()

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            shutdown_langfuse_client(_OkClient(), timeout_seconds=bad_timeout)


@pytest.mark.asyncio
async def test_app_lifespan_wires_pool_check_connection_and_langfuse_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_checks: list[Any] = []
    langfuse_events: list[str] = []
    fake_langfuse = object()

    class _FakePool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pool_checks.append(kwargs.get("check"))

        async def open(self, wait: bool = False) -> None:
            return None

        async def close(self) -> None:
            return None

    def _fake_init_langfuse(_settings: Settings) -> Any:
        langfuse_events.append("init")
        return fake_langfuse

    def _fake_shutdown_langfuse(client: Any, *, timeout_seconds: float = 3.0) -> bool:
        assert client is fake_langfuse
        assert timeout_seconds == 3.0
        langfuse_events.append("shutdown")
        return True

    monkeypatch.setattr(app_module, "AsyncConnectionPool", _FakePool)
    monkeypatch.setattr(app_module, "init_langfuse_client", _fake_init_langfuse)
    monkeypatch.setattr(app_module, "shutdown_langfuse_client", _fake_shutdown_langfuse)

    app = create_app(
        settings=_unit_settings(
            POSTGRES_HOST="127.0.0.1",
            POSTGRES_DB="finops_agent",
            POSTGRES_USER="agent_app",
            POSTGRES_PASSWORD=SecretStr("agent_pw"),
            MCP_CORE_DB_USER="mcp_core_app",
            MCP_CORE_DB_PASSWORD=SecretStr("core_pw"),
        ),
        preload_tokenizer=False,
    )
    async with app.router.lifespan_context(app):
        assert app.state.langfuse_client is fake_langfuse

    assert len(pool_checks) == 2
    assert all(chk is AsyncConnectionPool.check_connection for chk in pool_checks)
    assert langfuse_events == ["init", "shutdown"]
    assert app.state.langfuse_client is None


@pytest.mark.asyncio
async def test_watchdog_validates_batch_size_and_timezone_aware_now() -> None:
    dummy_pool: Any = object()
    dummy_queue: Any = object()
    with pytest.raises(ValueError):
        await expire_overdue_proposals(dummy_pool, dummy_queue, batch_size=0)
    with pytest.raises(ValueError):
        await expire_overdue_proposals(dummy_pool, dummy_queue, batch_size=True)
    with pytest.raises(ValueError):
        from datetime import datetime

        await expire_overdue_proposals(
            dummy_pool,
            dummy_queue,
            now=datetime(2026, 12, 30, 8, 0, 0),
        )
