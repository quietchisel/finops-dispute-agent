"""Unit tests for X-FinOps-Context auth, CI tool schema snapshot, Chatwoot client, and errors."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from decimal import Decimal
from typing import Any

import httpx
import pytest
import respx
from cryptography.fernet import Fernet
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr, ValidationError
from starlette.responses import JSONResponse
from starlette.types import Message, Receive, Scope, Send

from finops_agent.api.app import create_app
from finops_agent.config import Settings
from finops_agent.mcp.chatwoot_client import (
    ChatwootConfigError,
    ChatwootPrivateNoteClient,
    ChatwootWritebackError,
)
from finops_agent.mcp.context import (
    CONTEXT_HEADER_NAME,
    CONTEXT_SIGNATURE_HEADER_NAME,
    FinOpsContext,
    MCPContextInvalidError,
    MCPContextMissingError,
    MCPInternalSecurityMiddleware,
    build_finops_context_headers,
    get_verified_finops_context,
    sign_finops_context,
    verify_finops_context,
)
from finops_agent.mcp.core_banking import (
    PG_BIGINT_MIN,
    PG_BIGINT_SAFE_MIN,
    DisputeAdjustmentRequest,
)
from finops_agent.mcp.redaction import (
    PIITokenResolutionError,
    detokenize_and_canonicalize,
    enforce_output_budget,
    redact_mcp_payload,
)
from finops_agent.mcp.servers import (
    MAX_ERROR_TRACEBACK_CHARS,
    MAX_TOOL_DESCRIPTION_CHARS,
    IssueDisputeAdjustmentArgs,
    ListTransactionsArgs,
    PostPrivateNoteArgs,
    UpdateAccountStatusArgs,
    build_error_tool_result,
    build_read_mcp_server,
    build_write_mcp_server,
    compute_mcp_manifest_snapshot,
    format_validation_error,
    sanitize_tool_description,
    truncate_head_tail,
)
from finops_agent.privacy.redactor import PLACEHOLDER_PATTERN, PIIType
from finops_agent.rag.clients import DashScopeEmbeddingClient, DashScopeRerankClient
from finops_agent.rag.retriever import HybridRetriever
from finops_agent.rag.tokenizer import FinOpsTokenizer

TEST_CONTEXT_SECRET = "test-hmac-secret-" + "0" * 47
TEST_CHATWOOT_TOKEN = "test-cw-token-" + "c" * 24
FIXED_NOW = 1_766_800_000
PINNED_MANIFEST_SHA256 = "7e3004e86d83f060d60bcf00f192f8b3bc15beb23179e3df1d47ae2b1accdc0a"
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "MCP_CONTEXT_HMAC_SECRET": SecretStr(TEST_CONTEXT_SECRET),
        "CHATWOOT_BASE_URL": "http://chatwoot.local",
        "CHATWOOT_SERVICE_TOKEN": SecretStr(TEST_CHATWOOT_TOKEN),
        **overrides,
    }
    return Settings(**kwargs)


def _sample_context(*, ts: int = FIXED_NOW, **overrides: Any) -> FinOpsContext:
    data: dict[str, Any] = {
        "account_id": 101,
        "conversation_id": 5001,
        "thread_id": "conv:101:5001",
        "job_id": uuid.UUID("11111111-2222-4333-8444-555555555555"),
        "fencing_epoch": 3,
        "operator_role": "agent_worker",
        "clearance_level": 1,
        "ts": ts,
    }
    data.update(overrides)
    return FinOpsContext(**data)


def test_finops_context_sign_verify_and_skew_boundaries() -> None:
    ctx = _sample_context(ts=FIXED_NOW)
    raw_header, signature = sign_finops_context(ctx, TEST_CONTEXT_SECRET)

    verified = verify_finops_context(
        raw_header,
        signature,
        TEST_CONTEXT_SECRET,
        now=FIXED_NOW,
        max_skew_seconds=30,
    )
    assert verified == ctx

    # Boundary: +29s, -29s, and exact +30s pass
    for delta in (-29, 29, 30, -30):
        ok = verify_finops_context(
            raw_header,
            signature,
            TEST_CONTEXT_SECRET,
            now=FIXED_NOW + delta,
            max_skew_seconds=30,
        )
        assert ok.account_id == 101

    # Boundary: +31s and -31s rejected fail-closed with 403
    for delta in (-31, 31):
        with pytest.raises(MCPContextInvalidError) as exc_info:
            verify_finops_context(
                raw_header,
                signature,
                TEST_CONTEXT_SECRET,
                now=FIXED_NOW + delta,
                max_skew_seconds=30,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.error_code == "CONTEXT_TIMESTAMP_EXPIRED"


def test_finops_context_rejects_tampered_signature_missing_headers_and_bad_secrets() -> None:
    ctx = _sample_context(ts=FIXED_NOW)
    raw_header, signature = sign_finops_context(ctx, TEST_CONTEXT_SECRET)

    # Tampered signature
    tampered_sig = ("0" if signature[0] != "0" else "1") + signature[1:]
    with pytest.raises(MCPContextInvalidError) as tamper_exc:
        verify_finops_context(raw_header, tampered_sig, TEST_CONTEXT_SECRET, now=FIXED_NOW)
    assert tamper_exc.value.status_code == 403

    # Uppercase signature rejected (must be lowercase hex)
    with pytest.raises(MCPContextInvalidError):
        verify_finops_context(raw_header, signature.upper(), TEST_CONTEXT_SECRET, now=FIXED_NOW)

    # Missing header or signature -> 401
    with pytest.raises(MCPContextMissingError) as missing_exc:
        verify_finops_context(None, signature, TEST_CONTEXT_SECRET, now=FIXED_NOW)
    assert missing_exc.value.status_code == 401

    with pytest.raises(MCPContextMissingError):
        verify_finops_context(raw_header, None, TEST_CONTEXT_SECRET, now=FIXED_NOW)

    # Unset / blank / placeholder secret fails closed -> 403
    for bad_secret in (
        None,
        "",
        "   ",
        "replace_with_32byte_hex_context_hmac_secret",
        SecretStr("placeholder"),
    ):
        with pytest.raises(MCPContextInvalidError) as sec_exc:
            sign_finops_context(ctx, bad_secret)
        assert sec_exc.value.status_code == 403
        assert sec_exc.value.error_code == "CONTEXT_SECRET_UNCONFIGURED"

        with pytest.raises(MCPContextInvalidError) as verify_sec_exc:
            verify_finops_context(raw_header, signature, bad_secret, now=FIXED_NOW)
        assert verify_sec_exc.value.status_code == 403


def test_finops_context_enforces_extra_forbid_bool_guards_and_thread_id_binding() -> None:
    with pytest.raises(ValidationError):
        _sample_context(extra_field="forbid_me")

    with pytest.raises(ValidationError):
        _sample_context(account_id=True)

    with pytest.raises(ValidationError):
        _sample_context(fencing_epoch=False)

    # thread_id must strictly match conv:{account_id}:{conversation_id}
    with pytest.raises(ValidationError, match="thread_id"):
        _sample_context(thread_id="conv:101:9999")

    with pytest.raises(ValidationError, match="thread_id"):
        _sample_context(thread_id="conv:202:5001")

    with pytest.raises(ValidationError, match="thread_id"):
        _sample_context(thread_id="arbitrary-thread")


@pytest.mark.asyncio
async def test_mcp_internal_security_middleware_blocks_proxy_headers_and_binds_contextvar() -> None:
    observed_account_ids: list[int | None] = []

    async def inner_app(scope: Scope, receive: Receive, send: Send) -> None:
        _ = (scope, receive)
        ctx = get_verified_finops_context()
        observed_account_ids.append(ctx.account_id if ctx is not None else None)
        resp = JSONResponse({"account_id": ctx.account_id if ctx else None})
        await resp(scope, receive, send)

    settings = _unit_settings()
    wrapped = MCPInternalSecurityMiddleware(
        inner_app,
        settings=settings,
        clock=lambda: float(FIXED_NOW),
    )
    ctx = _sample_context(ts=FIXED_NOW)
    valid_headers = build_finops_context_headers(ctx, TEST_CONTEXT_SECRET)

    transport = httpx.ASGITransport(app=wrapped)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Valid request binds ContextVar and resets afterward
        ok_resp = await client.post("/", headers=valid_headers)
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {"account_id": 101}
        assert observed_account_ids == [101]
        assert get_verified_finops_context() is None

        # 2. Missing headers -> 401
        missing_resp = await client.post("/")
        assert missing_resp.status_code == 401

        # 3. X-Forwarded-For -> 403 even with valid signed context headers
        xff_headers = {**valid_headers, "X-Forwarded-For": "203.0.113.10"}
        xff_resp = await client.post("/", headers=xff_headers)
        assert xff_resp.status_code == 403
        assert xff_resp.json()["error_code"] == "PROXY_HEADER_FORBIDDEN"

        # 4. Forwarded (mixed case) and extended proxy headers -> 403
        for proxy_header, proxy_val in (
            ("fOrWaRdEd", "for=198.51.100.7"),
            ("X-Real-IP", "203.0.113.42"),
            ("X-Forwarded-Host", "evil.example.com"),
            ("X-Forwarded-Proto", "https"),
        ):
            fwd_headers = {**valid_headers, proxy_header: proxy_val}
            fwd_resp = await client.post("/", headers=fwd_headers)
            assert fwd_resp.status_code == 403
            assert fwd_resp.json()["error_code"] == "PROXY_HEADER_FORBIDDEN"

        # 5. Tampered signature -> 403
        bad_headers = {
            CONTEXT_HEADER_NAME: valid_headers[CONTEXT_HEADER_NAME],
            CONTEXT_SIGNATURE_HEADER_NAME: "0" * 64,
        }
        bad_resp = await client.post("/", headers=bad_headers)
        assert bad_resp.status_code == 403


@pytest.mark.asyncio
async def test_fastapi_mcp_mounts_reject_proxy_headers_without_307_redirect() -> None:
    app = create_app(
        settings=_unit_settings(),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    ctx = _sample_context(ts=FIXED_NOW)
    headers = {
        **build_finops_context_headers(ctx, TEST_CONTEXT_SECRET),
        "X-Forwarded-For": "1.2.3.4",
    }

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
            follow_redirects=False,
        ) as client:
            for path in (
                "/internal/mcp/read",
                "/internal/mcp/read/",
                "/internal/mcp/write",
                "/internal/mcp/write/",
            ):
                resp = await client.post(path, headers=headers, json={})
                assert resp.status_code == 403
                assert resp.json()["error_code"] == "PROXY_HEADER_FORBIDDEN"


@pytest.mark.asyncio
async def test_ci_mcp_tool_schema_snapshot_and_metadata_hygiene() -> None:
    settings = _unit_settings()
    read_server = build_read_mcp_server(
        settings=settings,
        agent_pool_provider=lambda: None,
        core_pool_provider=lambda: None,
        retriever_provider=lambda: HybridRetriever(tokenizer=FinOpsTokenizer()),
    )
    write_server = build_write_mcp_server(
        settings=settings,
        agent_pool_provider=lambda: None,
        core_pool_provider=lambda: None,
        chatwoot_client_provider=lambda: None,
    )

    read_tools = await read_server.list_tools()
    write_tools = await write_server.list_tools()

    read_names = {tool.name for tool in read_tools}
    write_names = {tool.name for tool in write_tools}

    assert read_names == {
        "search_policies",
        "get_account_summary",
        "list_transactions",
        "get_dispute_status",
    }
    assert write_names == {
        "issue_dispute_adjustment",
        "update_account_status",
        "post_private_note",
    }
    # Zero cross-bleed between read and write gateways
    assert read_names.isdisjoint(write_names)

    # Zero shell, filesystem, or arbitrary URL tools
    forbidden_substrings = (
        "shell",
        "bash",
        "exec",
        "command",
        "file",
        "disk",
        "http",
        "url",
        "curl",
    )
    for tool_name in read_names | write_names:
        lowered = tool_name.lower()
        assert not any(bad in lowered for bad in forbidden_substrings)

    # Verify every tool schema enforces additionalProperties == False and metadata hygiene
    manifest, digest = await compute_mcp_manifest_snapshot(read_server, write_server)
    for group in ("read", "write"):
        for tool_def in manifest[group]:
            desc = tool_def["description"]
            schema = tool_def["inputSchema"]
            assert isinstance(desc, str) and 1 <= len(desc) <= MAX_TOOL_DESCRIPTION_CHARS
            assert _CONTROL_CHAR_RE.search(desc) is None
            assert schema.get("additionalProperties") is False
            # Tenant/conversation identifiers must never be LLM-supplied on read or note tools
            props = schema.get("properties", {})
            assert "account_id" not in props
            assert "conversation_id" not in props
            assert "caller_clearance" not in props

    # Pinned canonical SHA-256 manifest digest (CI schema-snapshot lock)
    assert digest == PINNED_MANIFEST_SHA256


def test_sanitize_tool_description_strips_control_chars_and_caps_length() -> None:
    dirty = "Safe\x00 tool\x07\n description\x1f with\x7f controls"
    cleaned = sanitize_tool_description(dirty)
    assert _CONTROL_CHAR_RE.search(cleaned) is None
    assert cleaned == "Safe tool description with controls"

    oversized = "A" * (MAX_TOOL_DESCRIPTION_CHARS + 500)
    capped = sanitize_tool_description(oversized)
    assert len(capped) == MAX_TOOL_DESCRIPTION_CHARS


@pytest.mark.asyncio
async def test_chatwoot_private_note_client_success_pii_scrub_and_display_masks() -> None:
    settings = _unit_settings()
    captured_requests: list[httpx.Request] = []

    def _capture(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(200, json={"id": 8888, "private": True})

    with respx.mock(assert_all_called=True) as mock_router:
        route = mock_router.post(
            "http://chatwoot.local/api/v1/accounts/101/conversations/5001/messages"
        ).mock(side_effect=_capture)

        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            result = await client.post_private_note(
                account_id=101,
                conversation_id=5001,
                source_id="finops:101:5001:idem-note-1",
                content=(
                    "已核实卡号 {card}\uff0c客户手机 13800138000 和身份证 11010519491231002X "
                    "及邮箱 user@example.com 均不得明文写入。"
                ),
                masked_values={"{card}": (PIIType.BANK_CARD, "6222-0202-0011-2233-453")},
            )

        assert route.called
        assert len(captured_requests) == 1
        sent_req = captured_requests[0]
        assert sent_req.headers["api_access_token"] == TEST_CHATWOOT_TOKEN
        sent_body = json.loads(sent_req.content.decode("utf-8"))
        assert sent_body["private"] is True
        assert sent_body["message_type"] == "outgoing"
        assert sent_body["source_id"] == "finops:101:5001:idem-note-1"
        assert "6222****3453" in sent_body["content"]
        for raw_pii in (
            "6222020200112233453",
            "13800138000",
            "11010519491231002X",
            "user@example.com",
        ):
            assert raw_pii not in sent_body["content"]

        assert result.message_id == 8888
        assert result.private is True
        assert result.source_id == "finops:101:5001:idem-note-1"


@pytest.mark.asyncio
async def test_chatwoot_private_note_client_errors_and_timeout_never_leak_token() -> None:
    settings = _unit_settings()

    # 1. Missing/placeholder service token fails closed
    async with httpx.AsyncClient() as http_client:
        bad_client = ChatwootPrivateNoteClient(
            http_client=http_client,
            settings=_unit_settings(CHATWOOT_SERVICE_TOKEN=None),
        )
        with pytest.raises(ChatwootConfigError):
            await bad_client.post_private_note(
                account_id=101,
                conversation_id=5001,
                source_id="finops:101:5001:unconfigured",
                content="hello",
            )

    # 2. Transport error wraps with `from None` and zero token leak
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(
            "http://chatwoot.local/api/v1/accounts/101/conversations/5001/messages"
        ).mock(side_effect=httpx.ConnectError(f"failed with token={TEST_CHATWOOT_TOKEN}"))

        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            with pytest.raises(ChatwootWritebackError) as err_info:
                await client.post_private_note(
                    account_id=101,
                    conversation_id=5001,
                    source_id="finops:101:5001:conn-err",
                    content="hello",
                )
            assert err_info.value.__cause__ is None
            assert err_info.value.__suppress_context__ is True
            assert err_info.value.definite_failure is False
            assert TEST_CHATWOOT_TOKEN not in str(err_info.value)

    # 3. Wall-clock asyncio.timeout cap
    slow_handler_entered = False

    async def slow_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal slow_handler_entered
        slow_handler_entered = True
        await asyncio.sleep(0.5)
        return httpx.Response(200, json={"id": 1})

    with respx.mock(assert_all_called=False) as mock_router:
        mock_router.post(
            "http://chatwoot.local/api/v1/accounts/101/conversations/5001/messages"
        ).mock(side_effect=slow_handler)

        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(
                http_client=http_client,
                settings=settings,
                timeout_seconds=0.05,
            )
            with pytest.raises(ChatwootWritebackError) as timeout_info:
                await client.post_private_note(
                    account_id=101,
                    conversation_id=5001,
                    source_id="finops:101:5001:timeout",
                    content="hello",
                )
            assert slow_handler_entered is True
            assert timeout_info.value.__cause__ is None
            assert timeout_info.value.definite_failure is False
            assert "timed out" in str(timeout_info.value)
            assert TEST_CHATWOOT_TOKEN not in str(timeout_info.value)

    # 4. HTTP 500 error is definite_failure=True and never leaks token
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.post(
            "http://chatwoot.local/api/v1/accounts/101/conversations/5001/messages"
        ).mock(return_value=httpx.Response(500, text=f"secret={TEST_CHATWOOT_TOKEN}"))

        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            with pytest.raises(ChatwootWritebackError) as http_err:
                await client.post_private_note(
                    account_id=101,
                    conversation_id=5001,
                    source_id="finops:101:5001:http500",
                    content="hello",
                )
            assert http_err.value.definite_failure is True
            assert "500" in str(http_err.value)
            assert TEST_CHATWOOT_TOKEN not in str(http_err.value)


@pytest.mark.asyncio
async def test_chatwoot_find_private_note_by_source_id_shapes_and_token_isolation() -> None:
    settings = _unit_settings()
    url = "http://chatwoot.local/api/v1/accounts/101/conversations/5001/messages"
    target_source_id = "finops:101:5001:reconcile-key"

    # 1. Dict {"payload": [...]} shape: ignores non-private & mismatched notes, scrubs PII
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(url).mock(
            return_value=httpx.Response(
                200,
                json={
                    "payload": [
                        {
                            "id": 1001,
                            "private": False,
                            "source_id": target_source_id,
                            "content": "public note ignored",
                        },
                        {
                            "id": 1002,
                            "private": True,
                            "source_id": "finops:101:5001:other-key",
                            "content": "other private note",
                        },
                        {
                            "id": 1003,
                            "private": True,
                            "source_id": target_source_id,
                            "content": "Reconciled note phone 13800138000",
                        },
                    ]
                },
            )
        )
        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            found = await client.find_private_note_by_source_id(101, 5001, target_source_id)
        assert found is not None
        assert found.message_id == 1003
        assert found.source_id == target_source_id
        assert found.private is True
        assert "13800138000" not in found.content

    # 2. Top-level list shape and absent match
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(url).mock(
            return_value=httpx.Response(
                200,
                json=[
                    {
                        "id": 2001,
                        "private": True,
                        "source_id": target_source_id,
                        "content": "list shape note",
                    }
                ],
            )
        )
        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            found_list = await client.find_private_note_by_source_id(101, 5001, target_source_id)
        assert found_list is not None
        assert found_list.message_id == 2001

    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(url).mock(return_value=httpx.Response(200, json={"payload": []}))
        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            missing = await client.find_private_note_by_source_id(101, 5001, target_source_id)
        assert missing is None

    # 3. Transport failure on lookup wraps with from None and definite_failure=False
    with respx.mock(assert_all_called=True) as mock_router:
        mock_router.get(url).mock(
            side_effect=httpx.ReadTimeout(f"timeout token={TEST_CHATWOOT_TOKEN}")
        )
        async with httpx.AsyncClient() as http_client:
            client = ChatwootPrivateNoteClient(http_client=http_client, settings=settings)
            with pytest.raises(ChatwootWritebackError) as lookup_err:
                await client.find_private_note_by_source_id(101, 5001, target_source_id)
        assert lookup_err.value.__cause__ is None
        assert lookup_err.value.definite_failure is False
        assert TEST_CHATWOOT_TOKEN not in str(lookup_err.value)


def test_concise_validation_error_and_secret_scrubbing() -> None:
    fernet_secret = Fernet.generate_key().decode("ascii")
    settings = _unit_settings(
        POSTGRES_PASSWORD=SecretStr("super_secret_pg_pass_99"),
        MCP_CORE_DB_PASSWORD=SecretStr("super_secret_core_pass_88"),
        PROPOSAL_HMAC_SECRET=SecretStr("proposal_hmac_secret_77"),
        PII_VAULT_FERNET_KEY=SecretStr(fernet_secret),
        EMBEDDING_API_KEY=SecretStr("sk-embed-secret-66"),
        RERANK_API_KEY=SecretStr("sk-rerank-secret-55"),
    )

    with pytest.raises(ValidationError) as exc_info:
        ListTransactionsArgs.model_validate(
            {
                "limit": 21,
                "account_id": 999,
            }
        )

    formatted = format_validation_error("list_transactions", exc_info.value, settings=settings)
    assert formatted["ok"] is False
    assert formatted["status_code"] == 422
    assert formatted["error_code"] == "VALIDATION_ERROR"
    assert formatted["missing_fields"] == ["core_account_id"]
    assert formatted["extra_fields"] == ["account_id"]
    assert any(err["field"] == "limit" for err in formatted["errors"])

    # Utility head/tail truncation at 1,500 chars
    long_text = (
        "HEAD_START phone=13800138000 "
        + ("frame_line_content\n" * 200)
        + " TAIL_END card=6222020200112233453"
    )
    truncated = truncate_head_tail(long_text, max_chars=MAX_ERROR_TRACEBACK_CHARS)
    assert len(truncated) <= MAX_ERROR_TRACEBACK_CHARS
    assert truncated.startswith("HEAD_START")
    assert truncated.endswith("6222020200112233453")
    assert "...[truncated]..." in truncated

    # build_error_tool_result scrubs ALL configured secrets and PII and never includes traceback
    tool_err = build_error_tool_result(
        status_code=422,
        error_code="VALIDATION_ERROR",
        message=(
            "Failed with phone 13800138000 pg=super_secret_pg_pass_99 "
            f"core=super_secret_core_pass_88 fernet={fernet_secret} "
            f"cw={TEST_CHATWOOT_TOKEN} ctx={TEST_CONTEXT_SECRET} "
            "prop=proposal_hmac_secret_77 emb=sk-embed-secret-66 rr=sk-rerank-secret-55"
        ),
        tool_name="list_transactions",
        settings=settings,
    )
    assert tool_err.is_error is True
    first_block = tool_err.content[0]
    assert isinstance(first_block, TextContent)
    payload = json.loads(first_block.text)
    assert "traceback" not in payload
    for secret_val in (
        "13800138000",
        "super_secret_pg_pass_99",
        "super_secret_core_pass_88",
        fernet_secret,
        TEST_CHATWOOT_TOKEN,
        TEST_CONTEXT_SECRET,
        "proposal_hmac_secret_77",
        "sk-embed-secret-66",
        "sk-rerank-secret-55",
    ):
        assert secret_val not in payload["message"]


def test_arg_schemas_enforce_idempotency_key_128_and_pg_bigint_min_exclusion() -> None:
    key_128 = "k" * 128
    key_129 = "k" * 129

    # 128-char idempotency_key passes across all write arg models & core request
    ok_adj = IssueDisputeAdjustmentArgs(
        idempotency_key=key_128,
        core_account_id="ACC-1",
        expected_ledger_version=1,
        amount_cents=PG_BIGINT_SAFE_MIN,
        merchant_name="Signed Negative Boundary",
    )
    assert ok_adj.amount_cents == -(2**63 - 1)
    assert len(ok_adj.idempotency_key) == 128

    ok_status = UpdateAccountStatusArgs(
        idempotency_key=key_128,
        core_account_id="ACC-1",
        expected_ledger_version=1,
        current_status="active",
        target_status="frozen",
    )
    assert len(ok_status.idempotency_key) == 128

    ok_note = PostPrivateNoteArgs(idempotency_key=key_128, content="ok")
    assert len(ok_note.idempotency_key) == 128

    ok_core_req = DisputeAdjustmentRequest(
        chatwoot_account_id=1,
        core_account_id="ACC-1",
        expected_ledger_version=1,
        amount_cents=PG_BIGINT_SAFE_MIN,
        merchant_name="Signed Negative Boundary",
        idempotency_key=key_128,
    )
    assert ok_core_req.amount_cents == PG_BIGINT_SAFE_MIN

    # 129-char idempotency_key rejected across all write arg models & core request
    with pytest.raises(ValidationError):
        IssueDisputeAdjustmentArgs(
            idempotency_key=key_129,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=100,
            merchant_name="Too Long Key",
        )
    with pytest.raises(ValidationError):
        UpdateAccountStatusArgs(
            idempotency_key=key_129,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            current_status="active",
            target_status="frozen",
        )
    with pytest.raises(ValidationError):
        PostPrivateNoteArgs(idempotency_key=key_129, content="too long key")
    with pytest.raises(ValidationError):
        DisputeAdjustmentRequest(
            chatwoot_account_id=1,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=100,
            merchant_name="Too Long Key",
            idempotency_key=key_129,
        )

    # PG_BIGINT_MIN (-2**63) rejected to prevent abs() overflow
    with pytest.raises(ValidationError):
        IssueDisputeAdjustmentArgs(
            idempotency_key="bigint-min-tool",
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=PG_BIGINT_MIN,
            merchant_name="Min Overflow",
        )
    with pytest.raises(ValidationError):
        DisputeAdjustmentRequest(
            chatwoot_account_id=1,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=PG_BIGINT_MIN,
            merchant_name="Min Overflow",
            idempotency_key="bigint-min-core",
        )


@pytest.mark.asyncio
async def test_mcp_tool_500_returns_opaque_error_id_without_traceback_or_log_secret_leak(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fernet_secret = Fernet.generate_key().decode("ascii")
    pg_secret = "test-db-pass-" + "x" * 16
    settings = _unit_settings(
        POSTGRES_PASSWORD=SecretStr(pg_secret),
        PII_VAULT_FERNET_KEY=SecretStr(fernet_secret),
    )

    class _ExplodingPool:
        def connection(self) -> Any:
            raise RuntimeError(
                f"Boom pg={pg_secret} fernet={fernet_secret} "
                f"cw={TEST_CHATWOOT_TOKEN} phone=13800138000 card=6222020200112233453"
            )

    def _exploding_pool_provider() -> Any:
        return _ExplodingPool()

    read_server = build_read_mcp_server(
        settings=settings,
        agent_pool_provider=_exploding_pool_provider,
        core_pool_provider=lambda: None,
        retriever_provider=lambda: HybridRetriever(tokenizer=FinOpsTokenizer()),
    )

    from finops_agent.mcp.context import bind_finops_context, reset_finops_context

    ctx = _sample_context(ts=FIXED_NOW)
    token = bind_finops_context(ctx)
    try:
        with caplog.at_level(logging.ERROR, logger="finops_agent.mcp.servers"):
            result = await read_server.call_tool(
                "search_policies",
                {"query": "dispute refund"},
            )
    finally:
        reset_finops_context(token)

    assert isinstance(result, CallToolResult)
    assert result.is_error is True
    first_block = result.content[0]
    assert isinstance(first_block, TextContent)
    raw_text = first_block.text
    body = json.loads(raw_text)

    assert set(body.keys()) == {"status_code", "error_code", "message", "error_id"}
    assert body["status_code"] == 500
    assert body["error_code"] == "INTERNAL_TOOL_ERROR"
    assert body["message"] == "Internal tool execution failed."
    assert "traceback" not in body
    parsed_error_id = uuid.UUID(body["error_id"])
    assert str(parsed_error_id) == body["error_id"]

    # Verify structured safe metadata was logged and ZERO secrets/PII/tracebacks leaked
    assert body["error_id"] in caplog.text
    assert "search_policies" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "Traceback (most recent call last)" not in caplog.text
    for forbidden in (
        pg_secret,
        fernet_secret,
        TEST_CHATWOOT_TOKEN,
        "13800138000",
        "6222020200112233453",
        "Boom",
    ):
        assert forbidden not in raw_text
        assert forbidden not in caplog.text


@pytest.mark.asyncio
async def test_detokenize_and_canonicalize_enforces_vault_boundary_and_blank_canonical() -> None:
    class _DummyVault:
        def __init__(self, mapping: dict[str, str]) -> None:
            self._mapping = mapping

        async def detokenize(
            self,
            _conn: Any,
            _session_id: str,
            text: str,
            *,
            now: Any = None,
        ) -> str:
            _ = now
            return self._mapping.get(text, text)

    vault: Any = _DummyVault(
        {
            "PII:BANK_CARD_1": "6222-0202-0011-2233-453",
            "PII:BANK_CARD_2": "---",
        }
    )
    dummy_conn: Any = object()

    # Valid vaulted placeholder resolves & canonicalizes
    assert (
        await detokenize_and_canonicalize(
            dummy_conn,
            vault=vault,
            session_id="conv:101:5001",
            pii_type=PIIType.BANK_CARD,
            token_or_value="PII:BANK_CARD_1",
        )
        == "6222020200112233453"
    )

    # Default require_vault_token=True rejects raw plaintext card, "---", and missing vault tokens
    for bad_token in ("6222020200112233453", "---", "PII:BANK_CARD_99", "PII:BANK_CARD_2"):
        with pytest.raises(PIITokenResolutionError) as err_info:
            await detokenize_and_canonicalize(
                dummy_conn,
                vault=vault,
                session_id="conv:101:5001",
                pii_type=PIIType.BANK_CARD,
                token_or_value=bad_token,
            )
        assert "6222020200112233453" not in str(err_info.value)

    # Even with require_vault_token=False, blank canonical value ("---") is still rejected
    with pytest.raises(PIITokenResolutionError):
        await detokenize_and_canonicalize(
            dummy_conn,
            vault=vault,
            session_id="conv:101:5001",
            pii_type=PIIType.BANK_CARD,
            token_or_value="---",
            require_vault_token=False,
        )


def test_redaction_mandatory_coercion_non_primitives_case_insensitive_and_budget_bounds() -> None:
    class _OpaqueObj:
        def __str__(self) -> str:
            return "Callback 13800138000 for li ming"

    payload: dict[str, Any] = {
        "HOLDER_NAME": "Li Ming",
        "CARD_NO": 6222020200112233999,
        "Phone": [13800138000, Decimal("13900139001")],
        "Email": "LiMing@Example.com",
        "free_note": "Supervisor LI MING confirmed contact with li ming.",
        "err_obj": RuntimeError("Leaked email ops@example.org"),
        "custom_obj": _OpaqueObj(),
    }

    redacted = redact_mcp_payload(payload)
    serialized = json.dumps(redacted, ensure_ascii=False)
    for forbidden in (
        "Li Ming",
        "LI MING",
        "li ming",
        "6222020200112233999",
        "13800138000",
        "13900139001",
        "LiMing@Example.com",
        "ops@example.org",
    ):
        assert forbidden not in serialized

    assert redacted["HOLDER_NAME"] == "PII:PERSON_1"
    assert redacted["CARD_NO"] == "PII:BANK_CARD_1"
    assert redacted["Phone"] == ["PII:PHONE_1", "PII:PHONE_2"]
    assert redacted["Email"] == "PII:EMAIL_1"
    assert redacted["free_note"].count("PII:PERSON_1") == 2
    assert isinstance(redacted["err_obj"], str) and "PII:EMAIL_2" in redacted["err_obj"]
    assert isinstance(redacted["custom_obj"], str)
    assert "PII:PHONE_1" in redacted["custom_obj"]
    assert "PII:PERSON_1" in redacted["custom_obj"]

    # Strategy 1: updates count and preserves total_count when list is trimmed
    list_payload = {
        "count": 25,
        "transactions": [{"id": f"TX-{i}", "note": "N" * 120} for i in range(25)],
    }
    trimmed = enforce_output_budget(list_payload, tool_name="list_transactions", max_chars=1_200)
    assert trimmed["truncated"] is True
    assert trimmed["total_count"] == 25
    assert trimmed["count"] == len(trimmed["transactions"])
    assert trimmed["count"] + trimmed["omitted_items"] == 25
    assert (
        len(json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)) <= 1_200
    )

    # Strategy 2: clamps oversized tool_name, never slices mid-PII placeholder, stays <= max_chars
    giant_tool_name = "tool_" + ("x" * 300)
    token_heavy = {
        "body": (" " + "PII:BANK_CARD_12345") * 120,
    }
    for budget in (128, 160, 220, 255):
        bounded = enforce_output_budget(
            token_heavy,
            tool_name=giant_tool_name,
            max_chars=budget,
        )
        compact = json.dumps(bounded, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        assert len(compact) <= budget
        assert bounded["truncated"] is True
        preview = bounded["preview"]
        # Ensure preview does not end with a sliced partial PII: placeholder
        last_pii_idx = preview.rfind("PII:")
        if last_pii_idx != -1:
            tail = preview[last_pii_idx:]
            assert PLACEHOLDER_PATTERN.match(tail) is not None


@pytest.mark.asyncio
async def test_fastapi_lifespan_wires_cloud_rag_clients_conditionally() -> None:
    # 1. Placeholder / unset keys keep both cloud clients None (zero outbound HTTP)
    placeholder_app = create_app(
        settings=_unit_settings(
            EMBEDDING_API_KEY=SecretStr("replace_with_embedding_api_key"),
            RERANK_API_KEY=SecretStr(""),
        ),
        preload_tokenizer=False,
    )
    async with placeholder_app.router.lifespan_context(placeholder_app):
        retriever_off = placeholder_app.state.rag_retriever
        assert retriever_off._embedding_client is None
        assert retriever_off._rerank_client is None

    # 2. Non-placeholder keys wire DashScopeEmbeddingClient & DashScopeRerankClient
    wired_app = create_app(
        settings=_unit_settings(
            EMBEDDING_API_KEY=SecretStr("sk-live-test-embedding-key"),
            RERANK_API_KEY=SecretStr("sk-live-test-rerank-key"),
        ),
        preload_tokenizer=False,
    )
    async with wired_app.router.lifespan_context(wired_app):
        retriever_on = wired_app.state.rag_retriever
        assert isinstance(retriever_on._embedding_client, DashScopeEmbeddingClient)
        assert isinstance(retriever_on._rerank_client, DashScopeRerankClient)


@pytest.mark.asyncio
async def test_core_pool_unconfigured_fails_closed_with_503() -> None:
    app = create_app(
        settings=_unit_settings(
            POSTGRES_HOST="127.0.0.1",
            POSTGRES_DB="finops_agent",
            POSTGRES_USER="agent_app",
            MCP_CORE_DB_PASSWORD=SecretStr(""),
        ),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    ctx = _sample_context(ts=FIXED_NOW)
    headers = {
        "Accept": "application/json, text/event-stream",
        **build_finops_context_headers(ctx, TEST_CONTEXT_SECRET),
    }

    async with app.router.lifespan_context(app):
        assert app.state.mcp_core_pool is None
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/internal/mcp/read",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": "pool-check",
                    "method": "tools/call",
                    "params": {
                        "name": "get_account_summary",
                        "arguments": {"core_account_id": "ACC-1001-ACTIVE"},
                    },
                },
            )
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert result["isError"] is True
        body = json.loads(result["content"][0]["text"])
        assert body["status_code"] == 503
        assert body["error_code"] == "CORE_POOL_UNAVAILABLE"


@pytest.mark.asyncio
async def test_mcp_transport_security_host_origin_and_crafted_paths() -> None:
    ctx = _sample_context(ts=FIXED_NOW)
    valid_headers = {
        "Accept": "application/json, text/event-stream",
        **build_finops_context_headers(ctx, TEST_CONTEXT_SECRET),
    }
    list_body: dict[str, Any] = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}

    # 1. Production mode rejects Host: testserver (421), evil Host (421), and any Origin (403),
    #    while allowing internal loopback and Docker service Host headers.
    prod_app = create_app(
        settings=_unit_settings(APP_ENV="production"),
        preload_tokenizer=False,
        clock=lambda: float(FIXED_NOW),
    )
    async with prod_app.router.lifespan_context(prod_app):
        transport = httpx.ASGITransport(app=prod_app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://127.0.0.1:8000",
            follow_redirects=False,
        ) as client:
            ok_loopback = await client.post(
                "/internal/mcp/read", headers=valid_headers, json=list_body
            )
            assert ok_loopback.status_code == 200

            ok_agent = await client.post(
                "/internal/mcp/read",
                headers={**valid_headers, "Host": "agent:8000"},
                json=list_body,
            )
            assert ok_agent.status_code == 200

            bad_testserver = await client.post(
                "/internal/mcp/read",
                headers={**valid_headers, "Host": "testserver"},
                json=list_body,
            )
            assert bad_testserver.status_code == 421

            bad_host = await client.post(
                "/internal/mcp/read",
                headers={**valid_headers, "Host": "evil.example.com"},
                json=list_body,
            )
            assert bad_host.status_code == 421

            bad_origin = await client.post(
                "/internal/mcp/read",
                headers={**valid_headers, "Origin": "https://evil.example.com"},
                json=list_body,
            )
            assert bad_origin.status_code == 403

            # Crafted paths over HTTP: zero 307 redirects, zero middleware bypass
            for crafted_path in (
                "/internal/mcp/read//",
                "/internal/mcp/read?foo=1",
                "/internal/mcp/read/?foo=1",
                "/internal/mcp/write/../read",
                "/internal/mcp/read/extra",
            ):
                r_xff = await client.post(
                    crafted_path,
                    headers={**valid_headers, "X-Forwarded-For": "203.0.113.9"},
                    json=list_body,
                )
                assert r_xff.status_code == 403
                assert r_xff.json()["error_code"] == "PROXY_HEADER_FORBIDDEN"

                r_noauth = await client.post(crafted_path, json=list_body)
                assert r_noauth.status_code == 401

            # Case variations and unknown paths return 404 (never 307, never route bypass)
            for non_route in ("/internal/mcp/READ", "/internal/mcp/READ/", "/internal/mcp/unknown"):
                r_404 = await client.post(non_route, headers=valid_headers, json=list_body)
                assert r_404.status_code == 404

        # 2. Raw ASGI scope with unnormalized `/internal/mcp/write/..` (bypassing client normalization)
        sent_messages: list[dict[str, Any]] = []

        async def _receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def _send(message: Message) -> None:
            sent_messages.append(dict(message))

        raw_scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/internal/mcp/write/..",
            "raw_path": b"/internal/mcp/write/..",
            "query_string": b"",
            "headers": [
                (b"host", b"127.0.0.1:8000"),
                (b"forwarded", b"for=198.51.100.1"),
            ],
            "server": ("127.0.0.1", 8000),
            "client": ("127.0.0.1", 12345),
        }
        await prod_app(raw_scope, _receive, _send)
        start_msg = next(msg for msg in sent_messages if msg["type"] == "http.response.start")
        assert start_msg["status"] == 403
