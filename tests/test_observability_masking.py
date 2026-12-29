"""Unit tests for Langfuse v5 fail-closed dual-layer PII masking and client lifecycle."""

from __future__ import annotations

import json
import secrets
from collections.abc import Sequence
from types import MappingProxyType
from typing import Any, cast

import pytest
from langfuse import (
    Langfuse,
    MaskOtelSpansParams,
    OtelSpanData,
    OtelSpanIdentifier,
    OtelSpanPatch,
)
from pydantic import SecretStr, ValidationError

from finops_agent.config import Settings
from finops_agent.observability import (
    REDACTED_SECRET_VALUE,
    REDACTED_UNPARSEABLE_JSON,
    build_langfuse_mask_fn,
    build_langfuse_trace_metadata,
    build_mask_otel_spans_fn,
    create_session_callback_handler,
    init_langfuse_client,
    is_sensitive_key,
    redact_payload,
)
from finops_agent.privacy.redactor import PIIRedactor, PIIType, RedactionResult

VALID_ID_CARD = "11010519491231002X"
VALID_BANK_CARD = "6222020200112233453"
VALID_PHONE = "13800138000"
VALID_EMAIL = "alice.wu@example.com"


def _cleanup_langfuse_client(client: Langfuse | None, public_key: str) -> None:
    if client is None:
        return
    resources: object = getattr(client, "_resources", None)
    if resources is None:
        return
    instances: object = getattr(type(resources), "_instances", None)
    if isinstance(instances, dict):
        stale: object = cast(dict[str, Any], instances).pop(public_key, None)
        shutdown_fn: object = getattr(stale, "shutdown", None)
        if callable(shutdown_fn):
            shutdown_fn()


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {"_env_file": None, **overrides}
    return Settings(**kwargs)


def _make_span(
    *,
    trace_id: str,
    span_id: str,
    attributes: dict[str, Any],
    name: str = "test.span",
) -> tuple[OtelSpanIdentifier, OtelSpanData]:
    identifier = OtelSpanIdentifier(trace_id=trace_id, span_id=span_id)
    span = OtelSpanData(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=None,
        name=name,
        instrumentation_scope_name="langfuse-sdk",
        instrumentation_scope_version="5.3.0",
        attributes=MappingProxyType(attributes),
        resource_attributes=MappingProxyType({}),
    )
    return identifier, span


class _ExplodingRedactor(PIIRedactor):
    def redact(
        self,
        text: str,
        *,
        known_names: Sequence[str] | None = None,
        existing_placeholders: dict[tuple[PIIType, str], str] | None = None,
    ) -> RedactionResult:
        _ = (text, known_names, existing_placeholders)
        raise RuntimeError("simulated redactor crash")


def test_is_sensitive_key_detects_headers_and_secrets_without_token_metric_false_positives() -> (
    None
):
    for sensitive in (
        "authorization",
        "http.request.header.authorization",
        "http.response.header.set-cookie",
        "cookie",
        "x-api-key",
        "api_key",
        "langfuse_secret_key",
        "secret",
        "token",
        "access_token",
        "x-auth-token",
        "password",
        "db_password",
        "http.request.header.x-finops-context",
        "http.request.header.x-chatwoot-signature",
    ):
        assert is_sensitive_key(sensitive), f"expected sensitive key: {sensitive}"

    for safe in (
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "token_usage",
        "prompt_cache_hit_tokens",
        "cache_read_tokens",
        "langfuse.observation.input",
        "transaction_id",
        "",
    ):
        assert not is_sensitive_key(safe), f"unexpected false positive: {safe}"


def test_redact_payload_recursively_masks_nested_containers_and_sensitive_keys() -> None:
    payload: dict[str, Any] = {
        "customer": f"客户姓名:张伟, 手机号 {VALID_PHONE}, 邮箱 {VALID_EMAIL}",
        "documents": [
            f"身份证 {VALID_ID_CARD}",
            (f"卡号 {VALID_BANK_CARD}", "资金账号:6210123456789012"),
        ],
        "nested": {
            "authorization": "Bearer top-secret-jwt",
            "x-api-key": "sk-live-secret-value",
            "cookie": "session=abc123",
            "secret": SecretStr("hidden-secret"),
            "raw_bytes": f"phone={VALID_PHONE}".encode(),
            "token_usage": {"input_tokens": 120, "cache_read": 64},
            "transaction_id": "TXN-20261229-001",
            "amount_cents": 45000,
            "approved": True,
        },
    }

    redacted = redact_payload(payload, PIIRedactor())
    serialized = json.dumps(redacted, ensure_ascii=False)

    for leaked in (
        "张伟",
        VALID_PHONE,
        VALID_EMAIL,
        VALID_ID_CARD,
        VALID_BANK_CARD,
        "6210123456789012",
        "top-secret-jwt",
        "sk-live-secret-value",
        "session=abc123",
        "hidden-secret",
    ):
        assert leaked not in serialized

    assert isinstance(redacted["documents"][1], tuple)
    assert redacted["nested"]["authorization"] == REDACTED_SECRET_VALUE
    assert redacted["nested"]["x-api-key"] == REDACTED_SECRET_VALUE
    assert redacted["nested"]["cookie"] == REDACTED_SECRET_VALUE
    assert redacted["nested"]["secret"] == REDACTED_SECRET_VALUE
    assert redacted["nested"]["token_usage"] == {"input_tokens": 120, "cache_read": 64}
    assert redacted["nested"]["transaction_id"] == "TXN-20261229-001"
    assert redacted["nested"]["amount_cents"] == 45000
    assert redacted["nested"]["approved"] is True


def test_build_langfuse_mask_fn_masks_data_and_propagates_exceptions() -> None:
    mask_fn = build_langfuse_mask_fn(PIIRedactor())
    result = mask_fn(
        data={"prompt": f"联系 {VALID_PHONE}", "password": "plain-password"},
    )
    assert VALID_PHONE not in result["prompt"]
    assert "PII:PHONE_1" in result["prompt"]
    assert result["password"] == REDACTED_SECRET_VALUE

    exploding_mask = build_langfuse_mask_fn(_ExplodingRedactor())
    with pytest.raises(RuntimeError, match="simulated redactor crash"):
        exploding_mask(data="hello")


def test_mask_otel_spans_redacts_metadata_json_blocks_bad_json_and_deletes_headers() -> None:
    mask_otel_spans = build_mask_otel_spans_fn(PIIRedactor())
    trace_id = "a" * 32
    id1, span1 = _make_span(
        trace_id=trace_id,
        span_id="1" * 16,
        attributes={
            "http.request.header.authorization": "Bearer leaked-token",
            "http.response.header.set-cookie": "sid=secret",
            "http.request.header.x-api-key": "sk-key-123",
            "langfuse.trace.metadata.token": '"should-be-deleted"',
            "langfuse.trace.metadata.customer_note": json.dumps(
                f"客户姓名:张伟, 电话 {VALID_PHONE}", ensure_ascii=False
            ),
            "langfuse.observation.metadata.nested_ctx": json.dumps(
                {"email": VALID_EMAIL, "api_key": "secret-in-json"}, ensure_ascii=False
            ),
            "langfuse.trace.metadata.corrupt_json": f"{{not valid json {VALID_PHONE}",
            "langfuse.observation.input": json.dumps(
                {"card": VALID_BANK_CARD, "password": "pw123"}, ensure_ascii=False
            ),
            "custom.tags": (f"contact:{VALID_PHONE}", "safe-tag"),
            "gen_ai.usage.input_tokens": 256,
        },
    )
    id2, span2 = _make_span(
        trace_id=trace_id,
        span_id="2" * 16,
        attributes={"status": "ok", "gen_ai.usage.output_tokens": 42},
    )

    result = mask_otel_spans(
        params=MaskOtelSpansParams(spans=MappingProxyType({id1: span1, id2: span2}))
    )
    assert result is not None
    # Fail-closed coverage: EVERY input span has an explicit non-None OtelSpanPatch.
    assert set(result.span_patches.keys()) == {id1, id2}
    patch1 = result.span_patches[id1]
    patch2 = result.span_patches[id2]
    assert isinstance(patch1, OtelSpanPatch)
    assert isinstance(patch2, OtelSpanPatch)

    # Sensitive header/credential keys removed via delete_attributes.
    assert set(patch1.delete_attributes) == {
        "http.request.header.authorization",
        "http.response.header.set-cookie",
        "http.request.header.x-api-key",
        "langfuse.trace.metadata.token",
    }
    assert "gen_ai.usage.input_tokens" not in patch1.delete_attributes

    # Metadata JSON parsed, redacted, and re-serialized cleanly.
    masked_note = patch1.set_attributes["langfuse.trace.metadata.customer_note"]
    assert isinstance(masked_note, str)
    decoded_note = json.loads(masked_note)
    assert "张伟" not in decoded_note
    assert VALID_PHONE not in decoded_note
    assert "PII:PHONE_1" in decoded_note

    masked_nested = patch1.set_attributes["langfuse.observation.metadata.nested_ctx"]
    assert isinstance(masked_nested, str)
    decoded_nested = json.loads(masked_nested)
    assert decoded_nested["email"] == "PII:EMAIL_1"
    assert decoded_nested["api_key"] == REDACTED_SECRET_VALUE

    # Corrupt metadata JSON is conservatively blocked, never passed through.
    assert (
        patch1.set_attributes["langfuse.trace.metadata.corrupt_json"] == REDACTED_UNPARSEABLE_JSON
    )

    # Non-metadata JSON input and Sequence[str] attributes are redacted too.
    masked_input = patch1.set_attributes["langfuse.observation.input"]
    assert isinstance(masked_input, str)
    decoded_input = json.loads(masked_input)
    assert decoded_input["card"] == "PII:BANK_CARD_1"
    assert decoded_input["password"] == REDACTED_SECRET_VALUE
    assert patch1.set_attributes["custom.tags"] == ("contact:PII:PHONE_1", "safe-tag")

    # Clean span still produces an explicit empty patch (not omitted, not None).
    assert dict(patch2.set_attributes) == {}
    assert tuple(patch2.delete_attributes) == ()


def test_mask_otel_spans_reraises_unexpected_exception_fail_closed() -> None:
    exploding_hook = build_mask_otel_spans_fn(_ExplodingRedactor())
    id1, span1 = _make_span(
        trace_id="b" * 32,
        span_id="3" * 16,
        attributes={"langfuse.observation.input": f"phone {VALID_PHONE}"},
    )
    with pytest.raises(RuntimeError, match="simulated redactor crash"):
        exploding_hook(params=MaskOtelSpansParams(spans=MappingProxyType({id1: span1})))


def test_production_fail_closed_when_otel_masking_disabled() -> None:
    with pytest.raises(ValidationError, match="langfuse_mask_otel_spans"):
        _unit_settings(APP_ENV="production", LANGFUSE_MASK_OTEL_SPANS=False)

    # Non-production allows disabling OTEL masking explicitly.
    dev_settings = _unit_settings(APP_ENV="development", LANGFUSE_MASK_OTEL_SPANS=False)
    assert dev_settings.langfuse_mask_otel_spans is False

    # Defense-in-depth inside init_langfuse_client even if settings were mutated post-construction.
    mutated = _unit_settings(APP_ENV="production", LANGFUSE_MASK_OTEL_SPANS=True)
    mutated.langfuse_mask_otel_spans = False
    with pytest.raises(ValueError, match="langfuse_mask_otel_spans"):
        init_langfuse_client(mutated)


def test_init_langfuse_client_singleton_guard_and_independent_callback_handlers() -> None:
    disabled = _unit_settings(LANGFUSE_ENABLED=False)
    assert init_langfuse_client(disabled) is None

    missing_keys = _unit_settings(
        LANGFUSE_ENABLED=True, LANGFUSE_PUBLIC_KEY="", LANGFUSE_SECRET_KEY=""
    )
    with pytest.raises(ValueError, match="langfuse_public_key"):
        init_langfuse_client(missing_keys)

    pk = f"pk-lf-unit-{secrets.token_hex(8)}"
    sk = f"sk-lf-unit-{secrets.token_hex(8)}"
    settings = _unit_settings(
        APP_ENV="test",
        LANGFUSE_ENABLED=True,
        LANGFUSE_PUBLIC_KEY=pk,
        LANGFUSE_SECRET_KEY=SecretStr(sk),
        LANGFUSE_HOST="http://127.0.0.1:3999",
        LANGFUSE_MASK_OTEL_SPANS=True,
    )

    client: Langfuse | None = None
    try:
        client = init_langfuse_client(settings, PIIRedactor(), tracing_enabled=False)
        assert client is not None
        resources: object = getattr(client, "_resources", None)
        assert resources is not None
        assert callable(getattr(resources, "mask_otel_spans", None))
        assert callable(getattr(resources, "mask", None))

        # Every call creates a brand-new CallbackHandler instance with deterministic 32-hex trace_id.
        h1 = create_session_callback_handler(client, seed="dispute:conv-1:turn-1")
        h2 = create_session_callback_handler(client, seed="dispute:conv-1:turn-1")
        h3 = create_session_callback_handler(client, seed="dispute:conv-1:turn-2")
        assert h1 is not h2
        ctx1: Any = getattr(h1, "_trace_context", None)
        ctx2: Any = getattr(h2, "_trace_context", None)
        ctx3: Any = getattr(h3, "_trace_context", None)
        assert ctx1["trace_id"] == ctx2["trace_id"]
        assert len(ctx1["trace_id"]) == 32
        assert ctx1["trace_id"] != ctx3["trace_id"]

        with pytest.raises(ValueError, match="seed"):
            create_session_callback_handler(client, seed="   ")

        # Re-initializing with the same public_key detects pre-existing singleton mismatch and fails closed.
        with pytest.raises(RuntimeError, match="singleton already existed"):
            init_langfuse_client(settings, PIIRedactor(), tracing_enabled=False)
    finally:
        _cleanup_langfuse_client(client, pk)


def test_init_langfuse_client_detects_premature_unmasked_singleton() -> None:
    pk = f"pk-lf-hijack-{secrets.token_hex(8)}"
    sk = f"sk-lf-hijack-{secrets.token_hex(8)}"
    settings = _unit_settings(
        APP_ENV="test",
        LANGFUSE_ENABLED=True,
        LANGFUSE_PUBLIC_KEY=pk,
        LANGFUSE_SECRET_KEY=SecretStr(sk),
        LANGFUSE_MASK_OTEL_SPANS=True,
    )
    premature: Langfuse | None = None
    try:
        # Simulate premature client init without mask_otel_spans.
        premature = Langfuse(public_key=pk, secret_key=sk, tracing_enabled=False)
        with pytest.raises(RuntimeError, match="mask_otel_spans"):
            init_langfuse_client(settings, PIIRedactor(), tracing_enabled=False)
    finally:
        _cleanup_langfuse_client(premature, pk)


def test_build_langfuse_trace_metadata_enforces_200_char_json_limit() -> None:
    # Exact boundary: 198 ASCII chars -> JSON serialized '"aaa..."' is 200 chars.
    exact_198 = "a" * 198
    meta = build_langfuse_trace_metadata(
        session_id="conv:1:42",
        user_id="cw-acct:1",
        extra={"job_id": exact_198, "fencing_epoch": 7},
    )
    assert meta == {
        "langfuse_session_id": "conv:1:42",
        "langfuse_user_id": "cw-acct:1",
        "job_id": exact_198,
        "fencing_epoch": "7",
    }
    assert all(len(json.dumps(val, ensure_ascii=False)) <= 200 for val in meta.values())

    # 199 ASCII chars -> JSON length 201 -> raises ValueError by default.
    with pytest.raises(ValueError, match="exceeds 200"):
        build_langfuse_trace_metadata(session_id="conv:1:42", extra={"note": "b" * 199})

    # Optional truncation guarantees JSON-serialized length <= 200 even with escaped quotes.
    truncated = build_langfuse_trace_metadata(
        session_id="conv:1:42",
        extra={"note": '"' * 150},
        truncate=True,
    )
    assert len(json.dumps(truncated["note"], ensure_ascii=False)) <= 200

    bad_cases: tuple[dict[str, Any], ...] = (
        {"session_id": "   "},
        {"session_id": "conv:1:1", "user_id": "  "},
        {"session_id": "conv:1:1", "extra": {"empty": None}},
        {"session_id": "conv:1:1", "extra": {"langfuse_session_id": "override"}},
    )
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            build_langfuse_trace_metadata(**bad_kwargs)
