"""End-to-end OTel export and fail-closed masking regression tests for Langfuse v5."""

from __future__ import annotations

import dataclasses
import json
import secrets
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langfuse import Langfuse, MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel, SecretStr, ValidationError

from finops_agent.config import Settings
from finops_agent.observability import (
    REDACTED_SECRET_VALUE,
    REDACTED_UNPARSEABLE_JSON,
    build_langfuse_trace_metadata,
    build_mask_otel_spans_fn,
    create_session_callback_handler,
    init_langfuse_client,
    is_sensitive_key,
    redact_payload,
)
from finops_agent.privacy.redactor import PIIRedactor

VALID_ID_CARD = "11010519491231002X"
VALID_BANK_CARD = "6222020200112233453"
VALID_PHONE = "13800138000"
VALID_EMAIL = "alice.wu@example.com"


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {"_env_file": None, **overrides}
    return Settings(**kwargs)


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


class _SamplePayloadModel(BaseModel):
    customer: str
    accessToken: str
    secret_box: SecretStr


@dataclasses.dataclass
class _SampleDataclass:
    note: str
    clientSecret: str
    nested: _SamplePayloadModel


class _OpaqueUnredactable:
    def __init__(self, secret_text: str) -> None:
        self.secret_text = secret_text


def test_is_sensitive_key_covers_camel_case_and_all_segments_without_token_false_positives() -> (
    None
):
    for sensitive in (
        "accessToken",
        "clientSecret",
        "secretKey",
        "privateKey",
        "refreshToken",
        "xApiKey",
        "authToken",
        "setCookie",
        "http.request.header.authorization.0",
        "headers.x-api-key.raw",
        "nested.clientSecret.value",
    ):
        assert is_sensitive_key(sensitive), f"expected sensitive key: {sensitive}"

    for safe in (
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "token_usage",
        "prompt_cache_hit_tokens",
        "cache_read_tokens",
        "gen_ai.usage.input_tokens",
        "gen_ai.usage.output_tokens",
        "gen_ai.usage.total_tokens",
    ):
        assert not is_sensitive_key(safe), f"unexpected false positive: {safe}"


def test_redact_payload_covers_basemodel_dataclass_mapping_keys_and_bounded_nested_json() -> None:
    nested_json = json.dumps(
        {
            "inner": json.dumps(
                {
                    "note": "\\u5ba2\\u6237\\u59d3\\u540d:\\u5f20\\u4f1f " + VALID_PHONE,
                    "accessToken": "nested-tok-1",
                },
                ensure_ascii=True,
            )
        },
        ensure_ascii=False,
    )
    escaped_unicode_literal = f'"\\u5ba2\\u6237\\u59d3\\u540d:\\u5f20\\u4f1f {VALID_PHONE}"'
    model = _SamplePayloadModel(
        customer=f"客户姓名:张伟 {VALID_PHONE}",
        accessToken="tok-model-secret",
        secret_box=SecretStr("fernet-box-secret"),
    )
    dc = _SampleDataclass(note=f"邮箱 {VALID_EMAIL}", clientSecret="dc-secret", nested=model)
    payload: dict[str, Any] = {
        f"key_{VALID_PHONE}": "value",
        "dc": dc,
        "msg": HumanMessage(
            content=f"卡号 {VALID_BANK_CARD}", additional_kwargs={"refreshToken": "rt-1"}
        ),
        "nested_json": nested_json,
        "escaped_literal": escaped_unicode_literal,
    }

    redacted = redact_payload(payload, PIIRedactor())
    serialized = json.dumps(redacted, ensure_ascii=False)

    for leaked in (
        "张伟",
        VALID_PHONE,
        VALID_EMAIL,
        VALID_BANK_CARD,
        "tok-model-secret",
        "fernet-box-secret",
        "dc-secret",
        "rt-1",
        "nested-tok-1",
    ):
        assert leaked not in serialized

    assert "key_PII:PHONE_1" in redacted
    assert redacted["dc"]["clientSecret"] == REDACTED_SECRET_VALUE
    assert redacted["dc"]["nested"]["accessToken"] == REDACTED_SECRET_VALUE
    assert redacted["dc"]["nested"]["secret_box"] == REDACTED_SECRET_VALUE
    assert redacted["msg"]["additional_kwargs"]["refreshToken"] == REDACTED_SECRET_VALUE

    # Bounded recursion: depth > 4 stops JSON parsing and still runs PIIRedactor without crashing.
    deep = f"phone {VALID_PHONE}"
    for _ in range(6):
        deep = json.dumps({"v": deep}, ensure_ascii=False)
    deep_redacted = redact_payload(deep, PIIRedactor())
    assert VALID_PHONE not in deep_redacted


def test_e2e_langfuse_callback_handler_and_in_memory_span_exporter_redaction() -> None:
    pk = f"pk-lf-e2e-{secrets.token_hex(8)}"
    sk = f"sk-lf-e2e-{secrets.token_hex(8)}"
    exporter = InMemorySpanExporter()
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
        client = init_langfuse_client(
            settings, PIIRedactor(), tracing_enabled=True, span_exporter=exporter
        )
        assert client is not None
        handler = create_session_callback_handler(client, seed="e2e:dispute:42")
        meta = build_langfuse_trace_metadata(
            session_id="conv:1:42",
            user_id="acct:9",
            tags=["dispute", "l2-review"],
            trace_name="dispute-e2e-trace",
            extra={"job_id": "job-1"},
        )
        assert meta["langfuse_tags"] == ["dispute", "l2-review"]
        assert meta["langfuse_trace_name"] == "dispute-e2e-trace"

        nested_tool_args = json.dumps(
            {
                "customer_note": f"客户姓名:张伟, 电话 {VALID_PHONE}",
                "clientSecret": "tool-arg-secret",
            },
            ensure_ascii=True,
        )
        assert "\\u" in nested_tool_args

        def _emit_ai_response(_msg: HumanMessage) -> AIMessage:
            return AIMessage(
                content="已核查争议订单",
                tool_calls=[
                    {
                        "name": "lookup_dispute",
                        "args": {"raw_json": nested_tool_args},
                        "id": "call_e2e_1",
                        "type": "tool_call",
                    }
                ],
            )

        chain: RunnableLambda[HumanMessage, AIMessage] = RunnableLambda(_emit_ai_response)
        chain.invoke(
            HumanMessage(
                content=f"客户姓名:张伟, 手机 {VALID_PHONE}, 身份证 {VALID_ID_CARD}",
                additional_kwargs={"accessToken": "human-msg-secret"},
            ),
            config={"callbacks": [handler], "metadata": meta},
        )

        # Also emit a raw OTel span on the same Langfuse tracer exercising Layer-2 AnyValue paths.
        resources: Any = getattr(client, "_resources", None)
        tracer: Any = resources.tracer
        with tracer.start_as_current_span("e2e.raw.otel") as otel_span:
            otel_span.set_attribute(
                "langfuse.trace.metadata",
                json.dumps({"email": VALID_EMAIL, "xApiKey": "bare-meta-secret"}),
            )
            otel_span.set_attribute("langfuse.observation.metadata", f"{{corrupt {VALID_PHONE}")
            otel_span.set_attribute(
                "langfuse.experiment.metadata",
                json.dumps({"phone": VALID_PHONE, "secretKey": "exp-secret"}),
            )
            otel_span.set_attribute(
                "langfuse.experiment.item.metadata", f"{{bad-exp-item {VALID_EMAIL}"
            )
            otel_span.set_attribute("raw.bytes", b"\xff\xfe phone=" + VALID_PHONE.encode("utf-8"))
            otel_span.set_attribute(
                "raw.mapping",
                {
                    f"owner_{VALID_PHONE}": f"卡号 {VALID_BANK_CARD}",
                    "privateKey": "pem-secret",
                },
            )
            otel_span.set_attribute(
                "raw.mixed_seq",
                [f"contact:{VALID_PHONE}", 42, f"mail:{VALID_EMAIL}".encode(), {"authToken": "at"}],
            )
            otel_span.set_attribute("http.request.header.authorization.0", "Bearer header-secret")
            otel_span.set_attribute("headers.x-api-key.raw", "header-api-key")
            otel_span.set_attribute("setCookie", "sid=cookie-secret")
            otel_span.set_attribute("gen_ai.usage.input_tokens", 512)
            otel_span.set_attribute("gen_ai.usage.output_tokens", 128)
            otel_span.set_attribute("total_tokens", 640)
            otel_span.set_attribute("prompt_cache_hit_tokens", 256)
            otel_span.set_attribute("cache_read_tokens", 256)

        client.flush()
        spans = exporter.get_finished_spans()
        assert len(spans) >= 2

        all_attrs_dump = json.dumps(
            [{k: v for k, v in dict(sp.attributes or {}).items()} for sp in spans],
            ensure_ascii=False,
            default=str,
        )
        for leaked in (
            "张伟",
            VALID_PHONE,
            VALID_EMAIL,
            VALID_ID_CARD,
            VALID_BANK_CARD,
            "human-msg-secret",
            "tool-arg-secret",
            "bare-meta-secret",
            "exp-secret",
            "pem-secret",
            "header-secret",
            "header-api-key",
            "cookie-secret",
        ):
            assert leaked not in all_attrs_dump, f"PII/secret leaked in exported spans: {leaked}"

        lc_span = next(sp for sp in spans if sp.name == "_emit_ai_response")
        lc_attrs = dict(lc_span.attributes or {})
        assert set(cast(tuple[str, ...], lc_attrs["langfuse.trace.tags"])) == {
            "dispute",
            "l2-review",
        }
        assert lc_attrs["langfuse.trace.name"] == "dispute-e2e-trace"

        raw_span = next(sp for sp in spans if sp.name == "e2e.raw.otel")
        raw_attrs = dict(raw_span.attributes or {})
        # Bare metadata JSON redacted & corrupt bare metadata fail-closed.
        assert json.loads(cast(str, raw_attrs["langfuse.trace.metadata"])) == {
            "email": "PII:EMAIL_1",
            "xApiKey": REDACTED_SECRET_VALUE,
        }
        assert raw_attrs["langfuse.observation.metadata"] == REDACTED_UNPARSEABLE_JSON
        assert json.loads(cast(str, raw_attrs["langfuse.experiment.metadata"])) == {
            "phone": "PII:PHONE_1",
            "secretKey": REDACTED_SECRET_VALUE,
        }
        assert raw_attrs["langfuse.experiment.item.metadata"] == REDACTED_UNPARSEABLE_JSON
        # Bytes decoded to str, Mapping redacted to JSON str, mixed Sequence preserved.
        assert isinstance(raw_attrs["raw.bytes"], str)
        assert "PII:PHONE_1" in raw_attrs["raw.bytes"]
        decoded_map = json.loads(cast(str, raw_attrs["raw.mapping"]))
        assert decoded_map["privateKey"] == REDACTED_SECRET_VALUE
        assert "owner_PII:PHONE_1" in decoded_map
        mixed_seq = cast(tuple[Any, ...], raw_attrs["raw.mixed_seq"])
        assert mixed_seq[0] == "contact:PII:PHONE_1"
        assert mixed_seq[1] == 42
        assert mixed_seq[2] == "mail:PII:EMAIL_1"
        assert mixed_seq[3] == {"authToken": REDACTED_SECRET_VALUE}
        # Sensitive multi-segment and camelCase keys deleted; token metrics preserved.
        for deleted_key in (
            "http.request.header.authorization.0",
            "headers.x-api-key.raw",
            "setCookie",
        ):
            assert deleted_key not in raw_attrs
        assert raw_attrs["gen_ai.usage.input_tokens"] == 512
        assert raw_attrs["gen_ai.usage.output_tokens"] == 128
        assert raw_attrs["total_tokens"] == 640
        assert raw_attrs["prompt_cache_hit_tokens"] == 256
        assert raw_attrs["cache_read_tokens"] == 256
    finally:
        _cleanup_langfuse_client(client, pk)


def test_mask_otel_spans_deletes_unknown_anyvalue_objects_fail_closed() -> None:
    mask_fn = build_mask_otel_spans_fn(PIIRedactor())
    ident = OtelSpanIdentifier(trace_id="c" * 32, span_id="4" * 16)
    span = OtelSpanData(
        trace_id="c" * 32,
        span_id="4" * 16,
        parent_span_id=None,
        name="opaque.span",
        instrumentation_scope_name="langfuse-sdk",
        instrumentation_scope_version="5.3.0",
        attributes=MappingProxyType(
            {
                "opaque.direct": cast(Any, _OpaqueUnredactable(VALID_PHONE)),
                "opaque.in_seq": cast(Any, ("safe", _OpaqueUnredactable(VALID_EMAIL))),
                "opaque.in_map": cast(Any, {"nested": _OpaqueUnredactable(VALID_BANK_CARD)}),
                "safe.int": 7,
            }
        ),
        resource_attributes=MappingProxyType({}),
    )
    res = mask_fn(params=MaskOtelSpansParams(spans=MappingProxyType({ident: span})))
    assert res is not None
    patch = res.span_patches[ident]
    assert patch is not None
    assert set(patch.delete_attributes) == {"opaque.direct", "opaque.in_seq", "opaque.in_map"}
    assert dict(patch.set_attributes) == {}


def test_base_url_precedence_cross_pk_singleton_guard_callback_fail_closed_and_prod_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. APP_ENV='prod' shorthand enforces LANGFUSE_MASK_OTEL_SPANS=True.
    with pytest.raises(ValidationError, match="langfuse_mask_otel_spans"):
        _unit_settings(APP_ENV="prod", LANGFUSE_MASK_OTEL_SPANS=False)
    mutated_prod = _unit_settings(APP_ENV=" PROD ", LANGFUSE_MASK_OTEL_SPANS=True)
    mutated_prod.langfuse_mask_otel_spans = False
    with pytest.raises(ValueError, match="langfuse_mask_otel_spans"):
        init_langfuse_client(mutated_prod)

    # 2. LANGFUSE_BASE_URL env var must NOT silently override Settings.langfuse_host (base_url=).
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://env-override.invalid:9999")
    pk_a = f"pk-lf-base-{secrets.token_hex(8)}"
    sk_a = f"sk-lf-base-{secrets.token_hex(8)}"
    client_a: Langfuse | None = None
    try:
        cfg_a = _unit_settings(
            APP_ENV="test",
            LANGFUSE_ENABLED=True,
            LANGFUSE_PUBLIC_KEY=pk_a,
            LANGFUSE_SECRET_KEY=SecretStr(sk_a),
            LANGFUSE_HOST="http://127.0.0.1:4123",
            LANGFUSE_MASK_OTEL_SPANS=True,
        )
        client_a = init_langfuse_client(cfg_a, PIIRedactor(), tracing_enabled=False)
        assert client_a is not None
        assert getattr(client_a, "_base_url", None) == "http://127.0.0.1:4123"
    finally:
        _cleanup_langfuse_client(client_a, pk_a)

    # 3. Cross-public_key unmasked singleton blocks init_langfuse_client on shared TracerProvider.
    pk_unmasked = f"pk-lf-unmasked-{secrets.token_hex(8)}"
    pk_masked = f"pk-lf-masked-{secrets.token_hex(8)}"
    unmasked: Langfuse | None = None
    try:
        unmasked = Langfuse(
            public_key=pk_unmasked, secret_key=f"sk-{secrets.token_hex(8)}", tracing_enabled=False
        )
        cfg_masked = _unit_settings(
            APP_ENV="test",
            LANGFUSE_ENABLED=True,
            LANGFUSE_PUBLIC_KEY=pk_masked,
            LANGFUSE_SECRET_KEY=SecretStr(f"sk-{secrets.token_hex(8)}"),
            LANGFUSE_MASK_OTEL_SPANS=True,
        )
        with pytest.raises(RuntimeError, match="mask_otel_spans"):
            init_langfuse_client(cfg_masked, PIIRedactor(), tracing_enabled=False)

        # 4. create_session_callback_handler fails closed on missing _resources/public_key/masking.
        with pytest.raises(RuntimeError, match="mask_otel_spans"):
            create_session_callback_handler(unmasked, seed="s1")
        handler_dev = create_session_callback_handler(unmasked, seed="s1", require_masking=False)
        assert handler_dev is not None
    finally:
        _cleanup_langfuse_client(unmasked, pk_unmasked)

    for bad_client in (
        SimpleNamespace(_resources=None),
        SimpleNamespace(
            _resources=SimpleNamespace(public_key=None, mask=None, mask_otel_spans=None)
        ),
        SimpleNamespace(
            _resources=SimpleNamespace(public_key="   ", mask=None, mask_otel_spans=None)
        ),
    ):
        with pytest.raises(RuntimeError):
            create_session_callback_handler(cast(Langfuse, bad_client), seed="s1")

    # 5. Reserved keys langfuse_tags / langfuse_trace_name / langfuse_prompt rejected in extra.
    for reserved in ("langfuse_tags", "langfuse_trace_name", "langfuse_prompt"):
        with pytest.raises(ValueError, match="reserved"):
            build_langfuse_trace_metadata(session_id="conv:1:1", extra={reserved: "x"})
    with pytest.raises(ValueError, match="tags"):
        build_langfuse_trace_metadata(session_id="conv:1:1", tags="not-a-list")
