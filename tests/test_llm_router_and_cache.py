"""Unit tests for LLM configuration, implicit prefix-cache helpers, fake model, and router."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from typing import Any, cast

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import SecretStr, ValidationError

from finops_agent.config import Settings
from finops_agent.llm import (
    DeterministicFakeChatModel,
    LangChainOpenAIChatModel,
    LLMInvocationExhaustedError,
    LLMMessage,
    LLMNonRetryableError,
    LLMResponse,
    LLMRetryableError,
    LLMRouter,
    build_llm_router_from_settings,
    cache_boundary_key,
    canonicalize_tool_schemas,
    extract_cache_read_tokens,
    format_frozen_date_header,
    is_retryable_llm_error,
    strip_unsupported_cache_controls,
)


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {"_env_file": None, **overrides}
    return Settings(**kwargs)


async def _noop_sleep(_delay: float) -> None:
    return None


def _p_fake(**kwargs: Any) -> DeterministicFakeChatModel:
    return DeterministicFakeChatModel(provider="deepseek", model="DeepSeek-V4.1-Flash", **kwargs)


def _fb_fake(**kwargs: Any) -> DeterministicFakeChatModel:
    return DeterministicFakeChatModel(provider="dashscope", model="Qwen4-Max", **kwargs)


class _StatusError(RuntimeError):
    def __init__(self, status_code: int, message: str = "http error") -> None:
        super().__init__(message)
        self.status_code = status_code


def test_settings_llm_defaults_aliases_and_numeric_guards() -> None:
    default_cfg = _unit_settings()
    assert default_cfg.llm_primary_model == "DeepSeek-V4.1-Flash"
    assert default_cfg.llm_fallback_model == "Qwen4-Max"
    assert default_cfg.llm_timeout_seconds == 30.0
    assert default_cfg.llm_max_retries == 2
    assert default_cfg.langfuse_enabled is False
    assert default_cfg.langfuse_mask_otel_spans is True

    # Supports both LLM_PRIMARY_* and legacy PRIMARY_LLM_* env aliases.
    aliased = _unit_settings(
        PRIMARY_LLM_MODEL="deepseek-custom",
        PRIMARY_LLM_API_KEY=SecretStr("sk-primary-secret"),
        FALLBACK_LLM_MODEL="qwen-custom",
        FALLBACK_LLM_API_KEY=SecretStr("sk-fallback-secret"),
        LLM_TIMEOUT_SECONDS=12.5,
        LLM_MAX_RETRIES=1,
    )
    assert aliased.llm_primary_model == "deepseek-custom"
    assert aliased.llm_fallback_model == "qwen-custom"
    assert aliased.llm_timeout_seconds == 12.5
    assert aliased.llm_max_retries == 1
    assert "sk-primary-secret" not in repr(aliased)
    assert "sk-fallback-secret" not in repr(aliased)

    # Reject bool, NaN, Inf, and out-of-range values for llm_timeout_seconds & llm_max_retries.
    for bad_override in (
        {"LLM_TIMEOUT_SECONDS": True},
        {"LLM_TIMEOUT_SECONDS": False},
        {"LLM_TIMEOUT_SECONDS": float("nan")},
        {"LLM_TIMEOUT_SECONDS": float("inf")},
        {"LLM_TIMEOUT_SECONDS": float("-inf")},
        {"LLM_TIMEOUT_SECONDS": 0.0},
        {"LLM_TIMEOUT_SECONDS": -5.0},
        {"LLM_MAX_RETRIES": True},
        {"LLM_MAX_RETRIES": False},
        {"LLM_MAX_RETRIES": -1},
        {"LLM_MAX_RETRIES": 6},
    ):
        with pytest.raises(ValidationError):
            _unit_settings(**bad_override)


def test_canonicalize_tool_schemas_produces_byte_identical_sorted_output() -> None:
    tools_a: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "parameters": {"properties": {"z": {"type": "string"}, "a": {"type": "integer"}}},
                "name": "zeta_tool",
            },
        },
        {
            "type": "function",
            "function": {
                "name": "alpha_tool",
                "parameters": {"required": ["id"], "properties": {"b": 2, "a": 1}},
            },
        },
    ]
    tools_b: list[dict[str, Any]] = [
        {
            "function": {
                "parameters": {"properties": {"a": 1, "b": 2}, "required": ["id"]},
                "name": "alpha_tool",
            },
            "type": "function",
        },
        {
            "function": {
                "name": "zeta_tool",
                "parameters": {"properties": {"a": {"type": "integer"}, "z": {"type": "string"}}},
            },
            "type": "function",
        },
    ]

    canon_a = canonicalize_tool_schemas(tools_a)
    canon_b = canonicalize_tool_schemas(tools_b)
    assert [t["function"]["name"] for t in canon_a] == ["alpha_tool", "zeta_tool"]
    assert json.dumps(canon_a, ensure_ascii=False) == json.dumps(canon_b, ensure_ascii=False)
    assert list(canon_a[0]["function"]["parameters"]["properties"].keys()) == ["a", "b"]


def test_frozen_date_header_cache_boundary_and_strip_unsupported_cache_controls() -> None:
    dt1 = datetime(2026, 12, 29, 8, 15, 30, tzinfo=UTC)
    dt2 = datetime(2026, 12, 29, 23, 59, 59, tzinfo=UTC)
    assert format_frozen_date_header(dt1) == "2026-12-29"
    assert format_frozen_date_header(dt1) == format_frozen_date_header(dt2)
    assert format_frozen_date_header(date(2026, 12, 29)) == "2026-12-29"

    assert cache_boundary_key(" deepseek ", " DeepSeek-V4.1-Flash ") == (
        "deepseek",
        "DeepSeek-V4.1-Flash",
    )
    with pytest.raises(ValueError):
        cache_boundary_key("", "DeepSeek-V4.1-Flash")

    original: dict[str, Any] = {
        "model": "DeepSeek-V4.1-Flash",
        "cache_control": {"type": "ephemeral"},
        "messages": [
            {
                "role": "system",
                "content": "static prompt",
                "cache_control": {"type": "ephemeral"},
                "cache_edits": [{"op": "replace"}],
            }
        ],
        "extra": ({"cache_edits": [1], "keep": "ok"},),
    }
    cleaned = strip_unsupported_cache_controls(original)
    assert "cache_control" not in cleaned
    assert "cache_control" not in cleaned["messages"][0]
    assert "cache_edits" not in cleaned["messages"][0]
    assert cleaned["extra"] == ({"keep": "ok"},)
    # Input payload is never mutated in place.
    assert "cache_control" in original


def test_extract_cache_read_tokens_primary_fallback_and_edge_cases() -> None:
    # 1. Primary path takes precedence over fallback.
    resp_primary = LLMResponse(
        content="ok",
        model="DeepSeek-V4.1-Flash",
        provider="deepseek",
        usage_metadata={"input_token_details": {"cache_read": 1024}},
        response_metadata={"token_usage": {"prompt_cache_hit_tokens": 512}},
    )
    assert extract_cache_read_tokens(resp_primary) == 1024
    assert resp_primary.cache_read_tokens == 1024

    # 2. Fallback path when primary missing or None.
    resp_fallback = LLMResponse(
        content="ok",
        model="Qwen4-Max",
        provider="dashscope",
        usage_metadata={},
        response_metadata={"token_usage": {"prompt_cache_hit_tokens": 768}},
    )
    assert extract_cache_read_tokens(resp_fallback) == 768

    # 3. Dict-based payloads, explicit 0, bool rejection, negative rejection, and missing -> 0.
    assert (
        extract_cache_read_tokens({"usage_metadata": {"input_token_details": {"cache_read": 0}}})
        == 0
    )
    assert (
        extract_cache_read_tokens(
            {
                "usage_metadata": {"input_token_details": {"cache_read": True}},
                "response_metadata": {"token_usage": {"prompt_cache_hit_tokens": 333}},
            }
        )
        == 333
    )
    assert (
        extract_cache_read_tokens(
            {"response_metadata": {"token_usage": {"prompt_cache_hit_tokens": -10}}}
        )
        == 0
    )
    assert extract_cache_read_tokens({}) == 0
    assert extract_cache_read_tokens(None) == 0


@pytest.mark.asyncio
async def test_fake_chat_model_determinism_and_router_primary_sanitization() -> None:
    primary = DeterministicFakeChatModel(provider="deepseek", model="DeepSeek-V4.1-Flash")
    router = LLMRouter(primary=primary, timeout_seconds=5.0, max_retries=1, sleep_fn=_noop_sleep)

    msgs = [LLMMessage(role="user", content="查询盗刷规则")]
    tools = [
        {"name": "z_tool", "cache_control": {"type": "ephemeral"}, "params": {"b": 2, "a": 1}},
        {"name": "a_tool", "cache_edits": [{"op": "x"}]},
    ]
    r1 = await router.ainvoke(
        msgs, tools=tools, metadata={"cache_control": "drop", "session": "s1"}
    )
    r2 = await router.ainvoke(
        msgs, tools=tools, metadata={"cache_control": "drop", "session": "s1"}
    )

    assert r1.content == r2.content == "[deepseek:DeepSeek-V4.1-Flash] 查询盗刷规则"
    assert r1.used_fallback is False
    assert r1.attempts == 1
    recorded_tools = primary.calls[0]["tools"]
    assert [t["name"] for t in recorded_tools] == ["a_tool", "z_tool"]
    assert "cache_control" not in recorded_tools[1]
    assert "cache_edits" not in recorded_tools[0]
    assert primary.calls[0]["metadata"] == {"session": "s1"}


@pytest.mark.asyncio
async def test_router_retries_primary_then_succeeds_without_fallback() -> None:
    sleep_delays: list[float] = []

    async def _record_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    primary = _p_fake(script=[_StatusError(429, "rate limited"), "recovered-on-retry"])
    fallback = _fb_fake(script=["should-not-be-used"])
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        timeout_seconds=5.0,
        max_retries=2,
        retry_base_delay_seconds=0.1,
        sleep_fn=_record_sleep,
    )

    resp = await router.ainvoke([LLMMessage(role="user", content="hi")])
    assert resp.content == "recovered-on-retry"
    assert resp.used_fallback is False
    assert resp.attempts == 2
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 0
    assert sleep_delays == [0.1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transient_exc",
    [
        LLMRetryableError("503", provider="deepseek", model="DeepSeek-V4.1-Flash", reason="503"),
        _StatusError(429, "rate limit"),
        _StatusError(503, "unavailable"),
        httpx.ReadTimeout("read timeout"),
        httpx.ConnectError("connect reset"),
        TimeoutError("timed out"),
    ],
)
async def test_router_failover_primary_to_fallback_on_retryable_errors(
    transient_exc: Exception,
) -> None:
    assert is_retryable_llm_error(transient_exc) is True
    primary, fallback = _p_fake(script=[transient_exc]), _fb_fake(script=["served-by-qwen4-max"])
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        timeout_seconds=5.0,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )

    resp = await router.ainvoke([LLMMessage(role="user", content="dispute")])
    assert resp.content == "served-by-qwen4-max"
    assert resp.provider == "dashscope" and resp.model == "Qwen4-Max"
    assert resp.used_fallback is True and resp.attempts == 3
    assert len(primary.calls) == 2 and len(fallback.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fatal_exc",
    [
        LLMNonRetryableError("400", provider="deepseek", model="DeepSeek-V4.1-Flash", reason="400"),
        _StatusError(400, "bad request"),
        _StatusError(401, "unauthorized"),
        _StatusError(403, "forbidden"),
        ValueError("invalid tool schema"),
    ],
)
async def test_router_fails_fast_without_retry_or_fallback_on_non_retryable_errors(
    fatal_exc: Exception,
) -> None:
    assert is_retryable_llm_error(fatal_exc) is False
    primary, fallback = _p_fake(script=[fatal_exc]), _fb_fake(script=["must-not-run"])
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        timeout_seconds=5.0,
        max_retries=2,
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(LLMNonRetryableError):
        await router.ainvoke([LLMMessage(role="user", content="bad")])

    assert len(primary.calls) == 1 and len(fallback.calls) == 0


@pytest.mark.asyncio
async def test_router_timeout_failover_and_exhausted_error_reporting() -> None:
    # 1. Hanging primary hits timeout boundary and fails over to fast fallback.
    hanging_primary = _p_fake(latency_seconds=5.0)
    fast_fallback = _fb_fake(script=["fallback-after-timeout"])
    router = LLMRouter(
        primary=hanging_primary,
        fallback=fast_fallback,
        timeout_seconds=0.05,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )
    resp = await router.ainvoke([LLMMessage(role="user", content="slow")])
    assert resp.content == "fallback-after-timeout" and resp.used_fallback is True
    assert len(hanging_primary.calls) == 2

    # 2. Both primary and fallback fail -> raises LLMInvocationExhaustedError (never swallows).
    dead_primary = _p_fake(script=[_StatusError(503)])
    dead_fallback = _fb_fake(script=[_StatusError(502)])
    exhausted_router = LLMRouter(
        primary=dead_primary,
        fallback=dead_fallback,
        timeout_seconds=1.0,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )
    with pytest.raises(LLMInvocationExhaustedError) as exc_info:
        await exhausted_router.ainvoke([LLMMessage(role="user", content="all down")])
    assert exc_info.value.reason == "primary_and_fallback_exhausted"
    assert isinstance(exc_info.value.primary_error, LLMRetryableError)
    assert isinstance(exc_info.value.fallback_error, LLMRetryableError)

    # 3. Constructor & empty-message guards + offline factory construction.
    for bad_kw in ({"timeout_seconds": True}, {"timeout_seconds": math.nan}, {"max_retries": True}):
        with pytest.raises(ValueError):
            LLMRouter(primary=dead_primary, **cast(dict[str, Any], bad_kw))
    with pytest.raises(ValueError, match="messages"):
        await exhausted_router.ainvoke([])

    factory_router = build_llm_router_from_settings(
        _unit_settings(
            LLM_PRIMARY_API_KEY=SecretStr("sk-unit-primary"),
            LLM_FALLBACK_API_KEY=SecretStr("sk-unit-fallback"),
        )
    )
    assert factory_router.has_fallback is True and factory_router.total_timeout_seconds < 90.0
    assert factory_router.cache_boundary_for(use_fallback=False) == (
        "deepseek",
        "DeepSeek-V4.1-Flash",
    )
    assert factory_router.cache_boundary_for(use_fallback=True) == ("dashscope", "Qwen4-Max")


@pytest.mark.asyncio
async def test_openai_sdk_real_errors_classification_and_failover() -> None:
    req: Any = httpx.Request("POST", "https://api.deepseek.com/v1/chat/completions")
    timeout_err = openai.APITimeoutError(request=req)
    conn_err = openai.APIConnectionError(request=req)
    rate_err = openai.RateLimitError(
        "rate", response=cast(Any, httpx.Response(429, request=req)), body=None
    )
    bad_req = openai.BadRequestError(
        "bad", response=cast(Any, httpx.Response(400, request=req)), body=None
    )
    wrapped = RuntimeError("wrapped transport")
    wrapped.__cause__ = timeout_err

    assert all(is_retryable_llm_error(e) for e in (timeout_err, conn_err, rate_err, wrapped))
    assert is_retryable_llm_error(bad_req) is False

    for exc in (timeout_err, conn_err, rate_err):
        router = LLMRouter(
            primary=_p_fake(script=[exc]),
            fallback=_fb_fake(script=["fb-ok"]),
            timeout_seconds=5.0,
            max_retries=1,
            sleep_fn=_noop_sleep,
        )
        resp = await router.ainvoke([LLMMessage(role="user", content="check")])
        assert resp.used_fallback is True and resp.content == "fb-ok"

    timeout_only = LLMRouter(
        primary=_p_fake(script=[timeout_err]),
        timeout_seconds=5.0,
        max_retries=0,
        sleep_fn=_noop_sleep,
    )
    with pytest.raises(LLMInvocationExhaustedError) as timeout_info:
        await timeout_only.ainvoke([LLMMessage(role="user", content="timeout")])
    assert isinstance(timeout_info.value.primary_error, LLMRetryableError)
    assert timeout_info.value.primary_error.reason == "timeout"

    bad_primary, unused_fb = _p_fake(script=[bad_req]), _fb_fake(script=["never"])
    with pytest.raises(LLMNonRetryableError):
        await LLMRouter(
            primary=bad_primary, fallback=unused_fb, max_retries=2, sleep_fn=_noop_sleep
        ).ainvoke([LLMMessage(role="user", content="invalid")])
    assert len(bad_primary.calls) == 1 and len(unused_fb.calls) == 0


@pytest.mark.asyncio
async def test_router_total_timeout_budget_and_alias_factory_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slow_p, slow_fb = _p_fake(latency_seconds=5.0), _fb_fake(latency_seconds=5.0)
    for bad_total in (True, False, 0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="total_timeout_seconds"):
            LLMRouter(primary=slow_p, total_timeout_seconds=bad_total)

    budget_router = LLMRouter(
        primary=slow_p,
        fallback=slow_fb,
        timeout_seconds=0.5,
        total_timeout_seconds=0.06,
        max_retries=3,
        retry_base_delay_seconds=0.2,
    )
    with pytest.raises(LLMInvocationExhaustedError) as exc_info:
        await budget_router.ainvoke([LLMMessage(role="user", content="budget")])
    assert exc_info.value.reason == "total_timeout_exhausted"
    assert len(slow_p.calls) == 1 and len(slow_fb.calls) == 0

    monkeypatch.setenv("LLM_PRIMARY_API_KEY", "")
    monkeypatch.setenv("PRIMARY_LLM_API_KEY", "sk-env-legacy-primary")
    monkeypatch.setenv("LLM_FALLBACK_API_KEY", "   ")
    monkeypatch.setenv("FALLBACK_LLM_API_KEY", "sk-env-legacy-fallback")
    env_cfg = Settings(_env_file=None)
    assert env_cfg.llm_primary_api_key.get_secret_value() == "sk-env-legacy-primary"
    assert env_cfg.llm_fallback_api_key.get_secret_value() == "sk-env-legacy-fallback"
    kw_cfg = _unit_settings(LLM_PRIMARY_API_KEY="", PRIMARY_LLM_API_KEY="sk-kw")
    assert kw_cfg.llm_primary_api_key.get_secret_value() == "sk-kw"

    for env_k in (
        "LLM_PRIMARY_API_KEY",
        "PRIMARY_LLM_API_KEY",
        "LLM_FALLBACK_API_KEY",
        "FALLBACK_LLM_API_KEY",
    ):
        monkeypatch.delenv(env_k, raising=False)
    for bad_primary in ("", "   ", "replace_with_deepseek_api_key"):
        with pytest.raises(ValueError, match="llm_primary_api_key"):
            build_llm_router_from_settings(
                _unit_settings(LLM_PRIMARY_API_KEY=SecretStr(bad_primary))
            )
    for empty_fb in ("", "replace_with_dashscope_api_key"):
        r_no_fb = build_llm_router_from_settings(
            _unit_settings(
                LLM_PRIMARY_API_KEY=SecretStr("sk-live"), LLM_FALLBACK_API_KEY=SecretStr(empty_fb)
            )
        )
        assert r_no_fb.has_fallback is False
        assert r_no_fb.cache_boundary_for(use_fallback=True) == ("deepseek", "DeepSeek-V4.1-Flash")


@pytest.mark.asyncio
async def test_langchain_adapter_name_tool_calls_and_empty_tool_call_id_rejection() -> None:
    captured: dict[str, Any] = {}
    sample_tc: dict[str, Any] = {
        "name": "get_tx",
        "args": {"id": "TX-1"},
        "id": "call_1",
        "type": "tool_call",
    }

    class _FakeChatOpenAI:
        def bind_tools(self, tools: list[dict[str, Any]]) -> _FakeChatOpenAI:
            captured["bound_tools"] = tools
            return self

        async def ainvoke(
            self, lc_messages: list[Any], *, config: dict[str, Any] | None = None
        ) -> AIMessage:
            captured["messages"], captured["config"] = lc_messages, config
            return AIMessage(
                content="done",
                tool_calls=[{**sample_tc, "id": "call_2"}],
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "input_token_details": {"cache_read": 8},
                },
                response_metadata={"finish_reason": "tool_calls"},
            )

    adapter = LangChainOpenAIChatModel(
        provider="deepseek", model="DeepSeek-V4.1-Flash", chat_model=cast(Any, _FakeChatOpenAI())
    )
    resp = await adapter.ainvoke(
        [
            LLMMessage(role="system", content="rules", name="policy_sys"),
            LLMMessage(role="user", content="check tx", name="customer"),
            LLMMessage(
                role="assistant", content="calling", name="investigator", tool_calls=(sample_tc,)
            ),
            LLMMessage(role="tool", content='{"ok": true}', name="get_tx", tool_call_id="call_1"),
        ],
        tools=[{"name": "get_tx", "parameters": {"type": "object"}}],
        metadata={"session": "s-1"},
    )
    msgs = captured["messages"]
    assert isinstance(msgs[0], SystemMessage) and msgs[0].name == "policy_sys"
    assert isinstance(msgs[1], HumanMessage) and msgs[1].name == "customer"
    assert isinstance(msgs[2], AIMessage) and msgs[2].name == "investigator"
    assert msgs[2].tool_calls[0]["id"] == "call_1"
    assert isinstance(msgs[3], ToolMessage) and msgs[3].name == "get_tx"
    assert msgs[3].tool_call_id == "call_1"
    assert captured["bound_tools"] == [{"name": "get_tx", "parameters": {"type": "object"}}]
    assert captured["config"] == {"metadata": {"session": "s-1"}}
    assert resp.content == "done" and resp.cache_read_tokens == 8
    assert resp.tool_calls[0]["id"] == "call_2"
    for bad_id in (None, "", "   "):
        with pytest.raises(ValueError, match="tool_call_id"):
            await adapter.ainvoke([LLMMessage(role="tool", content="x", tool_call_id=bad_id)])
