"""Unit tests for LLM configuration, implicit prefix-cache helpers, fake model, and router."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from finops_agent.config import Settings
from finops_agent.llm import (
    DeterministicFakeChatModel,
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

    primary = DeterministicFakeChatModel(
        provider="deepseek",
        model="DeepSeek-V4.1-Flash",
        script=[_StatusError(429, "rate limited"), "recovered-on-retry"],
    )
    fallback = DeterministicFakeChatModel(
        provider="dashscope",
        model="Qwen4-Max",
        script=["should-not-be-used"],
    )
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
    primary = DeterministicFakeChatModel(
        provider="deepseek",
        model="DeepSeek-V4.1-Flash",
        script=[transient_exc],
    )
    fallback = DeterministicFakeChatModel(
        provider="dashscope",
        model="Qwen4-Max",
        script=["served-by-qwen4-max"],
    )
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        timeout_seconds=5.0,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )

    resp = await router.ainvoke([LLMMessage(role="user", content="dispute")])
    assert resp.content == "served-by-qwen4-max"
    assert resp.provider == "dashscope"
    assert resp.model == "Qwen4-Max"
    assert resp.used_fallback is True
    assert resp.attempts == 3  # 2 primary attempts + 1 fallback attempt
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 1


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
    primary = DeterministicFakeChatModel(
        provider="deepseek",
        model="DeepSeek-V4.1-Flash",
        script=[fatal_exc],
    )
    fallback = DeterministicFakeChatModel(
        provider="dashscope",
        model="Qwen4-Max",
        script=["must-not-run"],
    )
    router = LLMRouter(
        primary=primary,
        fallback=fallback,
        timeout_seconds=5.0,
        max_retries=2,
        sleep_fn=_noop_sleep,
    )

    with pytest.raises(LLMNonRetryableError):
        await router.ainvoke([LLMMessage(role="user", content="bad")])

    assert len(primary.calls) == 1
    assert len(fallback.calls) == 0


@pytest.mark.asyncio
async def test_router_timeout_failover_and_exhausted_error_reporting() -> None:
    # 1. Hanging primary hits timeout boundary and fails over to fast fallback.
    hanging_primary = DeterministicFakeChatModel(
        provider="deepseek",
        model="DeepSeek-V4.1-Flash",
        latency_seconds=5.0,
    )
    fast_fallback = DeterministicFakeChatModel(
        provider="dashscope",
        model="Qwen4-Max",
        script=["fallback-after-timeout"],
    )
    router = LLMRouter(
        primary=hanging_primary,
        fallback=fast_fallback,
        timeout_seconds=0.05,
        max_retries=1,
        sleep_fn=_noop_sleep,
    )
    resp = await router.ainvoke([LLMMessage(role="user", content="slow")])
    assert resp.content == "fallback-after-timeout"
    assert resp.used_fallback is True
    assert len(hanging_primary.calls) == 2

    # 2. Both primary and fallback fail -> raises LLMInvocationExhaustedError (never swallows).
    dead_primary = DeterministicFakeChatModel(
        provider="deepseek",
        model="DeepSeek-V4.1-Flash",
        script=[_StatusError(503)],
    )
    dead_fallback = DeterministicFakeChatModel(
        provider="dashscope",
        model="Qwen4-Max",
        script=[_StatusError(502)],
    )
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
    with pytest.raises(ValueError):
        LLMRouter(primary=dead_primary, timeout_seconds=True)
    with pytest.raises(ValueError):
        LLMRouter(primary=dead_primary, timeout_seconds=math.nan)
    with pytest.raises(ValueError):
        LLMRouter(primary=dead_primary, max_retries=True)
    with pytest.raises(ValueError, match="messages"):
        await exhausted_router.ainvoke([])

    factory_router = build_llm_router_from_settings(
        _unit_settings(
            LLM_PRIMARY_API_KEY=SecretStr("sk-unit-primary"),
            LLM_FALLBACK_API_KEY=SecretStr("sk-unit-fallback"),
        )
    )
    assert factory_router.cache_boundary_for(use_fallback=False) == (
        "deepseek",
        "DeepSeek-V4.1-Flash",
    )
    assert factory_router.cache_boundary_for(use_fallback=True) == ("dashscope", "Qwen4-Max")
