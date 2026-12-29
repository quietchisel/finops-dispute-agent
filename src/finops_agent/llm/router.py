"""Minimal LLM routing protocol, primary->fallback failover, and deterministic fake model."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol, cast

import httpx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from finops_agent.config import Settings
from finops_agent.llm.cache import (
    cache_boundary_key,
    canonicalize_tool_schemas,
    extract_cache_read_tokens,
    strip_unsupported_cache_controls,
)

MessageRole = Literal["system", "user", "assistant", "tool"]


def _empty_dict() -> dict[str, Any]:
    return {}


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """Normalized chat message passed across the LLM router boundary."""

    role: MessageRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Normalized chat completion response with cache-token metadata."""

    content: str
    model: str
    provider: str
    usage_metadata: Mapping[str, Any] = field(default_factory=_empty_dict)
    response_metadata: Mapping[str, Any] = field(default_factory=_empty_dict)
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    used_fallback: bool = False
    attempts: int = 1

    @property
    def cache_read_tokens(self) -> int:
        return extract_cache_read_tokens(self)


class ChatModelClient(Protocol):
    """Minimal async chat model client contract."""

    @property
    def provider(self) -> str: ...
    @property
    def model(self) -> str: ...
    async def ainvoke(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LLMResponse: ...


class LLMRouterError(RuntimeError):
    """Base typed error raised by ``LLMRouter``."""

    def __init__(self, message: str, *, provider: str, model: str, reason: str) -> None:
        super().__init__(message)
        self.provider, self.model, self.reason = provider, model, reason


class LLMRetryableError(LLMRouterError):
    """Transient LLM provider error eligible for bounded retry and fallback."""


class LLMNonRetryableError(LLMRouterError):
    """Permanent client/contract error that fails fast without retry or fallback."""


class LLMInvocationExhaustedError(LLMRouterError):
    """Raised when primary (and optional fallback) exhaust retryable attempts."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        reason: str,
        primary_error: Exception,
        fallback_error: Exception | None = None,
    ) -> None:
        super().__init__(message, provider=provider, model=model, reason=reason)
        self.primary_error, self.fallback_error = primary_error, fallback_error


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Classify an LLM invocation exception as retryable vs non-retryable."""
    if isinstance(exc, LLMNonRetryableError):
        return False
    if isinstance(
        exc, (LLMRetryableError, TimeoutError, httpx.TimeoutException, httpx.TransportError)
    ):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {408, 429} or exc.response.status_code >= 500
    status_code: object = getattr(exc, "status_code", None)
    return (
        isinstance(status_code, int)
        and not isinstance(status_code, bool)
        and (status_code in {408, 429} or status_code >= 500)
    )


class LLMRouter:
    """Primary-to-fallback LLM router with bounded timeout, retries, and prefix-cache guards."""

    def __init__(
        self,
        *,
        primary: ChatModelClient,
        fallback: ChatModelClient | None = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.05,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be a positive finite number.")
        if isinstance(max_retries, bool) or not (0 <= max_retries <= 5):
            raise ValueError("max_retries must be an integer between 0 and 5.")
        if (
            isinstance(retry_base_delay_seconds, bool)
            or not math.isfinite(retry_base_delay_seconds)
            or retry_base_delay_seconds < 0.0
        ):
            raise ValueError("retry_base_delay_seconds must be a non-negative finite number.")
        self._primary, self._fallback = primary, fallback
        self._timeout_seconds = float(timeout_seconds)
        self._max_retries = max_retries
        self._retry_base_delay_seconds = float(retry_base_delay_seconds)
        self._sleep_fn = sleep_fn

    def cache_boundary_for(self, *, use_fallback: bool = False) -> tuple[str, str]:
        target = self._fallback if use_fallback and self._fallback is not None else self._primary
        return cache_boundary_key(target.provider, target.model)

    async def ainvoke(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("messages must not be empty.")
        clean_tools = (
            canonicalize_tool_schemas(
                cast(Sequence[Mapping[str, Any]], strip_unsupported_cache_controls(tools))
            )
            if tools is not None
            else None
        )
        clean_meta = (
            cast(Mapping[str, Any], strip_unsupported_cache_controls(metadata))
            if metadata is not None
            else None
        )
        try:
            resp, attempts = await self._invoke_target(
                self._primary, messages=messages, tools=clean_tools, metadata=clean_meta
            )
            return replace(resp, used_fallback=False, attempts=attempts)
        except LLMRetryableError as primary_exc:
            if self._fallback is None:
                raise LLMInvocationExhaustedError(
                    f"Primary LLM {self._primary.provider}/{self._primary.model} exhausted retries.",
                    provider=self._primary.provider,
                    model=self._primary.model,
                    reason="primary_exhausted_no_fallback",
                    primary_error=primary_exc,
                ) from primary_exc
            try:
                fb_resp, fb_attempts = await self._invoke_target(
                    self._fallback, messages=messages, tools=clean_tools, metadata=clean_meta
                )
            except LLMRetryableError as fb_exc:
                raise LLMInvocationExhaustedError(
                    f"Primary and fallback ({self._fallback.provider}/{self._fallback.model}) failed.",
                    provider=self._fallback.provider,
                    model=self._fallback.model,
                    reason="primary_and_fallback_exhausted",
                    primary_error=primary_exc,
                    fallback_error=fb_exc,
                ) from fb_exc
            return replace(
                fb_resp, used_fallback=True, attempts=1 + self._max_retries + fb_attempts
            )

    async def _invoke_target(
        self,
        client: ChatModelClient,
        *,
        messages: Sequence[LLMMessage],
        tools: Sequence[Mapping[str, Any]] | None,
        metadata: Mapping[str, Any] | None,
    ) -> tuple[LLMResponse, int]:
        max_attempts = 1 + self._max_retries
        last_retryable: LLMRetryableError | None = None
        for attempt in range(max_attempts):
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    return await client.ainvoke(
                        messages, tools=tools, metadata=metadata
                    ), attempt + 1
            except Exception as exc:
                if not is_retryable_llm_error(exc):
                    if isinstance(exc, LLMNonRetryableError):
                        raise
                    raise LLMNonRetryableError(
                        f"Non-retryable error from {client.provider}/{client.model}: {type(exc).__name__}",
                        provider=client.provider,
                        model=client.model,
                        reason="non_retryable_error",
                    ) from exc
                last_retryable = (
                    exc
                    if isinstance(exc, LLMRetryableError)
                    else LLMRetryableError(
                        f"Retryable error from {client.provider}/{client.model}: {type(exc).__name__}",
                        provider=client.provider,
                        model=client.model,
                        reason="timeout" if isinstance(exc, TimeoutError) else "transient_error",
                    )
                )
                if attempt + 1 < max_attempts and self._retry_base_delay_seconds > 0.0:
                    await self._sleep_fn(self._retry_base_delay_seconds * (attempt + 1))
        if last_retryable is None:
            raise LLMRetryableError(
                f"LLM target {client.provider}/{client.model} failed without response.",
                provider=client.provider,
                model=client.model,
                reason="transient_error",
            )
        raise last_retryable


class DeterministicFakeChatModel:
    """Offline, zero-cost deterministic fake chat model with programmable fault injection."""

    def __init__(
        self,
        *,
        provider: str = "fake",
        model: str = "fake-deterministic-v1",
        script: Sequence[str | LLMResponse | Exception] | None = None,
        responder: Callable[
            [Sequence[LLMMessage], Sequence[Mapping[str, Any]] | None, Mapping[str, Any] | None],
            str | LLMResponse,
        ]
        | None = None,
        latency_seconds: float = 0.0,
    ) -> None:
        self.provider, self.model = provider, model
        self._script = list(script) if script is not None else []
        self._responder, self._latency_seconds = responder, latency_seconds
        self._call_index = 0
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools is not None else None,
                "metadata": dict(metadata) if metadata is not None else None,
            }
        )
        if self._latency_seconds > 0.0:
            await asyncio.sleep(self._latency_seconds)
        if self._script:
            step = self._script[min(self._call_index, len(self._script) - 1)]
            self._call_index += 1
            if isinstance(step, Exception):
                raise step
            return (
                step
                if isinstance(step, LLMResponse)
                else LLMResponse(step, self.model, self.provider)
            )
        self._call_index += 1
        if self._responder is not None:
            res = self._responder(messages, tools, metadata)
            return (
                res if isinstance(res, LLMResponse) else LLMResponse(res, self.model, self.provider)
            )
        last_text = messages[-1].content if messages else ""
        return LLMResponse(f"[{self.provider}:{self.model}] {last_text}", self.model, self.provider)


def _to_lc_message(msg: LLMMessage) -> BaseMessage:
    if msg.role == "system":
        return SystemMessage(content=msg.content)
    if msg.role == "user":
        return HumanMessage(content=msg.content)
    if msg.role == "assistant":
        return AIMessage(content=msg.content)
    return ToolMessage(content=msg.content, tool_call_id=msg.tool_call_id or "tool_call")


class LangChainOpenAIChatModel:
    """Thin adapter around ``langchain_openai.ChatOpenAI`` (zero network calls on init)."""

    def __init__(self, *, provider: str, model: str, chat_model: ChatOpenAI) -> None:
        self.provider, self.model, self._chat_model = provider, model, chat_model

    async def ainvoke(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        lc_client: Any = self._chat_model
        runnable: Any = lc_client.bind_tools([dict(t) for t in tools]) if tools else lc_client
        raw: Any = await runnable.ainvoke(
            [_to_lc_message(m) for m in messages],
            config={"metadata": dict(metadata)} if metadata else None,
        )
        raw_content: object = getattr(raw, "content", "")
        usage: object = getattr(raw, "usage_metadata", None)
        resp_meta: object = getattr(raw, "response_metadata", None)
        raw_calls: object = getattr(raw, "tool_calls", None)
        tool_calls: tuple[Mapping[str, Any], ...] = (
            tuple(
                cast(Mapping[str, Any], tc)
                for tc in cast(Sequence[Any], raw_calls)
                if isinstance(tc, Mapping)
            )
            if isinstance(raw_calls, Sequence)
            else ()
        )
        return LLMResponse(
            content=raw_content if isinstance(raw_content, str) else str(raw_content),
            model=self.model,
            provider=self.provider,
            usage_metadata=(
                dict(cast(Mapping[str, Any], usage)) if isinstance(usage, Mapping) else {}
            ),
            response_metadata=(
                dict(cast(Mapping[str, Any], resp_meta)) if isinstance(resp_meta, Mapping) else {}
            ),
            tool_calls=tool_calls,
        )


def build_openai_compatible_chat_model(
    *,
    provider: str,
    base_url: str,
    model: str,
    api_key: SecretStr | str,
    timeout_seconds: float = 30.0,
    temperature: float = 0.0,
) -> LangChainOpenAIChatModel:
    """Create a thin OpenAI-compatible ``ChatOpenAI`` wrapper with SDK retries disabled."""
    secret = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
    chat_model = ChatOpenAI(
        model=model.strip(),
        api_key=secret,
        base_url=base_url.strip(),
        timeout=timeout_seconds,
        max_retries=0,
        temperature=temperature,
    )
    return LangChainOpenAIChatModel(
        provider=provider.strip(), model=model.strip(), chat_model=chat_model
    )


def build_llm_router_from_settings(settings: Settings) -> LLMRouter:
    """Construct an ``LLMRouter`` from ``Settings`` without performing any network I/O."""
    return LLMRouter(
        primary=build_openai_compatible_chat_model(
            provider="deepseek",
            base_url=settings.llm_primary_base_url,
            model=settings.llm_primary_model,
            api_key=settings.llm_primary_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        fallback=build_openai_compatible_chat_model(
            provider="dashscope",
            base_url=settings.llm_fallback_base_url,
            model=settings.llm_fallback_model,
            api_key=settings.llm_fallback_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        ),
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
