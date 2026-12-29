"""LLM routing, offline deterministic fake model, and implicit prefix cache helpers."""

from __future__ import annotations

from finops_agent.llm.cache import (
    UNSUPPORTED_CACHE_CONTROL_KEYS,
    cache_boundary_key,
    canonicalize_tool_schemas,
    extract_cache_read_tokens,
    format_frozen_date_header,
    strip_unsupported_cache_controls,
)
from finops_agent.llm.router import (
    ChatModelClient,
    DeterministicFakeChatModel,
    LangChainOpenAIChatModel,
    LLMInvocationExhaustedError,
    LLMMessage,
    LLMNonRetryableError,
    LLMResponse,
    LLMRetryableError,
    LLMRouter,
    LLMRouterError,
    build_llm_router_from_settings,
    build_openai_compatible_chat_model,
    is_retryable_llm_error,
)

__all__ = [
    "UNSUPPORTED_CACHE_CONTROL_KEYS",
    "ChatModelClient",
    "DeterministicFakeChatModel",
    "LLMInvocationExhaustedError",
    "LLMMessage",
    "LLMNonRetryableError",
    "LLMResponse",
    "LLMRetryableError",
    "LLMRouter",
    "LLMRouterError",
    "LangChainOpenAIChatModel",
    "build_llm_router_from_settings",
    "build_openai_compatible_chat_model",
    "cache_boundary_key",
    "canonicalize_tool_schemas",
    "extract_cache_read_tokens",
    "format_frozen_date_header",
    "is_retryable_llm_error",
    "strip_unsupported_cache_controls",
]
