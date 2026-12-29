"""Langfuse v5 client initialization, per-session CallbackHandler, and metadata validation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Final

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.types import TraceContext

from finops_agent.config import Settings
from finops_agent.observability.masking import build_langfuse_mask_fn, build_mask_otel_spans_fn
from finops_agent.privacy.redactor import PIIRedactor

MAX_LANGFUSE_METADATA_VALUE_CHARS: Final[int] = 200
_RESERVED_KEYS: Final[frozenset[str]] = frozenset({"langfuse_session_id", "langfuse_user_id"})


def init_langfuse_client(
    settings: Settings,
    redactor: PIIRedactor | None = None,
    *,
    tracing_enabled: bool = True,
) -> Langfuse | None:
    """Initialize a Langfuse v5 client with verified dual-layer PII masking hooks."""
    if settings.app_env.strip().lower() == "production" and not settings.langfuse_mask_otel_spans:
        raise ValueError("langfuse_mask_otel_spans must be True when app_env is 'production'.")
    if not settings.langfuse_enabled:
        return None

    public_key = settings.langfuse_public_key.strip()
    secret_key = settings.langfuse_secret_key.get_secret_value().strip()
    if not public_key or not secret_key:
        raise ValueError(
            "langfuse_public_key and langfuse_secret_key are required when langfuse_enabled=True."
        )

    resolved = redactor if redactor is not None else PIIRedactor()
    sdk_mask = build_langfuse_mask_fn(resolved)
    otel_mask = build_mask_otel_spans_fn(resolved) if settings.langfuse_mask_otel_spans else None
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=settings.langfuse_host.strip(),
        environment=settings.app_env.strip().lower(),
        mask=sdk_mask,
        mask_otel_spans=otel_mask,
        tracing_enabled=tracing_enabled,
    )

    resources: object = getattr(client, "_resources", None)
    if resources is None:
        raise RuntimeError("Langfuse client initialized without an active resource manager.")
    if settings.langfuse_mask_otel_spans:
        if getattr(resources, "mask_otel_spans", None) is not otel_mask:
            raise RuntimeError(
                "Langfuse singleton already existed without the expected mask_otel_spans hook."
            )
        if getattr(resources, "mask", None) is not sdk_mask:
            raise RuntimeError(
                "Langfuse singleton already existed without the expected SDK mask hook."
            )
    return client


def create_session_callback_handler(client: Langfuse, *, seed: str) -> CallbackHandler:
    """Create a fresh per-session ``CallbackHandler`` with a deterministic 32-hex trace ID."""
    normalized_seed = seed.strip()
    if not normalized_seed:
        raise ValueError("seed must not be empty when creating a session CallbackHandler.")
    trace_id = Langfuse.create_trace_id(seed=normalized_seed)
    raw_pk: object = getattr(getattr(client, "_resources", None), "public_key", None)
    public_key = raw_pk if isinstance(raw_pk, str) and raw_pk else None
    trace_context: TraceContext = {"trace_id": trace_id}
    return CallbackHandler(public_key=public_key, trace_context=trace_context)


def _bound_metadata_value(key: str, raw_value: Any, *, max_chars: int, truncate: bool) -> str:
    if raw_value is None:
        raise ValueError(f"Langfuse metadata key {key!r} must not be None.")
    text = (
        raw_value
        if isinstance(raw_value, str)
        else json.dumps(raw_value, ensure_ascii=False, sort_keys=True)
    )
    serialized_len = len(json.dumps(text, ensure_ascii=False))
    if serialized_len <= max_chars:
        return text
    if not truncate:
        raise ValueError(
            f"Langfuse metadata value for {key!r} exceeds {max_chars} JSON-serialized characters "
            f"(got {serialized_len})."
        )
    trimmed = text[: max(0, max_chars - 2)]
    while trimmed and len(json.dumps(trimmed, ensure_ascii=False)) > max_chars:
        trimmed = trimmed[:-1]
    return trimmed


def build_langfuse_trace_metadata(
    *,
    session_id: str,
    user_id: str | None = None,
    extra: Mapping[str, Any] | None = None,
    max_value_chars: int = MAX_LANGFUSE_METADATA_VALUE_CHARS,
    truncate: bool = False,
) -> dict[str, str]:
    """Build Langfuse v5 trace metadata enforcing <= 200 JSON-serialized chars per value."""
    if isinstance(max_value_chars, bool) or max_value_chars < 2:
        raise ValueError("max_value_chars must be an integer >= 2.")
    normalized_session = session_id.strip()
    if not normalized_session:
        raise ValueError("session_id must not be empty.")

    metadata: dict[str, str] = {
        "langfuse_session_id": _bound_metadata_value(
            "langfuse_session_id", normalized_session, max_chars=max_value_chars, truncate=truncate
        )
    }
    if user_id is not None:
        normalized_user = user_id.strip()
        if not normalized_user:
            raise ValueError("user_id must not be blank when provided.")
        metadata["langfuse_user_id"] = _bound_metadata_value(
            "langfuse_user_id", normalized_user, max_chars=max_value_chars, truncate=truncate
        )
    if extra is not None:
        for raw_key, raw_value in extra.items():
            key = raw_key.strip()
            if not key or key in _RESERVED_KEYS:
                raise ValueError(f"Invalid or reserved metadata key: {raw_key!r}.")
            metadata[key] = _bound_metadata_value(
                key, raw_value, max_chars=max_value_chars, truncate=truncate
            )
    return metadata
