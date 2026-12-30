"""Langfuse v5 fail-closed PII masking and client lifecycle helpers."""

from __future__ import annotations

from finops_agent.observability.langfuse_client import (
    MAX_LANGFUSE_METADATA_VALUE_CHARS,
    build_langfuse_trace_metadata,
    create_session_callback_handler,
    init_langfuse_client,
    shutdown_langfuse_client,
)
from finops_agent.observability.masking import (
    METADATA_ATTRIBUTE_PREFIXES,
    REDACTED_SECRET_VALUE,
    REDACTED_UNPARSEABLE_JSON,
    build_langfuse_mask_fn,
    build_mask_otel_spans_fn,
    is_sensitive_key,
    redact_payload,
)

__all__ = [
    "MAX_LANGFUSE_METADATA_VALUE_CHARS",
    "METADATA_ATTRIBUTE_PREFIXES",
    "REDACTED_SECRET_VALUE",
    "REDACTED_UNPARSEABLE_JSON",
    "build_langfuse_mask_fn",
    "build_langfuse_trace_metadata",
    "build_mask_otel_spans_fn",
    "create_session_callback_handler",
    "init_langfuse_client",
    "is_sensitive_key",
    "redact_payload",
    "shutdown_langfuse_client",
]
