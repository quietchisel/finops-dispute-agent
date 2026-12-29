"""Synchronous, zero-I/O dual-layer PII & credential masking for Langfuse v5."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

from langfuse import (
    MaskOtelSpansFunction,
    MaskOtelSpansParams,
    MaskOtelSpansResult,
    OtelSpanIdentifier,
    OtelSpanPatch,
)
from langfuse.types import AttributeValue, MaskFunction
from pydantic import SecretStr

from finops_agent.privacy.redactor import PIIRedactor

REDACTED_SECRET_VALUE: Final[str] = "[REDACTED_SECRET]"  # noqa: S105
REDACTED_UNPARSEABLE_JSON: Final[str] = "[REDACTED_UNPARSEABLE_JSON]"
METADATA_ATTRIBUTE_PREFIXES: Final[tuple[str, ...]] = (
    "langfuse.trace.metadata.",
    "langfuse.observation.metadata.",
)
_EXACT_SENSITIVE_LEAVES: Final[frozenset[str]] = frozenset(
    {
        "authorization",
        "proxy_authorization",
        "cookie",
        "set_cookie",
        "x_api_key",
        "api_key",
        "apikey",
        "secret",
        "secret_key",
        "client_secret",
        "hmac_secret",
        "webhook_secret",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth_token",
        "service_token",
        "bearer_token",
        "x_auth_token",
        "password",
        "passwd",
        "pwd",
        "private_key",
        "fernet_key",
        "x_finops_context",
        "x_chatwoot_signature",
        "credential",
        "credentials",
    }
)
_SENSITIVE_SUFFIXES: Final[tuple[str, ...]] = (
    "_authorization",
    "_cookie",
    "_api_key",
    "_apikey",
    "_secret",
    "_secret_key",
    "_token",
    "_password",
    "_passwd",
    "_private_key",
    "_fernet_key",
    "_credential",
    "_credentials",
)
_SENSITIVE_PREFIXES: Final[tuple[str, ...]] = ("secret_", "password_", "passwd_", "api_key_")


def is_sensitive_key(key: str) -> bool:
    """Return ``True`` when an attribute or dict key names a credential or sensitive header."""
    normalized = key.strip().lower()
    if not normalized:
        return False
    leaf = normalized.rsplit(".", maxsplit=1)[-1].replace("-", "_")
    return (
        leaf in _EXACT_SENSITIVE_LEAVES
        or leaf.endswith(_SENSITIVE_SUFFIXES)
        or leaf.startswith(_SENSITIVE_PREFIXES)
        or "_secret_" in leaf
        or "password" in leaf
        or "passwd" in leaf
    )


def redact_payload(value: Any, redactor: PIIRedactor | None = None) -> Any:
    """Recursively redact PII and credential-keyed entries across nested containers."""
    resolved = redactor if redactor is not None else PIIRedactor()
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, SecretStr):
        return REDACTED_SECRET_VALUE
    if isinstance(value, str):
        return resolved.redact(value).redacted_text
    if isinstance(value, (bytes, bytearray)):
        return resolved.redact(value.decode("utf-8", errors="replace")).redacted_text
    if isinstance(value, Mapping):
        return {
            raw_key: (
                REDACTED_SECRET_VALUE
                if isinstance(raw_key, str) and is_sensitive_key(raw_key)
                else redact_payload(raw_item, resolved)
            )
            for raw_key, raw_item in cast(Mapping[Any, Any], value).items()
        }
    if isinstance(value, tuple):
        return tuple(redact_payload(item, resolved) for item in cast(tuple[Any, ...], value))
    if isinstance(value, (Sequence, set, frozenset)):
        items = cast(Sequence[Any] | set[Any] | frozenset[Any], value)
        return [redact_payload(item, resolved) for item in items]
    return value


def build_langfuse_mask_fn(redactor: PIIRedactor | None = None) -> MaskFunction:
    """Build a synchronous Langfuse SDK ``mask`` callable backed by ``PIIRedactor``."""
    resolved = redactor if redactor is not None else PIIRedactor()

    def _mask(*, data: Any, **kwargs: Any) -> Any:
        _ = kwargs
        return redact_payload(data, resolved)

    return _mask


def _redact_metadata_json(raw_value: str, redactor: PIIRedactor) -> str:
    try:
        decoded: Any = json.loads(raw_value)
    except json.JSONDecodeError:
        return REDACTED_UNPARSEABLE_JSON
    return json.dumps(redact_payload(decoded, redactor), ensure_ascii=False)


def _redact_general_str(raw_value: str, redactor: PIIRedactor) -> str:
    if raw_value.strip().startswith(("{", "[")):
        try:
            decoded: Any = json.loads(raw_value)
        except json.JSONDecodeError:
            return redactor.redact(raw_value).redacted_text
        redacted = redact_payload(decoded, redactor)
        return json.dumps(redacted, ensure_ascii=False) if redacted != decoded else raw_value
    return redactor.redact(raw_value).redacted_text


def _as_str_sequence(value: AttributeValue) -> list[str] | None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        return None
    items = [item for item in value if isinstance(item, str)]
    return items if items and len(items) == len(value) else None


def build_mask_otel_spans_fn(redactor: PIIRedactor | None = None) -> MaskOtelSpansFunction:
    """Build a fail-closed Langfuse v5 ``mask_otel_spans`` export hook."""
    resolved = redactor if redactor is not None else PIIRedactor()

    def _mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        patches: dict[OtelSpanIdentifier, OtelSpanPatch] = {}
        for identifier, span in params.spans.items():
            delete_attrs: list[str] = []
            set_attrs: dict[str, AttributeValue] = {}
            for attr_key, attr_value in span.attributes.items():
                if is_sensitive_key(attr_key):
                    delete_attrs.append(attr_key)
                    continue
                transform = (
                    _redact_metadata_json
                    if attr_key.startswith(METADATA_ATTRIBUTE_PREFIXES)
                    else _redact_general_str
                )
                if isinstance(attr_value, str):
                    masked = transform(attr_value, resolved)
                    if masked != attr_value:
                        set_attrs[attr_key] = masked
                    continue
                str_items = _as_str_sequence(attr_value)
                if str_items is not None:
                    masked_seq = tuple(transform(item, resolved) for item in str_items)
                    if masked_seq != tuple(str_items):
                        set_attrs[attr_key] = masked_seq
            patches[identifier] = OtelSpanPatch(
                set_attributes=set_attrs, delete_attributes=tuple(delete_attrs)
            )
        return MaskOtelSpansResult(span_patches=patches)

    return _mask_otel_spans
