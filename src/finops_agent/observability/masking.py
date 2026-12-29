"""Synchronous, zero-I/O dual-layer PII & credential masking for Langfuse v5."""

from __future__ import annotations

import dataclasses
import json
import re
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
from pydantic import BaseModel, SecretStr

from finops_agent.privacy.redactor import PIIRedactor

REDACTED_SECRET_VALUE: Final[str] = "[REDACTED_SECRET]"  # noqa: S105
REDACTED_UNPARSEABLE_JSON: Final[str] = "[REDACTED_UNPARSEABLE_JSON]"
METADATA_ATTRIBUTE_PREFIXES: Final[tuple[str, ...]] = (
    "langfuse.trace.metadata",
    "langfuse.observation.metadata",
    "langfuse.experiment.metadata",
    "langfuse.experiment.item.metadata",
)
_MAX_JSON_RECURSION_DEPTH: Final[int] = 4
_CAMEL_UPPER_RE: Final[re.Pattern[str]] = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(r"([a-z0-9])([A-Z])")
_SEGMENT_SEP_RE: Final[re.Pattern[str]] = re.compile(r"[-\s]+")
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
    "_pwd",
    "_private_key",
    "_fernet_key",
    "_credential",
    "_credentials",
)
_SENSITIVE_PREFIXES: Final[tuple[str, ...]] = ("secret_", "password_", "passwd_", "api_key_")


def _normalize_key_segment(segment: str) -> str:
    step1 = _CAMEL_UPPER_RE.sub(r"\1_\2", segment.strip())
    step2 = _CAMEL_BOUNDARY_RE.sub(r"\1_\2", step1)
    return _SEGMENT_SEP_RE.sub("_", step2.lower()).strip("_")


def _is_sensitive_segment(normalized: str) -> bool:
    if not normalized:
        return False
    return (
        normalized in _EXACT_SENSITIVE_LEAVES
        or normalized.endswith(_SENSITIVE_SUFFIXES)
        or normalized.startswith(_SENSITIVE_PREFIXES)
        or "_secret_" in normalized
        or "password" in normalized
        or "passwd" in normalized
    )


def is_sensitive_key(key: str) -> bool:
    """Return ``True`` when any segment of an attribute or dict key names a credential/secret."""
    stripped = key.strip()
    if not stripped:
        return False
    return any(_is_sensitive_segment(_normalize_key_segment(seg)) for seg in stripped.split("."))


def _is_metadata_attribute(key: str) -> bool:
    return any(
        key == prefix or key.startswith(f"{prefix}.") for prefix in METADATA_ATTRIBUTE_PREFIXES
    )


def _redact_str(raw_value: str, redactor: PIIRedactor, *, depth: int) -> str:
    if depth < _MAX_JSON_RECURSION_DEPTH:
        stripped = raw_value.strip()
        if stripped.startswith(("{", "[")) or (stripped.startswith('"') and "\\u" in stripped):
            try:
                decoded: Any = json.loads(raw_value)
            except json.JSONDecodeError:
                return redactor.redact(raw_value).redacted_text
            redacted = _redact_payload(decoded, redactor, depth=depth + 1)
            if redacted != decoded:
                return json.dumps(redacted, ensure_ascii=False)
            return raw_value
    return redactor.redact(raw_value).redacted_text


def _redact_payload(value: Any, resolved: PIIRedactor, *, depth: int) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, SecretStr):
        return REDACTED_SECRET_VALUE
    if isinstance(value, BaseModel):
        return _redact_payload(value.model_dump(), resolved, depth=depth)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _redact_payload(dataclasses.asdict(cast(Any, value)), resolved, depth=depth)
    if isinstance(value, str):
        return _redact_str(value, resolved, depth=depth)
    if isinstance(value, (bytes, bytearray)):
        return _redact_str(bytes(value).decode("utf-8", errors="replace"), resolved, depth=depth)
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for raw_key, raw_item in cast(Mapping[Any, Any], value).items():
            if isinstance(raw_key, str):
                sensitive = is_sensitive_key(raw_key)
                redacted_key: Any = resolved.redact(raw_key).redacted_text
                result[redacted_key] = (
                    REDACTED_SECRET_VALUE
                    if sensitive
                    else _redact_payload(raw_item, resolved, depth=depth)
                )
            else:
                result[raw_key] = _redact_payload(raw_item, resolved, depth=depth)
        return result
    if isinstance(value, tuple):
        return tuple(
            _redact_payload(item, resolved, depth=depth) for item in cast(tuple[Any, ...], value)
        )
    if isinstance(value, (Sequence, set, frozenset)):
        items = cast(Sequence[Any] | set[Any] | frozenset[Any], value)
        return [_redact_payload(item, resolved, depth=depth) for item in items]
    return value


def redact_payload(value: Any, redactor: PIIRedactor | None = None) -> Any:
    """Recursively redact PII and credential-keyed entries across nested containers."""
    resolved = redactor if redactor is not None else PIIRedactor()
    return _redact_payload(value, resolved, depth=0)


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
    return json.dumps(_redact_payload(decoded, redactor, depth=1), ensure_ascii=False)


def _sanitize_otel_nested(value: Any, redactor: PIIRedactor) -> tuple[bool, Any]:
    """Recursively sanitize nested values inside OTel Mapping/Sequence containers (fail-closed)."""
    if value is None or isinstance(value, (bool, int, float)):
        return True, value
    if isinstance(value, str):
        return True, _redact_str(value, redactor, depth=0)
    if isinstance(value, (bytes, bytearray)):
        decoded = bytes(value).decode("utf-8", errors="replace")
        return True, _redact_str(decoded, redactor, depth=0)
    if isinstance(value, Mapping):
        return _sanitize_otel_mapping(cast(Mapping[Any, Any], value), redactor)
    if isinstance(value, Sequence):
        out_items: list[Any] = []
        for item in cast(Sequence[Any], value):
            ok, cleaned = _sanitize_otel_nested(item, redactor)
            if not ok:
                return False, None
            out_items.append(cleaned)
        return True, tuple(out_items)
    return False, None


def _sanitize_otel_mapping(
    mapping: Mapping[Any, Any], redactor: PIIRedactor
) -> tuple[bool, dict[str, Any] | None]:
    sanitized: dict[str, Any] = {}
    for raw_key, raw_item in mapping.items():
        if not isinstance(raw_key, str):
            return False, None
        sensitive = is_sensitive_key(raw_key)
        clean_key = redactor.redact(raw_key).redacted_text
        if sensitive:
            sanitized[clean_key] = REDACTED_SECRET_VALUE
            continue
        ok, cleaned_item = _sanitize_otel_nested(raw_item, redactor)
        if not ok:
            return False, None
        sanitized[clean_key] = cleaned_item
    return True, sanitized


def _sanitize_otel_attribute(
    value: Any,
    redactor: PIIRedactor,
    *,
    is_metadata: bool,
) -> tuple[bool, Any, bool]:
    """Sanitize a top-level OTel attribute value; returns ``(is_safe, value, changed)``."""
    if value is None or isinstance(value, (bool, int, float)):
        return True, value, False
    if isinstance(value, str):
        masked = (
            _redact_metadata_json(value, redactor)
            if is_metadata
            else _redact_str(value, redactor, depth=0)
        )
        return True, masked, masked != value
    if isinstance(value, (bytes, bytearray)):
        decoded = bytes(value).decode("utf-8", errors="replace")
        masked = (
            _redact_metadata_json(decoded, redactor)
            if is_metadata
            else _redact_str(decoded, redactor, depth=0)
        )
        return True, masked, True
    if isinstance(value, Mapping):
        ok, sanitized_map = _sanitize_otel_mapping(cast(Mapping[Any, Any], value), redactor)
        if not ok or sanitized_map is None:
            return False, None, False
        try:
            serialized = json.dumps(sanitized_map, ensure_ascii=False)
        except (TypeError, ValueError):
            return False, None, False
        return True, serialized, True
    if isinstance(value, Sequence):
        sanitized_items: list[Any] = []
        changed = False
        for item in cast(Sequence[Any], value):
            if item is None or isinstance(item, (bool, int, float)):
                sanitized_items.append(item)
                continue
            if isinstance(item, str):
                masked = (
                    _redact_metadata_json(item, redactor)
                    if is_metadata
                    else _redact_str(item, redactor, depth=0)
                )
                if masked != item:
                    changed = True
                sanitized_items.append(masked)
                continue
            if isinstance(item, (bytes, bytearray)):
                decoded = bytes(item).decode("utf-8", errors="replace")
                masked = (
                    _redact_metadata_json(decoded, redactor)
                    if is_metadata
                    else _redact_str(decoded, redactor, depth=0)
                )
                changed = True
                sanitized_items.append(masked)
                continue
            ok, cleaned = _sanitize_otel_nested(item, redactor)
            if not ok:
                return False, None, False
            changed = True
            sanitized_items.append(cleaned)
        return True, tuple(sanitized_items), changed
    return False, None, False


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
                is_safe, sanitized, changed = _sanitize_otel_attribute(
                    attr_value,
                    resolved,
                    is_metadata=_is_metadata_attribute(attr_key),
                )
                if not is_safe:
                    delete_attrs.append(attr_key)
                    continue
                if changed:
                    set_attrs[attr_key] = cast(AttributeValue, sanitized)
            patches[identifier] = OtelSpanPatch(
                set_attributes=set_attrs, delete_attributes=tuple(delete_attrs)
            )
        return MaskOtelSpansResult(span_patches=patches)

    return _mask_otel_spans
