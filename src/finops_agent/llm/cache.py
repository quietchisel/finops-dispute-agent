"""Implicit prefix cache helpers aligned with ADR-0004 (DeepSeek / DashScope)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from typing import Any, Final, cast

UNSUPPORTED_CACHE_CONTROL_KEYS: Final[frozenset[str]] = frozenset({"cache_control", "cache_edits"})


def _canonicalize_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _canonicalize_value(v)
            for k, v in sorted(cast(Mapping[Any, Any], value).items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in cast(Sequence[Any], value)]
    return value


def _extract_tool_name(tool_schema: Mapping[str, Any]) -> str:
    raw_name = tool_schema.get("name")
    if isinstance(raw_name, str) and raw_name:
        return raw_name
    fn_block = tool_schema.get("function")
    if isinstance(fn_block, Mapping):
        fn_name = cast(Mapping[Any, Any], fn_block).get("name")
        if isinstance(fn_name, str) and fn_name:
            return fn_name
    return ""


def canonicalize_tool_schemas(tools: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Return tool schemas with lexicographically sorted keys and deterministic tool order."""
    items: list[tuple[tuple[str, str], dict[str, Any]]] = []
    for tool in tools:
        canonical = cast(dict[str, Any], _canonicalize_value(tool))
        serialized = json.dumps(
            canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        items.append(((_extract_tool_name(canonical), serialized), canonical))
    items.sort(key=lambda item: item[0])
    return tuple(item[1] for item in items)


def format_frozen_date_header(dt: datetime | date) -> str:
    """Format a date/datetime into a frozen ``YYYY-MM-DD`` prefix-cache header."""
    return dt.strftime("%Y-%m-%d")


def strip_unsupported_cache_controls(payload: Any) -> Any:
    """Recursively remove Anthropic-only ``cache_control`` and ``cache_edits`` fields."""
    if isinstance(payload, Mapping):
        return {
            k: strip_unsupported_cache_controls(v)
            for k, v in cast(Mapping[Any, Any], payload).items()
            if not (isinstance(k, str) and k in UNSUPPORTED_CACHE_CONTROL_KEYS)
        }
    if isinstance(payload, list):
        return [strip_unsupported_cache_controls(item) for item in cast(list[Any], payload)]
    if isinstance(payload, tuple):
        return tuple(
            strip_unsupported_cache_controls(item) for item in cast(tuple[Any, ...], payload)
        )
    return payload


def _read_nested(obj: Any, path: Sequence[str]) -> Any:
    current: Any = obj
    for part in path:
        if current is None:
            return None
        current = (
            cast(Mapping[Any, Any], current).get(part)
            if isinstance(current, Mapping)
            else getattr(current, part, None)
        )
    return current


def _non_negative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def extract_cache_read_tokens(response: Any) -> int:
    """Extract cached input tokens from ``usage_metadata`` with ``response_metadata`` fallback."""
    primary = _non_negative_int(
        _read_nested(response, ("usage_metadata", "input_token_details", "cache_read"))
    )
    if primary is not None:
        return primary
    fallback = _non_negative_int(
        _read_nested(response, ("response_metadata", "token_usage", "prompt_cache_hit_tokens"))
    )
    return fallback if fallback is not None else 0


def cache_boundary_key(provider: str, model: str) -> tuple[str, str]:
    """Return the immutable ``(provider, model)`` prefix-cache reset boundary key."""
    clean_provider, clean_model = provider.strip(), model.strip()
    if not clean_provider or not clean_model:
        raise ValueError("provider and model must not be blank.")
    return (clean_provider, clean_model)
