"""Pre-tool PII canonicalization bridge, 7-field outbound redactor, display masking,
and deterministic 10K output budget enforcement (ADR-0002 / ADR-0004).
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import MappingProxyType
from typing import Any, cast

import psycopg
from psycopg.pq import TransactionStatus
from pydantic import BaseModel

from finops_agent.privacy.redactor import (
    PLACEHOLDER_PATTERN,
    PIIRedactor,
    PIIType,
    format_placeholder,
)
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault, PrivacyError

MANDATORY_PII_FIELDS: Mapping[str, PIIType] = MappingProxyType(
    {
        "holder_name": PIIType.PERSON,
        "counterparty_name": PIIType.PERSON,
        "account_no": PIIType.ACCT_NO,
        "card_no": PIIType.BANK_CARD,
        "id_card": PIIType.ID_CARD,
        "phone": PIIType.PHONE,
        "email": PIIType.EMAIL,
    }
)

_FULLWIDTH_MAP: dict[int, str] = {code: chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)}
_FULLWIDTH_MAP.update(
    {
        0x3000: " ",
        0x00A0: " ",
        0x2002: " ",
        0x2003: " ",
        0x2009: " ",
        0x2010: "-",
        0x2011: "-",
        0x2012: "-",
        0x2013: "-",
        0x2014: "-",
        0x2015: "-",
        0x2212: "-",
    }
)
_FOLD_TABLE = str.maketrans(_FULLWIDTH_MAP)
_NON_DIGITS_RE = re.compile(r"\D+")
_ID_SEP_RE = re.compile(r"[\s\-._\u00b7\u00ad\u200b\u200c\u200d\u2060\ufeff]+")
_EXACT_PLACEHOLDER_RE = re.compile(
    r"^PII:(?P<pii_type>ID_CARD|BANK_CARD|PHONE|EMAIL|PERSON|ACCT_NO)_(?P<idx>\d+)$"
)
_MAX_ALLOCATION_RETRIES = 5

VaultStoreFn = Callable[[PIIType, str, str], str]


class MCPRedactionError(RuntimeError):
    """Base error raised by MCP PII bridge and outbound redaction helpers."""


class PIITokenResolutionError(MCPRedactionError):
    """Raised when a declared PII placeholder cannot be resolved or has a mismatched type."""


def _coerce_pii_type(pii_type: PIIType | str) -> PIIType:
    if isinstance(pii_type, PIIType):
        return pii_type
    return PIIType(pii_type.strip().upper())


def _fold_unicode(text: str) -> str:
    return text.translate(_FOLD_TABLE)


def build_vault_session_id(account_id: int, conversation_id: int) -> str:
    """Return the canonical ADR-0002 vault session identifier ``conv:{account_id}:{conversation_id}``."""
    return f"conv:{account_id}:{conversation_id}"


def canonicalize_pii_value(pii_type: PIIType | str, raw_value: str) -> str:
    """Normalize a raw PII value into canonical form for ``mock_core`` lookups and masking."""
    resolved = _coerce_pii_type(pii_type)
    folded = _fold_unicode(raw_value)

    if resolved in (PIIType.BANK_CARD, PIIType.ACCT_NO):
        return _NON_DIGITS_RE.sub("", folded)
    if resolved == PIIType.PHONE:
        digits = _NON_DIGITS_RE.sub("", folded)
        if len(digits) == 15 and digits.startswith("00861"):
            return digits[4:]
        if len(digits) == 13 and digits.startswith("861"):
            return digits[2:]
        return digits
    if resolved == PIIType.ID_CARD:
        return _ID_SEP_RE.sub("", folded).upper()
    if resolved == PIIType.EMAIL:
        return folded.strip().lower()
    return raw_value.strip()


async def detokenize_and_canonicalize(
    conn: psycopg.AsyncConnection[Any],
    *,
    vault: PIIVault,
    session_id: str,
    pii_type: PIIType | str,
    token_or_value: str,
    now: datetime | None = None,
    require_vault_token: bool = True,
) -> str:
    """Detokenize a declared ``PII:<TYPE>_<N>`` placeholder and canonicalize for core lookup."""
    resolved_type = _coerce_pii_type(pii_type)
    stripped = token_or_value.strip()
    if not stripped:
        raise PIITokenResolutionError("PII lookup value must not be empty.")

    exact_match = _EXACT_PLACEHOLDER_RE.match(stripped)
    if exact_match is not None:
        token_type = PIIType(exact_match.group("pii_type"))
        if token_type != resolved_type:
            raise PIITokenResolutionError(
                f"PII placeholder type mismatch: expected {resolved_type.value}, "
                f"got {token_type.value}."
            )
        restored = await vault.detokenize(conn, session_id, stripped, now=now)
        if restored == stripped or PLACEHOLDER_PATTERN.search(restored) is not None:
            raise PIITokenResolutionError(
                f"Unable to resolve active vault entry for placeholder {stripped}."
            )
        canonical = canonicalize_pii_value(resolved_type, restored)
        if not canonical:
            raise PIITokenResolutionError(
                f"Resolved vault entry for {stripped} produced an empty canonical value."
            )
        return canonical

    if require_vault_token:
        raise PIITokenResolutionError(
            f"Lookup parameter must be a vaulted {resolved_type.value} placeholder token."
        )

    if PLACEHOLDER_PATTERN.search(stripped) is not None:
        raise PIITokenResolutionError(
            "Mixed or malformed PII placeholder is not allowed as a structured lookup parameter."
        )

    canonical = canonicalize_pii_value(resolved_type, stripped)
    if not canonical:
        raise PIITokenResolutionError(
            "PII lookup value produced an empty canonical value after normalization."
        )
    return canonical


def _normalize_payload_structure(payload: Any) -> Any:
    if isinstance(payload, BaseModel):
        return payload.model_dump(mode="json")
    if isinstance(payload, Mapping):
        mapping = cast(Mapping[Any, Any], payload)
        return {str(k): _normalize_payload_structure(v) for k, v in mapping.items()}
    if isinstance(payload, (list, tuple)):
        seq = cast(list[Any] | tuple[Any, ...], payload)
        return [_normalize_payload_structure(item) for item in seq]
    return payload


def _collect_known_person_names(node: Any, out: set[str]) -> None:
    if isinstance(node, Mapping):
        mapping = cast(Mapping[Any, Any], node)
        for key, value in mapping.items():
            if str(key).lower() in ("holder_name", "counterparty_name"):
                if isinstance(value, str):
                    stripped = value.strip()
                    if len(stripped) >= 2 and _EXACT_PLACEHOLDER_RE.match(stripped) is None:
                        out.add(stripped)
                elif isinstance(value, list):
                    for item in cast(list[Any], value):
                        if isinstance(item, str):
                            stripped = item.strip()
                            if len(stripped) >= 2 and _EXACT_PLACEHOLDER_RE.match(stripped) is None:
                                out.add(stripped)
                        else:
                            _collect_known_person_names(item, out)
                else:
                    _collect_known_person_names(value, out)
            else:
                _collect_known_person_names(value, out)
    elif isinstance(node, list):
        items = cast(list[Any], node)
        for item in items:
            _collect_known_person_names(item, out)


def _make_stateless_store(
    existing_placeholders: dict[tuple[PIIType, str], str] | None = None,
) -> VaultStoreFn:
    mapping: dict[tuple[PIIType, str], str] = (
        existing_placeholders if existing_placeholders is not None else {}
    )
    counters: dict[PIIType, int] = {}
    for (existing_type, _canonical), placeholder in mapping.items():
        suffix = placeholder.rsplit("_", maxsplit=1)[-1]
        if suffix.isdigit():
            counters[existing_type] = max(counters.get(existing_type, 0), int(suffix))

    def _store(pii_type: PIIType, _raw_value: str, canonical_value: str) -> str:
        key = (pii_type, canonical_value)
        existing = mapping.get(key)
        if existing is not None:
            return existing
        next_index = counters.get(pii_type, 0) + 1
        counters[pii_type] = next_index
        placeholder = format_placeholder(pii_type, next_index)
        mapping[key] = placeholder
        return placeholder

    return _store


def redact_mcp_payload(
    payload: Any,
    *,
    vault_store_fn: VaultStoreFn | None = None,
    redactor: PIIRedactor | None = None,
    existing_placeholders: dict[tuple[PIIType, str], str] | None = None,
) -> Any:
    """Recursively redact mandatory 7 schema PII fields before running regex safety sweeps.

    Accepts dicts, lists, or Pydantic v2 models. Intercepts ``holder_name``,
    ``counterparty_name``, ``account_no``, ``card_no``, ``id_card``, ``phone``,
    and ``email`` deterministically (even for non-checksum synthetic cards or
    English names), then sweeps all remaining string fields via ``PIIRedactor``.
    """
    normalized = _normalize_payload_structure(payload)
    active_redactor = redactor or PIIRedactor()
    store_fn = vault_store_fn or _make_stateless_store(existing_placeholders)

    known_names_set: set[str] = set()
    _collect_known_person_names(normalized, known_names_set)
    known_names = sorted(known_names_set, key=len, reverse=True)

    def _sweep_free_text(text: str) -> str:
        if not text:
            return text
        matches = active_redactor.find_matches(text, known_names=known_names)
        if not matches:
            return text
        chunks: list[str] = []
        cursor = 0
        for match in matches:
            placeholder = store_fn(match.pii_type, match.raw_value, match.canonical_value)
            chunks.append(text[cursor : match.start])
            chunks.append(placeholder)
            cursor = match.end
        chunks.append(text[cursor:])
        return "".join(chunks)

    def _redact_mandatory_value(pii_type: PIIType, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, list):
            return [_redact_mandatory_value(pii_type, item) for item in cast(list[Any], value)]
        if isinstance(value, dict):
            return {
                k: _redact_mandatory_value(pii_type, v)
                for k, v in cast(dict[str, Any], value).items()
            }
        raw_text = (
            value.decode("utf-8", errors="replace")
            if isinstance(value, (bytes, bytearray))
            else (value if isinstance(value, str) else str(value))
        )
        stripped = raw_text.strip()
        if not stripped:
            return ""
        if _EXACT_PLACEHOLDER_RE.match(stripped) is not None:
            return stripped
        canonical = canonicalize_pii_value(pii_type, raw_text)
        if not canonical:
            canonical = stripped
        return store_fn(pii_type, raw_text, canonical)

    def _walk(node: Any) -> Any:
        if isinstance(node, dict):
            mapping = cast(dict[str, Any], node)
            result: dict[str, Any] = {}
            for key, value in mapping.items():
                lowered_key = key.lower()
                if lowered_key in MANDATORY_PII_FIELDS:
                    result[key] = _redact_mandatory_value(MANDATORY_PII_FIELDS[lowered_key], value)
                else:
                    result[key] = _walk(value)
            return result
        if isinstance(node, list):
            items = cast(list[Any], node)
            return [_walk(item) for item in items]
        if isinstance(node, str):
            return _sweep_free_text(node)
        if node is None or isinstance(node, (bool, int, float)):
            return node
        textified = (
            node.decode("utf-8", errors="replace")
            if isinstance(node, (bytes, bytearray))
            else str(node)
        )
        return _sweep_free_text(textified)

    return _walk(normalized)


@asynccontextmanager
async def _ensure_transaction(conn: psycopg.AsyncConnection[Any]) -> AsyncGenerator[None, None]:
    if conn.info.transaction_status == TransactionStatus.IDLE:
        async with conn.transaction():
            yield
    else:
        yield


def _parse_placeholder_index(placeholder: str) -> int:
    suffix = placeholder.rsplit("_", maxsplit=1)[-1]
    return int(suffix) if suffix.isdigit() else 0


async def _upsert_vault_entry(
    *,
    conn: psycopg.AsyncConnection[Any],
    cipher: FernetVaultCipher,
    session_id: str,
    pii_type: PIIType,
    value_hmac: str,
    raw_value: str,
    expires_at: datetime,
) -> str:
    """Persist or reuse a single encrypted ``audit.pii_vault`` entry."""
    async with conn.cursor() as cur:
        await cur.execute(
            """
            UPDATE audit.pii_vault
            SET expires_at = GREATEST(expires_at, %s)
            WHERE session_id = %s AND pii_type = %s AND value_hmac = %s
            RETURNING placeholder
            """,
            (expires_at, session_id, pii_type.value, value_hmac),
        )
        updated = await cur.fetchone()
        if updated is not None:
            return str(updated[0])

    ciphertext = cipher.encrypt(raw_value)
    for _attempt in range(_MAX_ALLOCATION_RETRIES):
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT placeholder
                FROM audit.pii_vault
                WHERE session_id = %s AND pii_type = %s
                """,
                (session_id, pii_type.value),
            )
            rows = await cur.fetchall()
            max_idx = max((_parse_placeholder_index(str(r[0])) for r in rows), default=0)
            candidate = format_placeholder(pii_type, max_idx + 1)

        try:
            async with conn.transaction(), conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.pii_vault (
                        session_id,
                        placeholder,
                        pii_type,
                        value_hmac,
                        ciphertext,
                        expires_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (session_id, pii_type, value_hmac)
                    DO UPDATE SET expires_at = GREATEST(
                        audit.pii_vault.expires_at,
                        EXCLUDED.expires_at
                    )
                    RETURNING placeholder
                    """,
                    (
                        session_id,
                        candidate,
                        pii_type.value,
                        value_hmac,
                        ciphertext,
                        expires_at,
                    ),
                )
                inserted = await cur.fetchone()
                if inserted is not None:
                    return str(inserted[0])
        except psycopg.errors.UniqueViolation:
            continue

    raise PrivacyError(
        f"Unable to allocate unique PII placeholder for type {pii_type.value} "
        f"after {_MAX_ALLOCATION_RETRIES} attempts."
    )


async def aredact_mcp_payload(
    payload: Any,
    *,
    conn: psycopg.AsyncConnection[Any],
    cipher: FernetVaultCipher,
    session_id: str,
    ttl_hours: int = 72,
    redactor: PIIRedactor | None = None,
    now: datetime | None = None,
) -> Any:
    """Async vault-backed recursive redactor writing encrypted entries into ``audit.pii_vault``.

    Shares the exact HMAC and advisory-lock protocol of ``PIIVault`` so values
    previously vaulted during inbound message redaction reuse identical tokens.
    """
    if not session_id.strip():
        raise PrivacyError("session_id must be non-empty.")
    if ttl_hours < 1:
        raise ValueError("ttl_hours must be >= 1.")

    normalized = _normalize_payload_structure(payload)
    active_redactor = redactor or PIIRedactor()

    distinct_items: dict[tuple[PIIType, str], tuple[str, str]] = {}

    def _collect(pii_type: PIIType, raw_value: str, canonical_value: str) -> str:
        key = (pii_type, canonical_value)
        if key not in distinct_items:
            value_hmac = cipher.compute_value_hmac(pii_type, canonical_value)
            distinct_items[key] = (value_hmac, raw_value)
        return format_placeholder(pii_type, 0)

    # First pass collects all mandatory 7-field and free-text PII occurrences without DB I/O.
    first_pass = redact_mcp_payload(normalized, vault_store_fn=_collect, redactor=active_redactor)
    if not distinct_items:
        return first_pass

    current_time = now or datetime.now(UTC)
    expires_at = current_time + timedelta(hours=ttl_hours)

    ordered_items = sorted(
        distinct_items.items(),
        key=lambda item: (item[0][0].value, item[1][0]),
    )
    resolved: dict[tuple[PIIType, str], str] = {}

    async with _ensure_transaction(conn):
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"finops:pii:{session_id}",),
            )
        for (pii_type, canonical_value), (value_hmac, raw_value) in ordered_items:
            placeholder = await _upsert_vault_entry(
                conn=conn,
                cipher=cipher,
                session_id=session_id,
                pii_type=pii_type,
                value_hmac=value_hmac,
                raw_value=raw_value,
                expires_at=expires_at,
            )
            resolved[(pii_type, canonical_value)] = placeholder

    def _lookup(pii_type: PIIType, _raw_value: str, canonical_value: str) -> str:
        return resolved[(pii_type, canonical_value)]

    return redact_mcp_payload(normalized, vault_store_fn=_lookup, redactor=active_redactor)


def format_masked_pii(pii_type: PIIType | str, raw_or_canonical: str) -> str:
    """Compute a deterministic safe display mask for Chatwoot notes (never returns raw PII)."""
    resolved = _coerce_pii_type(pii_type)
    canonical = canonicalize_pii_value(resolved, raw_or_canonical)
    if not canonical:
        return ""

    if resolved in (PIIType.BANK_CARD, PIIType.ACCT_NO):
        if len(canonical) >= 8:
            return f"{canonical[:4]}****{canonical[-4:]}"
        if len(canonical) >= 4:
            return f"****{canonical[-4:]}"
        return "****"

    if resolved == PIIType.PHONE:
        if len(canonical) >= 7:
            return f"{canonical[:3]}****{canonical[-4:]}"
        return "****"

    if resolved == PIIType.ID_CARD:
        if len(canonical) == 18:
            return f"{canonical[:4]}{'*' * 10}{canonical[-4:]}"
        if len(canonical) >= 8:
            return f"{canonical[:4]}{'*' * (len(canonical) - 8)}{canonical[-4:]}"
        return "****"

    if resolved == PIIType.EMAIL:
        if "@" in canonical:
            local, domain = canonical.split("@", maxsplit=1)
            if local and domain:
                return f"{local[0]}***@{domain}"
        return "***@***"

    # PIIType.PERSON
    if len(canonical) == 1:
        return "*"
    stars = "*" * min(len(canonical) - 1, 3)
    return f"{canonical[0]}{stars}"


def format_empty_tool_output(tool_name: str) -> str:
    """Return the ADR-0004 empty-output placeholder string."""
    return f"({tool_name} completed with no output)"


def _serialize_compact(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str)


def enforce_output_budget(
    payload_dict: Mapping[str, Any],
    *,
    tool_name: str,
    max_chars: int = 10_000,
) -> dict[str, Any]:
    """Enforce deterministic inline JSON character budget with ``truncated: True`` marker."""
    if max_chars < 128:
        raise ValueError("max_chars must be >= 128.")

    if not payload_dict:
        return {"output": format_empty_tool_output(tool_name), "truncated": False}

    base_copy: dict[str, Any] = dict(payload_dict)
    serialized = _serialize_compact(base_copy)
    if len(serialized) <= max_chars:
        return base_copy

    # Strategy 1: Deterministically trim list collections from the tail while preserving metadata.
    list_keys = [k for k, v in base_copy.items() if isinstance(v, list)]
    if list_keys:
        candidate: dict[str, Any] = {
            k: list(cast(list[Any], v)) if isinstance(v, list) else v for k, v in base_copy.items()
        }
        has_int_count = (
            "count" in base_copy
            and isinstance(base_copy["count"], int)
            and not isinstance(base_copy["count"], bool)
        )
        original_count = int(base_copy["count"]) if has_int_count else 0
        candidate["truncated"] = True
        omitted_count = 0
        while len(_serialize_compact(candidate)) > max_chars:
            largest_key = max(list_keys, key=lambda key: len(candidate[key]))
            if not candidate[largest_key]:
                break
            candidate[largest_key].pop()
            omitted_count += 1
            candidate["omitted_items"] = omitted_count
            if has_int_count:
                candidate.setdefault("total_count", original_count)
                candidate["count"] = (
                    len(candidate[list_keys[0]])
                    if len(list_keys) == 1
                    else max(0, original_count - omitted_count)
                )
        if len(_serialize_compact(candidate)) <= max_chars:
            return candidate

    # Strategy 2: Bounded JSON preview envelope guaranteed to fit within max_chars
    # without slicing mid-PII:<TYPE>_<N> placeholder.
    empty_envelope: dict[str, Any] = {
        "tool_name": "",
        "truncated": True,
        "original_chars": len(serialized),
        "max_chars": max_chars,
        "preview": "",
    }
    base_overhead = len(_serialize_compact(empty_envelope))
    max_tool_name_budget = max(0, min(64, max_chars - base_overhead))
    safe_tool_name = tool_name[:max_tool_name_budget]
    while (
        safe_tool_name
        and len(_serialize_compact({**empty_envelope, "tool_name": safe_tool_name})) > max_chars
    ):
        safe_tool_name = safe_tool_name[:-1]

    low = 0
    high = min(len(serialized), max_chars)
    best_cut = 0
    while low <= high:
        mid = (low + high) // 2
        probe = {
            "tool_name": safe_tool_name,
            "truncated": True,
            "original_chars": len(serialized),
            "max_chars": max_chars,
            "preview": serialized[:mid],
        }
        if len(_serialize_compact(probe)) <= max_chars:
            best_cut = mid
            low = mid + 1
        else:
            high = mid - 1

    # Snap preview boundary backward if it lands inside a PII:<TYPE>_<N> placeholder.
    scan_window = serialized[: min(len(serialized), best_cut + 64)]
    for match in PLACEHOLDER_PATTERN.finditer(scan_window):
        if match.start() < best_cut < match.end():
            best_cut = match.start()
            break

    best_envelope: dict[str, Any] = {
        "tool_name": safe_tool_name,
        "truncated": True,
        "original_chars": len(serialized),
        "max_chars": max_chars,
        "preview": serialized[:best_cut],
    }
    if len(_serialize_compact(best_envelope)) > max_chars:
        raise MCPRedactionError("Bounded truncation envelope exceeded configured max_chars.")
    return best_envelope
