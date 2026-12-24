"""Fail-closed Fernet cipher and PostgreSQL ``audit.pii_vault`` repository."""

from __future__ import annotations

import base64
import hashlib
import hmac
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
from cryptography.fernet import Fernet, InvalidToken
from pydantic import SecretStr

from finops_agent.config import Settings
from finops_agent.privacy.redactor import (
    PLACEHOLDER_PATTERN,
    PIIRedactor,
    PIIType,
    RedactionResult,
    format_placeholder,
)

_HMAC_DOMAIN_CONTEXT = b"finops-dispute-agent:audit.pii_vault:value-hmac:v1"
_MAX_ALLOCATION_RETRIES = 5


class PrivacyError(RuntimeError):
    """Base error for PII encryption and vault operations."""


class PrivacyConfigError(PrivacyError):
    """Raised when ``PII_VAULT_FERNET_KEY`` is missing, empty, or malformed."""


class PrivacyCryptoError(PrivacyError):
    """Raised when Fernet decryption fails (fail-closed, never exposes secret material)."""


class FernetVaultCipher:
    """Fail-closed Fernet encryption wrapper with domain-separated keyed HMAC."""

    def __init__(self, key: SecretStr | str | None) -> None:
        if key is None:
            raise PrivacyConfigError("PII_VAULT_FERNET_KEY is required and must not be None.")

        raw_key = key.get_secret_value() if isinstance(key, SecretStr) else key
        stripped = raw_key.strip()
        if not stripped:
            raise PrivacyConfigError("PII_VAULT_FERNET_KEY is empty.")

        try:
            key_bytes = stripped.encode("ascii")
            self._fernet = Fernet(key_bytes)
            decoded_key = base64.urlsafe_b64decode(key_bytes)
        except (ValueError, TypeError, UnicodeEncodeError) as exc:
            raise PrivacyConfigError(
                "PII_VAULT_FERNET_KEY must be a valid 32-byte url-safe base64 Fernet key."
            ) from exc

        self._hmac_key = hmac.new(decoded_key, _HMAC_DOMAIN_CONTEXT, hashlib.sha256).digest()

    def encrypt(self, plaintext: str) -> str:
        """Encrypt UTF-8 plaintext into a Fernet token string."""
        token = self._fernet.encrypt(plaintext.encode("utf-8"))
        return token.decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        """Decrypt a Fernet token string; raises ``PrivacyCryptoError`` on tamper/wrong key."""
        try:
            raw = self._fernet.decrypt(ciphertext.encode("ascii"))
        except (InvalidToken, ValueError, TypeError, UnicodeEncodeError) as exc:
            raise PrivacyCryptoError("Failed to decrypt PII vault ciphertext.") from exc
        return raw.decode("utf-8")

    def compute_value_hmac(self, pii_type: PIIType, canonical_value: str) -> str:
        """Return a deterministic keyed HMAC-SHA256 hex digest for vault deduplication."""
        payload = f"{pii_type.value}:{canonical_value}".encode()
        return hmac.new(self._hmac_key, payload, hashlib.sha256).hexdigest()


def _parse_placeholder_index(placeholder: str) -> int:
    suffix = placeholder.rsplit("_", maxsplit=1)[-1]
    return int(suffix) if suffix.isdigit() else 0


class PIIVault:
    """Async PostgreSQL ``audit.pii_vault`` repository backed by fail-closed Fernet encryption."""

    def __init__(
        self,
        cipher: FernetVaultCipher,
        *,
        ttl_hours: int = 24,
        redactor: PIIRedactor | None = None,
    ) -> None:
        if ttl_hours < 1:
            raise PrivacyConfigError("pii_vault_ttl_hours must be >= 1.")
        self._cipher = cipher
        self._ttl_hours = ttl_hours
        self._redactor = redactor or PIIRedactor()

    @classmethod
    def from_settings(cls, settings: Settings) -> PIIVault:
        """Construct a fail-closed ``PIIVault`` from runtime ``Settings``."""
        cipher = FernetVaultCipher(settings.pii_vault_fernet_key)
        return cls(cipher=cipher, ttl_hours=settings.pii_vault_ttl_hours)

    async def redact_and_store(
        self,
        conn: psycopg.AsyncConnection[Any],
        session_id: str,
        text: str,
        *,
        known_names: Sequence[str] | None = None,
        ttl_hours: int | None = None,
        now: datetime | None = None,
    ) -> RedactionResult:
        """Redact all 6 PII classes and persist Fernet ciphertexts in ``audit.pii_vault``."""
        if not session_id.strip():
            raise PrivacyError("session_id must be non-empty.")

        matches = self._redactor.find_matches(text, known_names=known_names)
        if not matches:
            return RedactionResult(redacted_text=text, placeholder_types={}, matches_count=0)

        effective_ttl = self._ttl_hours if ttl_hours is None else ttl_hours
        if effective_ttl < 1:
            raise PrivacyConfigError("ttl_hours must be >= 1.")

        current_time = now or datetime.now(UTC)
        expires_at = current_time + timedelta(hours=effective_ttl)

        distinct_items: dict[tuple[PIIType, str], tuple[str, str]] = {}
        for match in matches:
            key = (match.pii_type, match.canonical_value)
            if key not in distinct_items:
                value_hmac = self._cipher.compute_value_hmac(match.pii_type, match.canonical_value)
                distinct_items[key] = (value_hmac, match.raw_value)

        # Process distinct (pii_type, value_hmac) entries in deterministic sorted order
        # under a session-scoped 64-bit advisory lock to prevent deadlocks across concurrent
        # deliveries for the same conversation.
        ordered_items = sorted(
            distinct_items.items(),
            key=lambda item: (item[0][0].value, item[1][0]),
        )

        resolved_placeholders: dict[tuple[PIIType, str], str] = {}
        placeholder_types: dict[str, PIIType] = {}

        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"finops:pii:{session_id}",),
                )

            for (pii_type, canonical_value), (value_hmac, raw_value) in ordered_items:
                placeholder = await self._upsert_entry(
                    conn=conn,
                    session_id=session_id,
                    pii_type=pii_type,
                    value_hmac=value_hmac,
                    raw_value=raw_value,
                    expires_at=expires_at,
                )
                resolved_placeholders[(pii_type, canonical_value)] = placeholder
                placeholder_types[placeholder] = pii_type

        chunks: list[str] = []
        cursor = 0
        for match in matches:
            placeholder = resolved_placeholders[(match.pii_type, match.canonical_value)]
            chunks.append(text[cursor : match.start])
            chunks.append(placeholder)
            cursor = match.end
        chunks.append(text[cursor:])

        return RedactionResult(
            redacted_text="".join(chunks),
            placeholder_types=placeholder_types,
            matches_count=len(matches),
        )

    async def _upsert_entry(
        self,
        *,
        conn: psycopg.AsyncConnection[Any],
        session_id: str,
        pii_type: PIIType,
        value_hmac: str,
        raw_value: str,
        expires_at: datetime,
    ) -> str:
        """Deterministically reuse or allocate a session-scoped placeholder row."""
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

        ciphertext = self._cipher.encrypt(raw_value)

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
                # Concurrent placeholder index allocation in same session; retry with next index.
                continue

        raise PrivacyError(
            f"Unable to allocate unique PII placeholder for type {pii_type.value} "
            f"after {_MAX_ALLOCATION_RETRIES} attempts."
        )

    async def detokenize(
        self,
        conn: psycopg.AsyncConnection[Any],
        session_id: str,
        text: str,
        *,
        now: datetime | None = None,
    ) -> str:
        """Restore non-expired placeholders for ``session_id`` from ``audit.pii_vault``."""
        found_tokens = sorted(set(PLACEHOLDER_PATTERN.findall(text)))
        if not found_tokens:
            return text

        current_time = now or datetime.now(UTC)
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT placeholder, ciphertext
                FROM audit.pii_vault
                WHERE session_id = %s
                  AND placeholder = ANY(%s)
                  AND expires_at > %s
                """,
                (session_id, found_tokens, current_time),
            )
            rows = await cur.fetchall()

        if not rows:
            return text

        replacements: dict[str, str] = {
            str(placeholder): self._cipher.decrypt(str(ciphertext))
            for placeholder, ciphertext in rows
        }
        return PLACEHOLDER_PATTERN.sub(
            lambda match: replacements.get(match.group(0), match.group(0)),
            text,
        )

    async def purge_expired(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        now: datetime | None = None,
    ) -> int:
        """Physically delete all expired rows from ``audit.pii_vault``."""
        current_time = now or datetime.now(UTC)
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE expires_at <= %s",
                (current_time,),
            )
            return int(cur.rowcount or 0)

    async def purge_session(
        self,
        conn: psycopg.AsyncConnection[Any],
        session_id: str,
    ) -> int:
        """Physically delete all rows for a closed/terminated session."""
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE session_id = %s",
                (session_id,),
            )
            return int(cur.rowcount or 0)
