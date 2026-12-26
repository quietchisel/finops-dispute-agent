"""Chatwoot Private Note writeback client with zero-PII and zero-secret-leak guarantees.

Implements ADR-0002 Amendments (2026-12-25):
- Sole outbound Chatwoot HTTP client inside the MCP gateway process.
- Defaults unconditionally to ``private: true`` internal notes with deterministic ``source_id``.
- Enforces an ``asyncio.timeout(5.0)`` wall-clock cap and wraps all ``httpx``/timeout
  failures using ``raise ChatwootWritebackError(...) from None`` so ``api_access_token``
  headers can never leak via exception chaining.
- Runs ``PIIRedactor`` over all outbound content and optionally renders structured
  ``format_masked_pii`` tokens, never detokenizing raw PII into Chatwoot notes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any, Literal, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

from finops_agent.config import Settings
from finops_agent.mcp.context import resolve_hmac_secret
from finops_agent.mcp.redaction import format_masked_pii
from finops_agent.privacy.redactor import PIIRedactor, PIIType

DEFAULT_CHATWOOT_TIMEOUT_SECONDS = 5.0


class ChatwootWritebackError(RuntimeError):
    """Sanitized error raised when Chatwoot private note delivery fails."""

    def __init__(self, message: str, *, definite_failure: bool = True) -> None:
        super().__init__(message)
        self.definite_failure = definite_failure


class ChatwootConfigError(ChatwootWritebackError):
    """Raised when ``CHATWOOT_SERVICE_TOKEN`` or base URL is unconfigured."""

    def __init__(self, message: str) -> None:
        super().__init__(message, definite_failure=True)


class ChatwootNoteResult(BaseModel):
    """Structured result of a Chatwoot private note writeback."""

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(ge=0)
    conversation_id: int = Field(ge=0)
    source_id: str = Field(min_length=1, max_length=256)
    private: Literal[True] = True
    message_id: int | None = None
    content: str


class ChatwootPrivateNoteClient:
    """Async HTTP client posting sanitized Private Notes to Chatwoot v4.21.0-ce."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        settings: Settings,
        redactor: PIIRedactor | None = None,
        timeout_seconds: float = DEFAULT_CHATWOOT_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        self._http_client = http_client
        self._settings = settings
        self._redactor = redactor or PIIRedactor()
        self._timeout_seconds = float(timeout_seconds)

    def sanitize_note_content(
        self,
        content: str,
        *,
        masked_values: Mapping[str, tuple[PIIType | str, str]] | None = None,
    ) -> str:
        """Apply optional structured display masks and strip any raw PII before send."""
        rendered = content
        if masked_values:
            for placeholder_key, (pii_type, raw_or_canonical) in masked_values.items():
                masked = format_masked_pii(pii_type, raw_or_canonical)
                rendered = rendered.replace(placeholder_key, masked)
        return self._redactor.redact(rendered).redacted_text.strip()

    async def post_private_note(
        self,
        *,
        account_id: int,
        conversation_id: int,
        content: str,
        source_id: str,
        masked_values: Mapping[str, tuple[PIIType | str, str]] | None = None,
    ) -> ChatwootNoteResult:
        """Post a private note to Chatwoot with wall-clock timeout and secret isolation."""
        token = resolve_hmac_secret(self._settings.chatwoot_service_token)
        if token is None:
            raise ChatwootConfigError(
                "CHATWOOT_SERVICE_TOKEN is unset or configured with a placeholder value."
            )

        base_url = self._settings.chatwoot_base_url.strip().rstrip("/")
        if not base_url:
            raise ChatwootConfigError("CHATWOOT_BASE_URL must not be empty.")

        cleaned_source_id = source_id.strip()
        if not cleaned_source_id:
            raise ChatwootWritebackError("source_id must not be empty.")

        safe_content = self.sanitize_note_content(content, masked_values=masked_values)
        if not safe_content:
            raise ChatwootWritebackError("Private note content must not be empty.")

        url = f"{base_url}/api/v1/accounts/{account_id}/conversations/{conversation_id}/messages"
        headers = {
            "api_access_token": token,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "content": safe_content,
            "message_type": "outgoing",
            "private": True,
            "source_id": cleaned_source_id,
        }

        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await self._http_client.post(url, headers=headers, json=payload)
        except (TimeoutError, httpx.TimeoutException):
            raise ChatwootWritebackError(
                f"Chatwoot private note writeback timed out after {self._timeout_seconds:.1f}s.",
                definite_failure=False,
            ) from None
        except httpx.TransportError:
            raise ChatwootWritebackError(
                "Chatwoot private note writeback failed due to HTTP transport error.",
                definite_failure=False,
            ) from None
        except httpx.HTTPError:
            raise ChatwootWritebackError(
                "Chatwoot private note writeback failed due to HTTP client error.",
                definite_failure=True,
            ) from None

        if response.status_code >= 400:
            raise ChatwootWritebackError(
                f"Chatwoot API rejected private note writeback with HTTP {response.status_code}.",
                definite_failure=True,
            ) from None

        message_id: int | None = None
        try:
            body: Any = response.json()
            if isinstance(body, dict):
                body_dict = cast(dict[str, Any], body)
                raw_id: Any = body_dict.get("id")
                if isinstance(raw_id, int) and not isinstance(raw_id, bool):
                    message_id = raw_id
        except ValueError:
            message_id = None

        return ChatwootNoteResult(
            account_id=account_id,
            conversation_id=conversation_id,
            source_id=cleaned_source_id,
            private=True,
            message_id=message_id,
            content=safe_content,
        )

    async def find_private_note_by_source_id(
        self,
        account_id: int,
        conversation_id: int,
        source_id: str,
    ) -> ChatwootNoteResult | None:
        """Query Chatwoot conversation messages to reconcile an in-progress private note."""
        token = resolve_hmac_secret(self._settings.chatwoot_service_token)
        if token is None:
            raise ChatwootConfigError(
                "CHATWOOT_SERVICE_TOKEN is unset or configured with a placeholder value."
            )

        base_url = self._settings.chatwoot_base_url.strip().rstrip("/")
        if not base_url:
            raise ChatwootConfigError("CHATWOOT_BASE_URL must not be empty.")

        cleaned_source_id = source_id.strip()
        if not cleaned_source_id:
            raise ChatwootWritebackError("source_id must not be empty.", definite_failure=True)

        url = f"{base_url}/api/v1/accounts/{account_id}/conversations/{conversation_id}/messages"
        headers = {
            "api_access_token": token,
            "Accept": "application/json",
        }

        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await self._http_client.get(url, headers=headers)
        except (TimeoutError, httpx.TimeoutException):
            raise ChatwootWritebackError(
                f"Chatwoot private note reconciliation timed out after {self._timeout_seconds:.1f}s.",
                definite_failure=False,
            ) from None
        except httpx.TransportError:
            raise ChatwootWritebackError(
                "Chatwoot private note reconciliation failed due to HTTP transport error.",
                definite_failure=False,
            ) from None
        except httpx.HTTPError:
            raise ChatwootWritebackError(
                "Chatwoot private note reconciliation failed due to HTTP client error.",
                definite_failure=True,
            ) from None

        if response.status_code >= 400:
            raise ChatwootWritebackError(
                f"Chatwoot API rejected message lookup with HTTP {response.status_code}.",
                definite_failure=True,
            ) from None

        try:
            body: Any = response.json()
        except ValueError:
            raise ChatwootWritebackError(
                "Chatwoot API returned malformed JSON during message lookup.",
                definite_failure=False,
            ) from None

        raw_messages: list[Any]
        if isinstance(body, dict):
            body_dict = cast(dict[str, Any], body)
            payload = body_dict.get("payload")
            raw_messages = list(cast(list[Any], payload)) if isinstance(payload, list) else []
        elif isinstance(body, list):
            raw_messages = list(cast(list[Any], body))
        else:
            raw_messages = []

        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            msg = cast(dict[str, Any], item)
            if msg.get("private") is not True:
                continue
            if msg.get("source_id") != cleaned_source_id:
                continue
            raw_id = msg.get("id")
            message_id = (
                raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None
            )
            raw_content = msg.get("content")
            safe_content = (
                self.sanitize_note_content(raw_content) if isinstance(raw_content, str) else ""
            )
            return ChatwootNoteResult(
                account_id=account_id,
                conversation_id=conversation_id,
                source_id=cleaned_source_id,
                private=True,
                message_id=message_id,
                content=safe_content,
            )

        return None
