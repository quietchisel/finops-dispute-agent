"""Chatwoot v4.21.0-ce inbound webhook intake gateway.

Enforces strict body-size capping, fail-closed HMAC-SHA256 verification on raw
HTTP bytes, replay-skew validation, echo/event filtering, synchronous 6-class
PII redaction into ``audit.pii_vault``, and single-transaction atomic intake
into ``audit.agent_jobs`` and ``audit.audit_events`` with zero LLM calls.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import psycopg
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import SecretStr

from finops_agent.config import Settings
from finops_agent.db.checkpointer import FencedAsyncPostgresSaver
from finops_agent.privacy import PIIVault, PrivacyConfigError, PrivacyError

logger = logging.getLogger(__name__)

_UNIX_TIMESTAMP_RE = re.compile(r"^\d+$")
_DELIVERY_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_AGENT_BOT_SENDER_TYPES: frozenset[str] = frozenset({"user", "agent_bot"})
_PLACEHOLDER_SECRETS: frozenset[str] = frozenset({"changeme", "placeholder"})

ClockFn = Callable[[], float]


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised when a request body exceeds the configured byte cap."""


class _DuplicateDeliveryRollback(Exception):
    """Internal sentinel raised to roll back speculative PII writes on delivery races."""


@dataclass(frozen=True, slots=True)
class ParsedChatwootMessage:
    """Validated, actionable inbound Chatwoot message ready for atomic redaction + enqueue."""

    delivery_id: str
    account_id: int
    conversation_id: int
    message_id: int
    inbox_id: int | None
    content_type: str
    content: str
    sender_name: str | None
    payload_sha256: str

    @property
    def session_id(self) -> str:
        """Canonical session/thread identifier scoped to account and conversation."""
        return f"conv:{self.account_id}:{self.conversation_id}"


@dataclass(frozen=True, slots=True)
class WebhookIntakeResult:
    """Outcome of persisting an actionable Chatwoot message into PostgreSQL."""

    status: Literal["enqueued", "duplicate"]
    delivery_id: str
    job_id: uuid.UUID | None = None


@dataclass(frozen=True, slots=True)
class ParsedConversationClosure:
    """Validated ``conversation_status_changed`` (``resolved``) payload ready for cleanup."""

    delivery_id: str
    account_id: int
    conversation_id: int

    @property
    def session_id(self) -> str:
        """Canonical session/thread identifier scoped to account and conversation."""
        return f"conv:{self.account_id}:{self.conversation_id}"


@dataclass(frozen=True, slots=True)
class ConversationClosureResult:
    """Summary of an idempotent resolved-conversation cleanup run."""

    account_id: int
    conversation_id: int
    thread_id: str
    terminated_jobs: int
    expired_proposals: int
    purged_pii_rows: int


WebhookIntakeHandler = Callable[
    [ParsedChatwootMessage, PIIVault],
    Awaitable[WebhookIntakeResult],
]
WebhookClosureHandler = Callable[
    [ParsedConversationClosure, PIIVault],
    Awaitable[ConversationClosureResult],
]


def compute_chatwoot_signature(secret: str, timestamp: int | str, raw_body: bytes) -> str:
    """Compute Chatwoot v4.21.0-ce ``sha256=<hex>`` HMAC over ``{ts}.{raw_body}``."""
    signed_payload = f"{timestamp}.".encode() + raw_body
    digest = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def resolve_webhook_secret(secret: SecretStr | None) -> str | None:
    """Return a usable webhook secret or ``None`` if unset, blank, or placeholder."""
    if secret is None:
        return None
    raw = secret.get_secret_value().strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered.startswith("replace_with_") or lowered in _PLACEHOLDER_SECRETS:
        return None
    return raw


def _as_dict(value: Any) -> dict[str, Any] | None:
    """Narrow a JSON value to ``dict[str, Any]`` when it is a mapping."""
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return None


def _extract_positive_int(value: Any) -> int | None:
    """Return ``value`` if it is a strictly positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def evaluate_webhook_filter(
    payload: dict[str, Any],
    *,
    agent_service_user_id: int | None = None,
) -> str | None:
    """Return an ignore reason for non-actionable/echo events, or ``None`` if actionable.

    Chatwoot v4.21.0-ce ``Contact#webhook_data`` omits ``sender.type`` and emits
    ``contact_type`` instead; this filter intentionally never requires
    ``sender.type == "contact"``.
    """
    if payload.get("event") != "message_created":
        return "unsupported_event"

    if payload.get("message_type") != "incoming":
        return "non_incoming_message"

    if payload.get("private") is not False:
        return "private_or_invalid_visibility"

    sender = _as_dict(payload.get("sender"))
    if sender is not None:
        sender_type = sender.get("type")
        if isinstance(sender_type, str) and sender_type.lower() in _AGENT_BOT_SENDER_TYPES:
            return "agent_or_bot_sender"
        is_contact_sender = "contact_type" in sender and sender_type in (None, "contact")
        if (
            not is_contact_sender
            and agent_service_user_id is not None
            and _extract_positive_int(sender.get("id")) == agent_service_user_id
        ):
            return "service_user_sender"

    content_attributes = _as_dict(payload.get("content_attributes"))
    if content_attributes is not None and "agent_trace_id" in content_attributes:
        return "agent_echo_content_attribute"

    additional_attributes = _as_dict(payload.get("additional_attributes"))
    if (
        additional_attributes is not None
        and additional_attributes.get("emitted_by") == "finops_agent"
    ):
        return "agent_echo_additional_attribute"

    content = payload.get("content")
    if content is None or (isinstance(content, str) and not content.strip()):
        return "empty_or_attachment_only_message"

    return None


def parse_actionable_message(
    payload: dict[str, Any],
    *,
    delivery_id: str,
    payload_sha256: str,
) -> ParsedChatwootMessage | None:
    """Extract required positive IDs and content from an actionable incoming webhook."""
    account = _as_dict(payload.get("account"))
    conversation = _as_dict(payload.get("conversation"))

    account_id = _extract_positive_int(account.get("id")) if account is not None else None
    conversation_id = (
        _extract_positive_int(conversation.get("id")) if conversation is not None else None
    )
    message_id = _extract_positive_int(payload.get("id"))
    content = payload.get("content")

    if (
        account_id is None
        or conversation_id is None
        or message_id is None
        or not isinstance(content, str)
        or not content.strip()
    ):
        return None

    inbox = _as_dict(payload.get("inbox"))
    inbox_id = (
        _extract_positive_int(inbox.get("id"))
        if inbox is not None
        else _extract_positive_int(payload.get("inbox_id"))
    )

    raw_content_type = payload.get("content_type")
    content_type = (
        raw_content_type.strip()
        if isinstance(raw_content_type, str) and raw_content_type.strip()
        else "text"
    )

    sender = _as_dict(payload.get("sender"))
    sender_name: str | None = None
    if sender is not None:
        raw_name = sender.get("name")
        if isinstance(raw_name, str) and raw_name.strip():
            sender_name = raw_name.strip()

    return ParsedChatwootMessage(
        delivery_id=delivery_id,
        account_id=account_id,
        conversation_id=conversation_id,
        message_id=message_id,
        inbox_id=inbox_id,
        content_type=content_type,
        content=content,
        sender_name=sender_name,
        payload_sha256=payload_sha256,
    )


def parse_conversation_closure(
    payload: dict[str, Any],
    *,
    delivery_id: str,
) -> ParsedConversationClosure | None:
    """Extract required positive IDs from a resolved ``conversation_status_changed`` webhook."""
    account = _as_dict(payload.get("account"))
    conversation = _as_dict(payload.get("conversation"))

    account_id = (
        _extract_positive_int(account.get("id"))
        if account is not None
        else _extract_positive_int(payload.get("account_id"))
    )
    if account_id is None and conversation is not None:
        account_id = _extract_positive_int(conversation.get("account_id"))

    conversation_id = (
        _extract_positive_int(conversation.get("id"))
        if conversation is not None
        else _extract_positive_int(payload.get("id"))
    )
    if account_id is None or conversation_id is None:
        return None

    return ParsedConversationClosure(
        delivery_id=delivery_id,
        account_id=account_id,
        conversation_id=conversation_id,
    )


def _extract_conversation_status(payload: dict[str, Any]) -> Any:
    """Extract conversation status from top-level or nested ``conversation`` object."""
    if "status" in payload:
        return payload.get("status")
    conversation = _as_dict(payload.get("conversation"))
    if conversation is not None and "status" in conversation:
        return conversation.get("status")
    return None


async def purge_resolved_conversation(
    pool: AsyncConnectionPool[Any],
    vault: PIIVault,
    *,
    account_id: int,
    conversation_id: int,
    delivery_id: str,
    connect_timeout_seconds: float | None = None,
) -> ConversationClosureResult:
    """Race-free, idempotent single-transaction cleanup for a resolved Chatwoot conversation.

    Follows the global lock hierarchy ``finops:conv -> hitl_proposals -> agent_jobs``:
    acquires the canonical conversation advisory lock, expires ``pending`` and unexecuted
    ``approved`` HITL proposals ordered by ``proposal_id ASC``, terminates ``queued``/``running``
    jobs ordered by ``job_id ASC`` while incrementing ``fencing_epoch``, purges
    ``audit.pii_vault`` and ``langgraph.*`` checkpoints, and appends a
    ``conversation_resolved_purged`` audit event — all inside one ACID transaction.
    """
    thread_id = f"conv:{account_id}:{conversation_id}"
    advisory_key = f"finops:conv:{account_id}:{conversation_id}"

    async with pool.connection(timeout=connect_timeout_seconds) as conn, conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute("SET LOCAL lock_timeout = '3000ms'")
            await cur.execute("SET LOCAL statement_timeout = '5000ms'")
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (advisory_key,),
            )
            # 1. Expire pending and unexecuted approved HITL proposals (proposal_id ASC).
            await cur.execute(
                """
                UPDATE audit.hitl_proposals
                SET status = 'expired',
                    updated_at = NOW()
                WHERE proposal_id IN (
                    SELECT proposal_id
                    FROM audit.hitl_proposals
                    WHERE account_id = %s
                      AND conversation_id = %s
                      AND status IN ('pending', 'approved')
                    ORDER BY proposal_id ASC
                    FOR UPDATE
                )
                RETURNING proposal_id
                """,
                (account_id, conversation_id),
            )
            expired_rows = await cur.fetchall()
            expired_proposals = len(expired_rows)

            # 2. Terminate queued/running jobs and bump fencing_epoch (job_id ASC).
            await cur.execute(
                """
                UPDATE audit.agent_jobs
                SET status = 'failed',
                    lease_owner = NULL,
                    lease_until = NULL,
                    fencing_epoch = fencing_epoch + 1,
                    last_error = 'conversation_resolved_terminated',
                    updated_at = NOW()
                WHERE job_id IN (
                    SELECT job_id
                    FROM audit.agent_jobs
                    WHERE account_id = %s
                      AND conversation_id = %s
                      AND status IN ('queued', 'running')
                    ORDER BY job_id ASC
                    FOR UPDATE
                )
                RETURNING job_id
                """,
                (account_id, conversation_id),
            )
            terminated_rows = await cur.fetchall()
            terminated_jobs = len(terminated_rows)

        # 3. Physically purge audit.pii_vault via nested SAVEPOINT on the same connection.
        purged_pii_rows = await vault.purge_session(conn, thread_id)

        # 4. Physically delete langgraph.* checkpoint rows directly on the same connection.
        await FencedAsyncPostgresSaver.adelete_thread_in_conn(conn, thread_id)

        # 5. Record non-PII closure audit event atomically in the same transaction.
        audit_payload: dict[str, Any] = {
            "delivery_id": delivery_id,
            "account_id": account_id,
            "conversation_id": conversation_id,
            "terminated_jobs": terminated_jobs,
            "expired_proposals": expired_proposals,
            "purged_pii_rows": purged_pii_rows,
        }
        async with conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO audit.audit_events (
                    job_id,
                    trace_id,
                    thread_id,
                    event_type,
                    actor,
                    payload
                )
                VALUES (NULL, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    thread_id,
                    "conversation_resolved_purged",
                    "chatwoot_webhook",
                    Jsonb(audit_payload),
                ),
            )

    return ConversationClosureResult(
        account_id=account_id,
        conversation_id=conversation_id,
        thread_id=thread_id,
        terminated_jobs=terminated_jobs,
        expired_proposals=expired_proposals,
        purged_pii_rows=purged_pii_rows,
    )


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes:
    """Stream request body bytes up to ``max_bytes``, rejecting oversized payloads early."""
    raw_content_length = request.headers.get("content-length")
    if raw_content_length is not None:
        stripped = raw_content_length.strip()
        if stripped.isdigit() and int(stripped) > max_bytes:
            raise _PayloadTooLargeError

    buffer = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        if len(buffer) + len(chunk) > max_bytes:
            raise _PayloadTooLargeError
        buffer.extend(chunk)
    return bytes(buffer)


async def persist_chatwoot_intake(
    conn: psycopg.AsyncConnection[Any],
    vault: PIIVault,
    message: ParsedChatwootMessage,
) -> WebhookIntakeResult:
    """Atomically redact PII, deduplicate by delivery & message identity, and enqueue job."""
    known_names = [message.sender_name] if message.sender_name else None
    trace_id = str(uuid.uuid4())
    event_type = "message_created"

    async with conn.transaction():
        # Bound intake lock waits and SQL execution, then acquire advisory locks in
        # strict canonical hierarchy (msg -> delivery -> pii) to prevent deadlocks.
        async with conn.cursor() as cur:
            await cur.execute("SET LOCAL lock_timeout = '1500ms'")
            await cur.execute("SET LOCAL statement_timeout = '3000ms'")
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"finops:msg:{message.account_id}:{message.message_id}:{event_type}",),
            )
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"finops:delivery:{message.delivery_id}",),
            )
            await cur.execute(
                """
                SELECT job_id
                FROM audit.agent_jobs
                WHERE delivery_id = %s
                   OR (account_id = %s AND message_id = %s AND event_type = %s)
                LIMIT 1
                """,
                (message.delivery_id, message.account_id, message.message_id, event_type),
            )
            if await cur.fetchone() is not None:
                return WebhookIntakeResult(status="duplicate", delivery_id=message.delivery_id)

        try:
            async with conn.transaction():
                redaction = await vault.redact_and_store(
                    conn,
                    message.session_id,
                    message.content,
                    known_names=known_names,
                )

                redacted_payload: dict[str, Any] = {
                    "account_id": message.account_id,
                    "conversation_id": message.conversation_id,
                    "message_id": message.message_id,
                    "inbox_id": message.inbox_id,
                    "content_type": message.content_type,
                    "redacted_content": redaction.redacted_text,
                    "pii_count": redaction.matches_count,
                }

                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.agent_jobs (
                            delivery_id,
                            account_id,
                            conversation_id,
                            message_id,
                            event_type,
                            status,
                            payload_sha256,
                            redacted_payload
                        )
                        VALUES (%s, %s, %s, %s, %s, 'queued', %s, %s)
                        ON CONFLICT DO NOTHING
                        RETURNING job_id
                        """,
                        (
                            message.delivery_id,
                            message.account_id,
                            message.conversation_id,
                            message.message_id,
                            event_type,
                            message.payload_sha256,
                            Jsonb(redacted_payload),
                        ),
                    )
                    inserted = await cur.fetchone()
                    if inserted is None:
                        raise _DuplicateDeliveryRollback

                    job_id = (
                        inserted[0]
                        if isinstance(inserted[0], uuid.UUID)
                        else uuid.UUID(str(inserted[0]))
                    )
                    audit_payload: dict[str, Any] = {
                        "delivery_id": message.delivery_id,
                        "account_id": message.account_id,
                        "conversation_id": message.conversation_id,
                        "message_id": message.message_id,
                        "inbox_id": message.inbox_id,
                        "content_type": message.content_type,
                        "pii_count": redaction.matches_count,
                        "payload_sha256": message.payload_sha256,
                    }
                    await cur.execute(
                        """
                        INSERT INTO audit.audit_events (
                            job_id,
                            trace_id,
                            thread_id,
                            event_type,
                            actor,
                            payload
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            job_id,
                            trace_id,
                            message.session_id,
                            "webhook.message_enqueued",
                            "chatwoot_webhook",
                            Jsonb(audit_payload),
                        ),
                    )
        except _DuplicateDeliveryRollback:
            return WebhookIntakeResult(status="duplicate", delivery_id=message.delivery_id)

    return WebhookIntakeResult(
        status="enqueued",
        delivery_id=message.delivery_id,
        job_id=job_id,
    )


def create_chatwoot_webhook_router(
    *,
    settings: Settings,
    pool_holder: list[AsyncConnectionPool[Any]],
    conninfo: str,
    intake_handler: WebhookIntakeHandler | None = None,
    closure_handler: WebhookClosureHandler | None = None,
    clock: ClockFn | None = None,
) -> APIRouter:
    """Build the ``POST /webhooks/chatwoot`` FastAPI router."""
    router = APIRouter()
    now_fn: ClockFn = clock or time.time

    @asynccontextmanager
    async def _acquire_connection() -> AsyncGenerator[psycopg.AsyncConnection[Any], None]:
        if pool_holder:
            async with pool_holder[0].connection(
                timeout=float(settings.db_connect_timeout_seconds)
            ) as conn:
                yield conn
            return
        async with await psycopg.AsyncConnection.connect(
            conninfo,
            connect_timeout=settings.db_connect_timeout_seconds,
        ) as conn:
            yield conn

    @router.post("/webhooks/chatwoot")
    async def chatwoot_webhook(request: Request) -> JSONResponse:
        # 1. Strict raw body size cap (defends against oversized / chunked payloads).
        try:
            raw_body = await _read_bounded_body(request, settings.webhook_max_body_bytes)
        except _PayloadTooLargeError:
            logger.warning(
                "webhook_outcome=rejected_auth_or_schema reason=payload_too_large max_bytes=%d",
                settings.webhook_max_body_bytes,
            )
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "payload_too_large"},
            )

        # 2. Fail-closed webhook secret verification.
        webhook_secret = resolve_webhook_secret(settings.chatwoot_webhook_secret)
        if webhook_secret is None:
            logger.error(
                "webhook_outcome=rejected_auth_or_schema reason=webhook_secret_not_configured"
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "webhook_secret_not_configured"},
            )

        # 3. Timestamp, replay skew, and raw-byte HMAC-SHA256 verification.
        ts_header = request.headers.get("x-chatwoot-timestamp")
        sig_header = request.headers.get("x-chatwoot-signature")
        if not ts_header or not sig_header:
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=missing_auth_headers")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "missing_signature_or_timestamp"},
            )

        ts_stripped = ts_header.strip()
        if not _UNIX_TIMESTAMP_RE.fullmatch(ts_stripped):
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=invalid_timestamp")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "invalid_timestamp"},
            )

        timestamp = int(ts_stripped)
        if abs(now_fn() - timestamp) > settings.chatwoot_webhook_max_skew_seconds:
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=timestamp_skew")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "timestamp_out_of_range"},
            )

        expected_sig = compute_chatwoot_signature(webhook_secret, timestamp, raw_body)
        if not hmac.compare_digest(sig_header.strip(), expected_sig):
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=signature_mismatch")
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "invalid_signature"},
            )

        # 4. Require and strictly validate delivery ID header before logging/persistence.
        raw_delivery_id = request.headers.get("x-chatwoot-delivery")
        if raw_delivery_id is None or not raw_delivery_id.strip():
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=missing_delivery_id")
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "missing_delivery_id"},
            )
        if _DELIVERY_ID_RE.fullmatch(raw_delivery_id) is None:
            logger.warning("webhook_outcome=rejected_auth_or_schema reason=invalid_delivery_id")
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "invalid_delivery_id"},
            )
        delivery_id = raw_delivery_id

        # 5. Parse UTF-8 JSON object.
        try:
            decoded_body = raw_body.decode("utf-8")
            parsed_json: Any = json.loads(decoded_body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.warning(
                "webhook_outcome=rejected_auth_or_schema reason=invalid_json delivery_id=%s",
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "invalid_json"},
            )

        payload = _as_dict(parsed_json)
        if payload is None:
            logger.warning(
                "webhook_outcome=rejected_auth_or_schema reason=json_not_object delivery_id=%s",
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "invalid_payload_structure"},
            )

        # 6. Handle conversation_status_changed strictly on status == "resolved".
        if payload.get("event") == "conversation_status_changed":
            raw_conv_status = _extract_conversation_status(payload)
            if raw_conv_status is None:
                logger.info(
                    "webhook_outcome=ignored_echo_or_event reason=unsupported_event delivery_id=%s",
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content={"status": "ignored", "reason": "unsupported_event"},
                )
            if not isinstance(raw_conv_status, str) or raw_conv_status != "resolved":
                logger.info(
                    "webhook_outcome=ignored_echo_or_event reason=non_resolved_conversation_status delivery_id=%s",
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_200_OK,
                    content={"status": "ignored", "reason": "non_resolved_conversation_status"},
                )

            closure = parse_conversation_closure(payload, delivery_id=delivery_id)
            if closure is None:
                logger.warning(
                    "webhook_outcome=rejected_auth_or_schema reason=missing_required_fields delivery_id=%s",
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "missing_required_fields"},
                )

            try:
                vault = PIIVault.from_settings(settings)
            except PrivacyConfigError:
                logger.error(
                    "webhook_outcome=rejected_auth_or_schema reason=pii_vault_not_configured delivery_id=%s",
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "pii_vault_not_configured"},
                )

            try:
                if closure_handler is not None:
                    closure_result = await closure_handler(closure, vault)
                elif pool_holder:
                    closure_result = await purge_resolved_conversation(
                        pool_holder[0],
                        vault,
                        account_id=closure.account_id,
                        conversation_id=closure.conversation_id,
                        delivery_id=delivery_id,
                        connect_timeout_seconds=float(settings.db_connect_timeout_seconds),
                    )
                elif conninfo.strip():
                    temp_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                        conninfo=conninfo,
                        min_size=1,
                        max_size=2,
                        open=False,
                        check=AsyncConnectionPool.check_connection,
                        kwargs={
                            "connect_timeout": settings.db_connect_timeout_seconds,
                            "autocommit": True,
                        },
                    )
                    try:
                        await temp_pool.open(
                            wait=True,
                            timeout=float(settings.db_connect_timeout_seconds),
                        )
                        closure_result = await purge_resolved_conversation(
                            temp_pool,
                            vault,
                            account_id=closure.account_id,
                            conversation_id=closure.conversation_id,
                            delivery_id=delivery_id,
                            connect_timeout_seconds=float(settings.db_connect_timeout_seconds),
                        )
                    finally:
                        await temp_pool.close()
                else:
                    logger.error(
                        "webhook_outcome=rejected_auth_or_schema reason=database_not_configured delivery_id=%s",
                        delivery_id,
                    )
                    return JSONResponse(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        content={"detail": "database_unavailable"},
                    )
            except PrivacyError as exc:
                logger.error(
                    "webhook_outcome=rejected_auth_or_schema reason=privacy_error error_type=%s delivery_id=%s",
                    type(exc).__name__,
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "privacy_vault_unavailable"},
                )
            except (psycopg.Error, PoolTimeout, TimeoutError, OSError) as exc:
                logger.error(
                    "webhook_outcome=rejected_auth_or_schema reason=database_error error_type=%s delivery_id=%s",
                    type(exc).__name__,
                    delivery_id,
                )
                return JSONResponse(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    content={"detail": "database_unavailable"},
                )

            logger.info(
                "webhook_outcome=conversation_resolved_purged delivery_id=%s thread_id=%s "
                "terminated_jobs=%d expired_proposals=%d purged_pii_rows=%d",
                delivery_id,
                closure_result.thread_id,
                closure_result.terminated_jobs,
                closure_result.expired_proposals,
                closure_result.purged_pii_rows,
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "cleaned",
                    "delivery_id": delivery_id,
                    "thread_id": closure_result.thread_id,
                    "terminated_jobs": closure_result.terminated_jobs,
                    "expired_proposals": closure_result.expired_proposals,
                    "purged_pii_rows": closure_result.purged_pii_rows,
                },
            )

        # 7. Fail-closed echo & event filter (always 200 OK to prevent Chatwoot retry storms).
        ignore_reason = evaluate_webhook_filter(
            payload,
            agent_service_user_id=settings.agent_service_user_id,
        )
        if ignore_reason is not None:
            logger.info(
                "webhook_outcome=ignored_echo_or_event reason=%s delivery_id=%s",
                ignore_reason,
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "ignored", "reason": ignore_reason},
            )

        # 7. Extract required actionable fields.
        payload_sha256 = hashlib.sha256(raw_body).hexdigest()
        message = parse_actionable_message(
            payload,
            delivery_id=delivery_id,
            payload_sha256=payload_sha256,
        )
        if message is None:
            logger.warning(
                "webhook_outcome=rejected_auth_or_schema reason=missing_required_fields delivery_id=%s",
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={"detail": "missing_required_fields"},
            )

        # 8. Fail-closed PIIVault initialization before touching persistence.
        try:
            vault = PIIVault.from_settings(settings)
        except PrivacyConfigError:
            logger.error(
                "webhook_outcome=rejected_auth_or_schema reason=pii_vault_not_configured delivery_id=%s",
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "pii_vault_not_configured"},
            )

        # 9. Single atomic PostgreSQL intake transaction.
        try:
            if intake_handler is not None:
                result = await intake_handler(message, vault)
            else:
                if not pool_holder and not conninfo.strip():
                    logger.error(
                        "webhook_outcome=rejected_auth_or_schema reason=database_not_configured delivery_id=%s",
                        delivery_id,
                    )
                    return JSONResponse(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        content={"detail": "database_unavailable"},
                    )
                async with _acquire_connection() as conn:
                    result = await persist_chatwoot_intake(conn, vault, message)
        except PrivacyError as exc:
            logger.error(
                "webhook_outcome=rejected_auth_or_schema reason=privacy_error error_type=%s delivery_id=%s",
                type(exc).__name__,
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "privacy_vault_unavailable"},
            )
        except (psycopg.Error, PoolTimeout, TimeoutError, OSError) as exc:
            logger.error(
                "webhook_outcome=rejected_auth_or_schema reason=database_error error_type=%s delivery_id=%s",
                type(exc).__name__,
                delivery_id,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "database_unavailable"},
            )

        if result.status == "duplicate":
            logger.info(
                "webhook_outcome=duplicate_deduped delivery_id=%s conversation_id=%d",
                result.delivery_id,
                message.conversation_id,
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={"status": "duplicate", "delivery_id": result.delivery_id},
            )

        logger.info(
            "webhook_outcome=accepted_enqueued delivery_id=%s job_id=%s conversation_id=%d",
            result.delivery_id,
            str(result.job_id),
            message.conversation_id,
        )
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "enqueued",
                "job_id": str(result.job_id),
                "delivery_id": result.delivery_id,
            },
        )

    return router
