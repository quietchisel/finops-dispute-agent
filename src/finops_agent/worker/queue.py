"""Pure-PostgreSQL job queue with per-conversation serialization and fencing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import secrets
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from finops_agent.privacy import PIIRedactor

logger = logging.getLogger(__name__)

_MAX_CLAIM_RETRIES = 8
_MAX_DEAD_LETTER_SWEEPS = 32
_MAX_ERROR_CHARS = 500
_MAX_LEASE_SECONDS = 86400.0
_MAX_RETRY_DELAY_SECONDS = 86400.0
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_ACTIVE_CONVERSATION_INDEX = "uq_agent_jobs_active_conversation"
_POISON_PILL_ERROR = "lease_expired_max_attempts_exceeded"

JOB_KIND_CHATWOOT_MESSAGE = "chatwoot_message"
JOB_KIND_APPROVAL_RESUME = "approval_resume"
JOB_KIND_APPROVAL_EXPIRE = "approval_expire"
CONTROL_JOB_KINDS = frozenset({JOB_KIND_APPROVAL_RESUME, JOB_KIND_APPROVAL_EXPIRE})
ControlJobKind = Literal["approval_resume", "approval_expire"]

_SELECT_CANDIDATE_SQL = """
WITH candidate AS MATERIALIZED (
    SELECT DISTINCT ON (j.account_id, j.conversation_id)
           j.job_id,
           j.account_id,
           j.conversation_id,
           j.priority,
           j.created_at,
           j.message_id
    FROM audit.agent_jobs j
    WHERE (
        j.status = 'running'
        OR (
            j.status = 'queued'
            AND (
                j.job_kind <> 'chatwoot_message'
                OR NOT EXISTS (
                    SELECT 1
                    FROM audit.hitl_proposals p
                    WHERE p.account_id = j.account_id
                      AND p.conversation_id = j.conversation_id
                      AND p.status = 'pending'
                )
            )
        )
    )
    ORDER BY j.account_id,
             j.conversation_id,
             CASE WHEN j.status = 'running' THEN 0 ELSE 1 END,
             j.priority ASC,
             j.created_at ASC,
             j.message_id ASC NULLS FIRST,
             j.job_id ASC
)
SELECT j.job_id,
       j.account_id,
       j.conversation_id,
       j.status,
       j.attempt_count,
       (j.lease_until IS NOT NULL AND j.lease_until < NOW()) AS lease_expired,
       j.delivery_id
FROM candidate c
JOIN audit.agent_jobs j ON j.job_id = c.job_id
WHERE (
    (
        j.status = 'queued'
        AND j.available_at <= NOW()
        AND (
            j.job_kind <> 'chatwoot_message'
            OR NOT EXISTS (
                SELECT 1
                FROM audit.hitl_proposals p
                WHERE p.account_id = j.account_id
                  AND p.conversation_id = j.conversation_id
                  AND p.status = 'pending'
            )
        )
    )
    OR (
        j.status = 'running'
        AND j.lease_until IS NOT NULL
        AND j.lease_until < NOW()
    )
)
ORDER BY j.priority ASC, j.created_at ASC, j.job_id ASC
FOR UPDATE OF j SKIP LOCKED
LIMIT 1
"""

_DEAD_LETTER_EXPIRED_SQL = """
UPDATE audit.agent_jobs
SET status = 'dead_letter',
    lease_owner = NULL,
    lease_until = NULL,
    last_error = %s,
    fencing_epoch = fencing_epoch + 1,
    updated_at = NOW()
WHERE job_id = %s
  AND status = 'running'
  AND lease_until IS NOT NULL
  AND lease_until < NOW()
  AND attempt_count >= %s
RETURNING fencing_epoch, attempt_count, delivery_id
"""

_CLAIM_UPDATE_SQL = """
UPDATE audit.agent_jobs
SET status = 'running',
    lease_owner = %s,
    lease_until = NOW() + make_interval(secs => %s),
    fencing_epoch = fencing_epoch + 1,
    attempt_count = attempt_count + 1,
    updated_at = NOW()
WHERE job_id = %s
  AND (
      (
          status = 'queued'
          AND available_at <= NOW()
          AND (
              job_kind <> 'chatwoot_message'
              OR NOT EXISTS (
                  SELECT 1
                  FROM audit.hitl_proposals p
                  WHERE p.account_id = audit.agent_jobs.account_id
                    AND p.conversation_id = audit.agent_jobs.conversation_id
                    AND p.status = 'pending'
              )
          )
      )
      OR (
          status = 'running'
          AND lease_until IS NOT NULL
          AND lease_until < NOW()
          AND attempt_count < %s
      )
  )
RETURNING
    job_id,
    delivery_id,
    account_id,
    conversation_id,
    message_id,
    event_type,
    status,
    fencing_epoch,
    lease_owner,
    lease_until,
    attempt_count,
    payload_sha256,
    redacted_payload,
    last_error,
    created_at,
    updated_at,
    job_kind,
    priority,
    available_at
"""


class FencingError(RuntimeError):
    """Raised when a worker loses its lease or attempts a stale-epoch transition."""


class DeferJobError(Exception):
    """Raised by a handler to requeue a job without counting against retry attempts."""

    def __init__(self, delay_seconds: float, reason: str = "deferred") -> None:
        self.delay_seconds = _validate_seconds(
            delay_seconds,
            name="delay_seconds",
            allow_zero=False,
            max_seconds=_MAX_RETRY_DELAY_SECONDS,
        )
        self.reason = reason.strip() or "deferred"
        super().__init__(self.reason)


class _AdvisoryLockContended(Exception):
    """Internal sentinel raised to roll back row locks when a conversation lock is busy."""


@dataclass(frozen=True, slots=True)
class JobRecord:
    """In-memory snapshot of a claimed ``audit.agent_jobs`` row."""

    job_id: uuid.UUID
    delivery_id: str
    account_id: int
    conversation_id: int
    message_id: int | None
    event_type: str
    status: str
    fencing_epoch: int
    lease_owner: str | None
    lease_until: datetime | None
    attempt_count: int
    payload_sha256: str
    redacted_payload: dict[str, Any]
    last_error: str | None
    created_at: datetime
    updated_at: datetime
    job_kind: str = JOB_KIND_CHATWOOT_MESSAGE
    priority: int = 10
    available_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def thread_id(self) -> str:
        """Canonical session/thread identifier for this job."""
        return f"conv:{self.account_id}:{self.conversation_id}"


def _row_to_job_record(row: tuple[Any, ...]) -> JobRecord:
    raw_job_id = row[0]
    job_id = raw_job_id if isinstance(raw_job_id, uuid.UUID) else uuid.UUID(str(raw_job_id))
    raw_payload = row[12]
    redacted_payload: dict[str, Any] = (
        dict(cast(dict[str, Any], raw_payload)) if isinstance(raw_payload, dict) else {}
    )
    return JobRecord(
        job_id=job_id,
        delivery_id=str(row[1]),
        account_id=int(row[2]),
        conversation_id=int(row[3]),
        message_id=int(row[4]) if row[4] is not None else None,
        event_type=str(row[5]),
        status=str(row[6]),
        fencing_epoch=int(row[7]),
        lease_owner=str(row[8]) if row[8] is not None else None,
        lease_until=row[9],
        attempt_count=int(row[10]),
        payload_sha256=str(row[11]),
        redacted_payload=redacted_payload,
        last_error=str(row[13]) if row[13] is not None else None,
        created_at=row[14],
        updated_at=row[15],
        job_kind=str(row[16]),
        priority=int(row[17]),
        available_at=row[18],
    )


def sanitize_error_message(error_message: str, redactor: PIIRedactor) -> str:
    """Redact any accidental PII, collapse control chars, and bound error length."""
    compact = _CONTROL_CHARS_RE.sub(" ", error_message).strip()
    if not compact:
        return "unspecified_worker_error"
    redacted = redactor.redact(compact).redacted_text
    if len(redacted) > _MAX_ERROR_CHARS:
        return redacted[: _MAX_ERROR_CHARS - 3] + "..."
    return redacted


def _validate_seconds(
    value: float,
    *,
    name: str,
    allow_zero: bool,
    max_seconds: float,
) -> float:
    """Validate a finite numeric duration in seconds, rejecting booleans and out-of-range values."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, not bool.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite.")
    if allow_zero:
        if numeric < 0.0:
            raise ValueError(f"{name} must be non-negative.")
    elif numeric <= 0.0:
        raise ValueError(f"{name} must be positive.")
    if numeric > max_seconds:
        raise ValueError(f"{name} must be <= {max_seconds:g} seconds.")
    return numeric


def _redact_payload_value(value: Any, redactor: PIIRedactor) -> Any:
    """Recursively redact string values inside nested mappings/lists without altering primitives."""
    if isinstance(value, str):
        return redactor.redact(value).redacted_text
    if isinstance(value, Mapping):
        mapping = cast(Mapping[Any, Any], value)
        return {str(k): _redact_payload_value(v, redactor) for k, v in mapping.items()}
    if isinstance(value, list):
        items = cast(list[Any], value)
        return [_redact_payload_value(item, redactor) for item in items]
    if isinstance(value, tuple):
        items = cast(tuple[Any, ...], value)
        return [_redact_payload_value(item, redactor) for item in items]
    return value


class PGJobQueue:
    """Async PostgreSQL 16 job queue with strict per-conversation serialization."""

    def __init__(
        self,
        pool: AsyncConnectionPool[Any],
        *,
        default_lease_seconds: float = 90,
        default_max_attempts: int = 3,
        redactor: PIIRedactor | None = None,
    ) -> None:
        validated_lease = _validate_seconds(
            default_lease_seconds,
            name="default_lease_seconds",
            allow_zero=False,
            max_seconds=_MAX_LEASE_SECONDS,
        )
        if isinstance(default_max_attempts, bool) or default_max_attempts < 1:
            raise ValueError("default_max_attempts must be >= 1.")
        self._pool = pool
        self._default_lease_seconds = validated_lease
        self._default_max_attempts = default_max_attempts
        self._redactor = redactor or PIIRedactor()

    async def claim_next_job(
        self,
        worker_id: str,
        lease_seconds: float | None = None,
    ) -> JobRecord | None:
        """Atomically claim the oldest eligible job without overlapping any conversation.

        Uses ``DISTINCT ON (account_id, conversation_id)`` inside a materialized CTE
        paired with ``FOR UPDATE OF j SKIP LOCKED``, a 64-bit transaction-scoped
        conversation advisory lock, poison-pill expired-lease dead-lettering, and
        ``UniqueViolation`` retry handling on ``uq_agent_jobs_active_conversation`` so
        concurrent workers serialize cleanly within each ``(account_id, conversation_id)``
        while executing distinct accounts/conversations in parallel.
        """
        cleaned_worker = worker_id.strip()
        if not cleaned_worker:
            raise ValueError("worker_id must be non-empty.")

        effective_lease = (
            self._default_lease_seconds
            if lease_seconds is None
            else _validate_seconds(
                lease_seconds,
                name="lease_seconds",
                allow_zero=False,
                max_seconds=_MAX_LEASE_SECONDS,
            )
        )

        contention_retries = 0
        dead_letter_sweeps = 0

        while (
            contention_retries < _MAX_CLAIM_RETRIES and dead_letter_sweeps < _MAX_DEAD_LETTER_SWEEPS
        ):
            dead_lettered = False
            sleep_retry = False
            async with self._pool.connection() as conn:
                try:
                    async with conn.transaction(), conn.cursor() as cur:
                        await cur.execute(_SELECT_CANDIDATE_SQL)
                        candidate = await cur.fetchone()
                        if candidate is None:
                            return None

                        candidate_job_id = candidate[0]
                        account_id = int(candidate[1])
                        conversation_id = int(candidate[2])
                        candidate_status = str(candidate[3])
                        candidate_attempts = int(candidate[4])
                        lease_expired = bool(candidate[5])

                        await cur.execute(
                            "SELECT pg_try_advisory_xact_lock(hashtextextended(%s, 0))",
                            (f"finops:conv:{account_id}:{conversation_id}",),
                        )
                        lock_row = await cur.fetchone()
                        if not lock_row or not bool(lock_row[0]):
                            raise _AdvisoryLockContended

                        if (
                            candidate_status == "running"
                            and lease_expired
                            and candidate_attempts >= self._default_max_attempts
                        ):
                            await cur.execute(
                                _DEAD_LETTER_EXPIRED_SQL,
                                (
                                    _POISON_PILL_ERROR,
                                    candidate_job_id,
                                    self._default_max_attempts,
                                ),
                            )
                            dlq_row = await cur.fetchone()
                            if dlq_row is not None:
                                new_epoch = int(dlq_row[0])
                                attempts = int(dlq_row[1])
                                delivery_id = str(dlq_row[2])
                                thread_id = f"conv:{account_id}:{conversation_id}"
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
                                        candidate_job_id,
                                        str(uuid.uuid4()),
                                        thread_id,
                                        "worker.job_dead_lettered",
                                        cleaned_worker,
                                        Jsonb(
                                            {
                                                "delivery_id": delivery_id,
                                                "fencing_epoch": new_epoch,
                                                "attempt_count": attempts,
                                                "new_status": "dead_letter",
                                                "error": _POISON_PILL_ERROR,
                                            }
                                        ),
                                    ),
                                )
                                dead_lettered = True
                            else:
                                contention_retries += 1
                        else:
                            # Re-verify per-account conversation mutual exclusion after lock.
                            await cur.execute(
                                """
                                SELECT 1
                                FROM audit.agent_jobs
                                WHERE account_id = %s
                                  AND conversation_id = %s
                                  AND status = 'running'
                                  AND job_id <> %s
                                LIMIT 1
                                """,
                                (account_id, conversation_id, candidate_job_id),
                            )
                            if await cur.fetchone() is not None:
                                contention_retries += 1
                            else:
                                await cur.execute(
                                    _CLAIM_UPDATE_SQL,
                                    (
                                        cleaned_worker,
                                        effective_lease,
                                        candidate_job_id,
                                        self._default_max_attempts,
                                    ),
                                )
                                claimed = await cur.fetchone()
                                if claimed is not None:
                                    return _row_to_job_record(claimed)
                                contention_retries += 1
                except _AdvisoryLockContended:
                    logger.debug(
                        "Conversation advisory lock contended for worker=%s; retrying",
                        cleaned_worker,
                    )
                    contention_retries += 1
                    sleep_retry = True
                except psycopg.errors.DeadlockDetected:
                    logger.debug(
                        "DeadlockDetected during claim_next_job for worker=%s; retrying",
                        cleaned_worker,
                    )
                    contention_retries += 1
                    sleep_retry = True
                except psycopg.errors.UniqueViolation as exc:
                    if exc.diag.constraint_name == _ACTIVE_CONVERSATION_INDEX:
                        logger.debug(
                            "Concurrent claim collision on %s for worker=%s; retrying",
                            _ACTIVE_CONVERSATION_INDEX,
                            cleaned_worker,
                        )
                        contention_retries += 1
                        continue
                    raise

            if sleep_retry:
                await asyncio.sleep(0.02 + secrets.randbelow(31) / 1000.0)
                continue

            if dead_lettered:
                dead_letter_sweeps += 1

        return None

    async def renew_lease(
        self,
        job_id: uuid.UUID,
        worker_id: str,
        fencing_epoch: int,
        lease_seconds: float | None = None,
    ) -> bool:
        """Extend ``lease_until`` only if ``worker_id`` still holds an unexpired lease."""
        effective_lease = (
            self._default_lease_seconds
            if lease_seconds is None
            else _validate_seconds(
                lease_seconds,
                name="lease_seconds",
                allow_zero=False,
                max_seconds=_MAX_LEASE_SECONDS,
            )
        )

        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE audit.agent_jobs
                SET lease_until = NOW() + make_interval(secs => %s),
                    updated_at = NOW()
                WHERE job_id = %s
                  AND status = 'running'
                  AND lease_owner = %s
                  AND fencing_epoch = %s
                  AND lease_until IS NOT NULL
                  AND lease_until >= NOW()
                """,
                (effective_lease, job_id, worker_id, fencing_epoch),
            )
            return int(cur.rowcount or 0) == 1

    async def complete_job(
        self,
        job_id: uuid.UUID,
        worker_id: str,
        fencing_epoch: int,
    ) -> bool:
        """Mark a job completed and append ``worker.job_completed`` in one transaction."""
        trace_id = str(uuid.uuid4())
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE audit.agent_jobs
                SET status = 'completed',
                    lease_owner = NULL,
                    lease_until = NULL,
                    updated_at = NOW()
                WHERE job_id = %s
                  AND status = 'running'
                  AND lease_owner = %s
                  AND fencing_epoch = %s
                  AND lease_until IS NOT NULL
                  AND lease_until >= NOW()
                RETURNING account_id, conversation_id, delivery_id, attempt_count
                """,
                (job_id, worker_id, fencing_epoch),
            )
            row = await cur.fetchone()
            if row is None:
                return False

            account_id = int(row[0])
            conversation_id = int(row[1])
            delivery_id = str(row[2])
            attempt_count = int(row[3])
            thread_id = f"conv:{account_id}:{conversation_id}"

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
                    thread_id,
                    "worker.job_completed",
                    worker_id,
                    Jsonb(
                        {
                            "delivery_id": delivery_id,
                            "fencing_epoch": fencing_epoch,
                            "attempt_count": attempt_count,
                        }
                    ),
                ),
            )
            return True

    async def requeue_deferred_job(
        self,
        job_id: uuid.UUID,
        worker_id: str,
        fencing_epoch: int,
        *,
        delay_seconds: float,
        reason: str | None = None,
    ) -> bool:
        """Re-queue a deferred job under fencing without incrementing ``attempt_count``."""
        effective_delay = _validate_seconds(
            delay_seconds,
            name="delay_seconds",
            allow_zero=False,
            max_seconds=_MAX_RETRY_DELAY_SECONDS,
        )
        sanitized_reason = (
            sanitize_error_message(reason, self._redactor)
            if reason is not None and reason.strip()
            else "deferred"
        )
        trace_id = str(uuid.uuid4())
        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE audit.agent_jobs
                SET status = 'queued',
                    lease_owner = NULL,
                    lease_until = NULL,
                    available_at = NOW() + make_interval(secs => %s),
                    updated_at = NOW()
                WHERE job_id = %s
                  AND status = 'running'
                  AND lease_owner = %s
                  AND fencing_epoch = %s
                  AND lease_until IS NOT NULL
                  AND lease_until >= NOW()
                RETURNING account_id, conversation_id, delivery_id, attempt_count
                """,
                (effective_delay, job_id, worker_id, fencing_epoch),
            )
            row = await cur.fetchone()
            if row is None:
                return False

            account_id = int(row[0])
            conversation_id = int(row[1])
            delivery_id = str(row[2])
            attempt_count = int(row[3])
            thread_id = f"conv:{account_id}:{conversation_id}"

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
                    thread_id,
                    "worker.job_deferred",
                    worker_id,
                    Jsonb(
                        {
                            "delivery_id": delivery_id,
                            "fencing_epoch": fencing_epoch,
                            "attempt_count": attempt_count,
                            "delay_seconds": effective_delay,
                            "reason": sanitized_reason,
                        }
                    ),
                ),
            )
            return True

    async def enqueue_control_job(
        self,
        *,
        account_id: int,
        conversation_id: int,
        job_kind: ControlJobKind,
        delivery_id: str,
        payload: Mapping[str, Any] | None = None,
        event_type: str | None = None,
        available_at: datetime | None = None,
        conn: psycopg.AsyncConnection[Any] | None = None,
    ) -> uuid.UUID | None:
        """Atomically enqueue a high-priority (``priority=0``) HITL control job.

        Control jobs (``approval_resume`` or ``approval_expire``) always carry
        ``message_id=NULL`` and ``priority=0``. Callers must supply a deterministic
        idempotency key for ``delivery_id`` (for example ``f"{job_kind}:{proposal_id}"``).
        Any PII in ``payload`` string values is redacted before persistence into
        ``audit.agent_jobs.redacted_payload``. When ``conn`` is supplied, an idle
        connection is automatically wrapped in a transaction so both table inserts
        commit atomically; if ``conn`` is already inside an open transaction, the
        caller's transaction is reused without opening a savepoint.
        Returns the created ``job_id`` or ``None`` if ``delivery_id`` already exists.
        """
        if job_kind not in CONTROL_JOB_KINDS:
            raise ValueError(
                f"Invalid control job_kind '{job_kind}': expected one of {sorted(CONTROL_JOB_KINDS)}."
            )
        if isinstance(account_id, bool) or account_id < 0:
            raise ValueError("account_id must be non-negative.")
        if isinstance(conversation_id, bool) or conversation_id < 0:
            raise ValueError("conversation_id must be non-negative.")

        raw_delivery_id: Any = delivery_id
        if not isinstance(raw_delivery_id, str) or not raw_delivery_id.strip():
            raise ValueError("delivery_id must be a non-empty deterministic string.")
        effective_delivery_id = raw_delivery_id.strip()

        if available_at is not None and (
            available_at.tzinfo is None or available_at.utcoffset() is None
        ):
            raise ValueError("available_at must be timezone-aware.")

        effective_event_type = event_type.strip() if event_type is not None else job_kind
        if not effective_event_type:
            raise ValueError("event_type must be non-empty.")

        raw_payload_dict = dict(payload) if payload is not None else {}
        redacted_payload_dict = cast(
            dict[str, Any],
            _redact_payload_value(raw_payload_dict, self._redactor),
        )
        canonical_payload = json.dumps(
            raw_payload_dict,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        payload_sha256 = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
        thread_id = f"conv:{account_id}:{conversation_id}"

        async def _insert(active_conn: psycopg.AsyncConnection[Any]) -> uuid.UUID | None:
            async with active_conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.agent_jobs (
                        delivery_id,
                        account_id,
                        conversation_id,
                        message_id,
                        event_type,
                        job_kind,
                        priority,
                        available_at,
                        status,
                        payload_sha256,
                        redacted_payload
                    )
                    VALUES (%s, %s, %s, NULL, %s, %s, 0, COALESCE(%s, NOW()), 'queued', %s, %s)
                    ON CONFLICT (delivery_id) DO NOTHING
                    RETURNING job_id
                    """,
                    (
                        effective_delivery_id,
                        account_id,
                        conversation_id,
                        effective_event_type,
                        job_kind,
                        available_at,
                        payload_sha256,
                        Jsonb(redacted_payload_dict),
                    ),
                )
                row = await cur.fetchone()
                if row is None:
                    return None
                raw_id = row[0]
                job_id = raw_id if isinstance(raw_id, uuid.UUID) else uuid.UUID(str(raw_id))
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
                        str(uuid.uuid4()),
                        thread_id,
                        "worker.control_job_enqueued",
                        "job_queue",
                        Jsonb(
                            {
                                "delivery_id": effective_delivery_id,
                                "job_kind": job_kind,
                                "priority": 0,
                            }
                        ),
                    ),
                )
                return job_id

        if conn is not None:
            if conn.info.transaction_status == TransactionStatus.IDLE:
                async with conn.transaction():
                    return await _insert(conn)
            return await _insert(conn)

        async with self._pool.connection() as borrowed_conn, borrowed_conn.transaction():
            return await _insert(borrowed_conn)

    async def fail_job(
        self,
        job_id: uuid.UUID,
        worker_id: str,
        fencing_epoch: int,
        error_message: str,
        max_attempts: int | None = None,
        retry_delay_seconds: float = 0.0,
    ) -> bool:
        """Re-queue (optionally with backoff) or dead-letter a failed job under fencing."""
        effective_max = self._default_max_attempts if max_attempts is None else max_attempts
        if isinstance(effective_max, bool) or effective_max < 1:
            raise ValueError("max_attempts must be >= 1.")
        effective_delay = _validate_seconds(
            retry_delay_seconds,
            name="retry_delay_seconds",
            allow_zero=True,
            max_seconds=_MAX_RETRY_DELAY_SECONDS,
        )

        sanitized_error = sanitize_error_message(error_message, self._redactor)
        trace_id = str(uuid.uuid4())

        async with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE audit.agent_jobs
                SET status = CASE WHEN attempt_count < %s THEN 'queued' ELSE 'dead_letter' END,
                    lease_owner = NULL,
                    lease_until = NULL,
                    available_at = CASE
                        WHEN attempt_count < %s AND %s > 0
                        THEN NOW() + make_interval(secs => %s)
                        ELSE NOW()
                    END,
                    last_error = %s,
                    updated_at = NOW()
                WHERE job_id = %s
                  AND status = 'running'
                  AND lease_owner = %s
                  AND fencing_epoch = %s
                RETURNING status, account_id, conversation_id, delivery_id, attempt_count
                """,
                (
                    effective_max,
                    effective_max,
                    effective_delay,
                    effective_delay,
                    sanitized_error,
                    job_id,
                    worker_id,
                    fencing_epoch,
                ),
            )
            row = await cur.fetchone()
            if row is None:
                return False

            new_status = str(row[0])
            account_id = int(row[1])
            conversation_id = int(row[2])
            delivery_id = str(row[3])
            attempt_count = int(row[4])
            thread_id = f"conv:{account_id}:{conversation_id}"
            event_type = (
                "worker.job_failed" if new_status == "queued" else "worker.job_dead_lettered"
            )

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
                    thread_id,
                    event_type,
                    worker_id,
                    Jsonb(
                        {
                            "delivery_id": delivery_id,
                            "fencing_epoch": fencing_epoch,
                            "attempt_count": attempt_count,
                            "new_status": new_status,
                            "error": sanitized_error,
                        }
                    ),
                ),
            )
            return True
