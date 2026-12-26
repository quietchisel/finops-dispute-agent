"""Server-side write governance, HITL proposal consumption, idempotency ledger,
and append-only audit helpers for ``/internal/mcp/write`` (ADR-0002 / ADR-0003).

All queries in this module run exclusively on ``agent_app`` connections against
``audit.*`` tables and never touch ``mock_core.*``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb
from pydantic import SecretStr

from finops_agent.config import Settings
from finops_agent.mcp.context import FinOpsContext, resolve_hmac_secret
from finops_agent.mcp.core_banking import PG_BIGINT_MAX, PG_BIGINT_SAFE_MIN
from finops_agent.mcp.redaction import redact_mcp_payload

RiskLevel = Literal["L1", "L2", "L3"]
HITLRiskLevel = Literal["L2", "L3"]
IdempotencyStatus = Literal["in_progress", "succeeded", "failed"]
IdempotencyFinalStatus = Literal["succeeded", "failed"]

_RISK_RANK: dict[str, int] = {"L1": 1, "L2": 2, "L3": 3}


@asynccontextmanager
async def _ensure_transaction(
    agent_conn: psycopg.AsyncConnection[Any],
) -> AsyncGenerator[None, None]:
    """Run inside the caller's active transaction or open a top-level one if idle."""
    if agent_conn.info.transaction_status == TransactionStatus.IDLE:
        async with agent_conn.transaction():
            yield
    else:
        yield


class MCPGovernanceError(RuntimeError):
    """Base machine-readable governance error raised by server-side write gates."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        error_code: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.details: dict[str, Any] = dict(details) if details is not None else {}


class GovernanceConfigError(MCPGovernanceError):
    """Raised when required governance cryptographic configuration is missing."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="GOVERNANCE_CONFIG_ERROR",
        )


class EmergencyStopError(MCPGovernanceError):
    """Raised when the hot or environment emergency stop is engaged."""

    def __init__(self, message: str = "Emergency stop is active; writes are halted.") -> None:
        super().__init__(
            message,
            status_code=503,
            error_code="EMERGENCY_STOP",
        )


class FencingEpochExpiredError(MCPGovernanceError):
    """Raised when the caller's ``(job_id, fencing_epoch)`` lease is no longer active."""

    def __init__(
        self,
        message: str = "Active job lease or fencing_epoch verification failed.",
    ) -> None:
        super().__init__(
            message,
            status_code=403,
            error_code="FENCING_EPOCH_EXPIRED",
        )


class IdempotencyConflictError(MCPGovernanceError):
    """Raised when an idempotency key is reused with mismatched payload or non-replayable state."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=409,
            error_code="IDEMPOTENCY_CONFLICT",
            details=details,
        )


class HITLApprovalRequiredError(MCPGovernanceError):
    """Raised when an L2/L3 write lacks a valid approved proposal or operator quorum."""

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=403,
            error_code="HITL_APPROVAL_REQUIRED",
            details=details,
        )


@dataclass(frozen=True, slots=True)
class RiskClassification:
    """Deterministic L1-L3 risk classification result for a dispute adjustment."""

    risk_level: RiskLevel
    required_approvals: int
    reasons: tuple[str, ...]
    rolling_window_count: int
    rolling_window_amount_cents: int
    effective_policy_denials: int = 0


@dataclass(frozen=True, slots=True)
class IdempotencyLookupResult:
    """Row-locked snapshot of an existing ``audit.mcp_idempotency_ledger`` entry."""

    found: bool
    status: IdempotencyStatus | None = None
    tool_name: str | None = None
    request_hash: str | None = None
    response_json: dict[str, Any] | None = None
    core_account_id: str | None = None
    amount_cents: int | None = None
    proposal_id: uuid.UUID | None = None


@dataclass(frozen=True, slots=True)
class IdempotencyClaimResult:
    """Outcome of atomically claiming an ``audit.mcp_idempotency_ledger`` entry."""

    replayed: bool
    cached_response: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ConsumedProposal:
    """Summary of an ``audit.hitl_proposals`` row atomically transitioned to ``executed``."""

    proposal_id: uuid.UUID
    risk_level: HITLRiskLevel
    approved_operators: int
    executed_at: datetime


def compute_request_hash(tool_name: str, payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hex digest over ``(tool_name, canonical payload)``."""
    canonical = json.dumps(
        {"payload": dict(payload), "tool_name": tool_name},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def compute_proposal_hash(
    *,
    secret: SecretStr | str | None,
    account_id: int,
    conversation_id: int,
    core_account_id: str,
    tool_name: str,
    amount_cents: int,
    expected_ledger_version: int,
    merchant_name: str = "",
    current_status: str = "",
    target_status: str = "",
) -> str:
    """Compute canonical signed HMAC-SHA256 binding tenant, conversation, and write payload."""
    resolved_secret = resolve_hmac_secret(secret)
    if resolved_secret is None:
        raise GovernanceConfigError(
            "PROPOSAL_HMAC_SECRET is unset or configured with a placeholder value."
        )

    canonical_payload = {
        "account_id": account_id,
        "amount_cents": amount_cents,
        "conversation_id": conversation_id,
        "core_account_id": core_account_id,
        "current_status": current_status,
        "expected_ledger_version": expected_ledger_version,
        "merchant_name": merchant_name,
        "target_status": target_status,
        "tool_name": tool_name,
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hmac.new(
        resolved_secret.encode("utf-8"),
        encoded,
        hashlib.sha256,
    ).hexdigest()


async def acquire_write_advisory_lock(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    lock_key: str,
) -> None:
    """Acquire a transaction-scoped PG16 advisory lock serializing concurrent writers."""
    if not lock_key.strip():
        raise ValueError("lock_key must not be empty.")
    async with agent_conn.cursor() as cur:
        await cur.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (lock_key,),
        )


async def is_emergency_stop_active(
    agent_conn: psycopg.AsyncConnection[Any],
    settings: Settings,
) -> bool:
    """Return ``True`` if emergency stop is enabled in env OR ``audit.system_controls``."""
    if settings.finops_agent_emergency_stop:
        return True

    async with agent_conn.cursor() as cur:
        await cur.execute(
            """
            SELECT value_bool
            FROM audit.system_controls
            WHERE key = 'emergency_stop'
            """
        )
        row = await cur.fetchone()
    return bool(row[0]) if row is not None else False


async def verify_active_job_lease(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    ctx: FinOpsContext,
) -> bool:
    """Verify ``(job_id, account_id, conversation_id, fencing_epoch)`` holds an active lease."""
    async with agent_conn.cursor() as cur:
        await cur.execute(
            """
            SELECT 1
            FROM audit.agent_jobs
            WHERE job_id = %s
              AND account_id = %s
              AND conversation_id = %s
              AND status = 'running'
              AND fencing_epoch = %s
              AND lease_until IS NOT NULL
              AND lease_until >= NOW()
            LIMIT 1
            """,
            (ctx.job_id, ctx.account_id, ctx.conversation_id, ctx.fencing_epoch),
        )
        row = await cur.fetchone()
    return row is not None


async def classify_adjustment_risk(
    agent_conn: psycopg.AsyncConnection[Any],
    settings: Settings,
    *,
    account_id: int,
    conversation_id: int,
    core_account_id: str,
    amount_cents: int,
    is_policy_exception: bool = False,
    single_compliance_warning: bool = False,
    consecutive_policy_denials: int = 0,
    split_tx_flag: bool = False,
) -> RiskClassification:
    """Deterministically classify a dispute adjustment into L1, L2, or L3 (ADR-0003)."""
    if (
        isinstance(amount_cents, bool)
        or amount_cents == 0
        or amount_cents < PG_BIGINT_SAFE_MIN
        or amount_cents > PG_BIGINT_MAX
    ):
        raise ValueError("amount_cents must be a non-zero signed 64-bit integer within safe range.")

    abs_amount = abs(amount_cents)
    window_hours = settings.hitl_split_window_hours
    thread_id = f"conv:{account_id}:{conversation_id}"

    async with agent_conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                COUNT(*)::bigint AS executed_count,
                COALESCE(SUM(ABS(amount_cents))::numeric, 0) AS executed_sum
            FROM audit.mcp_idempotency_ledger
            WHERE account_id = %s
              AND tool_name = 'issue_dispute_adjustment'
              AND core_account_id = %s
              AND status IN ('in_progress', 'succeeded')
              AND created_at >= NOW() - make_interval(hours => %s)
            """,
            (account_id, core_account_id, window_hours),
        )
        row = await cur.fetchone()

        await cur.execute(
            """
            SELECT COUNT(*)::bigint
            FROM audit.audit_events
            WHERE thread_id = %s
              AND event_type = 'mcp.write_denied'
              AND created_at >= NOW() - make_interval(hours => %s)
            """,
            (thread_id, window_hours),
        )
        denial_row = await cur.fetchone()

    rolling_count = int(row[0]) if row is not None and row[0] is not None else 0
    rolling_sum = int(row[1]) if row is not None and row[1] is not None else 0
    server_denial_count = (
        int(denial_row[0]) if denial_row is not None and denial_row[0] is not None else 0
    )
    effective_denials = max(consecutive_policy_denials, server_denial_count)

    l3_reasons: list[str] = []
    if abs_amount > settings.hitl_l2_max_amount_cents:
        l3_reasons.append("amount_exceeds_l2_max")
    if split_tx_flag:
        l3_reasons.append("split_tx_flag")
    if rolling_sum + abs_amount > settings.hitl_l2_max_amount_cents:
        l3_reasons.append("rolling_window_amount_exceeds_l2_max")
    if effective_denials >= 3:
        l3_reasons.append("consecutive_policy_denials_circuit")

    if l3_reasons:
        return RiskClassification(
            risk_level="L3",
            required_approvals=2,
            reasons=tuple(l3_reasons),
            rolling_window_count=rolling_count,
            rolling_window_amount_cents=rolling_sum,
            effective_policy_denials=effective_denials,
        )

    l2_reasons: list[str] = []
    if abs_amount > settings.hitl_l1_max_amount_cents:
        l2_reasons.append("amount_exceeds_l1_max")
    if rolling_count >= settings.hitl_daily_frequency_limit:
        l2_reasons.append("daily_frequency_limit_reached")
    if is_policy_exception:
        l2_reasons.append("policy_exception")
    if single_compliance_warning:
        l2_reasons.append("single_compliance_warning")

    if l2_reasons:
        return RiskClassification(
            risk_level="L2",
            required_approvals=1,
            reasons=tuple(l2_reasons),
            rolling_window_count=rolling_count,
            rolling_window_amount_cents=rolling_sum,
            effective_policy_denials=effective_denials,
        )

    return RiskClassification(
        risk_level="L1",
        required_approvals=0,
        reasons=(),
        rolling_window_count=rolling_count,
        rolling_window_amount_cents=rolling_sum,
        effective_policy_denials=effective_denials,
    )


async def lookup_idempotency_entry(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    account_id: int,
    idempotency_key: str,
) -> IdempotencyLookupResult:
    """Lookup and row-lock an existing ``audit.mcp_idempotency_ledger`` entry ``FOR UPDATE``."""
    async with agent_conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                tool_name,
                request_hash,
                status,
                response_json,
                core_account_id,
                amount_cents,
                proposal_id
            FROM audit.mcp_idempotency_ledger
            WHERE account_id = %s
              AND idempotency_key = %s
            FOR UPDATE
            """,
            (account_id, idempotency_key),
        )
        row = await cur.fetchone()

    if row is None:
        return IdempotencyLookupResult(found=False)

    raw_response = row[3]
    response_dict: dict[str, Any] | None = (
        dict(cast(dict[str, Any], raw_response)) if isinstance(raw_response, dict) else None
    )
    raw_prop = row[6]
    parsed_prop = (
        raw_prop
        if isinstance(raw_prop, uuid.UUID)
        else (uuid.UUID(str(raw_prop)) if raw_prop is not None else None)
    )
    return IdempotencyLookupResult(
        found=True,
        tool_name=str(row[0]),
        request_hash=str(row[1]),
        status=cast(IdempotencyStatus, str(row[2])),
        response_json=response_dict,
        core_account_id=None if row[4] is None else str(row[4]),
        amount_cents=None if row[5] is None else int(row[5]),
        proposal_id=parsed_prop,
    )


async def claim_idempotency_entry(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    account_id: int,
    idempotency_key: str,
    tool_name: str,
    request_hash: str,
    job_id: uuid.UUID,
    fencing_epoch: int,
    proposal_id: uuid.UUID | None = None,
    core_account_id: str | None = None,
    amount_cents: int | None = None,
) -> IdempotencyClaimResult:
    """Atomically claim an ``audit.mcp_idempotency_ledger`` entry with typed rolling-window columns."""
    async with _ensure_transaction(agent_conn), agent_conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO audit.mcp_idempotency_ledger (
                account_id,
                idempotency_key,
                tool_name,
                request_hash,
                status,
                core_account_id,
                amount_cents,
                job_id,
                fencing_epoch,
                proposal_id
            )
            VALUES (%s, %s, %s, %s, 'in_progress', %s, %s, %s, %s, %s)
            ON CONFLICT (account_id, idempotency_key) DO NOTHING
            RETURNING idempotency_key
            """,
            (
                account_id,
                idempotency_key,
                tool_name,
                request_hash,
                core_account_id,
                amount_cents,
                job_id,
                fencing_epoch,
                proposal_id,
            ),
        )
        inserted = await cur.fetchone()
        if inserted is not None:
            return IdempotencyClaimResult(replayed=False, cached_response=None)

        await cur.execute(
            """
            SELECT tool_name, request_hash, status, response_json
            FROM audit.mcp_idempotency_ledger
            WHERE account_id = %s
              AND idempotency_key = %s
            FOR UPDATE
            """,
            (account_id, idempotency_key),
        )
        existing = await cur.fetchone()

    if existing is None:
        raise IdempotencyConflictError(
            "Idempotency key state could not be verified.",
            details={"reason": "lookup_missing"},
        )

    existing_tool_name = str(existing[0])
    existing_request_hash = str(existing[1])
    existing_status = str(existing[2])
    existing_response = existing[3]

    if existing_tool_name != tool_name or not hmac.compare_digest(
        existing_request_hash,
        request_hash,
    ):
        raise IdempotencyConflictError(
            "Idempotency key was previously used with a different request payload.",
            details={"reason": "payload_mismatch"},
        )

    if existing_status == "succeeded":
        cached: dict[str, Any] = (
            dict(cast(dict[str, Any], existing_response))
            if isinstance(existing_response, dict)
            else {}
        )
        return IdempotencyClaimResult(replayed=True, cached_response=cached)

    raise IdempotencyConflictError(
        f"Idempotency key is in non-replayable status {existing_status!r}.",
        details={"reason": f"status_{existing_status}"},
    )


async def finalize_idempotency_entry(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    account_id: int,
    idempotency_key: str,
    status: IdempotencyFinalStatus,
    response_json: Mapping[str, Any],
) -> None:
    """Finalize an ``audit.mcp_idempotency_ledger`` entry as ``succeeded`` or ``failed``."""
    async with _ensure_transaction(agent_conn), agent_conn.cursor() as cur:
        await cur.execute(
            """
            UPDATE audit.mcp_idempotency_ledger
            SET status = %s,
                response_json = %s,
                updated_at = NOW()
            WHERE account_id = %s
              AND idempotency_key = %s
            """,
            (
                status,
                Jsonb(dict(response_json)),
                account_id,
                idempotency_key,
            ),
        )


async def verify_and_consume_hitl_proposal(
    agent_conn: psycopg.AsyncConnection[Any],
    settings: Settings,
    *,
    ctx: FinOpsContext,
    proposal_id: uuid.UUID | None,
    proposal_hash: str | None,
    core_account_id: str,
    tool_name: str,
    amount_cents: int,
    expected_ledger_version: int,
    required_risk_level: HITLRiskLevel,
    merchant_name: str = "",
    current_status: str = "",
    target_status: str = "",
) -> ConsumedProposal:
    """Verify operator quorum and atomically consume an approved HITL proposal before write."""
    required_min_approvals = 2 if required_risk_level == "L3" else 1
    if proposal_id is None or proposal_hash is None or not proposal_hash.strip():
        raise HITLApprovalRequiredError(
            f"{required_risk_level} operation requires an approved HITL proposal_id and proposal_hash.",
            details={
                "reason": "missing_proposal",
                "required_risk_level": required_risk_level,
                "required_approvals": required_min_approvals,
            },
        )

    expected_hash = compute_proposal_hash(
        secret=settings.proposal_hmac_secret,
        account_id=ctx.account_id,
        conversation_id=ctx.conversation_id,
        core_account_id=core_account_id,
        tool_name=tool_name,
        amount_cents=amount_cents,
        expected_ledger_version=expected_ledger_version,
        merchant_name=merchant_name,
        current_status=current_status,
        target_status=target_status,
    )
    cleaned_hash = proposal_hash.strip()
    if not hmac.compare_digest(cleaned_hash, expected_hash):
        raise HITLApprovalRequiredError(
            "Provided proposal_hash does not match the canonical request parameters.",
            details={
                "reason": "proposal_hash_mismatch",
                "required_risk_level": required_risk_level,
            },
        )

    async with _ensure_transaction(agent_conn), agent_conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                proposal_id,
                account_id,
                conversation_id,
                core_account_id,
                tool_name,
                risk_level,
                required_approvals,
                amount_cents,
                proposal_hash,
                status,
                (expires_at > NOW()) AS not_expired
            FROM audit.hitl_proposals
            WHERE proposal_id = %s
            FOR UPDATE
            """,
            (proposal_id,),
        )
        row = await cur.fetchone()
        if row is None:
            raise HITLApprovalRequiredError(
                "HITL proposal was not found.",
                details={"reason": "proposal_not_found"},
            )

        row_account_id = int(row[1])
        row_conversation_id = int(row[2])
        row_core_account_id = str(row[3])
        row_tool_name = str(row[4])
        row_risk_level = str(row[5])
        row_required_approvals = int(row[6])
        row_amount_cents = int(row[7])
        row_proposal_hash = str(row[8])
        row_status = str(row[9])
        not_expired = bool(row[10])

        if row_status != "approved":
            raise HITLApprovalRequiredError(
                f"HITL proposal is not in approved status (observed {row_status!r}).",
                details={"reason": f"proposal_status_{row_status}"},
            )
        if not not_expired:
            raise HITLApprovalRequiredError(
                "HITL proposal has expired.",
                details={"reason": "proposal_expired"},
            )

        if (
            row_account_id != ctx.account_id
            or row_conversation_id != ctx.conversation_id
            or row_core_account_id != core_account_id
            or row_tool_name != tool_name
            or row_amount_cents != amount_cents
            or not hmac.compare_digest(row_proposal_hash, expected_hash)
        ):
            raise HITLApprovalRequiredError(
                "HITL proposal scope or hash does not match the current request.",
                details={"reason": "proposal_scope_mismatch"},
            )

        if _RISK_RANK.get(row_risk_level, 0) < _RISK_RANK[required_risk_level]:
            raise HITLApprovalRequiredError(
                f"HITL proposal tier {row_risk_level} is insufficient for {required_risk_level}.",
                details={
                    "reason": "insufficient_risk_tier",
                    "proposal_risk_level": row_risk_level,
                    "required_risk_level": required_risk_level,
                },
            )

        effective_required_approvals = max(required_min_approvals, row_required_approvals)

        await cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE decision = 'rejected')::bigint AS rejected_count,
                COUNT(DISTINCT operator_id) FILTER (WHERE decision = 'approved')::bigint AS approved_count
            FROM audit.hitl_approvals
            WHERE proposal_id = %s
            """,
            (proposal_id,),
        )
        quorum_row = await cur.fetchone()
        rejected_count = int(quorum_row[0]) if quorum_row is not None else 0
        approved_count = int(quorum_row[1]) if quorum_row is not None else 0

        if rejected_count > 0:
            raise HITLApprovalRequiredError(
                "HITL proposal has a recorded operator rejection.",
                details={"reason": "proposal_rejected"},
            )
        if approved_count < effective_required_approvals:
            raise HITLApprovalRequiredError(
                "HITL proposal has not met distinct operator approval quorum.",
                details={
                    "reason": "insufficient_approvals",
                    "approved_operators": approved_count,
                    "required_approvals": effective_required_approvals,
                },
            )

        await cur.execute(
            """
            UPDATE audit.hitl_proposals
            SET status = 'executed',
                executed_at = NOW(),
                updated_at = NOW()
            WHERE proposal_id = %s
              AND status = 'approved'
              AND expires_at > NOW()
            RETURNING proposal_id, risk_level, executed_at
            """,
            (proposal_id,),
        )
        consumed_row = await cur.fetchone()
        if consumed_row is None:
            raise HITLApprovalRequiredError(
                "HITL proposal could not be atomically consumed.",
                details={"reason": "proposal_consume_failed"},
            )

    raw_consumed_id = consumed_row[0]
    consumed_uuid = (
        raw_consumed_id
        if isinstance(raw_consumed_id, uuid.UUID)
        else uuid.UUID(str(raw_consumed_id))
    )
    consumed_risk = cast(HITLRiskLevel, str(consumed_row[1]))
    return ConsumedProposal(
        proposal_id=consumed_uuid,
        risk_level=consumed_risk,
        approved_operators=approved_count,
        executed_at=consumed_row[2],
    )


async def record_mcp_audit_event(
    agent_conn: psycopg.AsyncConnection[Any],
    *,
    event_type: str,
    ctx: FinOpsContext,
    tool_name: str,
    payload: Mapping[str, Any],
) -> None:
    """Append a scrubbed MCP governance event to ``audit.audit_events``."""
    enriched: dict[str, Any] = {
        "account_id": ctx.account_id,
        "conversation_id": ctx.conversation_id,
        "fencing_epoch": ctx.fencing_epoch,
        "job_id": str(ctx.job_id),
        "tool_name": tool_name,
        **dict(payload),
    }
    scrubbed = redact_mcp_payload(enriched)
    trace_id = str(uuid.uuid4())

    async with _ensure_transaction(agent_conn), agent_conn.cursor() as cur:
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
            VALUES (
                (SELECT job_id FROM audit.agent_jobs WHERE job_id = %s),
                %s,
                %s,
                %s,
                %s,
                %s
            )
            """,
            (
                ctx.job_id,
                trace_id,
                ctx.thread_id,
                event_type,
                ctx.operator_role,
                Jsonb(scrubbed),
            ),
        )
