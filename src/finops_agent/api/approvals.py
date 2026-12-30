"""Internal HITL approval REST API and transactional decision service (ADR-0003).

Exposes internal-only operator endpoints under ``/internal/hitl/*`` protected by
HMAC-verified ``X-FinOps-Context`` authentication, forwarded-proxy rejection,
and strict Host/Origin validation matching ``/internal/mcp/*``.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Annotated, Any, Final, Literal, cast

import psycopg
from fastapi import APIRouter, FastAPI, Query, Request, status
from fastapi.responses import JSONResponse
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import JSONResponse as StarletteJSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from finops_agent.mcp.context import (
    FinOpsContext,
    OperatorRole,
    require_verified_finops_context,
)
from finops_agent.privacy.redactor import PIIRedactor
from finops_agent.worker.queue import JOB_KIND_APPROVAL_RESUME, PGJobQueue

logger = logging.getLogger(__name__)

OPERATOR_ID_HEADER_NAME: Final[str] = "X-FinOps-Operator-Id"
_OPERATOR_ID_HEADER_BYTES: Final[bytes] = b"x-finops-operator-id"
_HOST_HEADER_BYTES: Final[bytes] = b"host"
_ORIGIN_HEADER_BYTES: Final[bytes] = b"origin"
_OPERATOR_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")
_PORT_RE: Final[re.Pattern[str]] = re.compile(r"^\d{1,5}$")

_LIST_ALLOWED_ROLES: Final[frozenset[OperatorRole]] = frozenset(
    {"l2_operator", "l3_supervisor", "system_admin"}
)
_L2_DECISION_ROLES: Final[frozenset[OperatorRole]] = frozenset({"l2_operator", "l3_supervisor"})
_L3_DECISION_ROLES: Final[frozenset[OperatorRole]] = frozenset({"l3_supervisor"})

ProposalStatus = Literal["pending", "approved", "rejected", "expired", "executed"]
ProposalRiskLevel = Literal["L2", "L3"]
ApprovalDecisionType = Literal["approved", "rejected"]
PoolProvider = Callable[[], AsyncConnectionPool[Any] | None]


class ApprovalServiceError(RuntimeError):
    """Machine-readable error raised by HITL approval service operations."""

    def __init__(self, message: str, *, status_code: int, error_code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class ProposalDecisionRequest(BaseModel):
    """Strict operator decision payload for ``POST /internal/hitl/proposals/{id}/decisions``."""

    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecisionType
    reason: str | None = Field(default=None, max_length=1000)


class ProposalSummary(BaseModel):
    """Non-PII metadata snapshot of an ``audit.hitl_proposals`` row with approval counts."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: uuid.UUID
    account_id: int
    conversation_id: int
    core_account_id: str
    tool_name: str
    risk_level: ProposalRiskLevel
    required_approvals: int
    approved_count: int
    rejected_count: int
    amount_cents: int
    status: ProposalStatus
    expires_at: datetime
    executed_at: datetime | None
    created_at: datetime
    updated_at: datetime


class ProposalListResponse(BaseModel):
    """Tenant-scoped list of HITL proposals."""

    model_config = ConfigDict(extra="forbid")

    proposals: list[ProposalSummary]


class ProposalDecisionResponse(BaseModel):
    """Outcome of recording an operator's approval or rejection decision."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: uuid.UUID
    account_id: int
    conversation_id: int
    risk_level: ProposalRiskLevel
    decision: ApprovalDecisionType
    proposal_status: ProposalStatus
    approved_count: int
    required_approvals: int
    resume_job_id: uuid.UUID | None


def is_allowed_internal_host(host: str, allowed_hosts: Sequence[str]) -> bool:
    """Validate an HTTP ``Host`` header value against exact or ``:*`` wildcard patterns."""
    cleaned = host.strip().lower()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return False

    for raw_pattern in allowed_hosts:
        pattern = raw_pattern.strip().lower()
        if not pattern:
            continue
        if pattern.endswith(":*"):
            prefix = pattern[:-1]
            if not cleaned.startswith(prefix):
                continue
            port_part = cleaned[len(prefix) :]
            if _PORT_RE.fullmatch(port_part) and 1 <= int(port_part) <= 65535:
                return True
        elif cleaned == pattern:
            return True
    return False


class InternalHostSecurityMiddleware:
    """ASGI guard enforcing allowed ``Host`` headers, zero ``Origin``, and single operator header."""

    def __init__(self, app: ASGIApp, *, allowed_hosts: Sequence[str]) -> None:
        self._app = app
        self._allowed_hosts = tuple(allowed_hosts)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        host_values: list[bytes] = []
        origin_present = False
        operator_values: list[bytes] = []

        for raw_name, raw_value in scope.get("headers", ()):
            lowered = raw_name.lower()
            if lowered == _HOST_HEADER_BYTES:
                host_values.append(raw_value)
            elif lowered == _ORIGIN_HEADER_BYTES:
                origin_present = True
            elif lowered == _OPERATOR_ID_HEADER_BYTES:
                operator_values.append(raw_value)

        if len(host_values) != 1:
            response = StarletteJSONResponse(
                status_code=421,
                content={
                    "error_code": "INVALID_HOST_HEADER",
                    "detail": "Missing or duplicate Host header on internal HITL route.",
                },
            )
            await response(scope, receive, send)
            return

        host_str = host_values[0].decode("latin-1")
        if not is_allowed_internal_host(host_str, self._allowed_hosts):
            response = StarletteJSONResponse(
                status_code=421,
                content={
                    "error_code": "INVALID_HOST_HEADER",
                    "detail": "Disallowed Host header on internal HITL route.",
                },
            )
            await response(scope, receive, send)
            return

        if origin_present:
            response = StarletteJSONResponse(
                status_code=403,
                content={
                    "error_code": "ORIGIN_FORBIDDEN",
                    "detail": "Browser Origin headers are forbidden on internal HITL routes.",
                },
            )
            await response(scope, receive, send)
            return

        if len(operator_values) > 1:
            response = StarletteJSONResponse(
                status_code=403,
                content={
                    "error_code": "DUPLICATE_OPERATOR_HEADER",
                    "detail": "Duplicate X-FinOps-Operator-Id headers are forbidden.",
                },
            )
            await response(scope, receive, send)
            return

        await self._app(scope, receive, send)


def validate_operator_id(raw_operator_id: str | None) -> str:
    """Validate and lowercase-normalize an operator identifier."""
    if raw_operator_id is None or not raw_operator_id.strip():
        raise ApprovalServiceError(
            "Missing required X-FinOps-Operator-Id header.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="MISSING_OPERATOR_ID",
        )
    cleaned = raw_operator_id.strip().lower()
    if _OPERATOR_ID_RE.fullmatch(cleaned) is None:
        raise ApprovalServiceError(
            "Malformed X-FinOps-Operator-Id header.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_OPERATOR_ID",
        )
    return cleaned


def _check_decision_role(operator_role: OperatorRole, risk_level: ProposalRiskLevel) -> None:
    """Enforce deterministic L2/L3 role separation for operator decisions."""
    if risk_level == "L2" and operator_role in _L2_DECISION_ROLES:
        return
    if risk_level == "L3" and operator_role in _L3_DECISION_ROLES:
        return
    raise ApprovalServiceError(
        f"Role {operator_role!r} is not authorized to decide {risk_level} proposals.",
        status_code=status.HTTP_403_FORBIDDEN,
        error_code="INSUFFICIENT_OPERATOR_ROLE",
    )


async def list_proposals(
    pool: AsyncConnectionPool[Any],
    *,
    ctx: FinOpsContext,
    proposal_status: ProposalStatus | None = "pending",
    limit: int = 50,
) -> list[ProposalSummary]:
    """List tenant-scoped HITL proposals and current approval counts under ``agent_app``."""
    if ctx.operator_role not in _LIST_ALLOWED_ROLES:
        raise ApprovalServiceError(
            f"Role {ctx.operator_role!r} is not authorized to list HITL proposals.",
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="INSUFFICIENT_OPERATOR_ROLE",
        )
    if isinstance(limit, bool) or limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100.")

    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                p.proposal_id,
                p.account_id,
                p.conversation_id,
                p.core_account_id,
                p.tool_name,
                p.risk_level,
                p.required_approvals,
                p.amount_cents,
                p.status,
                p.expires_at,
                p.executed_at,
                p.created_at,
                p.updated_at,
                COALESCE(
                    COUNT(DISTINCT a.operator_id) FILTER (WHERE a.decision = 'approved'),
                    0
                )::bigint AS approved_count,
                COALESCE(
                    COUNT(DISTINCT a.operator_id) FILTER (WHERE a.decision = 'rejected'),
                    0
                )::bigint AS rejected_count
            FROM audit.hitl_proposals p
            LEFT JOIN audit.hitl_approvals a ON a.proposal_id = p.proposal_id
            WHERE p.account_id = %s
              AND (%s::text IS NULL OR p.status = %s)
            GROUP BY p.proposal_id
            ORDER BY p.created_at DESC, p.proposal_id ASC
            LIMIT %s
            """,
            (ctx.account_id, proposal_status, proposal_status, limit),
        )
        rows = await cur.fetchall()

    results: list[ProposalSummary] = []
    for row in rows:
        raw_pid = row[0]
        pid = raw_pid if isinstance(raw_pid, uuid.UUID) else uuid.UUID(str(raw_pid))
        results.append(
            ProposalSummary(
                proposal_id=pid,
                account_id=int(row[1]),
                conversation_id=int(row[2]),
                core_account_id=str(row[3]),
                tool_name=str(row[4]),
                risk_level=cast(ProposalRiskLevel, str(row[5])),
                required_approvals=int(row[6]),
                amount_cents=int(row[7]),
                status=cast(ProposalStatus, str(row[8])),
                expires_at=cast(datetime, row[9]),
                executed_at=cast(datetime | None, row[10]),
                created_at=cast(datetime, row[11]),
                updated_at=cast(datetime, row[12]),
                approved_count=int(row[13]),
                rejected_count=int(row[14]),
            )
        )
    return results


async def record_proposal_decision(
    pool: AsyncConnectionPool[Any],
    queue: PGJobQueue,
    *,
    ctx: FinOpsContext,
    proposal_id: uuid.UUID,
    operator_id: str,
    decision: ApprovalDecisionType,
    reason: str | None = None,
    now: datetime | None = None,
    redactor: PIIRedactor | None = None,
) -> ProposalDecisionResponse:
    """Atomically record an operator decision, enforce four-eyes quorum, and enqueue resume."""
    if ctx.operator_role not in _L2_DECISION_ROLES:
        raise ApprovalServiceError(
            f"Role {ctx.operator_role!r} is not authorized to submit HITL decisions.",
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="INSUFFICIENT_OPERATOR_ROLE",
        )
    cleaned_operator_id = validate_operator_id(operator_id)
    if ctx.operator_id is not None and cleaned_operator_id != ctx.operator_id:
        raise ApprovalServiceError(
            "Operator ID does not match signed X-FinOps-Context operator_id.",
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="OPERATOR_ID_MISMATCH",
        )
    if now is not None and (now.tzinfo is None or now.utcoffset() is None):
        raise ValueError("now must be timezone-aware.")

    active_redactor = redactor or PIIRedactor()
    sanitized_comment = active_redactor.redact(reason.strip()).redacted_text if reason else ""

    async with pool.connection() as conn, conn.transaction():
        # Global lock hierarchy: finops:conv advisory lock -> hitl_proposals -> agent_jobs.
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT conversation_id
                FROM audit.hitl_proposals
                WHERE proposal_id = %s
                  AND account_id = %s
                """,
                (proposal_id, ctx.account_id),
            )
            conv_row = await cur.fetchone()

        if conv_row is None:
            raise ApprovalServiceError(
                "HITL proposal was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="PROPOSAL_NOT_FOUND",
            )

        locked_conversation_id = int(conv_row[0])
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"finops:conv:{ctx.account_id}:{locked_conversation_id}",),
            )
            await cur.execute(
                """
                SELECT
                    proposal_id,
                    account_id,
                    conversation_id,
                    risk_level,
                    required_approvals,
                    status,
                    (expires_at <= COALESCE(%s, NOW())) AS is_expired
                FROM audit.hitl_proposals
                WHERE proposal_id = %s
                  AND account_id = %s
                FOR UPDATE
                """,
                (now, proposal_id, ctx.account_id),
            )
            row = await cur.fetchone()

        if row is None:
            raise ApprovalServiceError(
                "HITL proposal was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="PROPOSAL_NOT_FOUND",
            )

        account_id = int(row[1])
        conversation_id = int(row[2])
        risk_level = cast(ProposalRiskLevel, str(row[3]))
        required_approvals = int(row[4])
        current_status = cast(ProposalStatus, str(row[5]))
        is_expired = bool(row[6])

        _check_decision_role(ctx.operator_role, risk_level)

        if current_status != "pending":
            raise ApprovalServiceError(
                f"HITL proposal is already in non-pending status {current_status!r}.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="PROPOSAL_NOT_PENDING",
            )

        if is_expired:
            raise ApprovalServiceError(
                "HITL proposal has expired and can no longer be decided.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="PROPOSAL_EXPIRED",
            )

        try:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.hitl_approvals (
                        proposal_id,
                        operator_id,
                        operator_role,
                        decision,
                        comment
                    )
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        proposal_id,
                        cleaned_operator_id,
                        ctx.operator_role,
                        decision,
                        sanitized_comment,
                    ),
                )
        except psycopg.errors.UniqueViolation as exc:
            raise ApprovalServiceError(
                "Operator has already recorded a decision for this HITL proposal.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DUPLICATE_OPERATOR_DECISION",
            ) from exc

        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    COUNT(DISTINCT operator_id) FILTER (WHERE decision = 'approved')::bigint,
                    COALESCE(
                        ARRAY_AGG(DISTINCT operator_id ORDER BY operator_id)
                            FILTER (WHERE decision = 'approved'),
                        ARRAY[]::text[]
                    )
                FROM audit.hitl_approvals
                WHERE proposal_id = %s
                """,
                (proposal_id,),
            )
            count_row = await cur.fetchone()

        approved_count = int(count_row[0]) if count_row is not None else 0
        raw_operators: Sequence[Any] = (
            cast(Sequence[Any], count_row[1])
            if count_row is not None and count_row[1] is not None
            else ()
        )
        approved_operator_ids = [str(op) for op in raw_operators]

        next_status: ProposalStatus
        resume_job_id: uuid.UUID | None = None
        audit_event_type: str
        delivery_id = f"approval_resume:{proposal_id}"

        if decision == "rejected":
            next_status = "rejected"
            audit_event_type = "hitl.proposal_rejected"
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.hitl_proposals
                    SET status = 'rejected',
                        updated_at = NOW()
                    WHERE proposal_id = %s
                      AND status = 'pending'
                    """,
                    (proposal_id,),
                )
            resume_job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conversation_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=delivery_id,
                payload={
                    "proposal_id": str(proposal_id),
                    "status": "rejected",
                    "risk_level": risk_level,
                    "approved_count": approved_count,
                    "required_approvals": required_approvals,
                    "operator_id": cleaned_operator_id,
                    "operator_ids": approved_operator_ids,
                },
                conn=conn,
            )
        elif approved_count >= required_approvals:
            next_status = "approved"
            audit_event_type = "hitl.proposal_approved"
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.hitl_proposals
                    SET status = 'approved',
                        updated_at = NOW()
                    WHERE proposal_id = %s
                      AND status = 'pending'
                    """,
                    (proposal_id,),
                )
            resume_job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conversation_id,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=delivery_id,
                payload={
                    "proposal_id": str(proposal_id),
                    "status": "approved",
                    "risk_level": risk_level,
                    "approved_count": approved_count,
                    "required_approvals": required_approvals,
                    "operator_ids": approved_operator_ids,
                },
                conn=conn,
            )
        else:
            next_status = "pending"
            audit_event_type = "hitl.proposal_partial_approved"
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.hitl_proposals
                    SET updated_at = NOW()
                    WHERE proposal_id = %s
                      AND status = 'pending'
                    """,
                    (proposal_id,),
                )

        thread_id = f"conv:{account_id}:{conversation_id}"
        audit_payload: dict[str, Any] = {
            "proposal_id": str(proposal_id),
            "account_id": account_id,
            "conversation_id": conversation_id,
            "risk_level": risk_level,
            "decision": decision,
            "proposal_status": next_status,
            "operator_id": cleaned_operator_id,
            "operator_role": ctx.operator_role,
            "approved_count": approved_count,
            "required_approvals": required_approvals,
            "resume_job_id": str(resume_job_id) if resume_job_id is not None else None,
            "comment": sanitized_comment,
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
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    resume_job_id,
                    str(uuid.uuid4()),
                    thread_id,
                    audit_event_type,
                    f"{ctx.operator_role}:{cleaned_operator_id}",
                    Jsonb(audit_payload),
                ),
            )

    return ProposalDecisionResponse(
        proposal_id=proposal_id,
        account_id=account_id,
        conversation_id=conversation_id,
        risk_level=risk_level,
        decision=decision,
        proposal_status=next_status,
        approved_count=approved_count,
        required_approvals=required_approvals,
        resume_job_id=resume_job_id,
    )


def create_hitl_approval_router(
    *,
    pool_provider: PoolProvider,
    redactor: PIIRedactor | None = None,
) -> APIRouter:
    """Build the FastAPI router exposing ``/proposals`` and ``/proposals/{proposal_id}/decisions``."""
    router = APIRouter()
    active_redactor = redactor or PIIRedactor()

    def _require_pool() -> AsyncConnectionPool[Any]:
        pool = pool_provider()
        if pool is None:
            raise ApprovalServiceError(
                "Database connection pool is unavailable.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                error_code="DATABASE_UNAVAILABLE",
            )
        return pool

    @router.get("/proposals", response_model=ProposalListResponse)
    async def get_proposals(
        proposal_status: Annotated[
            ProposalStatus | None,
            Query(alias="status"),
        ] = "pending",
        limit: Annotated[int, Query(ge=1, le=100)] = 50,
    ) -> JSONResponse:
        ctx = require_verified_finops_context()
        try:
            if ctx.operator_role not in _LIST_ALLOWED_ROLES:
                raise ApprovalServiceError(
                    f"Role {ctx.operator_role!r} is not authorized to list HITL proposals.",
                    status_code=status.HTTP_403_FORBIDDEN,
                    error_code="INSUFFICIENT_OPERATOR_ROLE",
                )
            pool = _require_pool()
            proposals = await list_proposals(
                pool,
                ctx=ctx,
                proposal_status=proposal_status,
                limit=limit,
            )
        except ApprovalServiceError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error_code": exc.error_code, "detail": str(exc)},
            )
        except (psycopg.Error, PoolTimeout, TimeoutError, OSError) as exc:
            logger.error("hitl_list_proposals_db_error error_type=%s", type(exc).__name__)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "error_code": "DATABASE_UNAVAILABLE",
                    "detail": "Database is unavailable.",
                },
            )

        body = ProposalListResponse(proposals=proposals)
        return JSONResponse(status_code=status.HTTP_200_OK, content=body.model_dump(mode="json"))

    @router.post("/proposals/{proposal_id}/decisions", response_model=ProposalDecisionResponse)
    async def post_proposal_decision(
        proposal_id: uuid.UUID,
        payload: ProposalDecisionRequest,
        request: Request,
    ) -> JSONResponse:
        ctx = require_verified_finops_context()
        try:
            if ctx.operator_role not in _L2_DECISION_ROLES:
                raise ApprovalServiceError(
                    f"Role {ctx.operator_role!r} is not authorized to submit HITL decisions.",
                    status_code=status.HTTP_403_FORBIDDEN,
                    error_code="INSUFFICIENT_OPERATOR_ROLE",
                )
            if ctx.operator_id is None or not ctx.operator_id.strip():
                raise ApprovalServiceError(
                    "Signed X-FinOps-Context is missing required operator_id.",
                    status_code=status.HTTP_403_FORBIDDEN,
                    error_code="MISSING_SIGNED_OPERATOR_ID",
                )
            operator_id = validate_operator_id(ctx.operator_id)
            header_operator_id = request.headers.get(OPERATOR_ID_HEADER_NAME)
            if header_operator_id is not None:
                cleaned_header_op = header_operator_id.strip().lower()
                if (
                    _OPERATOR_ID_RE.fullmatch(cleaned_header_op) is None
                    or cleaned_header_op != operator_id
                ):
                    raise ApprovalServiceError(
                        "X-FinOps-Operator-Id header does not match signed operator_id.",
                        status_code=status.HTTP_403_FORBIDDEN,
                        error_code="OPERATOR_ID_MISMATCH",
                    )
            pool = _require_pool()
            queue = PGJobQueue(pool, redactor=active_redactor)
            result = await record_proposal_decision(
                pool,
                queue,
                ctx=ctx,
                proposal_id=proposal_id,
                operator_id=operator_id,
                decision=payload.decision,
                reason=payload.reason,
                redactor=active_redactor,
            )
        except ApprovalServiceError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error_code": exc.error_code, "detail": str(exc)},
            )
        except (psycopg.Error, PoolTimeout, TimeoutError, OSError) as exc:
            logger.error("hitl_decision_db_error error_type=%s", type(exc).__name__)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "error_code": "DATABASE_UNAVAILABLE",
                    "detail": "Database is unavailable.",
                },
            )

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content=result.model_dump(mode="json"),
        )

    return router


def create_hitl_approval_app(
    *,
    pool_provider: PoolProvider,
    redactor: PIIRedactor | None = None,
) -> FastAPI:
    """Build the isolated internal HITL FastAPI sub-application mounted at ``/internal/hitl``."""
    sub_app = FastAPI(
        title="finops-dispute-agent-hitl",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    sub_app.include_router(
        create_hitl_approval_router(
            pool_provider=pool_provider,
            redactor=redactor,
        )
    )
    return sub_app


__all__ = [
    "OPERATOR_ID_HEADER_NAME",
    "ApprovalDecisionType",
    "ApprovalServiceError",
    "InternalHostSecurityMiddleware",
    "ProposalDecisionRequest",
    "ProposalDecisionResponse",
    "ProposalListResponse",
    "ProposalRiskLevel",
    "ProposalStatus",
    "ProposalSummary",
    "create_hitl_approval_app",
    "create_hitl_approval_router",
    "is_allowed_internal_host",
    "list_proposals",
    "record_proposal_decision",
    "validate_operator_id",
]
