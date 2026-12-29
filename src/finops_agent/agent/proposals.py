"""Transactional HITL proposal persistence and synchronized PII vault TTL extension."""

from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol, cast

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from finops_agent.config import Settings
from finops_agent.mcp.core_banking import AccountStatus, validate_account_status_transition
from finops_agent.mcp.governance import (
    HITLRiskLevel,
    classify_adjustment_risk,
    compute_proposal_hash,
)

ProposalToolName = Literal["issue_dispute_adjustment", "update_account_status"]
_SEL_SQL = (
    "SELECT proposal_id, risk_level, required_approvals, expires_at FROM audit.hitl_proposals "
    "WHERE account_id=%s AND conversation_id=%s AND proposal_hash=%s "
    "AND status='pending' AND expires_at > NOW() ORDER BY created_at DESC LIMIT 1 FOR UPDATE"
)
_INS_SQL = (
    "INSERT INTO audit.hitl_proposals (proposal_id, account_id, conversation_id, core_account_id, "
    "tool_name, risk_level, required_approvals, amount_cents, proposal_hash, payload_json, "
    "status, expires_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s) "
    "RETURNING proposal_id, expires_at"
)
_PII_SQL = (
    "UPDATE audit.pii_vault SET expires_at = GREATEST(expires_at, %s + INTERVAL '2 hours') "
    "WHERE session_id = %s"
)


@dataclass(frozen=True, slots=True)
class ProposalDraft:
    account_id: int
    conversation_id: int
    core_account_id: str
    tool_name: ProposalToolName
    expected_ledger_version: int
    amount_cents: int = 0
    merchant_name: str = ""
    current_status: AccountStatus | Literal[""] = ""
    target_status: AccountStatus | Literal[""] = ""
    is_policy_exception: bool = False
    single_compliance_warning: bool = False
    consecutive_policy_denials: int = 0
    split_tx_flag: bool = False
    payload_metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PersistedProposal:
    proposal_id: uuid.UUID
    proposal_hash: str
    risk_level: HITLRiskLevel
    required_approvals: int
    expires_at: datetime
    reused: bool
    pii_vault_rows_extended: int
    risk_reasons: tuple[str, ...]


class ProposalPersister(Protocol):
    async def persist(self, draft: ProposalDraft) -> PersistedProposal: ...


def classify_status_change_risk(
    current_status: AccountStatus, target_status: AccountStatus
) -> tuple[HITLRiskLevel, int, tuple[str, ...]]:
    validate_account_status_transition(current_status, target_status)
    rules = (
        (current_status == "frozen", "frozen_account_override"),
        (target_status == "closed", "irreversible_account_closure"),
    )
    reasons = tuple(r for ok, r in rules if ok)
    return ("L3", 2, reasons) if reasons else ("L2", 1, ("account_freeze_hitl",))


async def persist_hitl_proposal(
    agent_conn: psycopg.AsyncConnection[Any],
    settings: Settings,
    draft: ProposalDraft | None = None,
    *,
    now: datetime | None = None,
    **kwargs: Any,
) -> PersistedProposal:
    """Persist (or idempotently reuse) an L2/L3 ``audit.hitl_proposals`` row and extend PII TTL."""
    d = draft if draft is not None else ProposalDraft(**kwargs)
    cid = d.core_account_id.strip()
    if d.account_id < 0 or d.conversation_id < 0 or not cid or d.expected_ledger_version < 1:
        raise ValueError("Invalid tenant/account/version inputs for HITL proposal persistence.")
    if d.tool_name == "issue_dispute_adjustment":
        if d.amount_cents == 0:
            raise ValueError("issue_dispute_adjustment requires non-zero amount_cents.")
        amt, cur_s, tgt_s = d.amount_cents, "", ""
    else:
        valid = ("active", "frozen", "closed")
        if d.amount_cents != 0 or d.current_status not in valid or d.target_status not in valid:
            raise ValueError("update_account_status requires amount_cents=0 and valid statuses.")
        amt, cur_s, tgt_s = 0, d.current_status, d.target_status

    aid, conv = d.account_id, d.conversation_id
    sc: dict[str, Any] = {"account_id": aid, "conversation_id": conv, "core_account_id": cid}
    h_kw: dict[str, Any] = {
        **sc,
        "tool_name": d.tool_name,
        "amount_cents": amt,
        "expected_ledger_version": d.expected_ledger_version,
        "merchant_name": d.merchant_name,
        "current_status": cur_s,
        "target_status": tgt_s,
    }
    phash = compute_proposal_hash(secret=settings.proposal_hmac_secret, **h_kw)
    exp_in = (now or datetime.now(UTC)) + timedelta(hours=settings.approval_timeout_hours)

    @asynccontextmanager
    async def _tx() -> AsyncGenerator[None, None]:
        if agent_conn.info.transaction_status == TransactionStatus.IDLE:
            async with agent_conn.transaction():
                yield
        else:
            yield

    async with _tx():
        async with agent_conn.cursor() as cur:
            await cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"finops:proposal:{aid}:{conv}",),
            )
        if d.tool_name == "issue_dispute_adjustment":
            r_kw: dict[str, Any] = {
                **sc,
                "amount_cents": amt,
                "is_policy_exception": d.is_policy_exception,
                "single_compliance_warning": d.single_compliance_warning,
                "consecutive_policy_denials": d.consecutive_policy_denials,
                "split_tx_flag": d.split_tx_flag,
            }
            cls = await classify_adjustment_risk(agent_conn, settings, **r_kw)
            if cls.risk_level == "L1":
                raise ValueError("L1 adjustment does not require an audit.hitl_proposals row.")
            risk: HITLRiskLevel = cls.risk_level
            req_app, reasons = cls.required_approvals, cls.reasons
        else:
            risk, req_app, reasons = classify_status_change_risk(
                cast(AccountStatus, cur_s), cast(AccountStatus, tgt_s)
            )
        reused = False
        async with agent_conn.cursor() as cur:
            await cur.execute(_SEL_SQL, (aid, conv, phash))
            row = await cur.fetchone()
            if row is not None:
                pid = row[0] if isinstance(row[0], uuid.UUID) else uuid.UUID(str(row[0]))
                risk = cast(HITLRiskLevel, str(row[1]))
                req_app, eff_exp, reused = int(row[2]), cast(datetime, row[3]), True
            else:
                pid = uuid.uuid4()
                doc = {**asdict(d), **sc, "amount_cents": amt, "risk_reasons": list(reasons)}
                v = (pid, aid, conv, cid, d.tool_name, risk, req_app, amt, phash, Jsonb(doc))
                await cur.execute(_INS_SQL, (*v, exp_in))
                ins = await cur.fetchone()
                if ins is None:
                    raise RuntimeError("Failed to insert row into audit.hitl_proposals.")
                eff_exp = cast(datetime, ins[1])
            await cur.execute(_PII_SQL, (eff_exp, f"conv:{aid}:{conv}"))
            ext = int(cur.rowcount or 0)
    return PersistedProposal(pid, phash, risk, req_app, eff_exp, reused, ext, reasons)


class PostgresProposalPersister:
    def __init__(self, *, pool: AsyncConnectionPool[Any], settings: Settings) -> None:
        self._pool, self._settings = pool, settings

    async def persist(self, draft: ProposalDraft) -> PersistedProposal:
        async with self._pool.connection() as conn:
            return await persist_hitl_proposal(conn, self._settings, draft)
