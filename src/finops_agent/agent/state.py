"""LangGraph state schema, deterministic ledger helpers, and MCP tool executor protocols."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Annotated, Any, Final, Literal, Protocol, TypedDict, cast

from langchain_core.messages import AnyMessage, BaseMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import Messages, add_messages

STRICT_RESUME_CONFIG_KEY: Final[str] = "__pregel_strict_resume"
DEFAULT_RECURSION_LIMIT: Final[int] = 24
MAX_INVESTIGATE_TURNS: Final[int] = 4
MAX_STRUCTURED_RETRIES: Final[int] = 3
MAX_CONSECUTIVE_POLICY_DENIALS: Final[int] = 3
READ_ONLY_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {"search_policies", "get_account_summary", "list_transactions", "get_dispute_status"}
)
RiskTier = Literal["L1", "L2", "L3"]


def make_inbound_message_id(account_id: int, message_id: int | str) -> str:
    return f"cw:{account_id}:{message_id}"


def make_orphan_repair_message_id(tool_call_id: str) -> str:
    return f"repair-orphan:{tool_call_id}"


def make_tool_message_id(tool_call_id: str) -> str:
    return f"tool:{tool_call_id}"


def format_cents_decimal(amount_cents: int) -> str:
    if isinstance(amount_cents, bool):
        raise ValueError("amount_cents must be an integer, not bool.")
    return str((Decimal(amount_cents) / Decimal(100)).quantize(Decimal("0.01")))


def _monotonic_max(left: int, right: int) -> int:
    return left if left >= right else right


def reduce_dispute_messages(left: Messages, right: Messages) -> list[BaseMessage]:
    def _stamp(m: Any) -> Any:
        ok = isinstance(m, ToolMessage) and not isinstance(m, RemoveMessage)
        if ok and m.id is None and m.tool_call_id:
            return m.model_copy(update={"id": make_tool_message_id(m.tool_call_id)})
        return m

    norm: Any = [_stamp(m) for m in right] if isinstance(right, list) else _stamp(right)
    return cast(list[BaseMessage], add_messages(left, norm))


class VerifiedLedger(TypedDict):
    core_account_id: str | None
    ledger_version: int | None
    account_status: str | None
    currency: str
    balance_cents: int | None
    balance_amount_str: str | None
    transaction_ids: list[str]
    transaction_amounts: dict[str, str]
    dispute_ids: list[str]
    chunk_ids: list[str]
    policy_version: str | None


def empty_verified_ledger() -> VerifiedLedger:
    d: dict[str, Any] = dict.fromkeys(
        (
            "core_account_id",
            "ledger_version",
            "account_status",
            "balance_cents",
            "balance_amount_str",
            "policy_version",
        )
    )
    d.update(
        currency="CNY", transaction_ids=[], transaction_amounts={}, dispute_ids=[], chunk_ids=[]
    )
    return cast(VerifiedLedger, d)


def record_read_tool_facts(
    ledger: VerifiedLedger | None, *, tool_name: str, payload: Mapping[str, Any]
) -> VerifiedLedger:
    """Deterministically fold a verified read-only MCP tool result into ``verified_ledger``."""
    b = empty_verified_ledger()
    if ledger is not None:
        b.update(ledger)
        b["transaction_ids"] = list(ledger.get("transaction_ids", []))
        b["dispute_ids"] = list(ledger.get("dispute_ids", []))
        b["chunk_ids"] = list(ledger.get("chunk_ids", []))
        b["transaction_amounts"] = dict(ledger.get("transaction_amounts", {}))

    def _s(v: Any) -> str | None:
        return v.strip() if isinstance(v, str) and v.strip() else None

    def _i(v: Any) -> int | None:
        return v if isinstance(v, int) and not isinstance(v, bool) else None

    def _rows(k: str) -> list[Mapping[str, Any]]:
        raw = payload.get(k)
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            return []
        return [
            cast(Mapping[str, Any], x) for x in cast(Sequence[Any], raw) if isinstance(x, Mapping)
        ]

    if tool_name == "get_account_summary" and isinstance(payload.get("account"), Mapping):
        a = cast(Mapping[str, Any], payload["account"])
        b["core_account_id"] = _s(a.get("core_account_id")) or b["core_account_id"]
        b["account_status"] = _s(a.get("status")) or b["account_status"]
        b["currency"] = _s(a.get("currency")) or b["currency"]
        if (ver := _i(a.get("ledger_version"))) is not None:
            b["ledger_version"] = ver
        if (bal := _i(a.get("balance_cents"))) is not None:
            b["balance_cents"], b["balance_amount_str"] = bal, format_cents_decimal(bal)
    elif tool_name == "list_transactions":
        b["core_account_id"] = b["core_account_id"] or _s(payload.get("core_account_id"))
        for tx in _rows("transactions"):
            if tid := _s(tx.get("transaction_id")):
                if tid not in b["transaction_ids"]:
                    b["transaction_ids"].append(tid)
                if (amt := _i(tx.get("amount_cents"))) is not None:
                    b["transaction_amounts"][tid] = format_cents_decimal(amt)
    elif tool_name == "get_dispute_status":
        for d in _rows("disputes"):
            if (did := _s(d.get("dispute_id"))) and did not in b["dispute_ids"]:
                b["dispute_ids"].append(did)
            b["core_account_id"] = b["core_account_id"] or _s(d.get("core_account_id"))
    elif tool_name == "search_policies":
        for ch in _rows("chunks"):
            if (cid := _s(ch.get("chunk_id"))) and cid not in b["chunk_ids"]:
                b["chunk_ids"].append(cid)
            b["policy_version"] = b["policy_version"] or _s(ch.get("policy_version"))
    return b


class DisputeAgentState(TypedDict, total=False):
    account_id: int
    conversation_id: int
    thread_id: str
    trace_id: str
    caller_clearance: int
    operator_role: str
    frozen_date_header: str
    customer_query: str
    messages: Annotated[list[AnyMessage], reduce_dispute_messages]
    verified_ledger: VerifiedLedger
    investigate_turns: int
    investigate_done: bool
    structured_retries: Annotated[int, _monotonic_max]
    consecutive_policy_denials: Annotated[int, _monotonic_max]
    phase_reset_applied: bool
    adjudication: dict[str, Any] | None
    risk_level: RiskTier | None
    required_approvals: int
    risk_reasons: list[str]
    proposal_id: str | None
    proposal_hash: str | None
    proposal_expires_at: str | None
    approval_decision: dict[str, Any] | None
    execution_result: dict[str, Any] | None
    escalated_to_human: bool
    escalation_reason: str | None
    draft_private_note: str
    final_private_note: str
    content_attributes: dict[str, Any]
    guardrail_violations: list[str]
    private_note_delivery: dict[str, Any] | None
    model_id: str


class ReadToolExecutor(Protocol):
    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]: ...
    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]: ...
    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]: ...
    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]: ...


class WriteToolExecutor(Protocol):
    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]: ...
    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]: ...
    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]: ...
