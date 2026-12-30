"""Single-graph LangGraph dispute state machine with zero-side-effect HITL interrupt."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, cast

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command, Interrupt, StateSnapshot, interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from finops_agent.agent import guardrails as gr
from finops_agent.agent import proposals as pr
from finops_agent.agent import state as st
from finops_agent.config import Settings
from finops_agent.llm.cache import canonicalize_tool_schemas, format_frozen_date_header
from finops_agent.llm.router import LLMMessage, LLMRouter
from finops_agent.mcp.core_banking import (
    PG_BIGINT_MAX,
    PG_BIGINT_SAFE_MIN,
    AccountStatus,
    InvalidStateTransitionError,
)
from finops_agent.mcp.redaction import enforce_output_budget

logger = logging.getLogger(__name__)
ThreadLifecycleStatus = Literal["never_run", "crashed", "interrupted", "in_progress", "completed"]
RiskClassifierFn = Callable[
    [st.DisputeAgentState, "AdjudicationDecision"],
    Awaitable[tuple[st.RiskTier, int, tuple[str, ...]]],
]

_S, _I = {"type": "string"}, {"type": "integer"}
READ_TOOL_SCHEMAS: Final[tuple[dict[str, Any], ...]] = canonicalize_tool_schemas(
    tuple(
        {"name": n, "description": d, "parameters": {"type": "object", "properties": p}}
        for n, d, p in (
            ("search_policies", "Search policies.", {"query": _S, "top_k": _I}),
            ("get_account_summary", "Get account.", {"core_account_id": _S, "card_token": _S}),
            ("list_transactions", "List tx.", {"core_account_id": _S, "limit": _I}),
            ("get_dispute_status", "Get disputes.", {"dispute_id": _S, "core_account_id": _S}),
        )
    )
)


class AdjudicationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_type: Literal["none", "issue_dispute_adjustment", "update_account_status"]
    amount_cents: int | None = None
    merchant_name: str = ""
    target_status: AccountStatus | None = None
    is_policy_exception: bool = False
    single_compliance_warning: bool = False
    split_tx_flag: bool = False
    cited_chunk_ids: list[str] = Field(default_factory=list)
    requires_citation: bool = True
    draft_note: str = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _guard_int(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            amt = cast(Mapping[str, Any], data).get("amount_cents")
            if amt is not None and (isinstance(amt, bool) or not isinstance(amt, int)):
                raise ValueError("amount_cents must be an exact integer or null.")
        return cast(Any, data)

    @model_validator(mode="after")
    def _check(self) -> AdjudicationDecision:
        if self.amount_cents is not None and (
            self.amount_cents < PG_BIGINT_SAFE_MIN or self.amount_cents > PG_BIGINT_MAX
        ):
            raise ValueError("amount_cents must be within PG_BIGINT safe range.")
        if self.action_type == "issue_dispute_adjustment":
            if not self.amount_cents:
                raise ValueError("issue_dispute_adjustment requires non-zero amount_cents.")
            self.merchant_name = pr.normalize_adjustment_merchant_name(self.merchant_name)
        elif self.action_type == "update_account_status":
            if self.target_status is None:
                raise ValueError("update_account_status requires target_status.")
            self.merchant_name = ""
        else:
            self.merchant_name = ""
        return self


@dataclass(frozen=True, slots=True)
class ThreadStateInspection:
    status: ThreadLifecycleStatus
    snapshot: StateSnapshot
    pending_interrupt: Interrupt | None
    task_errors: tuple[str, ...]


class InvalidResumeStateError(RuntimeError):
    pass


def _to_llm_msgs(sys_prompt: str, messages: Sequence[BaseMessage]) -> list[LLMMessage]:
    out = [LLMMessage(role="system", content=sys_prompt)]
    for m in messages:
        c = m.content if isinstance(m.content, str) else json.dumps(m.content, ensure_ascii=False)
        if isinstance(m, HumanMessage):
            out.append(LLMMessage("user", c, m.name))
        elif isinstance(m, AIMessage):
            tcs = tuple(dict(tc) for tc in m.tool_calls) if m.tool_calls else None
            out.append(LLMMessage("assistant", c, m.name, tool_calls=tcs))
        elif isinstance(m, ToolMessage):
            out.append(LLMMessage("tool", c, m.name, tool_call_id=m.tool_call_id))
    return out


def _classify_default(
    settings: Settings, state: st.DisputeAgentState, dec: AdjudicationDecision
) -> tuple[st.RiskTier, int, tuple[str, ...]]:
    if dec.action_type == "none":
        return ("L1", 0, ())
    if dec.action_type == "update_account_status":
        cur = state.get("verified_ledger", st.empty_verified_ledger()).get("account_status")
        if cur not in ("active", "frozen", "closed") or dec.target_status is None:
            raise InvalidStateTransitionError("Verified ledger lacks valid current account status.")
        return pr.classify_status_change_risk(cur, dec.target_status)
    amt, den = abs(dec.amount_cents or 0), state.get("consecutive_policy_denials", 0)
    l3_c = (
        (amt > settings.hitl_l2_max_amount_cents, "amount_exceeds_l2_max"),
        (dec.split_tx_flag, "split_tx_flag"),
        (den >= st.MAX_CONSECUTIVE_POLICY_DENIALS, "consecutive_policy_denials_circuit"),
    )
    if l3 := tuple(r for ok, r in l3_c if ok):
        return ("L3", 2, l3)
    l2_c = (
        (amt > settings.hitl_l1_max_amount_cents, "amount_exceeds_l1_max"),
        (dec.is_policy_exception, "policy_exception"),
        (dec.single_compliance_warning, "single_compliance_warning"),
    )
    l2 = tuple(r for ok, r in l2_c if ok)
    return ("L2", 1, l2) if l2 else ("L1", 0, ())


def _clean_conf(config: RunnableConfig) -> dict[str, Any]:
    raw = config.get("configurable")
    items = dict(raw).items() if isinstance(raw, Mapping) else ()
    return {k: v for k, v in items if k != "checkpoint_id"}


def build_dispute_graph(
    *,
    llm_router: LLMRouter,
    read_executor: st.ReadToolExecutor,
    write_executor: st.WriteToolExecutor,
    proposal_persister: pr.ProposalPersister,
    settings: Settings,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    risk_classifier: RiskClassifierFn | None = None,
    post_private_note_on_finish: bool = True,
) -> Any:
    """Compile the single-graph FinOps dispute state machine (ADR-0003 / ADR-0004)."""

    async def investigate(s: st.DisputeAgentState) -> dict[str, Any]:
        turns = s.get("investigate_turns", 0)
        den = s.get("consecutive_policy_denials", 0)
        retries = s.get("structured_retries", 0)
        if (
            den >= st.MAX_CONSECUTIVE_POLICY_DENIALS
            or retries >= st.MAX_STRUCTURED_RETRIES
            or turns >= st.MAX_INVESTIGATE_TURNS
        ):
            return {"investigate_done": True}
        rep = gr.repair_orphan_tool_calls(s.get("messages", []))
        dt = s.get("frozen_date_header") or format_frozen_date_header(datetime.now(UTC))
        sp = gr.build_static_system_prompt(gr.INVESTIGATE_SYSTEM_PROMPT, dt)
        meta = {"node": "investigate", "thread_id": s.get("thread_id", "")}
        try:
            resp = await llm_router.ainvoke(
                _to_llm_msgs(sp, rep.messages), tools=READ_TOOL_SCHEMAS, metadata=meta
            )
        except GraphBubbleUp:
            raise
        except Exception:
            r = s.get("structured_retries", 0) + 1
            return {
                "messages": rep.state_update_messages,
                "investigate_done": True,
                "structured_retries": r,
            }

        nxt, ldg = turns + 1, s.get("verified_ledger", st.empty_verified_ledger())
        if not resp.tool_calls:
            ai = AIMessage(id=f"ai:investigate:{nxt}", content=resp.content)
            return {
                "messages": [*rep.state_update_messages, ai],
                "investigate_turns": nxt,
                "investigate_done": True,
                "model_id": resp.model,
            }

        tcs: list[dict[str, Any]] = []
        tms: list[ToolMessage] = []
        cap = settings.tool_output_inline_max_chars
        for idx, tc in enumerate(resp.tool_calls):
            nm = str(tc.get("name", "")).strip()
            tid = str(tc.get("id", "")).strip() or f"inv-{nxt}-{idx}"
            ra = tc.get("args")
            args = dict(cast(Mapping[str, Any], ra)) if isinstance(ra, Mapping) else {}
            tcs.append({"id": tid, "name": nm, "args": args})
            tmid = st.make_tool_message_id(tid)
            if nm not in st.READ_ONLY_TOOL_NAMES:
                den += 1
                err_b = '{"ok":false,"error_code":"UNAUTHORIZED_TOOL"}'
                tms.append(
                    ToolMessage(
                        id=tmid,
                        tool_call_id=tid,
                        name=nm or "unknown",
                        content=err_b,
                        status="error",
                    )
                )
                continue
            try:
                res = cast(Mapping[str, Any], await getattr(read_executor, nm)(**args))
                ldg = st.record_read_tool_facts(ldg, tool_name=nm, payload=res)
                bounded = enforce_output_budget(res, tool_name=nm, max_chars=cap)
                body = json.dumps(
                    bounded, ensure_ascii=False, separators=(",", ":"), sort_keys=True, default=str
                )
                tms.append(ToolMessage(id=tmid, tool_call_id=tid, name=nm, content=body))
            except GraphBubbleUp:
                raise
            except Exception as exc:
                err_b = json.dumps({"ok": False, "error_code": type(exc).__name__})
                tms.append(
                    ToolMessage(id=tmid, tool_call_id=tid, name=nm, content=err_b, status="error")
                )

        ai = AIMessage(id=f"ai:investigate:{nxt}", content=resp.content, tool_calls=cast(Any, tcs))
        done = nxt >= st.MAX_INVESTIGATE_TURNS or den >= st.MAX_CONSECUTIVE_POLICY_DENIALS
        return {
            "messages": [*rep.state_update_messages, ai, *tms],
            "verified_ledger": ldg,
            "investigate_turns": nxt,
            "investigate_done": done,
            "consecutive_policy_denials": den,
            "model_id": resp.model,
        }

    async def adjudicate(s: st.DisputeAgentState) -> dict[str, Any]:
        tid = s.get("thread_id", "unknown")
        ldg = s.get("verified_ledger", st.empty_verified_ledger())
        dt = s.get("frozen_date_header") or format_frozen_date_header(datetime.now(UTC))
        body = json.dumps(
            {"customer_query": s.get("customer_query", ""), "verified_ledger": ldg},
            ensure_ascii=False,
            sort_keys=True,
        )
        rst: list[BaseMessage] = [
            RemoveMessage(id=REMOVE_ALL_MESSAGES),
            HumanMessage(id=f"phase:adjudicate:{tid}", content=body),
        ]
        sp = gr.build_static_system_prompt(gr.ADJUDICATE_SYSTEM_PROMPT, dt)
        base: dict[str, Any] = {"messages": rst, "phase_reset_applied": True, "adjudication": None}
        try:
            msgs = [LLMMessage("system", sp), LLMMessage("user", body)]
            resp = await llm_router.ainvoke(
                msgs, tools=None, metadata={"node": "adjudicate", "thread_id": tid}
            )
            txt, ls = resp.content.strip(), resp.content.strip().splitlines()
            clean = (
                "\n".join(ls[1:-1]).strip()
                if txt.startswith("```") and len(ls) >= 3 and ls[-1].strip().startswith("```")
                else txt
            )
            dec = AdjudicationDecision.model_validate_json(clean)
        except GraphBubbleUp:
            raise
        except (ValidationError, ValueError, Exception):
            return {**base, "structured_retries": s.get("structured_retries", 0) + 1}

        try:
            risk, req_a, rsn = (
                await risk_classifier(s, dec)
                if risk_classifier
                else _classify_default(settings, s, dec)
            )
        except GraphBubbleUp:
            raise
        except InvalidStateTransitionError:
            return {
                **base,
                "consecutive_policy_denials": s.get("consecutive_policy_denials", 0) + 1,
            }
        except ValueError:
            return {**base, "structured_retries": s.get("structured_retries", 0) + 1}
        return {
            **base,
            "adjudication": dec.model_dump(mode="json"),
            "risk_level": risk,
            "required_approvals": req_a,
            "risk_reasons": list(rsn),
            "draft_private_note": dec.draft_note,
            "model_id": resp.model,
        }

    async def prepare_proposal(s: st.DisputeAgentState) -> dict[str, Any]:
        adj, ldg = s.get("adjudication") or {}, s.get("verified_ledger", st.empty_verified_ledger())
        cid, lver = ldg.get("core_account_id"), ldg.get("ledger_version")
        if not cid or lver is None:
            den = s.get("consecutive_policy_denials", 0) + 1
            return {
                "escalated_to_human": True,
                "escalation_reason": "missing_verified_ledger_account_facts",
                "consecutive_policy_denials": den,
            }
        tn = cast(pr.ProposalToolName, str(adj["action_type"]))
        is_a = tn == "issue_dispute_adjustment"
        cs = "" if is_a else cast(AccountStatus | Literal[""], ldg.get("account_status") or "")
        ts = "" if is_a else cast(AccountStatus | Literal[""], adj.get("target_status") or "")
        merch = pr.normalize_adjustment_merchant_name(adj.get("merchant_name")) if is_a else ""
        draft = pr.ProposalDraft(
            int(s.get("account_id", 0)),
            int(s.get("conversation_id", 0)),
            cid,
            tn,
            lver,
            int(adj.get("amount_cents") or 0) if is_a else 0,
            merch,
            cs,
            ts,
            bool(adj.get("is_policy_exception", False)),
            bool(adj.get("single_compliance_warning", False)),
            s.get("consecutive_policy_denials", 0),
            bool(adj.get("split_tx_flag", False)),
            {"cited_chunk_ids": list(adj.get("cited_chunk_ids", []))},
        )
        try:
            p = await proposal_persister.persist(draft)
        except GraphBubbleUp:
            raise
        except (ValueError, InvalidStateTransitionError) as exc:
            den = s.get("consecutive_policy_denials", 0) + 1
            return {
                "escalated_to_human": True,
                "escalation_reason": f"proposal_persist_rejected:{type(exc).__name__}",
                "consecutive_policy_denials": den,
            }
        return {
            "proposal_id": str(p.proposal_id),
            "proposal_hash": p.proposal_hash,
            "proposal_expires_at": p.expires_at.isoformat(),
            "risk_level": p.risk_level,
            "required_approvals": p.required_approvals,
            "risk_reasons": list(p.risk_reasons),
            "escalated_to_human": False,
            "escalation_reason": None,
        }

    def hitl_approval_gate(s: st.DisputeAgentState) -> dict[str, Any]:
        """Pure zero-side-effect pause node: zero DB writes or HTTP calls before ``interrupt``."""
        adj, ldg = s.get("adjudication") or {}, s.get("verified_ledger", st.empty_verified_ledger())
        sm: dict[str, Any] = {
            "proposal_id": s.get("proposal_id"),
            "proposal_hash": s.get("proposal_hash"),
            "risk_level": s.get("risk_level"),
            "required_approvals": s.get("required_approvals", 1),
            "core_account_id": ldg.get("core_account_id"),
            "expected_ledger_version": ldg.get("ledger_version"),
            "tool_name": adj.get("action_type"),
            "amount_cents": adj.get("amount_cents") or 0,
            "expires_at": s.get("proposal_expires_at"),
            "risk_reasons": list(s.get("risk_reasons", [])),
        }
        dec: Any = interrupt(sm)
        dm: Mapping[str, Any] = cast(Mapping[str, Any], dec) if isinstance(dec, Mapping) else {}
        if dm.get("status") not in {"approved", "rejected", "expired"}:
            return {"approval_decision": {"status": "rejected", "reason": "invalid_resume_payload"}}
        return {"approval_decision": dict(dm)}

    async def execute_action(s: st.DisputeAgentState) -> dict[str, Any]:
        adj, ldg = s.get("adjudication") or {}, s.get("verified_ledger", st.empty_verified_ledger())
        act = str(adj.get("action_type", "none"))
        if act == "none":
            return {"execution_result": {"ok": True, "action": "none"}}
        cid, lver = ldg.get("core_account_id"), ldg.get("ledger_version")
        if not cid or lver is None:
            den = s.get("consecutive_policy_denials", 0) + 1
            err_code = "MISSING_VERIFIED_LEDGER"
            return {
                "execution_result": {"ok": False, "error_code": err_code, "failed": True},
                "consecutive_policy_denials": den,
                "draft_private_note": (
                    f"已核验账本缺少核心账户信息\uff08错误码\uff1a{err_code}\uff09\uff0c"
                    "未入账且未执行写操作\uff0c已转人工复核。"
                ),
            }
        is_hitl = s.get("risk_level") in ("L2", "L3")
        pid = s.get("proposal_id") if is_hitl else None
        phash = s.get("proposal_hash") if is_hitl else None
        raw_trace = s.get("trace_id")
        turn_key = (
            raw_trace.strip()
            if isinstance(raw_trace, str) and raw_trace.strip()
            else f"tr-{uuid.uuid4().hex}"
        )
        tid = s.get("thread_id", "unknown")
        ik = f"act:{tid}:{pid or f'l1:{turn_key}'}:{act}"
        ps: dict[str, Any] = {
            "idempotency_key": ik,
            "core_account_id": cid,
            "expected_ledger_version": lver,
            "proposal_id": pid,
            "proposal_hash": phash,
        }
        try:
            if act == "issue_dispute_adjustment":
                ps.update(
                    amount_cents=int(adj["amount_cents"]),
                    merchant_name=pr.normalize_adjustment_merchant_name(adj.get("merchant_name")),
                    is_policy_exception=bool(adj.get("is_policy_exception", False)),
                    single_compliance_warning=bool(adj.get("single_compliance_warning", False)),
                    consecutive_policy_denials=s.get("consecutive_policy_denials", 0),
                    split_tx_flag=bool(adj.get("split_tx_flag", False)),
                )
                res = dict(await write_executor.issue_dispute_adjustment(**ps))
            else:
                ps.update(
                    current_status=str(ldg.get("account_status") or ""),
                    target_status=str(adj["target_status"]),
                )
                res = dict(await write_executor.update_account_status(**ps))
        except GraphBubbleUp:
            raise
        except Exception as exc:
            err_code = type(exc).__name__
            return {
                "trace_id": turn_key,
                "execution_result": {"ok": False, "error_code": err_code, "failed": True},
                "draft_private_note": (
                    f"写操作执行异常\uff08错误码\uff1a{err_code}\uff09\uff0c未入账且未确认状态变更\uff0c"
                    "请人工核对流水与账本版本。"
                ),
            }
        is_policy_denial = res.get("status_code") == 403 or res.get("error_code") in {
            "HITL_APPROVAL_REQUIRED",
            "INVALID_STATE_TRANSITION",
        }
        if is_policy_denial or res.get("ok") is False:
            err_code = str(res.get("error_code") or f"HTTP_{res.get('status_code', 'ERROR')}")
            failed_res = {**res, "ok": False, "error_code": err_code, "failed": True}
            if is_policy_denial:
                return {
                    "trace_id": turn_key,
                    "execution_result": failed_res,
                    "consecutive_policy_denials": s.get("consecutive_policy_denials", 0) + 1,
                    "draft_private_note": (
                        f"写操作被服务端合规策略拒绝\uff08错误码\uff1a{err_code}\uff09\uff0c"
                        "未入账且未发生资金或状态变更\uff0c已转人工复核。"
                    ),
                }
            return {
                "trace_id": turn_key,
                "execution_result": failed_res,
                "draft_private_note": (
                    f"写操作执行失败\uff08错误码\uff1a{err_code}\uff09\uff0c"
                    "未入账且未完成资金调账或账户状态变更\uff0c请人工核对账本状态后处理。"
                ),
            }
        return {"trace_id": turn_key, "execution_result": res}

    def handle_rejection(s: st.DisputeAgentState) -> dict[str, Any]:
        st_v, pid = (
            str((s.get("approval_decision") or {}).get("status", "rejected")),
            s.get("proposal_id") or "unknown",
        )
        note = f"人工复核提案 {pid} 当前状态为 {st_v}\uff0c未执行任何资金调账或账户状态变更。请按正式复核流程跟进并客观说明当前处理状态。"
        return {"execution_result": {"ok": False, "status": st_v}, "draft_private_note": note}

    def escalate_fallback(s: st.DisputeAgentState) -> dict[str, Any]:
        if s.get("consecutive_policy_denials", 0) >= st.MAX_CONSECUTIVE_POLICY_DENIALS:
            r = "consecutive_policy_denials_circuit"
        elif s.get("structured_retries", 0) >= st.MAX_STRUCTURED_RETRIES:
            r = "structured_retries_circuit"
        else:
            r = s.get("escalation_reason") or "circuit_breaker_escalation"
        note = f"当前工单已触发熔断降级\uff08原因\uff1a{r}\uff09\uff0c已停止自动执行并转交人工专席审核。未执行任何资金调账或账户状态变更\uff0c请人工依据核验账本跟进。"
        return {"escalated_to_human": True, "escalation_reason": r, "draft_private_note": note}

    async def output_guardrails(s: st.DisputeAgentState) -> dict[str, Any]:
        ldg, adj = s.get("verified_ledger", st.empty_verified_ledger()), s.get("adjudication") or {}
        dec_st = (s.get("approval_decision") or {}).get("status")
        exec_failed = (s.get("execution_result") or {}).get("ok") is False
        system_bypass = (
            bool(s.get("escalated_to_human", False))
            or dec_st in {"rejected", "expired"}
            or exec_failed
        )
        retrieved_chunks = list(ldg.get("chunk_ids", []))
        action_type = str(adj.get("action_type", "none"))
        if system_bypass:
            eff_cited: list[str] = []
            eff_requires_citation = False
        else:
            eff_cited = list(adj.get("cited_chunk_ids", []))
            eff_requires_citation = action_type != "none" or bool(retrieved_chunks)

        raw_trace = s.get("trace_id")
        effective_trace_id = (
            raw_trace.strip()
            if isinstance(raw_trace, str) and raw_trace.strip()
            else f"tr-{uuid.uuid4().hex}"
        )
        res = gr.enforce_output_guardrails(
            draft_text=s.get("draft_private_note", ""),
            cited_chunk_ids=eff_cited,
            retrieved_chunk_ids=retrieved_chunks,
            requires_citation=eff_requires_citation,
            model_id=s.get("model_id", "deterministic-guardrail"),
            policy_version=ldg.get("policy_version") or "v1",
            trace_id=effective_trace_id,
            caller_clearance=s.get("caller_clearance", 1),
        )
        delivery: dict[str, Any]
        if post_private_note_on_finish:
            nk = f"note:{s.get('thread_id', 'unknown')}:{effective_trace_id}"
            try:
                note_res = dict(
                    await write_executor.post_private_note(
                        idempotency_key=nk, content=res.final_private_note
                    )
                )
            except GraphBubbleUp:
                raise
            except Exception as exc:
                logger.warning("Failed to post final private note: %s", type(exc).__name__)
                delivery = {
                    "delivered": False,
                    "idempotency_key": nk,
                    "error_code": type(exc).__name__,
                }
            else:
                if note_res.get("ok") is True:
                    delivery = {
                        "delivered": True,
                        "idempotency_key": nk,
                        "response": note_res,
                    }
                else:
                    err_code = str(
                        note_res.get("error_code") or f"HTTP_{note_res.get('status_code', 'ERROR')}"
                    )
                    logger.warning("Private note delivery returned non-ok response: %s", err_code)
                    delivery = {
                        "delivered": False,
                        "idempotency_key": nk,
                        "error_code": err_code,
                        "response": note_res,
                    }
        else:
            delivery = {"delivered": False, "skipped": True}
        return {
            "trace_id": effective_trace_id,
            "final_private_note": res.final_private_note,
            "content_attributes": res.content_attributes,
            "guardrail_violations": list(res.violations),
            "private_note_delivery": delivery,
        }

    def _r_inv(s: st.DisputeAgentState) -> str:
        if (
            s.get("consecutive_policy_denials", 0) >= st.MAX_CONSECUTIVE_POLICY_DENIALS
            or s.get("structured_retries", 0) >= st.MAX_STRUCTURED_RETRIES
        ):
            return "escalate_fallback"
        done = (
            s.get("investigate_done", False)
            or s.get("investigate_turns", 0) >= st.MAX_INVESTIGATE_TURNS
        )
        return "adjudicate" if done else "investigate"

    def _r_adj(s: st.DisputeAgentState) -> str:
        hit = (
            s.get("consecutive_policy_denials", 0) >= st.MAX_CONSECUTIVE_POLICY_DENIALS
            or s.get("structured_retries", 0) >= st.MAX_STRUCTURED_RETRIES
        )
        if hit:
            return "escalate_fallback"
        if s.get("adjudication") is None:
            return "adjudicate"
        return (
            "execute_action"
            if s.get("risk_level") == "L1" and s.get("required_approvals", 0) == 0
            else "prepare_proposal"
        )

    def _r_prep(s: st.DisputeAgentState) -> str:
        return "escalate_fallback" if s.get("escalated_to_human", False) else "hitl_approval_gate"

    def _r_hitl(s: st.DisputeAgentState) -> str:
        return (
            "execute_action"
            if (s.get("approval_decision") or {}).get("status") == "approved"
            else "handle_rejection"
        )

    b = cast(Any, StateGraph(st.DisputeAgentState))
    for fn in (
        investigate,
        adjudicate,
        prepare_proposal,
        hitl_approval_gate,
        execute_action,
        handle_rejection,
        escalate_fallback,
        output_guardrails,
    ):
        b.add_node(fn.__name__, fn)
    b.add_edge(START, "investigate")
    for src, rfn in (
        ("investigate", _r_inv),
        ("adjudicate", _r_adj),
        ("prepare_proposal", _r_prep),
        ("hitl_approval_gate", _r_hitl),
    ):
        b.add_conditional_edges(src, rfn)
    for node in ("execute_action", "handle_rejection", "escalate_fallback"):
        b.add_edge(node, "output_guardrails")
    b.add_edge("output_guardrails", END)
    return b.compile(checkpointer=checkpointer)


async def inspect_thread_state(graph: Any, config: RunnableConfig) -> ThreadStateInspection:
    """Inspect live thread state (omitting ``checkpoint_id`` to guarantee ``live=True``)."""
    cfg = cast(RunnableConfig, {**dict(config), "configurable": _clean_conf(config)})
    snap = cast(StateSnapshot, await graph.aget_state(cfg))
    errs = tuple(str(t.error) for t in snap.tasks if t.error is not None)
    if snap.metadata is None:
        return ThreadStateInspection("never_run", snap, None, errs)
    if errs:
        return ThreadStateInspection("crashed", snap, None, errs)
    if bool(snap.interrupts):
        return ThreadStateInspection("interrupted", snap, snap.interrupts[0], ())
    if bool(snap.next) or bool(snap.tasks):
        return ThreadStateInspection("in_progress", snap, None, ())
    return ThreadStateInspection("completed", snap, None, ())


async def run_dispute_turn(
    graph: Any,
    initial_state: st.DisputeAgentState | None,
    config: RunnableConfig,
    *,
    recursion_limit: int = st.DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    cfg = cast(RunnableConfig, {**dict(config), "recursion_limit": recursion_limit})
    payload: dict[str, Any] | None
    if initial_state is None:
        payload = None
    else:
        reset_defaults: dict[str, Any] = {
            "investigate_turns": 0,
            "investigate_done": False,
            "phase_reset_applied": False,
            "adjudication": None,
            "risk_level": None,
            "required_approvals": 0,
            "risk_reasons": [],
            "proposal_id": None,
            "proposal_hash": None,
            "proposal_expires_at": None,
            "approval_decision": None,
            "execution_result": None,
            "escalated_to_human": False,
            "escalation_reason": None,
            "draft_private_note": "",
            "final_private_note": "",
            "content_attributes": {},
            "guardrail_violations": [],
            "private_note_delivery": None,
            "verified_ledger": st.empty_verified_ledger(),
        }
        payload = {**reset_defaults, **dict(initial_state)}
        if payload.get("verified_ledger") is None:
            payload["verified_ledger"] = st.empty_verified_ledger()
        raw_trace = payload.get("trace_id")
        if not isinstance(raw_trace, str) or not raw_trace.strip():
            payload["trace_id"] = f"tr-{uuid.uuid4().hex}"
        else:
            payload["trace_id"] = raw_trace.strip()
    return cast(dict[str, Any], await graph.ainvoke(payload, config=cfg, durability="sync"))


async def resume_dispute_turn(
    graph: Any,
    config: RunnableConfig,
    resume_payload: Mapping[str, Any] | None,
    *,
    expected_proposal_id: str | None = None,
    recursion_limit: int = st.DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    if resume_payload is None:
        raise ValueError("resume_payload must not be None; supply a structured decision mapping.")
    insp = await inspect_thread_state(graph, config)
    if insp.status != "interrupted" or insp.pending_interrupt is None:
        raise InvalidResumeStateError(f"Cannot resume thread in status {insp.status!r}.")
    p = insp.pending_interrupt
    if expected_proposal_id is not None:
        pv: Any = p.value
        obs: object = (
            cast(Mapping[str, Any], pv).get("proposal_id") if isinstance(pv, Mapping) else None
        )
        if str(obs) != str(expected_proposal_id):
            raise ValueError(f"Pending proposal_id={obs!r} != expected {expected_proposal_id!r}.")
    conf = {**_clean_conf(config), st.STRICT_RESUME_CONFIG_KEY: True}
    cfg = cast(
        RunnableConfig, {**dict(config), "configurable": conf, "recursion_limit": recursion_limit}
    )
    return cast(
        dict[str, Any],
        await graph.ainvoke(
            Command(resume={p.id: dict(resume_payload)}), config=cfg, durability="sync"
        ),
    )
