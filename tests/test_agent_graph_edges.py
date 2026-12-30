"""Unit regression tests for guardrails, thread inspection, truncation, bounds, and breakers."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict, cast

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Interrupt, PregelTask, StateSnapshot
from pydantic import SecretStr, ValidationError

from finops_agent.agent.graph import (
    AdjudicationDecision,
    InvalidResumeStateError,
    build_dispute_graph,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.agent.guardrails import (
    enforce_output_guardrails,
    validate_all_output_guardrails,
)
from finops_agent.agent.proposals import PersistedProposal, ProposalDraft
from finops_agent.agent.state import DisputeAgentState, make_inbound_message_id
from finops_agent.config import Settings
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.core_banking import (
    PG_BIGINT_MAX,
    PG_BIGINT_SAFE_MIN,
    InvalidStateTransitionError,
)
from finops_agent.mcp.governance import compute_proposal_hash
from finops_agent.mcp.redaction import enforce_output_budget
from finops_agent.worker.queue import FencingError


class _TwoStepState(TypedDict):
    step: int


class _EdgeReadExecutor:
    def __init__(
        self,
        *,
        policy_chunks: list[dict[str, Any]] | None = None,
        long_policy_content: str | None = None,
    ) -> None:
        self._policy_chunks = policy_chunks
        self._long_policy_content = long_policy_content

    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        if self._long_policy_content is not None:
            return {
                "query": "长文本政策",
                "summary": self._long_policy_content,
                "chunks": [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"}],
            }
        chunks = (
            self._policy_chunks
            if self._policy_chunks is not None
            else [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2", "content": "规则"}]
        )
        return {"chunks": chunks}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {
            "found": True,
            "account": {
                "core_account_id": "ACC-1001-ACTIVE",
                "ledger_version": 7,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 200_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"core_account_id": "ACC-1001-ACTIVE", "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"disputes": []}


class _EdgeWriteExecutor:
    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"ok": True, "transaction_id": "TX-EDGE-1"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"ok": True, "message_id": 9101}


class _EdgePersister:
    def __init__(self, settings: Settings, *, raise_exc: Exception | None = None) -> None:
        self._settings = settings
        self._raise_exc = raise_exc

    async def persist(self, draft: ProposalDraft) -> PersistedProposal:
        if self._raise_exc is not None:
            raise self._raise_exc
        prop_hash = compute_proposal_hash(
            secret=self._settings.proposal_hmac_secret,
            account_id=draft.account_id,
            conversation_id=draft.conversation_id,
            core_account_id=draft.core_account_id,
            tool_name=draft.tool_name,
            amount_cents=draft.amount_cents,
            expected_ledger_version=draft.expected_ledger_version,
            merchant_name=draft.merchant_name,
            current_status=draft.current_status,
            target_status=draft.target_status,
        )
        return PersistedProposal(
            proposal_id=uuid.uuid4(),
            proposal_hash=prop_hash,
            risk_level="L2",
            required_approvals=1,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
            reused=False,
            pii_vault_rows_extended=1,
            risk_reasons=("amount_exceeds_l1_max",),
        )


def _settings(max_chars: int = 10_000) -> Settings:
    return Settings(
        proposal_hmac_secret=SecretStr("edge-test-proposal-hmac-secret-32ch"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
        tool_output_inline_max_chars=max_chars,
    )


def _turn_state(thread_id: str, *, msg_id: int) -> DisputeAgentState:
    return {
        "account_id": 1,
        "conversation_id": 99,
        "thread_id": thread_id,
        "caller_clearance": 1,
        "operator_role": "agent_worker",
        "frozen_date_header": "2026-12-30",
        "customer_query": "核查扣款争议",
        "messages": [HumanMessage(id=make_inbound_message_id(1, msg_id), content="核查扣款争议")],
    }


def _inv_account_and_policy(prefix: str) -> LLMResponse:
    return LLMResponse(
        content="查账户和政策",
        model="m",
        provider="p",
        tool_calls=(
            {
                "id": f"{prefix}_acc",
                "name": "get_account_summary",
                "args": {"core_account_id": "ACC-1001-ACTIVE"},
            },
            {"id": f"{prefix}_pol", "name": "search_policies", "args": {"query": "争议调账"}},
        ),
    )


@pytest.mark.asyncio
async def test_p1_3_requires_citation_false_bypass_is_blocked_deterministically() -> None:
    settings = _settings()
    bypass_action_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 15_000,
            "merchant_name": "SHOP",
            "cited_chunk_ids": [],
            "requires_citation": False,
            "draft_note": "已执行调账但故意跳过引用。",
        },
        ensure_ascii=False,
    )
    bypass_none_with_chunks_json = json.dumps(
        {
            "action_type": "none",
            "cited_chunk_ids": [],
            "requires_citation": False,
            "draft_note": "已检索政策但故意不引用。",
        },
        ensure_ascii=False,
    )
    pure_ack_json = json.dumps(
        {
            "action_type": "none",
            "cited_chunk_ids": [],
            "requires_citation": False,
            "draft_note": "已收到您的咨询\uff0c正在安排人工核对。",
        },
        ensure_ascii=False,
    )

    llm1 = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("b1"),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=bypass_action_json, model="m", provider="p"),
        ]
    )
    g1 = build_dispute_graph(
        llm_router=LLMRouter(primary=llm1),
        read_executor=_EdgeReadExecutor(),
        write_executor=_EdgeWriteExecutor(),
        proposal_persister=_EdgePersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    o1 = await run_dispute_turn(
        g1,
        _turn_state("conv:1:cwe-act", msg_id=40),
        {"configurable": {"thread_id": "conv:1:cwe-act"}},
    )
    assert "FIN-OUT-04_EMPTY_CITATION" in o1["guardrail_violations"]
    assert "触发确定性合规护栏拦截" in o1["final_private_note"]

    llm2 = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("b2"),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=bypass_none_with_chunks_json, model="m", provider="p"),
        ]
    )
    g2 = build_dispute_graph(
        llm_router=LLMRouter(primary=llm2),
        read_executor=_EdgeReadExecutor(),
        write_executor=_EdgeWriteExecutor(),
        proposal_persister=_EdgePersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    o2 = await run_dispute_turn(
        g2,
        _turn_state("conv:1:cwe-pol", msg_id=41),
        {"configurable": {"thread_id": "conv:1:cwe-pol"}},
    )
    assert "FIN-OUT-04_EMPTY_CITATION" in o2["guardrail_violations"]

    llm3 = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=pure_ack_json, model="m", provider="p"),
        ]
    )
    g3 = build_dispute_graph(
        llm_router=LLMRouter(primary=llm3),
        read_executor=_EdgeReadExecutor(policy_chunks=[]),
        write_executor=_EdgeWriteExecutor(),
        proposal_persister=_EdgePersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    o3 = await run_dispute_turn(
        g3,
        _turn_state("conv:1:cwe-ok", msg_id=42),
        {"configurable": {"thread_id": "conv:1:cwe-ok"}},
    )
    assert o3["guardrail_violations"] == []
    assert "正在安排人工核对" in o3["final_private_note"]


@pytest.mark.asyncio
async def test_p1_4_inspect_thread_state_crashed_beats_interrupted_and_in_progress() -> None:
    class _StaticSnapshotGraph:
        def __init__(self, snap: StateSnapshot) -> None:
            self._snap = snap

        async def aget_state(self, _cfg: RunnableConfig) -> StateSnapshot:
            return self._snap

    err_and_int = StateSnapshot(
        values={},
        next=("hitl_approval_gate",),
        config={"configurable": {"thread_id": "t-both"}},
        metadata={"step": 2},
        created_at=None,
        parent_config=None,
        tasks=(
            PregelTask(
                id="task-1",
                name="hitl_approval_gate",
                path=("__pregel_pull", "hitl_approval_gate"),
                error=cast(Any, "RuntimeError('boom')"),
                interrupts=(Interrupt(value={"proposal_id": "p-1"}, id="int-1"),),
            ),
        ),
        interrupts=(Interrupt(value={"proposal_id": "p-1"}, id="int-1"),),
    )
    insp_both = await inspect_thread_state(
        _StaticSnapshotGraph(err_and_int), {"configurable": {"thread_id": "t-both"}}
    )
    assert insp_both.status == "crashed"
    assert insp_both.pending_interrupt is None
    assert insp_both.task_errors == ("RuntimeError('boom')",)

    def _inc_step(state: _TwoStepState) -> dict[str, int]:
        return {"step": state["step"] + 1}

    b = cast(Any, StateGraph(_TwoStepState))
    b.add_node("n1", _inc_step)
    b.add_node("n2", _inc_step)
    b.add_edge(START, "n1")
    b.add_edge("n1", "n2")
    b.add_edge("n2", END)
    g = b.compile(checkpointer=MemorySaver(), interrupt_before=["n2"])
    cfg: RunnableConfig = {"configurable": {"thread_id": "t-inprog"}}
    await g.ainvoke({"step": 0}, config=cfg, durability="sync")
    insp_prog = await inspect_thread_state(g, cfg)
    assert insp_prog.status == "in_progress"
    assert insp_prog.snapshot.next == ("n2",)
    with pytest.raises(InvalidResumeStateError, match="in_progress"):
        await resume_dispute_turn(g, cfg, {"status": "approved"})


def test_p1_5_low_clearance_fallback_never_leaks_finops_risk_chunk_ids() -> None:
    res = enforce_output_guardrails(
        draft_text="依据 FINOPS-RISK-001:v1:c0 与 FINOPS-POL-001:v2:c0 处理。",
        model_id="m",
        policy_version="v2",
        trace_id="tr-acl",
        cited_chunk_ids=["FINOPS-RISK-001:v1:c0", "FINOPS-POL-001:v2:c0"],
        retrieved_chunk_ids=["FINOPS-RISK-001:v1:c0", "FINOPS-POL-001:v2:c0"],
        requires_citation=True,
        caller_clearance=1,
    )
    assert res.fallback_applied is True
    assert any("FIN-OUT-04_CLEARANCE_BREACH" in v for v in res.violations)
    assert "FINOPS-RISK-001:v1:c0" not in res.final_private_note
    assert "FINOPS-POL-001:v2:c0" in res.final_private_note
    assert (
        validate_all_output_guardrails(
            output_text=res.final_private_note,
            content_attributes=res.content_attributes,
            cited_chunk_ids=["FINOPS-POL-001:v2:c0"],
            retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
            requires_citation=True,
            caller_clearance=1,
        )
        == []
    )

    only_risk = enforce_output_guardrails(
        draft_text="依据 FINOPS-RISK-999:v1:c0 处理。",
        model_id="m",
        policy_version="v1",
        trace_id="tr-acl-2",
        cited_chunk_ids=["FINOPS-RISK-999:v1:c0"],
        retrieved_chunk_ids=["FINOPS-RISK-999:v1:c0"],
        requires_citation=True,
        caller_clearance=2,
    )
    assert "FINOPS-RISK-" not in only_risk.final_private_note
    assert (
        validate_all_output_guardrails(
            output_text=only_risk.final_private_note,
            content_attributes=only_risk.content_attributes,
            cited_chunk_ids=[],
            retrieved_chunk_ids=[],
            requires_citation=False,
            caller_clearance=2,
        )
        == []
    )


@pytest.mark.asyncio
async def test_p1_6_investigate_chinese_truncation_within_budget_and_pii_safe() -> None:
    cap = 1000
    settings = _settings(max_chars=cap)
    # Place PII:ID_CARD_1 across best_cut=883 inside Chinese text so fallback snaps before "PII:".
    long_cn = ("中文争议政策条款说明" * 78) + "PII:ID_CARD_1" + ("后续补充条款说明文字" * 200)
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="查政策",
                model="m",
                provider="p",
                tool_calls=(
                    {"id": "tc_cn", "name": "search_policies", "args": {"query": "长文本"}},
                ),
            ),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(
                content=json.dumps(
                    {
                        "action_type": "none",
                        "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
                        "draft_note": "已依据 FINOPS-POL-001:v2:c0 核验。",
                    },
                    ensure_ascii=False,
                ),
                model="m",
                provider="p",
            ),
        ]
    )
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_EdgeReadExecutor(long_policy_content=long_cn),
        write_executor=_EdgeWriteExecutor(),
        proposal_persister=_EdgePersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    await run_dispute_turn(
        graph,
        _turn_state("conv:1:cn-trunc", msg_id=50),
        {"configurable": {"thread_id": "conv:1:cn-trunc"}},
    )
    tool_msgs = [m for m in fake_llm.calls[1]["messages"] if m.role == "tool"]
    assert len(tool_msgs) == 1
    body = tool_msgs[0].content
    assert len(body) <= cap
    parsed = json.loads(body)
    assert parsed["truncated"] is True
    preview = str(parsed.get("preview", body))
    assert "PII:ID_CARD_1" not in preview
    assert "PII:" not in preview
    assert not re.search(r"PII:(?!(?:ID_CARD|BANK_CARD|PHONE|EMAIL|PERSON|ACCT_NO)_\d+)", preview)
    empty_out = enforce_output_budget({}, tool_name="search_policies", max_chars=cap)
    assert empty_out == {
        "output": "(search_policies completed with no output)",
        "truncated": False,
    }


@pytest.mark.asyncio
async def test_p2_1_bigint_bounds_and_prepare_proposal_exception_handling() -> None:
    with pytest.raises(ValidationError):
        AdjudicationDecision.model_validate(
            {
                "action_type": "issue_dispute_adjustment",
                "amount_cents": PG_BIGINT_SAFE_MIN - 1,
                "draft_note": "overflow low",
            }
        )
    with pytest.raises(ValidationError):
        AdjudicationDecision.model_validate(
            {
                "action_type": "issue_dispute_adjustment",
                "amount_cents": PG_BIGINT_MAX + 1,
                "draft_note": "overflow high",
            }
        )

    settings = _settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 120_000,
            "merchant_name": "M",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "L2",
        }
    )

    for exc in (ValueError("bad_tier"), InvalidStateTransitionError("closed->active")):
        llm = DeterministicFakeChatModel(
            script=[
                _inv_account_and_policy("p21"),
                LLMResponse(content="done", model="m", provider="p"),
                LLMResponse(content=l2_json, model="m", provider="p"),
            ]
        )
        g = build_dispute_graph(
            llm_router=LLMRouter(primary=llm),
            read_executor=_EdgeReadExecutor(),
            write_executor=_EdgeWriteExecutor(),
            proposal_persister=_EdgePersister(settings, raise_exc=exc),
            settings=settings,
            checkpointer=MemorySaver(),
        )
        out = await run_dispute_turn(
            g,
            _turn_state(f"conv:1:esc-{type(exc).__name__}", msg_id=60),
            {"configurable": {"thread_id": f"conv:1:esc-{type(exc).__name__}"}},
        )
        assert out["escalated_to_human"] is True
        assert out["consecutive_policy_denials"] == 1

    for fatal in (FencingError("stale_epoch"), ConnectionError("db_down")):
        llm_f = DeterministicFakeChatModel(
            script=[
                _inv_account_and_policy("p21f"),
                LLMResponse(content="done", model="m", provider="p"),
                LLMResponse(content=l2_json, model="m", provider="p"),
            ]
        )
        g_f = build_dispute_graph(
            llm_router=LLMRouter(primary=llm_f),
            read_executor=_EdgeReadExecutor(),
            write_executor=_EdgeWriteExecutor(),
            proposal_persister=_EdgePersister(settings, raise_exc=fatal),
            settings=settings,
            checkpointer=MemorySaver(),
        )
        with pytest.raises(type(fatal)):
            await run_dispute_turn(
                g_f,
                _turn_state(f"conv:1:fatal-{type(fatal).__name__}", msg_id=61),
                {"configurable": {"thread_id": f"conv:1:fatal-{type(fatal).__name__}"}},
            )


@pytest.mark.asyncio
async def test_p2_3_structured_retries_monotonic_across_interrupt_and_short_circuits() -> None:
    settings = _settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 120_000,
            "merchant_name": "M1",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已核验 FINOPS-POL-001:v2:c0\uff0cL2 调账完成。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("m1"),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content="bad-json-1", model="m", provider="p"),
            LLMResponse(content="bad-json-2", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
            LLMResponse(content="t2 done", model="m", provider="p"),
            LLMResponse(content="bad-json-3", model="m", provider="p"),
        ]
    )
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_EdgeReadExecutor(),
        write_executor=_EdgeWriteExecutor(),
        proposal_persister=_EdgePersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:mono-breaker"}}

    await run_dispute_turn(graph, _turn_state("conv:1:mono-breaker", msg_id=80), cfg)
    resumed = await resume_dispute_turn(graph, cfg, {"status": "approved", "operator_ids": ["op1"]})
    assert resumed["structured_retries"] == 2

    t2 = await run_dispute_turn(graph, _turn_state("conv:1:mono-breaker", msg_id=81), cfg)
    assert t2["structured_retries"] == 3
    assert t2["escalated_to_human"] is True
    assert t2["escalation_reason"] == "structured_retries_circuit"
    calls_after_t2 = len(fake_llm.calls)

    t3 = await run_dispute_turn(graph, _turn_state("conv:1:mono-breaker", msg_id=82), cfg)
    assert t3["escalated_to_human"] is True
    assert t3["escalation_reason"] == "structured_retries_circuit"
    assert len(fake_llm.calls) == calls_after_t2
