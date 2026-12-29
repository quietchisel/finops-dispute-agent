"""Unit tests for the LangGraph HITL dispute graph, Phase Reset, interrupt replay, and breakers."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, TypedDict, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphInterrupt, GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Interrupt
from pydantic import SecretStr

from finops_agent.agent.graph import (
    READ_TOOL_SCHEMAS,
    InvalidResumeStateError,
    build_dispute_graph,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.agent.guardrails import EXPLICIT_AI_HEADER, GB_45438_STANDARD
from finops_agent.agent.proposals import PersistedProposal, ProposalDraft
from finops_agent.agent.state import (
    DEFAULT_RECURSION_LIMIT,
    DisputeAgentState,
    make_inbound_message_id,
)
from finops_agent.config import Settings
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.governance import compute_proposal_hash


class _CrashState(TypedDict):
    v: int


class _LoopState(TypedDict):
    steps: int
    target: int


class _FakeReadExecutor:
    def __init__(self, *, raise_interrupt_on_summary: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._raise_interrupt = raise_interrupt_on_summary

    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("search_policies", dict(kwargs)))
        return {
            "chunks": [
                {
                    "chunk_id": "FINOPS-POL-001:v2:c0",
                    "policy_version": "v2",
                    "content": "小额争议按 L1-L3 规则执行。",
                }
            ]
        }

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("get_account_summary", dict(kwargs)))
        if self._raise_interrupt:
            raise GraphInterrupt((Interrupt(value={"reason": "simulated_read_interrupt"}),))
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
        self.calls.append(("list_transactions", dict(kwargs)))
        return {
            "core_account_id": "ACC-1001-ACTIVE",
            "transactions": [{"transaction_id": "TX-101", "amount_cents": -30_000}],
        }

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("get_dispute_status", dict(kwargs)))
        return {"disputes": [{"dispute_id": "DSP-1", "core_account_id": "ACC-1001-ACTIVE"}]}


class _FakeWriteExecutor:
    def __init__(self) -> None:
        self.adjustments: list[dict[str, Any]] = []
        self.status_updates: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        self.adjustments.append(dict(kwargs))
        return {"ok": True, "transaction_id": "TX-ADJ-1"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        self.status_updates.append(dict(kwargs))
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(dict(kwargs))
        return {"ok": True, "message_id": 9001}


class _InMemoryProposalPersister:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.calls: list[ProposalDraft] = []

    async def persist(self, draft: ProposalDraft) -> PersistedProposal:
        self.calls.append(draft)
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
        risk = "L3" if abs(draft.amount_cents) > self._settings.hitl_l2_max_amount_cents else "L2"
        req = 2 if risk == "L3" else 1
        return PersistedProposal(
            proposal_id=uuid.uuid4(),
            proposal_hash=prop_hash,
            risk_level=risk,
            required_approvals=req,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
            reused=False,
            pii_vault_rows_extended=1,
            risk_reasons=("amount_exceeds_l1_max",),
        )


def _test_settings() -> Settings:
    return Settings(
        proposal_hmac_secret=SecretStr("unit-test-proposal-hmac-secret-32chars"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )


def _initial_state(thread_id: str, query: str = "商户重复扣款申请核查") -> DisputeAgentState:
    return {
        "account_id": 1,
        "conversation_id": 42,
        "thread_id": thread_id,
        "trace_id": f"trace-{thread_id}",
        "caller_clearance": 1,
        "operator_role": "agent_worker",
        "frozen_date_header": "2026-12-30",
        "customer_query": query,
        "messages": [HumanMessage(id=make_inbound_message_id(1, 1001), content=query)],
    }


@pytest.mark.asyncio
async def test_l1_investigate_phase_reset_adjudicate_and_auto_execute() -> None:
    settings = _test_settings()
    adjudication_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 30_000,
            "merchant_name": "ACME_SHOP",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "requires_citation": True,
            "draft_note": "已核验账本与政策 FINOPS-POL-001:v2:c0\uff0c按 L1 规则提交 300.00 元调账。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="查询账户与政策",
                model="DeepSeek-V4.1-Flash",
                provider="deepseek",
                tool_calls=(
                    {
                        "id": "tc_1",
                        "name": "get_account_summary",
                        "args": {"core_account_id": "ACC-1001-ACTIVE"},
                    },
                    {
                        "id": "tc_2",
                        "name": "search_policies",
                        "args": {"query": "重复扣款", "top_k": 5},
                    },
                ),
            ),
            LLMResponse(content="调查完成", model="DeepSeek-V4.1-Flash", provider="deepseek"),
            LLMResponse(
                content=adjudication_json, model="DeepSeek-V4.1-Flash", provider="deepseek"
            ),
        ]
    )
    read_ex, write_ex = _FakeReadExecutor(), _FakeWriteExecutor()
    persister = _InMemoryProposalPersister(settings)
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=read_ex,
        write_executor=write_ex,
        proposal_persister=persister,
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:42-l1"}}

    # Before first run, inspect_thread_state reports never_run.
    pre = await inspect_thread_state(graph, cfg)
    assert pre.status == "never_run"

    out = await run_dispute_turn(graph, _initial_state("conv:1:42-l1"), cfg)

    # Investigate bound ONLY the 4 read-only tools; adjudicate bound ZERO tools and received Phase Reset.
    assert [t["name"] for t in fake_llm.calls[0]["tools"]] == [t["name"] for t in READ_TOOL_SCHEMAS]
    adjudicate_call = fake_llm.calls[2]
    assert adjudicate_call["tools"] is None
    assert len(adjudicate_call["messages"]) == 2
    assert adjudicate_call["messages"][0].role == "system"
    assert adjudicate_call["messages"][1].role == "user"
    assert "ACC-1001-ACTIVE" in adjudicate_call["messages"][1].content
    assert out["phase_reset_applied"] is True
    assert not any(isinstance(m, (AIMessage, ToolMessage)) for m in out["messages"])

    # L1 bypassed HITL persister and executed core write using verified_ledger facts.
    assert len(persister.calls) == 0
    assert len(write_ex.adjustments) == 1
    assert write_ex.adjustments[0]["core_account_id"] == "ACC-1001-ACTIVE"
    assert write_ex.adjustments[0]["expected_ledger_version"] == 7
    assert write_ex.adjustments[0]["amount_cents"] == 30_000
    assert out["final_private_note"].startswith(EXPLICIT_AI_HEADER)
    assert out["content_attributes"]["ai_generated"] is True
    assert out["content_attributes"]["standard"] == GB_45438_STANDARD
    assert len(write_ex.notes) == 1

    post = await inspect_thread_state(graph, cfg)
    assert post.status == "completed"


@pytest.mark.asyncio
async def test_l2_hitl_zero_side_effect_interrupt_and_resume_no_duplicate_proposal() -> None:
    settings = _test_settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 120_000,
            "merchant_name": "LUX_MERCHANT",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "requires_citation": True,
            "draft_note": "已核验账本与政策 FINOPS-POL-001:v2:c0\uff0c1200.00 元调账已完成复核执行。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="查账户和政策",
                model="DeepSeek-V4.1-Flash",
                provider="deepseek",
                tool_calls=(
                    {
                        "id": "tc_a",
                        "name": "get_account_summary",
                        "args": {"core_account_id": "ACC-1001-ACTIVE"},
                    },
                    {"id": "tc_b", "name": "search_policies", "args": {"query": "大额调账"}},
                ),
            ),
            LLMResponse(content="调查完成", model="DeepSeek-V4.1-Flash", provider="deepseek"),
            LLMResponse(content=l2_json, model="DeepSeek-V4.1-Flash", provider="deepseek"),
        ]
    )
    read_ex, write_ex = _FakeReadExecutor(), _FakeWriteExecutor()
    persister = _InMemoryProposalPersister(settings)
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=read_ex,
        write_executor=write_ex,
        proposal_persister=persister,
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:42-l2"}}

    await run_dispute_turn(graph, _initial_state("conv:1:42-l2"), cfg)

    # Suspended cleanly at hitl_approval_gate: proposal persisted ONCE, zero core writes.
    insp = await inspect_thread_state(graph, cfg)
    assert insp.status == "interrupted"
    assert insp.pending_interrupt is not None
    assert len(persister.calls) == 1
    assert len(write_ex.adjustments) == 0

    proposal_id = str(insp.pending_interrupt.value["proposal_id"])

    # Reject resume=None explicitly.
    with pytest.raises(ValueError, match="must not be None"):
        await resume_dispute_turn(graph, cfg, None)

    # Resume with approval: hitl_approval_gate replays, prepare_proposal MUST NOT re-run.
    resumed = await resume_dispute_turn(
        graph,
        cfg,
        {"status": "approved", "operator_ids": ["op-1"]},
        expected_proposal_id=proposal_id,
    )
    assert len(persister.calls) == 1
    assert len(write_ex.adjustments) == 1
    assert write_ex.adjustments[0]["proposal_id"] == proposal_id
    assert resumed["final_private_note"].startswith(EXPLICIT_AI_HEADER)

    final_insp = await inspect_thread_state(graph, cfg)
    assert final_insp.status == "completed"

    # Re-resuming a completed thread fails closed.
    with pytest.raises(InvalidResumeStateError):
        await resume_dispute_turn(graph, cfg, {"status": "approved"})


@pytest.mark.asyncio
async def test_l2_hitl_rejection_executes_zero_core_writes() -> None:
    settings = _test_settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "M1",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "requires_citation": True,
            "draft_note": "待审批草稿。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="",
                model="m",
                provider="p",
                tool_calls=(
                    {
                        "id": "tc_1",
                        "name": "get_account_summary",
                        "args": {"core_account_id": "ACC-1001-ACTIVE"},
                    },
                ),
            ),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
        ]
    )
    write_ex = _FakeWriteExecutor()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_FakeReadExecutor(),
        write_executor=write_ex,
        proposal_persister=_InMemoryProposalPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:42-rej"}}
    await run_dispute_turn(graph, _initial_state("conv:1:42-rej"), cfg)
    out = await resume_dispute_turn(
        graph, cfg, {"status": "rejected", "reason": "insufficient_evidence"}
    )
    assert len(write_ex.adjustments) == 0
    assert out["execution_result"] == {"ok": False, "status": "rejected"}
    assert "未执行任何资金调账" in out["final_private_note"]
    assert out["final_private_note"].startswith(EXPLICIT_AI_HEADER)


@pytest.mark.asyncio
async def test_graph_bubble_up_not_swallowed_and_crashed_str_task_error_detection() -> None:
    settings = _test_settings()
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="",
                model="m",
                provider="p",
                tool_calls=(
                    {
                        "id": "tc_int",
                        "name": "get_account_summary",
                        "args": {"core_account_id": "ACC-1"},
                    },
                ),
            )
        ]
    )
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_FakeReadExecutor(raise_interrupt_on_summary=True),
        write_executor=_FakeWriteExecutor(),
        proposal_persister=_InMemoryProposalPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:bubble"}}
    # GraphInterrupt raised inside investigate propagates to Pregel instead of being caught as Exception.
    await run_dispute_turn(graph, _initial_state("conv:1:bubble"), cfg)
    bubble_insp = await inspect_thread_state(graph, cfg)
    assert bubble_insp.status == "interrupted"
    assert bubble_insp.pending_interrupt is not None
    assert bubble_insp.pending_interrupt.value == {"reason": "simulated_read_interrupt"}
    assert len(fake_llm.calls) == 1
    # Verify crashed state with str-typed task.error on a crashing StateGraph.

    def _boom(_state: _CrashState) -> dict[str, Any]:
        raise ValueError("simulated_crash_boom")

    crash_builder = cast(Any, StateGraph(_CrashState))
    crash_builder.add_node("boom", _boom)
    crash_builder.add_edge(START, "boom")
    crash_builder.add_edge("boom", END)
    crash_graph = crash_builder.compile(checkpointer=MemorySaver())
    crash_cfg: RunnableConfig = {"configurable": {"thread_id": "crash-thread-1"}}
    with pytest.raises(ValueError, match="simulated_crash_boom"):
        await crash_graph.ainvoke({"v": 1}, config=crash_cfg, durability="sync")

    insp = await inspect_thread_state(crash_graph, crash_cfg)
    assert insp.status == "crashed"
    assert insp.snapshot.tasks and isinstance(insp.snapshot.tasks[0].error, str)
    assert any("simulated_crash_boom" in e for e in insp.task_errors)


@pytest.mark.asyncio
async def test_circuit_breakers_never_reset_and_escalate_safely() -> None:
    settings = _test_settings()
    # Case 1: 3 consecutive invalid JSON outputs in adjudicate -> structured_retries == 3 -> escalate.
    bad_json_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content="not-valid-json-1", model="m", provider="p"),
            LLMResponse(content="not-valid-json-2", model="m", provider="p"),
            LLMResponse(content="not-valid-json-3", model="m", provider="p"),
        ]
    )
    write_ex = _FakeWriteExecutor()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=bad_json_llm),
        read_executor=_FakeReadExecutor(),
        write_executor=write_ex,
        proposal_persister=_InMemoryProposalPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    out = await run_dispute_turn(
        graph,
        _initial_state("conv:1:breaker-json"),
        {"configurable": {"thread_id": "conv:1:breaker-json"}},
    )
    assert out["structured_retries"] == 3
    assert out["escalated_to_human"] is True
    assert out["escalation_reason"] == "structured_retries_circuit"
    assert len(write_ex.adjustments) == 0

    # Case 2: 3 unauthorized write tool calls in investigate -> consecutive_policy_denials == 3 -> escalate.
    unauth_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="",
                model="m",
                provider="p",
                tool_calls=(
                    {"id": "bad_1", "name": "issue_dispute_adjustment", "args": {}},
                    {"id": "bad_2", "name": "update_account_status", "args": {}},
                    {"id": "bad_3", "name": "drop_database", "args": {}},
                ),
            ),
        ]
    )
    write_ex_2 = _FakeWriteExecutor()
    graph_2 = build_dispute_graph(
        llm_router=LLMRouter(primary=unauth_llm),
        read_executor=_FakeReadExecutor(),
        write_executor=write_ex_2,
        proposal_persister=_InMemoryProposalPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    out_2 = await run_dispute_turn(
        graph_2,
        _initial_state("conv:1:breaker-deny"),
        {"configurable": {"thread_id": "conv:1:breaker-deny"}},
    )
    assert out_2["consecutive_policy_denials"] == 3
    assert out_2["escalated_to_human"] is True
    assert out_2["escalation_reason"] == "consecutive_policy_denials_circuit"
    assert len(write_ex_2.adjustments) == 0


@pytest.mark.asyncio
async def test_recursion_limit_24_allows_23_user_supersteps_and_fails_on_24th() -> None:
    def _inc(state: _LoopState) -> dict[str, int]:
        return {"steps": state["steps"] + 1}

    def _route(state: _LoopState) -> str:
        return END if state["steps"] >= state["target"] else "inc"

    builder = cast(Any, StateGraph(_LoopState))
    builder.add_node("inc", _inc)
    builder.add_edge(START, "inc")
    builder.add_conditional_edges("inc", _route, {"inc": "inc", END: END})
    compiled = builder.compile(checkpointer=MemorySaver())

    ok_res = await compiled.ainvoke(
        {"steps": 0, "target": 23},
        config={
            "configurable": {"thread_id": "rec-23"},
            "recursion_limit": DEFAULT_RECURSION_LIMIT,
        },
        durability="sync",
    )
    assert ok_res["steps"] == 23

    with pytest.raises(GraphRecursionError):
        await compiled.ainvoke(
            {"steps": 0, "target": 24},
            config={
                "configurable": {"thread_id": "rec-24"},
                "recursion_limit": DEFAULT_RECURSION_LIMIT,
            },
            durability="sync",
        )
