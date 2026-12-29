"""Unit regression tests for cross-turn state reset, execution failures, and note delivery."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr

from finops_agent.agent.graph import (
    build_dispute_graph,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.agent.guardrails import EXPLICIT_AI_HEADER
from finops_agent.agent.proposals import (
    DEFAULT_ADJUSTMENT_MERCHANT_NAME,
    PersistedProposal,
    ProposalDraft,
)
from finops_agent.agent.state import DisputeAgentState, make_inbound_message_id
from finops_agent.config import Settings
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.governance import compute_proposal_hash


class _TurnReadExecutor:
    def __init__(
        self,
        *,
        ledger_versions: list[int] | None = None,
        policy_chunks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._versions = list(ledger_versions or [7])
        self._policy_chunks = policy_chunks

    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("search_policies", dict(kwargs)))
        chunks = (
            self._policy_chunks
            if self._policy_chunks is not None
            else [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2", "content": "规则"}]
        )
        return {"chunks": chunks}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("get_account_summary", dict(kwargs)))
        ver = self._versions.pop(0) if len(self._versions) > 1 else self._versions[0]
        return {
            "found": True,
            "account": {
                "core_account_id": "ACC-1001-ACTIVE",
                "ledger_version": ver,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 200_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("list_transactions", dict(kwargs)))
        return {"core_account_id": "ACC-1001-ACTIVE", "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(("get_dispute_status", dict(kwargs)))
        return {"disputes": []}


class _TurnWriteExecutor:
    def __init__(
        self,
        *,
        adjustment_response: Mapping[str, Any] | None = None,
        note_response: Mapping[str, Any] | None = None,
        note_error: Exception | None = None,
    ) -> None:
        self.adjustments: list[dict[str, Any]] = []
        self.status_updates: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []
        self._adj_resp = dict(adjustment_response) if adjustment_response is not None else None
        self._note_resp = dict(note_response) if note_response is not None else None
        self._note_err = note_error

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        self.adjustments.append(dict(kwargs))
        if self._adj_resp is not None:
            return dict(self._adj_resp)
        return {"ok": True, "transaction_id": f"TX-ADJ-{len(self.adjustments)}"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        self.status_updates.append(dict(kwargs))
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(dict(kwargs))
        if self._note_err is not None:
            raise self._note_err
        if self._note_resp is not None:
            return dict(self._note_resp)
        return {"ok": True, "message_id": 9000 + len(self.notes)}


class _TurnPersister:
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


def _settings() -> Settings:
    return Settings(
        proposal_hmac_secret=SecretStr("cross-turn-proposal-hmac-secret-32b"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )


def _turn_state(
    thread_id: str,
    *,
    msg_id: int,
    query: str = "核查扣款争议",
    trace_id: str | None = None,
) -> DisputeAgentState:
    state: DisputeAgentState = {
        "account_id": 1,
        "conversation_id": 99,
        "thread_id": thread_id,
        "caller_clearance": 1,
        "operator_role": "agent_worker",
        "frozen_date_header": "2026-12-30",
        "customer_query": query,
        "messages": [HumanMessage(id=make_inbound_message_id(1, msg_id), content=query)],
    }
    if trace_id is not None:
        state["trace_id"] = trace_id
    return state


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
async def test_p0_1_turn1_l2_rejected_then_turn2_l1_clears_proposal_and_ledger_version() -> None:
    settings = _settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 120_000,
            "merchant_name": "MERCH_A",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "L2 提案草稿。",
        },
        ensure_ascii=False,
    )
    l1_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 20_000,
            "merchant_name": "MERCH_B",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已核验政策 FINOPS-POL-001:v2:c0\uff0c提交 L1 小额调账。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("t1"),
            LLMResponse(content="t1 done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
            _inv_account_and_policy("t2"),
            LLMResponse(content="t2 done", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
        ]
    )
    read_ex = _TurnReadExecutor(ledger_versions=[7, 8])
    write_ex = _TurnWriteExecutor()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=read_ex,
        write_executor=write_ex,
        proposal_persister=_TurnPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:p0-rej-l1"}}

    await run_dispute_turn(graph, _turn_state("conv:1:p0-rej-l1", msg_id=1, trace_id="tr-1"), cfg)
    t1_out = await resume_dispute_turn(graph, cfg, {"status": "rejected", "reason": "no_proof"})
    assert t1_out["approval_decision"] == {"status": "rejected", "reason": "no_proof"}
    assert len(write_ex.adjustments) == 0

    t2_out = await run_dispute_turn(
        graph, _turn_state("conv:1:p0-rej-l1", msg_id=2, trace_id="tr-2"), cfg
    )
    assert len(write_ex.adjustments) == 1
    adj_call = write_ex.adjustments[0]
    assert adj_call["proposal_id"] is None
    assert adj_call["proposal_hash"] is None
    assert adj_call["expected_ledger_version"] == 8
    assert adj_call["idempotency_key"] == "act:conv:1:p0-rej-l1:l1:tr-2:issue_dispute_adjustment"
    assert t2_out["approval_decision"] is None
    assert t2_out["private_note_delivery"] is not None
    assert t2_out["private_note_delivery"]["delivered"] is True


@pytest.mark.asyncio
async def test_p0_1_turn1_escalated_then_turn2_l2_pauses_at_interrupt_without_orphan() -> None:
    settings = _settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "L2 调账待审。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
            _inv_account_and_policy("t2"),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
        ]
    )
    persister = _TurnPersister(settings)
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_TurnReadExecutor(),
        write_executor=_TurnWriteExecutor(),
        proposal_persister=persister,
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:p0-esc-l2"}}

    t1 = await run_dispute_turn(
        graph, _turn_state("conv:1:p0-esc-l2", msg_id=10, trace_id="tr-e1"), cfg
    )
    assert t1["escalated_to_human"] is True
    assert len(persister.calls) == 0

    await run_dispute_turn(graph, _turn_state("conv:1:p0-esc-l2", msg_id=11, trace_id="tr-e2"), cfg)
    insp = await inspect_thread_state(graph, cfg)
    assert insp.status == "interrupted"
    assert insp.pending_interrupt is not None
    assert len(persister.calls) == 1
    assert persister.calls[0].merchant_name == DEFAULT_ADJUSTMENT_MERCHANT_NAME


@pytest.mark.asyncio
async def test_p0_1_two_l1_turns_unique_idempotency_and_turn2_after_4_investigate_turns() -> None:
    settings = _settings()
    l1_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 10_000,
            "merchant_name": "   ",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已核验 FINOPS-POL-001:v2:c0\uff0c执行 L1 调账。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("r1"),
            _inv_account_and_policy("r2"),
            _inv_account_and_policy("r3"),
            _inv_account_and_policy("r4"),
            LLMResponse(content=l1_json, model="m", provider="p"),
            _inv_account_and_policy("t2"),
            LLMResponse(content="t2 done", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
        ]
    )
    read_ex = _TurnReadExecutor(ledger_versions=[1, 2, 3, 4, 5])
    write_ex = _TurnWriteExecutor()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=read_ex,
        write_executor=write_ex,
        proposal_persister=_TurnPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    cfg: RunnableConfig = {"configurable": {"thread_id": "conv:1:p0-dual-l1"}}

    t1 = await run_dispute_turn(graph, _turn_state("conv:1:p0-dual-l1", msg_id=20), cfg)
    assert t1["investigate_turns"] == 4
    t2 = await run_dispute_turn(graph, _turn_state("conv:1:p0-dual-l1", msg_id=21), cfg)
    assert t2["investigate_turns"] == 2
    assert len(write_ex.adjustments) == 2
    assert write_ex.adjustments[0]["idempotency_key"] != write_ex.adjustments[1]["idempotency_key"]
    assert write_ex.adjustments[0]["merchant_name"] == DEFAULT_ADJUSTMENT_MERCHANT_NAME
    assert write_ex.adjustments[1]["merchant_name"] == DEFAULT_ADJUSTMENT_MERCHANT_NAME
    assert write_ex.adjustments[1]["expected_ledger_version"] == 5
    assert t1["trace_id"] != t2["trace_id"]
    assert t2["content_attributes"]["trace_id"] == t2["trace_id"]
    assert write_ex.notes[1]["idempotency_key"] == f"note:conv:1:p0-dual-l1:{t2['trace_id']}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("resp", "expected_code"),
    [
        ({"ok": False, "status_code": 409, "error_code": "LEDGER_CONFLICT"}, "LEDGER_CONFLICT"),
        ({"ok": False, "status_code": 503, "error_code": "EMERGENCY_STOP"}, "EMERGENCY_STOP"),
        (
            {"ok": False, "status_code": 409, "error_code": "IDEMPOTENCY_CONFLICT"},
            "IDEMPOTENCY_CONFLICT",
        ),
    ],
)
async def test_p1_2_execute_action_overrides_optimistic_draft_on_all_ok_false(
    resp: dict[str, Any], expected_code: str
) -> None:
    settings = _settings()
    l1_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 20_000,
            "merchant_name": "SHOP",
            "cited_chunk_ids": [],
            "draft_note": "调账已成功入账到您的账户。",
        },
        ensure_ascii=False,
    )
    fake_llm = DeterministicFakeChatModel(
        script=[
            _inv_account_and_policy("f1"),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
        ]
    )
    write_ex = _TurnWriteExecutor(adjustment_response=resp)
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=fake_llm),
        read_executor=_TurnReadExecutor(),
        write_executor=write_ex,
        proposal_persister=_TurnPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    out = await run_dispute_turn(
        graph,
        _turn_state(f"conv:1:fail-{expected_code}", msg_id=30, trace_id=f"tr-{expected_code}"),
        {"configurable": {"thread_id": f"conv:1:fail-{expected_code}"}},
    )
    assert out["execution_result"]["ok"] is False
    assert out["execution_result"]["failed"] is True
    assert expected_code in out["final_private_note"]
    assert "未入账" in out["final_private_note"]
    assert "调账已成功入账" not in out["final_private_note"]
    assert out["final_private_note"].startswith(EXPLICIT_AI_HEADER)
    assert out["guardrail_violations"] == []


@pytest.mark.asyncio
async def test_p2_2_private_note_delivery_tracks_non_ok_and_exception() -> None:
    settings = _settings()
    ok_json = json.dumps(
        {"action_type": "none", "cited_chunk_ids": [], "draft_note": "已受理并将由专席跟进。"},
        ensure_ascii=False,
    )
    g1 = build_dispute_graph(
        llm_router=LLMRouter(
            primary=DeterministicFakeChatModel(
                script=[
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=ok_json, model="m", provider="p"),
                ]
            )
        ),
        read_executor=_TurnReadExecutor(policy_chunks=[]),
        write_executor=_TurnWriteExecutor(
            note_response={"ok": False, "status_code": 503, "error_code": "CHATWOOT_DOWN"}
        ),
        proposal_persister=_TurnPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    o1 = await run_dispute_turn(
        g1,
        _turn_state("conv:1:note-503", msg_id=70),
        {"configurable": {"thread_id": "conv:1:note-503"}},
    )
    assert o1["private_note_delivery"]["delivered"] is False
    assert o1["private_note_delivery"]["error_code"] == "CHATWOOT_DOWN"

    g2 = build_dispute_graph(
        llm_router=LLMRouter(
            primary=DeterministicFakeChatModel(
                script=[
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=ok_json, model="m", provider="p"),
                ]
            )
        ),
        read_executor=_TurnReadExecutor(policy_chunks=[]),
        write_executor=_TurnWriteExecutor(note_error=RuntimeError("network_reset")),
        proposal_persister=_TurnPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    o2 = await run_dispute_turn(
        g2,
        _turn_state("conv:1:note-err", msg_id=71),
        {"configurable": {"thread_id": "conv:1:note-err"}},
    )
    assert o2["private_note_delivery"]["delivered"] is False
    assert o2["private_note_delivery"]["error_code"] == "RuntimeError"
