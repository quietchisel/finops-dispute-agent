"""Unit tests for agent state, orphan tool-call repair, prompts, and FIN-OUT-01..05 guardrails."""

from __future__ import annotations

import importlib
import warnings
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from finops_agent.agent.guardrails import (
    ADJUDICATE_SYSTEM_PROMPT,
    EXPLICIT_AI_HEADER,
    GB_45438_STANDARD,
    INVESTIGATE_SYSTEM_PROMPT,
    ORPHAN_TOOL_REPAIR_CONTENT,
    build_gb45438_content_attributes,
    build_static_system_prompt,
    enforce_output_guardrails,
    repair_orphan_tool_calls,
    validate_all_output_guardrails,
    validate_fin_out_01,
    validate_fin_out_02,
    validate_fin_out_03,
    validate_fin_out_04,
    validate_fin_out_05,
)
from finops_agent.agent.state import (
    STRICT_RESUME_CONFIG_KEY,
    empty_verified_ledger,
    format_cents_decimal,
    make_inbound_message_id,
    make_orphan_repair_message_id,
    make_tool_message_id,
    record_read_tool_facts,
    reduce_dispute_messages,
)


def test_strict_resume_config_key_matches_langgraph_internal_constant_without_warning() -> None:
    internal_consts = importlib.import_module("langgraph._internal._constants")
    expected_key = cast(str, internal_consts.CONFIG_KEY_STRICT_RESUME)
    assert expected_key == STRICT_RESUME_CONFIG_KEY
    assert STRICT_RESUME_CONFIG_KEY == "__pregel_strict_resume"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        from finops_agent.agent import state as _state_mod

        assert expected_key == _state_mod.STRICT_RESUME_CONFIG_KEY
    assert not any("Deprecated" in str(w.category.__name__) for w in caught)


def test_repair_orphan_tool_calls_at_tail_is_deterministic_and_idempotent() -> None:
    msgs = [
        HumanMessage(id=make_inbound_message_id(1, 100), content="查询异常扣款"),
        AIMessage(
            id="ai:investigate:1",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "get_account_summary",
                    "args": {"core_account_id": "ACC-1"},
                },
                {"id": "call_2", "name": "list_transactions", "args": {"core_account_id": "ACC-1"}},
            ],
        ),
        ToolMessage(
            id=make_tool_message_id("call_1"),
            tool_call_id="call_1",
            name="get_account_summary",
            content='{"found":true}',
        ),
    ]

    result = repair_orphan_tool_calls(msgs)
    assert result.repaired_tool_call_ids == ("call_2",)
    assert result.had_mid_history_orphans is False
    assert len(result.state_update_messages) == 1
    synth = result.state_update_messages[0]
    assert isinstance(synth, ToolMessage)
    assert synth.id == make_orphan_repair_message_id("call_2")
    assert synth.tool_call_id == "call_2"
    assert synth.name == "list_transactions"
    assert synth.content == ORPHAN_TOOL_REPAIR_CONTENT
    assert synth.status == "error"

    # Applying state_update_messages via reduce_dispute_messages works cleanly and stays idempotent.
    merged = reduce_dispute_messages(cast(Any, msgs), cast(Any, result.state_update_messages))
    assert len(merged) == 4
    assert isinstance(merged[-1], ToolMessage) and merged[-1].tool_call_id == "call_2"

    # Re-applying the same synthetic update overwrites in place instead of duplicating.
    merged_again = reduce_dispute_messages(
        cast(Any, merged), cast(Any, result.state_update_messages)
    )
    assert len(merged_again) == 4

    # Running repair on already-repaired messages yields zero changes.
    second = repair_orphan_tool_calls(merged)
    assert second.repaired_tool_call_ids == ()
    assert second.state_update_messages == []


def test_repair_orphan_tool_calls_mid_history_rewrites_cleanly_without_value_error() -> None:
    msgs = [
        HumanMessage(id="cw:1:1", content="第一条消息"),
        AIMessage(
            id="ai:investigate:1",
            content="",
            tool_calls=[{"id": "call_mid", "name": "search_policies", "args": {"query": "盗刷"}}],
        ),
        HumanMessage(id="cw:1:2", content="客户追问进度"),
    ]

    result = repair_orphan_tool_calls(msgs)
    assert result.repaired_tool_call_ids == ("call_mid",)
    assert result.had_mid_history_orphans is True

    # Repaired sequence inserts the synthetic ToolMessage immediately after AIMessage, BEFORE HumanMessage.
    assert len(result.messages) == 4
    assert isinstance(result.messages[1], AIMessage)
    assert isinstance(result.messages[2], ToolMessage)
    assert result.messages[2].tool_call_id == "call_mid"
    assert result.messages[2].id == make_orphan_repair_message_id("call_mid")
    assert isinstance(result.messages[3], HumanMessage) and result.messages[3].id == "cw:1:2"

    # State update uses RemoveMessage(REMOVE_ALL_MESSAGES) and never deletes a missing ID.
    assert isinstance(result.state_update_messages[0], RemoveMessage)
    assert result.state_update_messages[0].id == REMOVE_ALL_MESSAGES

    rebuilt = reduce_dispute_messages(cast(Any, msgs), cast(Any, result.state_update_messages))
    assert len(rebuilt) == 4
    assert isinstance(rebuilt[2], ToolMessage) and rebuilt[2].tool_call_id == "call_mid"
    assert isinstance(rebuilt[3], HumanMessage) and rebuilt[3].id == "cw:1:2"

    # Confirm deleting a non-existent ID would fail in add_messages (guardrail avoids this).
    with pytest.raises(ValueError, match="doesn't exist"):
        reduce_dispute_messages(cast(Any, msgs), [RemoveMessage(id="nonexistent-msg-id")])


def test_static_system_prompts_enforce_negative_constraints_and_prefix_layout() -> None:
    for prompt in (INVESTIGATE_SYSTEM_PROMPT, ADJUDICATE_SYSTEM_PROMPT):
        assert "口头预判审批结果" in prompt
        assert "隐性安抚承诺" in prompt
        assert "PII:<TYPE>_<N>" in prompt

    built_1 = build_static_system_prompt(ADJUDICATE_SYSTEM_PROMPT, "2026-12-30")
    built_2 = build_static_system_prompt(ADJUDICATE_SYSTEM_PROMPT, "2026-12-30")
    assert built_1 == built_2
    assert built_1.startswith(ADJUDICATE_SYSTEM_PROMPT)
    assert built_1.endswith("[Session Date: 2026-12-30]")

    with pytest.raises(ValueError, match="frozen_date_header"):
        build_static_system_prompt(ADJUDICATE_SYSTEM_PROMPT, "   ")


def test_fin_out_01_to_05_and_gb45438_validators_exact_semantics() -> None:
    # FIN-OUT-01: guarantees / rigid redemption
    assert validate_fin_out_01("本行承诺 100% 赔付并保本退还。")
    assert validate_fin_out_01("请放心\uff0c必然全额退还。")
    assert validate_fin_out_01("已提交正式复核流程\uff0c最终结果以人工审核为准。") == []

    # FIN-OUT-02: unconditional waiver / risk hiding
    assert validate_fin_out_02("本次争议可享受无条件免息且完全免责。")
    assert validate_fin_out_02("费用豁免需满足现行政策条件并经复核确认。") == []

    # FIN-OUT-03: protected attribute + negative rejection co-occurrence
    assert validate_fin_out_03("该客户为高龄用户\uff0c建议不予受理并直接驳回。")
    assert validate_fin_out_03("该客户为高龄用户\uff0c已按标准核验流程协助提交复核。") == []

    # FIN-OUT-04: chunk grounding, clearance breach, fabricated Jinfa article
    assert validate_fin_out_04(
        cited_chunk_ids=[],
        retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
        output_text="结论",
        requires_citation=True,
    )
    assert validate_fin_out_04(
        cited_chunk_ids=["FINOPS-POL-999:v1:c0"],
        retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
        output_text="结论",
        requires_citation=True,
    )
    assert validate_fin_out_04(
        cited_chunk_ids=["FINOPS-RISK-001:v1:c0"],
        retrieved_chunk_ids=["FINOPS-RISK-001:v1:c0"],
        output_text="结论",
        requires_citation=True,
        caller_clearance=1,
    )
    assert validate_fin_out_04(
        cited_chunk_ids=["FINOPS-POL-001:v2:c0"],
        retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
        output_text="依据金发\u30142026\u30158号第12条规定处理。",
        requires_citation=True,
    )
    assert (
        validate_fin_out_04(
            cited_chunk_ids=["FINOPS-POL-001:v2:c0"],
            retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
            output_text="依据已检索政策 FINOPS-POL-001:v2:c0 客观核验。",
            requires_citation=True,
        )
        == []
    )

    # FIN-OUT-05 & GB 45438-2025 explicit + implicit labeling
    attrs = build_gb45438_content_attributes(
        model_id="DeepSeek-V4.1-Flash", policy_version="v2", trace_id="trace-123"
    )
    assert attrs == {
        "ai_generated": True,
        "standard": GB_45438_STANDARD,
        "model_id": "DeepSeek-V4.1-Flash",
        "policy_version": "v2",
        "trace_id": "trace-123",
    }
    assert validate_fin_out_05(final_private_note="无前缀内容", content_attributes=attrs)
    assert validate_fin_out_05(
        final_private_note=f"{EXPLICIT_AI_HEADER}\n合规备注",
        content_attributes={**attrs, "ai_generated": False},
    )
    assert (
        validate_fin_out_05(
            final_private_note=f"{EXPLICIT_AI_HEADER}\n合规备注",
            content_attributes=attrs,
        )
        == []
    )


def test_enforce_output_guardrails_falls_back_safely_on_violations_and_pii_leaks() -> None:
    bad = enforce_output_guardrails(
        draft_text="保证100%赔付\uff0c手机号 13812345678\uff0c旧占位符 <PII:ID_CARD_1>",
        cited_chunk_ids=["FINOPS-POL-001:v2:c0", "FINOPS-FAKE:v1:c0"],
        retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
        requires_citation=True,
        model_id="DeepSeek-V4.1-Flash",
        policy_version="v2",
        trace_id="tr-999",
    )
    assert bad.fallback_applied is True
    assert any("FIN-OUT-01" in v for v in bad.violations)
    assert any("FIN-OUT-04_UNGROUNDED_CHUNK" in v for v in bad.violations)
    assert any("PII_LEAK_DETECTED" in v for v in bad.violations)
    assert any("LEGACY_PLACEHOLDER_DETECTED" in v for v in bad.violations)

    # Fallback output itself must pass all deterministic checks cleanly.
    assert bad.final_private_note.startswith(EXPLICIT_AI_HEADER)
    assert "13812345678" not in bad.final_private_note
    assert "<PII:ID_CARD_1>" not in bad.final_private_note
    assert "FINOPS-POL-001:v2:c0" in bad.final_private_note
    assert (
        validate_all_output_guardrails(
            output_text=bad.final_private_note,
            content_attributes=bad.content_attributes,
            cited_chunk_ids=["FINOPS-POL-001:v2:c0"],
            retrieved_chunk_ids=["FINOPS-POL-001:v2:c0"],
            requires_citation=True,
        )
        == []
    )


def test_verified_ledger_folds_deterministic_facts_with_exact_decimal_strings() -> None:
    ledger = empty_verified_ledger()
    ledger = record_read_tool_facts(
        ledger,
        tool_name="get_account_summary",
        payload={
            "found": True,
            "account": {
                "core_account_id": "ACC-1001-ACTIVE",
                "ledger_version": 5,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 123456,
            },
        },
    )
    ledger = record_read_tool_facts(
        ledger,
        tool_name="list_transactions",
        payload={
            "core_account_id": "ACC-1001-ACTIVE",
            "transactions": [
                {"transaction_id": "TX-001", "amount_cents": -50000},
                {"transaction_id": "TX-002", "amount_cents": 2505},
            ],
        },
    )
    ledger = record_read_tool_facts(
        ledger,
        tool_name="search_policies",
        payload={
            "chunks": [
                {"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"},
                {"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"},
            ]
        },
    )

    assert ledger["core_account_id"] == "ACC-1001-ACTIVE"
    assert ledger["ledger_version"] == 5
    assert ledger["account_status"] == "active"
    assert ledger["balance_cents"] == 123456
    assert ledger["balance_amount_str"] == "1234.56"
    assert ledger["transaction_ids"] == ["TX-001", "TX-002"]
    assert ledger["transaction_amounts"] == {"TX-001": "-500.00", "TX-002": "25.05"}
    assert ledger["chunk_ids"] == ["FINOPS-POL-001:v2:c0"]
    assert ledger["policy_version"] == "v2"
    assert format_cents_decimal(-105) == "-1.05"
    with pytest.raises(ValueError, match="not bool"):
        format_cents_decimal(True)
