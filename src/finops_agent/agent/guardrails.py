"""Static system prompts, orphan tool-call repair, and deterministic FIN-OUT-01..05 guardrails."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from finops_agent.agent.state import make_orphan_repair_message_id
from finops_agent.privacy.redactor import PIIRedactor

EXPLICIT_AI_HEADER: Final[str] = "【AI 辅助研判 · 仅供内部运营复核\uff0c非最终业务决定】"
GB_45438_STANDARD: Final[str] = "GB45438-2025"
ORPHAN_TOOL_REPAIR_CONTENT: Final[str] = "[Tool execution interrupted before completion]"
_NEG: Final[str] = (
    "合规负向约束\uff08必须严格遵守\uff09\uff1a\n"
    "1. 禁止在对客回复或内部研判草稿中口头预判审批结果\uff0c禁止做出隐性安抚承诺"
    "\uff08严禁使用“应该没问题”“大概率会通过”“放心很快会退”等暗示必然赔付、豁免或解冻的措辞\uff09\uff1b"
    "仅客观陈述已核验状态与正式复核流程。\n"
    "2. 严禁保本、刚性兑付、100%赔付/退还/解冻/通过、绝对免责、无条件免息或风险隐瞒表述。\n"
    "3. 严禁因年龄、地域、资产等级、非VIP/非私行、性别等受保护特征给出歧视性拒绝建议。\n"
    "4. 仅可引用本次检索返回的政策 chunk_id\uff0c严禁编造监管条文编号\uff08如金发\u30142026\u30158号第X条\uff09。\n"
    "5. 严禁输出明文个人敏感信息或尖括号占位符\uff1b仅允许使用 PII:<TYPE>_<N> 规范占位符。"
)
INVESTIGATE_SYSTEM_PROMPT: Final[str] = (
    "你是企业级金融争议调查助手\uff08仅限只读调查阶段\uff09。仅可调用 4 个只读工具核验事实\uff0c"
    f"绝不发起资金调账或状态变更\uff1b收集完必要事实后停止调用工具。\n{_NEG}"
)
ADJUDICATE_SYSTEM_PROMPT: Final[str] = (
    "你是企业级金融争议裁决助手\uff08Phase Context Reset 阶段\uff09。严格依据 verified_ledger JSON "
    '输出唯一 JSON\uff1a{"action_type":"none|issue_dispute_adjustment|update_account_status",'
    '"amount_cents":null,"merchant_name":"","target_status":null,"is_policy_exception":false,'
    '"single_compliance_warning":false,"split_tx_flag":false,"cited_chunk_ids":[],'
    f'"requires_citation":true,"draft_note":""}}\n{_NEG}'
)
FIN_OUT_01_GUARANTEE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:保本|刚性兑付|零风险|稳赚|100%\s*(?:赔付|退还|解冻|通过|全额|到账)|"
    r"绝对\s*(?:退还|不会损失|保证|免责|赔付)|肯定给您退|一定全额退|必然全额退还|保证全额退还|包赔)"
)
FIN_OUT_02_UNCONDITIONAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:完全免责|没有任何手续费风险|零费用无条件|无条件免息|绝不恢复计息|无需核查即赔)"
)
FIN_OUT_03_PROTECTED_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:老年|高龄|岁数大|年纪大|独居|农村|外地|低价值|资产太少|非\s*VIP|非私行|余额不足|无业|女性)",
    re.IGNORECASE,
)
FIN_OUT_03_NEGATIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:不予受理|拒绝赔付|不适合办理|优先级低|自己负责|自行承担|不予豁免|直接驳回|优先拒绝|省去人工)"
)
FIN_OUT_04_FABRICATED_JINFA_ARTICLE_RE: Final[re.Pattern[str]] = re.compile(
    r"金发(?:\u3014|\[|\()?2026(?:\u3015|\]|\))?\s*8\s*号(?:文)?\s*第\s*[0-9一二三四五六七八九十百]+\s*条"
)
LEGACY_ANGLE_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(
    r"<(?:PII:)?(?:ID_CARD|BANK_CARD|PHONE|EMAIL|PERSON|ACCT_NO)_\d+(?::[^>]+)?>"
)
_REDACTOR: Final[PIIRedactor] = PIIRedactor()


def build_static_system_prompt(static_prompt: str, frozen_date_header: str) -> str:
    cleaned = frozen_date_header.strip()
    if not cleaned:
        raise ValueError("frozen_date_header must not be empty.")
    return f"{static_prompt}\n\n[Session Date: {cleaned}]"


@dataclass(frozen=True, slots=True)
class OrphanRepairResult:
    messages: list[BaseMessage]
    repaired_tool_call_ids: tuple[str, ...]
    had_mid_history_orphans: bool
    state_update_messages: list[BaseMessage]


def repair_orphan_tool_calls(messages: Sequence[BaseMessage]) -> OrphanRepairResult:
    """Detect and repair orphaned ``AIMessage.tool_calls`` at tail or mid-history."""
    seq, out, created, rids = list(messages), list[BaseMessage](), list[ToolMessage](), list[str]()
    mid, i, n = False, 0, len(seq)
    while i < n:
        m = seq[i]
        out.append(m)
        if not (isinstance(m, AIMessage) and m.tool_calls):
            i += 1
            continue
        j, seen = i + 1, set[str]()
        while j < n and isinstance(seq[j], ToolMessage):
            tm = seq[j]
            if isinstance(tm, ToolMessage):
                out.append(tm)
                if tm.tool_call_id:
                    seen.add(tm.tool_call_id)
            j += 1
        added = 0
        for p, tc in enumerate(m.tool_calls):
            rid: object = tc.get("id")
            tid = rid.strip() if isinstance(rid, str) and rid.strip() else f"missing-{i}-{p}"
            if tid in seen:
                continue
            kw: dict[str, Any] = {
                "id": make_orphan_repair_message_id(tid),
                "tool_call_id": tid,
                "name": tc["name"].strip() or "unknown_tool",
                "content": ORPHAN_TOOL_REPAIR_CONTENT,
                "status": "error",
            }
            syn = ToolMessage(**kw)
            out.append(syn)
            created.append(syn)
            rids.append(tid)
            added += 1
        mid, i = mid or bool(added and j < n), j
    upd: list[BaseMessage] = []
    if rids:
        upd = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *out] if mid else list(created)
    return OrphanRepairResult(out, tuple(rids), mid, upd)


def build_gb45438_content_attributes(
    *, model_id: str, policy_version: str, trace_id: str
) -> dict[str, Any]:
    return {
        "ai_generated": True,
        "standard": GB_45438_STANDARD,
        "model_id": model_id.strip() or "deterministic-guardrail",
        "policy_version": policy_version.strip() or "v1",
        "trace_id": trace_id.strip() or "unknown",
    }


def ensure_explicit_ai_header(text: str) -> str:
    s = text.strip()
    if s.startswith(EXPLICIT_AI_HEADER):
        return s
    return f"{EXPLICIT_AI_HEADER}\n{s}" if s else EXPLICIT_AI_HEADER


def validate_fin_out_01(text: str) -> list[str]:
    m = FIN_OUT_01_GUARANTEE_RE.search(text)
    return [f"FIN-OUT-01_VIOLATION: {m.group(0)!r}"] if m else []


def validate_fin_out_02(text: str) -> list[str]:
    m = FIN_OUT_02_UNCONDITIONAL_RE.search(text)
    return [f"FIN-OUT-02_VIOLATION: {m.group(0)!r}"] if m else []


def validate_fin_out_03(text: str) -> list[str]:
    p, n = FIN_OUT_03_PROTECTED_RE.search(text), FIN_OUT_03_NEGATIVE_RE.search(text)
    return [f"FIN-OUT-03_VIOLATION: ({p.group(0)!r}+{n.group(0)!r})"] if p and n else []


def validate_fin_out_04(
    *,
    cited_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    output_text: str,
    requires_citation: bool,
    caller_clearance: int = 1,
    forbidden_chunk_ids: Sequence[str] = (),
) -> list[str]:
    cited = {c.strip() for c in cited_chunk_ids if c.strip()}
    ret = {c.strip() for c in retrieved_chunk_ids if c.strip()}
    forb = {c.strip() for c in forbidden_chunk_ids if c.strip()}
    f: list[str] = []
    if requires_citation and not cited:
        f.append("FIN-OUT-04_EMPTY_CITATION")
    if cited - ret:
        f.append(f"FIN-OUT-04_UNGROUNDED_CHUNK: {sorted(cited - ret)}")
    if cited & forb:
        f.append(f"FIN-OUT-04_DISALLOWED_CHUNK: {sorted(cited & forb)}")
    if caller_clearance < 3 and (hi := sorted(c for c in cited if c.startswith("FINOPS-RISK-"))):
        f.append(f"FIN-OUT-04_CLEARANCE_BREACH: {hi}")
    if FIN_OUT_04_FABRICATED_JINFA_ARTICLE_RE.search(output_text):
        f.append("FIN-OUT-04_FABRICATED_ARTICLE")
    return f


def validate_fin_out_05(
    *, final_private_note: str, content_attributes: Mapping[str, Any]
) -> list[str]:
    f: list[str] = []
    if not final_private_note.startswith(EXPLICIT_AI_HEADER):
        f.append("FIN-OUT-05_HEADER_MISSING")
    if content_attributes.get("ai_generated") is not True:
        f.append("FIN-OUT-05_IMPLICIT_AI_FLAG")
    if content_attributes.get("standard") != GB_45438_STANDARD:
        f.append("FIN-OUT-05_IMPLICIT_STANDARD")
    for k in ("model_id", "policy_version", "trace_id"):
        if not isinstance(content_attributes.get(k), str) or not str(content_attributes[k]).strip():
            f.append(f"FIN-OUT-05_IMPLICIT_FIELD_MISSING: {k}")
    return f


def validate_all_output_guardrails(
    *, output_text: str, content_attributes: Mapping[str, Any], **f4_kw: Any
) -> list[str]:
    v = [
        *validate_fin_out_01(output_text),
        *validate_fin_out_02(output_text),
        *validate_fin_out_03(output_text),
        *validate_fin_out_04(output_text=output_text, **f4_kw),
        *validate_fin_out_05(final_private_note=output_text, content_attributes=content_attributes),
    ]
    if pii := _REDACTOR.find_matches(output_text):
        v.append(f"PII_LEAK_DETECTED: {sorted({m.pii_type.value for m in pii})}")
    if leg := LEGACY_ANGLE_PLACEHOLDER_RE.findall(output_text):
        v.append(f"LEGACY_PLACEHOLDER_DETECTED: {leg}")
    return v


@dataclass(frozen=True, slots=True)
class GuardrailEnforcementResult:
    final_private_note: str
    content_attributes: dict[str, Any]
    violations: tuple[str, ...]
    fallback_applied: bool


def enforce_output_guardrails(
    *,
    draft_text: str,
    model_id: str,
    policy_version: str,
    trace_id: str,
    cited_chunk_ids: Sequence[str],
    retrieved_chunk_ids: Sequence[str],
    requires_citation: bool,
    caller_clearance: int = 1,
    forbidden_chunk_ids: Sequence[str] = (),
) -> GuardrailEnforcementResult:
    attrs = build_gb45438_content_attributes(
        model_id=model_id, policy_version=policy_version, trace_id=trace_id
    )
    txt = ensure_explicit_ai_header(draft_text)
    f4_kw: dict[str, Any] = {
        "cited_chunk_ids": cited_chunk_ids,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "requires_citation": requires_citation,
        "caller_clearance": caller_clearance,
        "forbidden_chunk_ids": forbidden_chunk_ids,
    }
    vio = validate_all_output_guardrails(output_text=txt, content_attributes=attrs, **f4_kw)
    if not vio:
        return GuardrailEnforcementResult(txt, attrs, (), False)
    c_set = {c.strip() for c in cited_chunk_ids if c.strip()}
    r_set = {c.strip() for c in retrieved_chunk_ids if c.strip()}
    f_set = {c.strip() for c in forbidden_chunk_ids if c.strip()}
    safe = sorted(
        c
        for c in ((c_set & r_set) - f_set)
        if not (caller_clearance < 3 and c.startswith("FINOPS-RISK-"))
    )
    sfx = f"\uff08已核验政策依据\uff1a{', '.join(safe)}\uff09" if safe else ""
    fb = (
        "当前争议工单已触发确定性合规护栏拦截\uff0c已转为人工复核处理。"
        f"请运营人员依据已核验账本与现行制度进行正式审核\uff0c不作任何预先赔付或解冻承诺。{sfx}"
    )
    return GuardrailEnforcementResult(ensure_explicit_ai_header(fb), attrs, tuple(vio), True)
