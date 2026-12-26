"""Unit tests for FinOps RAG tokenizer, PII query sanitizer, cache safety, and ingest models."""

from __future__ import annotations

import math
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import pytest
import respx
from evals.run_rag_eval import DEFAULT_CASES_PATH, load_eval_cases
from pydantic import ValidationError

from finops_agent.privacy.redactor import PIIType
from finops_agent.rag.ingest import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DeterministicHashEmbedder,
    PolicyDocumentRecord,
    PreparedPolicyChunk,
    format_chunk_id,
    load_policy_corpus,
    prepare_policy_chunks,
    validate_embedding,
)
from finops_agent.rag.ingest import main as ingest_main
from finops_agent.rag.tokenizer import (
    PII_DOMAIN_NOUN_MAP,
    FinOpsTokenizer,
    sanitize_rag_query,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data" / "policies" / "finops_policies_v1.json"
_C0_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def test_pii_domain_noun_map_covers_all_six_pii_types() -> None:
    assert set(PII_DOMAIN_NOUN_MAP.keys()) == set(PIIType)
    assert PII_DOMAIN_NOUN_MAP == {
        PIIType.ID_CARD: "身份证",
        PIIType.BANK_CARD: "银行卡",
        PIIType.PHONE: "手机号",
        PIIType.EMAIL: "邮箱",
        PIIType.PERSON: "客户姓名",
        PIIType.ACCT_NO: "资金账号",
    }


def test_sanitize_rag_query_replaces_all_six_pii_placeholders_and_normalizes_whitespace() -> None:
    raw_query = (
        "  客户 PII:PERSON_1 的\n身份证 PII:ID_CARD_12、银行卡 PII:BANK_CARD_3、"
        "资金账号 PII:ACCT_NO_4、\t手机号 PII:PHONE_5 与邮箱 PII:EMAIL_6 发生盗刷争议。  "
    )
    sanitized = sanitize_rag_query(raw_query)

    assert "PII:" not in sanitized
    assert "身份证" in sanitized
    assert "银行卡" in sanitized
    assert "手机号" in sanitized
    assert "邮箱" in sanitized
    assert "客户姓名" in sanitized
    assert "资金账号" in sanitized
    assert "\n" not in sanitized
    assert "\t" not in sanitized
    assert "  " not in sanitized


def test_sanitize_rag_query_scrubs_plaintext_pii_adjacent_placeholders_and_control_chars() -> None:
    # Plaintext PII (phone, ID card, Luhn card, email, context name) must never egress raw.
    raw_plaintext = (
        "客户\uff1a张三的手机号 13800138000、身份证 11010519491231002X、"
        "卡号 4532015112830366、邮箱 alice@example.com 申请盗刷挂失"
    )
    scrubbed = sanitize_rag_query(raw_plaintext)
    for secret in (
        "张三",
        "13800138000",
        "11010519491231002X",
        "4532015112830366",
        "alice@example.com",
    ):
        assert secret not in scrubbed
    assert "PII:" not in scrubbed
    assert "客户姓名" in scrubbed
    assert "手机号" in scrubbed
    assert "身份证" in scrubbed
    assert "银行卡" in scrubbed
    assert "邮箱" in scrubbed
    assert "盗刷挂失" in scrubbed

    # Adjacent-ASCII placeholders must be mapped without strict ASCII word-boundary gaps.
    adjacent = sanitize_rag_query("PII:BANK_CARD_1s cardPII:ID_CARD_1 xPII:PHONE_2y")
    assert "PII:" not in adjacent
    assert "银行卡" in adjacent
    assert "身份证" in adjacent
    assert "手机号" in adjacent

    # NUL bytes and C0 control chars must be stripped (including NUL-obfuscated phone).
    control_payload = "盗刷\x00\x07\x1b\x7f挂失 138\x0000138000"
    cleaned = sanitize_rag_query(control_payload)
    assert _C0_CONTROL_RE.search(cleaned) is None
    assert "13800138000" not in cleaned
    assert "手机号" in cleaned
    assert "盗刷挂失" in cleaned

    # Cross-check: all 12 golden eval queries are preserved cleanly with zero false redactions.
    for case in load_eval_cases(DEFAULT_CASES_PATH):
        sanitized_case = sanitize_rag_query(case.query)
        assert sanitized_case
        assert "PII:" not in sanitized_case
        if "PII:" not in case.query:
            assert sanitized_case == " ".join(case.query.split())


def test_sanitize_rag_query_enforces_max_chars_and_rejects_invalid_limit() -> None:
    long_query = "信用卡盗刷拒付挂失冻结" * 300
    truncated = sanitize_rag_query(long_query, max_chars=50)
    assert len(truncated) <= 50
    assert truncated == long_query[:50]

    assert sanitize_rag_query("") == ""
    assert sanitize_rag_query("   \t\n  ") == ""
    assert sanitize_rag_query("\x00\x01\x7f") == ""

    with pytest.raises(ValueError, match="max_chars"):
        sanitize_rag_query("盗刷", max_chars=0)


def test_finops_tokenizer_preserves_domain_compounds_fullwidth_and_writes_injected_cache(
    tmp_path: Path,
) -> None:
    cache_file = tmp_path / "nested" / "test_finops_jieba.cache"
    tokenizer = FinOpsTokenizer(cache_file=cache_file)

    assert not tokenizer.is_loaded
    assert not cache_file.exists()

    # Verify thread-safe idempotent preload writes strictly to injected tmp_path file.
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(tokenizer.preload) for _ in range(4)]
        for future in futures:
            future.result()

    assert tokenizer.is_loaded
    assert cache_file.is_file()
    assert cache_file.stat().st_size > 0

    text = (
        "客户 PII:PERSON_1 的信用卡 PII:BANK_CARD_1 疑似遭遇伪卡盗刷与非本人交易\uff0c"
        "已申请紧急挂失、账户冻结、调单拒付及退单冲正\uff0c后续解冻与费用豁免需执行四眼审批\uff0c"
        "并核查重复扣款、账单异议与反洗钱风险核查\uff08L2/L3\uff09。"
    )
    tokens = tokenizer.tokenize_for_fts(text).split()

    for expected_term in (
        "客户姓名",
        "银行卡",
        "信用卡",
        "伪卡",
        "盗刷",
        "非本人交易",
        "挂失",
        "冻结",
        "调单",
        "拒付",
        "退单",
        "冲正",
        "解冻",
        "豁免",
        "四眼审批",
        "重复扣款",
        "账单异议",
        "反洗钱",
        "风险核查",
        "l2",
        "l3",
    ):
        assert expected_term in tokens, f"Expected domain term '{expected_term}' in {tokens}"

    assert "pii" not in tokens
    assert "的" not in tokens

    # Full-width ASCII/digits folding preserves numeric amounts and tier labels.
    fullwidth_text = "\uff15\uff10\uff10元\u3000\uff2c\uff12审批"
    fullwidth_tokens = tokenizer.tokenize_for_fts(fullwidth_text).split()
    assert "500" in fullwidth_tokens
    assert "l2" in fullwidth_tokens


def test_finops_tokenizer_readonly_cache_and_low_space_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Pre-generate a cache file, then move it into a clean dir and verify a fresh
    #    FinOpsTokenizer loads it read-only without creating lockfiles or temp files.
    build_cache = tmp_path / "build" / "jieba.cache"
    FinOpsTokenizer(cache_file=build_cache).preload()
    assert build_cache.is_file()

    ro_dir = tmp_path / "prebaked"
    ro_dir.mkdir()
    ro_cache = ro_dir / "jieba.cache"
    shutil.copy2(build_cache, ro_cache)

    before_entries = {p.name for p in ro_dir.iterdir()}
    ro_tokenizer = FinOpsTokenizer(cache_file=ro_cache)
    ro_tokenizer.preload()
    after_entries = {p.name for p in ro_dir.iterdir()}

    assert ro_tokenizer.is_loaded
    assert before_entries == after_entries == {"jieba.cache"}
    assert "盗刷" in ro_tokenizer.tokenize_for_fts("信用卡盗刷").split()

    # 2. Low free space falls back cleanly to in-memory initialization without writing disk files.
    class _DiskUsage(NamedTuple):
        total: int
        used: int
        free: int

    def _low_free_space(_path: object) -> _DiskUsage:
        return _DiskUsage(100, 99, 1)

    monkeypatch.setattr(shutil, "disk_usage", _low_free_space)
    low_space_cache = tmp_path / "low_space" / "finops_jieba.cache"
    low_space_tok = FinOpsTokenizer(cache_file=low_space_cache)
    low_space_tok.preload()

    assert low_space_tok.is_loaded
    assert not low_space_cache.exists()
    assert "盗刷" in low_space_tok.tokenize_for_fts("信用卡盗刷").split()


def test_build_or_tsquery_handles_empty_punctuation_dedup_cap_and_operator_injection(
    tmp_path: Path,
) -> None:
    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "tsquery.cache")

    assert tokenizer.build_or_tsquery("") is None
    assert tokenizer.build_or_tsquery("   \n\t  ") is None
    assert tokenizer.build_or_tsquery("!!! && || () :*<>'\\ 。\uff0c\uff1f\uff01") is None
    assert tokenizer.build_or_tsquery("的了在是我") is None

    adversarial = "盗刷 & !挂失 | (拒付):* <1> ' OR 1=1 \\ 盗刷 拒付"
    tsquery = tokenizer.build_or_tsquery(adversarial)
    assert tsquery is not None

    terms = tsquery.split(" | ")
    assert len(terms) == len(set(terms))
    assert "盗刷" in terms
    assert "挂失" in terms
    assert "拒付" in terms
    for term in terms:
        for forbidden in ("&", "|", "!", "(", ")", ":", "*", "<", ">", "'", "\\"):
            assert forbidden not in term

    many_terms_input = " ".join(f"term{i}" for i in range(40))
    capped = tokenizer.build_or_tsquery(many_terms_input, max_terms=10)
    assert capped is not None
    assert len(capped.split(" | ")) == 10

    with pytest.raises(ValueError, match="max_terms"):
        tokenizer.build_or_tsquery("盗刷", max_terms=0)


def test_validate_embedding_rejects_bad_dimensions_nan_inf_bools_and_zero_norm() -> None:
    valid = [0.1] * 4
    assert validate_embedding(valid, expected_dimensions=4) == valid

    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_embedding([0.1, 0.2], expected_dimensions=4)

    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([0.1, math.nan, 0.2, 0.3], expected_dimensions=4)

    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([0.1, math.inf, 0.2, 0.3], expected_dimensions=4)

    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([0.1, -math.inf, 0.2, 0.3], expected_dimensions=4)

    with pytest.raises(ValueError, match="bool"):
        validate_embedding([True, 0.0, 0.0, 0.0], expected_dimensions=4)

    with pytest.raises(ValueError, match="non-zero norm"):
        validate_embedding([0.0, 0.0, 0.0, 0.0], expected_dimensions=4)


def test_deterministic_hash_embedder_produces_reproducible_unit_vectors() -> None:
    embedder = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
    first = embedder.embed_texts(["信用卡 盗刷 挂失", "重复扣款 冲正"])
    second = embedder.embed_texts(["信用卡 盗刷 挂失", "重复扣款 冲正"])

    assert first == second
    assert len(first) == 2
    for vec in first:
        assert len(vec) == DEFAULT_EMBEDDING_DIMENSIONS
        assert all(math.isfinite(val) for val in vec)
        norm = math.sqrt(sum(val * val for val in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)
    assert first[0] != first[1]


def test_policy_models_enforce_chunk_id_format_and_invariants() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert format_chunk_id("FINOPS-POL-001", "2", 0) == "FINOPS-POL-001:v2:c0"

    record = PolicyDocumentRecord(
        doc_id="FINOPS-POL-001",
        policy_version="2",
        chunk_index=0,
        effective_from=now,
        effective_to=now + timedelta(days=30),
        content="信用卡盗刷应急处置规范",
    )
    assert record.chunk_id == "FINOPS-POL-001:v2:c0"

    with pytest.raises(ValidationError, match="effective_to"):
        PolicyDocumentRecord(
            doc_id="FINOPS-POL-001",
            policy_version="2",
            chunk_index=0,
            effective_from=now,
            effective_to=now,
            content="无效有效期窗口",
        )

    with pytest.raises(ValidationError, match="timezone-aware"):
        PolicyDocumentRecord(
            doc_id="FINOPS-POL-001",
            policy_version="2",
            chunk_index=0,
            effective_from=datetime(2026, 1, 1),
            content="缺少时区信息",
        )

    with pytest.raises(ValidationError, match="chunk_id"):
        PreparedPolicyChunk(
            chunk_id="WRONG-ID",
            doc_id="FINOPS-POL-001",
            policy_version="2",
            chunk_index=0,
            effective_from=now,
            content="内容",
            tokenized_content="内容",
            embedding=[1.0, 0.0],
        )


def test_synthetic_policy_corpus_schema_and_boundary_coverage(tmp_path: Path) -> None:
    records = load_policy_corpus(CORPUS_PATH)
    assert 12 <= len(records) <= 16

    chunk_ids = [rec.chunk_id for rec in records]
    assert chunk_ids == sorted(chunk_ids)
    assert len(chunk_ids) == len(set(chunk_ids))

    now = datetime(2026, 12, 25, tzinfo=UTC)
    expired = [rec for rec in records if rec.effective_to is not None and rec.effective_to < now]
    inactive = [rec for rec in records if not rec.is_active]
    tenant_accounts = {rec.account_id for rec in records if rec.account_id is not None}
    high_clearance = [rec for rec in records if rec.clearance_level >= 3]

    assert len(expired) >= 1
    assert any(
        rec.doc_id == expired[0].doc_id and rec.effective_to is None and rec.is_active
        for rec in records
    )
    assert len(inactive) >= 1
    assert {101, 202}.issubset(tenant_accounts)
    assert len(high_clearance) >= 1

    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "corpus_jieba.cache")
    embedder = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
    prepared = prepare_policy_chunks(records, tokenizer=tokenizer, embedder=embedder)
    assert len(prepared) == len(records)
    assert [chunk.chunk_id for chunk in prepared] == chunk_ids


def test_ingest_cli_dry_run_and_rejects_live_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_file = tmp_path / "cli_jieba.cache"
    dry_run_rc = ingest_main(
        [
            "--corpus",
            str(CORPUS_PATH),
            "--mode",
            "dry-run",
            "--cache-file",
            str(cache_file),
        ]
    )
    assert dry_run_rc == 0
    assert cache_file.is_file()

    # Isolate from any developer .env API key and forbid any outbound HTTP traffic.
    monkeypatch.setenv("EMBEDDING_API_KEY", "")
    with respx.mock(assert_all_called=False) as mock:
        mock.route().mock(side_effect=AssertionError("Outbound HTTP call forbidden in unit tests"))
        live_rc = ingest_main(
            [
                "--corpus",
                str(CORPUS_PATH),
                "--mode",
                "live",
                "--cache-file",
                str(cache_file),
            ]
        )
    assert live_rc == 2
