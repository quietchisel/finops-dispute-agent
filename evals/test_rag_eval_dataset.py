"""Offline dataset and sanitizer invariant tests for golden RAG eval cases (zero network)."""

from __future__ import annotations

import re

import pytest

from evals.run_rag_eval import DEFAULT_CASES_PATH, DEFAULT_CORPUS_PATH, load_eval_cases
from finops_agent.rag.ingest import load_policy_corpus
from finops_agent.rag.tokenizer import sanitize_rag_query

_C0_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


@pytest.mark.eval
def test_rag_eval_cases_schema_uniqueness_and_corpus_alignment() -> None:
    cases = load_eval_cases(DEFAULT_CASES_PATH)
    assert len(cases) >= 12

    corpus_ids = {record.chunk_id for record in load_policy_corpus(DEFAULT_CORPUS_PATH)}
    seen_case_ids: set[str] = set()

    for case in cases:
        assert case.case_id not in seen_case_ids, f"Duplicate case_id: {case.case_id}"
        seen_case_ids.add(case.case_id)

        assert case.expected_chunk_ids, f"{case.case_id} has empty expected_chunk_ids"
        expected_set = set(case.expected_chunk_ids)
        forbidden_set = set(case.forbidden_chunk_ids)
        assert expected_set.isdisjoint(forbidden_set), (
            f"{case.case_id} overlaps expected and forbidden chunk IDs"
        )

        missing_expected = expected_set - corpus_ids
        assert not missing_expected, f"{case.case_id} unknown expected IDs: {missing_expected}"
        missing_forbidden = forbidden_set - corpus_ids
        assert not missing_forbidden, f"{case.case_id} unknown forbidden IDs: {missing_forbidden}"


@pytest.mark.eval
def test_rag_eval_cases_sanitize_rag_query_invariants_without_false_redactions() -> None:
    cases = load_eval_cases(DEFAULT_CASES_PATH)
    for case in cases:
        sanitized = sanitize_rag_query(case.query)
        assert sanitized, f"{case.case_id} sanitized to empty query"
        assert "PII:" not in sanitized, f"{case.case_id} left raw PII placeholder: {sanitized}"
        assert _C0_CONTROL_RE.search(sanitized) is None, (
            f"{case.case_id} retained C0 control characters"
        )
        if "PII:" not in case.query:
            # Verify stateless PIIRedactor did not falsely mangle legitimate domain terms.
            assert sanitized == " ".join(case.query.split()), (
                f"{case.case_id} falsely altered by sanitize_rag_query: {sanitized!r}"
            )
