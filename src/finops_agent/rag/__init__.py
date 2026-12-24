"""Hybrid RAG tokenization, query sanitization, and admin corpus ingestion.

Keep this package initializer free of eager ``ingest`` imports so invoking
``python -m finops_agent.rag.ingest`` executes cleanly without ``runpy`` warnings.
"""

from __future__ import annotations

from finops_agent.rag.tokenizer import (
    DEFAULT_JIEBA_CACHE_FILE,
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_MAX_TSQUERY_TERMS,
    FINOPS_DOMAIN_TERMS,
    PII_DOMAIN_NOUN_MAP,
    FinOpsTokenizer,
    sanitize_rag_query,
)

__all__ = [
    "DEFAULT_JIEBA_CACHE_FILE",
    "DEFAULT_MAX_QUERY_CHARS",
    "DEFAULT_MAX_TSQUERY_TERMS",
    "FINOPS_DOMAIN_TERMS",
    "PII_DOMAIN_NOUN_MAP",
    "FinOpsTokenizer",
    "sanitize_rag_query",
]
