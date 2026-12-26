"""Hybrid RAG tokenization, query sanitization, resilient clients, and PG16 retriever.

Keep this package initializer free of eager ``ingest`` imports so invoking
``python -m finops_agent.rag.ingest`` executes cleanly without ``runpy`` warnings.
"""

from __future__ import annotations

from finops_agent.rag.clients import (
    AsyncCircuitBreaker,
    AsyncEmbeddingProvider,
    AsyncRerankProvider,
    CircuitOpenError,
    CircuitState,
    DashScopeEmbeddingClient,
    DashScopeRerankClient,
    EmbeddingDatum,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUnavailableError,
    RerankInput,
    RerankOutput,
    RerankParameters,
    RerankRequest,
    RerankResponse,
    RerankResultItem,
    RerankUnavailableError,
    is_placeholder_or_missing_api_key,
)
from finops_agent.rag.retriever import (
    DEFAULT_BRANCH_LIMIT,
    DEFAULT_RRF_K,
    MAX_TOP_K,
    HybridRetriever,
    IterativeScanMode,
    RetrievalMode,
    RetrievalRequest,
    RetrievalResult,
    RetrievedChunk,
    fuse_rrf,
)
from finops_agent.rag.tokenizer import (
    DEFAULT_JIEBA_CACHE_FILE,
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_MAX_TSQUERY_TERMS,
    FINOPS_DOMAIN_TERMS,
    PII_DOMAIN_NOUN_MAP,
    FinOpsTokenizer,
    sanitize_rag_query,
)
from finops_agent.rag.vectors import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    format_vector_literal,
    validate_embedding,
)

__all__ = [
    "DEFAULT_BRANCH_LIMIT",
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "DEFAULT_JIEBA_CACHE_FILE",
    "DEFAULT_MAX_QUERY_CHARS",
    "DEFAULT_MAX_TSQUERY_TERMS",
    "DEFAULT_RRF_K",
    "FINOPS_DOMAIN_TERMS",
    "MAX_TOP_K",
    "PII_DOMAIN_NOUN_MAP",
    "AsyncCircuitBreaker",
    "AsyncEmbeddingProvider",
    "AsyncRerankProvider",
    "CircuitOpenError",
    "CircuitState",
    "DashScopeEmbeddingClient",
    "DashScopeRerankClient",
    "EmbeddingDatum",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "EmbeddingUnavailableError",
    "FinOpsTokenizer",
    "HybridRetriever",
    "IterativeScanMode",
    "RerankInput",
    "RerankOutput",
    "RerankParameters",
    "RerankRequest",
    "RerankResponse",
    "RerankResultItem",
    "RerankUnavailableError",
    "RetrievalMode",
    "RetrievalRequest",
    "RetrievalResult",
    "RetrievedChunk",
    "format_vector_literal",
    "fuse_rrf",
    "is_placeholder_or_missing_api_key",
    "sanitize_rag_query",
    "validate_embedding",
]
