"""Hybrid RAG retriever on PG16 + pgvector with SQL pre-filter, RRF, and Fail-Open rerank.

Implements ADR-0001 Amendments (2026-12-25) & ADR-0004:
- Identical SQL pre-filter ``WHERE`` clause (active + clearance + tenant + validity)
  applied inside PostgreSQL for BOTH vector and FTS branches (never post-filtered).
- Transactional ``SET LOCAL hnsw.iterative_scan = <validated>`` before single-key
  HNSW cosine search using ``OPERATOR(public.<=>)`` so ``agent_app`` exercises
  the HNSW index cleanly without ``public`` in ``search_path``, with deterministic
  ``(cosine_distance, chunk_id)`` tie-breaking in Python.
- Reciprocal Rank Fusion (``k=60``) with deterministic ``chunk_id ASC`` tie-break.
- Decoupled mode and degradation telemetry: intentionally unconfigured modes
  (``hybrid_rrf``, ``fts_only``) report ``rerank_degraded=False``, while runtime
  outages/failures report ``hybrid_rrf_fallback`` / ``fts_only_fallback`` with
  ``rerank_degraded=True``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, Literal, LiteralString

import psycopg
from psycopg import sql
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from finops_agent.rag.clients import (
    AsyncEmbeddingProvider,
    AsyncRerankProvider,
    CircuitOpenError,
    EmbeddingUnavailableError,
    RerankUnavailableError,
)
from finops_agent.rag.tokenizer import FinOpsTokenizer, sanitize_rag_query
from finops_agent.rag.vectors import DEFAULT_EMBEDDING_DIMENSIONS, format_vector_literal

logger = logging.getLogger(__name__)

RetrievalMode = Literal[
    "hybrid_reranked",
    "hybrid_rrf",
    "hybrid_rrf_fallback",
    "fts_only",
    "fts_only_fallback",
]
IterativeScanMode = Literal["off", "strict_order", "relaxed_order"]

DEFAULT_RRF_K: Final[int] = 60
DEFAULT_BRANCH_LIMIT: Final[int] = 20
MAX_TOP_K: Final[int] = 5
MAX_PG_BIGINT: Final[int] = 9_223_372_036_854_775_807

_SET_ITERATIVE_SCAN_SQL: Final[dict[IterativeScanMode, sql.SQL]] = {
    "off": sql.SQL("SET LOCAL hnsw.iterative_scan = off"),
    "strict_order": sql.SQL("SET LOCAL hnsw.iterative_scan = strict_order"),
    "relaxed_order": sql.SQL("SET LOCAL hnsw.iterative_scan = relaxed_order"),
}

# Single-key ORDER BY on the HNSW operator expression allows PG16 + pgvector
# to execute an Index Scan over idx_rag_policy_chunks_embedding_hnsw; equal
# cosine distances are deterministically tie-broken by chunk_id ASC in Python.
VECTOR_SEARCH_SQL: Final[LiteralString] = """
SELECT
    chunk_id,
    doc_id,
    policy_version,
    effective_from,
    effective_to,
    account_id,
    clearance_level,
    content,
    embedding OPERATOR(public.<=>) %s::public.vector AS cosine_distance
FROM rag.policy_chunks
WHERE is_active = TRUE
  AND clearance_level <= %s
  AND (account_id IS NULL OR account_id = %s::bigint)
  AND effective_from <= %s
  AND (effective_to IS NULL OR effective_to > %s)
ORDER BY embedding OPERATOR(public.<=>) %s::public.vector ASC
LIMIT %s
"""
_VECTOR_SEARCH_SQL: Final[LiteralString] = VECTOR_SEARCH_SQL

_FTS_SEARCH_SQL: Final[str] = """
SELECT
    chunk_id,
    doc_id,
    policy_version,
    effective_from,
    effective_to,
    account_id,
    clearance_level,
    content,
    ts_rank_cd(tsv, to_tsquery('simple', %s)) AS fts_score
FROM rag.policy_chunks
WHERE is_active = TRUE
  AND clearance_level <= %s
  AND (account_id IS NULL OR account_id = %s::bigint)
  AND effective_from <= %s
  AND (effective_to IS NULL OR effective_to > %s)
  AND tsv @@ to_tsquery('simple', %s)
ORDER BY fts_score DESC, chunk_id ASC
LIMIT %s
"""


class RetrievalRequest(BaseModel):
    """Typed input contract for ``HybridRetriever`` enforcing ADR-0004 pagination cap."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    account_id: int | None = Field(default=None, ge=0, le=MAX_PG_BIGINT)
    caller_clearance: int = Field(default=1, ge=0, le=32767)
    as_of: datetime | None = None
    top_k: int = Field(default=MAX_TOP_K, ge=1, le=MAX_TOP_K)

    @field_validator("account_id", "caller_clearance", "top_k", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Integer parameter must not be a bool.")
        return value

    @field_validator("as_of")
    @classmethod
    def _validate_timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("as_of must be a timezone-aware datetime.")
        return value


class RetrievedChunk(BaseModel):
    """Single policy chunk returned from retrieval with rank/score provenance."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    policy_version: str
    effective_from: datetime
    effective_to: datetime | None = None
    account_id: int | None = None
    clearance_level: int
    content: str
    score: float
    vector_rank: int | None = None
    fts_rank: int | None = None
    rerank_score: float | None = None


class RetrievalResult(BaseModel):
    """Decoupled quality + availability telemetry returned by ``HybridRetriever``."""

    model_config = ConfigDict(extra="forbid")

    chunks: list[RetrievedChunk]
    sanitized_query: str
    retrieval_mode: RetrievalMode
    rerank_degraded: bool
    fallback_reason: str | None = None
    embedding_latency_ms: float = Field(ge=0.0)
    rerank_latency_ms: float = Field(ge=0.0)
    db_latency_ms: float = Field(ge=0.0)
    vector_candidate_count: int = Field(ge=0)
    fts_candidate_count: int = Field(ge=0)
    rrf_candidate_count: int = Field(ge=0)


@dataclass(frozen=True, slots=True)
class _DbCandidateRow:
    chunk_id: str
    doc_id: str
    policy_version: str
    effective_from: datetime
    effective_to: datetime | None
    account_id: int | None
    clearance_level: int
    content: str
    metric: float


def _row_to_candidate(row: tuple[Any, ...]) -> _DbCandidateRow:
    return _DbCandidateRow(
        chunk_id=str(row[0]),
        doc_id=str(row[1]),
        policy_version=str(row[2]),
        effective_from=row[3],
        effective_to=row[4],
        account_id=int(row[5]) if row[5] is not None else None,
        clearance_level=int(row[6]),
        content=str(row[7]),
        metric=float(row[8]),
    )


def fuse_rrf(
    vector_candidates: Sequence[_DbCandidateRow],
    fts_candidates: Sequence[_DbCandidateRow],
    *,
    k: int = DEFAULT_RRF_K,
    limit: int,
) -> list[RetrievedChunk]:
    """Merge ranked vector and FTS candidate lists with Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("rrf_k must be a positive integer.")
    if limit <= 0:
        return []

    rows_by_id: dict[str, _DbCandidateRow] = {}
    vector_ranks: dict[str, int] = {}
    fts_ranks: dict[str, int] = {}
    rrf_scores: dict[str, float] = {}

    for rank, row in enumerate(vector_candidates, start=1):
        rows_by_id.setdefault(row.chunk_id, row)
        vector_ranks[row.chunk_id] = rank
        rrf_scores[row.chunk_id] = rrf_scores.get(row.chunk_id, 0.0) + (1.0 / (k + rank))

    for rank, row in enumerate(fts_candidates, start=1):
        rows_by_id.setdefault(row.chunk_id, row)
        fts_ranks[row.chunk_id] = rank
        rrf_scores[row.chunk_id] = rrf_scores.get(row.chunk_id, 0.0) + (1.0 / (k + rank))

    ordered_ids = sorted(
        rows_by_id.keys(),
        key=lambda cid: (-rrf_scores[cid], cid),
    )

    fused: list[RetrievedChunk] = []
    for cid in ordered_ids[:limit]:
        row = rows_by_id[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=row.chunk_id,
                doc_id=row.doc_id,
                policy_version=row.policy_version,
                effective_from=row.effective_from,
                effective_to=row.effective_to,
                account_id=row.account_id,
                clearance_level=row.clearance_level,
                content=row.content,
                score=rrf_scores[cid],
                vector_rank=vector_ranks.get(cid),
                fts_rank=fts_ranks.get(cid),
                rerank_score=None,
            )
        )
    return fused


class HybridRetriever:
    """Permission-filtered PG16 Hybrid Retriever (HNSW + jieba FTS + RRF + Fail-Open Rerank)."""

    def __init__(
        self,
        *,
        tokenizer: FinOpsTokenizer,
        pool: AsyncConnectionPool[Any] | None = None,
        embedding_client: AsyncEmbeddingProvider | None = None,
        rerank_client: AsyncRerankProvider | None = None,
        iterative_scan: IterativeScanMode = "relaxed_order",
        expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        rrf_k: int = DEFAULT_RRF_K,
        branch_limit: int = DEFAULT_BRANCH_LIMIT,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if iterative_scan not in _SET_ITERATIVE_SCAN_SQL:
            raise ValueError(f"Unsupported pgvector iterative_scan setting: {iterative_scan!r}")
        if expected_dimensions <= 0:
            raise ValueError("expected_dimensions must be a positive integer.")
        if rrf_k <= 0:
            raise ValueError("rrf_k must be a positive integer.")
        if branch_limit <= 0:
            raise ValueError("branch_limit must be a positive integer.")

        self._pool = pool
        self._tokenizer = tokenizer
        self._embedding_client = embedding_client
        self._rerank_client = rerank_client
        self._iterative_scan_sql = _SET_ITERATIVE_SCAN_SQL[iterative_scan]
        self._expected_dimensions = expected_dimensions
        self._rrf_k = rrf_k
        self._branch_limit = branch_limit
        self._clock = clock

    async def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """Acquire a connection from the pool and execute permission-filtered hybrid retrieval."""
        if self._pool is None:
            raise RuntimeError(
                "HybridRetriever has no connection pool; pass pool=... or call "
                "retrieve_with_connection(conn, request)."
            )
        async with self._pool.connection() as conn:
            return await self.retrieve_with_connection(conn, request)

    async def retrieve_with_connection(
        self,
        conn: psycopg.AsyncConnection[Any],
        request: RetrievalRequest,
    ) -> RetrievalResult:
        """Execute full hybrid retrieval flow against an existing PG16 async connection."""
        as_of = request.as_of or datetime.now(UTC)
        sanitized_query = sanitize_rag_query(request.query)
        tsquery_expr = self._tokenizer.build_or_tsquery(sanitized_query)

        if not sanitized_query:
            return RetrievalResult(
                chunks=[],
                sanitized_query="",
                retrieval_mode="fts_only",
                rerank_degraded=False,
                fallback_reason=None,
                embedding_latency_ms=0.0,
                rerank_latency_ms=0.0,
                db_latency_ms=0.0,
                vector_candidate_count=0,
                fts_candidate_count=0,
                rrf_candidate_count=0,
            )

        # Intentionally configured FTS-only mode (no embedding client attached).
        if self._embedding_client is None:
            db_start = self._clock()
            fts_rows = await self._run_fts_only_query(
                conn,
                tsquery_expr=tsquery_expr,
                account_id=request.account_id,
                caller_clearance=request.caller_clearance,
                as_of=as_of,
                limit=request.top_k,
            )
            db_latency_ms = max(0.0, (self._clock() - db_start) * 1000.0)
            return RetrievalResult(
                chunks=self._rows_to_fts_chunks(fts_rows[: request.top_k]),
                sanitized_query=sanitized_query,
                retrieval_mode="fts_only",
                rerank_degraded=False,
                fallback_reason=None,
                embedding_latency_ms=0.0,
                rerank_latency_ms=0.0,
                db_latency_ms=db_latency_ms,
                vector_candidate_count=0,
                fts_candidate_count=len(fts_rows),
                rrf_candidate_count=0,
            )

        query_vector_literal: str | None = None
        embedding_fallback_reason: str | None = None
        embed_start = self._clock()
        try:
            raw_vector = await self._embedding_client.embed_query(sanitized_query)
            query_vector_literal = format_vector_literal(
                raw_vector,
                expected_dimensions=self._expected_dimensions,
            )
        except CircuitOpenError as exc:
            embedding_fallback_reason = exc.reason
        except EmbeddingUnavailableError as exc:
            embedding_fallback_reason = exc.reason
        except ValueError:
            embedding_fallback_reason = "embedding_invalid_response"
        embedding_latency_ms = max(0.0, (self._clock() - embed_start) * 1000.0)

        # Degraded path: configured embedding provider failed or circuit is open.
        # Skip vector search, skip RRF fusion, AND skip cloud rerank.
        if embedding_fallback_reason is not None or query_vector_literal is None:
            reason = embedding_fallback_reason or "embedding_service_unavailable"
            logger.warning(
                "HybridRetriever degraded to fts_only_fallback: fallback_reason=%s "
                "account_id=%s caller_clearance=%d",
                reason,
                request.account_id,
                request.caller_clearance,
            )
            db_start = self._clock()
            fts_rows = await self._run_fts_only_query(
                conn,
                tsquery_expr=tsquery_expr,
                account_id=request.account_id,
                caller_clearance=request.caller_clearance,
                as_of=as_of,
                limit=request.top_k,
            )
            db_latency_ms = max(0.0, (self._clock() - db_start) * 1000.0)

            return RetrievalResult(
                chunks=self._rows_to_fts_chunks(fts_rows[: request.top_k]),
                sanitized_query=sanitized_query,
                retrieval_mode="fts_only_fallback",
                rerank_degraded=True,
                fallback_reason=reason,
                embedding_latency_ms=embedding_latency_ms,
                rerank_latency_ms=0.0,
                db_latency_ms=db_latency_ms,
                vector_candidate_count=0,
                fts_candidate_count=len(fts_rows),
                rrf_candidate_count=0,
            )

        rerank_candidate_limit = max(request.top_k * 3, 15)
        effective_branch_limit = max(self._branch_limit, rerank_candidate_limit)

        db_start = self._clock()
        vector_rows, fts_rows = await self._run_hybrid_db_queries(
            conn,
            vector_literal=query_vector_literal,
            tsquery_expr=tsquery_expr,
            account_id=request.account_id,
            caller_clearance=request.caller_clearance,
            as_of=as_of,
            branch_limit=effective_branch_limit,
        )
        db_latency_ms = max(0.0, (self._clock() - db_start) * 1000.0)

        rrf_chunks = fuse_rrf(
            vector_rows,
            fts_rows,
            k=self._rrf_k,
            limit=rerank_candidate_limit,
        )

        # Intentionally configured RRF-only mode (no rerank client attached).
        if self._rerank_client is None:
            return RetrievalResult(
                chunks=rrf_chunks[: request.top_k],
                sanitized_query=sanitized_query,
                retrieval_mode="hybrid_rrf",
                rerank_degraded=False,
                fallback_reason=None,
                embedding_latency_ms=embedding_latency_ms,
                rerank_latency_ms=0.0,
                db_latency_ms=db_latency_ms,
                vector_candidate_count=len(vector_rows),
                fts_candidate_count=len(fts_rows),
                rrf_candidate_count=len(rrf_chunks),
            )

        if not rrf_chunks:
            return RetrievalResult(
                chunks=[],
                sanitized_query=sanitized_query,
                retrieval_mode="hybrid_reranked",
                rerank_degraded=False,
                fallback_reason=None,
                embedding_latency_ms=embedding_latency_ms,
                rerank_latency_ms=0.0,
                db_latency_ms=db_latency_ms,
                vector_candidate_count=len(vector_rows),
                fts_candidate_count=len(fts_rows),
                rrf_candidate_count=0,
            )

        rerank_start = self._clock()
        try:
            ranked_items = await self._rerank_client.rerank(
                query=sanitized_query,
                documents=[chunk.content for chunk in rrf_chunks],
                top_n=request.top_k,
            )
        except RerankUnavailableError as exc:
            rerank_latency_ms = max(0.0, (self._clock() - rerank_start) * 1000.0)
            logger.warning(
                "HybridRetriever rerank failed open to hybrid_rrf_fallback: fallback_reason=%s "
                "account_id=%s caller_clearance=%d",
                exc.reason,
                request.account_id,
                request.caller_clearance,
            )
            return RetrievalResult(
                chunks=rrf_chunks[: request.top_k],
                sanitized_query=sanitized_query,
                retrieval_mode="hybrid_rrf_fallback",
                rerank_degraded=True,
                fallback_reason=exc.reason,
                embedding_latency_ms=embedding_latency_ms,
                rerank_latency_ms=rerank_latency_ms,
                db_latency_ms=db_latency_ms,
                vector_candidate_count=len(vector_rows),
                fts_candidate_count=len(fts_rows),
                rrf_candidate_count=len(rrf_chunks),
            )

        rerank_latency_ms = max(0.0, (self._clock() - rerank_start) * 1000.0)
        reranked_chunks: list[RetrievedChunk] = []
        for item in ranked_items[: request.top_k]:
            base_chunk = rrf_chunks[item.index]
            reranked_chunks.append(
                base_chunk.model_copy(
                    update={
                        "score": item.relevance_score,
                        "rerank_score": item.relevance_score,
                    }
                )
            )

        return RetrievalResult(
            chunks=reranked_chunks,
            sanitized_query=sanitized_query,
            retrieval_mode="hybrid_reranked",
            rerank_degraded=False,
            fallback_reason=None,
            embedding_latency_ms=embedding_latency_ms,
            rerank_latency_ms=rerank_latency_ms,
            db_latency_ms=db_latency_ms,
            vector_candidate_count=len(vector_rows),
            fts_candidate_count=len(fts_rows),
            rrf_candidate_count=len(rrf_chunks),
        )

    @staticmethod
    def _rows_to_fts_chunks(rows: Sequence[_DbCandidateRow]) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                doc_id=row.doc_id,
                policy_version=row.policy_version,
                effective_from=row.effective_from,
                effective_to=row.effective_to,
                account_id=row.account_id,
                clearance_level=row.clearance_level,
                content=row.content,
                score=row.metric,
                vector_rank=None,
                fts_rank=rank,
                rerank_score=None,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    async def retrieve_vector_only_with_connection(
        self,
        conn: psycopg.AsyncConnection[Any],
        request: RetrievalRequest,
    ) -> list[RetrievedChunk]:
        """Run permission-filtered vector-only search (used by offline eval baselines)."""
        if self._embedding_client is None:
            raise EmbeddingUnavailableError(
                "Embedding client is not configured.",
                reason="embedding_not_configured",
            )
        as_of = request.as_of or datetime.now(UTC)
        sanitized_query = sanitize_rag_query(request.query)
        if not sanitized_query:
            return []

        raw_vector = await self._embedding_client.embed_query(sanitized_query)
        vector_literal = format_vector_literal(
            raw_vector,
            expected_dimensions=self._expected_dimensions,
        )
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(self._iterative_scan_sql)
            await cur.execute(
                _VECTOR_SEARCH_SQL,
                (
                    vector_literal,
                    request.caller_clearance,
                    request.account_id,
                    as_of,
                    as_of,
                    vector_literal,
                    request.top_k,
                ),
            )
            rows = [_row_to_candidate(row) for row in await cur.fetchall()]
        rows.sort(key=lambda row: (row.metric, row.chunk_id))

        return [
            RetrievedChunk(
                chunk_id=row.chunk_id,
                doc_id=row.doc_id,
                policy_version=row.policy_version,
                effective_from=row.effective_from,
                effective_to=row.effective_to,
                account_id=row.account_id,
                clearance_level=row.clearance_level,
                content=row.content,
                score=max(0.0, 1.0 - row.metric),
                vector_rank=rank,
                fts_rank=None,
                rerank_score=None,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    async def _run_fts_only_query(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        tsquery_expr: str | None,
        account_id: int | None,
        caller_clearance: int,
        as_of: datetime,
        limit: int,
    ) -> list[_DbCandidateRow]:
        if tsquery_expr is None:
            return []
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(
                _FTS_SEARCH_SQL,
                (
                    tsquery_expr,
                    caller_clearance,
                    account_id,
                    as_of,
                    as_of,
                    tsquery_expr,
                    limit,
                ),
            )
            return [_row_to_candidate(row) for row in await cur.fetchall()]

    async def _run_hybrid_db_queries(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        vector_literal: str,
        tsquery_expr: str | None,
        account_id: int | None,
        caller_clearance: int,
        as_of: datetime,
        branch_limit: int,
    ) -> tuple[list[_DbCandidateRow], list[_DbCandidateRow]]:
        async with conn.transaction(), conn.cursor() as cur:
            await cur.execute(self._iterative_scan_sql)
            await cur.execute(
                _VECTOR_SEARCH_SQL,
                (
                    vector_literal,
                    caller_clearance,
                    account_id,
                    as_of,
                    as_of,
                    vector_literal,
                    branch_limit,
                ),
            )
            vector_rows = [_row_to_candidate(row) for row in await cur.fetchall()]
            vector_rows.sort(key=lambda row: (row.metric, row.chunk_id))

            if tsquery_expr is None:
                fts_rows: list[_DbCandidateRow] = []
            else:
                await cur.execute(
                    _FTS_SEARCH_SQL,
                    (
                        tsquery_expr,
                        caller_clearance,
                        account_id,
                        as_of,
                        as_of,
                        tsquery_expr,
                        branch_limit,
                    ),
                )
                fts_rows = [_row_to_candidate(row) for row in await cur.fetchall()]

        return vector_rows, fts_rows
