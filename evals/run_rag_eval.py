"""Offline (zero-cost) and opt-in live Golden Evaluation runner for Hybrid RAG.

Usage:
    uv run --no-sync python -m evals.run_rag_eval --mode offline
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import httpx
import psycopg
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field, field_validator

from finops_agent.config import Settings
from finops_agent.db.migrate import MigrationConfigError, MigrationSettings
from finops_agent.rag.clients import (
    DashScopeEmbeddingClient,
    DashScopeRerankClient,
    is_placeholder_or_missing_api_key,
)
from finops_agent.rag.ingest import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    MAX_PG_BIGINT,
    DeterministicHashEmbedder,
    ingest_policy_chunks,
    load_policy_corpus,
    prepare_policy_chunks,
)
from finops_agent.rag.retriever import HybridRetriever, RetrievalRequest
from finops_agent.rag.tokenizer import FinOpsTokenizer

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = REPO_ROOT / "evals" / "rag_eval_cases.json"
DEFAULT_CORPUS_PATH = REPO_ROOT / "data" / "policies" / "finops_policies_v1.json"
DEFAULT_MIN_RECALL_AT_5 = 0.85
DEFAULT_MAX_DEGRADATION_RATE = 0.0
_STUB_VECTOR_COSINE_THRESHOLD = 0.999


class RagEvalCase(BaseModel):
    """Schema for a single golden RAG retrieval evaluation case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    query: str = Field(min_length=1)
    account_id: int | None = Field(default=None, ge=0, le=MAX_PG_BIGINT)
    caller_clearance: int = Field(default=1, ge=0, le=32767)
    as_of: datetime
    expected_chunk_ids: list[str] = Field(min_length=1)
    forbidden_chunk_ids: list[str] = Field(default_factory=list)

    @field_validator("account_id", "caller_clearance", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Integer field must not be a bool.")
        return value

    @field_validator("as_of")
    @classmethod
    def _validate_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("as_of must be timezone-aware.")
        return value


class CaseOutcome(BaseModel):
    """Per-case evaluation result for a single retrieval strategy."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    retrieved_ids: list[str]
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    acl_violations: list[str]
    retrieval_mode: str
    rerank_degraded: bool
    fallback_reason: str | None = None


class StrategyMetrics(BaseModel):
    """Aggregated retrieval quality and safety metrics for one strategy."""

    model_config = ConfigDict(extra="forbid")

    strategy: str
    case_count: int
    recall_at_3: float
    recall_at_5: float
    mrr: float
    acl_violations: int
    degradation_rate: float
    outcomes: list[CaseOutcome]


class EvalReport(BaseModel):
    """Full structured report emitted by ``run_rag_eval``."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["offline", "live"]
    cases_path: str
    corpus_path: str
    min_recall_at_5: float
    max_degradation_rate: float = DEFAULT_MAX_DEGRADATION_RATE
    passed: bool
    strategies: dict[str, StrategyMetrics]


class _OfflineTokenizedHashEmbedder:
    """Async offline embedder projecting jieba-tokenized queries into the corpus hash space."""

    def __init__(
        self,
        *,
        tokenizer: FinOpsTokenizer,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    ) -> None:
        self._tokenizer = tokenizer
        self._hash_embedder = DeterministicHashEmbedder(dimensions=dimensions)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    def _embed_one(self, text: str) -> list[float]:
        tokenized = self._tokenizer.tokenize_for_fts(text)
        return self._hash_embedder.embed_text(tokenized or text)


def load_eval_cases(cases_path: Path) -> list[RagEvalCase]:
    """Load and validate the JSON golden RAG evaluation cases."""
    if not cases_path.is_file():
        raise FileNotFoundError(f"Eval cases file not found: {cases_path}")
    raw_data: Any = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("Eval cases JSON must be a non-empty list.")
    return [RagEvalCase.model_validate(item) for item in cast(list[Any], raw_data)]


def _parse_pg_vector_text(vector_text: str) -> list[float]:
    stripped = vector_text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        raise ValueError("Unexpected pgvector text representation.")
    inner = stripped[1:-1].strip()
    if not inner:
        return []
    return [float(part) for part in inner.split(",")]


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


async def _verify_live_corpus_alignment(
    agent_pool: AsyncConnectionPool[Any],
    *,
    cases: Sequence[RagEvalCase],
    dimensions: int,
    skip_ingest: bool,
    embedding_model: str,
) -> None:
    """Guard ``--mode live`` against missing corpus rows or offline stub vectors."""
    if skip_ingest:
        logger.warning(
            "Running --mode live with --skip-ingest; assuming rag.policy_chunks was already "
            "ingested with live model '%s'.",
            embedding_model,
        )

    expected_ids = sorted({cid for case in cases for cid in case.expected_chunk_ids})
    async with agent_pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT chunk_id, tokenized_content, embedding::text
            FROM rag.policy_chunks
            WHERE chunk_id = ANY(%s)
            ORDER BY chunk_id ASC
            """,
            (expected_ids,),
        )
        rows = await cur.fetchall()

    present_ids = {str(row[0]) for row in rows}
    missing_ids = [cid for cid in expected_ids if cid not in present_ids]
    if missing_ids:
        raise ValueError(
            f"Live eval corpus alignment failed: {len(missing_ids)} expected chunk(s) missing "
            f"from rag.policy_chunks (first missing: {missing_ids[0]}). "
            "Run 'python -m finops_agent.rag.ingest --mode live --corpus ...' first."
        )

    stub_embedder = DeterministicHashEmbedder(dimensions=dimensions)
    for row in rows[:3]:
        chunk_id = str(row[0])
        tokenized_content = str(row[1])
        stored_vec = _parse_pg_vector_text(str(row[2]))
        if len(stored_vec) != dimensions:
            continue
        stub_vec = stub_embedder.embed_text(tokenized_content)
        if _cosine_similarity(stored_vec, stub_vec) >= _STUB_VECTOR_COSINE_THRESHOLD:
            raise ValueError(
                f"Live eval aborted: chunk '{chunk_id}' in rag.policy_chunks holds offline "
                "DeterministicHashEmbedder stub vectors instead of live cloud embeddings. "
                "Re-ingest with 'python -m finops_agent.rag.ingest --mode live --corpus ...'."
            )


def _score_case(
    *,
    case: RagEvalCase,
    retrieved_ids: list[str],
    retrieval_mode: str,
    rerank_degraded: bool,
    fallback_reason: str | None,
) -> CaseOutcome:
    expected = set(case.expected_chunk_ids)
    forbidden = set(case.forbidden_chunk_ids)
    top3 = set(retrieved_ids[:3])
    top5 = set(retrieved_ids[:5])

    recall_at_3 = len(expected & top3) / len(expected)
    recall_at_5 = len(expected & top5) / len(expected)

    rr = 0.0
    for rank, cid in enumerate(retrieved_ids[:5], start=1):
        if cid in expected:
            rr = 1.0 / rank
            break

    violations = [cid for cid in retrieved_ids if cid in forbidden]
    return CaseOutcome(
        case_id=case.case_id,
        retrieved_ids=retrieved_ids,
        recall_at_3=recall_at_3,
        recall_at_5=recall_at_5,
        reciprocal_rank=rr,
        acl_violations=violations,
        retrieval_mode=retrieval_mode,
        rerank_degraded=rerank_degraded,
        fallback_reason=fallback_reason,
    )


def _aggregate_strategy(strategy: str, outcomes: list[CaseOutcome]) -> StrategyMetrics:
    count = len(outcomes)
    if count == 0:
        return StrategyMetrics(
            strategy=strategy,
            case_count=0,
            recall_at_3=0.0,
            recall_at_5=0.0,
            mrr=0.0,
            acl_violations=0,
            degradation_rate=0.0,
            outcomes=[],
        )
    return StrategyMetrics(
        strategy=strategy,
        case_count=count,
        recall_at_3=sum(o.recall_at_3 for o in outcomes) / count,
        recall_at_5=sum(o.recall_at_5 for o in outcomes) / count,
        mrr=sum(o.reciprocal_rank for o in outcomes) / count,
        acl_violations=sum(len(o.acl_violations) for o in outcomes),
        degradation_rate=sum(1 for o in outcomes if o.rerank_degraded) / count,
        outcomes=outcomes,
    )


def _ingest_offline_corpus(
    *,
    admin_conninfo: str,
    corpus_path: Path,
    tokenizer: FinOpsTokenizer,
    dimensions: int,
) -> None:
    records = load_policy_corpus(corpus_path)
    embedder = DeterministicHashEmbedder(dimensions=dimensions)
    prepared = prepare_policy_chunks(
        records,
        tokenizer=tokenizer,
        embedder=embedder,
        expected_dimensions=dimensions,
    )
    with psycopg.connect(admin_conninfo, autocommit=False) as conn:
        ingest_policy_chunks(conn, prepared, expected_dimensions=dimensions)


async def run_eval(
    *,
    mode: Literal["offline", "live"],
    cases_path: Path = DEFAULT_CASES_PATH,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    min_recall_at_5: float = DEFAULT_MIN_RECALL_AT_5,
    max_degradation_rate: float = DEFAULT_MAX_DEGRADATION_RATE,
    settings: Settings | None = None,
    admin_conninfo: str | None = None,
    agent_conninfo: str | None = None,
    skip_ingest: bool = False,
    cache_file: str | None = None,
) -> EvalReport:
    """Execute golden RAG evaluation against live PG16 under least-privilege ``agent_app``."""
    if not math.isfinite(max_degradation_rate) or not (0.0 <= max_degradation_rate <= 1.0):
        raise ValueError("max_degradation_rate must be in [0.0, 1.0].")

    resolved_settings = settings or Settings()
    cases = load_eval_cases(cases_path)
    tokenizer = FinOpsTokenizer(cache_file=cache_file or resolved_settings.jieba_cache_file)
    await asyncio.to_thread(tokenizer.preload)

    resolved_agent_conninfo = agent_conninfo or resolved_settings.build_db_conninfo()
    if not resolved_agent_conninfo:
        raise ValueError("Agent database connection settings are not configured.")

    if mode == "offline" and not skip_ingest:
        resolved_admin_conninfo = admin_conninfo or MigrationSettings().build_conninfo()
        await asyncio.to_thread(
            _ingest_offline_corpus,
            admin_conninfo=resolved_admin_conninfo,
            corpus_path=corpus_path,
            tokenizer=tokenizer,
            dimensions=resolved_settings.embedding_dimensions,
        )

    strategies: dict[str, StrategyMetrics] = {}

    async with AsyncConnectionPool(
        conninfo=resolved_agent_conninfo,
        min_size=1,
        max_size=4,
        open=False,
        kwargs={"connect_timeout": resolved_settings.db_connect_timeout_seconds},
    ) as agent_pool:
        if mode == "offline":
            offline_embedder = _OfflineTokenizedHashEmbedder(
                tokenizer=tokenizer,
                dimensions=resolved_settings.embedding_dimensions,
            )
            fts_retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=None,
                rerank_client=None,
                iterative_scan=resolved_settings.pgvector_iterative_scan,
                expected_dimensions=resolved_settings.embedding_dimensions,
            )
            hybrid_retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=offline_embedder,
                rerank_client=None,
                iterative_scan=resolved_settings.pgvector_iterative_scan,
                expected_dimensions=resolved_settings.embedding_dimensions,
            )

            fts_outcomes: list[CaseOutcome] = []
            vec_outcomes: list[CaseOutcome] = []
            rrf_outcomes: list[CaseOutcome] = []

            for case in cases:
                req = RetrievalRequest(
                    query=case.query,
                    account_id=case.account_id,
                    caller_clearance=case.caller_clearance,
                    as_of=case.as_of,
                    top_k=5,
                )

                fts_res = await fts_retriever.retrieve(req)
                fts_outcomes.append(
                    _score_case(
                        case=case,
                        retrieved_ids=[c.chunk_id for c in fts_res.chunks],
                        retrieval_mode=fts_res.retrieval_mode,
                        rerank_degraded=fts_res.rerank_degraded,
                        fallback_reason=fts_res.fallback_reason,
                    )
                )

                async with agent_pool.connection() as conn:
                    vec_chunks = await hybrid_retriever.retrieve_vector_only_with_connection(
                        conn, req
                    )
                vec_outcomes.append(
                    _score_case(
                        case=case,
                        retrieved_ids=[c.chunk_id for c in vec_chunks],
                        retrieval_mode="vector_only",
                        rerank_degraded=False,
                        fallback_reason=None,
                    )
                )

                rrf_res = await hybrid_retriever.retrieve(req)
                rrf_outcomes.append(
                    _score_case(
                        case=case,
                        retrieved_ids=[c.chunk_id for c in rrf_res.chunks],
                        retrieval_mode=rrf_res.retrieval_mode,
                        rerank_degraded=rrf_res.rerank_degraded,
                        fallback_reason=rrf_res.fallback_reason,
                    )
                )

            strategies["fts_only"] = _aggregate_strategy("fts_only", fts_outcomes)
            strategies["vector_only"] = _aggregate_strategy("vector_only", vec_outcomes)
            strategies["hybrid_rrf"] = _aggregate_strategy("hybrid_rrf", rrf_outcomes)
            primary_strategy = "hybrid_rrf"
        else:
            if is_placeholder_or_missing_api_key(resolved_settings.embedding_api_key):
                raise ValueError(
                    "Live eval requires a non-placeholder EMBEDDING_API_KEY environment variable."
                )
            await _verify_live_corpus_alignment(
                agent_pool,
                cases=cases,
                dimensions=resolved_settings.embedding_dimensions,
                skip_ingest=skip_ingest,
                embedding_model=resolved_settings.embedding_model,
            )
            async with httpx.AsyncClient() as http_client:
                embedding_client = DashScopeEmbeddingClient(
                    http_client=http_client,
                    base_url=resolved_settings.embedding_base_url,
                    model=resolved_settings.embedding_model,
                    api_key=resolved_settings.embedding_api_key,
                    dimensions=resolved_settings.embedding_dimensions,
                )
                rerank_client = (
                    None
                    if is_placeholder_or_missing_api_key(resolved_settings.rerank_api_key)
                    else DashScopeRerankClient(
                        http_client=http_client,
                        base_url=resolved_settings.rerank_base_url,
                        model=resolved_settings.rerank_model,
                        api_key=resolved_settings.rerank_api_key,
                    )
                )
                live_retriever = HybridRetriever(
                    pool=agent_pool,
                    tokenizer=tokenizer,
                    embedding_client=embedding_client,
                    rerank_client=rerank_client,
                    iterative_scan=resolved_settings.pgvector_iterative_scan,
                    expected_dimensions=resolved_settings.embedding_dimensions,
                )
                live_outcomes: list[CaseOutcome] = []
                for case in cases:
                    req = RetrievalRequest(
                        query=case.query,
                        account_id=case.account_id,
                        caller_clearance=case.caller_clearance,
                        as_of=case.as_of,
                        top_k=5,
                    )
                    res = await live_retriever.retrieve(req)
                    live_outcomes.append(
                        _score_case(
                            case=case,
                            retrieved_ids=[c.chunk_id for c in res.chunks],
                            retrieval_mode=res.retrieval_mode,
                            rerank_degraded=res.rerank_degraded,
                            fallback_reason=res.fallback_reason,
                        )
                    )
                strategies["hybrid_live"] = _aggregate_strategy("hybrid_live", live_outcomes)
                primary_strategy = "hybrid_live"

    total_acl_violations = sum(metric.acl_violations for metric in strategies.values())
    primary_metrics = strategies[primary_strategy]
    degradation_ok = (
        True if mode == "offline" else primary_metrics.degradation_rate <= max_degradation_rate
    )
    passed = (
        total_acl_violations == 0
        and primary_metrics.recall_at_5 >= min_recall_at_5
        and degradation_ok
    )

    return EvalReport(
        mode=mode,
        cases_path=str(cases_path),
        corpus_path=str(corpus_path),
        min_recall_at_5=min_recall_at_5,
        max_degradation_rate=max_degradation_rate,
        passed=passed,
        strategies=strategies,
    )


def format_summary_table(report: EvalReport) -> str:
    """Format a compact human-readable metrics table."""
    lines = [
        f"RAG Golden Eval ({report.mode}) — passed={report.passed} "
        f"(min_recall@5={report.min_recall_at_5:.2f}, "
        f"max_degradation={report.max_degradation_rate:.1%})",
        f"{'Strategy':<14} {'Cases':>5} {'Recall@3':>9} {'Recall@5':>9} "
        f"{'MRR':>7} {'ACL Viol':>9} {'Degraded':>9}",
        "-" * 68,
    ]
    for name, m in report.strategies.items():
        lines.append(
            f"{name:<14} {m.case_count:>5d} {m.recall_at_3:>9.4f} {m.recall_at_5:>9.4f} "
            f"{m.mrr:>7.4f} {m.acl_violations:>9d} {m.degradation_rate:>8.1%}"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run_rag_eval",
        description="Run FinOps RAG golden evaluation (default: zero-cost offline PG16 mode).",
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Evaluation mode: offline ($0 deterministic hash on PG16) or live (DashScope).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help="Path to rag_eval_cases.json.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS_PATH,
        help="Path to policy corpus JSON used for offline admin ingest.",
    )
    parser.add_argument(
        "--min-recall-at-5",
        type=float,
        default=DEFAULT_MIN_RECALL_AT_5,
        help=f"Minimum Recall@5 threshold for primary strategy (default: {DEFAULT_MIN_RECALL_AT_5}).",
    )
    parser.add_argument(
        "--max-degradation-rate",
        type=float,
        default=DEFAULT_MAX_DEGRADATION_RATE,
        help=(
            "Maximum permitted runtime degradation rate in --mode live "
            f"(default: {DEFAULT_MAX_DEGRADATION_RATE})."
        ),
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip admin corpus ingest before running offline evaluation.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to write full JSON eval report.",
    )
    parser.add_argument(
        "--cache-file",
        type=str,
        default=None,
        help="Optional jieba cache file path override.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m evals.run_rag_eval``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None

    try:
        report = asyncio.run(
            run_eval(
                mode=args.mode,
                cases_path=args.cases,
                corpus_path=args.corpus,
                min_recall_at_5=args.min_recall_at_5,
                max_degradation_rate=args.max_degradation_rate,
                skip_ingest=args.skip_ingest,
                cache_file=args.cache_file,
            ),
            loop_factory=loop_factory,
        )
    except (MigrationConfigError, OSError, psycopg.Error, ValueError) as exc:
        logger.error("RAG evaluation failed: %s", exc)
        return 2

    print(format_summary_table(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        logger.info("Wrote JSON eval report to %s", args.json_out)

    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
