"""Live PG16 integration tests for HybridRetriever, HNSW filter starvation, and offline eval."""

from __future__ import annotations

import math
import secrets
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx
import psycopg
import pytest
import respx
from evals.run_rag_eval import DEFAULT_CASES_PATH, run_eval
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.config import Settings
from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.rag.clients import (
    AsyncCircuitBreaker,
    DashScopeEmbeddingClient,
    DashScopeRerankClient,
    RerankResultItem,
)
from finops_agent.rag.ingest import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DeterministicHashEmbedder,
    PreparedPolicyChunk,
    ingest_policy_chunks,
    load_policy_corpus,
    prepare_policy_chunks,
)
from finops_agent.rag.retriever import VECTOR_SEARCH_SQL, HybridRetriever, RetrievalRequest
from finops_agent.rag.tokenizer import FinOpsTokenizer
from finops_agent.rag.vectors import format_vector_literal

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data" / "policies" / "finops_policies_v1.json"
EMBED_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBED_ENDPOINT = f"{EMBED_BASE_URL}/embeddings"
RERANK_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"


def _ephemeral_test_key() -> str:
    return f"sk-integration-{secrets.token_hex(12)}"


class _IntegrationEnv(BaseSettings):
    """Test-only settings loader reading CI env vars or local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    agent_db: str = Field(default="finops_agent", alias="POSTGRES_DB")
    superuser: str = Field(default="postgres", alias="POSTGRES_SUPERUSER")
    superuser_password: SecretStr = Field(
        default=SecretStr(""), alias="POSTGRES_SUPERUSER_PASSWORD"
    )
    agent_user: str = Field(default="agent_app", alias="POSTGRES_USER")
    agent_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")


def _conninfo(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


def _plan_contains_index(plan_node: dict[str, Any], index_name: str) -> bool:
    if plan_node.get("Index Name") == index_name:
        return True
    children = cast(list[Any], plan_node.get("Plans", []))
    return any(
        _plan_contains_index(cast(dict[str, Any], child), index_name)
        for child in children
        if isinstance(child, dict)
    )


class _TokenizedHashAsyncEmbedder:
    """Offline async embedder matching DeterministicHashEmbedder corpus vectors."""

    def __init__(self, *, tokenizer: FinOpsTokenizer, dimensions: int) -> None:
        self._tokenizer = tokenizer
        self._embedder = DeterministicHashEmbedder(dimensions=dimensions)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [await self.embed_query(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        tokenized = self._tokenizer.tokenize_for_fts(text)
        return self._embedder.embed_text(tokenized or text)


class _ConstantVectorEmbedder:
    """Async embedder returning a fixed unit vector for HNSW starvation tests."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [list(self._vector) for _ in texts]

    async def embed_query(self, text: str) -> list[float]:
        _ = text
        return list(self._vector)


class _SpyReranker:
    """Spy reranker used to verify fts_only_fallback NEVER invokes cloud rerank."""

    def __init__(self) -> None:
        self.calls: int = 0

    async def rerank(
        self,
        *,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankResultItem]:
        _ = (query, documents, top_n)
        self.calls += 1
        return [RerankResultItem(index=0, relevance_score=1.0)]


def _unit_vector(
    dim0: float, dim1: float, dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
) -> list[float]:
    norm = math.sqrt(dim0 * dim0 + dim1 * dim1)
    vec = [0.0] * dimensions
    vec[0] = dim0 / norm
    vec[1] = dim1 / norm
    return vec


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_acl_and_temporal_prefilter_matrix(tmp_path: Path) -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "acl_jieba.cache")
    records = load_policy_corpus(CORPUS_PATH)
    embedder = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
    prepared = prepare_policy_chunks(records, tokenizer=tokenizer, embedder=embedder)
    corpus_ids = [chunk.chunk_id for chunk in prepared]

    try:
        with psycopg.connect(admin_dsn, autocommit=False) as admin_conn:
            ingest_policy_chunks(admin_conn, prepared)

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, open=False
        ) as agent_pool:
            retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=_TokenizedHashAsyncEmbedder(
                    tokenizer=tokenizer, dimensions=DEFAULT_EMBEDDING_DIMENSIONS
                ),
                rerank_client=None,
                iterative_scan="relaxed_order",
            )
            now_2026 = datetime(2026, 12, 25, tzinfo=UTC)

            # 1. account_id=None sees ONLY global active clearance<=1 policies.
            res_global = await retriever.retrieve(
                RetrievalRequest(
                    query="联名卡 公务卡 盗刷 重复扣款 跨境数字钱包 反洗钱 恶意拒付",
                    account_id=None,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=5,
                )
            )
            assert res_global.retrieval_mode == "hybrid_rrf"
            assert res_global.rerank_degraded is False
            assert res_global.fallback_reason is None
            global_ids = {c.chunk_id for c in res_global.chunks}
            assert "FINOPS-TENANT-101:v1:c0" not in global_ids
            assert "FINOPS-TENANT-202:v1:c0" not in global_ids
            assert "FINOPS-RISK-001:v1:c0" not in global_ids
            assert "FINOPS-POL-006:v1:c0" not in global_ids
            assert "FINOPS-POL-001:v1:c0" not in global_ids
            assert all(c.account_id is None for c in res_global.chunks)
            assert all(c.clearance_level <= 1 for c in res_global.chunks)

            # 2. account_id=101 sees tenant 101 + global, NEVER tenant 202.
            res_t101 = await retriever.retrieve(
                RetrievalRequest(
                    query="华东零售银行联名卡 白金客户 盗刷 2小时 回呼 航空酒店公务卡",
                    account_id=101,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=5,
                )
            )
            t101_ids = [c.chunk_id for c in res_t101.chunks]
            assert "FINOPS-TENANT-101:v1:c0" in t101_ids
            assert "FINOPS-TENANT-202:v1:c0" not in t101_ids
            assert "FINOPS-RISK-001:v1:c0" not in t101_ids

            # 3. account_id=202 sees tenant 202 + global, NEVER tenant 101.
            res_t202 = await retriever.retrieve(
                RetrievalRequest(
                    query="企业差旅公务卡 航空酒店 预授权 重复扣款 华东零售银行联名卡",
                    account_id=202,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=5,
                )
            )
            t202_ids = [c.chunk_id for c in res_t202.chunks]
            assert "FINOPS-TENANT-202:v1:c0" in t202_ids
            assert "FINOPS-TENANT-101:v1:c0" not in t202_ids

            # 4. clearance=1 blocks FINOPS-RISK-001; clearance=3 retrieves it.
            res_c1 = await retriever.retrieve(
                RetrievalRequest(
                    query="高密级风控 反洗钱 STR 恶意拒付团伙 反欺诈专班",
                    account_id=None,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=5,
                )
            )
            assert "FINOPS-RISK-001:v1:c0" not in {c.chunk_id for c in res_c1.chunks}

            res_c3 = await retriever.retrieve(
                RetrievalRequest(
                    query="高密级风控 反洗钱 STR 恶意拒付团伙 反欺诈专班",
                    account_id=None,
                    caller_clearance=3,
                    as_of=now_2026,
                    top_k=5,
                )
            )
            assert "FINOPS-RISK-001:v1:c0" in {c.chunk_id for c in res_c3.chunks}

            # 5. Historical as_of boundary exactness:
            # FINOPS-POL-001:v1:c0 effective [2025-01-01T00:00:00Z, 2025-12-31T23:59:59Z)
            # FINOPS-POL-001:v2:c0 effective [2026-01-01T00:00:00Z, NULL)
            before_expiry = datetime(2025, 12, 31, 23, 59, 58, tzinfo=UTC)
            res_hist = await retriever.retrieve(
                RetrievalRequest(
                    query="信用卡盗刷 48小时 挂失 拒付",
                    account_id=None,
                    caller_clearance=1,
                    as_of=before_expiry,
                    top_k=5,
                )
            )
            hist_ids = {c.chunk_id for c in res_hist.chunks}
            assert "FINOPS-POL-001:v1:c0" in hist_ids
            assert "FINOPS-POL-001:v2:c0" not in hist_ids

            exact_expiry = datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC)
            res_exact_expiry = await retriever.retrieve(
                RetrievalRequest(
                    query="信用卡盗刷 48小时 挂失 拒付",
                    account_id=None,
                    caller_clearance=1,
                    as_of=exact_expiry,
                    top_k=5,
                )
            )
            assert "FINOPS-POL-001:v1:c0" not in {c.chunk_id for c in res_exact_expiry.chunks}

            exact_v2_start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
            res_v2_start = await retriever.retrieve(
                RetrievalRequest(
                    query="信用卡盗刷 72小时 紧急挂失",
                    account_id=None,
                    caller_clearance=1,
                    as_of=exact_v2_start,
                    top_k=5,
                )
            )
            assert "FINOPS-POL-001:v2:c0" in {c.chunk_id for c in res_v2_start.chunks}
            assert "FINOPS-POL-001:v1:c0" not in {c.chunk_id for c in res_v2_start.chunks}
    finally:
        with (
            psycopg.connect(admin_dsn, autocommit=True) as cleanup_conn,
            cleanup_conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)", (corpus_ids,))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hnsw_filter_starvation_recovered_by_iterative_scan_under_agent_app(
    tmp_path: Path,
) -> None:
    """Prove HNSW index usage via EXPLAIN, starvation with iterative_scan=off, and recovery."""
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "starvation_jieba.cache")
    tokenizer.preload()

    now = datetime(2026, 12, 25, tzinfo=UTC)
    query_vec = _unit_vector(1.0, 0.0)
    target_vec = _unit_vector(0.35, 0.9367)

    synthetic_chunks: list[PreparedPolicyChunk] = []
    # 72 noise rows whose vectors are nearly identical to query_vec (distance ~ 0).
    for idx in range(72):
        near_vec = _unit_vector(1.0, 0.0001 * (idx + 1))
        if idx % 3 == 0:
            # Expired row
            eff_from = now - timedelta(days=365)
            eff_to: datetime | None = now - timedelta(days=1)
            acct_id: int | None = 101
            clearance = 1
        elif idx % 3 == 1:
            # Other tenant row
            eff_from = now - timedelta(days=30)
            eff_to = None
            acct_id = 999
            clearance = 1
        else:
            # Higher clearance row
            eff_from = now - timedelta(days=30)
            eff_to = None
            acct_id = 101
            clearance = 5

        synthetic_chunks.append(
            PreparedPolicyChunk(
                chunk_id=f"STARVATION-NOISE-{idx:03d}:v1:c0",
                doc_id=f"STARVATION-NOISE-{idx:03d}",
                policy_version="1",
                chunk_index=0,
                effective_from=eff_from,
                effective_to=eff_to,
                is_active=True,
                account_id=acct_id,
                clearance_level=clearance,
                content=f"噪声策略条款编号{idx}",
                tokenized_content=f"噪声 策略 条款 {idx}",
                embedding=near_vec,
            )
        )

    target_chunk = PreparedPolicyChunk(
        chunk_id="STARVATION-TARGET:v1:c0",
        doc_id="STARVATION-TARGET",
        policy_version="1",
        chunk_index=0,
        effective_from=now - timedelta(days=30),
        effective_to=None,
        is_active=True,
        account_id=101,
        clearance_level=1,
        content="唯一合法可访问的星标风控条款",
        tokenized_content="唯一 合法 星标 风控 条款",
        embedding=target_vec,
    )
    synthetic_chunks.append(target_chunk)
    synthetic_ids = [chunk.chunk_id for chunk in synthetic_chunks]

    try:
        with psycopg.connect(admin_dsn, autocommit=False) as admin_conn:
            ingest_policy_chunks(admin_conn, synthetic_chunks)
        with psycopg.connect(admin_dsn, autocommit=True) as admin_conn, admin_conn.cursor() as cur:
            cur.execute("ANALYZE rag.policy_chunks")

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, open=False
        ) as agent_pool:
            req = RetrievalRequest(
                query="完全不命中FTS词项的向量召回探测",
                account_id=101,
                caller_clearance=1,
                as_of=now,
                top_k=5,
            )
            vec_literal = format_vector_literal(
                query_vec, expected_dimensions=DEFAULT_EMBEDDING_DIMENSIONS
            )

            # 1. Verify via EXPLAIN (FORMAT JSON) on a clean transaction that PG16
            #    ACTUALLY scans idx_rag_policy_chunks_embedding_hnsw.
            async with agent_pool.connection() as explain_conn:
                async with explain_conn.transaction(), explain_conn.cursor() as cur:
                    await cur.execute("SET LOCAL enable_seqscan = off")
                    await cur.execute("SET LOCAL enable_bitmapscan = off")
                    await cur.execute("SET LOCAL enable_sort = off")
                    await cur.execute("SET LOCAL hnsw.iterative_scan = off")
                    await cur.execute(
                        sql.SQL("EXPLAIN (FORMAT JSON) ") + sql.SQL(VECTOR_SEARCH_SQL),
                        (vec_literal, 1, 101, now, now, vec_literal, 5),
                    )
                    explain_row = await cur.fetchone()
                assert explain_row is not None
                plan_root = explain_row[0][0]["Plan"]
                assert _plan_contains_index(plan_root, "idx_rag_policy_chunks_embedding_hnsw"), (
                    f"Expected HNSW index scan in EXPLAIN plan, got: {plan_root}"
                )

            starved_retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=_ConstantVectorEmbedder(query_vec),
                rerank_client=None,
                iterative_scan="off",
            )
            recovered_retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=_ConstantVectorEmbedder(query_vec),
                rerank_client=None,
                iterative_scan="relaxed_order",
            )

            async with agent_pool.connection() as conn:
                try:
                    async with conn.cursor() as cur:
                        await cur.execute("SET enable_seqscan = off")
                        await cur.execute("SET enable_bitmapscan = off")
                        await cur.execute("SET enable_sort = off")

                    # 2. Negative control: iterative_scan="off" starves STARVATION-TARGET.
                    starved_vec = await starved_retriever.retrieve_vector_only_with_connection(
                        conn, req
                    )
                    assert "STARVATION-TARGET:v1:c0" not in [c.chunk_id for c in starved_vec]

                    # 3. Positive recovery: iterative_scan="relaxed_order" retrieves target under agent_app.
                    vec_only = await recovered_retriever.retrieve_vector_only_with_connection(
                        conn, req
                    )
                    hybrid_res = await recovered_retriever.retrieve_with_connection(conn, req)
                finally:
                    async with conn.cursor() as cur:
                        await cur.execute("RESET enable_seqscan")
                        await cur.execute("RESET enable_bitmapscan")
                        await cur.execute("RESET enable_sort")

            assert "STARVATION-TARGET:v1:c0" in [c.chunk_id for c in vec_only]
            assert "STARVATION-TARGET:v1:c0" in [c.chunk_id for c in hybrid_res.chunks]
            assert hybrid_res.retrieval_mode == "hybrid_rrf"
            assert hybrid_res.rerank_degraded is False
            for chunk in hybrid_res.chunks:
                assert not chunk.chunk_id.startswith("STARVATION-NOISE-")
    finally:
        with (
            psycopg.connect(admin_dsn, autocommit=True) as cleanup_conn,
            cleanup_conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)", (synthetic_ids,))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hybrid_retriever_end_to_end_modes_and_offline_eval_on_live_pg16(
    tmp_path: Path,
) -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env, user=env.superuser, password=env.superuser_password.get_secret_value()
    )
    agent_dsn = _conninfo(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    test_api_key = _ephemeral_test_key()

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "e2e_jieba.cache")
    records = load_policy_corpus(CORPUS_PATH)
    hash_embedder = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
    prepared = prepare_policy_chunks(records, tokenizer=tokenizer, embedder=hash_embedder)
    corpus_ids = [chunk.chunk_id for chunk in prepared]

    try:
        with psycopg.connect(admin_dsn, autocommit=False) as admin_conn:
            ingest_policy_chunks(admin_conn, prepared)

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, open=False
        ) as agent_pool:
            offline_embedder = _TokenizedHashAsyncEmbedder(
                tokenizer=tokenizer, dimensions=DEFAULT_EMBEDDING_DIMENSIONS
            )
            now_2026 = datetime(2026, 12, 25, tzinfo=UTC)

            # 0. Intentional unconfigured modes report rerank_degraded=False.
            fts_only_retriever = HybridRetriever(
                pool=agent_pool,
                tokenizer=tokenizer,
                embedding_client=None,
                rerank_client=None,
            )
            fts_only_res = await fts_only_retriever.retrieve(
                RetrievalRequest(
                    query="信用卡盗刷 72小时 挂失",
                    account_id=None,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=3,
                )
            )
            assert fts_only_res.retrieval_mode == "fts_only"
            assert fts_only_res.rerank_degraded is False
            assert fts_only_res.fallback_reason is None

            empty_res = await fts_only_retriever.retrieve(
                RetrievalRequest(
                    query="   \x00\t  ",
                    account_id=None,
                    caller_clearance=1,
                    as_of=now_2026,
                    top_k=3,
                )
            )
            assert empty_res.retrieval_mode == "fts_only"
            assert empty_res.rerank_degraded is False
            assert empty_res.fallback_reason is None
            assert empty_res.chunks == []

            # 1. hybrid_reranked mode (mocked DashScopeRerankClient promotes index 1 to #1).
            with respx.mock(assert_all_called=True) as mock:
                mock.post(RERANK_ENDPOINT).mock(
                    return_value=httpx.Response(
                        200,
                        json={
                            "output": {
                                "results": [
                                    {"index": 1, "relevance_score": 0.99},
                                    {"index": 0, "relevance_score": 0.81},
                                ]
                            }
                        },
                    )
                )
                async with httpx.AsyncClient() as http_client:
                    rerank_client = DashScopeRerankClient(
                        http_client=http_client,
                        base_url=RERANK_ENDPOINT,
                        model="gte-rerank-v2",
                        api_key=test_api_key,
                    )
                    retriever = HybridRetriever(
                        pool=agent_pool,
                        tokenizer=tokenizer,
                        embedding_client=offline_embedder,
                        rerank_client=rerank_client,
                    )
                    reranked_res = await retriever.retrieve(
                        RetrievalRequest(
                            query="信用卡盗刷 72小时 挂失 拒付",
                            account_id=None,
                            caller_clearance=1,
                            as_of=now_2026,
                            top_k=2,
                        )
                    )

            assert reranked_res.retrieval_mode == "hybrid_reranked"
            assert reranked_res.rerank_degraded is False
            assert reranked_res.fallback_reason is None
            assert len(reranked_res.chunks) == 2
            assert reranked_res.chunks[0].rerank_score == pytest.approx(0.99)
            assert reranked_res.chunks[1].rerank_score == pytest.approx(0.81)

            # 2. hybrid_rrf_fallback mode (rerank 3s timeout -> Fail-Open to RRF).
            with respx.mock(assert_all_called=True) as mock:
                mock.post(RERANK_ENDPOINT).mock(side_effect=httpx.ReadTimeout("3s timeout"))
                async with httpx.AsyncClient() as http_client:
                    rerank_client = DashScopeRerankClient(
                        http_client=http_client,
                        base_url=RERANK_ENDPOINT,
                        model="gte-rerank-v2",
                        api_key=test_api_key,
                    )
                    retriever = HybridRetriever(
                        pool=agent_pool,
                        tokenizer=tokenizer,
                        embedding_client=offline_embedder,
                        rerank_client=rerank_client,
                    )
                    rrf_fallback_res = await retriever.retrieve(
                        RetrievalRequest(
                            query="信用卡盗刷 72小时 挂失 拒付",
                            account_id=None,
                            caller_clearance=1,
                            as_of=now_2026,
                            top_k=3,
                        )
                    )

            assert rrf_fallback_res.retrieval_mode == "hybrid_rrf_fallback"
            assert rrf_fallback_res.rerank_degraded is True
            assert rrf_fallback_res.fallback_reason == "rerank_timeout"
            assert "FINOPS-POL-001:v2:c0" in {c.chunk_id for c in rrf_fallback_res.chunks}

            # 3. fts_only_fallback mode (embedding fails 3x -> circuit opens; 0 HTTP calls on 4th;
            # rerank MUST NOT be called; Chinese 2-char keywords + filler words + PII recall via OR FTS).
            spy_reranker = _SpyReranker()
            breaker = AsyncCircuitBreaker(failure_threshold=3, cooldown_seconds=60.0)
            with respx.mock(assert_all_called=False) as mock:
                embed_route = mock.post(EMBED_ENDPOINT).mock(
                    return_value=httpx.Response(503, json={"message": "outage"})
                )
                async with httpx.AsyncClient() as http_client:
                    failing_embedder = DashScopeEmbeddingClient(
                        http_client=http_client,
                        base_url=EMBED_BASE_URL,
                        model="text-embedding-v3",
                        api_key=test_api_key,
                        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
                        max_retries=0,
                        circuit_breaker=breaker,
                    )
                    degraded_retriever = HybridRetriever(
                        pool=agent_pool,
                        tokenizer=tokenizer,
                        embedding_client=failing_embedder,
                        rerank_client=spy_reranker,
                    )
                    fts_query = RetrievalRequest(
                        query=(
                            "您好啊请问一下\uff0c我的信用卡 PII:BANK_CARD_1 好像被盗刷了\uff0c"
                            "怎么赶紧挂失和拒付呢\uff1f"
                        ),
                        account_id=None,
                        caller_clearance=1,
                        as_of=now_2026,
                        top_k=5,
                    )

                    # First 3 calls trip circuit breaker while falling back cleanly to FTS.
                    for _ in range(3):
                        res = await degraded_retriever.retrieve(fts_query)
                        assert res.retrieval_mode == "fts_only_fallback"
                        assert res.rerank_degraded is True
                        assert res.fallback_reason == "embedding_service_unavailable"
                    assert embed_route.call_count == 3

                    # 4th call fails fast via OPEN circuit breaker with ZERO HTTP calls.
                    open_res = await degraded_retriever.retrieve(fts_query)
                    assert embed_route.call_count == 3
                    assert open_res.retrieval_mode == "fts_only_fallback"
                    assert open_res.rerank_degraded is True
                    assert open_res.fallback_reason == "embedding_circuit_open"
                    assert open_res.vector_candidate_count == 0
                    assert open_res.rrf_candidate_count == 0
                    assert "PII:" not in open_res.sanitized_query
                    assert "银行卡" in open_res.sanitized_query
                    recalled_ids = {c.chunk_id for c in open_res.chunks}
                    assert "FINOPS-POL-001:v2:c0" in recalled_ids
                    assert "FINOPS-POL-001:v2:c1" in recalled_ids
                    assert "FINOPS-POL-001:v1:c0" not in recalled_ids
                    assert spy_reranker.calls == 0

        # 4. Run offline golden eval runner end-to-end against live PG16 under agent_app.
        eval_report = await run_eval(
            mode="offline",
            cases_path=DEFAULT_CASES_PATH,
            corpus_path=CORPUS_PATH,
            settings=Settings(),
            admin_conninfo=admin_dsn,
            agent_conninfo=agent_dsn,
            skip_ingest=True,
            cache_file=str(tmp_path / "eval_jieba.cache"),
        )
        assert eval_report.passed is True
        for strategy_metrics in eval_report.strategies.values():
            assert strategy_metrics.acl_violations == 0
            assert strategy_metrics.degradation_rate == 0.0
        assert eval_report.strategies["hybrid_rrf"].recall_at_5 >= 0.85

        # 5. Live eval stub-vector guard rejects offline stub vectors in rag.policy_chunks.
        live_settings_kwargs: dict[str, Any] = {
            "_env_file": None,
            "EMBEDDING_API_KEY": SecretStr(test_api_key),
        }
        with pytest.raises(ValueError, match="stub vectors"):
            await run_eval(
                mode="live",
                cases_path=DEFAULT_CASES_PATH,
                corpus_path=CORPUS_PATH,
                settings=Settings(**live_settings_kwargs),
                agent_conninfo=agent_dsn,
                skip_ingest=True,
                cache_file=str(tmp_path / "eval_live_guard.cache"),
            )
    finally:
        with (
            psycopg.connect(admin_dsn, autocommit=True) as cleanup_conn,
            cleanup_conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)", (corpus_ids,))
