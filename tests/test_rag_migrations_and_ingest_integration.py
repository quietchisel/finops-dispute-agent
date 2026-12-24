"""Live PG16 integration tests for 0002 rag.policy_chunks migration and ingest pipeline."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.rag.ingest import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DeterministicHashEmbedder,
    format_vector_literal,
    ingest_policy_chunks,
    load_policy_corpus,
    prepare_policy_chunks,
)
from finops_agent.rag.tokenizer import FinOpsTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data" / "policies" / "finops_policies_v1.json"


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
    mcp_core_user: str = Field(default="mcp_core_app", alias="MCP_CORE_DB_USER")
    mcp_core_password: SecretStr = Field(default=SecretStr(""), alias="MCP_CORE_DB_PASSWORD")


def _conninfo(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


@pytest.mark.integration
def test_0002_migration_double_run_idempotency_and_schema_objects() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    migrations_dir = resolve_migrations_dir()

    first_report = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)
    second_report = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)

    seen_first = first_report.applied + first_report.skipped
    assert "0001_audit_core_and_pii_vault" in seen_first
    assert "0002_rag_policy_chunks" in seen_first
    assert second_report.applied == ()
    assert "0001_audit_core_and_pii_vault" in second_report.skipped
    assert "0002_rag_policy_chunks" in second_report.skipped

    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT tableowner
            FROM pg_tables
            WHERE schemaname = 'rag' AND tablename = 'policy_chunks'
            """
        )
        owner_row = cur.fetchone()
        assert owner_row == (env.superuser,)

        # Verify generated STORED tsv column exists.
        cur.execute(
            """
            SELECT a.attgenerated, format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute AS a
            JOIN pg_class AS c ON c.oid = a.attrelid
            JOIN pg_namespace AS n ON n.oid = c.relnamespace
            WHERE n.nspname = 'rag'
              AND c.relname = 'policy_chunks'
              AND a.attname = 'tsv'
              AND NOT a.attisdropped
            """
        )
        tsv_row = cur.fetchone()
        assert tsv_row == ("s", "tsvector")

        # Verify HNSW, GIN, and ACL validity indexes exist with expected access methods.
        cur.execute(
            """
            SELECT idx.relname, am.amname
            FROM pg_index AS i
            JOIN pg_class AS tbl ON tbl.oid = i.indrelid
            JOIN pg_namespace AS n ON n.oid = tbl.relnamespace
            JOIN pg_class AS idx ON idx.oid = i.indexrelid
            JOIN pg_am AS am ON am.oid = idx.relam
            WHERE n.nspname = 'rag' AND tbl.relname = 'policy_chunks'
            """
        )
        indexes = dict(cur.fetchall())
        assert indexes.get("idx_rag_policy_chunks_embedding_hnsw") == "hnsw"
        assert indexes.get("idx_rag_policy_chunks_tsv_gin") == "gin"
        assert indexes.get("idx_rag_policy_chunks_acl_validity") == "btree"


@pytest.mark.integration
def test_rag_policy_chunks_least_privilege_matrix() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    mcp_dsn = _conninfo(
        env,
        user=env.mcp_core_user,
        password=env.mcp_core_password.get_secret_value(),
    )

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    dummy_vec = format_vector_literal(
        [1.0] + [0.0] * (DEFAULT_EMBEDDING_DIMENSIONS - 1),
        expected_dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
    )

    # agent_app: SELECT allowed; INSERT/UPDATE/DELETE/TRUNCATE forbidden.
    with psycopg.connect(agent_dsn, autocommit=True) as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
            cur.execute("SELECT COUNT(*) FROM rag.policy_chunks")
            count_row = cur.fetchone()
            assert count_row is not None and count_row[0] >= 0

        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege, match="policy_chunks"),
            conn.cursor() as cur,
        ):
            cur.execute(
                """
                INSERT INTO rag.policy_chunks (
                    chunk_id, doc_id, policy_version, effective_from,
                    content, tokenized_content, embedding
                )
                VALUES (
                    'PRIV-PROBE:v1:c0', 'PRIV-PROBE', '1', %s,
                    'probe', 'probe', %s::public.vector
                )
                """,
                (datetime(2026, 1, 1, tzinfo=UTC), dummy_vec),
            )

        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege, match="policy_chunks"),
            conn.cursor() as cur,
        ):
            cur.execute(
                "UPDATE rag.policy_chunks SET is_active = FALSE WHERE chunk_id = 'PRIV-PROBE:v1:c0'"
            )

        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege, match="policy_chunks"),
            conn.cursor() as cur,
        ):
            cur.execute("DELETE FROM rag.policy_chunks WHERE chunk_id = 'PRIV-PROBE:v1:c0'")

        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege, match="policy_chunks"),
            conn.cursor() as cur,
        ):
            cur.execute("TRUNCATE TABLE rag.policy_chunks")

    # mcp_core_app: SELECT explicitly blocked.
    with (
        psycopg.connect(mcp_dsn, autocommit=True) as mcp_conn,
        pytest.raises(psycopg.errors.InsufficientPrivilege),
        mcp_conn.cursor() as cur,
    ):
        cur.execute("SELECT chunk_id FROM rag.policy_chunks LIMIT 1")


@pytest.mark.integration
def test_idempotent_corpus_ingest_and_chinese_fts_tsquery(tmp_path: Path) -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    records = load_policy_corpus(CORPUS_PATH)
    tokenizer = FinOpsTokenizer(cache_file=tmp_path / "integration_jieba.cache")
    embedder = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIMENSIONS)
    prepared = prepare_policy_chunks(records, tokenizer=tokenizer, embedder=embedder)
    corpus_ids = [chunk.chunk_id for chunk in prepared]

    try:
        with psycopg.connect(admin_dsn, autocommit=False) as admin_conn:
            with admin_conn.transaction(), admin_conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)",
                    (corpus_ids,),
                )

            first_ingest = ingest_policy_chunks(admin_conn, prepared)
            assert first_ingest.total == len(prepared)
            assert first_ingest.inserted == len(prepared)
            assert first_ingest.updated == 0

            second_ingest = ingest_policy_chunks(admin_conn, prepared)
            assert second_ingest.total == len(prepared)
            assert second_ingest.inserted == 0
            assert second_ingest.updated == len(prepared)

        with psycopg.connect(agent_dsn, autocommit=True) as agent_conn:
            with agent_conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM rag.policy_chunks WHERE chunk_id = ANY(%s)",
                    (corpus_ids,),
                )
                assert cur.fetchone() == (len(prepared),)

                # Verify generated tsv contains tokenized Chinese terms ('盗刷', '拒付').
                cur.execute(
                    """
                    SELECT tsv::text
                    FROM rag.policy_chunks
                    WHERE chunk_id = 'FINOPS-POL-001:v2:c1'
                    """
                )
                tsv_row = cur.fetchone()
                assert tsv_row is not None
                assert "'盗刷'" in tsv_row[0]
                assert "'拒付'" in tsv_row[0]

            # Verify build_or_tsquery with PII placeholder + tsquery metacharacters executes
            # cleanly via to_tsquery('simple', ...) and matches expected active policy rows.
            tsquery_expr = tokenizer.build_or_tsquery(
                "我的 PII:BANK_CARD_1 遭遇盗刷 & !恶意注入\uff0c怎么申请拒付和挂失\uff1f"
            )
            assert tsquery_expr is not None

            with agent_conn.transaction(), agent_conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                cur.execute(
                    """
                    SELECT chunk_id
                    FROM rag.policy_chunks
                    WHERE is_active = TRUE
                      AND account_id IS NULL
                      AND clearance_level <= 1
                      AND effective_from <= NOW()
                      AND (effective_to IS NULL OR effective_to > NOW())
                      AND tsv @@ to_tsquery('simple', %s)
                    ORDER BY chunk_id
                    """,
                    (tsquery_expr,),
                )
                matched_ids = [row[0] for row in cur.fetchall()]

            assert "FINOPS-POL-001:v2:c0" in matched_ids
            assert "FINOPS-POL-001:v2:c1" in matched_ids
            assert "FINOPS-POL-001:v1:c0" not in matched_ids
            assert "FINOPS-POL-006:v1:c0" not in matched_ids
            assert "FINOPS-TENANT-101:v1:c0" not in matched_ids
            assert "FINOPS-RISK-001:v1:c0" not in matched_ids

            # Positive vector query proof under agent_app (search_path excludes public, so
            # public.vector and OPERATOR(public.<=>) must resolve cleanly via USAGE on public).
            query_tokens = tokenizer.tokenize_for_fts("信用卡盗刷 72小时 紧急挂失 拒付")
            query_vec = format_vector_literal(
                embedder.embed_text(query_tokens),
                expected_dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
            )
            with agent_conn.transaction(), agent_conn.cursor() as cur:
                cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                cur.execute(
                    """
                    SELECT chunk_id, embedding OPERATOR(public.<=>) %s::public.vector AS dist
                    FROM rag.policy_chunks
                    ORDER BY dist
                    LIMIT 3
                    """,
                    (query_vec,),
                )
                vec_rows = cur.fetchall()

            assert len(vec_rows) == 3
            for row_chunk_id, dist in vec_rows:
                assert isinstance(row_chunk_id, str)
                assert math.isfinite(float(dist))
    finally:
        with (
            psycopg.connect(admin_dsn, autocommit=True) as cleanup_conn,
            cleanup_conn.cursor() as cur,
        ):
            cur.execute(
                "DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)",
                (corpus_ids,),
            )
