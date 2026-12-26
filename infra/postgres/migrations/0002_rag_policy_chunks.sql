-- Migration 0002: Hybrid RAG policy knowledge base table, HNSW + Chinese FTS
-- GIN indexes, ACL validity composite index, and least-privilege grants
-- (ADR-0001 Amendments 2026-12-25).

CREATE TABLE IF NOT EXISTS rag.policy_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    effective_from TIMESTAMPTZ NOT NULL,
    effective_to TIMESTAMPTZ NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    account_id BIGINT NULL,
    clearance_level SMALLINT NOT NULL DEFAULT 1 CHECK (clearance_level >= 0),
    content TEXT NOT NULL,
    tokenized_content TEXT NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', tokenized_content)) STORED,
    embedding public.vector(1024) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (effective_to IS NULL OR effective_to > effective_from),
    CHECK (char_length(btrim(content)) > 0),
    CHECK (char_length(btrim(tokenized_content)) > 0)
);

-- Vector similarity index (cosine distance; runtime queries MUST set
-- SET LOCAL hnsw.iterative_scan = relaxed_order inside a transaction).
CREATE INDEX IF NOT EXISTS idx_rag_policy_chunks_embedding_hnsw
    ON rag.policy_chunks
    USING hnsw (embedding vector_cosine_ops);

-- Chinese FTS GIN index over jieba-tokenized simple tsvector.
CREATE INDEX IF NOT EXISTS idx_rag_policy_chunks_tsv_gin
    ON rag.policy_chunks
    USING gin (tsv);

-- Pre-filter ACL and temporal validity composite index.
CREATE INDEX IF NOT EXISTS idx_rag_policy_chunks_acl_validity
    ON rag.policy_chunks (is_active, clearance_level, account_id, effective_from, effective_to);

-- Least-privilege table grants:
-- - agent_app: read-only (SELECT); offline CLI/migrations ingest as admin.
-- - mcp_core_app & PUBLIC: explicitly revoked.
REVOKE ALL ON TABLE rag.policy_chunks FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT ON TABLE rag.policy_chunks TO agent_app;
