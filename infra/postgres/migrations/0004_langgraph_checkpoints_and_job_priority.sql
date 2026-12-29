-- Migration 0004: Offline LangGraph 3.3.0 checkpoint tables in schema `langgraph`
-- and priority/backoff/control-job extensions on `audit.agent_jobs`
-- (ADR-0001 & ADR-0003 Amendments 2026-12-25).
--
-- Runs inside the single-transaction admin migration runner (`finops_agent.db.migrate`).
-- Non-concurrent index creation is mandatory inside a transaction block.

-- =============================================================================
-- 1. Provision `langgraph` schema tables (aligned with langgraph-checkpoint-postgres 3.3.0)
-- =============================================================================

SET LOCAL search_path TO langgraph;

CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);

CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);

-- Idempotent parity with upstream migration v=4 (nullable blob for empty sentinel).
ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP NOT NULL;

CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);

-- Idempotent parity with upstream migration v=9 (task_path column).
ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT '';

-- Non-concurrent thread lookup indexes (upstream v=6..8 without CONCURRENTLY).
CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx
    ON checkpoints (thread_id);

CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx
    ON checkpoint_blobs (thread_id);

CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx
    ON checkpoint_writes (thread_id);

-- Pre-seed all upstream migration versions v=0..9 (including v=5 placeholder).
INSERT INTO checkpoint_migrations (v)
SELECT generate_series(0, 9)
ON CONFLICT (v) DO NOTHING;

-- Least-privilege table grants:
-- - Objects remain owned by superuser (no DDL/CREATE or TRUNCATE for runtime roles).
-- - `agent_app` receives DML-only grants exclusively on the three runtime checkpoint tables.
-- - `langgraph.checkpoint_migrations` is strictly admin-only.
-- - `PUBLIC` and `mcp_core_app` are explicitly isolated.
REVOKE CREATE ON SCHEMA langgraph FROM PUBLIC, agent_app, mcp_core_app;
REVOKE ALL ON ALL TABLES IN SCHEMA langgraph FROM PUBLIC, agent_app, mcp_core_app;
REVOKE ALL ON TABLE langgraph.checkpoint_migrations FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE
    langgraph.checkpoints,
    langgraph.checkpoint_blobs,
    langgraph.checkpoint_writes
TO agent_app;

-- =============================================================================
-- 2. Upgrade `audit.agent_jobs` for job kinds, priority, backoff, and nullable message_id
-- =============================================================================

ALTER TABLE audit.agent_jobs
    ADD COLUMN IF NOT EXISTS job_kind TEXT NOT NULL DEFAULT 'chatwoot_message',
    ADD COLUMN IF NOT EXISTS priority SMALLINT NOT NULL DEFAULT 10,
    ADD COLUMN IF NOT EXISTS available_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

ALTER TABLE audit.agent_jobs
    ALTER COLUMN message_id DROP NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'audit.agent_jobs'::regclass
          AND conname = 'chk_agent_jobs_job_kind'
    ) THEN
        ALTER TABLE audit.agent_jobs
            ADD CONSTRAINT chk_agent_jobs_job_kind CHECK (
                job_kind IN ('chatwoot_message', 'approval_resume', 'approval_expire')
            );
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'audit.agent_jobs'::regclass
          AND conname = 'chk_agent_jobs_priority_non_negative'
    ) THEN
        ALTER TABLE audit.agent_jobs
            ADD CONSTRAINT chk_agent_jobs_priority_non_negative CHECK (priority >= 0);
    END IF;

    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint
        WHERE conrelid = 'audit.agent_jobs'::regclass
          AND conname = 'chk_agent_jobs_kind_message_priority'
    ) THEN
        ALTER TABLE audit.agent_jobs
            ADD CONSTRAINT chk_agent_jobs_kind_message_priority CHECK (
                (job_kind = 'chatwoot_message' AND message_id IS NOT NULL)
                OR (
                    job_kind IN ('approval_resume', 'approval_expire')
                    AND message_id IS NULL
                    AND priority = 0
                )
            );
    END IF;
END
$$;

-- Replace unconditional UNIQUE (account_id, message_id, event_type) with a partial
-- unique index scoped to non-null message_id so control jobs can coexist per thread.
DO $$
DECLARE
    v_conname TEXT;
BEGIN
    SELECT c.conname
    INTO v_conname
    FROM pg_constraint c
    WHERE c.conrelid = 'audit.agent_jobs'::regclass
      AND c.contype = 'u'
      AND (
          SELECT array_agg(a.attname::text ORDER BY u.ord)
          FROM unnest(c.conkey) WITH ORDINALITY AS u(attnum, ord)
          JOIN pg_attribute a
            ON a.attrelid = c.conrelid
           AND a.attnum = u.attnum
      ) = ARRAY['account_id', 'message_id', 'event_type'];

    IF v_conname IS NOT NULL THEN
        EXECUTE format('ALTER TABLE audit.agent_jobs DROP CONSTRAINT %I', v_conname);
    END IF;
END
$$;

CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_jobs_message_event
    ON audit.agent_jobs (account_id, message_id, event_type)
    WHERE message_id IS NOT NULL;

-- Replace dequeue index to support priority-first, backoff-aware candidate selection
-- while keeping `uq_agent_jobs_active_conversation` intact.
DROP INDEX IF EXISTS audit.idx_agent_jobs_dequeue;

CREATE INDEX IF NOT EXISTS idx_agent_jobs_dequeue
    ON audit.agent_jobs (account_id, conversation_id, priority, created_at, available_at)
    WHERE status IN ('queued', 'running');
