-- Migration 0001: Audit core tables, conversation serialization index,
-- encrypted PII vault, and asymmetric least-privilege table grants (ADR-0001).

CREATE TABLE IF NOT EXISTS audit.agent_jobs (
    job_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    delivery_id TEXT NOT NULL UNIQUE,
    account_id BIGINT NOT NULL,
    conversation_id BIGINT NOT NULL,
    message_id BIGINT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued' CHECK (
        status IN ('queued', 'running', 'completed', 'failed', 'dead_letter')
    ),
    fencing_epoch BIGINT NOT NULL DEFAULT 0,
    lease_owner TEXT,
    lease_until TIMESTAMPTZ,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    payload_sha256 TEXT NOT NULL,
    redacted_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    last_error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (status <> 'running' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL)),
    UNIQUE (account_id, message_id, event_type)
);

-- Enforce strict per-(account_id, conversation_id) mutual exclusion for active jobs (ADR-0001).
CREATE UNIQUE INDEX IF NOT EXISTS uq_agent_jobs_active_conversation
    ON audit.agent_jobs (account_id, conversation_id)
    WHERE status = 'running';

-- Support efficient worker dequeue and expired-lease reclamation scans over active rows only.
CREATE INDEX IF NOT EXISTS idx_agent_jobs_dequeue
    ON audit.agent_jobs (account_id, conversation_id, created_at, lease_until)
    WHERE status IN ('queued', 'running');

CREATE TABLE IF NOT EXISTS audit.audit_events (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID REFERENCES audit.agent_jobs (job_id),
    trace_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_events_job_id
    ON audit.audit_events (job_id);

CREATE INDEX IF NOT EXISTS idx_audit_events_thread_created
    ON audit.audit_events (thread_id, created_at);

CREATE TABLE IF NOT EXISTS audit.pii_vault (
    session_id TEXT NOT NULL,
    placeholder TEXT NOT NULL,
    pii_type TEXT NOT NULL,
    value_hmac TEXT NOT NULL,
    ciphertext TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (session_id, placeholder),
    UNIQUE (session_id, pii_type, value_hmac)
);

CREATE INDEX IF NOT EXISTS idx_pii_vault_expires_at
    ON audit.pii_vault (expires_at);

-- Asymmetric table-level least-privilege grants:
-- - audit.schema_migrations: admin-only (no application role access)
-- - audit.agent_jobs: agent_app may SELECT/INSERT/UPDATE (no DELETE/TRUNCATE)
-- - audit.audit_events: append-only for agent_app (SELECT/INSERT only)
-- - audit.pii_vault: full DML for agent_app (permits physical TTL/closeout purge)
-- - mcp_core_app: explicitly revoked from all audit tables
REVOKE ALL ON TABLE audit.schema_migrations FROM PUBLIC, agent_app, mcp_core_app;

REVOKE ALL ON TABLE audit.agent_jobs FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE audit.agent_jobs TO agent_app;

REVOKE ALL ON TABLE audit.audit_events FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT ON TABLE audit.audit_events TO agent_app;

REVOKE ALL ON TABLE audit.pii_vault FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE audit.pii_vault TO agent_app;
