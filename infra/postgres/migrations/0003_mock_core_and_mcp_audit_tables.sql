-- Migration 0003: Simulated core banking tables (mock_core), MCP/HITL
-- governance tables (audit), and strict bidirectional least-privilege grants
-- (ADR-0001 / ADR-0002 / ADR-0003 Amendments 2026-12-25).

-- =============================================================================
-- 1. mock_core schema tables (solely accessible to mcp_core_app)
-- =============================================================================

CREATE TABLE IF NOT EXISTS mock_core.accounts (
    core_account_id TEXT PRIMARY KEY,
    chatwoot_account_id BIGINT NOT NULL CHECK (chatwoot_account_id >= 0),
    holder_name TEXT NOT NULL,
    account_no TEXT NOT NULL,
    card_no TEXT NOT NULL,
    id_card TEXT NOT NULL,
    phone TEXT NOT NULL,
    email TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'CNY',
    balance_cents BIGINT NOT NULL,
    ledger_version BIGINT NOT NULL DEFAULT 1 CHECK (ledger_version >= 1),
    status TEXT NOT NULL CHECK (status IN ('active', 'frozen', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (chatwoot_account_id, core_account_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_mock_core_accounts_tenant_card_no
    ON mock_core.accounts (chatwoot_account_id, card_no);

CREATE UNIQUE INDEX IF NOT EXISTS uq_mock_core_accounts_tenant_account_no
    ON mock_core.accounts (chatwoot_account_id, account_no);

CREATE TABLE IF NOT EXISTS mock_core.transactions (
    transaction_id TEXT PRIMARY KEY,
    core_account_id TEXT NOT NULL,
    chatwoot_account_id BIGINT NOT NULL CHECK (chatwoot_account_id >= 0),
    tx_type TEXT NOT NULL CHECK (
        tx_type IN ('debit', 'credit', 'dispute_adjustment', 'fee_reversal')
    ),
    amount_cents BIGINT NOT NULL CHECK (
        amount_cents <> 0 AND amount_cents > -9223372036854775808
    ),
    currency TEXT NOT NULL DEFAULT 'CNY',
    merchant_name TEXT NOT NULL,
    counterparty_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK (status IN ('posted', 'pending', 'reversed')),
    idempotency_key TEXT,
    occurred_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (chatwoot_account_id, core_account_id)
        REFERENCES mock_core.accounts (chatwoot_account_id, core_account_id),
    UNIQUE (chatwoot_account_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_mock_core_transactions_tenant_account_occurred
    ON mock_core.transactions (
        chatwoot_account_id,
        core_account_id,
        occurred_at DESC,
        transaction_id DESC
    );

CREATE TABLE IF NOT EXISTS mock_core.disputes (
    dispute_id TEXT PRIMARY KEY,
    core_account_id TEXT NOT NULL,
    transaction_id TEXT REFERENCES mock_core.transactions (transaction_id),
    chatwoot_account_id BIGINT NOT NULL CHECK (chatwoot_account_id >= 0),
    reason_code TEXT NOT NULL,
    claimed_amount_cents BIGINT NOT NULL CHECK (claimed_amount_cents > 0),
    approved_amount_cents BIGINT CHECK (
        approved_amount_cents IS NULL OR approved_amount_cents >= 0
    ),
    status TEXT NOT NULL CHECK (status IN ('open', 'under_review', 'resolved', 'rejected')),
    resolution_note TEXT NOT NULL DEFAULT '',
    version BIGINT NOT NULL DEFAULT 1 CHECK (version >= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (chatwoot_account_id, core_account_id)
        REFERENCES mock_core.accounts (chatwoot_account_id, core_account_id)
);

CREATE INDEX IF NOT EXISTS idx_mock_core_disputes_tenant_account_created
    ON mock_core.disputes (chatwoot_account_id, core_account_id, created_at DESC, dispute_id DESC);

-- =============================================================================
-- 2. audit governance tables (solely accessible to agent_app)
-- =============================================================================

CREATE TABLE IF NOT EXISTS audit.system_controls (
    key TEXT PRIMARY KEY,
    value_bool BOOLEAN NOT NULL DEFAULT FALSE,
    reason TEXT NOT NULL DEFAULT '',
    updated_by TEXT NOT NULL DEFAULT 'system',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

INSERT INTO audit.system_controls (key, value_bool, reason, updated_by)
VALUES ('emergency_stop', FALSE, 'default initialized', 'migration')
ON CONFLICT (key) DO NOTHING;

CREATE TABLE IF NOT EXISTS audit.mcp_idempotency_ledger (
    account_id BIGINT NOT NULL CHECK (account_id >= 0),
    idempotency_key TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('in_progress', 'succeeded', 'failed')),
    response_json JSONB,
    core_account_id TEXT,
    amount_cents BIGINT CHECK (
        amount_cents IS NULL OR amount_cents > -9223372036854775808
    ),
    job_id UUID,
    fencing_epoch BIGINT,
    proposal_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (account_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_mcp_idempotency_rolling_window
    ON audit.mcp_idempotency_ledger (account_id, tool_name, core_account_id, created_at)
    WHERE status IN ('in_progress', 'succeeded');

CREATE TABLE IF NOT EXISTS audit.hitl_proposals (
    proposal_id UUID PRIMARY KEY,
    account_id BIGINT NOT NULL CHECK (account_id >= 0),
    conversation_id BIGINT NOT NULL CHECK (conversation_id >= 0),
    core_account_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('L2', 'L3')),
    required_approvals SMALLINT NOT NULL CHECK (required_approvals IN (1, 2)),
    amount_cents BIGINT NOT NULL DEFAULT 0 CHECK (amount_cents > -9223372036854775808),
    proposal_hash TEXT NOT NULL,
    payload_json JSONB NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('pending', 'approved', 'rejected', 'expired', 'executed')
    ),
    expires_at TIMESTAMPTZ NOT NULL,
    executed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (
        (tool_name = 'issue_dispute_adjustment' AND amount_cents <> 0)
        OR (tool_name <> 'issue_dispute_adjustment' AND amount_cents = 0)
    ),
    CHECK (
        (risk_level = 'L2' AND required_approvals = 1)
        OR (risk_level = 'L3' AND required_approvals = 2)
    ),
    CHECK (
        (status = 'executed' AND executed_at IS NOT NULL)
        OR (status <> 'executed' AND executed_at IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS idx_audit_hitl_proposals_thread_status
    ON audit.hitl_proposals (account_id, conversation_id, status);

CREATE INDEX IF NOT EXISTS idx_audit_hitl_proposals_pending_expires
    ON audit.hitl_proposals (expires_at)
    WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS audit.hitl_approvals (
    approval_id BIGSERIAL PRIMARY KEY,
    proposal_id UUID NOT NULL REFERENCES audit.hitl_proposals (proposal_id) ON DELETE RESTRICT,
    operator_id TEXT NOT NULL CHECK (length(btrim(operator_id)) > 0),
    operator_role TEXT NOT NULL,
    decision TEXT NOT NULL CHECK (decision IN ('approved', 'rejected')),
    comment TEXT NOT NULL DEFAULT '',
    decided_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (proposal_id, operator_id)
);

-- =============================================================================
-- 3. Strict bidirectional least-privilege grants (zero DELETE for both roles)
-- =============================================================================

REVOKE ALL ON TABLE mock_core.accounts FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE mock_core.accounts TO mcp_core_app;

REVOKE ALL ON TABLE mock_core.transactions FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE mock_core.transactions TO mcp_core_app;

REVOKE ALL ON TABLE mock_core.disputes FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE mock_core.disputes TO mcp_core_app;

REVOKE ALL ON TABLE audit.system_controls FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT ON TABLE audit.system_controls TO agent_app;

REVOKE ALL ON TABLE audit.mcp_idempotency_ledger FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE audit.mcp_idempotency_ledger TO agent_app;

REVOKE ALL ON TABLE audit.hitl_proposals FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT, UPDATE ON TABLE audit.hitl_proposals TO agent_app;

REVOKE ALL ON TABLE audit.hitl_approvals FROM PUBLIC, agent_app, mcp_core_app;
GRANT SELECT, INSERT ON TABLE audit.hitl_approvals TO agent_app;

REVOKE ALL ON SEQUENCE audit.hitl_approvals_approval_id_seq FROM PUBLIC, agent_app, mcp_core_app;
GRANT USAGE, SELECT ON SEQUENCE audit.hitl_approvals_approval_id_seq TO agent_app;
