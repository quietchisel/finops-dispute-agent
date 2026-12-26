"""Live PG16 integration tests for migration 0003, bidirectional DB isolation,
concurrent CoreBankingAdapter races, HITL approval uniqueness, and PII vault bridge.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.mcp.core_banking import (
    CoreBankingAdapter,
    InvalidStateTransitionError,
    LedgerConflictError,
)
from finops_agent.mcp.redaction import (
    PIITokenResolutionError,
    aredact_mcp_payload,
    build_vault_session_id,
    detokenize_and_canonicalize,
)
from finops_agent.mcp.seed import SEED_ACCOUNTS, SEED_DISPUTES, SEED_TRANSACTIONS, seed_mock_core
from finops_agent.privacy.redactor import PIIType
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault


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


async def _insert_ephemeral_account(
    admin_dsn: str,
    *,
    core_account_id: str,
    chatwoot_account_id: int = 1,
    balance_cents: int = 100_000,
    ledger_version: int = 1,
    status: str = "active",
    holder_name: str = "Test Holder",
    account_no: str | None = None,
    card_no: str | None = None,
) -> None:
    suffix = uuid.uuid4().hex[:10]
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO mock_core.accounts (
                core_account_id, chatwoot_account_id, holder_name,
                account_no, card_no, id_card, phone, email,
                currency, balance_cents, ledger_version, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'CNY', %s, %s, %s)
            """,
            (
                core_account_id,
                chatwoot_account_id,
                holder_name,
                account_no or f"6210{suffix}",
                card_no or f"6222{suffix}",
                "11010519491231002X",
                "13800138000",
                "ephemeral@example.com",
                balance_cents,
                ledger_version,
                status,
            ),
        )


async def _cleanup_ephemeral_account(admin_dsn: str, core_account_id: str) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            "DELETE FROM mock_core.disputes WHERE core_account_id = %s",
            (core_account_id,),
        )
        await cur.execute(
            "DELETE FROM mock_core.transactions WHERE core_account_id = %s",
            (core_account_id,),
        )
        await cur.execute(
            "DELETE FROM mock_core.accounts WHERE core_account_id = %s",
            (core_account_id,),
        )


@pytest.mark.integration
def test_migration_0003_and_seed_idempotency_and_system_controls() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )

    first_mig = run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    second_mig = run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    assert "0003_mock_core_and_mcp_audit_tables" in (first_mig.applied + first_mig.skipped)
    assert second_mig.applied == ()
    assert "0003_mock_core_and_mcp_audit_tables" in second_mig.skipped

    # Verify default emergency_stop row in audit.system_controls
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT value_bool, updated_by FROM audit.system_controls WHERE key = 'emergency_stop'"
        )
        row = cur.fetchone()
        assert row == (False, "migration")

    # Reset seed rows in FK-safe order to test strict clean-state insert vs update counts
    seed_account_ids = [acc.core_account_id for acc in SEED_ACCOUNTS]
    with (
        psycopg.connect(admin_dsn, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        cur.execute(
            "DELETE FROM mock_core.disputes WHERE core_account_id = ANY(%s)",
            (seed_account_ids,),
        )
        cur.execute(
            "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
            (seed_account_ids,),
        )
        cur.execute(
            "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
            (seed_account_ids,),
        )

    assert len(SEED_ACCOUNTS) == 4
    assert len(SEED_TRANSACTIONS) == 5
    assert len(SEED_DISPUTES) == 3

    # Seed twice consecutively from clean mock_core state
    first_seed = seed_mock_core(conninfo=admin_dsn)
    second_seed = seed_mock_core(conninfo=admin_dsn)

    assert first_seed.accounts_inserted == 4
    assert first_seed.accounts_updated == 0
    assert first_seed.transactions_inserted == 5
    assert first_seed.transactions_updated == 0
    assert first_seed.disputes_inserted == 3
    assert first_seed.disputes_updated == 0

    assert second_seed.accounts_inserted == 0
    assert second_seed.accounts_updated == 4
    assert second_seed.transactions_inserted == 0
    assert second_seed.transactions_updated == 5
    assert second_seed.disputes_inserted == 0
    assert second_seed.disputes_updated == 3


@pytest.mark.integration
@pytest.mark.asyncio
async def test_bidirectional_database_isolation_and_no_delete_grants() -> None:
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
    seed_mock_core(conninfo=admin_dsn)

    proposal_id = uuid.uuid4()
    idem_key = f"priv-idem-{uuid.uuid4()}"
    ctrl_key = f"priv-ctrl-{uuid.uuid4()}"
    core_id = f"ACC-PRIV-{uuid.uuid4().hex[:8]}"
    core_id_t2 = f"ACC-PRIV-T2-{uuid.uuid4().hex[:8]}"
    neg_proposal_id = uuid.uuid4()

    await _insert_ephemeral_account(admin_dsn, core_account_id=core_id, chatwoot_account_id=1)
    await _insert_ephemeral_account(admin_dsn, core_account_id=core_id_t2, chatwoot_account_id=2)

    try:
        # Admin/control-plane role owns audit.system_controls mutations
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                """
                INSERT INTO audit.system_controls (key, value_bool, reason, updated_by)
                VALUES (%s, TRUE, 'admin toggle check', 'postgres')
                """,
                (ctrl_key,),
            )

        # 1. agent_app: denied all mock_core.*; least-privilege grants on audit tables
        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
            for mock_table in ("accounts", "transactions", "disputes"):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    async with conn.cursor() as cur:
                        await cur.execute(
                            sql.SQL("SELECT 1 FROM mock_core.{} LIMIT 1").format(
                                sql.Identifier(mock_table)
                            )
                        )

            # audit.system_controls: SELECT allowed; INSERT/UPDATE/DELETE denied
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT value_bool FROM audit.system_controls WHERE key = %s",
                    (ctrl_key,),
                )
                assert await cur.fetchone() == (True,)

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.system_controls (key, value_bool, reason, updated_by)
                        VALUES (%s, FALSE, 'agent probe', 'agent_app')
                        """,
                        (f"{ctrl_key}-denied",),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE audit.system_controls SET value_bool = FALSE WHERE key = %s",
                        (ctrl_key,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM audit.system_controls WHERE key = %s",
                        (ctrl_key,),
                    )

            async with conn.cursor() as cur:
                # audit.mcp_idempotency_ledger: typed columns + SELECT/INSERT/UPDATE; no DELETE
                await cur.execute(
                    """
                    INSERT INTO audit.mcp_idempotency_ledger (
                        account_id, idempotency_key, tool_name, request_hash,
                        status, core_account_id, amount_cents
                    )
                    VALUES (1, %s, 'issue_dispute_adjustment', %s, 'in_progress', %s, -25000)
                    """,
                    (idem_key, "a" * 64, core_id),
                )
                await cur.execute(
                    """
                    UPDATE audit.mcp_idempotency_ledger
                    SET status = 'succeeded', response_json = '{"ok": true}'::jsonb
                    WHERE account_id = 1 AND idempotency_key = %s
                    """,
                    (idem_key,),
                )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        DELETE FROM audit.mcp_idempotency_ledger
                        WHERE account_id = 1 AND idempotency_key = %s
                        """,
                        (idem_key,),
                    )

            async with conn.cursor() as cur:
                # audit.hitl_proposals + audit.hitl_approvals (including BIGSERIAL sequence)
                await cur.execute(
                    """
                    INSERT INTO audit.hitl_proposals (
                        proposal_id, account_id, conversation_id, core_account_id,
                        tool_name, risk_level, required_approvals, amount_cents,
                        proposal_hash, payload_json, status, expires_at
                    )
                    VALUES (
                        %s, 1, 100, %s, 'issue_dispute_adjustment', 'L3', 2,
                        600000, %s, '{}'::jsonb, 'pending', %s
                    )
                    """,
                    (proposal_id, core_id, "b" * 64, datetime.now(UTC) + timedelta(hours=24)),
                )
                # Signed negative adjustment amount allowed on audit.hitl_proposals
                await cur.execute(
                    """
                    INSERT INTO audit.hitl_proposals (
                        proposal_id, account_id, conversation_id, core_account_id,
                        tool_name, risk_level, required_approvals, amount_cents,
                        proposal_hash, payload_json, status, expires_at
                    )
                    VALUES (
                        %s, 1, 100, %s, 'issue_dispute_adjustment', 'L2', 1,
                        -120000, %s, '{}'::jsonb, 'pending', %s
                    )
                    """,
                    (neg_proposal_id, core_id, "d" * 64, datetime.now(UTC) + timedelta(hours=24)),
                )
                await cur.execute(
                    """
                    INSERT INTO audit.hitl_approvals (
                        proposal_id, operator_id, operator_role, decision, comment
                    )
                    VALUES (%s, 'op-priv-1', 'risk_officer', 'approved', 'ok')
                    RETURNING approval_id
                    """,
                    (proposal_id,),
                )
                approval_row = await cur.fetchone()
                assert approval_row is not None and int(approval_row[0]) >= 1

            # audit.hitl_approvals is append-only (UPDATE and DELETE denied)
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE audit.hitl_approvals SET comment = 'tampered' WHERE proposal_id = %s",
                        (proposal_id,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM audit.hitl_approvals WHERE proposal_id = %s",
                        (proposal_id,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM audit.hitl_proposals WHERE proposal_id = %s",
                        (proposal_id,),
                    )

            # Schema coupled CHECK constraints on hitl_proposals & hitl_approvals
            with pytest.raises(psycopg.errors.CheckViolation):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, expires_at
                        )
                        VALUES (
                            %s, 1, 100, %s, 'issue_dispute_adjustment', 'L2', 2,
                            100000, %s, '{}'::jsonb, 'pending', %s
                        )
                        """,
                        (uuid.uuid4(), core_id, "e" * 64, datetime.now(UTC) + timedelta(hours=1)),
                    )

            with pytest.raises(psycopg.errors.CheckViolation):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, executed_at, expires_at
                        )
                        VALUES (
                            %s, 1, 100, %s, 'issue_dispute_adjustment', 'L2', 1,
                            100000, %s, '{}'::jsonb, 'executed', NULL, %s
                        )
                        """,
                        (uuid.uuid4(), core_id, "e" * 64, datetime.now(UTC) + timedelta(hours=1)),
                    )

            with pytest.raises(psycopg.errors.CheckViolation):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, expires_at
                        )
                        VALUES (
                            %s, 1, 100, %s, 'issue_dispute_adjustment', 'L2', 1,
                            -9223372036854775808, %s, '{}'::jsonb, 'pending', %s
                        )
                        """,
                        (uuid.uuid4(), core_id, "e" * 64, datetime.now(UTC) + timedelta(hours=1)),
                    )

            with pytest.raises(psycopg.errors.CheckViolation):
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES (%s, '   ', 'risk_officer', 'approved', 'blank operator')
                        """,
                        (proposal_id,),
                    )

        # 2. mcp_core_app: denied audit.*, rag.*, langgraph.*; composite tenant FK & scoped idem
        async with await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as mcp_conn:
            # Cross-tenant FK rejected on mock_core.transactions
            with pytest.raises(psycopg.errors.ForeignKeyViolation):
                async with mcp_conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO mock_core.transactions (
                            transaction_id, core_account_id, chatwoot_account_id,
                            tx_type, amount_cents, currency, merchant_name,
                            status, occurred_at
                        )
                        VALUES (%s, %s, 2, 'debit', -100, 'CNY', 'CrossTenant', 'posted', NOW())
                        """,
                        (f"TXN-XT-{uuid.uuid4().hex[:8]}", core_id),
                    )

            # Tenant-scoped idempotency_key allows identical key in two distinct tenants
            shared_idem_key = f"shared-tenant-idem-{uuid.uuid4().hex[:8]}"
            async with mcp_conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO mock_core.transactions (
                        transaction_id, core_account_id, chatwoot_account_id,
                        tx_type, amount_cents, currency, merchant_name,
                        status, idempotency_key, occurred_at
                    )
                    VALUES
                        (%s, %s, 1, 'dispute_adjustment', 1000, 'CNY', 'T1', 'posted', %s, NOW()),
                        (%s, %s, 2, 'dispute_adjustment', 1000, 'CNY', 'T2', 'posted', %s, NOW())
                    """,
                    (
                        f"TXN-T1-{uuid.uuid4().hex[:8]}",
                        core_id,
                        shared_idem_key,
                        f"TXN-T2-{uuid.uuid4().hex[:8]}",
                        core_id_t2,
                        shared_idem_key,
                    ),
                )

            for audit_table in (
                "schema_migrations",
                "agent_jobs",
                "audit_events",
                "pii_vault",
                "system_controls",
                "mcp_idempotency_ledger",
                "hitl_proposals",
                "hitl_approvals",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    async with mcp_conn.cursor() as cur:
                        await cur.execute(
                            sql.SQL("SELECT 1 FROM audit.{} LIMIT 1").format(
                                sql.Identifier(audit_table)
                            )
                        )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with mcp_conn.cursor() as cur:
                    await cur.execute("SELECT 1 FROM rag.policy_chunks LIMIT 1")

            async with mcp_conn.cursor() as cur:
                await cur.execute(
                    "SELECT has_schema_privilege(%s, 'langgraph', 'USAGE')",
                    (env.mcp_core_user,),
                )
                assert await cur.fetchone() == (False,)

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with mcp_conn.cursor() as cur:
                    await cur.execute("CREATE TABLE langgraph.mcp_probe (id INT)")

            for mock_table, pk_col in (
                ("accounts", "core_account_id"),
                ("transactions", "transaction_id"),
                ("disputes", "dispute_id"),
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    async with mcp_conn.cursor() as cur:
                        await cur.execute(
                            sql.SQL("DELETE FROM mock_core.{} WHERE {} = %s").format(
                                sql.Identifier(mock_table),
                                sql.Identifier(pk_col),
                            ),
                            (core_id,),
                        )
    finally:
        await _cleanup_ephemeral_account(admin_dsn, core_id)
        await _cleanup_ephemeral_account(admin_dsn, core_id_t2)
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                ([proposal_id, neg_proposal_id],),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                ([proposal_id, neg_proposal_id],),
            )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 1 AND idempotency_key = %s",
                (idem_key,),
            )
            await cur.execute(
                "DELETE FROM audit.system_controls WHERE key = %s",
                (ctrl_key,),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_dispute_adjustment_and_status_update_races() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    mcp_dsn = _conninfo(
        env,
        user=env.mcp_core_user,
        password=env.mcp_core_password.get_secret_value(),
    )

    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    adapter = CoreBankingAdapter()

    adj_acc_id = f"ACC-RACE-ADJ-{uuid.uuid4().hex[:8]}"
    status_acc_id = f"ACC-RACE-STAT-{uuid.uuid4().hex[:8]}"
    nonzero_close_acc_id = f"ACC-NONZERO-{uuid.uuid4().hex[:8]}"
    frozen_acc_id = f"ACC-FROZEN-{uuid.uuid4().hex[:8]}"
    closed_acc_id = f"ACC-CLOSED-{uuid.uuid4().hex[:8]}"

    await _insert_ephemeral_account(admin_dsn, core_account_id=adj_acc_id, balance_cents=500_000)
    await _insert_ephemeral_account(admin_dsn, core_account_id=status_acc_id, balance_cents=0)
    await _insert_ephemeral_account(
        admin_dsn, core_account_id=nonzero_close_acc_id, balance_cents=200_000
    )
    await _insert_ephemeral_account(
        admin_dsn, core_account_id=frozen_acc_id, balance_cents=100_000, status="frozen"
    )
    await _insert_ephemeral_account(
        admin_dsn, core_account_id=closed_acc_id, balance_cents=0, status="closed"
    )

    try:
        # 1. Two concurrent apply_dispute_adjustment calls at the same ledger_version=1
        async with (
            await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as conn_a,
            await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as conn_b,
        ):
            adj_results = await asyncio.gather(
                adapter.apply_dispute_adjustment(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=adj_acc_id,
                    expected_ledger_version=1,
                    amount_cents=25_000,
                    merchant_name="Dispute Refund A",
                    idempotency_key=f"race-adj-a-{uuid.uuid4()}",
                ),
                adapter.apply_dispute_adjustment(
                    conn_b,
                    chatwoot_account_id=1,
                    core_account_id=adj_acc_id,
                    expected_ledger_version=1,
                    amount_cents=25_000,
                    merchant_name="Dispute Refund B",
                    idempotency_key=f"race-adj-b-{uuid.uuid4()}",
                ),
                return_exceptions=True,
            )

            successes = [r for r in adj_results if not isinstance(r, BaseException)]
            conflicts = [r for r in adj_results if isinstance(r, LedgerConflictError)]
            assert len(successes) == 1
            assert len(conflicts) == 1
            assert conflicts[0].reason == "ledger_version_mismatch"

            final_acc = await adapter.get_account_summary(
                conn_a, chatwoot_account_id=1, core_account_id=adj_acc_id
            )
            assert final_acc is not None
            assert final_acc.balance_cents == 525_000
            assert final_acc.ledger_version == 2

            txs = await adapter.list_transactions(
                conn_a, chatwoot_account_id=1, core_account_id=adj_acc_id, limit=20
            )
            assert len(txs) == 1
            assert txs[0].amount_cents == 25_000

            # 2. Two concurrent update_account_status calls (active->frozen vs active->closed)
            status_results = await asyncio.gather(
                adapter.update_account_status(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=status_acc_id,
                    expected_ledger_version=1,
                    current_status="active",
                    target_status="frozen",
                ),
                adapter.update_account_status(
                    conn_b,
                    chatwoot_account_id=1,
                    core_account_id=status_acc_id,
                    expected_ledger_version=1,
                    current_status="active",
                    target_status="closed",
                ),
                return_exceptions=True,
            )

            status_successes = [r for r in status_results if not isinstance(r, BaseException)]
            status_conflicts = [r for r in status_results if isinstance(r, LedgerConflictError)]
            assert len(status_successes) == 1
            assert len(status_conflicts) == 1

            final_status_acc = await adapter.get_account_summary(
                conn_a, chatwoot_account_id=1, core_account_id=status_acc_id
            )
            assert final_status_acc is not None
            assert final_status_acc.ledger_version == 2
            assert final_status_acc.status in ("frozen", "closed")

            # 3. Frozen and closed accounts reject adjustments atomically
            with pytest.raises(LedgerConflictError) as frozen_exc:
                await adapter.apply_dispute_adjustment(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=frozen_acc_id,
                    expected_ledger_version=1,
                    amount_cents=10_000,
                    merchant_name="Frozen Attempt",
                    idempotency_key=f"frozen-attempt-{uuid.uuid4()}",
                )
            assert frozen_exc.value.reason == "account_frozen"
            frozen_after = await adapter.get_account_summary(
                conn_a, chatwoot_account_id=1, core_account_id=frozen_acc_id
            )
            assert frozen_after is not None
            assert frozen_after.balance_cents == 100_000
            assert frozen_after.ledger_version == 1

            with pytest.raises(LedgerConflictError) as closed_exc:
                await adapter.apply_dispute_adjustment(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=closed_acc_id,
                    expected_ledger_version=1,
                    amount_cents=10_000,
                    merchant_name="Closed Attempt",
                    idempotency_key=f"closed-attempt-{uuid.uuid4()}",
                )
            assert closed_exc.value.reason == "account_closed"

            # 4. Illegal transition closed -> active fails before SQL update
            with pytest.raises(InvalidStateTransitionError):
                await adapter.update_account_status(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=closed_acc_id,
                    expected_ledger_version=1,
                    current_status="closed",
                    target_status="active",
                )

            # 5. Non-zero balance account cannot be closed atomically
            with pytest.raises(LedgerConflictError) as close_exc:
                await adapter.update_account_status(
                    conn_a,
                    chatwoot_account_id=1,
                    core_account_id=nonzero_close_acc_id,
                    expected_ledger_version=1,
                    current_status="active",
                    target_status="closed",
                )
            assert close_exc.value.reason == "non_zero_balance_closure"
            nonzero_after = await adapter.get_account_summary(
                conn_a, chatwoot_account_id=1, core_account_id=nonzero_close_acc_id
            )
            assert nonzero_after is not None
            assert nonzero_after.status == "active"
            assert nonzero_after.ledger_version == 1
    finally:
        for acc_id in (
            adj_acc_id,
            status_acc_id,
            nonzero_close_acc_id,
            frozen_acc_id,
            closed_acc_id,
        ):
            await _cleanup_ephemeral_account(admin_dsn, acc_id)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_duplicate_l3_operator_approval_blocked_by_unique_constraint() -> None:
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
    proposal_id = uuid.uuid4()

    try:
        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn_a,
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn_b,
        ):
            async with conn_a.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.hitl_proposals (
                        proposal_id, account_id, conversation_id, core_account_id,
                        tool_name, risk_level, required_approvals, amount_cents,
                        proposal_hash, payload_json, status, expires_at
                    )
                    VALUES (
                        %s, 1, 777, 'ACC-1001-ACTIVE', 'issue_dispute_adjustment', 'L3', 2,
                        600000, %s, '{}'::jsonb, 'pending', %s
                    )
                    """,
                    (proposal_id, "c" * 64, datetime.now(UTC) + timedelta(hours=24)),
                )

            async def _insert_approval(
                conn: psycopg.AsyncConnection[Any],
                operator_id: str,
            ) -> int:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES (%s, %s, 'risk_officer', 'approved', 'four-eyes check')
                        RETURNING approval_id
                        """,
                        (proposal_id, operator_id),
                    )
                    row = await cur.fetchone()
                    assert row is not None
                    return int(row[0])

            results = await asyncio.gather(
                _insert_approval(conn_a, "op-l3-alice"),
                _insert_approval(conn_b, "op-l3-alice"),
                return_exceptions=True,
            )

            inserted = [r for r in results if isinstance(r, int)]
            unique_errors = [r for r in results if isinstance(r, psycopg.errors.UniqueViolation)]
            assert len(inserted) == 1
            assert len(unique_errors) == 1

            # Distinct second operator succeeds for L3 four-eyes quorum
            second_id = await _insert_approval(conn_b, "op-l3-bob")
            assert second_id != inserted[0]
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = %s",
                (proposal_id,),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = %s",
                (proposal_id,),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_e2e_pii_vault_bridge_canonical_lookup_and_outbound_redaction() -> None:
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
    seed_mock_core(conninfo=admin_dsn)

    fernet_key = Fernet.generate_key().decode("ascii")
    cipher = FernetVaultCipher(fernet_key)
    vault = PIIVault(cipher=cipher, ttl_hours=72)
    adapter = CoreBankingAdapter()

    conv_id = int(uuid.uuid4().int % 1_000_000) + 50_000
    session_id = build_vault_session_id(1, conv_id)
    hyphenated_card = "6222-0202-0011-2233-453"
    now = datetime.now(UTC)

    async with (
        await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn,
        await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as mcp_conn,
    ):
        try:
            # 1. Inbound message redaction stores hyphenated card in audit.pii_vault
            redacted_in = await vault.redact_and_store(
                agent_conn,
                session_id,
                f"请帮我查一下银行卡 {hyphenated_card} 的状态",
                now=now,
            )
            assert "PII:BANK_CARD_1" in redacted_in.redacted_text

            # Confirm PIIVault raw round-trip contract is completely untouched
            raw_roundtrip = await vault.detokenize(
                agent_conn, session_id, "PII:BANK_CARD_1", now=now
            )
            assert raw_roundtrip == hyphenated_card

            # 2. Pre-tool canonicalization bridge converts token -> canonical digits
            canonical_card = await detokenize_and_canonicalize(
                agent_conn,
                vault=vault,
                session_id=session_id,
                pii_type=PIIType.BANK_CARD,
                token_or_value="PII:BANK_CARD_1",
                now=now,
            )
            assert canonical_card == "6222020200112233453"

            # Mismatched token type, raw plaintext, and blank canonical all fail closed
            for bad_type, bad_input in (
                (PIIType.PHONE, "PII:BANK_CARD_1"),
                (PIIType.BANK_CARD, hyphenated_card),
                (PIIType.BANK_CARD, "---"),
            ):
                with pytest.raises(PIITokenResolutionError):
                    await detokenize_and_canonicalize(
                        agent_conn,
                        vault=vault,
                        session_id=session_id,
                        pii_type=bad_type,
                        token_or_value=bad_input,
                        now=now,
                    )

            # 3. Query mock_core.accounts strictly via mcp_core_app (tenant-scoped)
            account = await adapter.get_account_summary(
                mcp_conn,
                chatwoot_account_id=1,
                canonical_card_no=canonical_card,
            )
            assert account is not None
            assert account.core_account_id == "ACC-1001-ACTIVE"

            # Same card in tenant 2 resolves strictly to tenant 2's account (isolation proof)
            tenant2_account = await adapter.get_account_summary(
                mcp_conn,
                chatwoot_account_id=2,
                canonical_card_no=canonical_card,
            )
            assert tenant2_account is not None
            assert tenant2_account.core_account_id == "ACC-2001-TENANT2"

            # Tenant 1 cannot query tenant 2's dispute
            cross_disputes = await adapter.get_dispute_status(
                mcp_conn,
                chatwoot_account_id=1,
                dispute_id="DSP-SEED-0003",
            )
            assert cross_disputes == []

            # 4. Outbound redaction vaults all 7 schema fields and reuses PII:BANK_CARD_1
            redacted_out = await aredact_mcp_payload(
                account,
                conn=agent_conn,
                cipher=cipher,
                session_id=session_id,
                ttl_hours=72,
                now=now,
            )
            serialized = json.dumps(redacted_out, ensure_ascii=False)

            assert redacted_out["core_account_id"] == "ACC-1001-ACTIVE"
            assert redacted_out["balance_cents"] == 1_250_000
            assert redacted_out["card_no"] == "PII:BANK_CARD_1"

            for secret in (
                account.holder_name,
                account.account_no,
                account.card_no,
                account.id_card,
                account.phone,
                account.email,
            ):
                assert secret not in serialized
        finally:
            await vault.purge_session(agent_conn, session_id)
