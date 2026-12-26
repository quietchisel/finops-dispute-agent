"""Idempotent admin fixture seeder for ``mock_core.*`` tables.

Executed exclusively with admin/superuser credentials (``MigrationSettings``),
sorting all rows by primary key prior to upsert to prevent lock-order deadlocks.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg

from finops_agent.db.migrate import MigrationError, MigrationSettings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SeedAccount:
    """Deterministic synthetic ``mock_core.accounts`` fixture row."""

    core_account_id: str
    chatwoot_account_id: int
    holder_name: str
    account_no: str
    card_no: str
    id_card: str
    phone: str
    email: str
    currency: str
    balance_cents: int
    ledger_version: int
    status: str


@dataclass(frozen=True, slots=True)
class SeedTransaction:
    """Deterministic synthetic ``mock_core.transactions`` fixture row."""

    transaction_id: str
    core_account_id: str
    chatwoot_account_id: int
    tx_type: str
    amount_cents: int
    currency: str
    merchant_name: str
    counterparty_name: str
    status: str
    idempotency_key: str | None
    occurred_at: datetime


@dataclass(frozen=True, slots=True)
class SeedDispute:
    """Deterministic synthetic ``mock_core.disputes`` fixture row."""

    dispute_id: str
    core_account_id: str
    transaction_id: str | None
    chatwoot_account_id: int
    reason_code: str
    claimed_amount_cents: int
    approved_amount_cents: int | None
    status: str
    resolution_note: str
    version: int


@dataclass(frozen=True, slots=True)
class SeedReport:
    """Summary of inserted vs updated fixture rows."""

    accounts_inserted: int
    accounts_updated: int
    transactions_inserted: int
    transactions_updated: int
    disputes_inserted: int
    disputes_updated: int


SEED_ACCOUNTS: tuple[SeedAccount, ...] = (
    SeedAccount(
        core_account_id="ACC-1001-ACTIVE",
        chatwoot_account_id=1,
        holder_name="张伟",
        account_no="6210123456789012",
        card_no="6222020200112233453",
        id_card="11010519491231002X",
        phone="13800138000",
        email="zhangwei@example.com",
        currency="CNY",
        balance_cents=1_250_000,
        ledger_version=1,
        status="active",
    ),
    SeedAccount(
        core_account_id="ACC-1002-FROZEN",
        chatwoot_account_id=1,
        holder_name="Li Ming",
        account_no="6210123456789099",
        card_no="6222020200112233999",
        id_card="310101199001011234",
        phone="13900139001",
        email="liming@example.com",
        currency="CNY",
        balance_cents=860_000,
        ledger_version=1,
        status="frozen",
    ),
    SeedAccount(
        core_account_id="ACC-1003-CLOSED",
        chatwoot_account_id=1,
        holder_name="王芳",
        account_no="6210123456789033",
        card_no="6222020200112233777",
        id_card="440101198805204321",
        phone="13700137002",
        email="wangfang@example.com",
        currency="CNY",
        balance_cents=0,
        ledger_version=1,
        status="closed",
    ),
    SeedAccount(
        core_account_id="ACC-2001-TENANT2",
        chatwoot_account_id=2,
        holder_name="陈敏",
        account_no="6210123456789012",
        card_no="6222020200112233453",
        id_card="330101199203156789",
        phone="13600136003",
        email="chenmin@example.com",
        currency="CNY",
        balance_cents=500_000,
        ledger_version=1,
        status="active",
    ),
)

SEED_TRANSACTIONS: tuple[SeedTransaction, ...] = (
    SeedTransaction(
        transaction_id="TXN-SEED-0001",
        core_account_id="ACC-1001-ACTIVE",
        chatwoot_account_id=1,
        tx_type="debit",
        amount_cents=-128_000,
        currency="CNY",
        merchant_name="星海跨境电商",
        counterparty_name="赵强",
        status="posted",
        idempotency_key=None,
        occurred_at=datetime(2026, 12, 20, 9, 15, 0, tzinfo=UTC),
    ),
    SeedTransaction(
        transaction_id="TXN-SEED-0002",
        core_account_id="ACC-1001-ACTIVE",
        chatwoot_account_id=1,
        tx_type="debit",
        amount_cents=-15_000,
        currency="CNY",
        merchant_name="云端订阅服务",
        counterparty_name="",
        status="posted",
        idempotency_key=None,
        occurred_at=datetime(2026, 12, 22, 14, 30, 0, tzinfo=UTC),
    ),
    SeedTransaction(
        transaction_id="TXN-SEED-0003",
        core_account_id="ACC-1001-ACTIVE",
        chatwoot_account_id=1,
        tx_type="credit",
        amount_cents=200_000,
        currency="CNY",
        merchant_name="工资代发入账",
        counterparty_name="",
        status="posted",
        idempotency_key=None,
        occurred_at=datetime(2026, 12, 23, 8, 0, 0, tzinfo=UTC),
    ),
    SeedTransaction(
        transaction_id="TXN-SEED-0004",
        core_account_id="ACC-1002-FROZEN",
        chatwoot_account_id=1,
        tx_type="debit",
        amount_cents=-45_000,
        currency="CNY",
        merchant_name="全球航旅票务",
        counterparty_name="Sun Hua",
        status="posted",
        idempotency_key=None,
        occurred_at=datetime(2026, 12, 21, 11, 45, 0, tzinfo=UTC),
    ),
    SeedTransaction(
        transaction_id="TXN-SEED-0005",
        core_account_id="ACC-2001-TENANT2",
        chatwoot_account_id=2,
        tx_type="debit",
        amount_cents=-32_000,
        currency="CNY",
        merchant_name="租户二专享商户",
        counterparty_name="周杰",
        status="posted",
        idempotency_key=None,
        occurred_at=datetime(2026, 12, 24, 10, 0, 0, tzinfo=UTC),
    ),
)

SEED_DISPUTES: tuple[SeedDispute, ...] = (
    SeedDispute(
        dispute_id="DSP-SEED-0001",
        core_account_id="ACC-1001-ACTIVE",
        transaction_id="TXN-SEED-0001",
        chatwoot_account_id=1,
        reason_code="UNAUTHORIZED_CHARGE",
        claimed_amount_cents=128_000,
        approved_amount_cents=None,
        status="open",
        resolution_note="客户主张境外夜间盗刷\uff0c待核实签购单。",
        version=1,
    ),
    SeedDispute(
        dispute_id="DSP-SEED-0002",
        core_account_id="ACC-1002-FROZEN",
        transaction_id="TXN-SEED-0004",
        chatwoot_account_id=1,
        reason_code="DUPLICATE_CHARGE",
        claimed_amount_cents=45_000,
        approved_amount_cents=None,
        status="under_review",
        resolution_note="疑似重复扣费\uff0c账户当前冻结复核中。",
        version=1,
    ),
    SeedDispute(
        dispute_id="DSP-SEED-0003",
        core_account_id="ACC-2001-TENANT2",
        transaction_id="TXN-SEED-0005",
        chatwoot_account_id=2,
        reason_code="MERCHANT_DISPUTE",
        claimed_amount_cents=32_000,
        approved_amount_cents=None,
        status="open",
        resolution_note="跨租户隔离验证工单。",
        version=1,
    ),
)


def seed_mock_core(
    *,
    conninfo: str | None = None,
    settings: MigrationSettings | None = None,
) -> SeedReport:
    """Idempotently upsert deterministic ``mock_core`` fixtures in sorted PK order."""
    resolved_settings = settings or MigrationSettings()
    resolved_conninfo = conninfo if conninfo is not None else resolved_settings.build_conninfo()

    accounts_inserted = 0
    accounts_updated = 0
    transactions_inserted = 0
    transactions_updated = 0
    disputes_inserted = 0
    disputes_updated = 0

    ordered_accounts = sorted(SEED_ACCOUNTS, key=lambda item: item.core_account_id)
    ordered_transactions = sorted(SEED_TRANSACTIONS, key=lambda item: item.transaction_id)
    ordered_disputes = sorted(SEED_DISPUTES, key=lambda item: item.dispute_id)

    with (
        psycopg.connect(resolved_conninfo, autocommit=False) as conn,
        conn.transaction(),
        conn.cursor() as cur,
    ):
        for acc in ordered_accounts:
            cur.execute(
                """
                    INSERT INTO mock_core.accounts (
                        core_account_id,
                        chatwoot_account_id,
                        holder_name,
                        account_no,
                        card_no,
                        id_card,
                        phone,
                        email,
                        currency,
                        balance_cents,
                        ledger_version,
                        status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (core_account_id) DO UPDATE SET
                        chatwoot_account_id = EXCLUDED.chatwoot_account_id,
                        holder_name = EXCLUDED.holder_name,
                        account_no = EXCLUDED.account_no,
                        card_no = EXCLUDED.card_no,
                        id_card = EXCLUDED.id_card,
                        phone = EXCLUDED.phone,
                        email = EXCLUDED.email,
                        currency = EXCLUDED.currency,
                        balance_cents = EXCLUDED.balance_cents,
                        ledger_version = EXCLUDED.ledger_version,
                        status = EXCLUDED.status,
                        updated_at = NOW()
                    RETURNING (xmax = 0)
                    """,
                (
                    acc.core_account_id,
                    acc.chatwoot_account_id,
                    acc.holder_name,
                    acc.account_no,
                    acc.card_no,
                    acc.id_card,
                    acc.phone,
                    acc.email,
                    acc.currency,
                    acc.balance_cents,
                    acc.ledger_version,
                    acc.status,
                ),
            )
            row = cur.fetchone()
            if row is not None and bool(row[0]):
                accounts_inserted += 1
            else:
                accounts_updated += 1

        for tx in ordered_transactions:
            cur.execute(
                """
                    INSERT INTO mock_core.transactions (
                        transaction_id,
                        core_account_id,
                        chatwoot_account_id,
                        tx_type,
                        amount_cents,
                        currency,
                        merchant_name,
                        counterparty_name,
                        status,
                        idempotency_key,
                        occurred_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (transaction_id) DO UPDATE SET
                        core_account_id = EXCLUDED.core_account_id,
                        chatwoot_account_id = EXCLUDED.chatwoot_account_id,
                        tx_type = EXCLUDED.tx_type,
                        amount_cents = EXCLUDED.amount_cents,
                        currency = EXCLUDED.currency,
                        merchant_name = EXCLUDED.merchant_name,
                        counterparty_name = EXCLUDED.counterparty_name,
                        status = EXCLUDED.status,
                        idempotency_key = EXCLUDED.idempotency_key,
                        occurred_at = EXCLUDED.occurred_at
                    RETURNING (xmax = 0)
                    """,
                (
                    tx.transaction_id,
                    tx.core_account_id,
                    tx.chatwoot_account_id,
                    tx.tx_type,
                    tx.amount_cents,
                    tx.currency,
                    tx.merchant_name,
                    tx.counterparty_name,
                    tx.status,
                    tx.idempotency_key,
                    tx.occurred_at,
                ),
            )
            row = cur.fetchone()
            if row is not None and bool(row[0]):
                transactions_inserted += 1
            else:
                transactions_updated += 1

        for dsp in ordered_disputes:
            cur.execute(
                """
                    INSERT INTO mock_core.disputes (
                        dispute_id,
                        core_account_id,
                        transaction_id,
                        chatwoot_account_id,
                        reason_code,
                        claimed_amount_cents,
                        approved_amount_cents,
                        status,
                        resolution_note,
                        version
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (dispute_id) DO UPDATE SET
                        core_account_id = EXCLUDED.core_account_id,
                        transaction_id = EXCLUDED.transaction_id,
                        chatwoot_account_id = EXCLUDED.chatwoot_account_id,
                        reason_code = EXCLUDED.reason_code,
                        claimed_amount_cents = EXCLUDED.claimed_amount_cents,
                        approved_amount_cents = EXCLUDED.approved_amount_cents,
                        status = EXCLUDED.status,
                        resolution_note = EXCLUDED.resolution_note,
                        version = EXCLUDED.version,
                        updated_at = NOW()
                    RETURNING (xmax = 0)
                    """,
                (
                    dsp.dispute_id,
                    dsp.core_account_id,
                    dsp.transaction_id,
                    dsp.chatwoot_account_id,
                    dsp.reason_code,
                    dsp.claimed_amount_cents,
                    dsp.approved_amount_cents,
                    dsp.status,
                    dsp.resolution_note,
                    dsp.version,
                ),
            )
            row = cur.fetchone()
            if row is not None and bool(row[0]):
                disputes_inserted += 1
            else:
                disputes_updated += 1

    return SeedReport(
        accounts_inserted=accounts_inserted,
        accounts_updated=accounts_updated,
        transactions_inserted=transactions_inserted,
        transactions_updated=transactions_updated,
        disputes_inserted=disputes_inserted,
        disputes_updated=disputes_updated,
    )


def main() -> int:
    """CLI entry point for ``python -m finops_agent.mcp.seed``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        report = seed_mock_core()
    except (MigrationError, psycopg.Error) as exc:
        logger.error("Mock core seed failed: %s", exc)
        return 1

    logger.info(
        "Mock core seed complete: accounts(inserted=%d, updated=%d), "
        "transactions(inserted=%d, updated=%d), disputes(inserted=%d, updated=%d)",
        report.accounts_inserted,
        report.accounts_updated,
        report.transactions_inserted,
        report.transactions_updated,
        report.disputes_inserted,
        report.disputes_updated,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
