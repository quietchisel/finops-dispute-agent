"""Isolated Core Banking Adapter and entity state guards for ``mock_core``.

All reads and writes against ``mock_core.*`` execute exclusively through
``CoreBankingAdapter`` using ``mcp_core_app`` connections. This module never
touches ``audit.*``, ``rag.*``, or ``langgraph.*``.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal, NoReturn

import psycopg
from psycopg import sql
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PG_BIGINT_MIN = -(2**63)
PG_BIGINT_SAFE_MIN = -(2**63 - 1)
PG_BIGINT_MAX = 2**63 - 1
MAX_TRANSACTIONS_LIMIT = 20
MAX_DISPUTES_LIMIT = 20

AccountStatus = Literal["active", "frozen", "closed"]
DisputeStatus = Literal["open", "under_review", "resolved", "rejected"]
TransactionType = Literal["debit", "credit", "dispute_adjustment", "fee_reversal"]
TransactionStatus = Literal["posted", "pending", "reversed"]

ACCOUNT_STATUS_TRANSITIONS: Mapping[AccountStatus, frozenset[AccountStatus]] = MappingProxyType(
    {
        "active": frozenset({"frozen", "closed"}),
        "frozen": frozenset({"active", "closed"}),
        "closed": frozenset(),
    }
)

DISPUTE_STATUS_TRANSITIONS: Mapping[DisputeStatus, frozenset[DisputeStatus]] = MappingProxyType(
    {
        "open": frozenset({"under_review", "resolved", "rejected"}),
        "under_review": frozenset({"resolved", "rejected"}),
        "resolved": frozenset(),
        "rejected": frozenset(),
    }
)


class CoreBankingError(RuntimeError):
    """Base error for core banking adapter operations."""


class InvalidStateTransitionError(CoreBankingError):
    """Raised when an entity status transition violates the state machine."""


class LedgerConflictError(CoreBankingError):
    """Raised on optimistic concurrency drift, frozen/closed rejection, or conflict."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


def validate_account_status_transition(
    current_status: AccountStatus,
    target_status: AccountStatus,
) -> None:
    """Enforce allowed ``mock_core.accounts.status`` state-machine transitions."""
    allowed = ACCOUNT_STATUS_TRANSITIONS.get(current_status)
    if allowed is None or target_status not in allowed:
        raise InvalidStateTransitionError(
            f"Illegal account status transition: {current_status!r} -> {target_status!r}."
        )


def validate_dispute_status_transition(
    current_status: DisputeStatus,
    target_status: DisputeStatus,
) -> None:
    """Enforce allowed ``mock_core.disputes.status`` state-machine transitions."""
    allowed = DISPUTE_STATUS_TRANSITIONS.get(current_status)
    if allowed is None or target_status not in allowed:
        raise InvalidStateTransitionError(
            f"Illegal dispute status transition: {current_status!r} -> {target_status!r}."
        )


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for integer fields.")
    return value


def _strip_optional_str(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


class _StrictCoreModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AccountLookupRequest(_StrictCoreModel):
    """Strict tenant-scoped lookup parameters for ``mock_core.accounts``."""

    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    core_account_id: str | None = Field(default=None, max_length=128)
    canonical_card_no: str | None = Field(default=None, max_length=32)
    canonical_account_no: str | None = Field(default=None, max_length=32)

    @field_validator("chatwoot_account_id", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("core_account_id", "canonical_card_no", "canonical_account_no", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> Any:
        return _strip_optional_str(value)

    @model_validator(mode="after")
    def _require_identifier(self) -> AccountLookupRequest:
        if not any((self.core_account_id, self.canonical_card_no, self.canonical_account_no)):
            raise ValueError(
                "At least one of core_account_id, canonical_card_no, or "
                "canonical_account_no must be provided."
            )
        return self


class TransactionListRequest(_StrictCoreModel):
    """Strict paginated query parameters for ``mock_core.transactions``."""

    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    core_account_id: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=MAX_TRANSACTIONS_LIMIT, ge=1, le=MAX_TRANSACTIONS_LIMIT)
    offset: int = Field(default=0, ge=0, le=PG_BIGINT_MAX)

    @field_validator("chatwoot_account_id", "limit", "offset", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)


class DisputeLookupRequest(_StrictCoreModel):
    """Strict tenant-scoped lookup parameters for ``mock_core.disputes``."""

    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    dispute_id: str | None = Field(default=None, max_length=128)
    core_account_id: str | None = Field(default=None, max_length=128)

    @field_validator("chatwoot_account_id", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("dispute_id", "core_account_id", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> Any:
        return _strip_optional_str(value)

    @model_validator(mode="after")
    def _require_identifier(self) -> DisputeLookupRequest:
        if not any((self.dispute_id, self.core_account_id)):
            raise ValueError("At least one of dispute_id or core_account_id must be provided.")
        return self


class DisputeAdjustmentRequest(_StrictCoreModel):
    """Strict request parameters for atomic ledger adjustment."""

    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    core_account_id: str = Field(min_length=1, max_length=128)
    expected_ledger_version: int = Field(ge=1, le=PG_BIGINT_MAX)
    amount_cents: int = Field(ge=PG_BIGINT_SAFE_MIN, le=PG_BIGINT_MAX)
    merchant_name: str = Field(min_length=1, max_length=256)
    idempotency_key: str = Field(min_length=1, max_length=128)
    tx_type: TransactionType = "dispute_adjustment"
    counterparty_name: str = Field(default="", max_length=256)

    @field_validator(
        "chatwoot_account_id",
        "expected_ledger_version",
        "amount_cents",
        mode="before",
    )
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("amount_cents")
    @classmethod
    def _nonzero_amount(cls, value: int) -> int:
        if value == 0:
            raise ValueError("amount_cents must be non-zero.")
        return value


class AccountStatusUpdateRequest(_StrictCoreModel):
    """Strict request parameters for atomic account status updates."""

    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    core_account_id: str = Field(min_length=1, max_length=128)
    expected_ledger_version: int = Field(ge=1, le=PG_BIGINT_MAX)
    current_status: AccountStatus
    target_status: AccountStatus

    @field_validator("chatwoot_account_id", "expected_ledger_version", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)


class AccountSummary(_StrictCoreModel):
    """Structured account record returned from ``mock_core.accounts``."""

    core_account_id: str
    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    holder_name: str
    account_no: str
    card_no: str
    id_card: str
    phone: str
    email: str
    currency: str
    balance_cents: int = Field(ge=PG_BIGINT_MIN, le=PG_BIGINT_MAX)
    ledger_version: int = Field(ge=1, le=PG_BIGINT_MAX)
    status: AccountStatus
    created_at: datetime
    updated_at: datetime

    @field_validator("chatwoot_account_id", "balance_cents", "ledger_version", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)


class TransactionRecord(_StrictCoreModel):
    """Structured transaction ledger entry returned from ``mock_core.transactions``."""

    transaction_id: str
    core_account_id: str
    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    tx_type: TransactionType
    amount_cents: int = Field(ge=PG_BIGINT_MIN, le=PG_BIGINT_MAX)
    currency: str
    merchant_name: str
    counterparty_name: str
    status: TransactionStatus
    idempotency_key: str | None
    occurred_at: datetime
    created_at: datetime

    @field_validator("chatwoot_account_id", "amount_cents", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)


class DisputeRecord(_StrictCoreModel):
    """Structured dispute record returned from ``mock_core.disputes``."""

    dispute_id: str
    core_account_id: str
    transaction_id: str | None
    chatwoot_account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    reason_code: str
    claimed_amount_cents: int = Field(ge=1, le=PG_BIGINT_MAX)
    approved_amount_cents: int | None = Field(default=None, ge=0, le=PG_BIGINT_MAX)
    status: DisputeStatus
    resolution_note: str
    version: int = Field(ge=1, le=PG_BIGINT_MAX)
    created_at: datetime
    updated_at: datetime

    @field_validator(
        "chatwoot_account_id",
        "claimed_amount_cents",
        "approved_amount_cents",
        "version",
        mode="before",
    )
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool(value)


class AdjustmentResult(_StrictCoreModel):
    """Atomic result of applying a dispute adjustment to an account."""

    account: AccountSummary
    transaction: TransactionRecord


_ACCOUNT_COLUMNS = (
    "core_account_id, chatwoot_account_id, holder_name, account_no, card_no, "
    "id_card, phone, email, currency, balance_cents, ledger_version, status, "
    "created_at, updated_at"
)

_TRANSACTION_COLUMNS = (
    "transaction_id, core_account_id, chatwoot_account_id, tx_type, amount_cents, "
    "currency, merchant_name, counterparty_name, status, idempotency_key, "
    "occurred_at, created_at"
)

_DISPUTE_COLUMNS = (
    "dispute_id, core_account_id, transaction_id, chatwoot_account_id, reason_code, "
    "claimed_amount_cents, approved_amount_cents, status, resolution_note, version, "
    "created_at, updated_at"
)


def _row_to_account_summary(row: tuple[Any, ...]) -> AccountSummary:
    return AccountSummary(
        core_account_id=str(row[0]),
        chatwoot_account_id=int(row[1]),
        holder_name=str(row[2]),
        account_no=str(row[3]),
        card_no=str(row[4]),
        id_card=str(row[5]),
        phone=str(row[6]),
        email=str(row[7]),
        currency=str(row[8]),
        balance_cents=int(row[9]),
        ledger_version=int(row[10]),
        status=row[11],
        created_at=row[12],
        updated_at=row[13],
    )


def _row_to_transaction_record(row: tuple[Any, ...]) -> TransactionRecord:
    return TransactionRecord(
        transaction_id=str(row[0]),
        core_account_id=str(row[1]),
        chatwoot_account_id=int(row[2]),
        tx_type=row[3],
        amount_cents=int(row[4]),
        currency=str(row[5]),
        merchant_name=str(row[6]),
        counterparty_name=str(row[7]),
        status=row[8],
        idempotency_key=None if row[9] is None else str(row[9]),
        occurred_at=row[10],
        created_at=row[11],
    )


def _row_to_dispute_record(row: tuple[Any, ...]) -> DisputeRecord:
    return DisputeRecord(
        dispute_id=str(row[0]),
        core_account_id=str(row[1]),
        transaction_id=None if row[2] is None else str(row[2]),
        chatwoot_account_id=int(row[3]),
        reason_code=str(row[4]),
        claimed_amount_cents=int(row[5]),
        approved_amount_cents=None if row[6] is None else int(row[6]),
        status=row[7],
        resolution_note=str(row[8]),
        version=int(row[9]),
        created_at=row[10],
        updated_at=row[11],
    )


class CoreBankingAdapter:
    """Async repository operating exclusively on ``mock_core.*`` via ``mcp_core_app``."""

    async def get_account_summary(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str | None = None,
        canonical_card_no: str | None = None,
        canonical_account_no: str | None = None,
    ) -> AccountSummary | None:
        """Fetch a single tenant-scoped account by surrogate ID, card number, or account number."""
        req = AccountLookupRequest(
            chatwoot_account_id=chatwoot_account_id,
            core_account_id=core_account_id,
            canonical_card_no=canonical_card_no,
            canonical_account_no=canonical_account_no,
        )
        predicates: list[sql.SQL] = [sql.SQL("chatwoot_account_id = %s")]
        params: list[Any] = [req.chatwoot_account_id]

        if req.core_account_id is not None:
            predicates.append(sql.SQL("core_account_id = %s"))
            params.append(req.core_account_id)
        if req.canonical_card_no is not None:
            predicates.append(sql.SQL("card_no = %s"))
            params.append(req.canonical_card_no)
        if req.canonical_account_no is not None:
            predicates.append(sql.SQL("account_no = %s"))
            params.append(req.canonical_account_no)

        query = sql.SQL("SELECT {cols} FROM mock_core.accounts WHERE {where} LIMIT 1").format(
            cols=sql.SQL(_ACCOUNT_COLUMNS),
            where=sql.SQL(" AND ").join(predicates),
        )
        async with conn.cursor() as cur:
            await cur.execute(query, params)
            row = await cur.fetchone()
        return None if row is None else _row_to_account_summary(row)

    async def list_transactions(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str,
        limit: int = MAX_TRANSACTIONS_LIMIT,
        offset: int = 0,
    ) -> list[TransactionRecord]:
        """List transactions for an account in deterministic reverse-chronological order."""
        req = TransactionListRequest(
            chatwoot_account_id=chatwoot_account_id,
            core_account_id=core_account_id,
            limit=limit,
            offset=offset,
        )
        query = sql.SQL(
            """
            SELECT {cols}
            FROM mock_core.transactions
            WHERE chatwoot_account_id = %s
              AND core_account_id = %s
            ORDER BY occurred_at DESC, transaction_id DESC
            LIMIT %s OFFSET %s
            """
        ).format(cols=sql.SQL(_TRANSACTION_COLUMNS))
        async with conn.cursor() as cur:
            await cur.execute(
                query,
                (req.chatwoot_account_id, req.core_account_id, req.limit, req.offset),
            )
            rows = await cur.fetchall()
        return [_row_to_transaction_record(row) for row in rows]

    async def get_dispute_status(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        dispute_id: str | None = None,
        core_account_id: str | None = None,
    ) -> list[DisputeRecord]:
        """Fetch tenant-scoped dispute records by dispute ID and/or core account ID."""
        req = DisputeLookupRequest(
            chatwoot_account_id=chatwoot_account_id,
            dispute_id=dispute_id,
            core_account_id=core_account_id,
        )
        predicates: list[sql.SQL] = [sql.SQL("chatwoot_account_id = %s")]
        params: list[Any] = [req.chatwoot_account_id]

        if req.dispute_id is not None:
            predicates.append(sql.SQL("dispute_id = %s"))
            params.append(req.dispute_id)
        if req.core_account_id is not None:
            predicates.append(sql.SQL("core_account_id = %s"))
            params.append(req.core_account_id)

        query = sql.SQL(
            """
            SELECT {cols}
            FROM mock_core.disputes
            WHERE {where}
            ORDER BY created_at DESC, dispute_id DESC
            LIMIT %s
            """
        ).format(
            cols=sql.SQL(_DISPUTE_COLUMNS),
            where=sql.SQL(" AND ").join(predicates),
        )
        params.append(MAX_DISPUTES_LIMIT)

        async with conn.cursor() as cur:
            await cur.execute(query, params)
            rows = await cur.fetchall()
        return [_row_to_dispute_record(row) for row in rows]

    async def get_adjustment_by_idempotency_key(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        idempotency_key: str,
    ) -> AdjustmentResult | None:
        """Fetch a committed adjustment transaction and current account state by idempotency key."""
        if isinstance(chatwoot_account_id, bool) or not (0 <= chatwoot_account_id <= PG_BIGINT_MAX):
            raise ValueError("chatwoot_account_id must be a non-negative 64-bit integer.")
        if not idempotency_key or len(idempotency_key) > 128:
            raise ValueError("idempotency_key must be between 1 and 128 characters.")

        tx_query = sql.SQL(
            """
            SELECT {cols}
            FROM mock_core.transactions
            WHERE chatwoot_account_id = %s
              AND idempotency_key = %s
            LIMIT 1
            """
        ).format(cols=sql.SQL(_TRANSACTION_COLUMNS))

        async with conn.cursor() as cur:
            await cur.execute(tx_query, (chatwoot_account_id, idempotency_key))
            tx_row = await cur.fetchone()
        if tx_row is None:
            return None

        transaction = _row_to_transaction_record(tx_row)
        account = await self.get_account_summary(
            conn,
            chatwoot_account_id=chatwoot_account_id,
            core_account_id=transaction.core_account_id,
        )
        if account is None:
            raise CoreBankingError("Committed transaction references a missing core account.")
        return AdjustmentResult(account=account, transaction=transaction)

    async def apply_dispute_adjustment(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str,
        expected_ledger_version: int,
        amount_cents: int,
        merchant_name: str,
        idempotency_key: str,
        tx_type: TransactionType = "dispute_adjustment",
        counterparty_name: str = "",
    ) -> AdjustmentResult:
        """Atomically adjust an active account's balance and record its ledger transaction.

        Enforces optimistic concurrency on ``ledger_version`` and rejects frozen/closed
        accounts inside a single PostgreSQL transaction (ADR-0002 / ADR-0003).
        """
        req = DisputeAdjustmentRequest(
            chatwoot_account_id=chatwoot_account_id,
            core_account_id=core_account_id,
            expected_ledger_version=expected_ledger_version,
            amount_cents=amount_cents,
            merchant_name=merchant_name,
            idempotency_key=idempotency_key,
            tx_type=tx_type,
            counterparty_name=counterparty_name,
        )

        update_query = sql.SQL(
            """
            UPDATE mock_core.accounts
            SET balance_cents = balance_cents + %s,
                ledger_version = ledger_version + 1,
                updated_at = NOW()
            WHERE core_account_id = %s
              AND chatwoot_account_id = %s
              AND ledger_version = %s
              AND status = 'active'
            RETURNING {cols}
            """
        ).format(cols=sql.SQL(_ACCOUNT_COLUMNS))

        insert_tx_query = sql.SQL(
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
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'posted', %s, NOW())
            RETURNING {cols}
            """
        ).format(cols=sql.SQL(_TRANSACTION_COLUMNS))

        async with conn.transaction():
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        update_query,
                        (
                            req.amount_cents,
                            req.core_account_id,
                            req.chatwoot_account_id,
                            req.expected_ledger_version,
                        ),
                    )
                    updated_row = await cur.fetchone()
            except psycopg.errors.NumericValueOutOfRange as exc:
                raise LedgerConflictError(
                    "Balance adjustment overflowed BIGINT range.",
                    reason="balance_overflow",
                ) from exc

            if updated_row is None:
                await self._raise_adjustment_conflict(
                    conn,
                    chatwoot_account_id=req.chatwoot_account_id,
                    core_account_id=req.core_account_id,
                )

            updated_account = _row_to_account_summary(updated_row)
            transaction_id = f"TXN-{uuid.uuid4().hex[:20].upper()}"

            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        insert_tx_query,
                        (
                            transaction_id,
                            req.core_account_id,
                            req.chatwoot_account_id,
                            req.tx_type,
                            req.amount_cents,
                            updated_account.currency,
                            req.merchant_name,
                            req.counterparty_name,
                            req.idempotency_key,
                        ),
                    )
                    tx_row = await cur.fetchone()
            except psycopg.errors.UniqueViolation as exc:
                raise LedgerConflictError(
                    "Duplicate transaction idempotency_key.",
                    reason="idempotency_conflict",
                ) from exc

            if tx_row is None:
                raise CoreBankingError("Transaction insert did not return a row.")

            transaction = _row_to_transaction_record(tx_row)

        return AdjustmentResult(account=updated_account, transaction=transaction)

    async def update_account_status(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str,
        expected_ledger_version: int,
        current_status: AccountStatus,
        target_status: AccountStatus,
    ) -> AccountSummary:
        """Atomically transition an account's status with state-machine and version guards."""
        req = AccountStatusUpdateRequest(
            chatwoot_account_id=chatwoot_account_id,
            core_account_id=core_account_id,
            expected_ledger_version=expected_ledger_version,
            current_status=current_status,
            target_status=target_status,
        )
        validate_account_status_transition(req.current_status, req.target_status)

        if req.target_status == "closed":
            update_query = sql.SQL(
                """
                UPDATE mock_core.accounts
                SET status = %s,
                    ledger_version = ledger_version + 1,
                    updated_at = NOW()
                WHERE core_account_id = %s
                  AND chatwoot_account_id = %s
                  AND ledger_version = %s
                  AND status = %s
                  AND balance_cents = 0
                RETURNING {cols}
                """
            ).format(cols=sql.SQL(_ACCOUNT_COLUMNS))
        else:
            update_query = sql.SQL(
                """
                UPDATE mock_core.accounts
                SET status = %s,
                    ledger_version = ledger_version + 1,
                    updated_at = NOW()
                WHERE core_account_id = %s
                  AND chatwoot_account_id = %s
                  AND ledger_version = %s
                  AND status = %s
                RETURNING {cols}
                """
            ).format(cols=sql.SQL(_ACCOUNT_COLUMNS))

        async with conn.transaction():
            async with conn.cursor() as cur:
                await cur.execute(
                    update_query,
                    (
                        req.target_status,
                        req.core_account_id,
                        req.chatwoot_account_id,
                        req.expected_ledger_version,
                        req.current_status,
                    ),
                )
                updated_row = await cur.fetchone()

            if updated_row is None:
                await self._raise_status_conflict(
                    conn,
                    chatwoot_account_id=req.chatwoot_account_id,
                    core_account_id=req.core_account_id,
                    expected_ledger_version=req.expected_ledger_version,
                    expected_status=req.current_status,
                    target_status=req.target_status,
                )

            return _row_to_account_summary(updated_row)

    async def _raise_adjustment_conflict(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str,
    ) -> NoReturn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT status, ledger_version
                FROM mock_core.accounts
                WHERE core_account_id = %s
                  AND chatwoot_account_id = %s
                """,
                (core_account_id, chatwoot_account_id),
            )
            state_row = await cur.fetchone()

        if state_row is None:
            raise LedgerConflictError(
                "Target account not found in tenant.",
                reason="account_not_found",
            )
        current_status = str(state_row[0])
        if current_status == "frozen":
            raise LedgerConflictError(
                "Account is frozen and cannot accept ledger adjustments.",
                reason="account_frozen",
            )
        if current_status == "closed":
            raise LedgerConflictError(
                "Account is closed and cannot accept ledger adjustments.",
                reason="account_closed",
            )
        raise LedgerConflictError(
            "Account ledger_version mismatch due to concurrent modification.",
            reason="ledger_version_mismatch",
        )

    async def _raise_status_conflict(
        self,
        conn: psycopg.AsyncConnection[Any],
        *,
        chatwoot_account_id: int,
        core_account_id: str,
        expected_ledger_version: int,
        expected_status: AccountStatus,
        target_status: AccountStatus,
    ) -> NoReturn:
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT status, ledger_version, balance_cents
                FROM mock_core.accounts
                WHERE core_account_id = %s
                  AND chatwoot_account_id = %s
                """,
                (core_account_id, chatwoot_account_id),
            )
            state_row = await cur.fetchone()

        if state_row is None:
            raise LedgerConflictError(
                "Target account not found in tenant.",
                reason="account_not_found",
            )
        actual_status = str(state_row[0])
        actual_version = int(state_row[1])
        actual_balance_cents = int(state_row[2])
        if actual_status != expected_status:
            raise LedgerConflictError(
                f"Account status changed concurrently (expected {expected_status!r}, "
                f"observed {actual_status!r}).",
                reason="status_mismatch",
            )
        if actual_version != expected_ledger_version:
            raise LedgerConflictError(
                "Account ledger_version mismatch due to concurrent modification.",
                reason="ledger_version_mismatch",
            )
        if target_status == "closed" and actual_balance_cents != 0:
            raise LedgerConflictError(
                "Account with non-zero balance cannot be closed.",
                reason="non_zero_balance_closure",
            )
        raise LedgerConflictError(
            "Account ledger_version mismatch due to concurrent modification.",
            reason="ledger_version_mismatch",
        )
