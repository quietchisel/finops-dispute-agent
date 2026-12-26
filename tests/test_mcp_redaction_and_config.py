"""Unit tests for MCP configuration, entity state guards, PII canonicalization,
7-field outbound payload redaction, display masking, and 10K truncation budget.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr, ValidationError

from finops_agent.config import Settings
from finops_agent.mcp.core_banking import (
    ACCOUNT_STATUS_TRANSITIONS,
    DISPUTE_STATUS_TRANSITIONS,
    PG_BIGINT_MAX,
    AccountLookupRequest,
    AccountStatus,
    AccountStatusUpdateRequest,
    AccountSummary,
    DisputeAdjustmentRequest,
    DisputeRecord,
    DisputeStatus,
    InvalidStateTransitionError,
    TransactionListRequest,
    TransactionRecord,
    validate_account_status_transition,
    validate_dispute_status_transition,
)
from finops_agent.mcp.redaction import (
    MANDATORY_PII_FIELDS,
    build_vault_session_id,
    canonicalize_pii_value,
    enforce_output_budget,
    format_empty_tool_output,
    format_masked_pii,
    redact_mcp_payload,
)
from finops_agent.privacy.redactor import PIIType


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {"_env_file": None, **overrides}
    return Settings(**kwargs)


def test_settings_defaults_and_mcp_core_conninfo_masking() -> None:
    special_pw = "m@cp:c/re?p#w%1'2"
    settings = _unit_settings(
        APP_ENV="test",
        POSTGRES_HOST="127.0.0.1",
        POSTGRES_PORT=5432,
        POSTGRES_DB="finops_agent",
        MCP_CORE_DB_USER="mcp_core_app",
        MCP_CORE_DB_PASSWORD=SecretStr(special_pw),
        DB_CONNECT_TIMEOUT_SECONDS=3,
    )

    assert settings.pii_vault_ttl_hours == 72
    assert settings.approval_timeout_hours == 24
    assert settings.hitl_l1_max_amount_cents == 50_000
    assert settings.hitl_l2_max_amount_cents == 500_000
    assert settings.hitl_daily_frequency_limit == 3
    assert settings.hitl_split_window_hours == 24
    assert settings.tool_output_inline_max_chars == 10_000
    assert settings.core_banking_adapter == "mock_core"
    assert settings.finops_agent_emergency_stop is False
    assert special_pw not in repr(settings)

    conninfo = settings.build_mcp_core_db_conninfo()
    parsed = conninfo_to_dict(conninfo)
    assert parsed["host"] == "127.0.0.1"
    assert parsed["port"] == "5432"
    assert parsed["dbname"] == "finops_agent"
    assert parsed["user"] == "mcp_core_app"
    assert parsed["password"] == special_pw
    assert parsed["connect_timeout"] == "3"


def test_settings_enforces_ttl_approval_window_hitl_ordering_and_bool_rejection() -> None:
    # pii_vault_ttl_hours must be >= 48
    with pytest.raises(ValidationError):
        _unit_settings(PII_VAULT_TTL_HOURS=47, APPROVAL_TIMEOUT_HOURS=12)

    # pii_vault_ttl_hours must be >= approval_timeout_hours + 24
    with pytest.raises(ValidationError, match="pii_vault_ttl_hours"):
        _unit_settings(APPROVAL_TIMEOUT_HOURS=48, PII_VAULT_TTL_HOURS=71)

    valid_boundary = _unit_settings(APPROVAL_TIMEOUT_HOURS=48, PII_VAULT_TTL_HOURS=72)
    assert valid_boundary.pii_vault_ttl_hours == 72

    # hitl_l2_max_amount_cents must be >= hitl_l1_max_amount_cents
    with pytest.raises(ValidationError, match="hitl_l2_max_amount_cents"):
        _unit_settings(HITL_L1_MAX_AMOUNT_CENTS=100_000, HITL_L2_MAX_AMOUNT_CENTS=99_999)

    # Bool values rejected on integer settings
    for bad_override in (
        {"HITL_L1_MAX_AMOUNT_CENTS": True},
        {"HITL_L2_MAX_AMOUNT_CENTS": False},
        {"APPROVAL_TIMEOUT_HOURS": True},
        {"PII_VAULT_TTL_HOURS": True},
        {"TOOL_OUTPUT_INLINE_MAX_CHARS": True},
    ):
        with pytest.raises(ValidationError):
            _unit_settings(**bad_override)


def test_core_banking_models_enforce_extra_forbid_bool_guard_bigint_and_limit_20() -> None:
    # Limit > 20 and limit < 1 rejected
    with pytest.raises(ValidationError):
        TransactionListRequest(chatwoot_account_id=1, core_account_id="ACC-1", limit=21)
    with pytest.raises(ValidationError):
        TransactionListRequest(chatwoot_account_id=1, core_account_id="ACC-1", limit=0)

    # Bool rejected for integer fields
    with pytest.raises(ValidationError):
        TransactionListRequest(chatwoot_account_id=True, core_account_id="ACC-1", limit=10)
    with pytest.raises(ValidationError):
        TransactionListRequest(chatwoot_account_id=1, core_account_id="ACC-1", limit=True)
    with pytest.raises(ValidationError):
        DisputeAdjustmentRequest(
            chatwoot_account_id=1,
            core_account_id="ACC-1",
            expected_ledger_version=True,
            amount_cents=100,
            merchant_name="Refund",
            idempotency_key="idem-1",
        )

    # Extra unknown fields rejected (extra="forbid")
    with pytest.raises(ValidationError):
        AccountLookupRequest.model_validate(
            {
                "chatwoot_account_id": 1,
                "core_account_id": "ACC-1",
                "unexpected": "forbidden",
            }
        )

    # PG BIGINT overflow rejected
    with pytest.raises(ValidationError):
        DisputeAdjustmentRequest(
            chatwoot_account_id=1,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=PG_BIGINT_MAX + 1,
            merchant_name="Refund",
            idempotency_key="idem-overflow",
        )

    # Zero adjustment rejected
    with pytest.raises(ValidationError):
        DisputeAdjustmentRequest(
            chatwoot_account_id=1,
            core_account_id="ACC-1",
            expected_ledger_version=1,
            amount_cents=0,
            merchant_name="Refund",
            idempotency_key="idem-zero",
        )

    # Valid boundary request passes
    valid_req = AccountStatusUpdateRequest(
        chatwoot_account_id=1,
        core_account_id="ACC-1",
        expected_ledger_version=1,
        current_status="active",
        target_status="frozen",
    )
    assert valid_req.target_status == "frozen"


@pytest.mark.parametrize(
    ("current_status", "target_status"),
    [
        ("active", "frozen"),
        ("active", "closed"),
        ("frozen", "active"),
        ("frozen", "closed"),
    ],
)
def test_account_status_valid_transitions(
    current_status: AccountStatus,
    target_status: AccountStatus,
) -> None:
    validate_account_status_transition(current_status, target_status)


@pytest.mark.parametrize(
    ("current_status", "target_status"),
    [
        ("closed", "active"),
        ("closed", "frozen"),
        ("closed", "closed"),
        ("active", "active"),
        ("frozen", "frozen"),
    ],
)
def test_account_status_illegal_transitions_raise(
    current_status: AccountStatus,
    target_status: AccountStatus,
) -> None:
    with pytest.raises(InvalidStateTransitionError):
        validate_account_status_transition(current_status, target_status)


@pytest.mark.parametrize(
    ("current_status", "target_status"),
    [
        ("open", "under_review"),
        ("open", "resolved"),
        ("open", "rejected"),
        ("under_review", "resolved"),
        ("under_review", "rejected"),
    ],
)
def test_dispute_status_valid_transitions(
    current_status: DisputeStatus,
    target_status: DisputeStatus,
) -> None:
    validate_dispute_status_transition(current_status, target_status)


@pytest.mark.parametrize(
    ("current_status", "target_status"),
    [
        ("resolved", "open"),
        ("resolved", "under_review"),
        ("resolved", "rejected"),
        ("rejected", "open"),
        ("rejected", "resolved"),
        ("under_review", "open"),
        ("open", "open"),
    ],
)
def test_dispute_status_illegal_transitions_raise(
    current_status: DisputeStatus,
    target_status: DisputeStatus,
) -> None:
    with pytest.raises(InvalidStateTransitionError):
        validate_dispute_status_transition(current_status, target_status)


def test_state_transition_tables_are_immutable() -> None:
    mutable_accounts: Any = ACCOUNT_STATUS_TRANSITIONS
    mutable_disputes: Any = DISPUTE_STATUS_TRANSITIONS
    with pytest.raises(TypeError):
        mutable_accounts["closed"] = frozenset({"active"})
    with pytest.raises(TypeError):
        mutable_disputes["resolved"] = frozenset({"open"})


def test_canonicalize_pii_value_across_all_six_classes() -> None:
    assert (
        canonicalize_pii_value(PIIType.BANK_CARD, "6222-0202-0011-2233-453")
        == "6222020200112233453"
    )
    assert (
        canonicalize_pii_value(PIIType.BANK_CARD, "\uff16\uff12\uff12\uff12 0202-0011 2233 453")
        == "6222020200112233453"
    )
    assert canonicalize_pii_value(PIIType.ACCT_NO, "6210 1234-5678 9012") == "6210123456789012"
    assert canonicalize_pii_value(PIIType.PHONE, "+86 138-0013-8000") == "13800138000"
    assert canonicalize_pii_value(PIIType.PHONE, "0086-138 0013 8000") == "13800138000"
    assert canonicalize_pii_value(PIIType.ID_CARD, "110105-19491231-002x") == "11010519491231002X"
    assert (
        canonicalize_pii_value(PIIType.EMAIL, "  Alice.Wu@Example.COM ") == "alice.wu@example.com"
    )
    assert canonicalize_pii_value(PIIType.PERSON, "  Li Ming  ") == "Li Ming"
    assert build_vault_session_id(1, 42) == "conv:1:42"


def test_redact_mcp_payload_intercepts_7_fields_and_sweeps_free_text() -> None:
    assert set(MANDATORY_PII_FIELDS.keys()) == {
        "holder_name",
        "counterparty_name",
        "account_no",
        "card_no",
        "id_card",
        "phone",
        "email",
    }

    now = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
    account = AccountSummary(
        core_account_id="ACC-1002-FROZEN",
        chatwoot_account_id=1,
        holder_name="Li Ming",
        account_no="1234567890",
        card_no="6222020200112233999",  # Synthetic non-Luhn value
        id_card="310101199001011234",  # Synthetic non-checksum value
        phone="13900139001",
        email="liming@example.com",
        currency="CNY",
        balance_cents=860_000,
        ledger_version=2,
        status="frozen",
        created_at=now,
        updated_at=now,
    )
    tx = TransactionRecord(
        transaction_id="TXN-9001",
        core_account_id="ACC-1002-FROZEN",
        chatwoot_account_id=1,
        tx_type="debit",
        amount_cents=-45_000,
        currency="CNY",
        merchant_name="Merchant Contact 13800138000",
        counterparty_name="Sun Hua",
        status="posted",
        idempotency_key=None,
        occurred_at=now,
        created_at=now,
    )
    dispute = DisputeRecord(
        dispute_id="DSP-9001",
        core_account_id="ACC-1002-FROZEN",
        transaction_id="TXN-9001",
        chatwoot_account_id=1,
        reason_code="DUPLICATE_CHARGE",
        claimed_amount_cents=45_000,
        approved_amount_cents=None,
        status="under_review",
        resolution_note="Caller Li Ming left callback 13900139001 and support@example.org",
        version=1,
        created_at=now,
        updated_at=now,
    )

    redacted = redact_mcp_payload(
        {
            "account": account,
            "transactions": [tx],
            "disputes": [dispute],
            "already_redacted": {"card_no": "PII:BANK_CARD_99", "counterparty_name": ""},
        }
    )

    serialized = json.dumps(redacted, ensure_ascii=False)
    for secret in (
        "Li Ming",
        "Sun Hua",
        "1234567890",
        "6222020200112233999",
        "310101199001011234",
        "13900139001",
        "13800138000",
        "liming@example.com",
        "support@example.org",
    ):
        assert secret not in serialized

    assert redacted["account"]["core_account_id"] == "ACC-1002-FROZEN"
    assert redacted["account"]["balance_cents"] == 860_000
    assert redacted["account"]["holder_name"] == "PII:PERSON_1"
    assert redacted["account"]["card_no"] == "PII:BANK_CARD_1"
    assert redacted["account"]["account_no"] == "PII:ACCT_NO_1"
    assert redacted["account"]["id_card"] == "PII:ID_CARD_1"
    assert redacted["account"]["phone"] == "PII:PHONE_1"
    assert redacted["account"]["email"] == "PII:EMAIL_1"
    # Repeated phone & English name in free-text reuse identical placeholders
    assert "PII:PERSON_1" in redacted["disputes"][0]["resolution_note"]
    assert "PII:PHONE_1" in redacted["disputes"][0]["resolution_note"]
    assert "PII:EMAIL_2" in redacted["disputes"][0]["resolution_note"]
    assert "PII:PHONE_2" in redacted["transactions"][0]["merchant_name"]
    assert redacted["transactions"][0]["counterparty_name"] == "PII:PERSON_2"
    # Existing placeholders and empty counterparty_name are preserved
    assert redacted["already_redacted"]["card_no"] == "PII:BANK_CARD_99"
    assert redacted["already_redacted"]["counterparty_name"] == ""


def test_redact_mcp_payload_supports_custom_vault_store_fn() -> None:
    recorded: list[tuple[PIIType, str, str]] = []

    def custom_store(pii_type: PIIType, raw_value: str, canonical_value: str) -> str:
        recorded.append((pii_type, raw_value, canonical_value))
        return f"PII:{pii_type.value}_77"

    out = redact_mcp_payload(
        {"card_no": "6222-0202-0011-2233-453", "holder_name": "Li Ming"},
        vault_store_fn=custom_store,
    )
    assert out == {"card_no": "PII:BANK_CARD_77", "holder_name": "PII:PERSON_77"}
    assert (PIIType.BANK_CARD, "6222-0202-0011-2233-453", "6222020200112233453") in recorded
    assert (PIIType.PERSON, "Li Ming", "Li Ming") in recorded


def test_format_masked_pii_never_exposes_raw_values() -> None:
    assert format_masked_pii(PIIType.BANK_CARD, "6222-0202-0011-2233-453") == "6222****3453"
    assert format_masked_pii(PIIType.ACCT_NO, "6210123456789012") == "6210****9012"
    assert format_masked_pii(PIIType.PHONE, "+86 138-0013-8000") == "138****8000"
    assert format_masked_pii(PIIType.ID_CARD, "11010519491231002x") == "1101**********002X"
    assert format_masked_pii(PIIType.EMAIL, "Alice@Example.COM") == "a***@example.com"
    assert format_masked_pii(PIIType.PERSON, "张伟") == "张*"
    assert format_masked_pii(PIIType.PERSON, "Li Ming") == "L***"


def test_output_budget_truncation_and_empty_placeholder() -> None:
    assert (
        format_empty_tool_output("list_transactions")
        == "(list_transactions completed with no output)"
    )

    empty_out = enforce_output_budget({}, tool_name="list_transactions", max_chars=500)
    assert empty_out == {
        "output": "(list_transactions completed with no output)",
        "truncated": False,
    }

    small = {"status": "ok", "items": [1, 2, 3]}
    assert enforce_output_budget(small, tool_name="get_account_summary", max_chars=500) == small

    # Oversized list payload trims items deterministically and sets truncated=True
    big_list_payload = {
        "core_account_id": "ACC-1001-ACTIVE",
        "transactions": [
            {"transaction_id": f"TXN-{idx:04d}", "merchant_name": "M" * 400} for idx in range(40)
        ],
    }
    trimmed = enforce_output_budget(
        big_list_payload, tool_name="list_transactions", max_chars=2_000
    )
    assert trimmed["truncated"] is True
    assert trimmed["omitted_items"] > 0
    assert len(trimmed["transactions"]) < 40
    assert (
        len(json.dumps(trimmed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)) <= 2_000
    )

    # Oversized monolithic string payload uses bounded envelope guaranteed <= max_chars
    giant_blob = {"note": "X" * 20_000}
    bounded = enforce_output_budget(giant_blob, tool_name="get_dispute_status", max_chars=1_000)
    assert bounded["truncated"] is True
    assert bounded["tool_name"] == "get_dispute_status"
    assert bounded["original_chars"] > 20_000
    assert (
        len(json.dumps(bounded, ensure_ascii=False, separators=(",", ":"), sort_keys=True)) <= 1_000
    )
