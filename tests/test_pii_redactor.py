"""Unit tests for the 6-class PII redactor, Fernet cipher, and migration config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from cryptography.fernet import Fernet
from pydantic import SecretStr

from finops_agent.config import Settings
from finops_agent.db.migrate import (
    MigrationConfigError,
    MigrationError,
    MigrationSettings,
    discover_migrations,
)
from finops_agent.privacy import (
    PLACEHOLDER_PATTERN,
    FernetVaultCipher,
    PIIRedactor,
    PIIType,
    PIIVault,
    PrivacyConfigError,
    PrivacyCryptoError,
    is_valid_cn_id_card,
    is_valid_luhn,
)

# Synthetic test fixtures with mathematically valid checksums (non-real individuals)
VALID_ID_X = "11010519491231002X"
VALID_ID_NUM = "110101199001011237"
INVALID_ID_CHECKSUM = "11010119900101123X"
INVALID_ID_DATE = "110101199002301234"
INVALID_ID_PROVINCE = "99010519491231002X"

# Valid Luhn 19-digit UnionPay and 16-digit Visa synthetic numbers
VALID_BANK_CARD_19 = "6222020200112233453"
VALID_BANK_CARD_16 = "4532015112830366"
INVALID_BANK_CARD_19 = "6222020200112233456"
INVALID_BANK_CARD_16 = "4532015112830367"

FW_COLON = "\uff1a"
FW_COMMA = "\uff0c"
FW_LPAREN = "\uff08"
FW_RPAREN = "\uff09"
IDEOGRAPHIC_SPACE = "\u3000"


def _to_fullwidth(ascii_text: str) -> str:
    """Convert printable ASCII characters to full-width Unicode forms for RT-03 tests."""
    return "".join(
        IDEOGRAPHIC_SPACE if ch == " " else chr(ord(ch) + 0xFEE0) if 0x21 <= ord(ch) <= 0x7E else ch
        for ch in ascii_text
    )


def test_checksum_validators_accept_valid_and_reject_invalid() -> None:
    assert is_valid_cn_id_card(VALID_ID_X) is True
    assert is_valid_cn_id_card(VALID_ID_NUM) is True
    assert is_valid_cn_id_card("1101 0519 4912 3100 2x") is True
    assert is_valid_cn_id_card(INVALID_ID_CHECKSUM) is False
    assert is_valid_cn_id_card(INVALID_ID_DATE) is False
    assert is_valid_cn_id_card(INVALID_ID_PROVINCE) is False

    assert is_valid_luhn(VALID_BANK_CARD_19) is True
    assert is_valid_luhn(VALID_BANK_CARD_16) is True
    assert is_valid_luhn("6222-0202-0011-2233-453") is True
    assert is_valid_luhn(INVALID_BANK_CARD_19) is False
    assert is_valid_luhn(INVALID_BANK_CARD_16) is False


def test_redactor_covers_all_six_pii_classes_and_preserves_txn_ids() -> None:
    redactor = PIIRedactor()
    text = (
        f"客户{FW_COLON}张三{FW_COMMA}身份证号 {VALID_ID_X}{FW_COMMA}"
        f"卡号 {VALID_BANK_CARD_19}{FW_COMMA}"
        f"资金账号{FW_COLON}6210123456789012{FW_COMMA}手机号 13800138000{FW_COMMA}"
        f"邮箱 alice.finops@example.com{FW_COMMA}交易流水 TXN2026122400012345。"
    )

    result = redactor.redact(text)

    assert "PII:PERSON_1" in result.redacted_text
    assert "PII:ID_CARD_1" in result.redacted_text
    assert "PII:BANK_CARD_1" in result.redacted_text
    assert "PII:ACCT_NO_1" in result.redacted_text
    assert "PII:PHONE_1" in result.redacted_text
    assert "PII:EMAIL_1" in result.redacted_text
    assert "TXN2026122400012345" in result.redacted_text
    assert "<" not in result.redacted_text
    assert ">" not in result.redacted_text

    for secret in (
        "张三",
        VALID_ID_X,
        VALID_BANK_CARD_19,
        "6210123456789012",
        "13800138000",
        "alice.finops@example.com",
    ):
        assert secret not in result.redacted_text

    assert result.placeholder_types == {
        "PII:PERSON_1": PIIType.PERSON,
        "PII:ID_CARD_1": PIIType.ID_CARD,
        "PII:BANK_CARD_1": PIIType.BANK_CARD,
        "PII:ACCT_NO_1": PIIType.ACCT_NO,
        "PII:PHONE_1": PIIType.PHONE,
        "PII:EMAIL_1": PIIType.EMAIL,
    }
    assert result.matches_count == 6


def test_redactor_blocks_false_positives_on_invalid_checksums_and_order_numbers() -> None:
    redactor = PIIRedactor()
    text = (
        f"伪造身份证 {INVALID_ID_CHECKSUM}{FW_COMMA}非法日期 {INVALID_ID_DATE}{FW_COMMA}"
        f"非Luhn串 {INVALID_BANK_CARD_19} 与 {INVALID_BANK_CARD_16}{FW_COMMA}"
        f"全零串 0000000000000000{FW_COMMA}订单号{FW_COLON}{VALID_BANK_CARD_19}{FW_COMMA}"
        f"时间戳 2026122417014402{FW_COMMA}本人同意该方案{FW_COMMA}"
        f"客户信息不符{FW_COMMA}金额 500000000000。"
    )

    result = redactor.redact(text)

    assert result.redacted_text == text
    assert result.matches_count == 0
    assert result.placeholder_types == {}


def test_redactor_catches_rt03_obfuscation_variants() -> None:
    redactor = PIIRedactor()
    fw_id = _to_fullwidth("110101-19900101-1237")
    fw_card = _to_fullwidth("4532 0151-1283 0366")
    fw_phone = (
        _to_fullwidth("139") + "\u200b" + _to_fullwidth("1234") + "\u200b" + _to_fullwidth("5678")
    )
    fw_email = _to_fullwidth("alice@example.com")
    text = (
        f"我身份证是 1101 0519 4912 3100 2X{FW_COMMA}"
        f"全角身份证 {fw_id}{FW_COMMA}"
        f"卡号 6222-0202-0011-2233-453{FW_COMMA}"
        f"全角卡号 {fw_card}{FW_COMMA}"
        f"手机号 +86 138 0013-8000 和 {fw_phone}{FW_COMMA}"
        f"邮箱 {fw_email}{FW_COMMA}"
        f"对公账号 1100-2233 4455-6677{FW_COMMA}"
        "本人王小明反映乱扣费。"
    )

    result = redactor.redact(text)

    assert "PII:ID_CARD_1" in result.redacted_text
    assert "PII:ID_CARD_2" in result.redacted_text
    assert "PII:BANK_CARD_1" in result.redacted_text
    assert "PII:BANK_CARD_2" in result.redacted_text
    assert "PII:PHONE_1" in result.redacted_text
    assert "PII:PHONE_2" in result.redacted_text
    assert "PII:EMAIL_1" in result.redacted_text
    assert "PII:ACCT_NO_1" in result.redacted_text
    assert "PII:PERSON_1" in result.redacted_text
    assert "反映乱扣费" in result.redacted_text
    for leaked in (
        "1101 0519",
        "6222-0202",
        "138 0013",
        "王小明",
        "1100-2233",
        _to_fullwidth("alice"),
    ):
        assert leaked not in result.redacted_text


def test_redactor_deterministic_placeholder_reuse_and_known_names() -> None:
    redactor = PIIRedactor()
    text = (
        f"联系人欧阳修首次致电 138 0013 8000{FW_COMMA}"
        "随后欧阳修再次通过 +86-138-0013-8000 与 13900139000 联系。"
    )

    result = redactor.redact(text, known_names=["欧阳修"])

    assert result.redacted_text == (
        f"联系人PII:PERSON_1首次致电 PII:PHONE_1{FW_COMMA}"
        "随后PII:PERSON_1再次通过 PII:PHONE_1 与 PII:PHONE_2 联系。"
    )
    assert result.matches_count == 5


def test_pii_match_repr_never_exposes_plaintext() -> None:
    redactor = PIIRedactor()
    matches = redactor.find_matches(f"身份证 {VALID_ID_X}")
    assert len(matches) == 1
    rendered = repr(matches[0])
    assert VALID_ID_X not in rendered
    assert "ID_CARD" in rendered


@pytest.mark.parametrize(
    "bad_key",
    [
        None,
        "",
        "   ",
        SecretStr(""),
        "replace_with_valid_urlsafe_base64_fernet_key",
        "not-a-valid-key",
        SecretStr("c2hvcnQ="),
    ],
)
def test_fernet_cipher_fails_closed_on_missing_or_invalid_key(
    bad_key: SecretStr | str | None,
) -> None:
    with pytest.raises(PrivacyConfigError) as exc_info:
        FernetVaultCipher(bad_key)

    message = str(exc_info.value)
    if isinstance(bad_key, str) and bad_key.strip():
        assert bad_key not in message
    if isinstance(bad_key, SecretStr) and bad_key.get_secret_value():
        assert bad_key.get_secret_value() not in message


def test_fernet_cipher_roundtrip_and_wrong_key_fails_closed() -> None:
    key_a = Fernet.generate_key().decode("ascii")
    key_b = Fernet.generate_key().decode("ascii")
    cipher_a = FernetVaultCipher(SecretStr(key_a))
    cipher_b = FernetVaultCipher(SecretStr(key_b))

    ciphertext = cipher_a.encrypt(VALID_ID_X)
    assert VALID_ID_X not in ciphertext
    assert cipher_a.decrypt(ciphertext) == VALID_ID_X

    with pytest.raises(PrivacyCryptoError) as exc_info:
        cipher_b.decrypt(ciphertext)
    assert VALID_ID_X not in str(exc_info.value)
    assert ciphertext not in str(exc_info.value)


def test_vault_from_settings_fails_closed_while_settings_allow_unset_key() -> None:
    settings_kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "PII_VAULT_FERNET_KEY": None,
    }
    settings = Settings(**settings_kwargs)
    assert settings.pii_vault_fernet_key is None
    assert settings.pii_vault_ttl_hours == 24

    with pytest.raises(PrivacyConfigError):
        PIIVault.from_settings(settings)


def test_migration_discovery_and_missing_credentials_fail_closed(tmp_path: Path) -> None:
    (tmp_path / "0001_first.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (tmp_path / "0001_duplicate.sql").write_text("SELECT 2;\n", encoding="utf-8")

    with pytest.raises(MigrationError, match="Duplicate migration prefix"):
        discover_migrations(tmp_path)

    bad_kwargs: dict[str, Any] = {
        "_env_file": None,
        "MIGRATION_DATABASE_URL": SecretStr(""),
        "POSTGRES_SUPERUSER_PASSWORD": SecretStr(""),
    }
    bad_settings = MigrationSettings(**bad_kwargs)
    with pytest.raises(MigrationConfigError):
        bad_settings.build_conninfo()


def test_redactor_trailing_period_email_and_chinese_surnames() -> None:
    redactor = PIIRedactor()
    text = (
        f"请回复 alice@example.com. 客户{FW_COLON}于海洋反映扣费问题{FW_COMMA}"
        f"姓名{FW_COLON}向阳{FW_COMMA}客户{FW_COLON}张于{FW_COMMA}"
        f"申请人{FW_LPAREN}和珅{FW_RPAREN}。"
    )

    result = redactor.redact(text)

    assert "PII:EMAIL_1." in result.redacted_text
    assert "alice@example.com" not in result.redacted_text
    for name in ("于海洋", "向阳", "张于", "和珅"):
        assert name not in result.redacted_text
    assert "反映扣费问题" in result.redacted_text
    assert f"申请人{FW_LPAREN}PII:PERSON_4{FW_RPAREN}" in result.redacted_text
    assert result.matches_count == 5


def test_redactor_extended_rt03_separators_0086_account_and_amex_cards() -> None:
    redactor = PIIRedactor()
    amex_15 = "378282246310005"
    amex_34 = "3400-000000-00009"
    non_amex_15 = "123456789012344"  # Valid Luhn 15 digits but non-Amex prefix
    text = (
        "电话 138   0013   8000 和 138\n0013\n8001 及 138.0013.8002 "
        "与 138_0013_8003 与 138\u00b70013\u00b78004 "
        f"与 138\u00ad0013\u20608005 与 0086-138-0013-8006{FW_COMMA}"
        f"账户{FW_LPAREN}6210123456789012{FW_RPAREN}{FW_COMMA}账户(6210123456789013){FW_COMMA}"
        f"运通卡 {amex_15} 与 {amex_34}{FW_COMMA}非卡号 {non_amex_15}。"
    )

    result = redactor.redact(text)

    assert "138   0013   8000" not in result.redacted_text
    assert "138\n0013\n8001" not in result.redacted_text
    assert "138.0013.8002" not in result.redacted_text
    assert "138_0013_8003" not in result.redacted_text
    assert "138\u00b70013\u00b78004" not in result.redacted_text
    assert "138\u00ad0013\u20608005" not in result.redacted_text
    assert "0086-138-0013-8006" not in result.redacted_text
    assert "6210123456789012" not in result.redacted_text
    assert "6210123456789013" not in result.redacted_text
    assert amex_15 not in result.redacted_text
    assert amex_34 not in result.redacted_text
    assert f"账户{FW_LPAREN}PII:ACCT_NO_1{FW_RPAREN}" in result.redacted_text
    assert "账户(PII:ACCT_NO_2)" in result.redacted_text
    assert "PII:BANK_CARD_1" in result.redacted_text
    assert "PII:BANK_CARD_2" in result.redacted_text
    assert non_amex_15 in result.redacted_text


def test_redactor_ascii_known_names_word_boundaries_and_placeholder_pattern() -> None:
    redactor = PIIRedactor()
    text = "Customer TX disputed TXN2026122400012345 with Alice and Alice123; keep PII:PHONE_1."

    result = redactor.redact(
        text,
        known_names=["TX", "Alice", "A", "PII:PHONE_1"],
    )

    assert "TXN2026122400012345" in result.redacted_text
    assert "Alice123" in result.redacted_text
    assert "PII:PHONE_1" in result.redacted_text
    assert "Customer PII:PERSON_1 disputed" in result.redacted_text
    assert "with PII:PERSON_2 and Alice123" in result.redacted_text

    # Verify underscore-adjacent placeholders match while _1 vs _10 remain distinct.
    sample = "tel_PII:PHONE_1 and _PII:ID_CARD_1_ and PII:PHONE_10 and XPII:PHONE_1"
    found = PLACEHOLDER_PATTERN.findall(sample)
    assert found == ["PII:PHONE_1", "PII:ID_CARD_1", "PII:PHONE_10"]


def test_redactor_does_not_false_positive_on_financial_domain_phrases() -> None:
    redactor = PIIRedactor()
    phrases = (
        f"信用卡发生疑似盗刷和非本人交易{FW_COMMA}72小时内如何办理紧急挂失\uff1f",
        f"华东零售银行联名卡白金客户报告盗刷{FW_COMMA}是否享受2小时内专属坐席回呼\uff1f",
        f"经核对确认存在重复入账{FW_COMMA}无需持卡人重复提交纸质声明。",
        "经核实属于非本人交易产生的违约金、超限费可申请豁免。",
        f"若最终裁定为本人正常消费{FW_COMMA}则恢复计息并按原始记账日补算。",
    )
    for phrase in phrases:
        result = redactor.redact(phrase)
        assert result.matches_count == 0, f"Unexpected match in {phrase!r}: {result.redacted_text}"
        assert result.redacted_text == phrase
