"""Deterministic 6-class financial PII detector and redactor.

Enforces checksum verification (GB 11643-1999 MOD 11-2 for Chinese ID cards,
ISO/IEC 7812-1 Luhn for bank cards), context-aware detection for Chinese names
and bank account numbers, and obfuscation-resilient matching (full-width chars,
spaces, hyphens, and zero-width separators) while preserving transaction IDs.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

# Exact 1-to-1 translation table preserving original character offsets while
# folding full-width ASCII, Unicode dashes, and non-newline spaces to ASCII.
_FULLWIDTH_ASCII_MAP: dict[int, str] = {code: chr(code - 0xFEE0) for code in range(0xFF01, 0xFF5F)}
_FULLWIDTH_ASCII_MAP.update(
    {
        0x3000: " ",  # Ideographic space
        0x00A0: " ",  # Non-breaking space
        0x2002: " ",  # En space
        0x2003: " ",  # Em space
        0x2009: " ",  # Thin space
        0x2010: "-",  # Hyphen
        0x2011: "-",  # Non-breaking hyphen
        0x2012: "-",  # Figure dash
        0x2013: "-",  # En dash
        0x2014: "-",  # Em dash
        0x2015: "-",  # Horizontal bar
        0x2212: "-",  # Minus sign
    }
)
_FOLD_TABLE = str.maketrans(_FULLWIDTH_ASCII_MAP)

_INLINE_SEP_CHARS = " \t\r\n-._\u00b7\u00ad\u200b\u200c\u200d\u2060\ufeff"
_SEP_STRIP_RE = re.compile(r"[ \t\r\n\-._\u00b7\u00ad\u200b\u200c\u200d\u2060\ufeff]+")
_SEP_ATOM = r"[ \t\r\n\-._\u00b7\u00ad\u200b\u200c\u200d\u2060\ufeff]{0,4}"

# GB 11643-1999 (ISO 7064 MOD 11-2) weights and remainder map
_ID_CARD_WEIGHTS: tuple[int, ...] = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_ID_CARD_CHECK_CHARS: str = "10X98765432"
_VALID_PROVINCE_CODES: frozenset[str] = frozenset(
    {
        "11",
        "12",
        "13",
        "14",
        "15",
        "21",
        "22",
        "23",
        "31",
        "32",
        "33",
        "34",
        "35",
        "36",
        "37",
        "41",
        "42",
        "43",
        "44",
        "45",
        "46",
        "50",
        "51",
        "52",
        "53",
        "54",
        "61",
        "62",
        "63",
        "64",
        "65",
        "71",
        "81",
        "82",
    }
)

# 1. 18-digit Resident Identity Card (with optional inline spaces/hyphens)
_ID_CARD_RE = re.compile(
    rf"(?<![0-9A-Za-z])"
    rf"[1-9](?:{_SEP_ATOM}[0-9]){{16}}{_SEP_ATOM}[0-9Xx]"
    rf"(?![0-9A-Za-z])"
)

# 6. Context-triggered internal bank account / corporate account number (10-22 digits)
_ACCT_NO_RE = re.compile(
    rf"(?:资金账号|资金账户|一类户|二类户|三类户|对公账号|对公账户|银行账号|银行账户|"
    rf"存折号|收款账号|收款账户|付款账号|付款账户|结算账号|结算账户|账户)"
    rf"[ \t:为是号(]{{0,4}}"
    rf"(?P<acct>[0-9](?:{_SEP_ATOM}[0-9]){{9,21}})"
    rf"(?![0-9A-Za-z])"
)

# 2. 15-19 digit debit/credit card (Amex 15-digit 34/37 + 16-19 digit; Luhn validated)
_BANK_CARD_RE = re.compile(
    rf"(?<![0-9A-Za-z])"
    rf"(?P<card>[0-9](?:{_SEP_ATOM}[0-9]){{14,18}})"
    rf"(?![0-9A-Za-z])"
)
_CARD_CONTEXT_RE = re.compile(
    r"(?:卡号|银行卡|借记卡|信用卡|储蓄卡|收款卡|付款卡)[ \t:为是(]{0,4}$"
)
_NON_CARD_CONTEXT_RE = re.compile(
    r"(?:流水号|交易号|订单号|工单号|追踪号|批次号|参考号|txn|order|trace|ticket|req|ref)[ \t:#为是_\-]{0,4}$",
    re.IGNORECASE,
)
_TIMESTAMP_LIKE_RE = re.compile(r"^(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{8,11}$")

# 3. Mainland China mobile number (with optional +86 / 0086 / 86 and separators)
_PHONE_RE = re.compile(
    rf"(?<![0-9A-Za-z])"
    rf"(?:(?:\+?[ \t\-\u00ad\u200b\u200c\u200d\u2060\ufeff]{{0,2}}|00[ \t\-._\u00b7\u00ad\u200b\u200c\u200d\u2060\ufeff]{{0,2}})86{_SEP_ATOM})?"
    rf"1{_SEP_ATOM}[3-9](?:{_SEP_ATOM}[0-9]){{9}}"
    rf"(?![0-9A-Za-z])"
)

# 4. Email address (full-width @/. already folded 1-to-1)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
    r"(?![A-Za-z0-9_%+-])(?!(?:\.[A-Za-z0-9]))"
)

# 5. Context-aware Chinese person name
_PERSON_CONTEXT_RE = re.compile(
    r"(?:客户姓名|持卡人姓名|申请人姓名|开户人姓名|户名|姓名|客户|申请人|持卡人|(?<!非)本人|联系人|开户人)"
    r"[ \t:为是(]{0,4}"
    r"(?P<candidate>[\u4e00-\u9fa5]{2,6})"
)
_PERSON_TRAILING_ACTION_RE = re.compile(
    r"(?:(?:申请|投诉|反映|表示|要求|名下|尾号|办理|提交|通过|授权|确认|核实|联系|致电|发来|提出|"
    r"咨询|请求|本人|先生|女士|同志|客户|手机|电话|账号|账户|卡号|银行|身份|已经|希望|说明|"
    r"不符|一致|同意|不同|提供|查询|退款|解冻|豁免|争议|工单|问题|情况|"
    r"交易|报告|盗刷|重复|正常|消费|产生|主张|主动|挂失|冻结|拒付|退单|冲正|手持|涉嫌|"
    r"伪卡|异常|刷卡|签购|账单|垫付|回呼|核验|留存|支付|预警|风险|补算)"
    r"|(?<=.{2})(?:称|说|因|在|于|向|与|和|的|已|对|把|被|将|请)).*$"
)
_PERSON_STOPWORDS: frozenset[str] = frozenset(
    {
        "本人",
        "客户",
        "信息",
        "资料",
        "不符",
        "一致",
        "同意",
        "不同",
        "申请",
        "提供",
        "核实",
        "确认",
        "未知",
        "暂无",
        "先生",
        "女士",
        "账户",
        "账号",
        "银行",
        "电话",
        "手机",
        "身份",
        "卡号",
        "名字",
        "名称",
        "姓名",
        "户名",
        "投诉",
        "申诉",
        "要求",
        "希望",
        "没有",
        "已经",
        "可以",
        "无法",
        "需要",
        "联系",
        "办理",
        "提交",
        "查询",
        "退款",
        "解冻",
        "豁免",
        "争议",
        "工单",
        "问题",
        "情况",
        "说明",
        "持卡",
        "开户",
        "收款",
        "付款",
        "对公",
        "个人",
        "企业",
        "商户",
        "系统",
        "人工",
        "交易",
        "报告",
        "盗刷",
        "重复",
        "正常",
        "消费",
        "产生",
        "主张",
        "主动",
        "挂失",
        "冻结",
        "拒付",
        "退单",
        "冲正",
        "手持",
        "涉嫌",
        "伪卡",
        "异常",
        "刷卡",
        "签购",
        "账单",
        "垫付",
        "回呼",
        "核验",
        "留存",
        "支付",
        "预警",
        "风险",
        "补算",
    }
)


class PIIType(StrEnum):
    """The six regulated financial PII classes."""

    ID_CARD = "ID_CARD"
    BANK_CARD = "BANK_CARD"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    PERSON = "PERSON"
    ACCT_NO = "ACCT_NO"


PLACEHOLDER_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![A-Za-z0-9])PII:(?:ID_CARD|BANK_CARD|PHONE|EMAIL|PERSON|ACCT_NO)_\d+(?![A-Za-z0-9])"
)


def format_placeholder(pii_type: PIIType, index: int) -> str:
    """Format a deterministic angle-bracket-free placeholder token such as ``PII:ID_CARD_1``."""
    return f"PII:{pii_type.value}_{index}"


def _fold_1to1(text: str) -> str:
    """Fold full-width ASCII and Unicode separator variants while preserving exact indices."""
    return text.translate(_FOLD_TABLE)


def _strip_inline_separators(text: str) -> str:
    """Remove spaces, hyphens, and zero-width characters from a candidate token."""
    return _SEP_STRIP_RE.sub("", text)


def is_valid_cn_id_card(candidate: str) -> bool:
    """Validate an 18-character Mainland China ID card via date + GB 11643-1999 MOD 11-2."""
    cleaned = _strip_inline_separators(_fold_1to1(candidate)).upper()
    if len(cleaned) != 18:
        return False
    if not cleaned[:17].isdigit():
        return False
    if cleaned[17] not in "0123456789X":
        return False
    if cleaned[:2] not in _VALID_PROVINCE_CODES:
        return False

    year = int(cleaned[6:10])
    month = int(cleaned[10:12])
    day = int(cleaned[12:14])
    if year < 1900 or year > 2099:
        return False
    try:
        date(year, month, day)
    except ValueError:
        return False

    total = sum(
        int(digit) * weight for digit, weight in zip(cleaned[:17], _ID_CARD_WEIGHTS, strict=True)
    )
    expected_check = _ID_CARD_CHECK_CHARS[total % 11]
    return cleaned[17] == expected_check


def is_valid_luhn(candidate: str) -> bool:
    """Validate a digit sequence with ISO/IEC 7812-1 Luhn mod-10 checksum."""
    digits = _strip_inline_separators(_fold_1to1(candidate))
    if not digits.isdigit() or len(digits) < 2:
        return False

    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        digit = int(ch)
        if idx % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _is_plausible_card_iin(digits: str) -> bool:
    """Check whether digits begin with a standard payment card IIN/BIN prefix."""
    if len(digits) == 15:
        return digits.startswith(("34", "37"))
    if digits.startswith(("3", "4", "5", "6", "81", "9")):
        return True
    prefix4 = int(digits[:4])
    return 2221 <= prefix4 <= 2720


@dataclass(frozen=True, slots=True)
class PIIMatch:
    """A validated PII occurrence in a source string.

    ``repr`` intentionally masks raw values so plaintext PII cannot leak via logs.
    """

    pii_type: PIIType
    start: int
    end: int
    raw_value: str
    canonical_value: str

    def __repr__(self) -> str:
        return (
            f"PIIMatch(pii_type={self.pii_type.value!r}, "
            f"span=({self.start}, {self.end}), raw_len={len(self.raw_value)})"
        )


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Result of redacting a text payload without exposing plaintext PII."""

    redacted_text: str
    placeholder_types: dict[str, PIIType]
    matches_count: int


def _overlaps(start: int, end: int, occupied: list[tuple[int, int]]) -> bool:
    return any(start < occ_end and end > occ_start for occ_start, occ_end in occupied)


class PIIRedactor:
    """Deterministic 6-class financial PII detector and placeholder redactor."""

    def find_matches(
        self,
        text: str,
        *,
        known_names: Sequence[str] | None = None,
    ) -> list[PIIMatch]:
        """Return non-overlapping validated PII matches ordered by start offset."""
        if not text:
            return []

        folded = _fold_1to1(text)
        occupied: list[tuple[int, int]] = []
        matches: list[PIIMatch] = []

        def _claim(
            pii_type: PIIType,
            start: int,
            end: int,
            canonical_value: str,
        ) -> None:
            if start >= end or _overlaps(start, end, occupied):
                return
            occupied.append((start, end))
            matches.append(
                PIIMatch(
                    pii_type=pii_type,
                    start=start,
                    end=end,
                    raw_value=text[start:end],
                    canonical_value=canonical_value,
                )
            )

        # 1. 18-digit Resident Identity Cards (GB 11643-1999 checksum)
        for match in _ID_CARD_RE.finditer(folded):
            canonical = _strip_inline_separators(match.group(0)).upper()
            if is_valid_cn_id_card(canonical):
                _claim(PIIType.ID_CARD, match.start(), match.end(), canonical)

        # 2. Context-triggered internal bank / corporate account numbers
        for match in _ACCT_NO_RE.finditer(folded):
            acct_start = match.start("acct")
            acct_end = match.end("acct")
            canonical = _strip_inline_separators(match.group("acct"))
            if 10 <= len(canonical) <= 22 and canonical.isdigit():
                _claim(PIIType.ACCT_NO, acct_start, acct_end, canonical)

        # 3. 15-19 digit Bank Cards (Amex 34/37 + strict Luhn + anti-false-positive filters)
        for match in _BANK_CARD_RE.finditer(folded):
            card_start = match.start("card")
            card_end = match.end("card")
            if _overlaps(card_start, card_end, occupied):
                continue
            canonical = _strip_inline_separators(match.group("card"))
            if not (15 <= len(canonical) <= 19) or len(set(canonical)) == 1:
                continue
            if len(canonical) == 15 and not canonical.startswith(("34", "37")):
                continue
            if not is_valid_luhn(canonical):
                continue

            prefix_window = folded[max(0, card_start - 20) : card_start]
            has_card_context = _CARD_CONTEXT_RE.search(prefix_window) is not None
            has_non_card_context = _NON_CARD_CONTEXT_RE.search(prefix_window) is not None
            if has_non_card_context and not has_card_context:
                continue
            if _TIMESTAMP_LIKE_RE.match(canonical) and not has_card_context:
                continue
            if not (_is_plausible_card_iin(canonical) or has_card_context):
                continue

            _claim(PIIType.BANK_CARD, card_start, card_end, canonical)

        # 4. Mainland China mobile numbers
        for match in _PHONE_RE.finditer(folded):
            if _overlaps(match.start(), match.end(), occupied):
                continue
            digits = _strip_inline_separators(match.group(0)).lstrip("+")
            if digits.startswith("0086") and len(digits) == 15:
                digits = digits[4:]
            elif digits.startswith("86") and len(digits) == 13:
                digits = digits[2:]
            if len(digits) == 11 and digits.startswith("1") and digits[1] in "3456789":
                _claim(PIIType.PHONE, match.start(), match.end(), digits)

        # 5. Email addresses
        for match in _EMAIL_RE.finditer(folded):
            if _overlaps(match.start(), match.end(), occupied):
                continue
            canonical = match.group(0).lower()
            _claim(PIIType.EMAIL, match.start(), match.end(), canonical)

        # 6a. Known contact names (ASCII-word-bounded when ASCII, longest first)
        if known_names:
            cleaned_names = sorted(
                {
                    name.strip()
                    for name in known_names
                    if len(name.strip()) >= 2 and not name.strip().startswith("PII:")
                },
                key=len,
                reverse=True,
            )
            for name in cleaned_names:
                prefix_guard = (
                    r"(?<![A-Za-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
                )
                suffix_guard = (
                    r"(?![A-Za-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
                )
                has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in name)
                if prefix_guard or suffix_guard or has_ascii_alpha:
                    pattern = re.compile(
                        f"{prefix_guard}{re.escape(name)}{suffix_guard}",
                        re.IGNORECASE,
                    )
                    for match in pattern.finditer(text):
                        _claim(PIIType.PERSON, match.start(), match.end(), name)
                else:
                    search_from = 0
                    while True:
                        idx = text.find(name, search_from)
                        if idx == -1:
                            break
                        _claim(PIIType.PERSON, idx, idx + len(name), name)
                        search_from = idx + len(name)

        # 6b. Context-aware Chinese person names
        for match in _PERSON_CONTEXT_RE.finditer(folded):
            cand_start = match.start("candidate")
            raw_candidate = match.group("candidate")
            trimmed = _PERSON_TRAILING_ACTION_RE.sub("", raw_candidate)
            if not (2 <= len(trimmed) <= 4):
                continue
            if trimmed in _PERSON_STOPWORDS:
                continue
            _claim(PIIType.PERSON, cand_start, cand_start + len(trimmed), trimmed)

        matches.sort(key=lambda item: item.start)
        return matches

    def redact(
        self,
        text: str,
        *,
        known_names: Sequence[str] | None = None,
        existing_placeholders: dict[tuple[PIIType, str], str] | None = None,
    ) -> RedactionResult:
        """Redact PII in-memory with deterministic placeholder reuse."""
        matches = self.find_matches(text, known_names=known_names)
        if not matches:
            return RedactionResult(redacted_text=text, placeholder_types={}, matches_count=0)

        mapping: dict[tuple[PIIType, str], str] = (
            existing_placeholders if existing_placeholders is not None else {}
        )
        counters: dict[PIIType, int] = {}
        for (existing_type, _canonical), placeholder in mapping.items():
            suffix = placeholder.rsplit("_", maxsplit=1)[-1]
            if suffix.isdigit():
                counters[existing_type] = max(counters.get(existing_type, 0), int(suffix))

        assigned: list[tuple[PIIMatch, str]] = []
        placeholder_types: dict[str, PIIType] = {}

        for match in matches:
            key = (match.pii_type, match.canonical_value)
            placeholder = mapping.get(key)
            if placeholder is None:
                next_index = counters.get(match.pii_type, 0) + 1
                counters[match.pii_type] = next_index
                placeholder = format_placeholder(match.pii_type, next_index)
                mapping[key] = placeholder
            placeholder_types[placeholder] = match.pii_type
            assigned.append((match, placeholder))

        chunks: list[str] = []
        cursor = 0
        for match, placeholder in assigned:
            chunks.append(text[cursor : match.start])
            chunks.append(placeholder)
            cursor = match.end
        chunks.append(text[cursor:])

        return RedactionResult(
            redacted_text="".join(chunks),
            placeholder_types=placeholder_types,
            matches_count=len(assigned),
        )
