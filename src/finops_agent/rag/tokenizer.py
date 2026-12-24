"""FinOps Chinese tokenizer and PII placeholder query sanitizer for Hybrid RAG.

Implements ADR-0001 Amendments (2026-12-25):
- Maps ``PII:<TYPE>_<N>`` placeholders to generic Chinese domain nouns without
  ever touching ``PIIVault`` or plaintext PII.
- Wraps an isolated ``jieba.Tokenizer`` with an explicit cache file path so the
  container's read-only rootfs and bounded ``/tmp`` tmpfs remain safe.
- Produces clean ``simple`` FTS token streams and injection-proof PostgreSQL
  ``to_tsquery('simple', ...)`` OR expressions.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Final, Protocol, cast

from finops_agent.privacy.redactor import PLACEHOLDER_PATTERN, PIIType

DEFAULT_JIEBA_CACHE_FILE: Final[str] = "/tmp/finops_jieba.cache"  # noqa: S108
DEFAULT_MAX_QUERY_CHARS: Final[int] = 2000
DEFAULT_MAX_TSQUERY_TERMS: Final[int] = 24
_DOMAIN_TERM_FREQ: Final[int] = 100_000

PII_DOMAIN_NOUN_MAP: Final[dict[PIIType, str]] = {
    PIIType.ID_CARD: "身份证",
    PIIType.BANK_CARD: "银行卡",
    PIIType.PHONE: "手机号",
    PIIType.EMAIL: "邮箱",
    PIIType.PERSON: "客户姓名",
    PIIType.ACCT_NO: "资金账号",
}

FINOPS_DOMAIN_TERMS: Final[tuple[str, ...]] = (
    # Core dispute & financial operations terminology
    "盗刷",
    "拒付",
    "挂失",
    "冻结",
    "解冻",
    "调单",
    "豁免",
    "冲正",
    "退单",
    "四眼审批",
    "异常交易",
    "非本人交易",
    "伪卡",
    "重复扣款",
    "争议处理",
    "账单异议",
    "反洗钱",
    "风险核查",
    "止付",
    "风控",
    "签购单",
    "滞纳金",
    "违约金",
    "超限费",
    "联名卡",
    "公务卡",
    "原路退回",
    "先行赔付",
    "循环利息",
    "自动退款",
    "信用卡",
    "借记卡",
    "持卡人",
    "收单行",
    "预授权",
    "反欺诈",
    # PII domain nouns (aligned with PII_DOMAIN_NOUN_MAP)
    "身份证",
    "银行卡",
    "手机号",
    "邮箱",
    "客户姓名",
    "资金账号",
)

_CHINESE_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "的",
        "了",
        "在",
        "是",
        "我",
        "有",
        "和",
        "就",
        "都",
        "也",
        "很",
        "到",
        "说",
        "要",
        "去",
        "你",
        "会",
        "着",
        "这",
        "那",
        "啊",
        "呢",
        "吗",
        "吧",
        "呀",
        "嘛",
        "哦",
        "请",
        "请问",
        "您好",
        "你好",
        "一下",
        "什么",
        "怎么",
        "如何",
        "可以",
        "能否",
        "以及",
        "或者",
        "并且",
        "关于",
        "对于",
        "如果",
        "因为",
        "所以",
        "但是",
        "然后",
        "这个",
        "那个",
        "这些",
        "那些",
        "一个",
        "自己",
        "帮我",
    }
)

_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_NON_TOKEN_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[^0-9a-z\u3400-\u4dbf\u4e00-\u9fff]+")
_TSQUERY_FORBIDDEN_RE: Final[re.Pattern[str]] = re.compile(r"[&|!():*<>'\\\s]+")


class _JiebaTokenizerProto(Protocol):
    """Minimal typing surface for ``jieba.Tokenizer`` without requiring stubs."""

    tmp_dir: str | None
    cache_file: str | None
    initialized: bool

    def initialize(self, dictionary: str | None = None) -> None: ...
    def add_word(self, word: str, freq: int | None = None, tag: str | None = None) -> None: ...
    def lcut(self, sentence: str, cut_all: bool = False, HMM: bool = True) -> list[str]: ...


class _JiebaModuleProto(Protocol):
    """Minimal typing surface for the ``jieba`` module."""

    def Tokenizer(self) -> _JiebaTokenizerProto: ...
    def setLogLevel(self, log_level: int) -> None: ...


def _load_jieba_module() -> _JiebaModuleProto:
    module = cast(_JiebaModuleProto, importlib.import_module("jieba"))
    module.setLogLevel(logging.WARNING)
    return module


def sanitize_rag_query(text: str, *, max_chars: int = DEFAULT_MAX_QUERY_CHARS) -> str:
    """Replace ``PII:<TYPE>_<N>`` placeholders with generic Chinese domain nouns.

    Never resolves plaintext PII or interacts with ``PIIVault``. Normalizes
    consecutive whitespace and truncates the result to ``max_chars``.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if not text:
        return ""

    def _replace_placeholder(match: re.Match[str]) -> str:
        raw_token = match.group(0)
        type_name = raw_token.removeprefix("PII:").rsplit("_", maxsplit=1)[0]
        return PII_DOMAIN_NOUN_MAP[PIIType(type_name)]

    replaced = PLACEHOLDER_PATTERN.sub(_replace_placeholder, text)
    normalized = _WHITESPACE_RE.sub(" ", replaced).strip()
    if len(normalized) > max_chars:
        return normalized[:max_chars].rstrip()
    return normalized


class FinOpsTokenizer:
    """Thread-safe isolated ``jieba.Tokenizer`` configured with FinOps domain terms."""

    def __init__(
        self,
        *,
        cache_file: str | Path = DEFAULT_JIEBA_CACHE_FILE,
        domain_terms: Iterable[str] = FINOPS_DOMAIN_TERMS,
    ) -> None:
        self._raw_cache_file = str(cache_file)
        self._domain_terms: tuple[str, ...] = tuple(
            dict.fromkeys(term.strip() for term in domain_terms if term.strip())
        )
        self._lock = threading.Lock()
        self._tokenizer: _JiebaTokenizerProto | None = None
        self._loaded = False

    @property
    def cache_path(self) -> Path:
        """Return the resolved filesystem path used for the jieba prefix-dict cache."""
        raw = self._raw_cache_file.strip()
        if not raw:
            raise ValueError("jieba cache_file must not be empty.")
        if os.name == "nt" and raw == DEFAULT_JIEBA_CACHE_FILE and not Path("/tmp").exists():  # noqa: S108
            return Path(tempfile.gettempdir()) / "finops_jieba.cache"
        return Path(raw)

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` once the jieba prefix dictionary and domain terms are loaded."""
        return self._loaded

    def preload(self) -> None:
        """Initialize the isolated jieba tokenizer and register FinOps domain terms.

        Safe to invoke multiple times or via ``asyncio.to_thread()`` at startup.
        """
        if self._loaded:
            return

        with self._lock:
            if self._loaded:
                return

            jieba_mod = _load_jieba_module()
            tokenizer = jieba_mod.Tokenizer()

            target_cache = self.cache_path
            target_cache.parent.mkdir(parents=True, exist_ok=True)
            tokenizer.tmp_dir = str(target_cache.parent)
            tokenizer.cache_file = target_cache.name
            tokenizer.initialize()

            for term in self._domain_terms:
                tokenizer.add_word(term, freq=_DOMAIN_TERM_FREQ)

            self._tokenizer = tokenizer
            self._loaded = True

    def tokenize_for_fts(
        self,
        text: str,
        *,
        max_chars: int = DEFAULT_MAX_QUERY_CHARS,
    ) -> str:
        """Sanitize, segment, normalize, and stopword-filter text for PG ``simple`` FTS."""
        sanitized = sanitize_rag_query(text, max_chars=max_chars)
        if not sanitized:
            return ""

        self.preload()
        tokenizer = self._tokenizer
        if tokenizer is None:  # pragma: no cover - guarded by preload()
            raise RuntimeError("FinOpsTokenizer failed to initialize.")

        raw_tokens = tokenizer.lcut(sanitized, cut_all=False, HMM=True)
        cleaned_tokens: list[str] = []
        for raw_token in raw_tokens:
            lowered = raw_token.lower()
            for piece in _NON_TOKEN_CHARS_RE.split(lowered):
                if not piece or piece in _CHINESE_STOPWORDS:
                    continue
                cleaned_tokens.append(piece)

        return " ".join(cleaned_tokens)

    def build_or_tsquery(
        self,
        text: str,
        *,
        max_terms: int = DEFAULT_MAX_TSQUERY_TERMS,
        max_chars: int = DEFAULT_MAX_QUERY_CHARS,
    ) -> str | None:
        """Build an injection-safe OR-joined expression for ``to_tsquery('simple', ...)``.

        Returns ``None`` when no searchable terms remain after sanitization and filtering.
        """
        if max_terms <= 0:
            raise ValueError("max_terms must be a positive integer.")

        tokenized = self.tokenize_for_fts(text, max_chars=max_chars)
        if not tokenized:
            return None

        unique_terms: list[str] = []
        seen: set[str] = set()
        for raw_term in tokenized.split():
            safe_term = _TSQUERY_FORBIDDEN_RE.sub("", raw_term)
            if not safe_term or safe_term in seen:
                continue
            seen.add(safe_term)
            unique_terms.append(safe_term)
            if len(unique_terms) >= max_terms:
                break

        if not unique_terms:
            return None
        return " | ".join(unique_terms)
