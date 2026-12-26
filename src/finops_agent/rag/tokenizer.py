"""FinOps Chinese tokenizer and PII query sanitizer for Hybrid RAG.

Implements ADR-0001 Amendments (2026-12-25):
- Defense-in-depth stateless ``PIIRedactor`` scrubbing + ``PII:<TYPE>_<N>``
  placeholder mapping to generic Chinese domain nouns without ever touching
  ``PIIVault`` or exposing plaintext PII.
- Wraps an isolated ``jieba.Tokenizer`` supporting zero-write read-only
  pre-baked container caches (``/app/jieba.cache``) and lock-coordinated
  private local caches with free-space checks and orphan temp cleanup.
- Produces clean ``simple`` FTS token streams (with full-width ASCII/digit
  folding) and injection-proof PostgreSQL ``to_tsquery('simple', ...)`` OR
  expressions.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import BinaryIO, Final, Protocol, cast

from finops_agent.privacy.redactor import PIIRedactor, PIIType

logger = logging.getLogger(__name__)

DEFAULT_JIEBA_CACHE_FILE: Final[str] = "/tmp/finops_jieba/finops_jieba.cache"  # noqa: S108
DEFAULT_MAX_QUERY_CHARS: Final[int] = 2000
DEFAULT_MAX_TSQUERY_TERMS: Final[int] = 24
_DOMAIN_TERM_FREQ: Final[int] = 100_000
_MIN_CACHE_FREE_BYTES: Final[int] = 24 * 1024 * 1024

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

# Boundary-free placeholder pattern so adjacent-ASCII tokens like
# "PII:BANK_CARD_1s" or "cardPII:ID_CARD_1" are cleanly mapped.
_RAG_PLACEHOLDER_RE: Final[re.Pattern[str]] = re.compile(
    r"PII:(?:ID_CARD|BANK_CARD|PHONE|EMAIL|PERSON|ACCT_NO)_\d+"
)
_C0_NON_WS_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_NON_TOKEN_CHARS_RE: Final[re.Pattern[str]] = re.compile(r"[^0-9a-z\u3400-\u4dbf\u4e00-\u9fff]+")
_TSQUERY_FORBIDDEN_RE: Final[re.Pattern[str]] = re.compile(r"[&|!():*<>'\\\s]+")

_FULLWIDTH_ASCII_FOLD_TABLE: Final[dict[int, int]] = {
    **{code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)},
    0x3000: 0x20,
}

_STATELESS_PII_REDACTOR: Final[PIIRedactor] = PIIRedactor()
_JIEBA_INIT_LOCK = threading.Lock()


class _JiebaTokenizerProto(Protocol):
    """Minimal typing surface for ``jieba.Tokenizer`` without requiring stubs."""

    tmp_dir: str | None
    cache_file: str | None
    initialized: bool
    FREQ: dict[str, int]
    total: int

    def initialize(self, dictionary: str | None = None) -> None: ...
    def get_dict_file(self) -> BinaryIO: ...
    def gen_pfdict(self, f: BinaryIO) -> tuple[dict[str, int], int]: ...
    def add_word(self, word: str, freq: int | None = None, tag: str | None = None) -> None: ...
    def lcut(self, sentence: str, cut_all: bool = False, HMM: bool = True) -> list[str]: ...


class _JiebaModuleProto(Protocol):
    """Minimal typing surface for the ``jieba`` module."""

    __file__: str | None

    def Tokenizer(self) -> _JiebaTokenizerProto: ...
    def setLogLevel(self, log_level: int) -> None: ...


class _FcntlProto(Protocol):
    """Minimal typing surface for POSIX ``fcntl``."""

    LOCK_EX: int
    LOCK_UN: int

    def flock(self, fd: int, operation: int) -> None: ...


def _load_jieba_module() -> _JiebaModuleProto:
    module = cast(_JiebaModuleProto, importlib.import_module("jieba"))
    module.setLogLevel(logging.WARNING)
    return module


def _is_fresh_readable_cache(cache_path: Path, jieba_mod: _JiebaModuleProto) -> bool:
    """Return ``True`` iff ``cache_path`` is a readable, non-empty cache not older than dict.txt."""
    try:
        if not cache_path.is_file() or not os.access(cache_path, os.R_OK):
            return False
        cache_stat = cache_path.stat()
        if cache_stat.st_size <= 0:
            return False
        module_file = getattr(jieba_mod, "__file__", None)
        if module_file:
            dict_path = Path(module_file).parent / "dict.txt"
            if dict_path.is_file() and cache_stat.st_mtime < dict_path.stat().st_mtime:
                return False
        return True
    except OSError:
        return False


@contextmanager
def _interprocess_cache_lock(lock_path: Path) -> Generator[None, None, None]:
    """Coordinate multi-process jieba cache generation via POSIX ``fcntl.flock``."""
    if os.name == "nt":
        yield
        return

    try:
        fcntl_mod = cast(_FcntlProto, importlib.import_module("fcntl"))
    except ImportError:  # pragma: no cover - non-POSIX fallback
        yield
        return

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl_mod.flock(fd, fcntl_mod.LOCK_EX)
        try:
            yield
        finally:
            fcntl_mod.flock(fd, fcntl_mod.LOCK_UN)
    finally:
        os.close(fd)


def _cleanup_orphan_temp_files(directory: Path, *, before_names: set[str]) -> None:
    """Remove any stale ``tmp*`` files left behind in ``directory`` by jieba cache writes."""
    with suppress(OSError):
        for candidate in directory.glob("tmp*"):
            if candidate.name in before_names:
                continue
            if candidate.is_file():
                with suppress(OSError):
                    candidate.unlink(missing_ok=True)


def sanitize_rag_query(text: str, *, max_chars: int = DEFAULT_MAX_QUERY_CHARS) -> str:
    """Scrub plaintext PII and map ``PII:<TYPE>_<N>`` tokens to generic Chinese domain nouns.

    Runs a stateless ``PIIRedactor`` defense-in-depth pass (zero ``PIIVault``
    interaction), strips C0 control characters ``[\\x00-\\x1f\\x7f]``, maps
    placeholders without strict ASCII boundary lookarounds, normalizes
    whitespace, and truncates to ``max_chars``.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")
    if not text:
        return ""

    # Strip non-whitespace C0 control characters first (defeats NUL-byte obfuscation).
    cleaned = _C0_NON_WS_RE.sub("", text)
    if not cleaned:
        return ""

    # Defense-in-depth stateless PII redaction (zero PIIVault access).
    redacted = _STATELESS_PII_REDACTOR.redact(cleaned).redacted_text

    def _replace_placeholder(match: re.Match[str]) -> str:
        raw_token = match.group(0)
        type_name = raw_token.removeprefix("PII:").rsplit("_", maxsplit=1)[0]
        return PII_DOMAIN_NOUN_MAP[PIIType(type_name)]

    replaced = _RAG_PLACEHOLDER_RE.sub(_replace_placeholder, redacted)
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
            return Path(tempfile.gettempdir()) / "finops_jieba" / "finops_jieba.cache"
        return Path(raw)

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` once the jieba prefix dictionary and domain terms are loaded."""
        return self._loaded

    def preload(self) -> None:
        """Initialize the isolated jieba tokenizer and register FinOps domain terms.

        Safe to invoke multiple times or via ``asyncio.to_thread()`` at startup.
        When ``cache_path`` is already present, readable, and newer than jieba's
        ``dict.txt`` (such as pre-baked ``/app/jieba.cache`` inside a read-only
        container), it loads strictly read-only without writing to ``/tmp`` or
        creating lockfiles.
        """
        if self._loaded:
            return

        with self._lock:
            if self._loaded:
                return

            jieba_mod = _load_jieba_module()
            tokenizer = jieba_mod.Tokenizer()
            target_cache = self.cache_path

            with _JIEBA_INIT_LOCK:
                if _is_fresh_readable_cache(target_cache, jieba_mod):
                    self._load_readonly_cache(tokenizer, target_cache)
                else:
                    self._build_or_load_writable_cache(tokenizer, target_cache, jieba_mod)

            for term in self._domain_terms:
                tokenizer.add_word(term, freq=_DOMAIN_TERM_FREQ)

            self._tokenizer = tokenizer
            self._loaded = True

    def _load_readonly_cache(
        self,
        tokenizer: _JiebaTokenizerProto,
        target_cache: Path,
    ) -> None:
        """Load a pre-baked, readable jieba cache file without touching disk or lockfiles."""
        tokenizer.tmp_dir = str(target_cache.parent)
        tokenizer.cache_file = target_cache.name
        tokenizer.initialize()

    def _build_or_load_writable_cache(
        self,
        tokenizer: _JiebaTokenizerProto,
        target_cache: Path,
        jieba_mod: _JiebaModuleProto,
    ) -> None:
        """Build or load a local jieba cache inside a coordinated writable directory."""
        parent_dir = target_cache.parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt" and parent_dir.name == "finops_jieba":
            with suppress(OSError):
                os.chmod(parent_dir, 0o700)

        lock_path = target_cache.with_name(f".{target_cache.name}.lock")
        with _interprocess_cache_lock(lock_path):
            if _is_fresh_readable_cache(target_cache, jieba_mod):
                self._load_readonly_cache(tokenizer, target_cache)
                return

            free_bytes = shutil.disk_usage(parent_dir).free
            if free_bytes < _MIN_CACHE_FREE_BYTES:
                logger.warning(
                    "Insufficient free space (%d bytes) for jieba cache at %s; "
                    "initializing prefix dictionary in memory only.",
                    free_bytes,
                    target_cache,
                )
                with tokenizer.get_dict_file() as dict_fh:
                    tokenizer.FREQ, tokenizer.total = tokenizer.gen_pfdict(dict_fh)
                tokenizer.initialized = True
                return

            before_tmps = {p.name for p in parent_dir.glob("tmp*")}
            tokenizer.tmp_dir = str(parent_dir)
            tokenizer.cache_file = target_cache.name
            try:
                tokenizer.initialize()
            finally:
                _cleanup_orphan_temp_files(parent_dir, before_names=before_tmps)

    def tokenize_for_fts(
        self,
        text: str,
        *,
        max_chars: int = DEFAULT_MAX_QUERY_CHARS,
    ) -> str:
        """Sanitize, fold full-width ASCII, segment, and stopword-filter for PG ``simple`` FTS."""
        sanitized = sanitize_rag_query(text, max_chars=max_chars)
        if not sanitized:
            return ""

        folded = sanitized.translate(_FULLWIDTH_ASCII_FOLD_TABLE)

        self.preload()
        tokenizer = self._tokenizer
        if tokenizer is None:  # pragma: no cover - guarded by preload()
            raise RuntimeError("FinOpsTokenizer failed to initialize.")

        raw_tokens = tokenizer.lcut(folded, cut_all=False, HMM=True)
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
