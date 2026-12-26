"""Dual stateless Streamable-HTTP MCP servers (``/internal/mcp/read`` and ``/internal/mcp/write``).

Implements ADR-0002, ADR-0003, and ADR-0004 Amendments (2026-12-25):
- Strict Pydantic v2 ``ArgModelBase`` schemas with ``extra="forbid"``
  (``additionalProperties: false`` in exported JSON Schemas).
- Tool metadata hygiene: strips C0/DEL control chars (``[\\x00-\\x1f\\x7f]``) and caps
  every tool description at 2,048 characters.
- Concise validation feedback with secret/PII scrubbing and opaque ``error_id``
  500 responses with zero traceback or secret leakage.
- Read gateway (bounded ``asyncio.Semaphore`` concurrency, zero write tools) vs
  Write gateway (PG16 advisory-lock + single-transaction Phase 1, isolated Phase 2,
  atomic Phase 3, and idempotent reconciliation).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, cast
from urllib.parse import urlsplit

import psycopg
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.tools import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp.types import CallToolResult, TextContent
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from finops_agent.config import Settings
from finops_agent.mcp.chatwoot_client import (
    ChatwootPrivateNoteClient,
    ChatwootWritebackError,
)
from finops_agent.mcp.context import (
    FinOpsContext,
    MCPContextError,
    require_verified_finops_context,
)
from finops_agent.mcp.core_banking import (
    MAX_TRANSACTIONS_LIMIT,
    PG_BIGINT_MAX,
    PG_BIGINT_SAFE_MIN,
    AccountStatus,
    CoreBankingAdapter,
    InvalidStateTransitionError,
    LedgerConflictError,
    validate_account_status_transition,
)
from finops_agent.mcp.governance import (
    ConsumedProposal,
    GovernanceConfigError,
    HITLApprovalRequiredError,
    HITLRiskLevel,
    IdempotencyConflictError,
    RiskClassification,
    acquire_write_advisory_lock,
    claim_idempotency_entry,
    classify_adjustment_risk,
    compute_request_hash,
    finalize_idempotency_entry,
    is_emergency_stop_active,
    lookup_idempotency_entry,
    record_mcp_audit_event,
    verify_active_job_lease,
    verify_and_consume_hitl_proposal,
)
from finops_agent.mcp.redaction import (
    PIITokenResolutionError,
    aredact_mcp_payload,
    build_vault_session_id,
    detokenize_and_canonicalize,
    enforce_output_budget,
    redact_mcp_payload,
)
from finops_agent.privacy.redactor import PIIRedactor, PIIType
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault, PrivacyError
from finops_agent.rag.retriever import MAX_TOP_K, HybridRetriever, RetrievalRequest

logger = logging.getLogger(__name__)

MAX_TOOL_DESCRIPTION_CHARS = 2048
MAX_ERROR_TRACEBACK_CHARS = 1500
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_TRUNCATION_MARKER = "\n...[truncated]...\n"

PoolProvider = Callable[[], AsyncConnectionPool[Any] | None]
RetrieverProvider = Callable[[], HybridRetriever]
ChatwootClientProvider = Callable[[], ChatwootPrivateNoteClient | None]


def sanitize_tool_description(description: str) -> str:
    """Strip C0/DEL control chars and cap description length at 2,048 characters."""
    cleaned = _CONTROL_CHAR_RE.sub("", description).strip()
    if not cleaned:
        raise ValueError("Tool description must not be empty after sanitization.")
    if len(cleaned) > MAX_TOOL_DESCRIPTION_CHARS:
        return cleaned[:MAX_TOOL_DESCRIPTION_CHARS]
    return cleaned


def truncate_head_tail(text: str, *, max_chars: int = MAX_ERROR_TRACEBACK_CHARS) -> str:
    """Deterministically truncate long text keeping head and tail within ``max_chars``."""
    if max_chars < len(_TRUNCATION_MARKER) + 2:
        raise ValueError("max_chars is too small for head/tail truncation.")
    if len(text) <= max_chars:
        return text
    remaining = max_chars - len(_TRUNCATION_MARKER)
    head_len = remaining // 2
    tail_len = remaining - head_len
    return f"{text[:head_len]}{_TRUNCATION_MARKER}{text[-tail_len:]}"


def _collect_configured_secrets(settings: Settings | None) -> tuple[str, ...]:
    """Collect all non-empty configured ``SecretStr`` values from ``Settings`` for scrubbing."""
    if settings is None:
        return ()
    secrets_found: set[str] = set()
    for field_name in type(settings).model_fields:
        value = getattr(settings, field_name, None)
        if isinstance(value, SecretStr):
            raw = value.get_secret_value().strip()
            if len(raw) >= 4:
                secrets_found.add(raw)
                if "://" in raw:
                    try:
                        parsed_pw = urlsplit(raw).password
                        if parsed_pw and len(parsed_pw) >= 4:
                            secrets_found.add(parsed_pw)
                    except ValueError:
                        pass
    return tuple(sorted(secrets_found, key=len, reverse=True))


def _scrub_error_text(
    text: str,
    *,
    redactor: PIIRedactor | None = None,
    settings: Settings | None = None,
) -> str:
    scrubbed = text
    for secret_value in _collect_configured_secrets(settings):
        if secret_value in scrubbed:
            scrubbed = scrubbed.replace(secret_value, "[REDACTED_SECRET]")
    active_redactor = redactor or PIIRedactor()
    return active_redactor.redact(scrubbed).redacted_text


def format_validation_error(
    tool_name: str,
    exc: ValidationError,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build concise missing/extra/type-mismatch validation feedback without echoing raw values."""
    missing_fields: list[str] = []
    extra_fields: list[str] = []
    field_errors: list[dict[str, str]] = []

    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ())]
        field_path = ".".join(loc_parts) if loc_parts else "__root__"
        err_type = str(err.get("type", "validation_error"))
        raw_msg = str(err.get("msg", "Invalid argument."))
        safe_msg = _scrub_error_text(raw_msg, settings=settings)
        if err_type == "missing":
            missing_fields.append(field_path)
        elif err_type == "extra_forbidden":
            extra_fields.append(field_path)
        field_errors.append(
            {
                "field": field_path,
                "type": err_type,
                "message": safe_msg,
            }
        )

    return {
        "ok": False,
        "status_code": 422,
        "error_code": "VALIDATION_ERROR",
        "tool_name": tool_name,
        "missing_fields": sorted(set(missing_fields)),
        "extra_fields": sorted(set(extra_fields)),
        "errors": field_errors,
    }


def build_json_tool_result(
    payload: Mapping[str, Any],
    *,
    is_error: bool = False,
) -> CallToolResult:
    """Serialize a structured mapping into a single MCP JSON ``TextContent`` block."""
    serialized = json.dumps(
        dict(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=serialized)],
        is_error=is_error,
    )


def build_error_tool_result(
    *,
    status_code: int,
    error_code: str,
    message: str,
    tool_name: str,
    details: Mapping[str, Any] | None = None,
    settings: Settings | None = None,
) -> CallToolResult:
    """Build a machine-readable MCP error payload with sanitized text and zero tracebacks."""
    payload: dict[str, Any] = {
        "ok": False,
        "status_code": status_code,
        "error_code": error_code,
        "tool_name": tool_name,
        "message": _scrub_error_text(message, settings=settings),
    }
    if details:
        payload["details"] = redact_mcp_payload(dict(details))
    return build_json_tool_result(payload, is_error=True)


def _build_ambiguous_503_result(
    *,
    exc: BaseException,
    tool_name: str,
    error_code: str,
    message: str,
    settings: Settings | None = None,
) -> CallToolResult:
    """Log safe structured metadata only and return an ambiguous 503 with opaque ``error_id``."""
    error_id = str(uuid.uuid4())
    sqlstate = getattr(exc, "sqlstate", None)
    logger.error(
        "MCP ambiguous write failure error_id=%s tool_name=%s exc_type=%s sqlstate=%s",
        error_id,
        tool_name,
        type(exc).__name__,
        sqlstate,
        extra={
            "error_id": error_id,
            "tool_name": tool_name,
            "exc_type": type(exc).__name__,
            "sqlstate": sqlstate,
        },
    )
    return build_json_tool_result(
        {
            "ok": False,
            "status_code": 503,
            "error_code": error_code,
            "tool_name": tool_name,
            "message": _scrub_error_text(message, settings=settings),
            "error_id": error_id,
        },
        is_error=True,
    )


def _reject_bool_int(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for integer fields.")
    return value


def _strip_optional_str(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


class _StrictToolArgs(ArgModelBase):
    """Base argument schema for all MCP tools enforcing ``extra='forbid'``."""

    model_config = ConfigDict(
        extra="forbid",
        arbitrary_types_allowed=True,
        hide_input_in_errors=True,
    )


class SearchPoliciesArgs(_StrictToolArgs):
    """Input schema for ``search_policies`` (tenant/clearance injected from context only)."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=MAX_TOP_K, ge=1, le=MAX_TOP_K)
    as_of: str | None = Field(default=None, max_length=64)

    @field_validator("top_k", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("as_of", mode="before")
    @classmethod
    def _normalize_as_of(cls, value: Any) -> Any:
        return _strip_optional_str(value)


class GetAccountSummaryArgs(_StrictToolArgs):
    """Input schema for ``get_account_summary``."""

    core_account_id: str | None = Field(default=None, max_length=128)
    card_token: str | None = Field(default=None, max_length=128)
    account_token: str | None = Field(default=None, max_length=128)

    @field_validator("core_account_id", "card_token", "account_token", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> Any:
        return _strip_optional_str(value)

    @model_validator(mode="after")
    def _require_identifier(self) -> GetAccountSummaryArgs:
        if not any((self.core_account_id, self.card_token, self.account_token)):
            raise ValueError(
                "At least one of core_account_id, card_token, or account_token is required."
            )
        return self


class ListTransactionsArgs(_StrictToolArgs):
    """Input schema for ``list_transactions`` with hard ``limit <= 20`` pagination cap."""

    core_account_id: str = Field(min_length=1, max_length=128)
    limit: int = Field(default=MAX_TRANSACTIONS_LIMIT, ge=1, le=MAX_TRANSACTIONS_LIMIT)
    offset: int = Field(default=0, ge=0, le=PG_BIGINT_MAX)

    @field_validator("limit", "offset", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)


class GetDisputeStatusArgs(_StrictToolArgs):
    """Input schema for ``get_dispute_status``."""

    dispute_id: str | None = Field(default=None, max_length=128)
    core_account_id: str | None = Field(default=None, max_length=128)

    @field_validator("dispute_id", "core_account_id", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: Any) -> Any:
        return _strip_optional_str(value)

    @model_validator(mode="after")
    def _require_identifier(self) -> GetDisputeStatusArgs:
        if not any((self.dispute_id, self.core_account_id)):
            raise ValueError("At least one of dispute_id or core_account_id is required.")
        return self


class IssueDisputeAdjustmentArgs(_StrictToolArgs):
    """Input schema for ``issue_dispute_adjustment``."""

    idempotency_key: str = Field(min_length=1, max_length=128)
    core_account_id: str = Field(min_length=1, max_length=128)
    expected_ledger_version: int = Field(ge=1, le=PG_BIGINT_MAX)
    amount_cents: int = Field(ge=PG_BIGINT_SAFE_MIN, le=PG_BIGINT_MAX)
    merchant_name: str = Field(min_length=1, max_length=256)
    proposal_id: uuid.UUID | None = None
    proposal_hash: str | None = Field(default=None, max_length=128)
    is_policy_exception: bool = False
    single_compliance_warning: bool = False
    consecutive_policy_denials: int = Field(default=0, ge=0, le=1000)
    split_tx_flag: bool = False

    @field_validator(
        "expected_ledger_version",
        "amount_cents",
        "consecutive_policy_denials",
        mode="before",
    )
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("proposal_hash", mode="before")
    @classmethod
    def _normalize_proposal_hash(cls, value: Any) -> Any:
        return _strip_optional_str(value)

    @field_validator("amount_cents")
    @classmethod
    def _require_nonzero_amount(cls, value: int) -> int:
        if value == 0:
            raise ValueError("amount_cents must be non-zero.")
        return value


class UpdateAccountStatusArgs(_StrictToolArgs):
    """Input schema for ``update_account_status``."""

    idempotency_key: str = Field(min_length=1, max_length=128)
    core_account_id: str = Field(min_length=1, max_length=128)
    expected_ledger_version: int = Field(ge=1, le=PG_BIGINT_MAX)
    current_status: AccountStatus
    target_status: AccountStatus
    proposal_id: uuid.UUID | None = None
    proposal_hash: str | None = Field(default=None, max_length=128)

    @field_validator("expected_ledger_version", mode="before")
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("proposal_hash", mode="before")
    @classmethod
    def _normalize_proposal_hash(cls, value: Any) -> Any:
        return _strip_optional_str(value)


class PostPrivateNoteArgs(_StrictToolArgs):
    """Input schema for ``post_private_note`` (tenant/conversation injected from context only)."""

    idempotency_key: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=1, max_length=8000)


class _StrictMCPTool(Tool):
    """MCP ``Tool`` enforcing strict Pydantic validation and opaque 500 error boundaries."""

    _settings: Settings | None = PrivateAttr(default=None)

    def bind_settings(self, settings: Settings | None) -> None:
        self._settings = settings

    async def run(
        self,
        arguments: dict[str, Any],
        context: Context[Any, Any],
        convert_result: bool = False,
    ) -> Any:
        _ = context
        try:
            validated = self.fn_metadata.validate_arguments(arguments)
        except ValidationError as exc:
            return build_json_tool_result(
                format_validation_error(self.name, exc, settings=self._settings),
                is_error=True,
            )

        try:
            result = await self.fn(**validated)
        except MCPContextError as exc:
            return build_error_tool_result(
                status_code=exc.status_code,
                error_code=exc.error_code,
                message=str(exc),
                tool_name=self.name,
                settings=self._settings,
            )
        except Exception as exc:
            error_id = str(uuid.uuid4())
            sqlstate = getattr(exc, "sqlstate", None)
            logger.error(
                "MCP tool internal error error_id=%s tool_name=%s exc_type=%s sqlstate=%s",
                error_id,
                self.name,
                type(exc).__name__,
                sqlstate,
                extra={
                    "error_id": error_id,
                    "tool_name": self.name,
                    "exc_type": type(exc).__name__,
                    "sqlstate": sqlstate,
                },
            )
            return build_json_tool_result(
                {
                    "status_code": 500,
                    "error_code": "INTERNAL_TOOL_ERROR",
                    "message": "Internal tool execution failed.",
                    "error_id": error_id,
                },
                is_error=True,
            )

        if convert_result:
            return self.fn_metadata.convert_result(result)
        return result


def _make_strict_tool(
    *,
    name: str,
    description: str,
    arg_model: type[_StrictToolArgs],
    fn: Callable[..., Any],
    settings: Settings | None = None,
) -> _StrictMCPTool:
    sanitized_desc = sanitize_tool_description(description)
    schema = arg_model.model_json_schema(by_alias=True)
    schema.pop("title", None)
    schema["additionalProperties"] = False
    tool = _StrictMCPTool(
        fn=fn,
        name=name,
        title=None,
        description=sanitized_desc,
        parameters=schema,
        fn_metadata=FuncMetadata(arg_model=arg_model),
        is_async=True,
        context_kwarg=None,
        annotations=None,
    )
    tool.bind_settings(settings)
    return tool


def _require_vault_cipher(settings: Settings) -> tuple[FernetVaultCipher, PIIVault]:
    cipher = FernetVaultCipher(settings.pii_vault_fernet_key)
    vault = PIIVault(cipher=cipher, ttl_hours=settings.pii_vault_ttl_hours)
    return cipher, vault


def _parse_iso_as_of(as_of: str | None) -> datetime | None:
    if as_of is None:
        return None
    normalized = as_of[:-1] + "+00:00" if as_of.endswith("Z") else as_of
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("as_of must include a timezone offset (e.g. Z or +00:00).")
    return parsed


def build_read_mcp_server(
    *,
    settings: Settings,
    agent_pool_provider: PoolProvider,
    core_pool_provider: PoolProvider,
    retriever_provider: RetrieverProvider,
    adapter: CoreBankingAdapter | None = None,
    max_concurrency: int = 8,
) -> MCPServer:
    """Build the read-only MCP server mounted at ``/internal/mcp/read``."""
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1.")

    core_adapter = adapter or CoreBankingAdapter()
    read_semaphore = asyncio.Semaphore(max_concurrency)

    async def search_policies(
        *,
        query: str,
        top_k: int = MAX_TOP_K,
        as_of: str | None = None,
    ) -> CallToolResult:
        tool_name = "search_policies"
        ctx = require_verified_finops_context()
        try:
            parsed_as_of = _parse_iso_as_of(as_of)
        except ValueError as exc:
            return build_error_tool_result(
                status_code=422,
                error_code="VALIDATION_ERROR",
                message=str(exc),
                tool_name=tool_name,
                settings=settings,
            )

        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
            )

        retriever = retriever_provider()
        request = RetrievalRequest(
            query=query,
            account_id=ctx.account_id,
            caller_clearance=ctx.clearance_level,
            as_of=parsed_as_of,
            top_k=top_k,
        )

        async with read_semaphore, agent_pool.connection() as agent_conn:
            result = await retriever.retrieve_with_connection(agent_conn, request)
            redacted = redact_mcp_payload(result.model_dump(mode="json"))
            budgeted = enforce_output_budget(
                cast(Mapping[str, Any], redacted),
                tool_name=tool_name,
                max_chars=settings.tool_output_inline_max_chars,
            )
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.tool_called",
                ctx=ctx,
                tool_name=tool_name,
                payload={
                    "retrieval_mode": result.retrieval_mode,
                    "chunk_count": len(result.chunks),
                    "rerank_degraded": result.rerank_degraded,
                },
            )
        return build_json_tool_result(budgeted, is_error=False)

    async def get_account_summary(
        *,
        core_account_id: str | None = None,
        card_token: str | None = None,
        account_token: str | None = None,
    ) -> CallToolResult:
        tool_name = "get_account_summary"
        ctx = require_verified_finops_context()
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
            )
        core_pool = core_pool_provider()
        if core_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CORE_POOL_UNAVAILABLE",
                message="Core banking database pool is unavailable.",
                tool_name=tool_name,
            )

        try:
            cipher, vault = _require_vault_cipher(settings)
        except PrivacyError:
            return build_error_tool_result(
                status_code=503,
                error_code="PRIVACY_VAULT_UNAVAILABLE",
                message="PII vault encryption key is not configured.",
                tool_name=tool_name,
            )

        session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
        async with read_semaphore, agent_pool.connection() as agent_conn:
            canonical_card: str | None = None
            canonical_acct: str | None = None
            try:
                if card_token is not None:
                    canonical_card = await detokenize_and_canonicalize(
                        agent_conn,
                        vault=vault,
                        session_id=session_id,
                        pii_type=PIIType.BANK_CARD,
                        token_or_value=card_token,
                        require_vault_token=True,
                    )
                if account_token is not None:
                    canonical_acct = await detokenize_and_canonicalize(
                        agent_conn,
                        vault=vault,
                        session_id=session_id,
                        pii_type=PIIType.ACCT_NO,
                        token_or_value=account_token,
                        require_vault_token=True,
                    )
            except (PIITokenResolutionError, PrivacyError) as exc:
                return build_error_tool_result(
                    status_code=422,
                    error_code="INVALID_PII_TOKEN",
                    message=str(exc),
                    tool_name=tool_name,
                    settings=settings,
                )

            async with core_pool.connection() as core_conn:
                account = await core_adapter.get_account_summary(
                    core_conn,
                    chatwoot_account_id=ctx.account_id,
                    core_account_id=core_account_id,
                    canonical_card_no=canonical_card,
                    canonical_account_no=canonical_acct,
                )

            if account is None:
                await record_mcp_audit_event(
                    agent_conn,
                    event_type="mcp.tool_called",
                    ctx=ctx,
                    tool_name=tool_name,
                    payload={"found": False, "core_account_id": core_account_id},
                )
                return build_json_tool_result({"found": False, "account": None}, is_error=False)

            redacted_account = await aredact_mcp_payload(
                account,
                conn=agent_conn,
                cipher=cipher,
                session_id=session_id,
                ttl_hours=settings.pii_vault_ttl_hours,
            )
            budgeted = enforce_output_budget(
                {"found": True, "account": redacted_account},
                tool_name=tool_name,
                max_chars=settings.tool_output_inline_max_chars,
            )
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.tool_called",
                ctx=ctx,
                tool_name=tool_name,
                payload={"found": True, "core_account_id": account.core_account_id},
            )
        return build_json_tool_result(budgeted, is_error=False)

    async def list_transactions(
        *,
        core_account_id: str,
        limit: int = MAX_TRANSACTIONS_LIMIT,
        offset: int = 0,
    ) -> CallToolResult:
        tool_name = "list_transactions"
        ctx = require_verified_finops_context()
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
            )
        core_pool = core_pool_provider()
        if core_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CORE_POOL_UNAVAILABLE",
                message="Core banking database pool is unavailable.",
                tool_name=tool_name,
            )

        try:
            cipher, _vault = _require_vault_cipher(settings)
        except PrivacyError:
            return build_error_tool_result(
                status_code=503,
                error_code="PRIVACY_VAULT_UNAVAILABLE",
                message="PII vault encryption key is not configured.",
                tool_name=tool_name,
            )

        session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
        async with read_semaphore, core_pool.connection() as core_conn:
            transactions = await core_adapter.list_transactions(
                core_conn,
                chatwoot_account_id=ctx.account_id,
                core_account_id=core_account_id,
                limit=limit,
                offset=offset,
            )

        async with agent_pool.connection() as agent_conn:
            redacted_txs = await aredact_mcp_payload(
                transactions,
                conn=agent_conn,
                cipher=cipher,
                session_id=session_id,
                ttl_hours=settings.pii_vault_ttl_hours,
            )
            budgeted = enforce_output_budget(
                {
                    "core_account_id": core_account_id,
                    "count": len(transactions),
                    "limit": limit,
                    "offset": offset,
                    "transactions": redacted_txs,
                },
                tool_name=tool_name,
                max_chars=settings.tool_output_inline_max_chars,
            )
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.tool_called",
                ctx=ctx,
                tool_name=tool_name,
                payload={
                    "core_account_id": core_account_id,
                    "count": len(transactions),
                    "limit": limit,
                    "offset": offset,
                },
            )
        return build_json_tool_result(budgeted, is_error=False)

    async def get_dispute_status(
        *,
        dispute_id: str | None = None,
        core_account_id: str | None = None,
    ) -> CallToolResult:
        tool_name = "get_dispute_status"
        ctx = require_verified_finops_context()
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
            )
        core_pool = core_pool_provider()
        if core_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CORE_POOL_UNAVAILABLE",
                message="Core banking database pool is unavailable.",
                tool_name=tool_name,
            )

        try:
            cipher, _vault = _require_vault_cipher(settings)
        except PrivacyError:
            return build_error_tool_result(
                status_code=503,
                error_code="PRIVACY_VAULT_UNAVAILABLE",
                message="PII vault encryption key is not configured.",
                tool_name=tool_name,
            )

        session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
        async with read_semaphore, core_pool.connection() as core_conn:
            disputes = await core_adapter.get_dispute_status(
                core_conn,
                chatwoot_account_id=ctx.account_id,
                dispute_id=dispute_id,
                core_account_id=core_account_id,
            )

        async with agent_pool.connection() as agent_conn:
            redacted_disputes = await aredact_mcp_payload(
                disputes,
                conn=agent_conn,
                cipher=cipher,
                session_id=session_id,
                ttl_hours=settings.pii_vault_ttl_hours,
            )
            budgeted = enforce_output_budget(
                {
                    "count": len(disputes),
                    "disputes": redacted_disputes,
                },
                tool_name=tool_name,
                max_chars=settings.tool_output_inline_max_chars,
            )
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.tool_called",
                ctx=ctx,
                tool_name=tool_name,
                payload={
                    "dispute_id": dispute_id,
                    "core_account_id": core_account_id,
                    "count": len(disputes),
                },
            )
        return build_json_tool_result(budgeted, is_error=False)

    tools: list[Tool] = [
        _make_strict_tool(
            name="search_policies",
            description=(
                "Search tenant-scoped and clearance-filtered financial dispute policies "
                "using hybrid vector and full-text retrieval (max top_k=5)."
            ),
            arg_model=SearchPoliciesArgs,
            fn=search_policies,
            settings=settings,
        ),
        _make_strict_tool(
            name="get_account_summary",
            description=(
                "Fetch a tenant-scoped core banking account summary by opaque core_account_id "
                "or vaulted PII card_token/account_token with mandatory outbound PII redaction."
            ),
            arg_model=GetAccountSummaryArgs,
            fn=get_account_summary,
            settings=settings,
        ),
        _make_strict_tool(
            name="list_transactions",
            description=(
                "List tenant-scoped core banking transactions for core_account_id in reverse "
                "chronological order with hard pagination cap (limit <= 20) and PII redaction."
            ),
            arg_model=ListTransactionsArgs,
            fn=list_transactions,
            settings=settings,
        ),
        _make_strict_tool(
            name="get_dispute_status",
            description=(
                "Retrieve tenant-scoped dispute records by dispute_id and/or core_account_id "
                "with mandatory outbound PII redaction."
            ),
            arg_model=GetDisputeStatusArgs,
            fn=get_dispute_status,
            settings=settings,
        ),
    ]

    return MCPServer(
        name="finops-mcp-read",
        instructions="Read-only FinOps dispute investigation MCP gateway.",
        tools=tools,
        log_level=None,
    )


def build_write_mcp_server(
    *,
    settings: Settings,
    agent_pool_provider: PoolProvider,
    core_pool_provider: PoolProvider,
    chatwoot_client_provider: ChatwootClientProvider,
    adapter: CoreBankingAdapter | None = None,
) -> MCPServer:
    """Build the strictly serialized write MCP server mounted at ``/internal/mcp/write``."""
    core_adapter = adapter or CoreBankingAdapter()
    write_lock = asyncio.Lock()

    async def _check_pre_write_gates(
        agent_conn: psycopg.AsyncConnection[Any],
        *,
        ctx: FinOpsContext,
        tool_name: str,
    ) -> CallToolResult | None:
        if await is_emergency_stop_active(agent_conn, settings):
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.emergency_stop",
                ctx=ctx,
                tool_name=tool_name,
                payload={"reason": "emergency_stop_active"},
            )
            return build_error_tool_result(
                status_code=503,
                error_code="EMERGENCY_STOP",
                message="Emergency stop is active; write operation blocked.",
                tool_name=tool_name,
                settings=settings,
            )

        if not await verify_active_job_lease(agent_conn, ctx=ctx):
            await record_mcp_audit_event(
                agent_conn,
                event_type="mcp.write_denied",
                ctx=ctx,
                tool_name=tool_name,
                payload={"reason": "fencing_epoch_expired"},
            )
            return build_error_tool_result(
                status_code=403,
                error_code="FENCING_EPOCH_EXPIRED",
                message="Job lease is missing, expired, or fencing_epoch does not match.",
                tool_name=tool_name,
                settings=settings,
            )
        return None

    async def _resolve_proposal_risk_level(
        agent_conn: psycopg.AsyncConnection[Any],
        *,
        proposal_id: uuid.UUID | None,
    ) -> str:
        if proposal_id is None:
            return "L1"
        async with agent_conn.cursor() as cur:
            await cur.execute(
                "SELECT risk_level FROM audit.hitl_proposals WHERE proposal_id = %s",
                (proposal_id,),
            )
            row = await cur.fetchone()
        return str(row[0]) if row is not None else "L2"

    async def issue_dispute_adjustment(
        *,
        idempotency_key: str,
        core_account_id: str,
        expected_ledger_version: int,
        amount_cents: int,
        merchant_name: str,
        proposal_id: uuid.UUID | None = None,
        proposal_hash: str | None = None,
        is_policy_exception: bool = False,
        single_compliance_warning: bool = False,
        consecutive_policy_denials: int = 0,
        split_tx_flag: bool = False,
    ) -> CallToolResult:
        tool_name = "issue_dispute_adjustment"
        ctx = require_verified_finops_context()

        # Precondition checks BEFORE Phase 1 so missing infrastructure never consumes HITL
        # proposals or claims idempotency rows.
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )
        core_pool = core_pool_provider()
        if core_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CORE_POOL_UNAVAILABLE",
                message="Core banking database pool is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )
        try:
            cipher, _vault = _require_vault_cipher(settings)
        except PrivacyError:
            return build_error_tool_result(
                status_code=503,
                error_code="PRIVACY_VAULT_UNAVAILABLE",
                message="PII vault encryption key is not configured.",
                tool_name=tool_name,
                settings=settings,
            )

        request_hash = compute_request_hash(
            tool_name,
            {
                "core_account_id": core_account_id,
                "expected_ledger_version": expected_ledger_version,
                "amount_cents": amount_cents,
                "merchant_name": merchant_name,
                "proposal_id": str(proposal_id) if proposal_id is not None else None,
                "proposal_hash": proposal_hash,
                "is_policy_exception": is_policy_exception,
                "single_compliance_warning": single_compliance_warning,
                "consecutive_policy_denials": consecutive_policy_denials,
                "split_tx_flag": split_tx_flag,
            },
        )
        lock_key = f"finops:mcp-write:{ctx.account_id}:{core_account_id}"

        async with write_lock:
            needs_reconciliation = False
            reconcile_proposal_id: uuid.UUID | None = None
            risk: RiskClassification | None = None
            consumed_proposal: ConsumedProposal | None = None

            # Phase 1: Single PG transaction acquiring cross-process advisory lock, checking
            # pre-write gates, inspecting existing idempotency ledger, verifying HITL, and
            # committing typed 'in_progress' claim before releasing agent_conn.
            try:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await acquire_write_advisory_lock(agent_conn, lock_key=lock_key)

                    gate_error = await _check_pre_write_gates(
                        agent_conn,
                        ctx=ctx,
                        tool_name=tool_name,
                    )
                    if gate_error is not None:
                        return gate_error

                    existing = await lookup_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                    )
                    if existing.found:
                        if (
                            existing.tool_name != tool_name
                            or existing.request_hash is None
                            or not hmac.compare_digest(existing.request_hash, request_hash)
                        ):
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "payload_mismatch",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key was previously used with a different request payload.",
                                tool_name=tool_name,
                                details={"reason": "payload_mismatch"},
                                settings=settings,
                            )
                        if existing.status == "succeeded":
                            replayed_payload = dict(existing.response_json or {})
                            replayed_payload["replayed"] = True
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.idempotency_replayed",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={"idempotency_key": idempotency_key},
                            )
                            return build_json_tool_result(replayed_payload, is_error=False)
                        if existing.status == "failed":
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "status_failed",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key is in non-replayable status 'failed'.",
                                tool_name=tool_name,
                                details={"reason": "status_failed"},
                                settings=settings,
                            )
                        needs_reconciliation = True
                        reconcile_proposal_id = existing.proposal_id
                    else:
                        risk = await classify_adjustment_risk(
                            agent_conn,
                            settings,
                            account_id=ctx.account_id,
                            conversation_id=ctx.conversation_id,
                            core_account_id=core_account_id,
                            amount_cents=amount_cents,
                            is_policy_exception=is_policy_exception,
                            single_compliance_warning=single_compliance_warning,
                            consecutive_policy_denials=consecutive_policy_denials,
                            split_tx_flag=split_tx_flag,
                        )
                        if risk.risk_level in ("L2", "L3"):
                            required_tier: HITLRiskLevel = risk.risk_level
                            try:
                                consumed_proposal = await verify_and_consume_hitl_proposal(
                                    agent_conn,
                                    settings,
                                    ctx=ctx,
                                    proposal_id=proposal_id,
                                    proposal_hash=proposal_hash,
                                    core_account_id=core_account_id,
                                    tool_name=tool_name,
                                    amount_cents=amount_cents,
                                    expected_ledger_version=expected_ledger_version,
                                    required_risk_level=required_tier,
                                    merchant_name=merchant_name,
                                )
                            except (HITLApprovalRequiredError, GovernanceConfigError) as exc:
                                err_details = {
                                    "risk_level": risk.risk_level,
                                    "required_approvals": risk.required_approvals,
                                    "risk_reasons": list(risk.reasons),
                                    **exc.details,
                                }
                                await record_mcp_audit_event(
                                    agent_conn,
                                    event_type="mcp.write_denied",
                                    ctx=ctx,
                                    tool_name=tool_name,
                                    payload={"idempotency_key": idempotency_key, **err_details},
                                )
                                return build_error_tool_result(
                                    status_code=exc.status_code,
                                    error_code=exc.error_code,
                                    message=str(exc),
                                    tool_name=tool_name,
                                    details=err_details,
                                    settings=settings,
                                )

                        await claim_idempotency_entry(
                            agent_conn,
                            account_id=ctx.account_id,
                            idempotency_key=idempotency_key,
                            tool_name=tool_name,
                            request_hash=request_hash,
                            job_id=ctx.job_id,
                            fencing_epoch=ctx.fencing_epoch,
                            proposal_id=(
                                consumed_proposal.proposal_id
                                if consumed_proposal is not None
                                else None
                            ),
                            core_account_id=core_account_id,
                            amount_cents=amount_cents,
                        )
            except IdempotencyConflictError as exc:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={"idempotency_key": idempotency_key, **exc.details},
                    )
                return build_error_tool_result(
                    status_code=exc.status_code,
                    error_code=exc.error_code,
                    message=str(exc),
                    tool_name=tool_name,
                    details=exc.details,
                    settings=settings,
                )

            # Reconciliation path for 'in_progress' rows after a prior ambiguous/Phase 3 crash.
            if needs_reconciliation:
                try:
                    async with core_pool.connection() as core_conn:
                        reconciled_adj = await core_adapter.get_adjustment_by_idempotency_key(
                            core_conn,
                            chatwoot_account_id=ctx.account_id,
                            idempotency_key=idempotency_key,
                        )
                except (psycopg.Error, PoolTimeout) as exc:
                    return _build_ambiguous_503_result(
                        exc=exc,
                        tool_name=tool_name,
                        error_code="CORE_BANKING_UNAVAILABLE",
                        message="Core banking reconciliation failed due to transient database error.",
                        settings=settings,
                    )

                if reconciled_adj is None:
                    async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.write_conflict",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={
                                "idempotency_key": idempotency_key,
                                "reason": "status_in_progress",
                            },
                        )
                    return build_error_tool_result(
                        status_code=409,
                        error_code="IDEMPOTENCY_CONFLICT",
                        message="Idempotency key is in non-replayable status 'in_progress'.",
                        tool_name=tool_name,
                        details={"reason": "status_in_progress"},
                        settings=settings,
                    )

                session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await acquire_write_advisory_lock(agent_conn, lock_key=lock_key)
                    recheck = await lookup_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                    )
                    if recheck.found and recheck.status == "succeeded":
                        replayed_payload = dict(recheck.response_json or {})
                        replayed_payload["replayed"] = True
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.idempotency_replayed",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={"idempotency_key": idempotency_key},
                        )
                        return build_json_tool_result(replayed_payload, is_error=False)

                    resolved_risk = await _resolve_proposal_risk_level(
                        agent_conn,
                        proposal_id=reconcile_proposal_id,
                    )
                    redacted_reconciled = cast(
                        dict[str, Any],
                        await aredact_mcp_payload(
                            reconciled_adj,
                            conn=agent_conn,
                            cipher=cipher,
                            session_id=session_id,
                            ttl_hours=settings.pii_vault_ttl_hours,
                        ),
                    )
                    reconciled_data: dict[str, Any] = {
                        "ok": True,
                        "replayed": False,
                        "reconciled": True,
                        "idempotency_key": idempotency_key,
                        "core_account_id": reconciled_adj.account.core_account_id,
                        "amount_cents": reconciled_adj.transaction.amount_cents,
                        "risk_level": resolved_risk,
                        "proposal_id": (
                            str(reconcile_proposal_id)
                            if reconcile_proposal_id is not None
                            else None
                        ),
                        "account": redacted_reconciled["account"],
                        "transaction": redacted_reconciled["transaction"],
                    }
                    reconciled_budgeted = enforce_output_budget(
                        reconciled_data,
                        tool_name=tool_name,
                        max_chars=settings.tool_output_inline_max_chars,
                    )
                    await finalize_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                        status="succeeded",
                        response_json=reconciled_budgeted,
                    )
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.idempotency_reconciled",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={
                            "idempotency_key": idempotency_key,
                            "core_account_id": reconciled_adj.account.core_account_id,
                            "amount_cents": reconciled_adj.transaction.amount_cents,
                            "risk_level": resolved_risk,
                            "proposal_id": (
                                str(reconcile_proposal_id)
                                if reconcile_proposal_id is not None
                                else None
                            ),
                            "transaction_id": reconciled_adj.transaction.transaction_id,
                            "new_ledger_version": reconciled_adj.account.ledger_version,
                        },
                    )
                return build_json_tool_result(reconciled_budgeted, is_error=False)

            # Phase 2: Execute isolated core banking write without holding an agent_app tx/conn.
            try:
                async with core_pool.connection() as core_conn:
                    adjustment = await core_adapter.apply_dispute_adjustment(
                        core_conn,
                        chatwoot_account_id=ctx.account_id,
                        core_account_id=core_account_id,
                        expected_ledger_version=expected_ledger_version,
                        amount_cents=amount_cents,
                        merchant_name=merchant_name,
                        idempotency_key=idempotency_key,
                    )
            except LedgerConflictError as exc:
                status_code = 404 if exc.reason == "account_not_found" else 409
                err_details = {"reason": exc.reason, "core_account_id": core_account_id}
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await finalize_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                        status="failed",
                        response_json={"error_code": "LEDGER_CONFLICT", "details": err_details},
                    )
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={"idempotency_key": idempotency_key, **err_details},
                    )
                return build_error_tool_result(
                    status_code=status_code,
                    error_code="LEDGER_CONFLICT",
                    message=str(exc),
                    tool_name=tool_name,
                    details=err_details,
                    settings=settings,
                )
            except (psycopg.Error, PoolTimeout) as exc:
                return _build_ambiguous_503_result(
                    exc=exc,
                    tool_name=tool_name,
                    error_code="CORE_BANKING_UNAVAILABLE",
                    message="Core banking write encountered an ambiguous error; retry to reconcile.",
                    settings=settings,
                )

            # Phase 3: Atomic single-transaction redaction, ledger finalization, and audit append.
            resolved_tier = risk.risk_level if risk is not None else "L1"
            session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
            async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                redacted_adj = cast(
                    dict[str, Any],
                    await aredact_mcp_payload(
                        adjustment,
                        conn=agent_conn,
                        cipher=cipher,
                        session_id=session_id,
                        ttl_hours=settings.pii_vault_ttl_hours,
                    ),
                )
                response_data: dict[str, Any] = {
                    "ok": True,
                    "replayed": False,
                    "idempotency_key": idempotency_key,
                    "core_account_id": core_account_id,
                    "amount_cents": amount_cents,
                    "risk_level": resolved_tier,
                    "proposal_id": (
                        str(consumed_proposal.proposal_id)
                        if consumed_proposal is not None
                        else None
                    ),
                    "account": redacted_adj["account"],
                    "transaction": redacted_adj["transaction"],
                }
                budgeted = enforce_output_budget(
                    response_data,
                    tool_name=tool_name,
                    max_chars=settings.tool_output_inline_max_chars,
                )
                await finalize_idempotency_entry(
                    agent_conn,
                    account_id=ctx.account_id,
                    idempotency_key=idempotency_key,
                    status="succeeded",
                    response_json=budgeted,
                )
                await record_mcp_audit_event(
                    agent_conn,
                    event_type="mcp.tool_called",
                    ctx=ctx,
                    tool_name=tool_name,
                    payload={
                        "idempotency_key": idempotency_key,
                        "core_account_id": core_account_id,
                        "amount_cents": amount_cents,
                        "risk_level": resolved_tier,
                        "proposal_id": (
                            str(consumed_proposal.proposal_id)
                            if consumed_proposal is not None
                            else None
                        ),
                        "transaction_id": adjustment.transaction.transaction_id,
                        "new_ledger_version": adjustment.account.ledger_version,
                    },
                )
        return build_json_tool_result(budgeted, is_error=False)

    async def update_account_status(
        *,
        idempotency_key: str,
        core_account_id: str,
        expected_ledger_version: int,
        current_status: AccountStatus,
        target_status: AccountStatus,
        proposal_id: uuid.UUID | None = None,
        proposal_hash: str | None = None,
    ) -> CallToolResult:
        tool_name = "update_account_status"
        ctx = require_verified_finops_context()

        # Precondition checks BEFORE Phase 1.
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )
        core_pool = core_pool_provider()
        if core_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CORE_POOL_UNAVAILABLE",
                message="Core banking database pool is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )
        try:
            cipher, _vault = _require_vault_cipher(settings)
        except PrivacyError:
            return build_error_tool_result(
                status_code=503,
                error_code="PRIVACY_VAULT_UNAVAILABLE",
                message="PII vault encryption key is not configured.",
                tool_name=tool_name,
                settings=settings,
            )

        request_hash = compute_request_hash(
            tool_name,
            {
                "core_account_id": core_account_id,
                "expected_ledger_version": expected_ledger_version,
                "current_status": current_status,
                "target_status": target_status,
                "proposal_id": str(proposal_id) if proposal_id is not None else None,
                "proposal_hash": proposal_hash,
            },
        )
        lock_key = f"finops:mcp-write:{ctx.account_id}:{core_account_id}"

        # Deterministic L2/L3 status transition HITL policy (zero status changes at L1).
        status_reasons: list[str] = []
        if current_status == "frozen":
            status_reasons.append("frozen_account_override")
        if target_status == "closed":
            status_reasons.append("irreversible_account_closure")
        if status_reasons:
            required_status_tier: HITLRiskLevel = "L3"
            required_status_approvals = 2
        else:
            required_status_tier = "L2"
            required_status_approvals = 1
            status_reasons.append("account_freeze_hitl")

        async with write_lock:
            needs_reconciliation = False
            consumed_proposal: ConsumedProposal | None = None

            # Phase 1: Single PG transaction acquiring advisory lock, checking gates,
            # validating state transition, checking ledger, consuming HITL, and claiming ledger.
            try:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await acquire_write_advisory_lock(agent_conn, lock_key=lock_key)

                    gate_error = await _check_pre_write_gates(
                        agent_conn,
                        ctx=ctx,
                        tool_name=tool_name,
                    )
                    if gate_error is not None:
                        return gate_error

                    try:
                        validate_account_status_transition(current_status, target_status)
                    except InvalidStateTransitionError as exc:
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.write_denied",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={
                                "reason": "invalid_state_transition",
                                "current_status": current_status,
                                "target_status": target_status,
                            },
                        )
                        return build_error_tool_result(
                            status_code=422,
                            error_code="INVALID_STATE_TRANSITION",
                            message=str(exc),
                            tool_name=tool_name,
                            details={
                                "current_status": current_status,
                                "target_status": target_status,
                            },
                            settings=settings,
                        )

                    existing = await lookup_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                    )
                    if existing.found:
                        if (
                            existing.tool_name != tool_name
                            or existing.request_hash is None
                            or not hmac.compare_digest(existing.request_hash, request_hash)
                        ):
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "payload_mismatch",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key was previously used with a different request payload.",
                                tool_name=tool_name,
                                details={"reason": "payload_mismatch"},
                                settings=settings,
                            )
                        if existing.status == "succeeded":
                            replayed_payload = dict(existing.response_json or {})
                            replayed_payload["replayed"] = True
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.idempotency_replayed",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={"idempotency_key": idempotency_key},
                            )
                            return build_json_tool_result(replayed_payload, is_error=False)
                        if existing.status == "failed":
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "status_failed",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key is in non-replayable status 'failed'.",
                                tool_name=tool_name,
                                details={"reason": "status_failed"},
                                settings=settings,
                            )
                        needs_reconciliation = True
                    else:
                        try:
                            consumed_proposal = await verify_and_consume_hitl_proposal(
                                agent_conn,
                                settings,
                                ctx=ctx,
                                proposal_id=proposal_id,
                                proposal_hash=proposal_hash,
                                core_account_id=core_account_id,
                                tool_name=tool_name,
                                amount_cents=0,
                                expected_ledger_version=expected_ledger_version,
                                required_risk_level=required_status_tier,
                                current_status=current_status,
                                target_status=target_status,
                            )
                        except (HITLApprovalRequiredError, GovernanceConfigError) as exc:
                            err_details = {
                                "risk_level": required_status_tier,
                                "required_approvals": required_status_approvals,
                                "risk_reasons": status_reasons,
                                **exc.details,
                            }
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_denied",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={"idempotency_key": idempotency_key, **err_details},
                            )
                            return build_error_tool_result(
                                status_code=exc.status_code,
                                error_code=exc.error_code,
                                message=str(exc),
                                tool_name=tool_name,
                                details=err_details,
                                settings=settings,
                            )

                        await claim_idempotency_entry(
                            agent_conn,
                            account_id=ctx.account_id,
                            idempotency_key=idempotency_key,
                            tool_name=tool_name,
                            request_hash=request_hash,
                            job_id=ctx.job_id,
                            fencing_epoch=ctx.fencing_epoch,
                            proposal_id=consumed_proposal.proposal_id,
                            core_account_id=core_account_id,
                            amount_cents=0,
                        )
            except IdempotencyConflictError as exc:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={"idempotency_key": idempotency_key, **exc.details},
                    )
                return build_error_tool_result(
                    status_code=exc.status_code,
                    error_code=exc.error_code,
                    message=str(exc),
                    tool_name=tool_name,
                    details=exc.details,
                    settings=settings,
                )

            if needs_reconciliation:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={
                            "idempotency_key": idempotency_key,
                            "reason": "status_in_progress",
                        },
                    )
                return build_error_tool_result(
                    status_code=409,
                    error_code="IDEMPOTENCY_CONFLICT",
                    message="Idempotency key is in non-replayable status 'in_progress'.",
                    tool_name=tool_name,
                    details={"reason": "status_in_progress"},
                    settings=settings,
                )

            # Phase 2: Execute isolated core banking status update without holding agent_conn.
            try:
                async with core_pool.connection() as core_conn:
                    updated_account = await core_adapter.update_account_status(
                        core_conn,
                        chatwoot_account_id=ctx.account_id,
                        core_account_id=core_account_id,
                        expected_ledger_version=expected_ledger_version,
                        current_status=current_status,
                        target_status=target_status,
                    )
            except LedgerConflictError as exc:
                status_code = 404 if exc.reason == "account_not_found" else 409
                err_details = {"reason": exc.reason, "core_account_id": core_account_id}
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await finalize_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                        status="failed",
                        response_json={"error_code": "LEDGER_CONFLICT", "details": err_details},
                    )
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={"idempotency_key": idempotency_key, **err_details},
                    )
                return build_error_tool_result(
                    status_code=status_code,
                    error_code="LEDGER_CONFLICT",
                    message=str(exc),
                    tool_name=tool_name,
                    details=err_details,
                    settings=settings,
                )
            except (psycopg.Error, PoolTimeout) as exc:
                return _build_ambiguous_503_result(
                    exc=exc,
                    tool_name=tool_name,
                    error_code="CORE_BANKING_UNAVAILABLE",
                    message="Core banking status update encountered an ambiguous error.",
                    settings=settings,
                )

            # Phase 3: Atomic single-transaction redaction, finalization, and audit append.
            session_id = build_vault_session_id(ctx.account_id, ctx.conversation_id)
            async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                redacted_account = await aredact_mcp_payload(
                    updated_account,
                    conn=agent_conn,
                    cipher=cipher,
                    session_id=session_id,
                    ttl_hours=settings.pii_vault_ttl_hours,
                )
                response_data: dict[str, Any] = {
                    "ok": True,
                    "replayed": False,
                    "idempotency_key": idempotency_key,
                    "core_account_id": core_account_id,
                    "risk_level": required_status_tier,
                    "proposal_id": (
                        str(consumed_proposal.proposal_id)
                        if consumed_proposal is not None
                        else None
                    ),
                    "account": redacted_account,
                }
                budgeted = enforce_output_budget(
                    response_data,
                    tool_name=tool_name,
                    max_chars=settings.tool_output_inline_max_chars,
                )
                await finalize_idempotency_entry(
                    agent_conn,
                    account_id=ctx.account_id,
                    idempotency_key=idempotency_key,
                    status="succeeded",
                    response_json=budgeted,
                )
                await record_mcp_audit_event(
                    agent_conn,
                    event_type="mcp.tool_called",
                    ctx=ctx,
                    tool_name=tool_name,
                    payload={
                        "idempotency_key": idempotency_key,
                        "core_account_id": core_account_id,
                        "previous_status": current_status,
                        "new_status": target_status,
                        "risk_level": required_status_tier,
                        "proposal_id": (
                            str(consumed_proposal.proposal_id)
                            if consumed_proposal is not None
                            else None
                        ),
                        "new_ledger_version": updated_account.ledger_version,
                    },
                )
        return build_json_tool_result(budgeted, is_error=False)

    async def post_private_note(
        *,
        idempotency_key: str,
        content: str,
    ) -> CallToolResult:
        tool_name = "post_private_note"
        ctx = require_verified_finops_context()

        source_id = f"finops:{ctx.account_id}:{ctx.conversation_id}:{idempotency_key}"
        if len(source_id) > 256:
            return build_error_tool_result(
                status_code=422,
                error_code="VALIDATION_ERROR",
                message="Derived Chatwoot source_id exceeds maximum length of 256 characters.",
                tool_name=tool_name,
                settings=settings,
            )

        # Precondition checks BEFORE Phase 1.
        agent_pool = agent_pool_provider()
        if agent_pool is None:
            return build_error_tool_result(
                status_code=503,
                error_code="AGENT_POOL_UNAVAILABLE",
                message="Agent database pool is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )
        chatwoot_client = chatwoot_client_provider()
        if chatwoot_client is None:
            return build_error_tool_result(
                status_code=503,
                error_code="CHATWOOT_UNAVAILABLE",
                message="Chatwoot private note client is unavailable.",
                tool_name=tool_name,
                settings=settings,
            )

        request_hash = compute_request_hash(
            tool_name,
            {
                "account_id": ctx.account_id,
                "conversation_id": ctx.conversation_id,
                "source_id": source_id,
                "content": content,
            },
        )
        lock_key = f"finops:mcp-write:{ctx.account_id}:conv:{ctx.conversation_id}"

        async with write_lock:
            needs_reconciliation = False

            # Phase 1: Single PG transaction acquiring advisory lock, checking gates,
            # checking existing ledger, and claiming 'in_progress' before releasing agent_conn.
            try:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await acquire_write_advisory_lock(agent_conn, lock_key=lock_key)

                    gate_error = await _check_pre_write_gates(
                        agent_conn,
                        ctx=ctx,
                        tool_name=tool_name,
                    )
                    if gate_error is not None:
                        return gate_error

                    existing = await lookup_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                    )
                    if existing.found:
                        if (
                            existing.tool_name != tool_name
                            or existing.request_hash is None
                            or not hmac.compare_digest(existing.request_hash, request_hash)
                        ):
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "payload_mismatch",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key was previously used with a different request payload.",
                                tool_name=tool_name,
                                details={"reason": "payload_mismatch"},
                                settings=settings,
                            )
                        if existing.status == "succeeded":
                            replayed_payload = dict(existing.response_json or {})
                            replayed_payload["replayed"] = True
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.idempotency_replayed",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "source_id": source_id,
                                },
                            )
                            return build_json_tool_result(replayed_payload, is_error=False)
                        if existing.status == "failed":
                            await record_mcp_audit_event(
                                agent_conn,
                                event_type="mcp.write_conflict",
                                ctx=ctx,
                                tool_name=tool_name,
                                payload={
                                    "idempotency_key": idempotency_key,
                                    "reason": "status_failed",
                                },
                            )
                            return build_error_tool_result(
                                status_code=409,
                                error_code="IDEMPOTENCY_CONFLICT",
                                message="Idempotency key is in non-replayable status 'failed'.",
                                tool_name=tool_name,
                                details={"reason": "status_failed"},
                                settings=settings,
                            )
                        needs_reconciliation = True
                    else:
                        await claim_idempotency_entry(
                            agent_conn,
                            account_id=ctx.account_id,
                            idempotency_key=idempotency_key,
                            tool_name=tool_name,
                            request_hash=request_hash,
                            job_id=ctx.job_id,
                            fencing_epoch=ctx.fencing_epoch,
                        )
            except IdempotencyConflictError as exc:
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.write_conflict",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={"idempotency_key": idempotency_key, **exc.details},
                    )
                return build_error_tool_result(
                    status_code=exc.status_code,
                    error_code=exc.error_code,
                    message=str(exc),
                    tool_name=tool_name,
                    details=exc.details,
                    settings=settings,
                )

            # Reconciliation path for 'in_progress' rows via Chatwoot GET .../messages lookup.
            if needs_reconciliation:
                try:
                    reconciled_note = await chatwoot_client.find_private_note_by_source_id(
                        ctx.account_id,
                        ctx.conversation_id,
                        source_id,
                    )
                except ChatwootWritebackError as exc:
                    return _build_ambiguous_503_result(
                        exc=exc,
                        tool_name=tool_name,
                        error_code="CHATWOOT_UNAVAILABLE",
                        message=str(exc),
                        settings=settings,
                    )

                if reconciled_note is None:
                    async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.write_conflict",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={
                                "idempotency_key": idempotency_key,
                                "source_id": source_id,
                                "reason": "status_in_progress",
                            },
                        )
                    return build_error_tool_result(
                        status_code=409,
                        error_code="IDEMPOTENCY_CONFLICT",
                        message="Idempotency key is in non-replayable status 'in_progress'.",
                        tool_name=tool_name,
                        details={"reason": "status_in_progress"},
                        settings=settings,
                    )

                reconciled_note_data: dict[str, Any] = {
                    "ok": True,
                    "replayed": False,
                    "reconciled": True,
                    "idempotency_key": idempotency_key,
                    **reconciled_note.model_dump(mode="json"),
                }
                reconciled_note_budgeted = enforce_output_budget(
                    reconciled_note_data,
                    tool_name=tool_name,
                    max_chars=settings.tool_output_inline_max_chars,
                )
                async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                    await acquire_write_advisory_lock(agent_conn, lock_key=lock_key)
                    recheck = await lookup_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                    )
                    if recheck.found and recheck.status == "succeeded":
                        replayed_payload = dict(recheck.response_json or {})
                        replayed_payload["replayed"] = True
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.idempotency_replayed",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={"idempotency_key": idempotency_key, "source_id": source_id},
                        )
                        return build_json_tool_result(replayed_payload, is_error=False)

                    await finalize_idempotency_entry(
                        agent_conn,
                        account_id=ctx.account_id,
                        idempotency_key=idempotency_key,
                        status="succeeded",
                        response_json=reconciled_note_budgeted,
                    )
                    await record_mcp_audit_event(
                        agent_conn,
                        event_type="mcp.idempotency_reconciled",
                        ctx=ctx,
                        tool_name=tool_name,
                        payload={
                            "idempotency_key": idempotency_key,
                            "source_id": source_id,
                            "message_id": reconciled_note.message_id,
                            "private": True,
                        },
                    )
                return build_json_tool_result(reconciled_note_budgeted, is_error=False)

            # Phase 2: Issue Chatwoot private note HTTP request without holding an agent_app conn.
            try:
                note_result = await chatwoot_client.post_private_note(
                    account_id=ctx.account_id,
                    conversation_id=ctx.conversation_id,
                    content=content,
                    source_id=source_id,
                )
            except ChatwootWritebackError as exc:
                if exc.definite_failure:
                    async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                        await finalize_idempotency_entry(
                            agent_conn,
                            account_id=ctx.account_id,
                            idempotency_key=idempotency_key,
                            status="failed",
                            response_json={"error_code": "CHATWOOT_UNAVAILABLE"},
                        )
                        await record_mcp_audit_event(
                            agent_conn,
                            event_type="mcp.write_denied",
                            ctx=ctx,
                            tool_name=tool_name,
                            payload={
                                "idempotency_key": idempotency_key,
                                "reason": "chatwoot_failed",
                            },
                        )
                    return build_error_tool_result(
                        status_code=503,
                        error_code="CHATWOOT_UNAVAILABLE",
                        message=str(exc),
                        tool_name=tool_name,
                        settings=settings,
                    )
                # Ambiguous timeout/transport error: keep 'in_progress' for source_id reconciliation.
                return _build_ambiguous_503_result(
                    exc=exc,
                    tool_name=tool_name,
                    error_code="CHATWOOT_UNAVAILABLE",
                    message=str(exc),
                    settings=settings,
                )

            # Phase 3: Atomic single-transaction finalization and audit event on agent_app.
            response_data: dict[str, Any] = {
                "ok": True,
                "replayed": False,
                "idempotency_key": idempotency_key,
                **note_result.model_dump(mode="json"),
            }
            budgeted = enforce_output_budget(
                response_data,
                tool_name=tool_name,
                max_chars=settings.tool_output_inline_max_chars,
            )
            async with agent_pool.connection() as agent_conn, agent_conn.transaction():
                await finalize_idempotency_entry(
                    agent_conn,
                    account_id=ctx.account_id,
                    idempotency_key=idempotency_key,
                    status="succeeded",
                    response_json=budgeted,
                )
                await record_mcp_audit_event(
                    agent_conn,
                    event_type="mcp.tool_called",
                    ctx=ctx,
                    tool_name=tool_name,
                    payload={
                        "idempotency_key": idempotency_key,
                        "source_id": source_id,
                        "message_id": note_result.message_id,
                        "private": True,
                    },
                )
        return build_json_tool_result(budgeted, is_error=False)

    tools: list[Tool] = [
        _make_strict_tool(
            name="issue_dispute_adjustment",
            description=(
                "Apply an atomic optimistic-locked dispute adjustment to an active core banking "
                "account under 5-gate governance (emergency stop, fencing lease, idempotency, "
                "deterministic L1-L3 HITL enforcement, and audit logging)."
            ),
            arg_model=IssueDisputeAdjustmentArgs,
            fn=issue_dispute_adjustment,
            settings=settings,
        ),
        _make_strict_tool(
            name="update_account_status",
            description=(
                "Transition a core banking account status with state-machine, zero-balance "
                "closure, and optimistic-lock guards; active-to-frozen requires L2 HITL and "
                "frozen-exit or account closure mandates L3 dual-control HITL approval."
            ),
            arg_model=UpdateAccountStatusArgs,
            fn=update_account_status,
            settings=settings,
        ),
        _make_strict_tool(
            name="post_private_note",
            description=(
                "Post a PII-scrubbed private internal note to the verified Chatwoot conversation "
                "with deterministic source_id reconciliation and idempotency ledger protection."
            ),
            arg_model=PostPrivateNoteArgs,
            fn=post_private_note,
            settings=settings,
        ),
    ]

    return MCPServer(
        name="finops-mcp-write",
        instructions="Strictly serialized, HITL-governed FinOps write MCP gateway.",
        tools=tools,
        log_level=None,
    )


async def compute_mcp_manifest_snapshot(
    read_server: MCPServer,
    write_server: MCPServer,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """Build the canonical ``{read, write}`` tool manifest and its SHA-256 hex digest."""
    read_tools = await read_server.list_tools()
    write_tools = await write_server.list_tools()

    def _serialize(items: list[Any]) -> list[dict[str, Any]]:
        serialized: list[dict[str, Any]] = []
        for tool in sorted(items, key=lambda item: str(item.name)):
            dumped = tool.model_dump(by_alias=True, exclude_none=True)
            serialized.append(
                {
                    "name": dumped["name"],
                    "description": dumped.get("description", ""),
                    "inputSchema": dumped["inputSchema"],
                }
            )
        return serialized

    manifest: dict[str, list[dict[str, Any]]] = {
        "read": _serialize(read_tools),
        "write": _serialize(write_tools),
    }
    canonical = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return manifest, digest
