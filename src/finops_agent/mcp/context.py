"""Verified ``X-FinOps-Context`` HMAC header parsing, signing, and ASGI security middleware.

Implements ADR-0002 Amendments (2026-12-25):
- Strict Pydantic v2 ``FinOpsContext`` (``extra="forbid"``, pre-coercion ``bool`` guards,
  PostgreSQL ``BIGINT`` bounds).
- Canonical UTF-8 JSON encoded as URL-safe Base64 in ``X-FinOps-Context`` paired with a
  lowercase hex HMAC-SHA256 signature in ``X-FinOps-Context-Signature``.
- Constant-time HMAC validation with ``abs(now - ts) <= 30s`` replay window and fail-closed
  behavior when ``MCP_CONTEXT_HMAC_SECRET`` is unset or placeholder.
- Pure ASGI ``MCPInternalSecurityMiddleware`` rejecting forwarded proxy headers
  (``X-Forwarded-For``, ``Forwarded``, ``X-Real-IP``, ``X-Forwarded-Host``,
  ``X-Forwarded-Proto``) with HTTP ``403`` and binding the verified context into
  a request-scoped ``ContextVar``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar, Token
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic.types import SecretStr
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from finops_agent.config import Settings

PG_BIGINT_MAX = 2**63 - 1
DEFAULT_MAX_SKEW_SECONDS = 30
CONTEXT_HEADER_NAME = "X-FinOps-Context"
CONTEXT_SIGNATURE_HEADER_NAME = "X-FinOps-Context-Signature"

_CONTEXT_HEADER_BYTES = b"x-finops-context"
_CONTEXT_SIGNATURE_HEADER_BYTES = b"x-finops-context-signature"
_FORBIDDEN_PROXY_HEADERS = frozenset(
    {
        b"x-forwarded-for",
        b"forwarded",
        b"x-real-ip",
        b"x-forwarded-host",
        b"x-forwarded-proto",
    }
)
_PLACEHOLDER_SECRETS = frozenset({"changeme", "placeholder"})
_LOWERCASE_HEX_64_RE = re.compile(r"^[0-9a-f]{64}$")
_OPERATOR_ID_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")

OperatorRole = Literal["agent_worker", "l2_operator", "l3_supervisor", "system_admin"]
ClockFn = Callable[[], float]

_FINOPS_CONTEXT_VAR: ContextVar[FinOpsContext | None] = ContextVar(
    "finops_verified_context",
    default=None,
)


class MCPContextError(RuntimeError):
    """Base authentication/authorization error raised for ``X-FinOps-Context`` validation."""

    def __init__(self, message: str, *, status_code: int, error_code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class MCPContextMissingError(MCPContextError):
    """Raised when required ``X-FinOps-Context`` authentication headers are absent."""

    def __init__(self, message: str, *, error_code: str = "MISSING_FINOPS_CONTEXT") -> None:
        super().__init__(message, status_code=401, error_code=error_code)


class MCPContextInvalidError(MCPContextError):
    """Raised when ``X-FinOps-Context`` is tampered, expired, malformed, or unconfigured."""

    def __init__(self, message: str, *, error_code: str = "INVALID_FINOPS_CONTEXT") -> None:
        super().__init__(message, status_code=403, error_code=error_code)


def resolve_hmac_secret(secret: SecretStr | str | None) -> str | None:
    """Return a usable secret string or ``None`` when unset, blank, or placeholder."""
    if secret is None:
        return None
    raw = secret.get_secret_value() if isinstance(secret, SecretStr) else secret
    stripped = raw.strip()
    if not stripped:
        return None
    lowered = stripped.lower()
    if lowered.startswith("replace_with_") or lowered in _PLACEHOLDER_SECRETS:
        return None
    return stripped


def _reject_bool_int(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for integer fields.")
    return value


class FinOpsContext(BaseModel):
    """Strict verified caller identity injected exclusively from ``X-FinOps-Context``."""

    model_config = ConfigDict(extra="forbid")

    account_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    conversation_id: int = Field(ge=0, le=PG_BIGINT_MAX)
    thread_id: str = Field(min_length=1, max_length=256)
    job_id: uuid.UUID
    fencing_epoch: int = Field(ge=0, le=PG_BIGINT_MAX)
    operator_role: OperatorRole
    operator_id: str | None = None
    clearance_level: int = Field(ge=0, le=32767)
    ts: int = Field(ge=0, le=PG_BIGINT_MAX)

    @field_validator(
        "account_id",
        "conversation_id",
        "fencing_epoch",
        "clearance_level",
        "ts",
        mode="before",
    )
    @classmethod
    def _guard_bool_ints(cls, value: Any) -> Any:
        return _reject_bool_int(value)

    @field_validator("thread_id")
    @classmethod
    def _require_non_blank_thread_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("thread_id must not be blank.")
        return stripped

    @field_validator("operator_id")
    @classmethod
    def _validate_and_normalize_operator_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if _OPERATOR_ID_RE.fullmatch(cleaned) is None:
            raise ValueError("operator_id must match ^[A-Za-z0-9._:@-]{1,128}$.")
        return cleaned

    @model_validator(mode="after")
    def _validate_thread_id_binding(self) -> FinOpsContext:
        expected = f"conv:{self.account_id}:{self.conversation_id}"
        if self.thread_id != expected:
            raise ValueError(
                f"thread_id must match canonical tenant/conversation binding ({expected!r})."
            )
        return self

    def canonical_json_bytes(self) -> bytes:
        """Serialize context into canonical UTF-8 JSON bytes for signing."""
        payload = self.model_dump(mode="json")
        if self.operator_id is None:
            payload.pop("operator_id", None)
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return serialized.encode("utf-8")


def sign_finops_context(
    ctx: FinOpsContext,
    secret: SecretStr | str | None,
) -> tuple[str, str]:
    """Encode and HMAC-SHA256 sign a ``FinOpsContext`` into ``(header_value, signature)``."""
    resolved_secret = resolve_hmac_secret(secret)
    if resolved_secret is None:
        raise MCPContextInvalidError(
            "MCP_CONTEXT_HMAC_SECRET is unset or configured with a placeholder value.",
            error_code="CONTEXT_SECRET_UNCONFIGURED",
        )
    raw_header = base64.urlsafe_b64encode(ctx.canonical_json_bytes()).decode("ascii")
    signature = hmac.new(
        resolved_secret.encode("utf-8"),
        raw_header.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return raw_header, signature


def build_finops_context_headers(
    ctx: FinOpsContext,
    secret: SecretStr | str | None,
) -> dict[str, str]:
    """Return HTTP headers containing signed ``X-FinOps-Context`` and signature."""
    raw_header, signature = sign_finops_context(ctx, secret)
    return {
        CONTEXT_HEADER_NAME: raw_header,
        CONTEXT_SIGNATURE_HEADER_NAME: signature,
    }


def verify_finops_context(
    raw_header: str | None,
    signature: str | None,
    secret: SecretStr | str | None,
    *,
    now: float | None = None,
    max_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS,
) -> FinOpsContext:
    """Verify ``X-FinOps-Context`` HMAC signature, schema bounds, and replay skew."""
    if max_skew_seconds < 0:
        raise ValueError("max_skew_seconds must be >= 0.")

    resolved_secret = resolve_hmac_secret(secret)
    if resolved_secret is None:
        raise MCPContextInvalidError(
            "MCP_CONTEXT_HMAC_SECRET is unset or configured with a placeholder value.",
            error_code="CONTEXT_SECRET_UNCONFIGURED",
        )

    if raw_header is None or not raw_header.strip() or signature is None or not signature.strip():
        raise MCPContextMissingError(
            "Missing required X-FinOps-Context or X-FinOps-Context-Signature header."
        )

    cleaned_header = raw_header.strip()
    cleaned_signature = signature.strip()
    if _LOWERCASE_HEX_64_RE.match(cleaned_signature) is None:
        raise MCPContextInvalidError(
            "Malformed X-FinOps-Context-Signature header.",
            error_code="INVALID_CONTEXT_SIGNATURE",
        )

    try:
        header_bytes = cleaned_header.encode("ascii")
    except UnicodeEncodeError as exc:
        raise MCPContextInvalidError(
            "X-FinOps-Context header must be ASCII URL-safe base64.",
            error_code="MALFORMED_FINOPS_CONTEXT",
        ) from exc

    expected_signature = hmac.new(
        resolved_secret.encode("utf-8"),
        header_bytes,
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(cleaned_signature, expected_signature):
        raise MCPContextInvalidError(
            "Invalid X-FinOps-Context HMAC signature.",
            error_code="INVALID_CONTEXT_SIGNATURE",
        )

    try:
        decoded_bytes = base64.urlsafe_b64decode(header_bytes)
        parsed = json.loads(decoded_bytes.decode("utf-8"))
    except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
        raise MCPContextInvalidError(
            "Failed to decode X-FinOps-Context payload.",
            error_code="MALFORMED_FINOPS_CONTEXT",
        ) from exc

    if not isinstance(parsed, dict):
        raise MCPContextInvalidError(
            "X-FinOps-Context payload must be a JSON object.",
            error_code="MALFORMED_FINOPS_CONTEXT",
        )

    try:
        ctx = FinOpsContext.model_validate(parsed)
    except ValidationError as exc:
        raise MCPContextInvalidError(
            "X-FinOps-Context failed schema validation.",
            error_code="MALFORMED_FINOPS_CONTEXT",
        ) from exc

    current_time = time.time() if now is None else float(now)
    if abs(current_time - ctx.ts) > max_skew_seconds:
        raise MCPContextInvalidError(
            "X-FinOps-Context timestamp exceeds maximum allowed clock skew.",
            error_code="CONTEXT_TIMESTAMP_EXPIRED",
        )

    return ctx


def get_verified_finops_context() -> FinOpsContext | None:
    """Return the verified ``FinOpsContext`` bound to the current request, if any."""
    return _FINOPS_CONTEXT_VAR.get()


def require_verified_finops_context() -> FinOpsContext:
    """Return the active verified ``FinOpsContext`` or raise ``MCPContextMissingError``."""
    ctx = _FINOPS_CONTEXT_VAR.get()
    if ctx is None:
        raise MCPContextMissingError("No verified FinOpsContext is bound to this request.")
    return ctx


def bind_finops_context(ctx: FinOpsContext) -> Token[FinOpsContext | None]:
    """Bind a verified ``FinOpsContext`` into the current async execution context."""
    return _FINOPS_CONTEXT_VAR.set(ctx)


def reset_finops_context(token: Token[FinOpsContext | None]) -> None:
    """Reset the request-scoped ``FinOpsContext`` ``ContextVar``."""
    _FINOPS_CONTEXT_VAR.reset(token)


class MCPInternalSecurityMiddleware:
    """Pure ASGI middleware guarding internal MCP endpoints against proxy ingress and spoofing."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        settings: Settings,
        clock: ClockFn | None = None,
        max_skew_seconds: int = DEFAULT_MAX_SKEW_SECONDS,
    ) -> None:
        self._app = app
        self._settings = settings
        self._clock = clock
        self._max_skew_seconds = max_skew_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers", ()))
        context_values: list[bytes] = []
        signature_values: list[bytes] = []

        for raw_name, raw_value in raw_headers:
            lowered_name = raw_name.lower()
            if lowered_name in _FORBIDDEN_PROXY_HEADERS:
                response = JSONResponse(
                    status_code=403,
                    content={
                        "error_code": "PROXY_HEADER_FORBIDDEN",
                        "detail": "Forwarded proxy headers are forbidden on internal MCP routes.",
                    },
                )
                await response(scope, receive, send)
                return
            if lowered_name == _CONTEXT_HEADER_BYTES:
                context_values.append(raw_value)
            elif lowered_name == _CONTEXT_SIGNATURE_HEADER_BYTES:
                signature_values.append(raw_value)

        if len(context_values) > 1 or len(signature_values) > 1:
            response = JSONResponse(
                status_code=403,
                content={
                    "error_code": "DUPLICATE_CONTEXT_HEADERS",
                    "detail": "Duplicate X-FinOps-Context authentication headers are forbidden.",
                },
            )
            await response(scope, receive, send)
            return

        raw_header_str: str | None = None
        signature_str: str | None = None
        try:
            if context_values:
                raw_header_str = context_values[0].decode("latin-1")
            if signature_values:
                signature_str = signature_values[0].decode("latin-1")
            ctx = verify_finops_context(
                raw_header_str,
                signature_str,
                self._settings.mcp_context_hmac_secret,
                now=self._clock() if self._clock is not None else None,
                max_skew_seconds=self._max_skew_seconds,
            )
        except MCPContextError as exc:
            response = JSONResponse(
                status_code=exc.status_code,
                content={
                    "error_code": exc.error_code,
                    "detail": str(exc),
                },
            )
            await response(scope, receive, send)
            return

        token = bind_finops_context(ctx)
        try:
            await self._app(scope, receive, send)
        finally:
            reset_finops_context(token)
