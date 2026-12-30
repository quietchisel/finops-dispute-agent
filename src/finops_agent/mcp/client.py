"""Official Streamable HTTP MCP client adapters with per-call HMAC signing.

Implements ADR-0002 / ADR-0004 client boundary:
- ``MCPReadClient`` satisfies ``ReadToolExecutor`` against ``/internal/mcp/read``.
- ``MCPWriteClient`` satisfies ``WriteToolExecutor`` against ``/internal/mcp/write``.
- Fresh ``FinOpsContext`` timestamp and HMAC-SHA256 signature headers are generated
  on every single tool invocation and every outgoing HTTP request (never cached).
- Explicit ``httpx2.Timeout`` and structured error dict mapping for HTTP
  ``401``/``403``/``409``/``422``/``503`` responses, MCP tool errors, and transport failures.
- Supports injected ``httpx.AsyncClient`` (e.g. ``httpx.ASGITransport`` against
  ``create_app()``) or ``httpx2.AsyncClient`` without mutating or closing the caller's client.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, cast

import httpx
import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent
from pydantic import SecretStr

from finops_agent.mcp.context import (
    FinOpsContext,
    MCPContextError,
    MCPContextMissingError,
    build_finops_context_headers,
)
from finops_agent.mcp.redaction import format_empty_tool_output

logger = logging.getLogger(__name__)

READ_MCP_PATH = "/internal/mcp/read"
WRITE_MCP_PATH = "/internal/mcp/write"

ClockFn = Callable[[], float]
ContextProvider = Callable[[], FinOpsContext]
InjectedHTTPClient = httpx.AsyncClient | httpx2.AsyncClient

_ACTIVE_CLIENT_CONTEXT_VAR: ContextVar[FinOpsContext | None] = ContextVar(
    "finops_mcp_client_context",
    default=None,
)


def bind_mcp_client_context(ctx: FinOpsContext) -> Token[FinOpsContext | None]:
    """Bind a task-scoped ``FinOpsContext`` for shared MCP client instances."""
    return _ACTIVE_CLIENT_CONTEXT_VAR.set(ctx)


def reset_mcp_client_context(token: Token[FinOpsContext | None]) -> None:
    """Restore the previous task-scoped ``FinOpsContext``."""
    _ACTIVE_CLIENT_CONTEXT_VAR.reset(token)


def get_mcp_client_context() -> FinOpsContext | None:
    """Return the currently bound task-scoped ``FinOpsContext``, if any."""
    return _ACTIVE_CLIENT_CONTEXT_VAR.get()


def _validate_timeout_seconds(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds):
        raise ValueError("timeout_seconds must be a finite positive number.")
    value = float(timeout_seconds)
    if value <= 0.0:
        raise ValueError("timeout_seconds must be positive.")
    return value


def _build_httpx2_timeout(timeout_seconds: float) -> httpx2.Timeout:
    return httpx2.Timeout(
        connect=min(timeout_seconds, 10.0),
        read=timeout_seconds,
        write=timeout_seconds,
        pool=timeout_seconds,
    )


def _normalize_endpoint_url(base_url: str, path: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must not be empty.")
    return f"{cleaned}{path}"


@dataclass(slots=True)
class _CapturedHTTPError:
    status_code: int
    error_code: str
    message: str
    details: dict[str, Any] | None = None

    def to_payload(self, tool_name: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "status_code": self.status_code,
            "error_code": self.error_code,
            "tool_name": tool_name,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


def _parse_http_error_body(status_code: int, body_bytes: bytes) -> _CapturedHTTPError:
    fallback_code = f"HTTP_{status_code}"
    fallback_msg = f"MCP gateway returned HTTP {status_code}."
    if not body_bytes:
        return _CapturedHTTPError(
            status_code=status_code, error_code=fallback_code, message=fallback_msg
        )
    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _CapturedHTTPError(
            status_code=status_code, error_code=fallback_code, message=fallback_msg
        )
    if not isinstance(parsed, Mapping):
        return _CapturedHTTPError(
            status_code=status_code, error_code=fallback_code, message=fallback_msg
        )
    mapping = cast(Mapping[str, Any], parsed)
    raw_code = mapping.get("error_code")
    error_code = (
        str(raw_code).strip() if isinstance(raw_code, str) and raw_code.strip() else fallback_code
    )
    raw_msg = mapping.get("message") or mapping.get("detail")
    message = str(raw_msg).strip() if isinstance(raw_msg, str) and raw_msg.strip() else fallback_msg
    raw_details = mapping.get("details")
    details = (
        dict(cast(Mapping[str, Any], raw_details)) if isinstance(raw_details, Mapping) else None
    )
    return _CapturedHTTPError(
        status_code=status_code,
        error_code=error_code,
        message=message,
        details=details,
    )


class _FinOpsFreshHMACAuth(httpx2.Auth):
    """Sign every outgoing HTTP request with a brand-new timestamp and HMAC header pair."""

    def __init__(
        self,
        *,
        context_resolver: Callable[[], FinOpsContext],
        hmac_secret: SecretStr | str | None,
        clock: ClockFn,
        on_sign: Callable[[FinOpsContext, dict[str, str]], None] | None = None,
    ) -> None:
        self._context_resolver = context_resolver
        self._hmac_secret = hmac_secret
        self._clock = clock
        self._on_sign = on_sign

    def auth_flow(
        self,
        request: httpx2.Request,
    ) -> Any:
        base_ctx = self._context_resolver()
        fresh_ctx = base_ctx.model_copy(update={"ts": int(self._clock())})
        headers = build_finops_context_headers(fresh_ctx, self._hmac_secret)
        for key, value in headers.items():
            request.headers[key] = value
        if self._on_sign is not None:
            self._on_sign(fresh_ctx, headers)
        yield request


class _BridgeToInjectedClientTransport(httpx2.AsyncBaseTransport):
    """Forward ``httpx2`` requests through an injected ``httpx`` or ``httpx2`` client.

    Never mutates or closes the caller-owned client, and records exact HTTP error bodies
    before ``StreamableHTTPTransport`` collapses non-JSON-RPC error responses.
    """

    def __init__(
        self,
        *,
        external_client: InjectedHTTPClient,
        timeout_seconds: float,
        captured_errors: list[_CapturedHTTPError],
    ) -> None:
        self._external_client = external_client
        self._timeout_seconds = timeout_seconds
        self._captured_errors = captured_errors

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        body = await request.aread()
        req_headers = [(k, v) for k, v in request.headers.items() if k.lower() != "content-length"]
        if isinstance(self._external_client, httpx.AsyncClient):
            httpx_timeout = httpx.Timeout(
                connect=min(self._timeout_seconds, 10.0),
                read=self._timeout_seconds,
                write=self._timeout_seconds,
                pool=self._timeout_seconds,
            )
            upstream = await self._external_client.request(
                method=request.method,
                url=str(request.url),
                headers=req_headers,
                content=body,
                timeout=httpx_timeout,
            )
            resp_bytes = await upstream.aread()
            if upstream.status_code >= 400:
                self._captured_errors.append(
                    _parse_http_error_body(upstream.status_code, resp_bytes)
                )
            return httpx2.Response(
                status_code=upstream.status_code,
                headers=list(upstream.headers.multi_items()),
                content=resp_bytes,
                request=request,
            )

        httpx2_timeout = _build_httpx2_timeout(self._timeout_seconds)
        forwarded = self._external_client.build_request(
            method=request.method,
            url=str(request.url),
            headers=req_headers,
            content=body,
            timeout=httpx2_timeout,
        )
        upstream2 = await self._external_client.send(forwarded)
        resp_bytes2 = await upstream2.aread()
        if upstream2.status_code >= 400:
            self._captured_errors.append(_parse_http_error_body(upstream2.status_code, resp_bytes2))
        return httpx2.Response(
            status_code=upstream2.status_code,
            headers=list(upstream2.headers.multi_items()),
            content=resp_bytes2,
            request=request,
        )


def _collect_leaf_exceptions(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        leaves: list[BaseException] = []
        raw_sub: Any = getattr(cast(Any, exc), "exceptions", ())
        for sub in cast(tuple[BaseException, ...], raw_sub):
            leaves.extend(_collect_leaf_exceptions(sub))
        return leaves
    return [exc]


def _extract_tool_payload(result: CallToolResult, *, tool_name: str) -> dict[str, Any]:
    is_error = bool(result.is_error)
    text_value: str | None = None
    for block in result.content:
        if isinstance(block, TextContent):
            text_value = block.text
            break

    if text_value is None or not text_value.strip():
        if is_error:
            return {
                "ok": False,
                "status_code": 500,
                "error_code": "MCP_TOOL_ERROR",
                "tool_name": tool_name,
                "message": "MCP tool returned an empty error payload.",
            }
        return {
            "output": format_empty_tool_output(tool_name),
            "truncated": False,
        }

    try:
        parsed = json.loads(text_value)
    except ValueError:
        if is_error:
            return {
                "ok": False,
                "status_code": 500,
                "error_code": "MCP_TOOL_ERROR",
                "tool_name": tool_name,
                "message": text_value[:500],
            }
        return {"output": text_value, "truncated": False}

    if not isinstance(parsed, Mapping):
        if is_error:
            return {
                "ok": False,
                "status_code": 500,
                "error_code": "MCP_TOOL_ERROR",
                "tool_name": tool_name,
                "message": str(parsed)[:500],
            }
        return {"output": parsed, "truncated": False}

    payload = dict(cast(Mapping[str, Any], parsed))
    if is_error:
        payload["ok"] = False
        payload.setdefault("status_code", 500)
        payload.setdefault("error_code", "MCP_TOOL_ERROR")
        payload.setdefault("tool_name", tool_name)
    return payload


def _map_exception_to_error_dict(
    exc: BaseException,
    *,
    tool_name: str,
    captured_errors: list[_CapturedHTTPError],
) -> dict[str, Any]:
    if captured_errors:
        return captured_errors[-1].to_payload(tool_name)

    leaves = _collect_leaf_exceptions(exc)
    for leaf in leaves:
        if isinstance(leaf, MCPContextError):
            return {
                "ok": False,
                "status_code": leaf.status_code,
                "error_code": leaf.error_code,
                "tool_name": tool_name,
                "message": str(leaf),
            }
    for leaf in leaves:
        if isinstance(leaf, (TimeoutError, httpx2.TimeoutException, httpx.TimeoutException)):
            return {
                "ok": False,
                "status_code": 504,
                "error_code": "MCP_TIMEOUT",
                "tool_name": tool_name,
                "message": f"MCP tool call '{tool_name}' timed out.",
            }
    for leaf in leaves:
        if isinstance(leaf, (httpx2.RequestError, httpx.RequestError, ConnectionError)):
            return {
                "ok": False,
                "status_code": 503,
                "error_code": "MCP_TRANSPORT_ERROR",
                "tool_name": tool_name,
                "message": f"MCP transport error calling '{tool_name}': {type(leaf).__name__}.",
            }
    for leaf in leaves:
        if isinstance(leaf, MCPError):
            return {
                "ok": False,
                "status_code": 502,
                "error_code": f"MCP_PROTOCOL_{leaf.error.code}",
                "tool_name": tool_name,
                "message": str(leaf.error.message),
            }
    first = leaves[0] if leaves else exc
    return {
        "ok": False,
        "status_code": 502,
        "error_code": type(first).__name__,
        "tool_name": tool_name,
        "message": f"MCP tool call '{tool_name}' failed: {type(first).__name__}.",
    }


class _BaseMCPHTTPClient:
    """Shared Streamable HTTP invocation helper for read and write MCP gateways."""

    def __init__(
        self,
        *,
        base_url: str,
        endpoint_path: str,
        hmac_secret: SecretStr | str | None,
        context: FinOpsContext | None = None,
        context_provider: ContextProvider | None = None,
        timeout_seconds: float = 30.0,
        http_client: InjectedHTTPClient | None = None,
        clock: ClockFn = time.time,
    ) -> None:
        self._base_url = base_url.strip().rstrip("/")
        self._endpoint_path = endpoint_path
        self._endpoint_url = _normalize_endpoint_url(base_url, endpoint_path)
        self._hmac_secret = hmac_secret
        self._context = context
        self._context_provider = context_provider
        self._timeout_seconds = _validate_timeout_seconds(timeout_seconds)
        self._http_client = http_client
        self._clock = clock

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    def _resolve_context(self) -> FinOpsContext:
        if self._context_provider is not None:
            return self._context_provider()
        if self._context is not None:
            return self._context
        active = _ACTIVE_CLIENT_CONTEXT_VAR.get()
        if active is not None:
            return active
        raise MCPContextMissingError("No FinOpsContext bound for outbound MCP client call.")

    async def _call_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        # Validate context resolution eagerly before opening HTTP transport.
        try:
            _ = self._resolve_context()
        except MCPContextError as exc:
            return {
                "ok": False,
                "status_code": exc.status_code,
                "error_code": exc.error_code,
                "tool_name": tool_name,
                "message": str(exc),
            }

        captured_errors: list[_CapturedHTTPError] = []

        async def _capture_response_error(response: httpx2.Response) -> None:
            if response.status_code >= 400:
                body_bytes = await response.aread()
                captured_errors.append(_parse_http_error_body(response.status_code, body_bytes))

        auth = _FinOpsFreshHMACAuth(
            context_resolver=self._resolve_context,
            hmac_secret=self._hmac_secret,
            clock=self._clock,
        )
        timeout = _build_httpx2_timeout(self._timeout_seconds)
        if self._http_client is not None:
            bridge = _BridgeToInjectedClientTransport(
                external_client=self._http_client,
                timeout_seconds=self._timeout_seconds,
                captured_errors=captured_errors,
            )
            client_kwargs: dict[str, Any] = {
                "auth": auth,
                "timeout": timeout,
                "transport": bridge,
                "trust_env": False,
            }
        else:
            client_kwargs = {
                "auth": auth,
                "timeout": timeout,
                "event_hooks": {"response": [_capture_response_error]},
                "trust_env": False,
            }

        try:
            async with (
                httpx2.AsyncClient(**client_kwargs) as session_http_client,
                streamable_http_client(
                    self._endpoint_url,
                    http_client=session_http_client,
                    terminate_on_close=False,
                ) as (read_stream, write_stream),
                ClientSession(read_stream, write_stream) as session,
            ):
                await session.initialize()
                result = await session.call_tool(tool_name, dict(arguments))
        except (asyncio.CancelledError, KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            leaves = _collect_leaf_exceptions(exc)
            if any(
                isinstance(leaf, (asyncio.CancelledError, KeyboardInterrupt, SystemExit))
                for leaf in leaves
            ):
                raise
            return _map_exception_to_error_dict(
                exc,
                tool_name=tool_name,
                captured_errors=captured_errors,
            )

        return _extract_tool_payload(result, tool_name=tool_name)


class MCPReadClient(_BaseMCPHTTPClient):
    """Read-only MCP client implementing ``ReadToolExecutor`` over ``/internal/mcp/read``."""

    def __init__(
        self,
        *,
        base_url: str,
        hmac_secret: SecretStr | str | None,
        context: FinOpsContext | None = None,
        context_provider: ContextProvider | None = None,
        timeout_seconds: float = 30.0,
        http_client: InjectedHTTPClient | None = None,
        clock: ClockFn = time.time,
    ) -> None:
        super().__init__(
            base_url=base_url,
            endpoint_path=READ_MCP_PATH,
            hmac_secret=hmac_secret,
            context=context,
            context_provider=context_provider,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            clock=clock,
        )

    def with_context(self, context: FinOpsContext) -> MCPReadClient:
        """Return a sibling client bound to ``context`` sharing transport and settings."""
        return MCPReadClient(
            base_url=self._base_url,
            hmac_secret=self._hmac_secret,
            context=context,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
            clock=self._clock,
        )

    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("search_policies", kwargs)

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("get_account_summary", kwargs)

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("list_transactions", kwargs)

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("get_dispute_status", kwargs)


class MCPWriteClient(_BaseMCPHTTPClient):
    """Write MCP client implementing ``WriteToolExecutor`` over ``/internal/mcp/write``."""

    def __init__(
        self,
        *,
        base_url: str,
        hmac_secret: SecretStr | str | None,
        context: FinOpsContext | None = None,
        context_provider: ContextProvider | None = None,
        timeout_seconds: float = 30.0,
        http_client: InjectedHTTPClient | None = None,
        clock: ClockFn = time.time,
    ) -> None:
        super().__init__(
            base_url=base_url,
            endpoint_path=WRITE_MCP_PATH,
            hmac_secret=hmac_secret,
            context=context,
            context_provider=context_provider,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
            clock=clock,
        )

    def with_context(self, context: FinOpsContext) -> MCPWriteClient:
        """Return a sibling client bound to ``context`` sharing transport and settings."""
        return MCPWriteClient(
            base_url=self._base_url,
            hmac_secret=self._hmac_secret,
            context=context,
            timeout_seconds=self._timeout_seconds,
            http_client=self._http_client,
            clock=self._clock,
        )

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("issue_dispute_adjustment", kwargs)

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("update_account_status", kwargs)

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        return await self._call_tool("post_private_note", kwargs)


__all__ = [
    "READ_MCP_PATH",
    "WRITE_MCP_PATH",
    "MCPReadClient",
    "MCPWriteClient",
    "bind_mcp_client_context",
    "get_mcp_client_context",
    "reset_mcp_client_context",
]
