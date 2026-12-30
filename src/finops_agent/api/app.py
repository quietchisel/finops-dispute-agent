"""FastAPI application factory exposing /healthz, Chatwoot intake, RAG, and dual MCP gateways."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from psycopg_pool import AsyncConnectionPool
from starlette.types import ASGIApp, Receive, Scope, Send

from finops_agent.api.approvals import (
    InternalHostSecurityMiddleware,
    create_hitl_approval_app,
)
from finops_agent.api.health import (
    EXPECTED_SCHEMAS,
    DatabaseHealth,
    DatabaseProbe,
    HealthResponse,
    probe_database,
    probe_database_pool,
)
from finops_agent.api.webhooks import (
    ClockFn,
    WebhookClosureHandler,
    WebhookIntakeHandler,
    create_chatwoot_webhook_router,
)
from finops_agent.config import Settings
from finops_agent.mcp.chatwoot_client import ChatwootPrivateNoteClient
from finops_agent.mcp.context import MCPInternalSecurityMiddleware
from finops_agent.mcp.servers import build_read_mcp_server, build_write_mcp_server
from finops_agent.observability import init_langfuse_client, shutdown_langfuse_client
from finops_agent.rag.clients import (
    DashScopeEmbeddingClient,
    DashScopeRerankClient,
    is_placeholder_or_missing_api_key,
)
from finops_agent.rag.retriever import HybridRetriever
from finops_agent.rag.tokenizer import FinOpsTokenizer

_POOL_CHECK_CONNECTION = AsyncConnectionPool.check_connection
_MCP_MOUNT_PATHS = frozenset({"/internal/mcp/read", "/internal/mcp/write"})
_MCP_INTERNAL_ALLOWED_HOSTS: tuple[str, ...] = (
    "127.0.0.1",
    "127.0.0.1:*",
    "localhost",
    "localhost:*",
    "[::1]",
    "[::1]:*",
    "agent",
    "agent:*",
)
_MCP_TEST_ALLOWED_HOSTS: tuple[str, ...] = (
    "testserver",
    "testserver:*",
)


class _MCPMountPathNormalizerMiddleware:
    """Normalize exact ``/internal/mcp/{read,write}`` paths to avoid Starlette 307 redirects."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") in _MCP_MOUNT_PATHS:
            normalized_path = f"{scope['path']}/"
            updated_scope = dict(scope)
            updated_scope["path"] = normalized_path
            if "raw_path" in updated_scope:
                updated_scope["raw_path"] = normalized_path.encode("ascii")
            await self._app(updated_scope, receive, send)
            return
        await self._app(scope, receive, send)


def create_app(
    settings: Settings | None = None,
    db_probe: DatabaseProbe | None = None,
    webhook_intake_handler: WebhookIntakeHandler | None = None,
    webhook_closure_handler: WebhookClosureHandler | None = None,
    clock: ClockFn | None = None,
    rag_tokenizer: FinOpsTokenizer | None = None,
    preload_tokenizer: bool = True,
    http_client: httpx.AsyncClient | None = None,
    agent_pool: AsyncConnectionPool[Any] | None = None,
    mcp_core_pool: AsyncConnectionPool[Any] | None = None,
    chatwoot_client: ChatwootPrivateNoteClient | None = None,
    rag_retriever: HybridRetriever | None = None,
) -> FastAPI:
    """Build the FastAPI app with dual PG pools, webhook intake, RAG, and dual MCP gateways."""
    resolved_settings = settings or Settings()
    conninfo = resolved_settings.build_db_conninfo()
    core_conninfo = resolved_settings.build_mcp_core_db_conninfo()
    core_password_configured = bool(
        resolved_settings.mcp_core_db_password.get_secret_value().strip()
    )

    pool_holder: list[AsyncConnectionPool[Any]] = []
    core_pool_holder: list[AsyncConnectionPool[Any]] = []
    chatwoot_holder: list[ChatwootPrivateNoteClient] = []
    retriever_holder: list[HybridRetriever] = []

    def _get_agent_pool() -> AsyncConnectionPool[Any] | None:
        return pool_holder[0] if pool_holder else None

    def _get_core_pool() -> AsyncConnectionPool[Any] | None:
        return core_pool_holder[0] if core_pool_holder else None

    def _get_chatwoot_client() -> ChatwootPrivateNoteClient | None:
        return chatwoot_holder[0] if chatwoot_holder else None

    def _get_retriever() -> HybridRetriever:
        if retriever_holder:
            return retriever_holder[0]
        fallback_tokenizer = rag_tokenizer or FinOpsTokenizer(
            cache_file=resolved_settings.jieba_cache_file,
        )
        return HybridRetriever(
            tokenizer=fallback_tokenizer,
            iterative_scan=resolved_settings.pgvector_iterative_scan,
            expected_dimensions=resolved_settings.embedding_dimensions,
        )

    allowed_hosts = list(_MCP_INTERNAL_ALLOWED_HOSTS)
    if resolved_settings.app_env.strip().lower() in ("test", "testing"):
        allowed_hosts.extend(_MCP_TEST_ALLOWED_HOSTS)

    transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=[],
    )

    read_mcp_server = build_read_mcp_server(
        settings=resolved_settings,
        agent_pool_provider=_get_agent_pool,
        core_pool_provider=_get_core_pool,
        retriever_provider=_get_retriever,
    )
    write_mcp_server = build_write_mcp_server(
        settings=resolved_settings,
        agent_pool_provider=_get_agent_pool,
        core_pool_provider=_get_core_pool,
        chatwoot_client_provider=_get_chatwoot_client,
    )

    read_mcp_http_app = read_mcp_server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        transport_security=transport_security,
    )
    write_mcp_http_app = write_mcp_server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        streamable_http_path="/",
        transport_security=transport_security,
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        tokenizer = rag_tokenizer or FinOpsTokenizer(
            cache_file=resolved_settings.jieba_cache_file,
        )
        application.state.rag_tokenizer = tokenizer
        if preload_tokenizer:
            await asyncio.to_thread(tokenizer.preload)

        owns_http_client = http_client is None
        managed_http_client = http_client or httpx.AsyncClient(
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        )
        application.state.http_client = managed_http_client

        active_chatwoot_client = chatwoot_client or ChatwootPrivateNoteClient(
            http_client=managed_http_client,
            settings=resolved_settings,
        )
        application.state.chatwoot_client = active_chatwoot_client

        if rag_retriever is not None:
            active_retriever = rag_retriever
        else:
            embedding_client: DashScopeEmbeddingClient | None = None
            if not is_placeholder_or_missing_api_key(resolved_settings.embedding_api_key):
                embedding_client = DashScopeEmbeddingClient(
                    http_client=managed_http_client,
                    base_url=resolved_settings.embedding_base_url,
                    model=resolved_settings.embedding_model,
                    api_key=resolved_settings.embedding_api_key,
                    dimensions=resolved_settings.embedding_dimensions,
                )
            rerank_client: DashScopeRerankClient | None = None
            if not is_placeholder_or_missing_api_key(resolved_settings.rerank_api_key):
                rerank_client = DashScopeRerankClient(
                    http_client=managed_http_client,
                    base_url=resolved_settings.rerank_base_url,
                    model=resolved_settings.rerank_model,
                    api_key=resolved_settings.rerank_api_key,
                )
            active_retriever = HybridRetriever(
                tokenizer=tokenizer,
                embedding_client=embedding_client,
                rerank_client=rerank_client,
                iterative_scan=resolved_settings.pgvector_iterative_scan,
                expected_dimensions=resolved_settings.embedding_dimensions,
            )
        application.state.rag_retriever = active_retriever

        async with AsyncExitStack() as stack:
            if owns_http_client:
                stack.push_async_callback(managed_http_client.aclose)

            active_langfuse_client = init_langfuse_client(resolved_settings)
            application.state.langfuse_client = active_langfuse_client
            if active_langfuse_client is not None:

                async def _close_langfuse(target_client: Any = active_langfuse_client) -> None:
                    await asyncio.to_thread(
                        shutdown_langfuse_client,
                        target_client,
                        timeout_seconds=3.0,
                    )
                    application.state.langfuse_client = None

                stack.push_async_callback(_close_langfuse)

            chatwoot_holder.append(active_chatwoot_client)
            stack.callback(chatwoot_holder.clear)

            retriever_holder.append(active_retriever)
            stack.callback(retriever_holder.clear)

            if agent_pool is not None:
                pool_holder.append(agent_pool)
                stack.callback(pool_holder.clear)
            elif db_probe is None and conninfo:
                pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                    conninfo=conninfo,
                    min_size=0,
                    max_size=10,
                    open=False,
                    check=_POOL_CHECK_CONNECTION,
                    kwargs={
                        "connect_timeout": resolved_settings.db_connect_timeout_seconds,
                        "autocommit": True,
                    },
                )
                await pool.open(wait=False)
                pool_holder.append(pool)

                async def _close_pool(target_pool: AsyncConnectionPool[Any] = pool) -> None:
                    pool_holder.clear()
                    await target_pool.close()

                stack.push_async_callback(_close_pool)

            if mcp_core_pool is not None:
                core_pool_holder.append(mcp_core_pool)
                stack.callback(core_pool_holder.clear)
            elif db_probe is None and core_password_configured and core_conninfo:
                managed_core_pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                    conninfo=core_conninfo,
                    min_size=0,
                    max_size=10,
                    open=False,
                    check=_POOL_CHECK_CONNECTION,
                    kwargs={
                        "connect_timeout": resolved_settings.db_connect_timeout_seconds,
                        "autocommit": True,
                    },
                )
                await managed_core_pool.open(wait=False)
                core_pool_holder.append(managed_core_pool)

                async def _close_core_pool(
                    target_pool: AsyncConnectionPool[Any] = managed_core_pool,
                ) -> None:
                    core_pool_holder.clear()
                    await target_pool.close()

                stack.push_async_callback(_close_core_pool)

            application.state.agent_pool = _get_agent_pool()
            application.state.mcp_core_pool = _get_core_pool()

            await stack.enter_async_context(read_mcp_server.session_manager.run())
            await stack.enter_async_context(write_mcp_server.session_manager.run())

            yield

    async def _run_probe() -> DatabaseHealth:
        if db_probe is not None:
            return await db_probe()
        if pool_holder:
            return await probe_database_pool(
                pool_holder[0],
                timeout_seconds=resolved_settings.db_connect_timeout_seconds,
            )
        return await probe_database(
            conninfo,
            timeout_seconds=resolved_settings.db_connect_timeout_seconds,
        )

    application = FastAPI(
        title="finops-dispute-agent",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    application.add_middleware(_MCPMountPathNormalizerMiddleware)
    application.state.read_mcp_server = read_mcp_server
    application.state.write_mcp_server = write_mcp_server

    @application.get("/healthz", response_model=HealthResponse)
    async def healthz() -> JSONResponse:
        db_health = await _run_probe()
        missing_schemas = [s for s in EXPECTED_SCHEMAS if s not in db_health.schemas]
        if db_health.connected and missing_schemas:
            db_health = db_health.model_copy(
                update={
                    "missing_schemas": missing_schemas,
                    "error": "missing_required_schemas",
                }
            )
        healthy = db_health.connected and not missing_schemas
        payload = HealthResponse(
            status="ok" if healthy else "degraded",
            environment=resolved_settings.app_env,
            database=db_health,
        )
        http_status = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    application.include_router(
        create_chatwoot_webhook_router(
            settings=resolved_settings,
            pool_holder=pool_holder,
            conninfo=conninfo,
            intake_handler=webhook_intake_handler,
            closure_handler=webhook_closure_handler,
            clock=clock,
        )
    )

    hitl_app = create_hitl_approval_app(pool_provider=_get_agent_pool)
    application.mount(
        "/internal/hitl",
        MCPInternalSecurityMiddleware(
            InternalHostSecurityMiddleware(
                hitl_app,
                allowed_hosts=allowed_hosts,
            ),
            settings=resolved_settings,
            clock=clock,
        ),
    )

    application.mount(
        "/internal/mcp/read",
        MCPInternalSecurityMiddleware(
            read_mcp_http_app,
            settings=resolved_settings,
            clock=clock,
        ),
    )
    application.mount(
        "/internal/mcp/write",
        MCPInternalSecurityMiddleware(
            write_mcp_http_app,
            settings=resolved_settings,
            clock=clock,
        ),
    )

    return application
