"""FastAPI application factory exposing /healthz, Chatwoot intake, and RAG lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from psycopg_pool import AsyncConnectionPool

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
    WebhookIntakeHandler,
    create_chatwoot_webhook_router,
)
from finops_agent.config import Settings
from finops_agent.rag.tokenizer import FinOpsTokenizer


def create_app(
    settings: Settings | None = None,
    db_probe: DatabaseProbe | None = None,
    webhook_intake_handler: WebhookIntakeHandler | None = None,
    clock: ClockFn | None = None,
    rag_tokenizer: FinOpsTokenizer | None = None,
    preload_tokenizer: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the FastAPI application with pooled DB probe, webhook intake, and RAG lifespan."""
    resolved_settings = settings or Settings()
    conninfo = resolved_settings.build_db_conninfo()
    pool_holder: list[AsyncConnectionPool[Any]] = []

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

        async with AsyncExitStack() as stack:
            if owns_http_client:
                stack.push_async_callback(managed_http_client.aclose)

            if db_probe is None and conninfo:
                pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
                    conninfo=conninfo,
                    min_size=0,
                    max_size=10,
                    open=False,
                    kwargs={"connect_timeout": resolved_settings.db_connect_timeout_seconds},
                )
                await pool.open(wait=False)
                pool_holder.append(pool)

                async def _close_pool(target_pool: AsyncConnectionPool[Any] = pool) -> None:
                    pool_holder.clear()
                    await target_pool.close()

                stack.push_async_callback(_close_pool)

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
            clock=clock,
        )
    )

    return application
