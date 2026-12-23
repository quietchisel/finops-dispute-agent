"""Minimal FastAPI application factory exposing /healthz."""

from __future__ import annotations

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from finops_agent.api.health import DatabaseHealth, DatabaseProbe, HealthResponse, probe_database
from finops_agent.config import Settings


def create_app(
    settings: Settings | None = None,
    db_probe: DatabaseProbe | None = None,
) -> FastAPI:
    """Build the FastAPI application with a live DB health probe."""
    resolved_settings = settings or Settings()

    async def _run_probe() -> DatabaseHealth:
        if db_probe is not None:
            return await db_probe()
        return await probe_database(
            resolved_settings.database_url,
            timeout_seconds=resolved_settings.db_connect_timeout_seconds,
        )

    application = FastAPI(
        title="finops-dispute-agent",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @application.get("/healthz", response_model=HealthResponse)
    async def healthz() -> JSONResponse:
        db_health = await _run_probe()
        healthy = db_health.connected
        payload = HealthResponse(
            status="ok" if healthy else "degraded",
            environment=resolved_settings.app_env,
            database=db_health,
        )
        http_status = status.HTTP_200_OK if healthy else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=http_status, content=payload.model_dump())

    return application


app = create_app()
