"""Unit tests for the minimal /healthz endpoint and database probe."""

from __future__ import annotations

import httpx
import pytest

from finops_agent.api.app import create_app
from finops_agent.api.health import EXPECTED_SCHEMAS, DatabaseHealth, probe_database
from finops_agent.config import Settings


@pytest.mark.asyncio
async def test_healthz_returns_200_when_database_is_reachable() -> None:
    async def ok_probe() -> DatabaseHealth:
        return DatabaseHealth(
            connected=True,
            database="finops_agent",
            schemas=list(EXPECTED_SCHEMAS),
        )

    app = create_app(
        settings=Settings(
            APP_ENV="test", DATABASE_URL="postgresql://agent_app@localhost/finops_agent"
        ),
        db_probe=ok_probe,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "finops-dispute-agent"
    assert body["environment"] == "test"
    assert body["database"]["connected"] is True
    assert body["database"]["database"] == "finops_agent"
    assert body["database"]["schemas"] == ["audit", "langgraph", "mock_core", "rag"]


@pytest.mark.asyncio
async def test_healthz_returns_503_when_database_is_unreachable() -> None:
    async def fail_probe() -> DatabaseHealth:
        return DatabaseHealth(connected=False, error="OperationalError")

    app = create_app(
        settings=Settings(
            APP_ENV="test", DATABASE_URL="postgresql://agent_app@localhost/finops_agent"
        ),
        db_probe=fail_probe,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False
    assert body["database"]["error"] == "OperationalError"


@pytest.mark.asyncio
async def test_probe_database_handles_missing_url() -> None:
    result = await probe_database("")
    assert result.connected is False
    assert result.error == "DATABASE_URL is not configured"


@pytest.mark.asyncio
async def test_probe_database_handles_unreachable_endpoint() -> None:
    result = await probe_database(
        "postgresql://agent_app:invalid@127.0.0.1:1/finops_agent",
        timeout_seconds=1,
    )
    assert result.connected is False
    assert result.error is not None
    assert "invalid" not in result.error
