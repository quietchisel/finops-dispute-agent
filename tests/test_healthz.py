"""Unit tests for the minimal /healthz endpoint, database probe, and secure config."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr

from finops_agent.api.app import create_app
from finops_agent.api.health import EXPECTED_SCHEMAS, DatabaseHealth, probe_database
from finops_agent.config import Settings


def _unit_settings(**overrides: Any) -> Settings:
    kwargs: dict[str, Any] = {"_env_file": None, **overrides}
    return Settings(**kwargs)


@pytest.mark.asyncio
async def test_healthz_returns_200_when_database_is_reachable() -> None:
    async def ok_probe() -> DatabaseHealth:
        return DatabaseHealth(
            connected=True,
            database="finops_agent",
            schemas=list(EXPECTED_SCHEMAS),
        )

    app = create_app(
        settings=_unit_settings(
            APP_ENV="test",
            DATABASE_URL=SecretStr("postgresql://agent_app@localhost/finops_agent"),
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
    assert body["database"]["missing_schemas"] == []
    assert body["database"]["error"] is None


@pytest.mark.asyncio
async def test_healthz_returns_503_when_required_schemas_are_missing() -> None:
    async def partial_schema_probe() -> DatabaseHealth:
        return DatabaseHealth(
            connected=True,
            database="finops_agent",
            schemas=["audit", "langgraph"],
        )

    app = create_app(
        settings=_unit_settings(
            APP_ENV="test",
            DATABASE_URL=SecretStr("postgresql://agent_app@localhost/finops_agent"),
        ),
        db_probe=partial_schema_probe,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is True
    assert body["database"]["missing_schemas"] == ["mock_core", "rag"]
    assert body["database"]["error"] == "missing_required_schemas"


@pytest.mark.asyncio
async def test_healthz_returns_503_when_database_is_unreachable() -> None:
    async def fail_probe() -> DatabaseHealth:
        return DatabaseHealth(connected=False, error="database_unreachable")

    app = create_app(
        settings=_unit_settings(
            APP_ENV="test",
            DATABASE_URL=SecretStr("postgresql://agent_app@localhost/finops_agent"),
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
    assert body["database"]["error"] == "database_unreachable"


@pytest.mark.asyncio
async def test_healthz_returns_503_when_database_times_out() -> None:
    async def timeout_probe() -> DatabaseHealth:
        return DatabaseHealth(connected=False, error="database_timeout")

    app = create_app(
        settings=_unit_settings(
            APP_ENV="test",
            DATABASE_URL=SecretStr("postgresql://agent_app@localhost/finops_agent"),
        ),
        db_probe=timeout_probe,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        response = await client.get("/healthz")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"]["connected"] is False
    assert body["database"]["error"] == "database_timeout"


@pytest.mark.asyncio
async def test_probe_database_handles_missing_url() -> None:
    result = await probe_database("")
    assert result.connected is False
    assert result.error == "database_not_configured"


@pytest.mark.asyncio
async def test_probe_database_handles_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def slow_connect(*_args: Any, **_kwargs: Any) -> Any:
        await asyncio.sleep(5)
        raise AssertionError("unreachable")

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", slow_connect)
    result = await probe_database(
        "host=127.0.0.1 port=5432 dbname=finops_agent user=agent_app password=secret",
        timeout_seconds=1,
    )
    assert result.connected is False
    assert result.error == "database_timeout"


@pytest.mark.asyncio
async def test_probe_database_handles_unreachable_endpoint_without_leaking_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_password = "s3cr3t@#%/password"

    async def failing_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise psycopg.OperationalError(
            f"connection failed: password={secret_password} host=10.0.0.42"
        )

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", failing_connect)
    result = await probe_database(
        f"host=10.0.0.42 port=5432 dbname=finops_agent user=agent_app password='{secret_password}'",
        timeout_seconds=2,
    )
    assert result.connected is False
    assert result.error == "database_unreachable"
    serialized = result.model_dump_json()
    assert secret_password not in serialized
    assert "10.0.0.42" not in serialized


def test_settings_builds_conninfo_with_special_character_password_and_masks_secret() -> None:
    special_password = "p@ss:w/rd?a#b%c'd"
    settings = _unit_settings(
        APP_ENV="test",
        DATABASE_URL=SecretStr(""),
        POSTGRES_HOST="127.0.0.1",
        POSTGRES_PORT=5432,
        POSTGRES_DB="finops_agent",
        POSTGRES_USER="agent_app",
        POSTGRES_PASSWORD=SecretStr(special_password),
        DB_CONNECT_TIMEOUT_SECONDS=4,
    )

    assert settings.db_connect_timeout_seconds == 4
    assert special_password not in repr(settings)
    assert special_password not in str(settings.postgres_password)

    conninfo = settings.build_db_conninfo()
    parsed = conninfo_to_dict(conninfo)
    assert parsed["host"] == "127.0.0.1"
    assert parsed["port"] == "5432"
    assert parsed["dbname"] == "finops_agent"
    assert parsed["user"] == "agent_app"
    assert parsed["password"] == special_password
    assert parsed["connect_timeout"] == "4"
