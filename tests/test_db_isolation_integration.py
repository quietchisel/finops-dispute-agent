"""Live PostgreSQL 16 + pgvector integration tests verifying ADR-0001 isolation."""

from __future__ import annotations

import httpx
import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.config import Settings


class _IntegrationDbEnv(BaseSettings):
    """Test-only settings loader supporting both CI env vars and local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    agent_db: str = Field(default="finops_agent", alias="POSTGRES_DB")
    agent_user: str = Field(default="agent_app", alias="POSTGRES_USER")
    agent_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")
    chatwoot_db: str = Field(default="chatwoot_production", alias="CHATWOOT_DB_NAME")
    chatwoot_user: str = Field(default="chatwoot_app", alias="CHATWOOT_DB_USER")
    chatwoot_password: SecretStr = Field(default=SecretStr(""), alias="CHATWOOT_DB_PASSWORD")


def _conninfo(env: _IntegrationDbEnv, *, dbname: str, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=dbname,
        user=user,
        password=password,
        connect_timeout=3,
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_healthz_live_pg16_returns_200_with_all_four_schemas() -> None:
    env = _IntegrationDbEnv()
    settings = Settings(
        APP_ENV="test",
        DATABASE_URL=SecretStr(""),
        POSTGRES_HOST=env.postgres_host,
        POSTGRES_PORT=env.postgres_port,
        POSTGRES_DB=env.agent_db,
        POSTGRES_USER=env.agent_user,
        POSTGRES_PASSWORD=env.agent_password,
        DB_CONNECT_TIMEOUT_SECONDS=2,
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            response = await client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"]["connected"] is True
    assert body["database"]["database"] == env.agent_db
    assert body["database"]["schemas"] == ["audit", "langgraph", "mock_core", "rag"]
    assert body["database"]["missing_schemas"] == []
    assert body["database"]["error"] is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_agent_app_least_privilege_boundaries() -> None:
    env = _IntegrationDbEnv()
    dsn = _conninfo(
        env,
        dbname=env.agent_db,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT has_schema_privilege(%s, 'public', 'CREATE')",
                (env.agent_user,),
            )
            row = await cur.fetchone()
            assert row is not None and row[0] is False

            await cur.execute(
                "SELECT has_schema_privilege(%s, 'mock_core', 'USAGE')",
                (env.agent_user,),
            )
            row = await cur.fetchone()
            assert row is not None and row[0] is False

        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            async with conn.cursor() as cur:
                await cur.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            async with conn.cursor() as cur:
                await cur.execute("CREATE TABLE public.redteam_probe (id INT)")

        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            async with conn.cursor() as cur:
                await cur.execute("CREATE TABLE mock_core.redteam_probe (id INT)")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_agent_app_blocked_from_chatwoot_and_postgres_databases() -> None:
    env = _IntegrationDbEnv()
    for forbidden_db in (env.chatwoot_db, "postgres"):
        dsn = _conninfo(
            env,
            dbname=forbidden_db,
            user=env.agent_user,
            password=env.agent_password.get_secret_value(),
        )
        with pytest.raises(psycopg.OperationalError):
            async with await psycopg.AsyncConnection.connect(dsn):
                pass


@pytest.mark.integration
@pytest.mark.asyncio
async def test_chatwoot_app_blocked_from_finops_agent_and_postgres_databases() -> None:
    env = _IntegrationDbEnv()
    for forbidden_db in (env.agent_db, "postgres"):
        dsn = _conninfo(
            env,
            dbname=forbidden_db,
            user=env.chatwoot_user,
            password=env.chatwoot_password.get_secret_value(),
        )
        with pytest.raises(psycopg.OperationalError):
            async with await psycopg.AsyncConnection.connect(dsn):
                pass
