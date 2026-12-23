"""Database health probe and response schemas for /healthz."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import psycopg
from psycopg_pool import AsyncConnectionPool, PoolTimeout
from pydantic import BaseModel, Field

EXPECTED_SCHEMAS: tuple[str, ...] = ("audit", "langgraph", "mock_core", "rag")

DatabaseHealthError = Literal[
    "database_not_configured",
    "database_timeout",
    "database_unreachable",
    "missing_required_schemas",
]


class DatabaseHealth(BaseModel):
    """Structured PostgreSQL connectivity status."""

    connected: bool
    database: str | None = None
    schemas: list[str] = Field(default_factory=list)
    missing_schemas: list[str] = Field(default_factory=list)
    error: DatabaseHealthError | None = None


class HealthResponse(BaseModel):
    """Structured /healthz response payload."""

    status: Literal["ok", "degraded"]
    service: str = "finops-dispute-agent"
    environment: str
    database: DatabaseHealth


DatabaseProbe = Callable[[], Awaitable[DatabaseHealth]]


async def _query_database_health(
    conn: psycopg.AsyncConnection[Any],
    timeout_seconds: int,
) -> DatabaseHealth:
    """Run bounded database and pg_namespace schema checks on an active connection."""
    statement_timeout_ms = f"{timeout_seconds * 1000}ms"
    async with conn.transaction(), conn.cursor() as cur:
        await cur.execute(
            "SELECT set_config('statement_timeout', %s, true)",
            (statement_timeout_ms,),
        )
        await cur.execute("SELECT current_database()")
        row = await cur.fetchone()
        db_name = str(row[0]) if row is not None else None

        # Query pg_catalog.pg_namespace rather than information_schema.schemata so
        # least-privilege roles without mock_core privileges still confirm all four schemas exist.
        await cur.execute(
            """
            SELECT nspname
            FROM pg_catalog.pg_namespace
            WHERE nspname = ANY(%s)
            ORDER BY nspname
            """,
            (list(EXPECTED_SCHEMAS),),
        )
        schema_rows = await cur.fetchall()
        schemas = [str(item[0]) for item in schema_rows]

    missing_schemas = [schema for schema in EXPECTED_SCHEMAS if schema not in schemas]
    return DatabaseHealth(
        connected=True,
        database=db_name,
        schemas=schemas,
        missing_schemas=missing_schemas,
        error="missing_required_schemas" if missing_schemas else None,
    )


async def probe_database_pool(
    pool: AsyncConnectionPool[Any],
    timeout_seconds: int = 2,
) -> DatabaseHealth:
    """Verify live PostgreSQL connectivity using a bounded shared AsyncConnectionPool."""

    async def _run() -> DatabaseHealth:
        async with pool.connection(timeout=float(timeout_seconds)) as conn:
            return await _query_database_health(conn, timeout_seconds)

    try:
        return await asyncio.wait_for(_run(), timeout=float(timeout_seconds))
    except (TimeoutError, PoolTimeout):
        return DatabaseHealth(connected=False, error="database_timeout")
    except (psycopg.Error, OSError):
        return DatabaseHealth(connected=False, error="database_unreachable")


async def probe_database(conninfo: str, timeout_seconds: int = 2) -> DatabaseHealth:
    """Verify live PostgreSQL connectivity and report present ADR-0001 schemas."""
    if not conninfo.strip():
        return DatabaseHealth(connected=False, error="database_not_configured")

    async def _run() -> DatabaseHealth:
        async with await psycopg.AsyncConnection.connect(
            conninfo,
            connect_timeout=timeout_seconds,
        ) as conn:
            return await _query_database_health(conn, timeout_seconds)

    try:
        return await asyncio.wait_for(_run(), timeout=float(timeout_seconds))
    except TimeoutError:
        return DatabaseHealth(connected=False, error="database_timeout")
    except (psycopg.Error, OSError):
        return DatabaseHealth(connected=False, error="database_unreachable")
