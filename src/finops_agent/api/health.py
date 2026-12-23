"""Database health probe and response schemas for /healthz."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal

import psycopg
from pydantic import BaseModel, Field

EXPECTED_SCHEMAS: tuple[str, ...] = ("audit", "langgraph", "mock_core", "rag")


class DatabaseHealth(BaseModel):
    """Structured PostgreSQL connectivity status."""

    connected: bool
    database: str | None = None
    schemas: list[str] = Field(default_factory=list)
    error: str | None = None


class HealthResponse(BaseModel):
    """Structured /healthz response payload."""

    status: Literal["ok", "degraded"]
    service: str = "finops-dispute-agent"
    environment: str
    database: DatabaseHealth


DatabaseProbe = Callable[[], Awaitable[DatabaseHealth]]


async def probe_database(database_url: str, timeout_seconds: int = 3) -> DatabaseHealth:
    """Verify live PostgreSQL connectivity and report present ADR-0001 schemas."""
    if not database_url.strip():
        return DatabaseHealth(connected=False, error="DATABASE_URL is not configured")

    try:
        async with (
            await psycopg.AsyncConnection.connect(
                database_url,
                connect_timeout=timeout_seconds,
            ) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute("SELECT current_database()")
            row = await cur.fetchone()
            db_name = str(row[0]) if row is not None else None

            await cur.execute(
                """
                SELECT schema_name
                FROM information_schema.schemata
                WHERE schema_name = ANY(%s)
                ORDER BY schema_name
                """,
                (list(EXPECTED_SCHEMAS),),
            )
            schema_rows = await cur.fetchall()
            schemas = [str(item[0]) for item in schema_rows]

        return DatabaseHealth(connected=True, database=db_name, schemas=schemas)
    except psycopg.Error as exc:
        return DatabaseHealth(connected=False, error=type(exc).__name__)
    except OSError as exc:
        return DatabaseHealth(connected=False, error=type(exc).__name__)
