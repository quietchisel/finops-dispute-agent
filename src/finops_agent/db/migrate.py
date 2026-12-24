"""Lightweight, versioned, idempotent PostgreSQL SQL migration runner.

Executed exclusively with admin/superuser credentials (e.g. one-shot
``agent-migrate`` service or CI migration step) before unprivileged
``agent_app`` runtime connections start.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_MIGRATION_FILENAME_RE = re.compile(r"^(?P<prefix>\d{4})_[A-Za-z0-9_]+\.sql$")
_ADVISORY_LOCK_KEY = "finops:migrate:audit.schema_migrations"

_ENSURE_MIGRATIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit.schema_migrations (
    version TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
REVOKE ALL ON TABLE audit.schema_migrations FROM PUBLIC;
"""


class MigrationError(RuntimeError):
    """Base error raised by the SQL migration runner."""


class MigrationConfigError(MigrationError):
    """Raised when migration database credentials or paths are missing/invalid."""


class MigrationChecksumMismatchError(MigrationError):
    """Raised when an already-applied migration's local SQL SHA-256 has drifted."""


@dataclass(frozen=True, slots=True)
class MigrationFile:
    """Normalized representation of a versioned ``NNNN_*.sql`` migration file."""

    version: str
    prefix: str
    path: Path
    sql_text: str
    sha256: str


@dataclass(frozen=True, slots=True)
class MigrationReport:
    """Summary of a migration run."""

    applied: tuple[str, ...]
    skipped: tuple[str, ...]


class MigrationSettings(BaseSettings):
    """Admin-only settings for running schema migrations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    migration_database_url: SecretStr = Field(
        default=SecretStr(""),
        alias="MIGRATION_DATABASE_URL",
    )
    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, ge=1, le=65535, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="finops_agent", alias="POSTGRES_DB")
    postgres_superuser: str = Field(default="postgres", alias="POSTGRES_SUPERUSER")
    postgres_superuser_password: SecretStr = Field(
        default=SecretStr(""),
        alias="POSTGRES_SUPERUSER_PASSWORD",
    )
    db_connect_timeout_seconds: int = Field(
        default=5,
        ge=1,
        le=30,
        alias="DB_CONNECT_TIMEOUT_SECONDS",
    )
    migrations_dir: str = Field(default="", alias="MIGRATIONS_DIR")

    def build_conninfo(self) -> str:
        """Build a PostgreSQL conninfo string using admin migration credentials."""
        raw_url = self.migration_database_url.get_secret_value().strip()
        if raw_url:
            return raw_url

        host = self.postgres_host.strip()
        dbname = self.postgres_db.strip()
        user = self.postgres_superuser.strip()
        password = self.postgres_superuser_password.get_secret_value()
        if not (host and dbname and user and password):
            raise MigrationConfigError(
                "Admin migration credentials are incomplete: set MIGRATION_DATABASE_URL "
                "or POSTGRES_HOST/POSTGRES_PORT/POSTGRES_DB/POSTGRES_SUPERUSER/"
                "POSTGRES_SUPERUSER_PASSWORD."
            )

        return make_conninfo(
            host=host,
            port=self.postgres_port,
            dbname=dbname,
            user=user,
            password=password,
            connect_timeout=self.db_connect_timeout_seconds,
        )


def resolve_migrations_dir(
    explicit_dir: Path | None = None,
    settings: MigrationSettings | None = None,
) -> Path:
    """Locate the directory containing ``NNNN_*.sql`` migration scripts."""
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(explicit_dir)
    elif settings is not None and settings.migrations_dir.strip():
        candidates.append(Path(settings.migrations_dir.strip()))
    else:
        candidates.extend(
            [
                Path("/app/migrations"),
                Path(__file__).resolve().parents[3] / "infra" / "postgres" / "migrations",
                Path.cwd() / "infra" / "postgres" / "migrations",
            ]
        )

    for candidate in candidates:
        if candidate.is_dir():
            return candidate

    checked = ", ".join(str(p) for p in candidates)
    raise MigrationConfigError(f"Migrations directory not found (checked: {checked}).")


def discover_migrations(migrations_dir: Path) -> list[MigrationFile]:
    """Load and validate all ``NNNN_*.sql`` files in sorted version order."""
    if not migrations_dir.is_dir():
        raise MigrationConfigError(f"Migrations directory does not exist: {migrations_dir}")

    migrations: list[MigrationFile] = []
    seen_prefixes: dict[str, str] = {}

    for entry in sorted(migrations_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.suffix.lower() != ".sql":
            continue
        match = _MIGRATION_FILENAME_RE.match(entry.name)
        if match is None:
            raise MigrationError(
                f"Invalid migration filename '{entry.name}': expected pattern NNNN_<name>.sql"
            )
        prefix = match.group("prefix")
        if prefix in seen_prefixes:
            raise MigrationError(
                f"Duplicate migration prefix '{prefix}': "
                f"'{seen_prefixes[prefix]}' and '{entry.name}'"
            )
        seen_prefixes[prefix] = entry.name

        raw_text = entry.read_text(encoding="utf-8")
        normalized_sql = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        if not normalized_sql.strip():
            raise MigrationError(f"Migration file '{entry.name}' is empty.")

        digest = hashlib.sha256(normalized_sql.encode("utf-8")).hexdigest()
        migrations.append(
            MigrationFile(
                version=entry.stem,
                prefix=prefix,
                path=entry,
                sql_text=normalized_sql,
                sha256=digest,
            )
        )

    return migrations


def run_migrations(
    *,
    conninfo: str | None = None,
    migrations_dir: Path | None = None,
    settings: MigrationSettings | None = None,
) -> MigrationReport:
    """Apply all pending SQL migrations transactionally and verify applied checksums."""
    resolved_settings = settings or MigrationSettings()
    resolved_conninfo = conninfo if conninfo is not None else resolved_settings.build_conninfo()
    resolved_dir = resolve_migrations_dir(explicit_dir=migrations_dir, settings=resolved_settings)
    migrations = discover_migrations(resolved_dir)

    applied: list[str] = []
    skipped: list[str] = []

    with psycopg.connect(resolved_conninfo, autocommit=False) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtextextended(%s, 0))", (_ADVISORY_LOCK_KEY,))
        conn.commit()
        try:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(_ENSURE_MIGRATIONS_TABLE_SQL)

            for migration in migrations:
                with conn.transaction(), conn.cursor() as cur:
                    cur.execute(
                        "SELECT sha256 FROM audit.schema_migrations WHERE version = %s",
                        (migration.version,),
                    )
                    existing = cur.fetchone()
                    if existing is not None:
                        existing_sha256 = str(existing[0])
                        if existing_sha256 != migration.sha256:
                            raise MigrationChecksumMismatchError(
                                f"Migration '{migration.version}' checksum mismatch: "
                                f"database has {existing_sha256}, local file has "
                                f"{migration.sha256}."
                            )
                        skipped.append(migration.version)
                        logger.info("Skipping already-applied migration %s", migration.version)
                        continue

                    # Pass UTF-8 bytes so psycopg executes multi-statement DDL scripts cleanly.
                    cur.execute(migration.sql_text.encode("utf-8"))
                    cur.execute(
                        "INSERT INTO audit.schema_migrations (version, sha256) VALUES (%s, %s)",
                        (migration.version, migration.sha256),
                    )
                    applied.append(migration.version)
                    logger.info("Applied migration %s (%s)", migration.version, migration.sha256)
        finally:
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT pg_advisory_unlock(hashtextextended(%s, 0))",
                        (_ADVISORY_LOCK_KEY,),
                    )
                conn.commit()
            except psycopg.Error:
                logger.warning("Failed to release migration advisory lock cleanly")

    return MigrationReport(applied=tuple(applied), skipped=tuple(skipped))


def main() -> int:
    """CLI entry point for ``python -m finops_agent.db.migrate``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        report = run_migrations()
    except (MigrationError, psycopg.Error) as exc:
        logger.error("Migration failed: %s", exc)
        return 1

    logger.info(
        "Migrations complete: applied=%d (%s), skipped=%d (%s)",
        len(report.applied),
        ", ".join(report.applied) or "none",
        len(report.skipped),
        ", ".join(report.skipped) or "none",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
