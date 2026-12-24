"""Live PG16 integration tests for SQL migrations, table privileges, and PIIVault."""

from __future__ import annotations

import asyncio
import shutil
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg import sql
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.db.migrate import (
    MigrationChecksumMismatchError,
    resolve_migrations_dir,
    run_migrations,
)
from finops_agent.privacy import FernetVaultCipher, PIIVault

VALID_ID_CARD = "11010519491231002X"
VALID_BANK_CARD = "6222-0202-0011-2233-453"
VALID_BANK_CARD_PLAIN = "6222020200112233453"


class _IntegrationEnv(BaseSettings):
    """Test-only settings loader reading CI env vars or local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    postgres_host: str = Field(default="127.0.0.1", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    agent_db: str = Field(default="finops_agent", alias="POSTGRES_DB")
    superuser: str = Field(default="postgres", alias="POSTGRES_SUPERUSER")
    superuser_password: SecretStr = Field(
        default=SecretStr(""), alias="POSTGRES_SUPERUSER_PASSWORD"
    )
    agent_user: str = Field(default="agent_app", alias="POSTGRES_USER")
    agent_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")
    mcp_core_user: str = Field(default="mcp_core_app", alias="MCP_CORE_DB_USER")
    mcp_core_password: SecretStr = Field(default=SecretStr(""), alias="MCP_CORE_DB_PASSWORD")


def _conninfo(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


@pytest.mark.integration
def test_migrations_double_run_idempotency_and_checksum_drift_detection(
    tmp_path: Path,
) -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    migrations_dir = resolve_migrations_dir()

    first_report = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)
    second_report = run_migrations(conninfo=admin_dsn, migrations_dir=migrations_dir)

    assert "0001_audit_core_and_pii_vault" in (first_report.applied + first_report.skipped)
    assert second_report.applied == ()
    assert "0001_audit_core_and_pii_vault" in second_report.skipped

    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT tablename, tableowner
            FROM pg_tables
            WHERE schemaname = 'audit'
              AND tablename IN ('schema_migrations', 'agent_jobs', 'audit_events', 'pii_vault')
            ORDER BY tablename
            """
        )
        owners = dict(cur.fetchall())
        assert owners == {
            "agent_jobs": env.superuser,
            "audit_events": env.superuser,
            "pii_vault": env.superuser,
            "schema_migrations": env.superuser,
        }

    # Verify checksum drift detection fails fast without mutating DB state.
    tampered_dir = tmp_path / "tampered_migrations"
    tampered_dir.mkdir()
    src_sql = migrations_dir / "0001_audit_core_and_pii_vault.sql"
    dst_sql = tampered_dir / "0001_audit_core_and_pii_vault.sql"
    shutil.copyfile(src_sql, dst_sql)
    dst_sql.write_text(
        dst_sql.read_text(encoding="utf-8") + "\n-- checksum drift probe\n",
        encoding="utf-8",
    )

    with pytest.raises(MigrationChecksumMismatchError, match="checksum mismatch"):
        run_migrations(conninfo=admin_dsn, migrations_dir=tampered_dir)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_asymmetric_table_privileges_enforced_for_agent_app_and_mcp_core_app() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    mcp_dsn = _conninfo(
        env,
        user=env.mcp_core_user,
        password=env.mcp_core_password.get_secret_value(),
    )

    delivery_id = f"priv-test-{uuid.uuid4()}"
    session_id = f"priv-session-{uuid.uuid4()}"
    job_id: uuid.UUID | None = None
    event_id: uuid.UUID | None = None

    try:
        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
            # 1. audit.schema_migrations: agent_app blocked from SELECT and INSERT
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute("SELECT version FROM audit.schema_migrations")

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "INSERT INTO audit.schema_migrations (version, sha256) VALUES (%s, %s)",
                        ("9999_probe", "0" * 64),
                    )

            # 2. audit.agent_jobs: SELECT/INSERT/UPDATE allowed; DELETE blocked
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.agent_jobs (
                        delivery_id, account_id, conversation_id, message_id,
                        event_type, status, payload_sha256
                    )
                    VALUES (%s, 1, 900001, 101, 'message_created', 'queued', %s)
                    RETURNING job_id
                    """,
                    (delivery_id, "a" * 64),
                )
                row = await cur.fetchone()
                assert row is not None
                job_id = row[0]

                await cur.execute(
                    "SELECT status FROM audit.agent_jobs WHERE job_id = %s",
                    (job_id,),
                )
                assert await cur.fetchone() == ("queued",)

                await cur.execute(
                    "UPDATE audit.agent_jobs SET attempt_count = 1 WHERE job_id = %s",
                    (job_id,),
                )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM audit.agent_jobs WHERE job_id = %s",
                        (job_id,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute("TRUNCATE TABLE audit.agent_jobs")

            # 3. audit.audit_events: append-only (SELECT/INSERT allowed; UPDATE/DELETE blocked)
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.audit_events (
                        job_id, trace_id, thread_id, event_type, actor, payload
                    )
                    VALUES (%s, 'trace-1', 'thread-1', 'webhook_enqueued', 'api', '{}'::jsonb)
                    RETURNING event_id
                    """,
                    (job_id,),
                )
                ev_row = await cur.fetchone()
                assert ev_row is not None
                event_id = ev_row[0]

                await cur.execute(
                    "SELECT event_type FROM audit.audit_events WHERE event_id = %s",
                    (event_id,),
                )
                assert await cur.fetchone() == ("webhook_enqueued",)

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "UPDATE audit.audit_events SET actor = 'tampered' WHERE event_id = %s",
                        (event_id,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute(
                        "DELETE FROM audit.audit_events WHERE event_id = %s",
                        (event_id,),
                    )

            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                async with conn.cursor() as cur:
                    await cur.execute("TRUNCATE TABLE audit.audit_events")

            # 4. audit.pii_vault: full DML (SELECT/INSERT/UPDATE/DELETE) allowed
            expires_at = datetime.now(UTC) + timedelta(hours=1)
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.pii_vault (
                        session_id, placeholder, pii_type, value_hmac, ciphertext, expires_at
                    )
                    VALUES (%s, 'PII:PHONE_1', 'PHONE', %s, 'enc-v1', %s)
                    """,
                    (session_id, "b" * 64, expires_at),
                )
                await cur.execute(
                    "SELECT ciphertext FROM audit.pii_vault WHERE session_id = %s",
                    (session_id,),
                )
                assert await cur.fetchone() == ("enc-v1",)

                await cur.execute(
                    "UPDATE audit.pii_vault SET ciphertext = 'enc-v2' WHERE session_id = %s",
                    (session_id,),
                )
                await cur.execute(
                    "DELETE FROM audit.pii_vault WHERE session_id = %s",
                    (session_id,),
                )
                assert cur.rowcount == 1

        # 5. mcp_core_app explicitly blocked from all audit tables
        async with await psycopg.AsyncConnection.connect(mcp_dsn, autocommit=True) as mcp_conn:
            for table_name in (
                "schema_migrations",
                "agent_jobs",
                "audit_events",
                "pii_vault",
            ):
                query = sql.SQL("SELECT 1 FROM {}.{} LIMIT 1").format(
                    sql.Identifier("audit"),
                    sql.Identifier(table_name),
                )
                with pytest.raises(psycopg.errors.InsufficientPrivilege):
                    async with mcp_conn.cursor() as cur:
                        await cur.execute(query)
    finally:
        # Clean up append-only/no-delete test records using admin credentials
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            if event_id is not None:
                await cur.execute(
                    "DELETE FROM audit.audit_events WHERE event_id = %s",
                    (event_id,),
                )
            if job_id is not None:
                await cur.execute(
                    "DELETE FROM audit.agent_jobs WHERE job_id = %s",
                    (job_id,),
                )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_active_conversation_partial_unique_index_enforces_serialization() -> None:
    env = _IntegrationEnv()
    admin_dsn = _conninfo(
        env,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
    )
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    conversation_id = int(uuid.uuid4().int % 1_000_000_000) + 10_000
    delivery_a = f"conv-a-{uuid.uuid4()}"
    delivery_b = f"conv-b-{uuid.uuid4()}"

    try:
        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
            async with conn.cursor() as cur:
                # Multiple queued jobs for the same conversation are permitted.
                await cur.execute(
                    """
                    INSERT INTO audit.agent_jobs (
                        delivery_id, account_id, conversation_id, message_id,
                        event_type, status, payload_sha256
                    )
                    VALUES
                        (%s, 1, %s, 1, 'message_created', 'queued', %s),
                        (%s, 1, %s, 2, 'message_created', 'queued', %s)
                    """,
                    (delivery_a, conversation_id, "c" * 64, delivery_b, conversation_id, "d" * 64),
                )

                # Running status without lease_owner/lease_until MUST violate CHECK invariant.
                with pytest.raises(psycopg.errors.CheckViolation):
                    await cur.execute(
                        """
                        UPDATE audit.agent_jobs
                        SET status = 'running', fencing_epoch = fencing_epoch + 1
                        WHERE delivery_id = %s
                        """,
                        (delivery_a,),
                    )

                # Claim first job into 'running' with valid lease fields
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'running',
                        lease_owner = 'worker-idx-test',
                        lease_until = NOW() + INTERVAL '60 seconds',
                        fencing_epoch = fencing_epoch + 1
                    WHERE delivery_id = %s
                    """,
                    (delivery_a,),
                )

            # Second simultaneous 'running' row for same (account_id, conversation_id) MUST fail
            with pytest.raises(psycopg.errors.UniqueViolation) as exc_info:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        UPDATE audit.agent_jobs
                        SET status = 'running',
                            lease_owner = 'worker-idx-test-2',
                            lease_until = NOW() + INTERVAL '60 seconds',
                            fencing_epoch = fencing_epoch + 1
                        WHERE delivery_id = %s
                        """,
                        (delivery_b,),
                    )
            assert exc_info.value.diag.constraint_name == "uq_agent_jobs_active_conversation"

            # Completing first job allows second job to become 'running'
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'completed', lease_owner = NULL, lease_until = NULL
                    WHERE delivery_id = %s
                    """,
                    (delivery_a,),
                )
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET status = 'running',
                        lease_owner = 'worker-idx-test-2',
                        lease_until = NOW() + INTERVAL '60 seconds',
                        fencing_epoch = fencing_epoch + 1
                    WHERE delivery_id = %s
                    """,
                    (delivery_b,),
                )
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE delivery_id = ANY(%s)",
                ([delivery_a, delivery_b],),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pii_vault_end_to_end_encryption_detokenize_and_physical_purge() -> None:
    env = _IntegrationEnv()
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    fernet_key = Fernet.generate_key().decode("ascii")
    vault = PIIVault(cipher=FernetVaultCipher(fernet_key), ttl_hours=24)

    session_id = f"vault-e2e-{uuid.uuid4()}"
    fw_colon = "\uff1a"
    fw_comma = "\uff0c"
    original_text = (
        f"客户{fw_colon}张三{fw_comma}身份证 {VALID_ID_CARD}{fw_comma}"
        f"卡号 {VALID_BANK_CARD}{fw_comma}"
        f"资金账号{fw_colon}6210123456789012{fw_comma}手机 138 0013 8000{fw_comma}"
        f"邮箱 zhangsan@example.com{fw_comma}流水 TXN2026122400012345。"
    )
    now = datetime.now(UTC)

    async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
        try:
            first = await vault.redact_and_store(
                conn,
                session_id,
                original_text,
                known_names=["张三"],
                now=now,
            )

            assert "PII:PERSON_1" in first.redacted_text
            assert "PII:ID_CARD_1" in first.redacted_text
            assert "PII:BANK_CARD_1" in first.redacted_text
            assert "PII:ACCT_NO_1" in first.redacted_text
            assert "PII:PHONE_1" in first.redacted_text
            assert "PII:EMAIL_1" in first.redacted_text
            assert "TXN2026122400012345" in first.redacted_text

            # Verify zero plaintext in stored value_hmac and ciphertext columns
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT placeholder, pii_type, value_hmac, ciphertext
                    FROM audit.pii_vault
                    WHERE session_id = %s
                    """,
                    (session_id,),
                )
                stored_rows = await cur.fetchall()
            assert len(stored_rows) == 6
            for _placeholder, _pii_type, value_hmac, ciphertext in stored_rows:
                combined = f"{value_hmac} {ciphertext}"
                for secret in (
                    "张三",
                    VALID_ID_CARD,
                    VALID_BANK_CARD,
                    VALID_BANK_CARD_PLAIN,
                    "6210123456789012",
                    "13800138000",
                    "138 0013 8000",
                    "zhangsan@example.com",
                ):
                    assert secret not in combined

            # Deterministic reuse on normalized obfuscated repeat within same session
            repeat = await vault.redact_and_store(
                conn,
                session_id,
                f"再次核对手机 +86-138-0013-8000 和卡号 {VALID_BANK_CARD_PLAIN}",
                now=now,
            )
            assert repeat.redacted_text == "再次核对手机 PII:PHONE_1 和卡号 PII:BANK_CARD_1"

            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                    (session_id,),
                )
                count_row = await cur.fetchone()
                assert count_row == (6,)

            # Detokenize recovers exact original text while unexpired
            restored = await vault.detokenize(conn, session_id, first.redacted_text, now=now)
            assert restored == original_text

            # Expired rows fail closed on detokenize and are physically purged
            after_expiry = now + timedelta(hours=25)
            expired_detok = await vault.detokenize(
                conn,
                session_id,
                first.redacted_text,
                now=after_expiry,
            )
            assert expired_detok == first.redacted_text

            deleted = await vault.purge_expired(conn, now=after_expiry)
            assert deleted >= 6

            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.pii_vault WHERE session_id = %s",
                    (session_id,),
                )
                remaining_row = await cur.fetchone()
                assert remaining_row == (0,)
        finally:
            await vault.purge_session(conn, session_id)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pii_vault_detokenize_underscore_adjacent_and_index_1_vs_10_and_purge_race() -> None:
    env = _IntegrationEnv()
    agent_dsn = _conninfo(
        env,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
    )
    fernet_key = Fernet.generate_key().decode("ascii")
    vault = PIIVault(cipher=FernetVaultCipher(fernet_key), ttl_hours=1)
    session_id = f"vault-detok-race-{uuid.uuid4()}"
    now = datetime.now(UTC)

    async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
        try:
            # Insert 10 distinct phone numbers to verify PII:PHONE_1 vs PII:PHONE_10 detokenization.
            phones = [f"138001380{idx:02d}" for idx in range(1, 11)]
            placeholders: list[str] = []
            for phone in phones:
                res = await vault.redact_and_store(conn, session_id, f"phone {phone}", now=now)
                placeholders.append(next(iter(res.placeholder_types)))

            assert placeholders[0] == "PII:PHONE_1"
            assert placeholders[9] == "PII:PHONE_10"

            combined = f"tel_{placeholders[0]} and _{placeholders[9]}_"
            restored = await vault.detokenize(conn, session_id, combined, now=now)
            assert restored == f"tel_{phones[0]} and _{phones[9]}_"

            # Race purge_expired against redact_and_store on an already-expired row:
            # redact_and_store must NEVER return a phantom placeholder missing from audit.pii_vault.
            expired_session = f"vault-purge-race-{uuid.uuid4()}"
            past = now - timedelta(hours=2)
            try:
                await vault.redact_and_store(
                    conn,
                    expired_session,
                    f"身份证 {VALID_ID_CARD}",
                    ttl_hours=1,
                    now=past,
                )

                async with (
                    await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn_a,
                    await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn_b,
                ):
                    _purged, fresh = await asyncio.gather(
                        vault.purge_expired(conn_a, now=now),
                        vault.redact_and_store(
                            conn_b,
                            expired_session,
                            f"身份证 {VALID_ID_CARD}",
                            ttl_hours=24,
                            now=now,
                        ),
                    )

                assert "PII:ID_CARD_1" in fresh.redacted_text
                restored_after_race = await vault.detokenize(
                    conn,
                    expired_session,
                    fresh.redacted_text,
                    now=now,
                )
                assert restored_after_race == f"身份证 {VALID_ID_CARD}"
            finally:
                await vault.purge_session(conn, expired_session)
        finally:
            await vault.purge_session(conn, session_id)
