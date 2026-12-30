"""Live PG16 integration tests for ``MCPReadClient`` and ``MCPWriteClient`` over Streamable HTTP."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import httpx
import psycopg
import pytest
import respx
from cryptography.fernet import Fernet
from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.api.app import create_app
from finops_agent.config import Settings
from finops_agent.mcp.client import (
    MCPReadClient,
    MCPWriteClient,
    bind_mcp_client_context,
    reset_mcp_client_context,
)
from finops_agent.mcp.context import FinOpsContext
from finops_agent.mcp.redaction import build_vault_session_id
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault
from finops_agent.rag.tokenizer import FinOpsTokenizer

MCP_CONTEXT_SECRET = "a" * 64
PROPOSAL_SECRET = "b" * 64
CHATWOOT_TOKEN = "cw-http-client-test-" + "z" * 16
CHATWOOT_BASE_URL = "http://chatwoot.local"


class _IntegrationEnv(BaseSettings):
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


def _dsn(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


def _settings(env: _IntegrationEnv, *, fernet_key: str) -> Settings:
    kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "POSTGRES_HOST": env.postgres_host,
        "POSTGRES_PORT": env.postgres_port,
        "POSTGRES_DB": env.agent_db,
        "POSTGRES_USER": env.agent_user,
        "POSTGRES_PASSWORD": env.agent_password,
        "MCP_CORE_DB_USER": env.mcp_core_user,
        "MCP_CORE_DB_PASSWORD": env.mcp_core_password,
        "DB_CONNECT_TIMEOUT_SECONDS": 5,
        "MCP_CONTEXT_HMAC_SECRET": SecretStr(MCP_CONTEXT_SECRET),
        "PROPOSAL_HMAC_SECRET": SecretStr(PROPOSAL_SECRET),
        "PII_VAULT_FERNET_KEY": SecretStr(fernet_key),
        "CHATWOOT_BASE_URL": CHATWOOT_BASE_URL,
        "CHATWOOT_SERVICE_TOKEN": SecretStr(CHATWOOT_TOKEN),
        "HITL_L1_MAX_AMOUNT_CENTS": 50_000,
        "HITL_L2_MAX_AMOUNT_CENTS": 500_000,
        "HITL_DAILY_FREQUENCY_LIMIT": 3,
        "HITL_SPLIT_WINDOW_HOURS": 24,
    }
    return Settings(**kwargs)


async def _seed_account_and_job(
    admin_dsn: str,
    *,
    account_id: int,
    conversation_id: int,
    job_id: uuid.UUID,
    core_account_id: str,
    tx_id: str,
    dispute_id: str,
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO audit.agent_jobs (
                job_id, delivery_id, account_id, conversation_id, message_id,
                event_type, status, fencing_epoch, lease_owner, lease_until,
                attempt_count, payload_sha256, redacted_payload
            )
            VALUES (
                %s, %s, %s, %s, %s,
                'message_created', 'running', 1, 'worker-mcp-cli',
                NOW() + INTERVAL '5 minutes', 1, %s, '{}'::jsonb
            )
            """,
            (
                job_id,
                f"deliv-cli-{job_id.hex[:12]}",
                account_id,
                conversation_id,
                int(uuid.uuid4().int % 1_000_000) + 1,
                "e" * 64,
            ),
        )
        await cur.execute(
            """
            INSERT INTO mock_core.accounts (
                core_account_id, chatwoot_account_id, holder_name,
                account_no, card_no, id_card, phone, email,
                currency, balance_cents, ledger_version, status
            )
            VALUES (
                %s, %s, '测试持卡人', '6222021234567890001', '6222021234567890002',
                '11010519491231002X', '13800138000', 'cli@example.com',
                'CNY', 300000, 1, 'active'
            )
            """,
            (core_account_id, account_id),
        )
        await cur.execute(
            """
            INSERT INTO mock_core.transactions (
                transaction_id, core_account_id, chatwoot_account_id,
                tx_type, amount_cents, currency, merchant_name,
                counterparty_name, status, idempotency_key, occurred_at
            )
            VALUES (%s, %s, %s, 'debit', -12000, 'CNY', 'TEST_MERCHANT', '', 'posted', %s, NOW())
            """,
            (tx_id, core_account_id, account_id, f"idem-seed-{tx_id}"),
        )
        await cur.execute(
            """
            INSERT INTO mock_core.disputes (
                dispute_id, core_account_id, transaction_id, chatwoot_account_id,
                reason_code, claimed_amount_cents, status, resolution_note
            )
            VALUES (%s, %s, %s, %s, 'UNAUTHORIZED', 12000, 'open', '')
            """,
            (dispute_id, core_account_id, tx_id, account_id),
        )


async def _cleanup(
    admin_dsn: str,
    *,
    account_id: int,
    core_account_id: str,
    thread_id: str,
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            "DELETE FROM mock_core.disputes WHERE core_account_id = %s", (core_account_id,)
        )
        await cur.execute(
            "DELETE FROM mock_core.transactions WHERE core_account_id = %s", (core_account_id,)
        )
        await cur.execute(
            "DELETE FROM mock_core.accounts WHERE core_account_id = %s", (core_account_id,)
        )
        await cur.execute(
            "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = %s", (account_id,)
        )
        await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (thread_id,))
        await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (thread_id,))
        await cur.execute("DELETE FROM audit.agent_jobs WHERE account_id = %s", (account_id,))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_read_and_write_http_clients_round_trip_with_fresh_hmac() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    fernet_key = Fernet.generate_key().decode("ascii")
    tokenizer = FinOpsTokenizer()
    tokenizer.preload()

    run_tag = uuid.uuid4().hex[:8]
    account_id = int(uuid.uuid4().int % 200_000) + 700_000
    conversation_id = int(uuid.uuid4().int % 500_000) + 50_000
    thread_id = f"conv:{account_id}:{conversation_id}"
    job_id = uuid.uuid4()
    core_account_id = f"ACC-CLI-{run_tag}"
    tx_id = f"TXN-CLI-{run_tag}"
    dispute_id = f"DSP-CLI-{run_tag}"

    now_box = [time.time()]
    observed_ts: list[int] = []

    def _advancing_clock() -> float:
        # Advance clock by 45s per signing call to prove headers are never reused across calls.
        now_box[0] += 45.0
        observed_ts.append(int(now_box[0]))
        return now_box[0]

    # Wait: server checks abs(time.time() - ctx.ts) <= 30, so track distinct real timestamps
    # or pass a synchronized clock to create_app!
    app_clock = lambda: now_box[0]  # noqa: E731

    try:
        await _seed_account_and_job(
            admin_dsn,
            account_id=account_id,
            conversation_id=conversation_id,
            job_id=job_id,
            core_account_id=core_account_id,
            tx_id=tx_id,
            dispute_id=dispute_id,
        )
        app = create_app(
            settings=_settings(env, fernet_key=fernet_key),
            rag_tokenizer=tokenizer,
            preload_tokenizer=False,
            clock=app_clock,
        )
        async with app.router.lifespan_context(app):
            async with app.state.agent_pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT current_user")
                row = await cur.fetchone()
                assert row is not None and str(row[0]) == "agent_app"

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8000"
            ) as client:
                ctx = FinOpsContext(
                    account_id=account_id,
                    conversation_id=conversation_id,
                    thread_id=thread_id,
                    job_id=job_id,
                    fencing_epoch=1,
                    operator_role="agent_worker",
                    clearance_level=1,
                    ts=int(now_box[0]),
                )
                read_client = MCPReadClient(
                    base_url="http://127.0.0.1:8000",
                    hmac_secret=MCP_CONTEXT_SECRET,
                    http_client=client,
                    timeout_seconds=10.0,
                    clock=_advancing_clock,
                )
                write_client = MCPWriteClient(
                    base_url="http://127.0.0.1:8000",
                    hmac_secret=MCP_CONTEXT_SECRET,
                    http_client=client,
                    timeout_seconds=10.0,
                    clock=_advancing_clock,
                )

                token = bind_mcp_client_context(ctx)
                try:
                    acct = await read_client.get_account_summary(core_account_id=core_account_id)
                    assert acct["found"] is True
                    assert acct["account"]["core_account_id"] == core_account_id
                    assert "13800138000" not in json.dumps(acct, ensure_ascii=False)

                    txs = await read_client.list_transactions(
                        core_account_id=core_account_id, limit=5
                    )
                    assert txs["count"] == 1
                    assert txs["transactions"][0]["transaction_id"] == tx_id

                    disputes = await read_client.get_dispute_status(dispute_id=dispute_id)
                    assert disputes["disputes"][0]["dispute_id"] == dispute_id

                    policies = await read_client.search_policies(query="争议调账", top_k=2)
                    assert "chunks" in policies

                    # L1 adjustment succeeds
                    adj_ok = await write_client.issue_dispute_adjustment(
                        idempotency_key=f"idem-l1-{run_tag}",
                        core_account_id=core_account_id,
                        expected_ledger_version=1,
                        amount_cents=10_000,
                        merchant_name="REFUND_SHOP",
                    )
                    assert adj_ok["ok"] is True

                    # L2 adjustment without HITL proposal maps cleanly to 403 HITL_APPROVAL_REQUIRED
                    adj_denied = await write_client.issue_dispute_adjustment(
                        idempotency_key=f"idem-l2-{run_tag}",
                        core_account_id=core_account_id,
                        expected_ledger_version=2,
                        amount_cents=150_000,
                        merchant_name="BIG_SHOP",
                    )
                    assert adj_denied["ok"] is False
                    assert adj_denied["status_code"] == 403
                    assert adj_denied["error_code"] == "HITL_APPROVAL_REQUIRED"

                    # Stale ledger_version maps cleanly to 409
                    adj_conflict = await write_client.issue_dispute_adjustment(
                        idempotency_key=f"idem-stale-{run_tag}",
                        core_account_id=core_account_id,
                        expected_ledger_version=1,
                        amount_cents=5_000,
                        merchant_name="STALE_SHOP",
                    )
                    assert adj_conflict["ok"] is False
                    assert adj_conflict["status_code"] == 409

                    # Schema validation error maps cleanly to 422
                    bad_args = await read_client.list_transactions(
                        core_account_id=core_account_id,
                        limit=999,
                    )
                    assert bad_args["ok"] is False
                    assert bad_args["status_code"] == 422
                    assert bad_args["error_code"] == "VALIDATION_ERROR"

                    # Private note writeback via mocked Chatwoot HTTP
                    with respx.mock(assert_all_mocked=True) as router:
                        router.post(
                            f"{CHATWOOT_BASE_URL}/api/v1/accounts/{account_id}/conversations/{conversation_id}/messages"
                        ).mock(
                            return_value=httpx.Response(
                                200,
                                json={
                                    "id": 7771,
                                    "content": "已核验并记录。",
                                    "private": True,
                                    "message_type": "outgoing",
                                },
                            )
                        )
                        note_res = await write_client.post_private_note(
                            idempotency_key=f"idem-note-{run_tag}",
                            content="已核验并记录。",
                        )
                        assert note_res["ok"] is True
                finally:
                    reset_mcp_client_context(token)

                # Bad HMAC secret returns 403 INVALID_CONTEXT_SIGNATURE via middleware capture
                bad_hmac_client = MCPReadClient(
                    base_url="http://127.0.0.1:8000",
                    hmac_secret="f" * 64,
                    context=ctx,
                    http_client=client,
                    timeout_seconds=10.0,
                    clock=app_clock,
                )
                bad_auth = await bad_hmac_client.get_account_summary(
                    core_account_id=core_account_id
                )
                assert bad_auth["ok"] is False
                assert bad_auth["status_code"] == 403
                assert bad_auth["error_code"] == "INVALID_CONTEXT_SIGNATURE"

                # Every single tool call generated strictly increasing fresh timestamps (> 30s apart)
                assert len(observed_ts) >= 9
                assert len(set(observed_ts)) == len(observed_ts)
                assert max(observed_ts) - min(observed_ts) > 300
    finally:
        # Vault purge helper unused here? Also clean up cleanly under admin.
        _ = build_vault_session_id
        _ = FernetVaultCipher
        _ = PIIVault
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            core_account_id=core_account_id,
            thread_id=thread_id,
        )


@pytest.mark.asyncio
async def test_mcp_http_client_maps_timeout_and_transport_errors() -> None:
    ctx = FinOpsContext(
        account_id=1,
        conversation_id=2,
        thread_id="conv:1:2",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role="agent_worker",
        clearance_level=1,
        ts=int(time.time()),
    )

    class _TimeoutTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("simulated timeout", request=request)

    class _ConnErrorTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("simulated connect error", request=request)

    async with httpx.AsyncClient(
        transport=_TimeoutTransport(), base_url="http://127.0.0.1:8000"
    ) as tc:
        reader = MCPReadClient(
            base_url="http://127.0.0.1:8000",
            hmac_secret=MCP_CONTEXT_SECRET,
            context=ctx,
            http_client=tc,
            timeout_seconds=1.0,
        )
        res_timeout = await reader.get_account_summary(core_account_id="ACC-1")
        assert res_timeout["ok"] is False
        assert res_timeout["status_code"] == 504
        assert res_timeout["error_code"] == "MCP_TIMEOUT"

    async with httpx.AsyncClient(
        transport=_ConnErrorTransport(), base_url="http://127.0.0.1:8000"
    ) as cc:
        writer = MCPWriteClient(
            base_url="http://127.0.0.1:8000",
            hmac_secret=MCP_CONTEXT_SECRET,
            context=ctx,
            http_client=cc,
            timeout_seconds=1.0,
        )
        res_conn = await writer.post_private_note(idempotency_key="k1", content="hello")
        assert res_conn["ok"] is False
        assert res_conn["status_code"] == 503
        assert res_conn["error_code"] == "MCP_TRANSPORT_ERROR"
