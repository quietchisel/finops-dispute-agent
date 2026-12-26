"""Live PG16 end-to-end integration tests for dual MCP Streamable-HTTP gateways.

Exercises the real FastAPI lifespan (dual ``agent_app`` + ``mcp_core_app`` pools
and stateless MCP session managers) via ``httpx.ASGITransport`` + ``respx`` with
zero external network calls.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx
import psycopg
import pytest
import respx
from cryptography.fernet import Fernet
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

import finops_agent.mcp.servers as mcp_servers_module
from finops_agent.api.app import create_app
from finops_agent.config import Settings
from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.mcp.context import (
    FinOpsContext,
    bind_finops_context,
    build_finops_context_headers,
    reset_finops_context,
)
from finops_agent.mcp.core_banking import CoreBankingAdapter
from finops_agent.mcp.governance import (
    HITLApprovalRequiredError,
    classify_adjustment_risk,
    compute_proposal_hash,
    verify_and_consume_hitl_proposal,
)
from finops_agent.mcp.redaction import build_vault_session_id
from finops_agent.mcp.servers import build_write_mcp_server
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault
from finops_agent.rag.tokenizer import FinOpsTokenizer

MCP_CONTEXT_SECRET = "a" * 64
PROPOSAL_SECRET = "b" * 64
CHATWOOT_TOKEN = "test-cw-token-" + "x" * 24
CHATWOOT_BASE_URL = "http://chatwoot.local"


class _IntegrationEnv(BaseSettings):
    """Test-only loader reading CI env vars or local .env."""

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


def _build_app_settings(env: _IntegrationEnv, *, fernet_key: str) -> Settings:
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


async def _mcp_call_tool(
    client: httpx.AsyncClient,
    *,
    endpoint: str,
    ctx: FinOpsContext,
    tool_name: str,
    arguments: dict[str, Any],
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], bool]:
    headers = {
        "Accept": "application/json, text/event-stream",
        **build_finops_context_headers(ctx, MCP_CONTEXT_SECRET),
        **(extra_headers or {}),
    }
    response = await client.post(
        endpoint,
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
    )
    if response.status_code != 200:
        return response.status_code, response.json(), True

    rpc_body = response.json()
    result = rpc_body["result"]
    is_error = bool(result.get("isError", False))
    text_block = result["content"][0]["text"]
    return 200, json.loads(text_block), is_error


async def _seed_active_job(
    admin_dsn: str,
    *,
    job_id: uuid.UUID,
    account_id: int,
    conversation_id: int,
    fencing_epoch: int = 1,
    lease_delta_seconds: int = 300,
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
                'message_created', 'running', %s, 'worker-itest',
                NOW() + make_interval(secs => %s),
                1, %s, '{}'::jsonb
            )
            """,
            (
                job_id,
                f"deliv-mcp-{job_id.hex[:12]}",
                account_id,
                conversation_id,
                int(uuid.uuid4().int % 1_000_000) + 1,
                fencing_epoch,
                lease_delta_seconds,
                "f" * 64,
            ),
        )


async def _seed_ephemeral_account(
    admin_dsn: str,
    *,
    core_account_id: str,
    chatwoot_account_id: int,
    holder_name: str,
    card_no: str,
    account_no: str,
    balance_cents: int,
    status: str = "active",
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO mock_core.accounts (
                core_account_id, chatwoot_account_id, holder_name,
                account_no, card_no, id_card, phone, email,
                currency, balance_cents, ledger_version, status
            )
            VALUES (
                %s, %s, %s, %s, %s,
                '11010519491231002X', '13800138000', 'holder@example.com',
                'CNY', %s, 1, %s
            )
            """,
            (
                core_account_id,
                chatwoot_account_id,
                holder_name,
                account_no,
                card_no,
                balance_cents,
                status,
            ),
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_read_mcp_gateway_end_to_end_vault_bridge_acl_and_redaction() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    cipher = FernetVaultCipher(fernet_key)
    vault = PIIVault(cipher=cipher, ttl_hours=72)
    tokenizer = FinOpsTokenizer()
    tokenizer.preload()

    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 10_000
    job_id = uuid.uuid4()
    acc_101 = f"ACC-MCP-101-{run_tag}"
    acc_202 = f"ACC-MCP-202-{run_tag}"
    tx_101 = f"TXN-MCP-101-{run_tag}"
    dsp_101 = f"DSP-MCP-101-{run_tag}"
    dsp_202 = f"DSP-MCP-202-{run_tag}"
    shared_card = "6222020200112233453"
    acct_no_101 = f"6210101{run_tag}"
    acct_no_202 = f"6210202{run_tag}"
    chunk_101_l1 = f"CHK-MCP-101-L1-{run_tag}"
    chunk_101_l2 = f"CHK-MCP-101-L2-{run_tag}"
    chunk_202_l1 = f"CHK-MCP-202-L1-{run_tag}"
    session_id = build_vault_session_id(101, conv_id)

    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_101,
        chatwoot_account_id=101,
        holder_name="张伟",
        card_no=shared_card,
        account_no=acct_no_101,
        balance_cents=350_000,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_202,
        chatwoot_account_id=202,
        holder_name="李敏",
        card_no=shared_card,
        account_no=acct_no_202,
        balance_cents=999_000,
    )

    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
        admin_conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO mock_core.transactions (
                transaction_id, core_account_id, chatwoot_account_id,
                tx_type, amount_cents, currency, merchant_name,
                counterparty_name, status, occurred_at
            )
            VALUES (%s, %s, 101, 'debit', -25000, 'CNY', '跨境商户A', '赵强', 'posted', NOW())
            """,
            (tx_101, acc_101),
        )
        await cur.execute(
            """
            INSERT INTO mock_core.disputes (
                dispute_id, core_account_id, transaction_id, chatwoot_account_id,
                reason_code, claimed_amount_cents, status, resolution_note
            )
            VALUES
                (%s, %s, %s, 101, 'UNAUTHORIZED_CHARGE', 25000, 'open', '客户手机 13800138000 核实中'),
                (%s, %s, NULL, 202, 'MERCHANT_DISPUTE', 88000, 'open', '租户202工单')
            """,
            (dsp_101, acc_101, tx_101, dsp_202, acc_202),
        )

        # Seed FTS policy chunks across tenants and clearance levels
        zero_vec = "[" + ",".join(["0.001"] * 1024) + "]"
        for cid, tenant_id, clearance, content in (
            (chunk_101_l1, 101, 1, f"跨境盗刷争议退款规则 {run_tag} 普通客服可读条款"),
            (chunk_101_l2, 101, 2, f"跨境盗刷争议退款规则 {run_tag} 高密级风控内部阈值"),
            (chunk_202_l1, 202, 1, f"跨境盗刷争议退款规则 {run_tag} 租户202专享条款"),
        ):
            tokens = tokenizer.tokenize_for_fts(content)
            await cur.execute(
                """
                INSERT INTO rag.policy_chunks (
                    chunk_id, doc_id, policy_version, effective_from,
                    account_id, clearance_level, is_active, content,
                    tokenized_content, embedding
                )
                VALUES (
                    %s, %s, 'v1', NOW() - interval '1 day',
                    %s, %s, TRUE, %s, %s, %s::public.vector
                )
                """,
                (cid, f"DOC-{run_tag}", tenant_id, clearance, content, tokens, zero_vec),
            )

    # Vault hyphenated card number for tenant 101 conversation
    hyphenated_card = f"{shared_card[:4]}-{shared_card[4:8]}-{shared_card[8:]}"
    async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn:
        redacted_in = await vault.redact_and_store(
            agent_conn,
            session_id,
            f"请查询我的银行卡 {hyphenated_card}",
        )
        assert "PII:BANK_CARD_1" in redacted_in.redacted_text

    ctx_101 = FinOpsContext(
        account_id=101,
        conversation_id=conv_id,
        thread_id=session_id,
        job_id=job_id,
        fencing_epoch=1,
        operator_role="agent_worker",
        clearance_level=1,
        ts=int(time.time()),
    )

    app = create_app(
        settings=_build_app_settings(env, fernet_key=fernet_key),
        rag_tokenizer=tokenizer,
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. search_policies injects account_id=101 and clearance=1 from verified header
                status_code, pol_data, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="search_policies",
                    arguments={"query": f"跨境盗刷争议退款规则 {run_tag}", "top_k": 5},
                )
                assert status_code == 200
                assert is_err is False
                returned_ids = {c["chunk_id"] for c in pol_data["chunks"]}
                assert chunk_101_l1 in returned_ids
                assert chunk_101_l2 not in returned_ids
                assert chunk_202_l1 not in returned_ids

                # Extra LLM-supplied account_id rejected by extra="forbid"
                _, extra_err, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="search_policies",
                    arguments={"query": "退款", "account_id": 202},
                )
                assert is_err is True
                assert extra_err["status_code"] == 422
                assert extra_err["extra_fields"] == ["account_id"]

                # 2. get_account_summary resolves PII:BANK_CARD_1 via vault bridge, scoped to 101
                _, acc_data, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="get_account_summary",
                    arguments={"card_token": "PII:BANK_CARD_1"},
                )
                assert is_err is False
                assert acc_data["found"] is True
                assert acc_data["account"]["core_account_id"] == acc_101
                assert acc_data["account"]["card_no"] == "PII:BANK_CARD_1"
                serialized_acc = json.dumps(acc_data, ensure_ascii=False)
                for raw_secret in (
                    "张伟",
                    shared_card,
                    acct_no_101,
                    "11010519491231002X",
                    "13800138000",
                    "holder@example.com",
                ):
                    assert raw_secret not in serialized_acc

                # Raw plaintext card_token and blank-canonical "---" rejected with 422 INVALID_PII_TOKEN
                for bad_card_arg in (shared_card, "---", "PII:BANK_CARD_99"):
                    _, bad_tok_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/read",
                        ctx=ctx_101,
                        tool_name="get_account_summary",
                        arguments={"card_token": bad_card_arg},
                    )
                    assert is_err is True
                    assert bad_tok_resp["status_code"] == 422
                    assert bad_tok_resp["error_code"] == "INVALID_PII_TOKEN"
                    assert shared_card not in json.dumps(bad_tok_resp)

                # Tenant override check: tenant 101 cannot read tenant 202's core_account_id
                _, cross_acc, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="get_account_summary",
                    arguments={"core_account_id": acc_202},
                )
                assert is_err is False
                assert cross_acc == {"found": False, "account": None}

                # 3. list_transactions: limit=20 ok (redacts counterparty_name), limit=21 rejected
                _, tx_data, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="list_transactions",
                    arguments={"core_account_id": acc_101, "limit": 20},
                )
                assert is_err is False
                assert tx_data["count"] == 1
                assert "赵强" not in json.dumps(tx_data, ensure_ascii=False)

                _, tx_bad, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="list_transactions",
                    arguments={"core_account_id": acc_101, "limit": 21},
                )
                assert is_err is True
                assert tx_bad["status_code"] == 422
                assert tx_bad["error_code"] == "VALIDATION_ERROR"

                # 4. get_dispute_status: tenant 101 readable & scrubbed; tenant 202 isolated
                _, dsp_data, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="get_dispute_status",
                    arguments={"dispute_id": dsp_101},
                )
                assert is_err is False
                assert dsp_data["count"] == 1
                assert "13800138000" not in json.dumps(dsp_data, ensure_ascii=False)

                _, dsp_cross, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/read",
                    ctx=ctx_101,
                    tool_name="get_dispute_status",
                    arguments={"dispute_id": dsp_202},
                )
                assert is_err is False
                assert dsp_cross["count"] == 0
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)",
                ([chunk_101_l1, chunk_101_l2, chunk_202_l1],),
            )
            await cur.execute(
                "DELETE FROM mock_core.disputes WHERE dispute_id = ANY(%s)",
                ([dsp_101, dsp_202],),
            )
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
                ([acc_101, acc_202],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([acc_101, acc_202],),
            )
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_write_mcp_gateway_five_gate_governance_hitl_and_chatwoot_writeback() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 100_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    expired_job_id = uuid.uuid4()

    active_acc = f"ACC-W-ACT-{run_tag}"
    frozen_acc = f"ACC-W-FRZ-{run_tag}"
    closed_acc = f"ACC-W-CLS-{run_tag}"
    l3_adj_proposal_id = uuid.uuid4()
    l3_unfreeze_proposal_id = uuid.uuid4()

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=2,
        lease_delta_seconds=600,
    )
    await _seed_active_job(
        admin_dsn,
        job_id=expired_job_id,
        account_id=101,
        conversation_id=conv_id + 1,
        fencing_epoch=1,
        lease_delta_seconds=-60,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=active_acc,
        chatwoot_account_id=101,
        holder_name="王强",
        card_no=f"62228801{run_tag}",
        account_no=f"62108801{run_tag}",
        balance_cents=1_000_000,
        status="active",
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=frozen_acc,
        chatwoot_account_id=101,
        holder_name="周明",
        card_no=f"62228802{run_tag}",
        account_no=f"62108802{run_tag}",
        balance_cents=500_000,
        status="frozen",
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=closed_acc,
        chatwoot_account_id=101,
        holder_name="赵丽",
        card_no=f"62228803{run_tag}",
        account_no=f"62108803{run_tag}",
        balance_cents=0,
        status="closed",
    )

    def _ctx(
        *, fencing_epoch: int = 2, target_job_id: uuid.UUID = job_id, cid: int = conv_id
    ) -> FinOpsContext:
        return FinOpsContext(
            account_id=101,
            conversation_id=cid,
            thread_id=f"conv:101:{cid}",
            job_id=target_job_id,
            fencing_epoch=fencing_epoch,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    app = create_app(
        settings=_build_app_settings(env, fernet_key=fernet_key),
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # --------------------------------------------------------------
                # 1. Hot emergency stop blocks write and logs mcp.emergency_stop
                # --------------------------------------------------------------
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        "UPDATE audit.system_controls SET value_bool = TRUE WHERE key = 'emergency_stop'"
                    )

                try:
                    _, stop_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments={
                            "idempotency_key": f"stop-{run_tag}",
                            "core_account_id": active_acc,
                            "expected_ledger_version": 1,
                            "amount_cents": 10_000,
                            "merchant_name": "Emergency Test",
                        },
                    )
                    assert is_err is True
                    assert stop_resp["status_code"] == 503
                    assert stop_resp["error_code"] == "EMERGENCY_STOP"
                finally:
                    async with (
                        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                        conn.cursor() as cur,
                    ):
                        await cur.execute(
                            "UPDATE audit.system_controls SET value_bool = FALSE WHERE key = 'emergency_stop'"
                        )

                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        SELECT COUNT(*)
                        FROM audit.audit_events
                        WHERE thread_id = %s AND event_type = 'mcp.emergency_stop'
                        """,
                        (session_id,),
                    )
                    row = await cur.fetchone()
                    assert row is not None and int(row[0]) >= 1

                # --------------------------------------------------------------
                # 2. Mismatched fencing_epoch & expired lease blocked (403)
                # --------------------------------------------------------------
                _, stale_epoch_resp, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(fencing_epoch=999),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"stale-epoch-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 1,
                        "amount_cents": 10_000,
                        "merchant_name": "Stale Epoch",
                    },
                )
                assert is_err is True
                assert stale_epoch_resp["status_code"] == 403
                assert stale_epoch_resp["error_code"] == "FENCING_EPOCH_EXPIRED"

                _, expired_lease_resp, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(fencing_epoch=1, target_job_id=expired_job_id, cid=conv_id + 1),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"expired-lease-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 1,
                        "amount_cents": 10_000,
                        "merchant_name": "Expired Lease",
                    },
                )
                assert is_err is True
                assert expired_lease_resp["status_code"] == 403
                assert expired_lease_resp["error_code"] == "FENCING_EPOCH_EXPIRED"

                # --------------------------------------------------------------
                # 3. L1 adjustment -> replay -> conflict -> stale ledger_version
                # --------------------------------------------------------------
                l1_idem = f"l1-adj-{run_tag}"
                l1_args = {
                    "idempotency_key": l1_idem,
                    "core_account_id": active_acc,
                    "expected_ledger_version": 1,
                    "amount_cents": 15_000,
                    "merchant_name": "L1 Refund",
                }
                _, l1_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments=l1_args,
                )
                assert is_err is False
                assert l1_ok["ok"] is True
                assert l1_ok["replayed"] is False
                assert l1_ok["risk_level"] == "L1"
                assert l1_ok["account"]["balance_cents"] == 1_015_000
                assert l1_ok["account"]["ledger_version"] == 2
                assert "王强" not in json.dumps(l1_ok, ensure_ascii=False)

                # Replay with identical key + identical payload -> cached, no double credit
                _, l1_replay, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments=l1_args,
                )
                assert is_err is False
                assert l1_replay["replayed"] is True
                assert (
                    l1_replay["transaction"]["transaction_id"]
                    == l1_ok["transaction"]["transaction_id"]
                )

                # Same key + different payload -> 409 IDEMPOTENCY_CONFLICT
                _, idem_conflict, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={**l1_args, "amount_cents": 16_000},
                )
                assert is_err is True
                assert idem_conflict["status_code"] == 409
                assert idem_conflict["error_code"] == "IDEMPOTENCY_CONFLICT"

                # New key + stale ledger_version=1 -> 409 LEDGER_CONFLICT
                _, ledger_conflict, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"stale-ver-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 1,
                        "amount_cents": 5_000,
                        "merchant_name": "Stale Version",
                    },
                )
                assert is_err is True
                assert ledger_conflict["status_code"] == 409
                assert ledger_conflict["error_code"] == "LEDGER_CONFLICT"

                # --------------------------------------------------------------
                # 4. L2/L3 HITL enforcement & L3 four-eyes atomic consumption
                # --------------------------------------------------------------
                _, l2_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"l2-no-prop-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 2,
                        "amount_cents": 100_000,
                        "merchant_name": "L2 Without Proposal",
                    },
                )
                assert is_err is True
                assert l2_denied["status_code"] == 403
                assert l2_denied["error_code"] == "HITL_APPROVAL_REQUIRED"

                l3_hash = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=active_acc,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=600_000,
                    expected_ledger_version=2,
                    merchant_name="L3 Approved Payout",
                )
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, expires_at
                        )
                        VALUES (
                            %s, 101, %s, %s, 'issue_dispute_adjustment', 'L3', 2,
                            600000, %s, '{}'::jsonb, 'approved', %s
                        )
                        """,
                        (
                            l3_adj_proposal_id,
                            conv_id,
                            active_acc,
                            l3_hash,
                            datetime.now(UTC) + timedelta(hours=24),
                        ),
                    )
                    # Only 1 operator approval initially -> must fail L3 quorum
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES (%s, 'op-alice', 'l3_supervisor', 'approved', 'first eyes')
                        """,
                        (l3_adj_proposal_id,),
                    )

                _, l3_one_op, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"l3-one-op-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 2,
                        "amount_cents": 600_000,
                        "merchant_name": "L3 Approved Payout",
                        "proposal_id": str(l3_adj_proposal_id),
                        "proposal_hash": l3_hash,
                    },
                )
                assert is_err is True
                assert l3_one_op["status_code"] == 403
                assert l3_one_op["error_code"] == "HITL_APPROVAL_REQUIRED"
                assert l3_one_op["details"]["reason"] == "insufficient_approvals"

                # Add 2nd distinct operator -> L3 succeeds and transitions proposal to executed
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES (%s, 'op-bob', 'l3_supervisor', 'approved', 'second eyes')
                        """,
                        (l3_adj_proposal_id,),
                    )

                _, l3_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"l3-two-op-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 2,
                        "amount_cents": 600_000,
                        "merchant_name": "L3 Approved Payout",
                        "proposal_id": str(l3_adj_proposal_id),
                        "proposal_hash": l3_hash,
                    },
                )
                assert is_err is False
                assert l3_ok["ok"] is True
                assert l3_ok["risk_level"] == "L3"
                assert l3_ok["account"]["balance_cents"] == 1_615_000
                assert l3_ok["account"]["ledger_version"] == 3

                # Confirm proposal transitioned to executed
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        "SELECT status, executed_at FROM audit.hitl_proposals WHERE proposal_id = %s",
                        (l3_adj_proposal_id,),
                    )
                    prop_row = await cur.fetchone()
                    assert prop_row is not None
                    assert prop_row[0] == "executed"
                    assert prop_row[1] is not None

                # Re-attempting same consumed proposal with a NEW idempotency key is blocked
                _, l3_reused, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"l3-reuse-prop-{run_tag}",
                        "core_account_id": active_acc,
                        "expected_ledger_version": 2,
                        "amount_cents": 600_000,
                        "merchant_name": "L3 Approved Payout",
                        "proposal_id": str(l3_adj_proposal_id),
                        "proposal_hash": l3_hash,
                    },
                )
                assert is_err is True
                assert l3_reused["status_code"] == 403
                assert l3_reused["error_code"] == "HITL_APPROVAL_REQUIRED"
                assert l3_reused["details"]["reason"] == "proposal_status_executed"

                # --------------------------------------------------------------
                # 5. update_account_status: closed->active 422; frozen->active L3
                # --------------------------------------------------------------
                _, bad_transition, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"cls-act-{run_tag}",
                        "core_account_id": closed_acc,
                        "expected_ledger_version": 1,
                        "current_status": "closed",
                        "target_status": "active",
                    },
                )
                assert is_err is True
                assert bad_transition["status_code"] == 422
                assert bad_transition["error_code"] == "INVALID_STATE_TRANSITION"

                _, unfreeze_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-no-prop-{run_tag}",
                        "core_account_id": frozen_acc,
                        "expected_ledger_version": 1,
                        "current_status": "frozen",
                        "target_status": "active",
                    },
                )
                assert is_err is True
                assert unfreeze_denied["status_code"] == 403
                assert unfreeze_denied["error_code"] == "HITL_APPROVAL_REQUIRED"

                unfreeze_hash = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=frozen_acc,
                    tool_name="update_account_status",
                    amount_cents=0,
                    expected_ledger_version=1,
                    current_status="frozen",
                    target_status="active",
                )
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, expires_at
                        )
                        VALUES (
                            %s, 101, %s, %s, 'update_account_status', 'L3', 2,
                            0, %s, '{}'::jsonb, 'approved', %s
                        )
                        """,
                        (
                            l3_unfreeze_proposal_id,
                            conv_id,
                            frozen_acc,
                            unfreeze_hash,
                            datetime.now(UTC) + timedelta(hours=24),
                        ),
                    )
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES
                            (%s, 'op-carol', 'l3_supervisor', 'approved', 'ok 1'),
                            (%s, 'op-dave', 'l3_supervisor', 'approved', 'ok 2')
                        """,
                        (l3_unfreeze_proposal_id, l3_unfreeze_proposal_id),
                    )

                _, unfreeze_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-ok-{run_tag}",
                        "core_account_id": frozen_acc,
                        "expected_ledger_version": 1,
                        "current_status": "frozen",
                        "target_status": "active",
                        "proposal_id": str(l3_unfreeze_proposal_id),
                        "proposal_hash": unfreeze_hash,
                    },
                )
                assert is_err is False
                assert unfreeze_ok["ok"] is True
                assert unfreeze_ok["risk_level"] == "L3"
                assert unfreeze_ok["account"]["status"] == "active"
                assert unfreeze_ok["account"]["ledger_version"] == 2

                # --------------------------------------------------------------
                # 6. post_private_note via respx (private=True, source_id, 0 PII)
                # --------------------------------------------------------------
                note_idem = f"note-{run_tag}"
                expected_source_id = f"finops:101:{conv_id}:{note_idem}"
                captured_note_requests: list[httpx.Request] = []

                def _capture_note(request: httpx.Request) -> httpx.Response:
                    captured_note_requests.append(request)
                    return httpx.Response(200, json={"id": 9090, "private": True})

                with respx.mock(assert_all_called=True) as mock_router:
                    route = mock_router.post(
                        f"{CHATWOOT_BASE_URL}/api/v1/accounts/101/conversations/{conv_id}/messages"
                    ).mock(side_effect=_capture_note)

                    _, note_ok, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments={
                            "idempotency_key": note_idem,
                            "content": "审核完成\uff0c联系手机 13800138000 与卡号 6222020200112233453 已记录。",
                        },
                    )
                    assert is_err is False
                    assert note_ok["ok"] is True
                    assert note_ok["private"] is True
                    assert note_ok["source_id"] == expected_source_id
                    assert note_ok["message_id"] == 9090
                    assert "13800138000" not in note_ok["content"]
                    assert "6222020200112233453" not in note_ok["content"]

                    # Verify exact outbound Chatwoot payload
                    assert route.call_count == 1
                    assert len(captured_note_requests) == 1
                    sent = json.loads(captured_note_requests[0].content.decode("utf-8"))
                    assert sent["private"] is True
                    assert sent["source_id"] == expected_source_id
                    assert "13800138000" not in sent["content"]
                    assert "6222020200112233453" not in sent["content"]

                    # Idempotent replay does NOT call Chatwoot a second time
                    _, note_replay, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments={
                            "idempotency_key": note_idem,
                            "content": "审核完成\uff0c联系手机 13800138000 与卡号 6222020200112233453 已记录。",
                        },
                    )
                    assert is_err is False
                    assert note_replay["replayed"] is True
                    assert route.call_count == 1

                # Confirm audit_events recorded replayed & tool_called events
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        SELECT event_type
                        FROM audit.audit_events
                        WHERE thread_id = %s
                        """,
                        (session_id,),
                    )
                    event_types = {str(r[0]) for r in await cur.fetchall()}
                    assert "mcp.emergency_stop" in event_types
                    assert "mcp.write_denied" in event_types
                    assert "mcp.write_conflict" in event_types
                    assert "mcp.idempotency_replayed" in event_types
                    assert "mcp.tool_called" in event_types
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "UPDATE audit.system_controls SET value_bool = FALSE WHERE key = 'emergency_stop'"
            )
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                ([l3_adj_proposal_id, l3_unfreeze_proposal_id],),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                ([l3_adj_proposal_id, l3_unfreeze_proposal_id],),
            )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = ANY(%s)",
                ([job_id, expired_job_id],),
            )
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE thread_id = ANY(%s)",
                ([session_id, f"conv:101:{conv_id + 1}"],),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE job_id = ANY(%s)",
                ([job_id, expired_job_id],),
            )
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
                ([active_acc, frozen_acc, closed_acc],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([active_acc, frozen_acc, closed_acc],),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_write_mcp_cross_pool_failure_cancellation_and_at_most_once_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 200_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    acc_id = f"ACC-XPOOL-{run_tag}"
    recovery_acc_id = f"ACC-XPOOL-REC-{run_tag}"
    l3_cancel_proposal_id = uuid.uuid4()

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=1,
        lease_delta_seconds=600,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_id,
        chatwoot_account_id=101,
        holder_name="林静",
        card_no=f"62229901{run_tag}",
        account_no=f"62109901{run_tag}",
        balance_cents=800_000,
        status="active",
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=recovery_acc_id,
        chatwoot_account_id=101,
        holder_name="林恢复",
        card_no=f"62229902{run_tag}",
        account_no=f"62109902{run_tag}",
        balance_cents=800_000,
        status="active",
    )

    def _ctx() -> FinOpsContext:
        return FinOpsContext(
            account_id=101,
            conversation_id=conv_id,
            thread_id=session_id,
            job_id=job_id,
            fencing_epoch=1,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    app = create_app(
        settings=_build_app_settings(env, fernet_key=fernet_key),
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. LedgerConflictError (409) finalizes ledger as 'failed' (never orphaned in_progress)
                #    and retrying the same idempotency_key returns 409 IDEMPOTENCY_CONFLICT.
                conflict_idem = f"xpool-ledger-err-{run_tag}"
                conflict_args = {
                    "idempotency_key": conflict_idem,
                    "core_account_id": acc_id,
                    "expected_ledger_version": 99,
                    "amount_cents": 10_000,
                    "merchant_name": "Stale Version Conflict",
                }
                _, ledger_err, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments=conflict_args,
                )
                assert is_err is True
                assert ledger_err["status_code"] == 409
                assert ledger_err["error_code"] == "LEDGER_CONFLICT"

                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        SELECT status
                        FROM audit.mcp_idempotency_ledger
                        WHERE account_id = 101 AND idempotency_key = %s
                        """,
                        (conflict_idem,),
                    )
                    assert await cur.fetchone() == ("failed",)

                _, conflict_retry, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments=conflict_args,
                )
                assert is_err is True
                assert conflict_retry["status_code"] == 409
                assert conflict_retry["error_code"] == "IDEMPOTENCY_CONFLICT"
                assert conflict_retry["details"]["reason"] == "status_failed"

                # 2. ChatwootWritebackError (503) finalizes ledger as 'failed' and blocks retry
                #    at-most-once with zero second HTTP call.
                cw_fail_idem = f"xpool-cw-err-{run_tag}"
                cw_fail_args = {
                    "idempotency_key": cw_fail_idem,
                    "content": "Chatwoot failure atomicity check.",
                }
                with respx.mock(assert_all_called=True) as mock_router:
                    route = mock_router.post(
                        f"{CHATWOOT_BASE_URL}/api/v1/accounts/101/conversations/{conv_id}/messages"
                    ).mock(return_value=httpx.Response(500, text="upstream failure"))

                    _, cw_err, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments=cw_fail_args,
                    )
                    assert is_err is True
                    assert cw_err["status_code"] == 503
                    assert cw_err["error_code"] == "CHATWOOT_UNAVAILABLE"
                    assert route.call_count == 1

                    _, cw_retry, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments=cw_fail_args,
                    )
                    assert is_err is True
                    assert cw_retry["status_code"] == 409
                    assert cw_retry["error_code"] == "IDEMPOTENCY_CONFLICT"
                    assert cw_retry["details"]["reason"] == "status_failed"
                    assert route.call_count == 1

                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        SELECT status
                        FROM audit.mcp_idempotency_ledger
                        WHERE account_id = 101 AND idempotency_key = %s
                        """,
                        (cw_fail_idem,),
                    )
                    assert await cur.fetchone() == ("failed",)

                # 3. Mid-flight asyncio.CancelledError during mcp_core_app write AFTER
                #    claim_idempotency_entry + L3 verify_and_consume_hitl_proposal committed:
                #    - write_lock releases cleanly (next write succeeds without deadlock)
                #    - ledger remains 'in_progress' (indeterminate -> 409 IDEMPOTENCY_CONFLICT on retry)
                #    - HITL proposal remains 'executed' (403 HITL_APPROVAL_REQUIRED on new key)
                l3_hash = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_id,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=600_000,
                    expected_ledger_version=1,
                    merchant_name="Cancelled L3 Payout",
                )
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_proposals (
                            proposal_id, account_id, conversation_id, core_account_id,
                            tool_name, risk_level, required_approvals, amount_cents,
                            proposal_hash, payload_json, status, expires_at
                        )
                        VALUES (
                            %s, 101, %s, %s, 'issue_dispute_adjustment', 'L3', 2,
                            600000, %s, '{}'::jsonb, 'approved', %s
                        )
                        """,
                        (
                            l3_cancel_proposal_id,
                            conv_id,
                            acc_id,
                            l3_hash,
                            datetime.now(UTC) + timedelta(hours=24),
                        ),
                    )
                    await cur.execute(
                        """
                        INSERT INTO audit.hitl_approvals (
                            proposal_id, operator_id, operator_role, decision, comment
                        )
                        VALUES
                            (%s, 'op-cancel-1', 'l3_supervisor', 'approved', 'ok 1'),
                            (%s, 'op-cancel-2', 'l3_supervisor', 'approved', 'ok 2')
                        """,
                        (l3_cancel_proposal_id, l3_cancel_proposal_id),
                    )

                entered_core_write = asyncio.Event()
                original_apply = CoreBankingAdapter.apply_dispute_adjustment

                async def _blocking_apply(
                    self_adapter: CoreBankingAdapter,
                    conn: psycopg.AsyncConnection[Any],
                    **kwargs: Any,
                ) -> Any:
                    _ = (self_adapter, conn, kwargs)
                    entered_core_write.set()
                    await asyncio.sleep(30)
                    raise AssertionError("unreachable")

                cancel_idem = f"xpool-cancel-{run_tag}"
                cancel_args = {
                    "idempotency_key": cancel_idem,
                    "core_account_id": acc_id,
                    "expected_ledger_version": 1,
                    "amount_cents": 600_000,
                    "merchant_name": "Cancelled L3 Payout",
                    "proposal_id": str(l3_cancel_proposal_id),
                    "proposal_hash": l3_hash,
                }

                with monkeypatch.context() as mp:
                    mp.setattr(CoreBankingAdapter, "apply_dispute_adjustment", _blocking_apply)
                    in_flight_task = asyncio.create_task(
                        _mcp_call_tool(
                            client,
                            endpoint="/internal/mcp/write",
                            ctx=_ctx(),
                            tool_name="issue_dispute_adjustment",
                            arguments=cancel_args,
                        )
                    )
                    await asyncio.wait_for(entered_core_write.wait(), timeout=5.0)
                    in_flight_task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await in_flight_task

                # Restore original adapter (already restored by monkeypatch.context)
                assert CoreBankingAdapter.apply_dispute_adjustment is original_apply

                # Confirm DB state: ledger is 'in_progress', proposal is 'executed', balance untouched
                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        """
                        SELECT status
                        FROM audit.mcp_idempotency_ledger
                        WHERE account_id = 101 AND idempotency_key = %s
                        """,
                        (cancel_idem,),
                    )
                    assert await cur.fetchone() == ("in_progress",)

                    await cur.execute(
                        "SELECT status FROM audit.hitl_proposals WHERE proposal_id = %s",
                        (l3_cancel_proposal_id,),
                    )
                    assert await cur.fetchone() == ("executed",)

                    await cur.execute(
                        "SELECT balance_cents, ledger_version FROM mock_core.accounts WHERE core_account_id = %s",
                        (acc_id,),
                    )
                    assert await cur.fetchone() == (800_000, 1)

                # Retry with SAME idempotency_key -> 409 IDEMPOTENCY_CONFLICT (status_in_progress)
                # Also proves write_lock was cleanly released on CancelledError!
                _, cancel_retry, is_err = await asyncio.wait_for(
                    _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments=cancel_args,
                    ),
                    timeout=5.0,
                )
                assert is_err is True
                assert cancel_retry["status_code"] == 409
                assert cancel_retry["error_code"] == "IDEMPOTENCY_CONFLICT"
                assert cancel_retry["details"]["reason"] == "status_in_progress"

                # Re-attempt same consumed L3 proposal with a NEW idempotency_key -> 403 HITL_APPROVAL_REQUIRED
                _, prop_retry, is_err = await asyncio.wait_for(
                    _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments={**cancel_args, "idempotency_key": f"xpool-cancel-new-{run_tag}"},
                    ),
                    timeout=5.0,
                )
                assert is_err is True
                assert prop_retry["status_code"] == 403
                assert prop_retry["error_code"] == "HITL_APPROVAL_REQUIRED"
                assert prop_retry["details"]["reason"] == "proposal_status_executed"

                # Subsequent unrelated L1 write on another account completes cleanly (zero lock wedge / pool leak)
                _, after_cancel_ok, is_err = await asyncio.wait_for(
                    _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments={
                            "idempotency_key": f"xpool-post-cancel-l1-{run_tag}",
                            "core_account_id": recovery_acc_id,
                            "expected_ledger_version": 1,
                            "amount_cents": 5_000,
                            "merchant_name": "Post-Cancel Recovery Check",
                        },
                    ),
                    timeout=5.0,
                )
                assert is_err is False
                assert after_cancel_ok["ok"] is True
                assert after_cancel_ok["account"]["balance_cents"] == 805_000
                assert after_cancel_ok["account"]["ledger_version"] == 2

                # Meanwhile, the 'in_progress' 600_000 entry on acc_id counts toward the 24h rolling window
                # and escalates any new unapproved small write on acc_id to L3.
                _, in_progress_escalated, is_err = await asyncio.wait_for(
                    _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments={
                            "idempotency_key": f"xpool-inprog-esc-{run_tag}",
                            "core_account_id": acc_id,
                            "expected_ledger_version": 1,
                            "amount_cents": 5_000,
                            "merchant_name": "Blocked By In-Progress Rolling Sum",
                        },
                    ),
                    timeout=5.0,
                )
                assert is_err is True
                assert in_progress_escalated["status_code"] == 403
                assert in_progress_escalated["details"]["risk_level"] == "L3"
                assert (
                    "rolling_window_amount_exceeds_l2_max"
                    in in_progress_escalated["details"]["risk_reasons"]
                )
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = %s",
                (l3_cancel_proposal_id,),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = %s",
                (l3_cancel_proposal_id,),
            )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = %s",
                (job_id,),
            )
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.agent_jobs WHERE job_id = %s", (job_id,))
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
                ([acc_id, recovery_acc_id],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([acc_id, recovery_acc_id],),
            )


async def _insert_approved_proposal(
    admin_dsn: str,
    *,
    proposal_id: uuid.UUID,
    account_id: int,
    conversation_id: int,
    core_account_id: str,
    tool_name: str,
    risk_level: str,
    required_approvals: int,
    amount_cents: int,
    proposal_hash: str,
    approvers: tuple[str, ...],
    status: str = "approved",
    expires_delta_hours: int = 24,
    rejected_by: str | None = None,
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            INSERT INTO audit.hitl_proposals (
                proposal_id, account_id, conversation_id, core_account_id,
                tool_name, risk_level, required_approvals, amount_cents,
                proposal_hash, payload_json, status, expires_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, '{}'::jsonb, %s, %s)
            """,
            (
                proposal_id,
                account_id,
                conversation_id,
                core_account_id,
                tool_name,
                risk_level,
                required_approvals,
                amount_cents,
                proposal_hash,
                status,
                datetime.now(UTC) + timedelta(hours=expires_delta_hours),
            ),
        )
        for op_id in approvers:
            await cur.execute(
                """
                INSERT INTO audit.hitl_approvals (
                    proposal_id, operator_id, operator_role, decision, comment
                )
                VALUES (%s, %s, 'l3_supervisor', 'approved', 'approved in test')
                """,
                (proposal_id, op_id),
            )
        if rejected_by is not None:
            await cur.execute(
                """
                INSERT INTO audit.hitl_approvals (
                    proposal_id, operator_id, operator_role, decision, comment
                )
                VALUES (%s, %s, 'l3_supervisor', 'rejected', 'rejected in test')
                """,
                (proposal_id, rejected_by),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_write_mcp_rolling_window_flags_and_server_side_denial_escalation() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    run_tag = uuid.uuid4().hex[:8]
    conv_freq = int(uuid.uuid4().int % 900_000) + 300_000
    conv_split = conv_freq + 1
    conv_denial = conv_freq + 2
    job_freq = uuid.uuid4()
    job_split = uuid.uuid4()
    job_denial = uuid.uuid4()
    acc_freq = f"ACC-FREQ-{run_tag}"
    acc_split = f"ACC-SPLIT-{run_tag}"
    acc_denial = f"ACC-DENY-{run_tag}"
    created_proposals: list[uuid.UUID] = []

    for jid, cid in ((job_freq, conv_freq), (job_split, conv_split), (job_denial, conv_denial)):
        await _seed_active_job(
            admin_dsn,
            job_id=jid,
            account_id=101,
            conversation_id=cid,
            fencing_epoch=1,
            lease_delta_seconds=600,
        )
    for idx, aid in enumerate((acc_freq, acc_split, acc_denial), start=1):
        await _seed_ephemeral_account(
            admin_dsn,
            core_account_id=aid,
            chatwoot_account_id=101,
            holder_name=f"测试户{idx}",
            card_no=f"6222770{idx}{run_tag}",
            account_no=f"6210770{idx}{run_tag}",
            balance_cents=2_000_000,
            status="active",
        )

    def _ctx(cid: int, jid: uuid.UUID) -> FinOpsContext:
        return FinOpsContext(
            account_id=101,
            conversation_id=cid,
            thread_id=f"conv:101:{cid}",
            job_id=jid,
            fencing_epoch=1,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    app = create_app(
        settings=_build_app_settings(env, fernet_key=fernet_key),
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. Rolling-24h frequency limit (>= 3 -> L2) + policy/warning/split flags
                for step in range(1, 4):
                    _, ok_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(conv_freq, job_freq),
                        tool_name="issue_dispute_adjustment",
                        arguments={
                            "idempotency_key": f"freq-{step}-{run_tag}",
                            "core_account_id": acc_freq,
                            "expected_ledger_version": step,
                            "amount_cents": 10_000,
                            "merchant_name": f"Small Refund {step}",
                        },
                    )
                    assert is_err is False
                    assert ok_resp["risk_level"] == "L1"

                # 4th small refund triggers daily_frequency_limit_reached -> L2
                _, freq_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_freq, job_freq),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"freq-4-{run_tag}",
                        "core_account_id": acc_freq,
                        "expected_ledger_version": 4,
                        "amount_cents": 10_000,
                        "merchant_name": "Fourth Refund",
                    },
                )
                assert is_err is True
                assert freq_denied["status_code"] == 403
                assert freq_denied["details"]["risk_level"] == "L2"
                assert "daily_frequency_limit_reached" in freq_denied["details"]["risk_reasons"]

                # Approve L2 proposal for the 4th small refund -> succeeds
                p_freq = uuid.uuid4()
                created_proposals.append(p_freq)
                h_freq = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_freq,
                    core_account_id=acc_freq,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=10_000,
                    expected_ledger_version=4,
                    merchant_name="Fourth Refund",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_freq,
                    account_id=101,
                    conversation_id=conv_freq,
                    core_account_id=acc_freq,
                    tool_name="issue_dispute_adjustment",
                    risk_level="L2",
                    required_approvals=1,
                    amount_cents=10_000,
                    proposal_hash=h_freq,
                    approvers=("op-freq-1",),
                )
                _, freq_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_freq, job_freq),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"freq-4-{run_tag}",
                        "core_account_id": acc_freq,
                        "expected_ledger_version": 4,
                        "amount_cents": 10_000,
                        "merchant_name": "Fourth Refund",
                        "proposal_id": str(p_freq),
                        "proposal_hash": h_freq,
                    },
                )
                assert is_err is False
                assert freq_ok["risk_level"] == "L2"

                # Policy exception, compliance warning, and split_tx_flag escalations
                _, pol_exc, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_split, job_split),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"flag-pol-{run_tag}",
                        "core_account_id": acc_split,
                        "expected_ledger_version": 1,
                        "amount_cents": 5_000,
                        "merchant_name": "Policy Exception",
                        "is_policy_exception": True,
                    },
                )
                assert is_err is True
                assert pol_exc["details"]["risk_level"] == "L2"
                assert "policy_exception" in pol_exc["details"]["risk_reasons"]

                _, warn_exc, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_split, job_split),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"flag-warn-{run_tag}",
                        "core_account_id": acc_split,
                        "expected_ledger_version": 1,
                        "amount_cents": 5_000,
                        "merchant_name": "Compliance Warning",
                        "single_compliance_warning": True,
                    },
                )
                assert is_err is True
                assert warn_exc["details"]["risk_level"] == "L2"
                assert "single_compliance_warning" in warn_exc["details"]["risk_reasons"]

                # 2. Rolling-24h split-tx sum (> L2_MAX -> L3)
                p_split_1 = uuid.uuid4()
                created_proposals.append(p_split_1)
                h_split_1 = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_split,
                    core_account_id=acc_split,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=300_000,
                    expected_ledger_version=1,
                    merchant_name="Split Part 1",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_split_1,
                    account_id=101,
                    conversation_id=conv_split,
                    core_account_id=acc_split,
                    tool_name="issue_dispute_adjustment",
                    risk_level="L2",
                    required_approvals=1,
                    amount_cents=300_000,
                    proposal_hash=h_split_1,
                    approvers=("op-split-1",),
                )
                _, split_1_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_split, job_split),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"split-1-{run_tag}",
                        "core_account_id": acc_split,
                        "expected_ledger_version": 1,
                        "amount_cents": 300_000,
                        "merchant_name": "Split Part 1",
                        "proposal_id": str(p_split_1),
                        "proposal_hash": h_split_1,
                    },
                )
                assert is_err is False
                assert split_1_ok["risk_level"] == "L2"

                # Second adjustment (250_000): 300_000 + 250_000 = 550_000 > 500_000 -> L3
                _, split_2_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_split, job_split),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"split-2-{run_tag}",
                        "core_account_id": acc_split,
                        "expected_ledger_version": 2,
                        "amount_cents": 250_000,
                        "merchant_name": "Split Part 2",
                    },
                )
                assert is_err is True
                assert split_2_denied["details"]["risk_level"] == "L3"
                assert (
                    "rolling_window_amount_exceeds_l2_max"
                    in split_2_denied["details"]["risk_reasons"]
                )

                # 3. Server-side mcp.write_denied escalation (>= 3 denials escalates L1 -> L3
                #    even when caller passes consecutive_policy_denials=0)
                for attempt in range(1, 4):
                    _, d_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(conv_denial, job_denial),
                        tool_name="issue_dispute_adjustment",
                        arguments={
                            "idempotency_key": f"deny-seed-{attempt}-{run_tag}",
                            "core_account_id": acc_denial,
                            "expected_ledger_version": 1,
                            "amount_cents": 100_000,
                            "merchant_name": "Denied Attempt",
                        },
                    )
                    assert is_err is True
                    assert d_resp["status_code"] == 403

                _, escalated, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(conv_denial, job_denial),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"deny-escalated-{run_tag}",
                        "core_account_id": acc_denial,
                        "expected_ledger_version": 1,
                        "amount_cents": 5_000,
                        "merchant_name": "Should Escalate To L3",
                        "consecutive_policy_denials": 0,
                    },
                )
                assert is_err is True
                assert escalated["status_code"] == 403
                assert escalated["details"]["risk_level"] == "L3"
                assert "consecutive_policy_denials_circuit" in escalated["details"]["risk_reasons"]
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            if created_proposals:
                await cur.execute(
                    "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                    (created_proposals,),
                )
                await cur.execute(
                    "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                    (created_proposals,),
                )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = ANY(%s)",
                ([job_freq, job_split, job_denial],),
            )
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE thread_id = ANY(%s)",
                ([f"conv:101:{conv_freq}", f"conv:101:{conv_split}", f"conv:101:{conv_denial}"],),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE job_id = ANY(%s)",
                ([job_freq, job_split, job_denial],),
            )
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE session_id = ANY(%s)",
                ([f"conv:101:{conv_freq}", f"conv:101:{conv_split}", f"conv:101:{conv_denial}"],),
            )
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
                ([acc_freq, acc_split, acc_denial],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([acc_freq, acc_split, acc_denial],),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_write_mcp_signed_negative_adjustment_and_status_hitl_matrix() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 400_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    acc_signed = f"ACC-SIGN-{run_tag}"
    acc_zero_freeze = f"ACC-ZFRZ-{run_tag}"
    acc_zero_active = f"ACC-ZACT-{run_tag}"
    created_proposals: list[uuid.UUID] = []

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=1,
        lease_delta_seconds=600,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_signed,
        chatwoot_account_id=101,
        holder_name="符号校验户",
        card_no=f"62226601{run_tag}",
        account_no=f"62106601{run_tag}",
        balance_cents=1_000_000,
        status="active",
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_zero_freeze,
        chatwoot_account_id=101,
        holder_name="零余额冻结户",
        card_no=f"62226602{run_tag}",
        account_no=f"62106602{run_tag}",
        balance_cents=0,
        status="active",
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_zero_active,
        chatwoot_account_id=101,
        holder_name="零余额销户",
        card_no=f"62226603{run_tag}",
        account_no=f"62106603{run_tag}",
        balance_cents=0,
        status="active",
    )

    def _ctx() -> FinOpsContext:
        return FinOpsContext(
            account_id=101,
            conversation_id=conv_id,
            thread_id=session_id,
            job_id=job_id,
            fencing_epoch=1,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    app = create_app(
        settings=_build_app_settings(env, fernet_key=fernet_key),
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. Sign-flip attack: +600_000 proposal rejected for -600_000 request
                p_pos = uuid.uuid4()
                created_proposals.append(p_pos)
                h_pos = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=600_000,
                    expected_ledger_version=1,
                    merchant_name="Clawback Reversal",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_pos,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="issue_dispute_adjustment",
                    risk_level="L3",
                    required_approvals=2,
                    amount_cents=600_000,
                    proposal_hash=h_pos,
                    approvers=("op-sign-1", "op-sign-2"),
                )

                _, sign_flip_rejected, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"sign-flip-{run_tag}",
                        "core_account_id": acc_signed,
                        "expected_ledger_version": 1,
                        "amount_cents": -600_000,
                        "merchant_name": "Clawback Reversal",
                        "proposal_id": str(p_pos),
                        "proposal_hash": h_pos,
                    },
                )
                assert is_err is True
                assert sign_flip_rejected["status_code"] == 403
                assert sign_flip_rejected["details"]["reason"] == "proposal_hash_mismatch"

                # Valid signed -600_000 proposal succeeds and debits balance
                p_neg = uuid.uuid4()
                created_proposals.append(p_neg)
                h_neg = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="issue_dispute_adjustment",
                    amount_cents=-600_000,
                    expected_ledger_version=1,
                    merchant_name="Clawback Reversal",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_neg,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="issue_dispute_adjustment",
                    risk_level="L3",
                    required_approvals=2,
                    amount_cents=-600_000,
                    proposal_hash=h_neg,
                    approvers=("op-sign-1", "op-sign-2"),
                )
                _, neg_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments={
                        "idempotency_key": f"sign-neg-ok-{run_tag}",
                        "core_account_id": acc_signed,
                        "expected_ledger_version": 1,
                        "amount_cents": -600_000,
                        "merchant_name": "Clawback Reversal",
                        "proposal_id": str(p_neg),
                        "proposal_hash": h_neg,
                    },
                )
                assert is_err is False
                assert neg_ok["amount_cents"] == -600_000
                assert neg_ok["account"]["balance_cents"] == 400_000

                # 2. update_account_status: active -> frozen requires L2 (1 approval)
                _, freeze_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-l2-deny-{run_tag}",
                        "core_account_id": acc_zero_freeze,
                        "expected_ledger_version": 1,
                        "current_status": "active",
                        "target_status": "frozen",
                    },
                )
                assert is_err is True
                assert freeze_denied["status_code"] == 403
                assert freeze_denied["details"]["risk_level"] == "L2"

                p_frz = uuid.uuid4()
                created_proposals.append(p_frz)
                h_frz = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_freeze,
                    tool_name="update_account_status",
                    amount_cents=0,
                    expected_ledger_version=1,
                    current_status="active",
                    target_status="frozen",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_frz,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_freeze,
                    tool_name="update_account_status",
                    risk_level="L2",
                    required_approvals=1,
                    amount_cents=0,
                    proposal_hash=h_frz,
                    approvers=("op-frz-1",),
                )
                _, freeze_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-l2-ok-{run_tag}",
                        "core_account_id": acc_zero_freeze,
                        "expected_ledger_version": 1,
                        "current_status": "active",
                        "target_status": "frozen",
                        "proposal_id": str(p_frz),
                        "proposal_hash": h_frz,
                    },
                )
                assert is_err is False
                assert freeze_ok["risk_level"] == "L2"
                assert freeze_ok["account"]["status"] == "frozen"

                # 3. frozen -> closed requires L3 dual-control (L2 rejected; L3 succeeds on 0 balance)
                _, frz_close_denied, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-cls-deny-{run_tag}",
                        "core_account_id": acc_zero_freeze,
                        "expected_ledger_version": 2,
                        "current_status": "frozen",
                        "target_status": "closed",
                    },
                )
                assert is_err is True
                assert frz_close_denied["status_code"] == 403
                assert frz_close_denied["details"]["risk_level"] == "L3"

                p_frz_cls = uuid.uuid4()
                created_proposals.append(p_frz_cls)
                h_frz_cls = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_freeze,
                    tool_name="update_account_status",
                    amount_cents=0,
                    expected_ledger_version=2,
                    current_status="frozen",
                    target_status="closed",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_frz_cls,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_freeze,
                    tool_name="update_account_status",
                    risk_level="L3",
                    required_approvals=2,
                    amount_cents=0,
                    proposal_hash=h_frz_cls,
                    approvers=("op-fc-1", "op-fc-2"),
                )
                _, frz_close_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"frz-cls-ok-{run_tag}",
                        "core_account_id": acc_zero_freeze,
                        "expected_ledger_version": 2,
                        "current_status": "frozen",
                        "target_status": "closed",
                        "proposal_id": str(p_frz_cls),
                        "proposal_hash": h_frz_cls,
                    },
                )
                assert is_err is False
                assert frz_close_ok["risk_level"] == "L3"
                assert frz_close_ok["account"]["status"] == "closed"

                # 4. active -> closed requires L3 and rejects non-zero balance atomically
                p_nz_cls = uuid.uuid4()
                created_proposals.append(p_nz_cls)
                h_nz_cls = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="update_account_status",
                    amount_cents=0,
                    expected_ledger_version=2,
                    current_status="active",
                    target_status="closed",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_nz_cls,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_signed,
                    tool_name="update_account_status",
                    risk_level="L3",
                    required_approvals=2,
                    amount_cents=0,
                    proposal_hash=h_nz_cls,
                    approvers=("op-nz-1", "op-nz-2"),
                )
                _, nz_close_err, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"nz-cls-err-{run_tag}",
                        "core_account_id": acc_signed,
                        "expected_ledger_version": 2,
                        "current_status": "active",
                        "target_status": "closed",
                        "proposal_id": str(p_nz_cls),
                        "proposal_hash": h_nz_cls,
                    },
                )
                assert is_err is True
                assert nz_close_err["status_code"] == 409
                assert nz_close_err["error_code"] == "LEDGER_CONFLICT"
                assert nz_close_err["details"]["reason"] == "non_zero_balance_closure"

                # active -> closed on zero-balance account succeeds with L3 proposal
                p_act_cls = uuid.uuid4()
                created_proposals.append(p_act_cls)
                h_act_cls = compute_proposal_hash(
                    secret=PROPOSAL_SECRET,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_active,
                    tool_name="update_account_status",
                    amount_cents=0,
                    expected_ledger_version=1,
                    current_status="active",
                    target_status="closed",
                )
                await _insert_approved_proposal(
                    admin_dsn,
                    proposal_id=p_act_cls,
                    account_id=101,
                    conversation_id=conv_id,
                    core_account_id=acc_zero_active,
                    tool_name="update_account_status",
                    risk_level="L3",
                    required_approvals=2,
                    amount_cents=0,
                    proposal_hash=h_act_cls,
                    approvers=("op-ac-1", "op-ac-2"),
                )
                _, act_close_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="update_account_status",
                    arguments={
                        "idempotency_key": f"act-cls-ok-{run_tag}",
                        "core_account_id": acc_zero_active,
                        "expected_ledger_version": 1,
                        "current_status": "active",
                        "target_status": "closed",
                        "proposal_id": str(p_act_cls),
                        "proposal_hash": h_act_cls,
                    },
                )
                assert is_err is False
                assert act_close_ok["risk_level"] == "L3"
                assert act_close_ok["account"]["status"] == "closed"
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            if created_proposals:
                await cur.execute(
                    "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                    (created_proposals,),
                )
                await cur.execute(
                    "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                    (created_proposals,),
                )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = %s",
                (job_id,),
            )
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.agent_jobs WHERE job_id = %s", (job_id,))
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = ANY(%s)",
                ([acc_signed, acc_zero_freeze, acc_zero_active],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([acc_signed, acc_zero_freeze, acc_zero_active],),
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hitl_negative_branches_and_precondition_preserves_proposal() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    settings = _build_app_settings(env, fernet_key=fernet_key)
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 500_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    acc_id = f"ACC-NEG-{run_tag}"

    p_expired = uuid.uuid4()
    p_rejected = uuid.uuid4()
    p_low_tier = uuid.uuid4()
    p_scope = uuid.uuid4()
    p_precond = uuid.uuid4()
    all_proposals = [p_expired, p_rejected, p_low_tier, p_scope, p_precond]

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=1,
        lease_delta_seconds=600,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_id,
        chatwoot_account_id=101,
        holder_name="分支测试户",
        card_no=f"62225501{run_tag}",
        account_no=f"62105501{run_tag}",
        balance_cents=900_000,
    )

    ctx = FinOpsContext(
        account_id=101,
        conversation_id=conv_id,
        thread_id=session_id,
        job_id=job_id,
        fencing_epoch=1,
        operator_role="agent_worker",
        clearance_level=1,
        ts=int(time.time()),
    )
    canonical_hash = compute_proposal_hash(
        secret=PROPOSAL_SECRET,
        account_id=101,
        conversation_id=conv_id,
        core_account_id=acc_id,
        tool_name="issue_dispute_adjustment",
        amount_cents=600_000,
        expected_ledger_version=1,
        merchant_name="Branch Check",
    )

    try:
        # 1. Expired proposal
        await _insert_approved_proposal(
            admin_dsn,
            proposal_id=p_expired,
            account_id=101,
            conversation_id=conv_id,
            core_account_id=acc_id,
            tool_name="issue_dispute_adjustment",
            risk_level="L3",
            required_approvals=2,
            amount_cents=600_000,
            proposal_hash=canonical_hash,
            approvers=("op-e1", "op-e2"),
            expires_delta_hours=-1,
        )
        # 2. Rejected proposal (even with 2 approvals, any rejection blocks execution)
        await _insert_approved_proposal(
            admin_dsn,
            proposal_id=p_rejected,
            account_id=101,
            conversation_id=conv_id,
            core_account_id=acc_id,
            tool_name="issue_dispute_adjustment",
            risk_level="L3",
            required_approvals=2,
            amount_cents=600_000,
            proposal_hash=canonical_hash,
            approvers=("op-r1", "op-r2"),
            rejected_by="op-r3",
        )
        # 3. Insufficient risk tier (L2 proposal presented for L3 operation)
        await _insert_approved_proposal(
            admin_dsn,
            proposal_id=p_low_tier,
            account_id=101,
            conversation_id=conv_id,
            core_account_id=acc_id,
            tool_name="issue_dispute_adjustment",
            risk_level="L2",
            required_approvals=1,
            amount_cents=600_000,
            proposal_hash=canonical_hash,
            approvers=("op-t1", "op-t2"),
        )
        # 4. Scope mismatch (DB row bound to different conversation_id even if hash matched)
        await _insert_approved_proposal(
            admin_dsn,
            proposal_id=p_scope,
            account_id=101,
            conversation_id=conv_id + 99,
            core_account_id=acc_id,
            tool_name="issue_dispute_adjustment",
            risk_level="L3",
            required_approvals=2,
            amount_cents=600_000,
            proposal_hash=canonical_hash,
            approvers=("op-s1", "op-s2"),
        )
        # 5. Valid approved L3 proposal for precondition-before-consume test
        await _insert_approved_proposal(
            admin_dsn,
            proposal_id=p_precond,
            account_id=101,
            conversation_id=conv_id,
            core_account_id=acc_id,
            tool_name="issue_dispute_adjustment",
            risk_level="L3",
            required_approvals=2,
            amount_cents=600_000,
            proposal_hash=canonical_hash,
            approvers=("op-precond-1", "op-precond-2"),
        )

        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn:
            for pid, p_hash, expected_reason in (
                (p_expired, canonical_hash, "proposal_expired"),
                (p_rejected, canonical_hash, "proposal_rejected"),
                (p_low_tier, canonical_hash, "insufficient_risk_tier"),
                (p_scope, canonical_hash, "proposal_scope_mismatch"),
                (p_precond, "0" * 64, "proposal_hash_mismatch"),
            ):
                with pytest.raises(HITLApprovalRequiredError) as exc_info:
                    await verify_and_consume_hitl_proposal(
                        agent_conn,
                        settings,
                        ctx=ctx,
                        proposal_id=pid,
                        proposal_hash=p_hash,
                        core_account_id=acc_id,
                        tool_name="issue_dispute_adjustment",
                        amount_cents=600_000,
                        expected_ledger_version=1,
                        required_risk_level="L3",
                        merchant_name="Branch Check",
                    )
                assert exc_info.value.details["reason"] == expected_reason

        # Precondition check before HITL consumption: missing core pool MUST NOT burn p_precond
        async with AsyncConnectionPool(
            conninfo=agent_dsn,
            min_size=1,
            max_size=2,
            kwargs={"autocommit": True},
        ) as agent_pool:
            write_server = build_write_mcp_server(
                settings=settings,
                agent_pool_provider=lambda: agent_pool,
                core_pool_provider=lambda: None,
                chatwoot_client_provider=lambda: None,
            )
            precond_idem = f"precond-no-burn-{run_tag}"
            token = bind_finops_context(ctx)
            try:
                raw_res = await write_server.call_tool(
                    "issue_dispute_adjustment",
                    {
                        "idempotency_key": precond_idem,
                        "core_account_id": acc_id,
                        "expected_ledger_version": 1,
                        "amount_cents": 600_000,
                        "merchant_name": "Branch Check",
                        "proposal_id": str(p_precond),
                        "proposal_hash": canonical_hash,
                    },
                )
            finally:
                reset_finops_context(token)

            assert isinstance(raw_res, CallToolResult)
            first_block = raw_res.content[0]
            assert isinstance(first_block, TextContent)
            precond_body = json.loads(first_block.text)
            assert precond_body["status_code"] == 503
            assert precond_body["error_code"] == "CORE_POOL_UNAVAILABLE"

        # Confirm p_precond is still 'approved' and ledger was NOT touched
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "SELECT status, executed_at FROM audit.hitl_proposals WHERE proposal_id = %s",
                (p_precond,),
            )
            assert await cur.fetchone() == ("approved", None)
            await cur.execute(
                """
                SELECT COUNT(*)
                FROM audit.mcp_idempotency_ledger
                WHERE account_id = 101 AND idempotency_key = %s
                """,
                (precond_idem,),
            )
            assert await cur.fetchone() == (0,)
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                (all_proposals,),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                (all_proposals,),
            )
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.agent_jobs WHERE job_id = %s", (job_id,))
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = %s", (acc_id,)
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_phase3_crash_and_chatwoot_timeout_reconciliation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    settings = _build_app_settings(env, fernet_key=fernet_key)
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 600_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    acc_id = f"ACC-RECON-{run_tag}"

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=1,
        lease_delta_seconds=600,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_id,
        chatwoot_account_id=101,
        holder_name="对账恢复户",
        card_no=f"62224401{run_tag}",
        account_no=f"62104401{run_tag}",
        balance_cents=500_000,
    )

    def _ctx() -> FinOpsContext:
        return FinOpsContext(
            account_id=101,
            conversation_id=conv_id,
            thread_id=session_id,
            job_id=job_id,
            fencing_epoch=1,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    app = create_app(settings=settings, preload_tokenizer=False)

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. Phase 3 crash AFTER Phase 2 money movement
                original_aredact = mcp_servers_module.aredact_mcp_payload
                crash_once = {"triggered": False}

                async def _crashing_aredact(*args: Any, **kwargs: Any) -> Any:
                    if not crash_once["triggered"]:
                        crash_once["triggered"] = True
                        raise RuntimeError("Simulated Phase 3 crash after core commit")
                    return await original_aredact(*args, **kwargs)

                recon_idem = f"recon-adj-{run_tag}"
                adj_args = {
                    "idempotency_key": recon_idem,
                    "core_account_id": acc_id,
                    "expected_ledger_version": 1,
                    "amount_cents": 40_000,
                    "merchant_name": "Reconcile Merchant",
                }

                with monkeypatch.context() as mp:
                    mp.setattr(mcp_servers_module, "aredact_mcp_payload", _crashing_aredact)
                    _, crash_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="issue_dispute_adjustment",
                        arguments=adj_args,
                    )
                    assert is_err is True
                    assert crash_resp["status_code"] == 500
                    assert crash_resp["error_code"] == "INTERNAL_TOOL_ERROR"
                    assert "traceback" not in crash_resp

                # Money already moved once AND 'in_progress' row counts toward 24h rolling window!
                async with (
                    await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as agent_conn,
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
                ):
                    async with admin_conn.cursor() as cur:
                        await cur.execute(
                            "SELECT balance_cents, ledger_version FROM mock_core.accounts WHERE core_account_id = %s",
                            (acc_id,),
                        )
                        assert await cur.fetchone() == (540_000, 2)
                        await cur.execute(
                            """
                            SELECT status, core_account_id, amount_cents
                            FROM audit.mcp_idempotency_ledger
                            WHERE account_id = 101 AND idempotency_key = %s
                            """,
                            (recon_idem,),
                        )
                        assert await cur.fetchone() == ("in_progress", acc_id, 40_000)

                    risk_while_in_progress = await classify_adjustment_risk(
                        agent_conn,
                        settings,
                        account_id=101,
                        conversation_id=conv_id,
                        core_account_id=acc_id,
                        amount_cents=10_000,
                    )
                    assert risk_while_in_progress.rolling_window_count == 1
                    assert risk_while_in_progress.rolling_window_amount_cents == 40_000

                # Retry reconciles cleanly via mock_core.transactions WITHOUT double-crediting
                _, recon_ok, is_err = await _mcp_call_tool(
                    client,
                    endpoint="/internal/mcp/write",
                    ctx=_ctx(),
                    tool_name="issue_dispute_adjustment",
                    arguments=adj_args,
                )
                assert is_err is False
                assert recon_ok["ok"] is True
                assert recon_ok["reconciled"] is True
                assert recon_ok["account"]["balance_cents"] == 540_000
                assert recon_ok["account"]["ledger_version"] == 2

                async with (
                    await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                    conn.cursor() as cur,
                ):
                    await cur.execute(
                        "SELECT COUNT(*) FROM mock_core.transactions WHERE core_account_id = %s",
                        (acc_id,),
                    )
                    assert await cur.fetchone() == (1,)
                    await cur.execute(
                        """
                        SELECT status
                        FROM audit.mcp_idempotency_ledger
                        WHERE account_id = 101 AND idempotency_key = %s
                        """,
                        (recon_idem,),
                    )
                    assert await cur.fetchone() == ("succeeded",)
                    await cur.execute(
                        """
                        SELECT COUNT(*)
                        FROM audit.audit_events
                        WHERE thread_id = %s AND event_type = 'mcp.idempotency_reconciled'
                        """,
                        (session_id,),
                    )
                    row = await cur.fetchone()
                    assert row is not None and int(row[0]) == 1

                # 2. Chatwoot timeout stays 'in_progress' -> retry reconciles via GET .../messages
                note_idem = f"recon-note-{run_tag}"
                expected_source_id = f"finops:101:{conv_id}:{note_idem}"
                cw_url = f"{CHATWOOT_BASE_URL}/api/v1/accounts/101/conversations/{conv_id}/messages"
                note_args = {
                    "idempotency_key": note_idem,
                    "content": "Timeout reconciliation private note.",
                }

                with respx.mock(assert_all_called=True) as mock_router:
                    post_route = mock_router.post(cw_url).mock(
                        side_effect=httpx.ReadTimeout("simulated 5s read timeout")
                    )
                    get_route = mock_router.get(cw_url).mock(
                        return_value=httpx.Response(
                            200,
                            json={
                                "payload": [
                                    {
                                        "id": 7777,
                                        "private": True,
                                        "source_id": expected_source_id,
                                        "content": "Timeout reconciliation private note.",
                                    }
                                ]
                            },
                        )
                    )

                    # First call times out -> 503 and ledger remains 'in_progress'
                    _, timeout_resp, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments=note_args,
                    )
                    assert is_err is True
                    assert timeout_resp["status_code"] == 503
                    assert timeout_resp["error_code"] == "CHATWOOT_UNAVAILABLE"
                    assert post_route.call_count == 1
                    assert get_route.call_count == 0

                    async with (
                        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                        conn.cursor() as cur,
                    ):
                        await cur.execute(
                            """
                            SELECT status
                            FROM audit.mcp_idempotency_ledger
                            WHERE account_id = 101 AND idempotency_key = %s
                            """,
                            (note_idem,),
                        )
                        assert await cur.fetchone() == ("in_progress",)

                    # Retry reconciles via GET without issuing a second POST
                    _, note_recon_ok, is_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/write",
                        ctx=_ctx(),
                        tool_name="post_private_note",
                        arguments=note_args,
                    )
                    assert is_err is False
                    assert note_recon_ok["ok"] is True
                    assert note_recon_ok["reconciled"] is True
                    assert note_recon_ok["message_id"] == 7777
                    assert note_recon_ok["source_id"] == expected_source_id
                    assert post_route.call_count == 1
                    assert get_route.call_count == 1
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = %s",
                (job_id,),
            )
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.agent_jobs WHERE job_id = %s", (job_id,))
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = %s",
                (acc_id,),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = %s", (acc_id,)
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_multi_server_concurrent_advisory_lock_blocks_structuring_bypass() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    mcp_dsn = _dsn(env, user=env.mcp_core_user, password=env.mcp_core_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    settings = _build_app_settings(env, fernet_key=fernet_key)
    run_tag = uuid.uuid4().hex[:8]
    conv_id = int(uuid.uuid4().int % 900_000) + 700_000
    session_id = build_vault_session_id(101, conv_id)
    job_id = uuid.uuid4()
    acc_id = f"ACC-MULTI-{run_tag}"
    prop_a = uuid.uuid4()
    prop_b = uuid.uuid4()

    await _seed_active_job(
        admin_dsn,
        job_id=job_id,
        account_id=101,
        conversation_id=conv_id,
        fencing_epoch=1,
        lease_delta_seconds=600,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_id,
        chatwoot_account_id=101,
        holder_name="并发限额户",
        card_no=f"62223301{run_tag}",
        account_no=f"62103301{run_tag}",
        balance_cents=1_000_000,
    )

    hash_a = compute_proposal_hash(
        secret=PROPOSAL_SECRET,
        account_id=101,
        conversation_id=conv_id,
        core_account_id=acc_id,
        tool_name="issue_dispute_adjustment",
        amount_cents=300_000,
        expected_ledger_version=1,
        merchant_name="Structuring A",
    )
    hash_b = compute_proposal_hash(
        secret=PROPOSAL_SECRET,
        account_id=101,
        conversation_id=conv_id,
        core_account_id=acc_id,
        tool_name="issue_dispute_adjustment",
        amount_cents=300_000,
        expected_ledger_version=1,
        merchant_name="Structuring B",
    )
    await _insert_approved_proposal(
        admin_dsn,
        proposal_id=prop_a,
        account_id=101,
        conversation_id=conv_id,
        core_account_id=acc_id,
        tool_name="issue_dispute_adjustment",
        risk_level="L2",
        required_approvals=1,
        amount_cents=300_000,
        proposal_hash=hash_a,
        approvers=("op-struct-a",),
    )
    await _insert_approved_proposal(
        admin_dsn,
        proposal_id=prop_b,
        account_id=101,
        conversation_id=conv_id,
        core_account_id=acc_id,
        tool_name="issue_dispute_adjustment",
        risk_level="L2",
        required_approvals=1,
        amount_cents=300_000,
        proposal_hash=hash_b,
        approvers=("op-struct-b",),
    )

    class _DelayedCoreAdapter(CoreBankingAdapter):
        """Delay Phase 2 slightly so the first writer stays 'in_progress' while writer 2 enters Phase 1."""

        async def apply_dispute_adjustment(
            self,
            conn: psycopg.AsyncConnection[Any],
            **kwargs: Any,
        ) -> Any:
            await asyncio.sleep(0.15)
            return await super().apply_dispute_adjustment(conn, **kwargs)

    ctx = FinOpsContext(
        account_id=101,
        conversation_id=conv_id,
        thread_id=session_id,
        job_id=job_id,
        fencing_epoch=1,
        operator_role="agent_worker",
        clearance_level=1,
        ts=int(time.time()),
    )

    try:
        async with (
            AsyncConnectionPool(
                conninfo=agent_dsn,
                min_size=2,
                max_size=4,
                kwargs={"autocommit": True},
            ) as agent_pool,
            AsyncConnectionPool(
                conninfo=mcp_dsn,
                min_size=2,
                max_size=4,
                kwargs={"autocommit": True},
            ) as core_pool,
        ):
            # Two independent MCP write servers with separate asyncio.Locks
            server_a = build_write_mcp_server(
                settings=settings,
                agent_pool_provider=lambda: agent_pool,
                core_pool_provider=lambda: core_pool,
                chatwoot_client_provider=lambda: None,
                adapter=_DelayedCoreAdapter(),
            )
            server_b = build_write_mcp_server(
                settings=settings,
                agent_pool_provider=lambda: agent_pool,
                core_pool_provider=lambda: core_pool,
                chatwoot_client_provider=lambda: None,
                adapter=_DelayedCoreAdapter(),
            )

            async def _invoke(server: MCPServer, args: dict[str, Any]) -> dict[str, Any]:
                tok = bind_finops_context(ctx)
                try:
                    raw = await server.call_tool("issue_dispute_adjustment", args)
                finally:
                    reset_finops_context(tok)
                assert isinstance(raw, CallToolResult)
                first_block = raw.content[0]
                assert isinstance(first_block, TextContent)
                return cast(dict[str, Any], json.loads(first_block.text))

            res_a, res_b = await asyncio.gather(
                _invoke(
                    server_a,
                    {
                        "idempotency_key": f"multi-a-{run_tag}",
                        "core_account_id": acc_id,
                        "expected_ledger_version": 1,
                        "amount_cents": 300_000,
                        "merchant_name": "Structuring A",
                        "proposal_id": str(prop_a),
                        "proposal_hash": hash_a,
                    },
                ),
                _invoke(
                    server_b,
                    {
                        "idempotency_key": f"multi-b-{run_tag}",
                        "core_account_id": acc_id,
                        "expected_ledger_version": 1,
                        "amount_cents": 300_000,
                        "merchant_name": "Structuring B",
                        "proposal_id": str(prop_b),
                        "proposal_hash": hash_b,
                    },
                ),
            )

            outcomes = [res_a, res_b]
            ok_results = [r for r in outcomes if r.get("ok") is True]
            denied_results = [r for r in outcomes if r.get("ok") is False]

            assert len(ok_results) == 1
            assert len(denied_results) == 1
            assert ok_results[0]["risk_level"] == "L2"
            assert denied_results[0]["status_code"] == 403
            assert denied_results[0]["error_code"] == "HITL_APPROVAL_REQUIRED"
            assert denied_results[0]["details"]["risk_level"] == "L3"
            assert (
                "rolling_window_amount_exceeds_l2_max"
                in denied_results[0]["details"]["risk_reasons"]
            )
            assert denied_results[0]["details"]["reason"] == "insufficient_risk_tier"

            async with (
                await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
                conn.cursor() as cur,
            ):
                await cur.execute(
                    "SELECT balance_cents, ledger_version FROM mock_core.accounts WHERE core_account_id = %s",
                    (acc_id,),
                )
                assert await cur.fetchone() == (1_300_000, 2)
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM audit.hitl_approvals WHERE proposal_id = ANY(%s)",
                ([prop_a, prop_b],),
            )
            await cur.execute(
                "DELETE FROM audit.hitl_proposals WHERE proposal_id = ANY(%s)",
                ([prop_a, prop_b],),
            )
            await cur.execute(
                "DELETE FROM audit.mcp_idempotency_ledger WHERE account_id = 101 AND job_id = %s",
                (job_id,),
            )
            await cur.execute("DELETE FROM audit.audit_events WHERE thread_id = %s", (session_id,))
            await cur.execute("DELETE FROM audit.agent_jobs WHERE job_id = %s", (job_id,))
            await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (session_id,))
            await cur.execute(
                "DELETE FROM mock_core.transactions WHERE core_account_id = %s",
                (acc_id,),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = %s", (acc_id,)
            )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_read_mcp_concurrent_multi_tenant_isolation_and_wired_hybrid_rag() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())

    fernet_key = Fernet.generate_key().decode("ascii")
    tokenizer = FinOpsTokenizer()
    tokenizer.preload()

    run_tag = uuid.uuid4().hex[:8]
    conv_101 = int(uuid.uuid4().int % 900_000) + 800_000
    conv_202 = conv_101 + 1
    acc_101 = f"ACC-CONC-101-{run_tag}"
    acc_202 = f"ACC-CONC-202-{run_tag}"
    chunk_101_a = f"CHK-HYB-101-A-{run_tag}"
    chunk_101_b = f"CHK-HYB-101-B-{run_tag}"
    chunk_202_a = f"CHK-HYB-202-A-{run_tag}"

    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_101,
        chatwoot_account_id=101,
        holder_name="并发租户一",
        card_no=f"62221101{run_tag}",
        account_no=f"62101101{run_tag}",
        balance_cents=111_000,
    )
    await _seed_ephemeral_account(
        admin_dsn,
        core_account_id=acc_202,
        chatwoot_account_id=202,
        holder_name="并发租户二",
        card_no=f"62221102{run_tag}",
        account_no=f"62101102{run_tag}",
        balance_cents=222_000,
    )

    vec_a = [0.9] + [0.0] * 1023
    vec_b = [0.8] + [0.2] + [0.0] * 1022
    vec_literal_a = "[" + ",".join(f"{x:.4f}" for x in vec_a) + "]"
    vec_literal_b = "[" + ",".join(f"{x:.4f}" for x in vec_b) + "]"

    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
        admin_conn.cursor() as cur,
    ):
        for cid, tenant_id, content, vec_lit in (
            (chunk_101_a, 101, f"混合检索仲裁规则 {run_tag} 条款甲", vec_literal_a),
            (chunk_101_b, 101, f"混合检索仲裁规则 {run_tag} 条款乙优先重排", vec_literal_b),
            (chunk_202_a, 202, f"混合检索仲裁规则 {run_tag} 租户202专享", vec_literal_a),
        ):
            tokens = tokenizer.tokenize_for_fts(content)
            await cur.execute(
                """
                INSERT INTO rag.policy_chunks (
                    chunk_id, doc_id, policy_version, effective_from,
                    account_id, clearance_level, is_active, content,
                    tokenized_content, embedding
                )
                VALUES (
                    %s, %s, 'v1', NOW() - interval '1 day',
                    %s, 1, TRUE, %s, %s, %s::public.vector
                )
                """,
                (cid, f"DOC-HYB-{run_tag}", tenant_id, content, tokens, vec_lit),
            )

    def _tenant_ctx(account_id: int, cid: int) -> FinOpsContext:
        return FinOpsContext(
            account_id=account_id,
            conversation_id=cid,
            thread_id=f"conv:{account_id}:{cid}",
            job_id=uuid.uuid4(),
            fencing_epoch=1,
            operator_role="agent_worker",
            clearance_level=1,
            ts=int(time.time()),
        )

    # Wire real DashScopeEmbeddingClient & DashScopeRerankClient via non-placeholder keys
    wired_settings = _build_app_settings(env, fernet_key=fernet_key).model_copy(
        update={
            "embedding_api_key": SecretStr("sk-respx-mocked-embed-key"),
            "rerank_api_key": SecretStr("sk-respx-mocked-rerank-key"),
        }
    )
    app = create_app(
        settings=wired_settings,
        rag_tokenizer=tokenizer,
        preload_tokenizer=False,
    )

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                # 1. Interleaved concurrent multi-tenant /internal/mcp/read ContextVar isolation
                async def _check_tenant_account(
                    account_id: int,
                    cid: int,
                    own_acc: str,
                    other_acc: str,
                ) -> None:
                    ctx = _tenant_ctx(account_id, cid)
                    _, own_res, own_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/read",
                        ctx=ctx,
                        tool_name="get_account_summary",
                        arguments={"core_account_id": own_acc},
                    )
                    assert own_err is False
                    assert own_res["found"] is True
                    assert own_res["account"]["core_account_id"] == own_acc

                    _, cross_res, cross_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/read",
                        ctx=ctx,
                        tool_name="get_account_summary",
                        arguments={"core_account_id": other_acc},
                    )
                    assert cross_err is False
                    assert cross_res == {"found": False, "account": None}

                tasks = [
                    _check_tenant_account(101, conv_101, acc_101, acc_202)
                    if idx % 2 == 0
                    else _check_tenant_account(202, conv_202, acc_202, acc_101)
                    for idx in range(10)
                ]
                await asyncio.gather(*tasks)

                # 2. Live wired DashScopeEmbeddingClient + DashScopeRerankClient via respx ($0)
                def _mock_rerank(request: httpx.Request) -> httpx.Response:
                    req_body = json.loads(request.content.decode("utf-8"))
                    docs: list[str] = req_body["input"]["documents"]
                    # Rank 条款乙 highest to prove cloud rerank actually reorders RRF results
                    scored: list[dict[str, Any]] = []
                    for idx, doc_text in enumerate(docs):
                        score = 0.99 if "条款乙优先重排" in doc_text else 0.40
                        scored.append({"index": idx, "relevance_score": score})
                    return httpx.Response(200, json={"output": {"results": scored}})

                with respx.mock(assert_all_called=True) as mock_router:
                    embed_route = mock_router.post(
                        "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
                    ).mock(
                        return_value=httpx.Response(
                            200,
                            json={"data": [{"index": 0, "embedding": vec_a}]},
                        )
                    )
                    rerank_route = mock_router.post(
                        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
                    ).mock(side_effect=_mock_rerank)

                    _, hyb_res, hyb_err = await _mcp_call_tool(
                        client,
                        endpoint="/internal/mcp/read",
                        ctx=_tenant_ctx(101, conv_101),
                        tool_name="search_policies",
                        arguments={"query": f"混合检索仲裁规则 {run_tag}", "top_k": 5},
                    )
                    assert hyb_err is False
                    assert embed_route.call_count == 1
                    assert rerank_route.call_count == 1
                    assert hyb_res["retrieval_mode"] == "hybrid_reranked"
                    assert hyb_res["rerank_degraded"] is False
                    returned_ids = [c["chunk_id"] for c in hyb_res["chunks"]]
                    assert chunk_101_b == returned_ids[0]
                    assert chunk_101_a in returned_ids
                    assert chunk_202_a not in returned_ids
    finally:
        async with (
            await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as admin_conn,
            admin_conn.cursor() as cur,
        ):
            await cur.execute(
                "DELETE FROM rag.policy_chunks WHERE chunk_id = ANY(%s)",
                ([chunk_101_a, chunk_101_b, chunk_202_a],),
            )
            await cur.execute(
                "DELETE FROM mock_core.accounts WHERE core_account_id = ANY(%s)",
                ([acc_101, acc_202],),
            )
            await cur.execute(
                "DELETE FROM audit.pii_vault WHERE session_id = ANY(%s)",
                ([f"conv:101:{conv_101}", f"conv:202:{conv_202}"],),
            )
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE thread_id = ANY(%s)",
                ([f"conv:101:{conv_101}", f"conv:202:{conv_202}"],),
            )
