"""Live PG16 integration tests for HITL proposal persistence, PII TTL sync, and graph resume."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from cryptography.fernet import Fernet
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.agent.graph import (
    InvalidResumeStateError,
    build_dispute_graph,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.agent.guardrails import EXPLICIT_AI_HEADER, GB_45438_STANDARD
from finops_agent.agent.proposals import PostgresProposalPersister, persist_hitl_proposal
from finops_agent.agent.state import DisputeAgentState, make_inbound_message_id
from finops_agent.config import Settings
from finops_agent.db import FencedAsyncPostgresSaver, FencingContext
from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.privacy.vault import FernetVaultCipher, PIIVault
from finops_agent.worker import PGJobQueue


class _PGEnv(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", populate_by_name=True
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


def _dsns() -> tuple[str, str]:
    env = _PGEnv()
    admin = make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=env.superuser,
        password=env.superuser_password.get_secret_value(),
        connect_timeout=5,
    )
    agent = make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=env.agent_user,
        password=env.agent_password.get_secret_value(),
        connect_timeout=5,
    )
    return admin, agent


def _unique_ids() -> tuple[int, int]:
    raw = uuid.uuid4().int
    return (int(raw % 400_000) + 20_000, int((raw >> 24) % 800_000_000) + 2_000_000)


async def _insert_job(
    dsn: str, *, delivery_id: str, account_id: int, conversation_id: int, message_id: int
) -> uuid.UUID:
    async with (
        await psycopg.AsyncConnection.connect(dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            "INSERT INTO audit.agent_jobs "
            "(delivery_id, account_id, conversation_id, message_id, event_type, status, "
            "payload_sha256, redacted_payload) "
            "VALUES (%s, %s, %s, %s, 'message_created', 'queued', %s, '{}'::jsonb) "
            "RETURNING job_id",
            (delivery_id, account_id, conversation_id, message_id, "b" * 64),
        )
        row = await cur.fetchone()
        assert row is not None
        return row[0] if isinstance(row[0], uuid.UUID) else uuid.UUID(str(row[0]))


async def _cleanup(
    admin_dsn: str,
    *,
    account_id: int,
    conversation_id: int,
    delivery_ids: list[str],
    thread_id: str,
) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
            q = sql.SQL("DELETE FROM langgraph.{} WHERE thread_id = %s").format(
                sql.Identifier(table)
            )
            await cur.execute(q, (thread_id,))
        await cur.execute(
            "DELETE FROM audit.hitl_proposals WHERE account_id = %s AND conversation_id = %s",
            (account_id, conversation_id),
        )
        await cur.execute("DELETE FROM audit.pii_vault WHERE session_id = %s", (thread_id,))
        if delivery_ids:
            await cur.execute(
                "DELETE FROM audit.audit_events WHERE job_id IN "
                "(SELECT job_id FROM audit.agent_jobs WHERE delivery_id = ANY(%s))",
                (delivery_ids,),
            )
            await cur.execute(
                "DELETE FROM audit.agent_jobs WHERE delivery_id = ANY(%s)", (delivery_ids,)
            )


class _StubReadExecutor:
    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"chunks": [{"chunk_id": "FINOPS-POL-002:v1:c0", "policy_version": "v1"}]}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {
            "found": True,
            "account": {
                "core_account_id": "ACC-1001-ACTIVE",
                "ledger_version": 3,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 500_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"core_account_id": "ACC-1001-ACTIVE", "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"disputes": []}


class _RecordingWriteExecutor:
    def __init__(self) -> None:
        self.adjustments: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        self.adjustments.append(dict(kwargs))
        return {"ok": True, "transaction_id": "TX-PG16-1"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(dict(kwargs))
        return {"ok": True, "message_id": 777}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_persist_hitl_proposal_idempotency_and_pii_vault_ttl_extension() -> None:
    admin_dsn, agent_dsn = _dsns()
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    account_id, conv_id = _unique_ids()
    session_id = f"conv:{account_id}:{conv_id}"
    fernet_key = Fernet.generate_key().decode("ascii")
    settings = Settings(
        proposal_hmac_secret=SecretStr("pg16-proposal-hmac-secret-key-32bytes"),
        pii_vault_fernet_key=SecretStr(fernet_key),
        approval_timeout_hours=24,
        pii_vault_ttl_hours=48,
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )

    try:
        async with await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn:
            vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=1)
            short_now = datetime.now(UTC)
            red = await vault.redact_and_store(
                conn, session_id, "联系手机号 13812345678", ttl_hours=1, now=short_now
            )
            assert "PII:PHONE_1" in red.redacted_text

            first = await persist_hitl_proposal(
                conn,
                settings,
                account_id=account_id,
                conversation_id=conv_id,
                core_account_id="ACC-1001-ACTIVE",
                tool_name="issue_dispute_adjustment",
                expected_ledger_version=3,
                amount_cents=120_000,
                merchant_name="MERCHANT_PG16",
            )
            assert first.reused is False
            assert first.risk_level == "L2"
            assert first.required_approvals == 1
            assert first.pii_vault_rows_extended == 1

            # Verify audit.pii_vault.expires_at >= proposal.expires_at + 2 hours.
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT expires_at FROM audit.pii_vault WHERE session_id = %s",
                    (session_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                vault_exp: datetime = row[0]
                assert vault_exp >= first.expires_at + timedelta(hours=2)

            # Re-entrant persistence reuses existing pending row without duplicating.
            second = await persist_hitl_proposal(
                conn,
                settings,
                account_id=account_id,
                conversation_id=conv_id,
                core_account_id="ACC-1001-ACTIVE",
                tool_name="issue_dispute_adjustment",
                expected_ledger_version=3,
                amount_cents=120_000,
                merchant_name="MERCHANT_PG16",
            )
            assert second.reused is True
            assert second.proposal_id == first.proposal_id
            assert second.proposal_hash == first.proposal_hash

            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.hitl_proposals "
                    "WHERE account_id = %s AND conversation_id = %s",
                    (account_id, conv_id),
                )
                cnt = await cur.fetchone()
                assert cnt is not None and int(cnt[0]) == 1
    finally:
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            conversation_id=conv_id,
            delivery_ids=[],
            thread_id=session_id,
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_fenced_checkpointer_l2_hitl_interrupt_and_resume_e2e() -> None:
    admin_dsn, agent_dsn = _dsns()
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    delivery_id = f"agent-e2e-{uuid.uuid4()}"
    fernet_key = Fernet.generate_key().decode("ascii")
    settings = Settings(
        proposal_hmac_secret=SecretStr("pg16-e2e-proposal-hmac-secret-32chars"),
        pii_vault_fernet_key=SecretStr(fernet_key),
        approval_timeout_hours=24,
        pii_vault_ttl_hours=48,
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )

    try:
        await _insert_job(
            agent_dsn,
            delivery_id=delivery_id,
            account_id=account_id,
            conversation_id=conv_id,
            message_id=501,
        )
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            # Seed short-TTL PII vault row to verify automatic +2h TTL extension during prepare_proposal.
            async with pool.connection() as conn:
                vault = PIIVault(FernetVaultCipher(fernet_key), ttl_hours=1)
                await vault.redact_and_store(conn, thread_id, "手机号 13900001111", ttl_hours=1)

            queue = PGJobQueue(pool)
            job = await queue.claim_next_job("worker-agent-e2e", lease_seconds=90)
            assert job is not None

            saver = FencedAsyncPostgresSaver(pool)
            persister = PostgresProposalPersister(pool=pool, settings=settings)
            write_ex = _RecordingWriteExecutor()
            adjudication_json = json.dumps(
                {
                    "action_type": "issue_dispute_adjustment",
                    "amount_cents": 180_000,
                    "merchant_name": "E2E_MERCHANT",
                    "cited_chunk_ids": ["FINOPS-POL-002:v1:c0"],
                    "requires_citation": True,
                    "draft_note": "已核验账本与政策 FINOPS-POL-002:v1:c0\uff0c1800.00 元调账按审批结果执行。",
                },
                ensure_ascii=False,
            )
            fake_llm = DeterministicFakeChatModel(
                script=[
                    LLMResponse(
                        content="核查账户与政策",
                        model="DeepSeek-V4.1-Flash",
                        provider="deepseek",
                        tool_calls=(
                            {
                                "id": "pg_tc_1",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-1001-ACTIVE"},
                            },
                            {
                                "id": "pg_tc_2",
                                "name": "search_policies",
                                "args": {"query": "争议调账"},
                            },
                        ),
                    ),
                    LLMResponse(
                        content="调查结束", model="DeepSeek-V4.1-Flash", provider="deepseek"
                    ),
                    LLMResponse(
                        content=adjudication_json, model="DeepSeek-V4.1-Flash", provider="deepseek"
                    ),
                ]
            )
            graph = build_dispute_graph(
                llm_router=LLMRouter(primary=fake_llm),
                read_executor=_StubReadExecutor(),
                write_executor=write_ex,
                proposal_persister=persister,
                settings=settings,
                checkpointer=saver,
            )
            fenced_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    **FencingContext(job.job_id, job.fencing_epoch).to_configurable(),
                }
            }

            # Phase 1: Run until HITL interrupt on real PG16 FencedAsyncPostgresSaver.
            initial: DisputeAgentState = {
                "account_id": account_id,
                "conversation_id": conv_id,
                "thread_id": thread_id,
                "trace_id": f"tr-{uuid.uuid4()}",
                "caller_clearance": 1,
                "frozen_date_header": "2026-12-30",
                "customer_query": "请核查 1800 元争议交易",
                "messages": [
                    HumanMessage(
                        id=make_inbound_message_id(account_id, 501),
                        content="请核查 1800 元争议交易",
                    )
                ],
            }
            await run_dispute_turn(graph, initial, fenced_cfg)

            insp = await inspect_thread_state(graph, fenced_cfg)
            assert insp.status == "interrupted"
            assert insp.pending_interrupt is not None
            proposal_id = str(insp.pending_interrupt.value["proposal_id"])
            proposal_hash = str(insp.pending_interrupt.value["proposal_hash"])
            assert len(write_ex.adjustments) == 0

            # Confirm persisted proposal row & extended PII vault TTL in PG16.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, risk_level, proposal_hash, expires_at "
                    "FROM audit.hitl_proposals WHERE proposal_id = %s",
                    (uuid.UUID(proposal_id),),
                )
                prow = await cur.fetchone()
                assert prow is not None
                assert prow[0] == "pending" and prow[1] == "L2" and prow[2] == proposal_hash
                prop_exp: datetime = prow[3]

                await cur.execute(
                    "SELECT expires_at FROM audit.pii_vault WHERE session_id = %s",
                    (thread_id,),
                )
                vrow = await cur.fetchone()
                assert vrow is not None and vrow[0] >= prop_exp + timedelta(hours=2)

            # Phase 2: Resume via Command(resume={interrupt_id: payload}) + __pregel_strict_resume=True.
            resumed = await resume_dispute_turn(
                graph,
                fenced_cfg,
                {"status": "approved", "operator_ids": ["op-l2-01"]},
                expected_proposal_id=proposal_id,
            )
            assert len(write_ex.adjustments) == 1
            assert write_ex.adjustments[0]["proposal_id"] == proposal_id
            assert write_ex.adjustments[0]["proposal_hash"] == proposal_hash
            assert write_ex.adjustments[0]["amount_cents"] == 180_000
            assert resumed["final_private_note"].startswith(EXPLICIT_AI_HEADER)
            assert resumed["content_attributes"]["standard"] == GB_45438_STANDARD
            assert len(write_ex.notes) == 1

            # Confirm zero duplicate proposal rows were created upon resume replay.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT COUNT(*) FROM audit.hitl_proposals "
                    "WHERE account_id = %s AND conversation_id = %s",
                    (account_id, conv_id),
                )
                cnt_row = await cur.fetchone()
                assert cnt_row is not None and int(cnt_row[0]) == 1

            final_insp = await inspect_thread_state(graph, fenced_cfg)
            assert final_insp.status == "completed"
            with pytest.raises(InvalidResumeStateError):
                await resume_dispute_turn(graph, fenced_cfg, {"status": "approved"})
    finally:
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            conversation_id=conv_id,
            delivery_ids=[delivery_id],
            thread_id=thread_id,
        )
