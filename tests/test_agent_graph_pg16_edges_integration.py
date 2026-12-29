"""Live PG16 integration edge tests: merchant parity, concurrency, agent_app role, and fencing."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from typing import Any

import psycopg
import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.agent.graph import (
    build_dispute_graph,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.agent.proposals import (
    DEFAULT_ADJUSTMENT_MERCHANT_NAME,
    PostgresProposalPersister,
    PostgresRiskClassifier,
    persist_hitl_proposal,
)
from finops_agent.agent.state import DisputeAgentState, make_inbound_message_id
from finops_agent.config import Settings
from finops_agent.db import FencedAsyncPostgresSaver, FencingContext
from finops_agent.db.migrate import resolve_migrations_dir, run_migrations
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.context import FinOpsContext
from finops_agent.mcp.governance import verify_and_consume_hitl_proposal
from finops_agent.worker import FencingError, PGJobQueue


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
    return (int(raw % 400_000) + 500_000, int((raw >> 24) % 800_000_000) + 10_000_000)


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
            "DELETE FROM audit.hitl_approvals WHERE proposal_id IN "
            "(SELECT proposal_id FROM audit.hitl_proposals "
            "WHERE account_id = %s AND conversation_id = %s)",
            (account_id, conversation_id),
        )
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
                "ledger_version": 4,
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
        return {"ok": True, "transaction_id": "TX-PG16-EDGE"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(dict(kwargs))
        return {"ok": True, "message_id": 888}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_empty_merchant_name_passes_real_verify_and_consume_and_agent_app_role() -> None:
    admin_dsn, agent_dsn = _dsns()
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    settings = Settings(
        proposal_hmac_secret=SecretStr("pg16-merchant-parity-hmac-secret-32b"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            # Verify live runtime role is least-privilege agent_app (never superuser postgres).
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT current_user")
                role_row = await cur.fetchone()
                assert role_row is not None and str(role_row[0]) == "agent_app"

            # Persist L2 proposal with blank merchant_name -> normalized to DISPUTE_ADJUSTMENT.
            async with pool.connection() as conn:
                persisted = await persist_hitl_proposal(
                    conn,
                    settings,
                    account_id=account_id,
                    conversation_id=conv_id,
                    core_account_id="ACC-1001-ACTIVE",
                    tool_name="issue_dispute_adjustment",
                    expected_ledger_version=4,
                    amount_cents=120_000,
                    merchant_name="   ",
                )
                assert persisted.risk_level == "L2"

                # Simulate operator L2 approval in audit.hitl_approvals + audit.hitl_proposals.
                async with conn.cursor() as cur:
                    await cur.execute(
                        "INSERT INTO audit.hitl_approvals "
                        "(proposal_id, operator_id, operator_role, decision) "
                        "VALUES (%s, %s, %s, 'approved')",
                        (persisted.proposal_id, "op-l2-parity", "risk_reviewer"),
                    )
                    await cur.execute(
                        "UPDATE audit.hitl_proposals SET status = 'approved' "
                        "WHERE proposal_id = %s",
                        (persisted.proposal_id,),
                    )

                # Real verify_and_consume_hitl_proposal with normalized merchant_name MUST pass!
                ctx = FinOpsContext(
                    account_id=account_id,
                    conversation_id=conv_id,
                    thread_id=thread_id,
                    job_id=uuid.uuid4(),
                    fencing_epoch=1,
                    operator_role="agent_worker",
                    clearance_level=1,
                    ts=1_700_000_000,
                )
                consumed = await verify_and_consume_hitl_proposal(
                    conn,
                    settings,
                    ctx=ctx,
                    proposal_id=persisted.proposal_id,
                    proposal_hash=persisted.proposal_hash,
                    core_account_id="ACC-1001-ACTIVE",
                    tool_name="issue_dispute_adjustment",
                    amount_cents=120_000,
                    expected_ledger_version=4,
                    required_risk_level="L2",
                    merchant_name=DEFAULT_ADJUSTMENT_MERCHANT_NAME,
                )
                assert consumed.proposal_id == persisted.proposal_id
                assert consumed.approved_operators == 1
    finally:
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            conversation_id=conv_id,
            delivery_ids=[],
            thread_id=thread_id,
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_concurrent_persist_hitl_proposal_creates_single_row() -> None:
    admin_dsn, agent_dsn = _dsns()
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    settings = Settings(
        proposal_hmac_secret=SecretStr("pg16-concurrent-proposal-secret-32b"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )

    try:
        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=5, max_size=8, kwargs={"autocommit": True}
        ) as pool:
            persister = PostgresProposalPersister(pool=pool, settings=settings)

            async def _worker() -> tuple[uuid.UUID, str, bool]:
                async with pool.connection() as conn:
                    res = await persist_hitl_proposal(
                        conn,
                        settings,
                        account_id=account_id,
                        conversation_id=conv_id,
                        core_account_id="ACC-1001-ACTIVE",
                        tool_name="issue_dispute_adjustment",
                        expected_ledger_version=4,
                        amount_cents=140_000,
                        merchant_name="",
                    )
                    return (res.proposal_id, res.proposal_hash, res.reused)

            _ = persister
            results = await asyncio.gather(*(_worker() for _ in range(5)))
            unique_ids = {r[0] for r in results}
            unique_hashes = {r[1] for r in results}
            reused_flags = [r[2] for r in results]
            assert len(unique_ids) == 1
            assert len(unique_hashes) == 1
            assert reused_flags.count(False) == 1
            assert reused_flags.count(True) == 4

            async with pool.connection() as conn, conn.cursor() as cur:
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
            thread_id=thread_id,
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_postgres_risk_classifier_and_stale_fencing_epoch_blocks_resume() -> None:
    admin_dsn, agent_dsn = _dsns()
    run_migrations(conninfo=admin_dsn, migrations_dir=resolve_migrations_dir())
    account_id, conv_id = _unique_ids()
    thread_id = f"conv:{account_id}:{conv_id}"
    delivery_id = f"edge-fence-{uuid.uuid4()}"
    settings = Settings(
        proposal_hmac_secret=SecretStr("pg16-fencing-resume-hmac-secret-32b"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )

    try:
        async with (
            await psycopg.AsyncConnection.connect(agent_dsn, autocommit=True) as conn,
            conn.cursor() as cur,
        ):
            await cur.execute(
                "INSERT INTO audit.agent_jobs "
                "(delivery_id, account_id, conversation_id, message_id, event_type, status, "
                "payload_sha256, redacted_payload) "
                "VALUES (%s, %s, %s, 601, 'message_created', 'queued', %s, '{}'::jsonb)",
                (delivery_id, account_id, conv_id, "c" * 64),
            )

        async with AsyncConnectionPool(
            conninfo=agent_dsn, min_size=1, max_size=4, kwargs={"autocommit": True}
        ) as pool:
            queue = PGJobQueue(pool)
            job = await queue.claim_next_job("worker-fence-a", lease_seconds=90)
            assert job is not None
            assert job.fencing_epoch == 1

            saver = FencedAsyncPostgresSaver(pool)
            persister = PostgresProposalPersister(pool=pool, settings=settings)
            classifier = PostgresRiskClassifier(pool=pool, settings=settings)
            write_ex = _RecordingWriteExecutor()
            l2_json = json.dumps(
                {
                    "action_type": "issue_dispute_adjustment",
                    "amount_cents": 160_000,
                    "merchant_name": "",
                    "cited_chunk_ids": ["FINOPS-POL-002:v1:c0"],
                    "draft_note": "依据 FINOPS-POL-002:v1:c0 提交 L2 调账。",
                },
                ensure_ascii=False,
            )
            fake_llm = DeterministicFakeChatModel(
                script=[
                    LLMResponse(
                        content="查账户政策",
                        model="m",
                        provider="p",
                        tool_calls=(
                            {
                                "id": "f_tc1",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-1001-ACTIVE"},
                            },
                            {"id": "f_tc2", "name": "search_policies", "args": {"query": "调账"}},
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=l2_json, model="m", provider="p"),
                ]
            )
            graph = build_dispute_graph(
                llm_router=LLMRouter(primary=fake_llm),
                read_executor=_StubReadExecutor(),
                write_executor=write_ex,
                proposal_persister=persister,
                settings=settings,
                checkpointer=saver,
                risk_classifier=classifier,
            )
            stale_cfg: RunnableConfig = {
                "configurable": {
                    "thread_id": thread_id,
                    **FencingContext(job.job_id, job.fencing_epoch).to_configurable(),
                }
            }
            initial: DisputeAgentState = {
                "account_id": account_id,
                "conversation_id": conv_id,
                "thread_id": thread_id,
                "caller_clearance": 1,
                "frozen_date_header": "2026-12-30",
                "customer_query": "争议 1600 元",
                "messages": [
                    HumanMessage(
                        id=make_inbound_message_id(account_id, 601), content="争议 1600 元"
                    )
                ],
            }
            await run_dispute_turn(graph, initial, stale_cfg)
            insp = await inspect_thread_state(graph, stale_cfg)
            assert insp.status == "interrupted"
            assert insp.pending_interrupt is not None
            assert insp.pending_interrupt.value["risk_level"] == "L2"

            # Advance fencing_epoch on the job (simulating lease expiration + worker B takeover).
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "UPDATE audit.agent_jobs SET fencing_epoch = fencing_epoch + 1 "
                    "WHERE job_id = %s",
                    (job.job_id,),
                )

            # Resuming with stale epoch=1 MUST raise FencingError and execute ZERO core writes!
            with pytest.raises(FencingError):
                await resume_dispute_turn(
                    graph,
                    stale_cfg,
                    {"status": "approved", "operator_ids": ["op-1"]},
                )
            assert len(write_ex.adjustments) == 0
    finally:
        await _cleanup(
            admin_dsn,
            account_id=account_id,
            conversation_id=conv_id,
            delivery_ids=[delivery_id],
            thread_id=thread_id,
        )
