"""Live PG16 integration tests for worker dispatcher, fencing, drain, and PostgresRiskClassifier."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import psycopg
import pytest
from cryptography.fernet import Fernet
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.agent.graph import AdjudicationDecision, build_dispute_graph
from finops_agent.agent.proposals import PostgresProposalPersister, PostgresRiskClassifier
from finops_agent.config import Settings
from finops_agent.db.checkpointer import FencedAsyncPostgresSaver
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.worker.dispatcher import DisputeJobDispatcher
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    FencingError,
    PGJobQueue,
)
from finops_agent.worker.runner import AsyncJobWorker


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


def _dsn(env: _IntegrationEnv, *, user: str, password: str) -> str:
    return make_conninfo(
        host=env.postgres_host,
        port=env.postgres_port,
        dbname=env.agent_db,
        user=user,
        password=password,
        connect_timeout=5,
    )


def _agent_pool(agent_dsn: str) -> AsyncConnectionPool[Any]:
    return AsyncConnectionPool(
        conninfo=agent_dsn,
        min_size=1,
        max_size=6,
        check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True},
    )


async def _assert_agent_app(pool: AsyncConnectionPool[Any]) -> None:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute("SELECT current_user")
        row = await cur.fetchone()
    assert row is not None and str(row[0]) == "agent_app"


async def _cleanup(admin_dsn: str, *, account_id: int, thread_like: str) -> None:
    async with (
        await psycopg.AsyncConnection.connect(admin_dsn, autocommit=True) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute("DELETE FROM audit.hitl_proposals WHERE account_id = %s", (account_id,))
        for stmt in (
            "DELETE FROM audit.audit_events WHERE thread_id LIKE %s",
            "DELETE FROM audit.pii_vault WHERE session_id LIKE %s",
            "DELETE FROM langgraph.checkpoint_writes WHERE thread_id LIKE %s",
            "DELETE FROM langgraph.checkpoint_blobs WHERE thread_id LIKE %s",
            "DELETE FROM langgraph.checkpoints WHERE thread_id LIKE %s",
        ):
            await cur.execute(stmt, (thread_like,))
        await cur.execute("DELETE FROM audit.agent_jobs WHERE account_id = %s", (account_id,))


class _StubReadExec:
    def __init__(self, core_account_id: str) -> None:
        self._cid = core_account_id

    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"chunks": [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"}]}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {
            "found": True,
            "account": {
                "core_account_id": self._cid,
                "ledger_version": 1,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 500_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"core_account_id": self._cid, "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"disputes": []}


class _StubWriteExec:
    def __init__(self) -> None:
        self.adjustments: list[dict[str, Any]] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        self.adjustments.append(dict(kwargs))
        return {"ok": True, "transaction_id": "TX-PG16-1"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"ok": True, "message_id": 8801}


def _runtime_settings(fernet_key: str) -> Settings:
    return Settings(
        _env_file=None,
        APP_ENV="test",
        proposal_hmac_secret=SecretStr("pg16-worker-runtime-proposal-hmac-secret"),
        pii_vault_fernet_key=SecretStr(fernet_key),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
        hitl_daily_frequency_limit=3,
        hitl_split_window_hours=24,
    )


async def _enqueue_msg_job(
    pool: AsyncConnectionPool[Any],
    *,
    account_id: int,
    conversation_id: int,
    message_id: int,
    content: str,
) -> uuid.UUID:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO audit.agent_jobs (
                delivery_id, account_id, conversation_id, message_id,
                event_type, job_kind, priority, status, payload_sha256, redacted_payload
            )
            VALUES (%s, %s, %s, %s, 'message_created', 'chatwoot_message', 10, 'queued', %s, %s::jsonb)
            RETURNING job_id
            """,
            (
                f"wk-{uuid.uuid4().hex[:12]}",
                account_id,
                conversation_id,
                message_id,
                "d" * 64,
                json.dumps({"redacted_content": content}, ensure_ascii=False),
            ),
        )
        row = await cur.fetchone()
    assert row is not None
    return row[0] if isinstance(row[0], uuid.UUID) else uuid.UUID(str(row[0]))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_worker_full_hitl_resume_expire_and_drain() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id = int(uuid.uuid4().int % 200_000) + 800_000
    conv_resume = 101
    conv_expire = 102
    settings = _runtime_settings(Fernet.generate_key().decode("ascii"))
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 120_000,
            "merchant_name": "PG_SHOP",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 提交 L2 调账。",
        },
        ensure_ascii=False,
    )

    try:
        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
            checkpointer = FencedAsyncPostgresSaver(pool)
            persister = PostgresProposalPersister(pool=pool, settings=settings)
            classifier = PostgresRiskClassifier(pool=pool, settings=settings)
            writer = _StubWriteExec()
            llm = DeterministicFakeChatModel(
                script=[
                    LLMResponse(
                        content="查账户和政策",
                        model="m",
                        provider="p",
                        tool_calls=(
                            {
                                "id": "t1",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-WK"},
                            },
                            {"id": "t2", "name": "search_policies", "args": {"query": "调账"}},
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=l2_json, model="m", provider="p"),
                    LLMResponse(
                        content="查账户和政策",
                        model="m",
                        provider="p",
                        tool_calls=(
                            {
                                "id": "t3",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-WK"},
                            },
                            {"id": "t4", "name": "search_policies", "args": {"query": "调账"}},
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=l2_json, model="m", provider="p"),
                ]
            )
            graph = build_dispute_graph(
                llm_router=LLMRouter(primary=llm),
                read_executor=_StubReadExec("ACC-WK"),
                write_executor=writer,
                proposal_persister=persister,
                settings=settings,
                checkpointer=checkpointer,
                risk_classifier=classifier,
            )
            dispatcher = DisputeJobDispatcher(graph=graph)
            worker = AsyncJobWorker(
                queue, dispatcher, concurrency=1, lease_seconds=30, heartbeat_seconds=10
            )

            # (a) chatwoot_message -> HITL interrupt -> approval_resume -> executed
            await _enqueue_msg_job(
                pool,
                account_id=account_id,
                conversation_id=conv_resume,
                message_id=1,
                content="核查扣款",
            )
            assert await worker.run_once() is True
            assert writer.adjustments == []

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT proposal_id FROM audit.hitl_proposals WHERE account_id = %s AND conversation_id = %s",
                    (account_id, conv_resume),
                )
                prow = await cur.fetchone()
                assert prow is not None
                pid_resume = str(prow[0])
                await cur.execute(
                    "UPDATE audit.hitl_proposals SET status = 'approved' WHERE proposal_id = %s",
                    (uuid.UUID(pid_resume),),
                )

            await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_resume,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=f"resume:{pid_resume}",
                payload={
                    "proposal_id": pid_resume,
                    "status": "approved",
                    "operator_ids": ["op-pg"],
                },
            )
            assert await worker.run_once() is True
            assert len(writer.adjustments) == 1

            # (b) chatwoot_message -> HITL interrupt -> approval_expire -> END + idempotent no-op
            await _enqueue_msg_job(
                pool,
                account_id=account_id,
                conversation_id=conv_expire,
                message_id=2,
                content="核查过期",
            )
            assert await worker.run_once() is True
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT proposal_id FROM audit.hitl_proposals WHERE account_id = %s AND conversation_id = %s",
                    (account_id, conv_expire),
                )
                prow2 = await cur.fetchone()
                assert prow2 is not None
                pid_expire = str(prow2[0])
                await cur.execute(
                    "UPDATE audit.hitl_proposals SET status = 'expired' WHERE proposal_id = %s",
                    (uuid.UUID(pid_expire),),
                )

            await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_expire,
                job_kind=JOB_KIND_APPROVAL_EXPIRE,
                delivery_id=f"expire:{pid_expire}",
                payload={"proposal_id": pid_expire, "status": "expired"},
            )
            assert await worker.run_once() is True
            assert len(writer.adjustments) == 1

            # Re-enqueueing expire on completed thread is an idempotent no-op completion
            await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conv_expire,
                job_kind=JOB_KIND_APPROVAL_EXPIRE,
                delivery_id=f"expire-dup:{pid_expire}",
                payload={"proposal_id": pid_expire, "status": "expired"},
            )
            assert await worker.run_once() is True

            # (c) Two-phase drain completes an in-flight PG16 job without cancelling it
            inflight_started = asyncio.Event()
            drained_job_id = await _enqueue_msg_job(
                pool,
                account_id=account_id,
                conversation_id=103,
                message_id=3,
                content="优雅停机测试",
            )

            async def _slow_pg_handler(_job: Any) -> None:
                inflight_started.set()
                await asyncio.sleep(0.25)

            drain_worker = AsyncJobWorker(
                queue,
                _slow_pg_handler,
                concurrency=1,
                lease_seconds=10,
                heartbeat_seconds=2,
                poll_interval_seconds=0.05,
            )
            await drain_worker.start()
            await asyncio.wait_for(inflight_started.wait(), timeout=2.0)
            await drain_worker.stop(drain_timeout_seconds=3.0)

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM audit.agent_jobs WHERE job_id = %s",
                    (drained_job_id,),
                )
                drow = await cur.fetchone()
                assert drow is not None and str(drow[0]) == "completed"
    finally:
        await _cleanup(admin_dsn, account_id=account_id, thread_like=f"conv:{account_id}:%")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_fencing_error_does_not_overwrite_newer_epoch_and_db_error_propagates() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id = int(uuid.uuid4().int % 200_000) + 900_000
    settings = _runtime_settings(Fernet.generate_key().decode("ascii"))

    try:
        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
            job_id = await _enqueue_msg_job(
                pool,
                account_id=account_id,
                conversation_id=201,
                message_id=1,
                content="fencing check",
            )
            claimed = await queue.claim_next_job("worker-old", lease_seconds=60)
            assert claimed is not None and claimed.job_id == job_id
            old_epoch = claimed.fencing_epoch

            # Simulate newer worker takeover bumping fencing_epoch
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET lease_owner = 'worker-new',
                        fencing_epoch = fencing_epoch + 1,
                        lease_until = %s
                    WHERE job_id = %s
                    """,
                    (datetime.now(UTC) + timedelta(minutes=5), job_id),
                )

            checkpointer = FencedAsyncPostgresSaver(pool)
            llm = DeterministicFakeChatModel(
                script=[
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(
                        content=json.dumps({"action_type": "none", "draft_note": "ok"}),
                        model="m",
                        provider="p",
                    ),
                ]
            )
            graph = build_dispute_graph(
                llm_router=LLMRouter(primary=llm),
                read_executor=_StubReadExec("ACC-FE"),
                write_executor=_StubWriteExec(),
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                checkpointer=checkpointer,
                risk_classifier=PostgresRiskClassifier(pool=pool, settings=settings),
            )
            dispatcher = DisputeJobDispatcher(graph=graph)
            # Stale epoch job hits FencingError and returns 'fenced' without overwriting worker-new
            assert await dispatcher.dispatch(claimed) == "fenced"

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, lease_owner, fencing_epoch FROM audit.agent_jobs WHERE job_id = %s",
                    (job_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                assert str(row[0]) == "running"
                assert str(row[1]) == "worker-new"
                assert int(row[2]) == old_epoch + 1

            # Verify PostgresRiskClassifier DB error propagates out of adjudicate without burning retries
            broken_pool = AsyncConnectionPool(
                conninfo=agent_dsn,
                min_size=0,
                max_size=1,
                open=False,
            )
            llm_db_err = DeterministicFakeChatModel(
                script=[
                    LLMResponse(
                        content="get acct",
                        model="m",
                        provider="p",
                        tool_calls=(
                            {
                                "id": "db1",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-ERR"},
                            },
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(
                        content=json.dumps(
                            {
                                "action_type": "issue_dispute_adjustment",
                                "amount_cents": 120_000,
                                "merchant_name": "ERR_SHOP",
                                "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
                                "draft_note": "L2",
                            }
                        ),
                        model="m",
                        provider="p",
                    ),
                ]
            )
            broken_graph = build_dispute_graph(
                llm_router=LLMRouter(primary=llm_db_err),
                read_executor=_StubReadExec("ACC-ERR"),
                write_executor=_StubWriteExec(),
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                risk_classifier=PostgresRiskClassifier(pool=broken_pool, settings=settings),
            )
            with pytest.raises((psycopg.Error, RuntimeError, FencingError)):
                await broken_graph.ainvoke(
                    {
                        "account_id": account_id,
                        "conversation_id": 202,
                        "thread_id": f"conv:{account_id}:202",
                        "customer_query": "q",
                    },
                    config={"configurable": {"thread_id": f"conv:{account_id}:202"}},
                )
            assert len(llm_db_err.calls) == 3

            # Verify direct AdjudicationDecision compatibility
            dec = AdjudicationDecision(
                action_type="none",
                draft_note="ok",
            )
            assert dec.action_type == "none"
    finally:
        await _cleanup(admin_dsn, account_id=account_id, thread_like=f"conv:{account_id}:%")
