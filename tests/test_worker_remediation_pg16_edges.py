"""Live PG16 adversarial regression tests for worker/graph findings F-01 through F-04."""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from typing import Any, cast

import psycopg
import pytest
from cryptography.fernet import Fernet
from langchain_core.runnables import RunnableConfig
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from finops_agent.agent.graph import build_dispute_graph, inspect_thread_state
from finops_agent.agent.proposals import PostgresProposalPersister, PostgresRiskClassifier
from finops_agent.config import Settings
from finops_agent.db.checkpointer import FencedAsyncPostgresSaver
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.worker.dispatcher import DisputeJobDispatcher
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_RESUME,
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


def _settings(fernet_key: str) -> Settings:
    return Settings(
        _env_file=None,
        APP_ENV="test",
        proposal_hmac_secret=SecretStr("pg16-worker-remediation-proposal-secret"),
        pii_vault_fernet_key=SecretStr(fernet_key),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
        hitl_daily_frequency_limit=3,
        hitl_split_window_hours=24,
    )


class _ReadExec:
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


class _WriteExec:
    def __init__(self) -> None:
        self.calls: int = 0
        self.notes: list[str] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        self.calls += 1
        return {"ok": True, "transaction_id": f"TX-WR-{self.calls}"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(str(kwargs.get("idempotency_key", "")))
        return {"ok": True, "message_id": 9901}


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
                f"wrem-{uuid.uuid4().hex[:12]}",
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


class _FailNextAputFencedSaver(FencedAsyncPostgresSaver):
    """Real PG16 fenced saver that fails the next ``aput`` after ``aput_writes`` succeeds."""

    def __init__(self, pool: AsyncConnectionPool[Any]) -> None:
        super().__init__(pool)
        self.fail_next_aput = False
        self.aput_writes_seen = 0

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Any,
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.aput_writes_seen += 1
        await super().aput_writes(config, writes, task_id, task_path)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Any,
        metadata: Any,
        new_versions: Any,
    ) -> RunnableConfig:
        if self.fail_next_aput and self.aput_writes_seen > 0:
            self.fail_next_aput = False
            raise RuntimeError("pg16_simulated_aput_failure_after_writes")
        return await super().aput(config, checkpoint, metadata, new_versions)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_f01_expired_lease_blocks_complete_job_and_worker_skips_complete_fail() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id = int(uuid.uuid4().int % 200_000) + 1_100_000
    settings = _settings(Fernet.generate_key().decode("ascii"))

    try:
        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
            job_id = await _enqueue_msg_job(
                pool,
                account_id=account_id,
                conversation_id=1,
                message_id=1,
                content="expired lease check",
            )
            claimed = await queue.claim_next_job("worker-exp", lease_seconds=60)
            assert claimed is not None and claimed.job_id == job_id

            # Expire lease WITHOUT bumping fencing_epoch.
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.agent_jobs
                    SET lease_until = NOW() - INTERVAL '10 seconds'
                    WHERE job_id = %s
                    """,
                    (job_id,),
                )

            assert await queue.complete_job(job_id, "worker-exp", claimed.fencing_epoch) is False
            assert (
                await queue.requeue_deferred_job(
                    job_id,
                    "worker-exp",
                    claimed.fencing_epoch,
                    delay_seconds=5.0,
                    reason="expired",
                )
                is False
            )

            # End-to-end AsyncJobWorker + DisputeJobDispatcher hits FencingError via checkpointer
            # and never marks the job completed or failed.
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
                read_executor=_ReadExec("ACC-F01"),
                write_executor=_WriteExec(),
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                checkpointer=FencedAsyncPostgresSaver(pool),
                risk_classifier=PostgresRiskClassifier(pool=pool, settings=settings),
            )

            class _SingleClaimQueue:
                def __init__(self, inner: PGJobQueue, preclaimed: Any) -> None:
                    self._inner = inner
                    self._preclaimed = preclaimed

                async def claim_next_job(self, *_args: Any, **_kwargs: Any) -> Any:
                    item, self._preclaimed = self._preclaimed, None
                    return item

                async def renew_lease(self, *args: Any, **kwargs: Any) -> bool:
                    return await self._inner.renew_lease(*args, **kwargs)

                async def complete_job(self, *args: Any, **kwargs: Any) -> bool:
                    return await self._inner.complete_job(*args, **kwargs)

                async def fail_job(self, *args: Any, **kwargs: Any) -> bool:
                    return await self._inner.fail_job(*args, **kwargs)

                async def requeue_deferred_job(self, *args: Any, **kwargs: Any) -> bool:
                    return await self._inner.requeue_deferred_job(*args, **kwargs)

            dispatcher = DisputeJobDispatcher(graph=graph)
            worker = AsyncJobWorker(
                cast(Any, _SingleClaimQueue(queue, claimed)),
                dispatcher,
                worker_id="worker-exp",
                concurrency=1,
                lease_seconds=60,
                heartbeat_seconds=20,
            )
            assert await worker.run_once() is True

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status, fencing_epoch FROM audit.agent_jobs WHERE job_id = %s",
                    (job_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                assert str(row[0]) == "running"
                assert int(row[1]) == claimed.fencing_epoch
    finally:
        await _cleanup(admin_dsn, account_id=account_id, thread_like=f"conv:{account_id}:%")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_f02_worker_requeues_deferred_message_without_incrementing_attempts() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id = int(uuid.uuid4().int % 200_000) + 1_200_000
    conv_id = 10
    settings = _settings(Fernet.generate_key().decode("ascii"))
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "PG_DEF",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 提交 L2 调账。",
        },
        ensure_ascii=False,
    )

    try:
        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)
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
                                "args": {"core_account_id": "ACC-F02"},
                            },
                            {"id": "t2", "name": "search_policies", "args": {"query": "调账"}},
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=l2_json, model="m", provider="p"),
                ]
            )
            graph = build_dispute_graph(
                llm_router=LLMRouter(primary=llm),
                read_executor=_ReadExec("ACC-F02"),
                write_executor=_WriteExec(),
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                checkpointer=FencedAsyncPostgresSaver(pool),
                risk_classifier=PostgresRiskClassifier(pool=pool, settings=settings),
            )
            dispatcher = DisputeJobDispatcher(graph=graph, defer_delay_seconds=12.0)
            worker = AsyncJobWorker(
                queue, dispatcher, concurrency=1, lease_seconds=30, heartbeat_seconds=10
            )

            # First job runs to HITL interrupt.
            await _enqueue_msg_job(
                pool, account_id=account_id, conversation_id=conv_id, message_id=1, content="first"
            )
            assert await worker.run_once() is True

            # Insert second message and mark the proposal non-pending so claim_next_job delivers
            # it to the worker while the LangGraph thread is still in 'interrupted' state.
            job2_id = await _enqueue_msg_job(
                pool, account_id=account_id, conversation_id=conv_id, message_id=2, content="second"
            )
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "UPDATE audit.hitl_proposals SET status = 'approved' WHERE account_id = %s",
                    (account_id,),
                )

            assert await worker.run_once() is True

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT status, attempt_count, (available_at > NOW() + INTERVAL '5 seconds')
                    FROM audit.agent_jobs
                    WHERE job_id = %s
                    """,
                    (job2_id,),
                )
                row = await cur.fetchone()
                assert row is not None
                assert str(row[0]) == "queued"
                # claim_next_job incremented 0->1; requeue_deferred_job must NOT increment further.
                assert int(row[1]) == 1
                assert bool(row[2]) is True

                await cur.execute(
                    "SELECT event_type FROM audit.audit_events WHERE job_id = %s ORDER BY created_at DESC LIMIT 1",
                    (job2_id,),
                )
                ev = await cur.fetchone()
                assert ev is not None and str(ev[0]) == "worker.job_deferred"

            # Verify invalid delay_seconds rejected by PGJobQueue.requeue_deferred_job.
            for bad in (True, 0.0, -5.0, float("nan"), float("inf")):
                with pytest.raises(ValueError):
                    await queue.requeue_deferred_job(
                        job2_id, "w", 1, delay_seconds=cast(float, bad), reason="bad"
                    )
    finally:
        await _cleanup(admin_dsn, account_id=account_id, thread_like=f"conv:{account_id}:%")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pg16_f03_and_f04_aput_recovery_and_prior_job_recovery_execute_new_message() -> None:
    env = _IntegrationEnv()
    admin_dsn = _dsn(env, user=env.superuser, password=env.superuser_password.get_secret_value())
    agent_dsn = _dsn(env, user=env.agent_user, password=env.agent_password.get_secret_value())
    account_id = int(uuid.uuid4().int % 200_000) + 1_300_000
    settings = _settings(Fernet.generate_key().decode("ascii"))
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "PG_APUT",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 提交 L2 调账。",
        },
        ensure_ascii=False,
    )
    l1_json = json.dumps(
        {
            "action_type": "none",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 核验。",
        },
        ensure_ascii=False,
    )

    try:
        async with _agent_pool(agent_dsn) as pool:
            await _assert_agent_app(pool)
            queue = PGJobQueue(pool)

            # F-03: real PG16 aput failure after aput_writes during approval_resume
            saver_f03 = _FailNextAputFencedSaver(pool)
            writer_f03 = _WriteExec()
            llm_f03 = DeterministicFakeChatModel(
                script=[
                    LLMResponse(
                        content="查账户和政策",
                        model="m",
                        provider="p",
                        tool_calls=(
                            {
                                "id": "a1",
                                "name": "get_account_summary",
                                "args": {"core_account_id": "ACC-F03"},
                            },
                            {"id": "a2", "name": "search_policies", "args": {"query": "调账"}},
                        ),
                    ),
                    LLMResponse(content="done", model="m", provider="p"),
                    LLMResponse(content=l2_json, model="m", provider="p"),
                ]
            )
            graph_f03 = build_dispute_graph(
                llm_router=LLMRouter(primary=llm_f03),
                read_executor=_ReadExec("ACC-F03"),
                write_executor=writer_f03,
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                checkpointer=saver_f03,
                risk_classifier=PostgresRiskClassifier(pool=pool, settings=settings),
            )
            dispatcher_f03 = DisputeJobDispatcher(graph=graph_f03)
            worker_f03 = AsyncJobWorker(
                queue, dispatcher_f03, concurrency=1, lease_seconds=30, heartbeat_seconds=10
            )
            await _enqueue_msg_job(
                pool, account_id=account_id, conversation_id=30, message_id=1, content="f03-init"
            )
            assert await worker_f03.run_once() is True

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT proposal_id FROM audit.hitl_proposals WHERE account_id = %s AND conversation_id = 30",
                    (account_id,),
                )
                prow = await cur.fetchone()
                assert prow is not None
                pid = str(prow[0])
                await cur.execute(
                    "UPDATE audit.hitl_proposals SET status = 'approved' WHERE proposal_id = %s",
                    (uuid.UUID(pid),),
                )

            resume_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=30,
                job_kind=JOB_KIND_APPROVAL_RESUME,
                delivery_id=f"f03-resume:{pid}",
                payload={"proposal_id": pid, "status": "approved", "operator_ids": ["op-1"]},
            )
            assert resume_id is not None

            saver_f03.aput_writes_seen = 0
            saver_f03.fail_next_aput = True
            assert await worker_f03.run_once() is True  # fails & requeues resume job

            insp = await inspect_thread_state(
                graph_f03, {"configurable": {"thread_id": f"conv:{account_id}:30"}}
            )
            assert insp.status == "in_progress"

            # Retry recovers cleanly and executes approved write exactly once.
            assert await worker_f03.run_once() is True
            assert writer_f03.calls == 1

            # F-04: job_1 dead-lettered mid-flight -> job_2 recovers job_1 AND executes job_2.
            saver_f04 = _FailNextAputFencedSaver(pool)
            writer_f04 = _WriteExec()
            llm_f04 = DeterministicFakeChatModel(
                script=[
                    LLMResponse(content="j1-done", model="m", provider="p"),
                    LLMResponse(content=l1_json, model="m", provider="p"),
                    LLMResponse(content="j2-done", model="m", provider="p"),
                    LLMResponse(content=l1_json, model="m", provider="p"),
                ]
            )
            graph_f04 = build_dispute_graph(
                llm_router=LLMRouter(primary=llm_f04),
                read_executor=_ReadExec("ACC-F04"),
                write_executor=writer_f04,
                proposal_persister=PostgresProposalPersister(pool=pool, settings=settings),
                settings=settings,
                checkpointer=saver_f04,
                risk_classifier=PostgresRiskClassifier(pool=pool, settings=settings),
            )
            dispatcher_f04 = DisputeJobDispatcher(graph=graph_f04)
            worker_f04 = AsyncJobWorker(
                queue,
                dispatcher_f04,
                concurrency=1,
                lease_seconds=30,
                heartbeat_seconds=10,
                max_attempts=1,
            )
            job1_id = await _enqueue_msg_job(
                pool, account_id=account_id, conversation_id=40, message_id=41, content="f04-j1"
            )
            saver_f04.aput_writes_seen = 0
            saver_f04.fail_next_aput = True
            assert await worker_f04.run_once() is True

            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT status FROM audit.agent_jobs WHERE job_id = %s",
                    (job1_id,),
                )
                assert await cur.fetchone() == ("dead_letter",)

            job2_id = await _enqueue_msg_job(
                pool, account_id=account_id, conversation_id=40, message_id=42, content="f04-j2"
            )
            assert await worker_f04.run_once() is True
            assert len(writer_f04.notes) == 2
            assert any(f"job-{job1_id.hex}" in k for k in writer_f04.notes)
            assert any(f"job-{job2_id.hex}" in k for k in writer_f04.notes)
    finally:
        await _cleanup(admin_dsn, account_id=account_id, thread_like=f"conv:{account_id}:%")
