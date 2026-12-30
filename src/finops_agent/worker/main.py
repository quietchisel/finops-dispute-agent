"""Dedicated ``agent-worker`` process entrypoint with PG16 watchdog and graceful drain."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from typing import Any

from psycopg_pool import AsyncConnectionPool

from finops_agent.agent.graph import build_dispute_graph
from finops_agent.agent.proposals import PostgresProposalPersister, PostgresRiskClassifier
from finops_agent.config import Settings
from finops_agent.db.checkpointer import FencedAsyncPostgresSaver
from finops_agent.llm.router import build_llm_router_from_settings
from finops_agent.mcp.client import MCPReadClient, MCPWriteClient
from finops_agent.observability.langfuse_client import (
    init_langfuse_client,
    shutdown_langfuse_client,
)
from finops_agent.worker.dispatcher import DisputeJobDispatcher
from finops_agent.worker.queue import PGJobQueue
from finops_agent.worker.runner import AsyncJobWorker
from finops_agent.worker.watchdog import expire_overdue_proposals

logger = logging.getLogger(__name__)


async def run_watchdog_loop(
    pool: AsyncConnectionPool[Any],
    queue: PGJobQueue,
    *,
    stop_event: asyncio.Event,
    interval_seconds: float,
    batch_size: int = 50,
) -> None:
    """Periodically expire overdue HITL proposals without crashing on transient DB errors."""
    while not stop_event.is_set():
        try:
            expired_ids = await expire_overdue_proposals(pool, queue, batch_size=batch_size)
            if expired_ids:
                logger.info("Expired %d overdue HITL proposal(s)", len(expired_ids))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Watchdog tick failed transiently error_type=%s",
                type(exc).__name__,
            )

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)


def _install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    shutdown_event: asyncio.Event,
) -> None:
    def _request_shutdown(sig_name: str) -> None:
        logger.info("Received signal %s; starting graceful worker shutdown", sig_name)
        shutdown_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _request_shutdown, sig.name)
        except (NotImplementedError, RuntimeError):
            signal.signal(
                sig,
                lambda _signum, _frame, name=sig.name: loop.call_soon_threadsafe(
                    _request_shutdown, name
                ),
            )


async def run_worker_service(settings: Settings | None = None) -> None:
    """Wire and run the ``agent-worker`` service with strict shutdown ordering."""
    resolved = settings or Settings()
    logging.basicConfig(level=getattr(logging, resolved.log_level.strip().upper(), logging.INFO))

    conninfo = resolved.build_db_conninfo()
    if not conninfo:
        raise ValueError("Database connection settings are required for agent-worker.")

    # Fail-closed Langfuse initialization preserves APP_ENV=production masking enforcement.
    langfuse_client = init_langfuse_client(resolved)

    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=conninfo,
        min_size=1,
        max_size=max(4, resolved.worker_concurrency + 2),
        check=AsyncConnectionPool.check_connection,
        kwargs={"autocommit": True},
        open=False,
    )
    watchdog_stop = asyncio.Event()
    shutdown_event = asyncio.Event()
    watchdog_task: asyncio.Task[None] | None = None
    worker: AsyncJobWorker | None = None
    worker_task: asyncio.Task[None] | None = None

    try:
        await pool.open(wait=True, timeout=float(resolved.db_connect_timeout_seconds))

        checkpointer = FencedAsyncPostgresSaver(pool)
        queue = PGJobQueue(
            pool,
            default_lease_seconds=float(resolved.worker_lease_seconds),
            default_max_attempts=resolved.worker_max_attempts,
        )
        llm_router = build_llm_router_from_settings(resolved)
        proposal_persister = PostgresProposalPersister(pool=pool, settings=resolved)
        risk_classifier = PostgresRiskClassifier(pool=pool, settings=resolved)
        read_client = MCPReadClient(
            base_url=resolved.mcp_internal_base_url,
            hmac_secret=resolved.mcp_context_hmac_secret,
            timeout_seconds=resolved.mcp_http_timeout_seconds,
        )
        write_client = MCPWriteClient(
            base_url=resolved.mcp_internal_base_url,
            hmac_secret=resolved.mcp_context_hmac_secret,
            timeout_seconds=resolved.mcp_http_timeout_seconds,
        )
        graph = build_dispute_graph(
            llm_router=llm_router,
            read_executor=read_client,
            write_executor=write_client,
            proposal_persister=proposal_persister,
            settings=resolved,
            checkpointer=checkpointer,
            risk_classifier=risk_classifier,
        )
        dispatcher = DisputeJobDispatcher(
            graph=graph,
            langfuse_client=langfuse_client,
        )
        worker = AsyncJobWorker(
            queue,
            dispatcher,
            concurrency=resolved.worker_concurrency,
            lease_seconds=float(resolved.worker_lease_seconds),
            heartbeat_seconds=float(resolved.worker_heartbeat_seconds),
            poll_interval_seconds=resolved.worker_poll_interval_seconds,
            max_attempts=resolved.worker_max_attempts,
            drain_timeout_seconds=resolved.worker_drain_timeout_seconds,
        )

        loop = asyncio.get_running_loop()
        _install_signal_handlers(loop, shutdown_event)

        watchdog_task = asyncio.create_task(
            run_watchdog_loop(
                pool,
                queue,
                stop_event=watchdog_stop,
                interval_seconds=resolved.worker_watchdog_interval_seconds,
            ),
            name="finops-hitl-watchdog",
        )
        worker_task = asyncio.create_task(worker.run(), name="finops-agent-worker")

        await shutdown_event.wait()
    finally:
        # Strict shutdown order:
        # 1. Two-phase drain of active worker jobs
        if worker is not None:
            await worker.stop(drain_timeout_seconds=resolved.worker_drain_timeout_seconds)
        if worker_task is not None and not worker_task.done():
            worker_task.cancel()
        if worker_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await worker_task

        # 2. Stop & cancel watchdog background loop
        watchdog_stop.set()
        if watchdog_task is not None:
            if not watchdog_task.done():
                watchdog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await watchdog_task

        # 3. Flush & shut down Langfuse within hard timeout
        if langfuse_client is not None:
            await asyncio.to_thread(
                shutdown_langfuse_client,
                langfuse_client,
                timeout_seconds=3.0,
            )

        # 4. Close PG16 connection pool
        with contextlib.suppress(Exception):
            await pool.close()


def main() -> None:
    """Synchronous CLI entrypoint invoked by ``python -m finops_agent.worker``."""
    asyncio.run(run_worker_service())


__all__ = ["main", "run_watchdog_loop", "run_worker_service"]
