"""Multi-conversation async worker runner with heartbeat lease renewal and fencing."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import socket
import time
import uuid
from collections.abc import Awaitable, Callable

from finops_agent.privacy import PIIRedactor
from finops_agent.worker.queue import (
    DeferJobError,
    FencingError,
    JobRecord,
    PGJobQueue,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

JobHandler = Callable[[JobRecord], Awaitable[None]]


class AsyncJobWorker:
    """Concurrent pure-PostgreSQL async worker skeleton with anti-split-brain fencing.

    Each worker runs ``concurrency`` independent async slots. PostgreSQL's
    per-conversation serialization ensures two slots never process the same
    ``conversation_id`` simultaneously while allowing distinct conversations to
    run concurrently. A background heartbeat task renews each job's lease and
    immediately cancels the in-flight handler if the worker is fenced out.
    """

    def __init__(
        self,
        queue: PGJobQueue,
        handler: JobHandler,
        *,
        worker_id: str | None = None,
        concurrency: int = 4,
        lease_seconds: float = 90,
        heartbeat_seconds: float = 30,
        poll_interval_seconds: float = 0.2,
        max_attempts: int = 3,
        drain_timeout_seconds: float = 25.0,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be >= 1.")
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive.")
        if heartbeat_seconds <= 0:
            raise ValueError("heartbeat_seconds must be positive.")
        if heartbeat_seconds >= lease_seconds:
            raise ValueError("heartbeat_seconds must be strictly less than lease_seconds.")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive.")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1.")
        if (
            isinstance(drain_timeout_seconds, bool)
            or not math.isfinite(drain_timeout_seconds)
            or drain_timeout_seconds < 0.0
        ):
            raise ValueError("drain_timeout_seconds must be a finite non-negative number.")

        self._queue = queue
        self._handler = handler
        self.worker_id = (
            worker_id.strip()
            if worker_id and worker_id.strip()
            else f"worker-{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        )
        self._concurrency = concurrency
        self._lease_seconds = float(lease_seconds)
        self._heartbeat_seconds = float(heartbeat_seconds)
        self._poll_interval_seconds = float(poll_interval_seconds)
        self._max_attempts = max_attempts
        self._drain_timeout_seconds = float(drain_timeout_seconds)
        self._redactor = PIIRedactor()

        self._stop_event = asyncio.Event()
        self._slot_tasks: list[asyncio.Task[None]] = []

    def _slot_identity(self, slot_index: int) -> str:
        if self._concurrency == 1:
            return self.worker_id
        return f"{self.worker_id}:slot-{slot_index}"

    async def start(self) -> None:
        """Spawn ``concurrency`` background worker polling slots."""
        if self._slot_tasks:
            return
        self._stop_event.clear()
        self._slot_tasks = [
            asyncio.create_task(
                self._slot_loop(self._slot_identity(idx)),
                name=f"finops-worker-{self._slot_identity(idx)}",
            )
            for idx in range(self._concurrency)
        ]

    async def run(self) -> None:
        """Start all worker slots and wait until ``stop()`` is requested."""
        await self.start()
        try:
            await asyncio.gather(*self._slot_tasks)
        finally:
            self._slot_tasks.clear()

    async def stop(self, *, drain_timeout_seconds: float | None = None) -> None:
        """Two-phase graceful shutdown: stop claiming, drain in-flight jobs, then cancel stragglers."""
        if drain_timeout_seconds is None:
            effective_drain = self._drain_timeout_seconds
        else:
            if (
                isinstance(drain_timeout_seconds, bool)
                or not math.isfinite(drain_timeout_seconds)
                or drain_timeout_seconds < 0.0
            ):
                raise ValueError("drain_timeout_seconds must be a finite non-negative number.")
            effective_drain = float(drain_timeout_seconds)

        # Phase 1: signal idle slots to stop claiming new jobs while active jobs drain.
        self._stop_event.set()
        if not self._slot_tasks:
            return

        tasks = list(self._slot_tasks)
        pending: set[asyncio.Task[None]] = {t for t in tasks if not t.done()}
        if pending and effective_drain > 0.0:
            _done, pending = await asyncio.wait(pending, timeout=effective_drain)

        # Phase 2: cancel only straggler tasks remaining after the drain timeout.
        for task in pending:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._slot_tasks.clear()

    async def run_once(self, *, slot_worker_id: str | None = None) -> bool:
        """Claim and execute at most one job; returns ``True`` if a job was claimed."""
        effective_worker_id = slot_worker_id or self.worker_id
        job = await self._queue.claim_next_job(
            effective_worker_id,
            lease_seconds=self._lease_seconds,
        )
        if job is None:
            return False

        await self._execute_job(job, effective_worker_id)
        return True

    async def _slot_loop(self, slot_worker_id: str) -> None:
        while not self._stop_event.is_set():
            try:
                processed = await self.run_once(slot_worker_id=slot_worker_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.error(
                    "Unhandled worker loop error in slot=%s error_type=%s",
                    slot_worker_id,
                    type(exc).__name__,
                )
                processed = False

            if not processed and not self._stop_event.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._poll_interval_seconds,
                    )

    async def _heartbeat_loop(
        self,
        job: JobRecord,
        slot_worker_id: str,
        job_task: asyncio.Task[None],
        fenced_event: asyncio.Event,
        initial_deadline: float,
    ) -> None:
        deadline = initial_deadline
        safety_margin = min(5.0, max(0.05, self._lease_seconds * 0.1))
        renew_timeout = min(10.0, max(0.1, self._heartbeat_seconds))

        def _fence(reason: str) -> None:
            logger.warning(
                "Worker fenced out (%s); cancelling in-flight job=%s worker=%s epoch=%d",
                reason,
                job.job_id,
                slot_worker_id,
                job.fencing_epoch,
            )
            fenced_event.set()
            if not job_task.done():
                job_task.cancel()

        while not job_task.done():
            cutoff = deadline - safety_margin
            remaining_to_cutoff = cutoff - time.monotonic()
            if remaining_to_cutoff <= 0:
                _fence("lease_deadline_reached")
                return

            sleep_seconds = min(self._heartbeat_seconds, max(0.01, remaining_to_cutoff * 0.5))
            await asyncio.sleep(sleep_seconds)
            if job_task.done():
                break

            attempt_started = time.monotonic()
            cutoff = deadline - safety_margin
            if attempt_started >= cutoff:
                _fence("lease_deadline_reached")
                return

            call_timeout = min(renew_timeout, max(0.01, cutoff - attempt_started))
            try:
                renewed = await asyncio.wait_for(
                    self._queue.renew_lease(
                        job.job_id,
                        slot_worker_id,
                        job.fencing_epoch,
                        lease_seconds=self._lease_seconds,
                    ),
                    timeout=call_timeout,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                now_after = time.monotonic()
                logger.warning(
                    "Lease renewal error for job=%s worker=%s epoch=%d error_type=%s",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                    type(exc).__name__,
                )
                if now_after >= cutoff or (now_after + self._heartbeat_seconds) >= cutoff:
                    _fence("lease_renewal_failed_near_deadline")
                    return
                continue

            if not renewed:
                _fence("lease_rejected_or_expired")
                return

            deadline = attempt_started + self._lease_seconds

    async def _fail_job_safely(
        self,
        job: JobRecord,
        slot_worker_id: str,
        raw_error: str,
    ) -> None:
        """Sanitize error text and persist ``fail_job`` without chaining raw exceptions."""
        sanitized_error = sanitize_error_message(raw_error, self._redactor)
        try:
            await self._queue.fail_job(
                job.job_id,
                slot_worker_id,
                job.fencing_epoch,
                error_message=sanitized_error,
                max_attempts=self._max_attempts,
            )
        except asyncio.CancelledError:
            raise
        except Exception as fail_exc:
            logger.error(
                "Failed to persist fail_job for job=%s worker=%s epoch=%d error_type=%s",
                job.job_id,
                slot_worker_id,
                job.fencing_epoch,
                type(fail_exc).__name__,
            )

    async def _execute_job(self, job: JobRecord, slot_worker_id: str) -> None:
        fenced_event = asyncio.Event()
        initial_deadline = time.monotonic() + self._lease_seconds

        async def _invoke_handler() -> None:
            await self._handler(job)

        job_task: asyncio.Task[None] = asyncio.create_task(_invoke_handler())
        heartbeat_task: asyncio.Task[None] = asyncio.create_task(
            self._heartbeat_loop(
                job,
                slot_worker_id,
                job_task,
                fenced_event,
                initial_deadline,
            )
        )

        async def _stop_heartbeat() -> None:
            if not heartbeat_task.done() and heartbeat_task.cancelling() == 0:
                heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await heartbeat_task

        try:
            await asyncio.shield(job_task)
        except asyncio.CancelledError:
            await _stop_heartbeat()
            current_task = asyncio.current_task()
            outer_cancelled = current_task is not None and current_task.cancelling() > 0
            if outer_cancelled:
                raise
            if fenced_event.is_set():
                # Fenced out by heartbeat or another worker; exit job cleanly.
                return
            # Inner CancelledError raised by handler: fail job without killing slot.
            await self._fail_job_safely(
                job,
                slot_worker_id,
                "CancelledError: handler_cancelled",
            )
            return
        except FencingError:
            await _stop_heartbeat()
            fenced_event.set()
            logger.warning(
                "Handler raised FencingError; exiting without overwriting newer epoch "
                "job=%s worker=%s epoch=%d",
                job.job_id,
                slot_worker_id,
                job.fencing_epoch,
            )
            return
        except DeferJobError as exc:
            await _stop_heartbeat()
            if fenced_event.is_set():
                return
            try:
                requeued = await self._queue.requeue_deferred_job(
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                    delay_seconds=exc.delay_seconds,
                    reason=exc.reason,
                )
            except asyncio.CancelledError:
                raise
            except FencingError:
                fenced_event.set()
                logger.warning(
                    "Deferred requeue hit FencingError; exiting cleanly job=%s worker=%s epoch=%d",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                )
                return
            except Exception as requeue_exc:
                logger.error(
                    "Failed to persist requeue_deferred_job for "
                    "job=%s worker=%s epoch=%d error_type=%s",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                    type(requeue_exc).__name__,
                )
                return
            if not requeued:
                logger.warning(
                    "Deferred requeue blocked by fencing_epoch or expired lease "
                    "job=%s worker=%s epoch=%d",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                )
            return
        except Exception as exc:
            await _stop_heartbeat()
            if not fenced_event.is_set():
                await self._fail_job_safely(
                    job,
                    slot_worker_id,
                    f"{type(exc).__name__}: {exc}",
                )
            return
        finally:
            await _stop_heartbeat()
            if not job_task.done() and job_task.cancelling() == 0:
                job_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await job_task

        if not fenced_event.is_set():
            try:
                completed = await self._queue.complete_job(
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                )
            except asyncio.CancelledError:
                raise
            except Exception as comp_exc:
                logger.error(
                    "Failed to persist complete_job for job=%s worker=%s epoch=%d error_type=%s",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                    type(comp_exc).__name__,
                )
                return
            if not completed:
                logger.warning(
                    "Stale completion blocked by fencing_epoch for job=%s worker=%s epoch=%d",
                    job.job_id,
                    slot_worker_id,
                    job.fencing_epoch,
                )
