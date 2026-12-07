"""CPU or GPU worker pool with backpressure.

`submit` blocks (call it from a thread), acquires an idle worker, runs the
program, and returns a :class:`SubmitOutcome` - the execution outcome, the
worker's optional GPU id, and the queue/execution/lease timings. A crashed
worker returns to the idle set respawned already; a timed-out one is killed and
respawned in the background, so the timeout is answered without waiting for
that. The raised :class:`WorkerTimeout` / :class:`WorkerCrashed` carries the same attribution
(``gpu_id``, ``queue_ms``, ``elapsed_ms``). When no worker becomes free within
``worker_wait_timeout`` it raises :class:`PoolBusy` (the front-end maps that to
HTTP 503).

More workers than GPUs is the point: while one compiles, another can measure on
the GPU it is not using. They take turns through a per-GPU lease, so no two ever
run on one GPU at once - see :mod:`kcoral.runtime.lease`.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from kcoral.config import check_kill_lease_seconds
from kcoral.runtime.lease import (
    GPULeases,
    GPUUnavailable,
    HostGPULocks,
    LeasePolicy,
    NoopLeases,
    Ticket,
)
from kcoral.runtime.worker import (
    RequestCancelled,
    Worker,
    WorkerCleanupError,
    WorkerCrashed,
    WorkerTimeout,
)
from kcoral.server.events import EventLogger
from kcoral.support import cuda as nvml

# How long shutdown waits for background replacements (and the kills they run)
# before it gives up on them; a kill stuck on an unkillable process may never end.
_SHUTDOWN_REPLACEMENT_WAIT_SECONDS = 60.0


class IdleWorkers:
    """The idle set, handing out a worker from the least-loaded GPU.

    A request takes a free worker from whichever GPU has fewest out; when it
    finishes the worker goes back, handed straight to the longest waiter if
    there is one. One flat FIFO queue would be GPU-blind, landing two requests
    on one GPU's workers while another GPU sits idle.
    """

    def __init__(self, workers: list[Worker]) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._idle: dict[int | None, list[Worker]] = {}  # device -> its free workers
        self._assigned: dict[int | None, int] = {}  # device -> how many are out
        for worker in workers:
            self._idle.setdefault(worker.gpu_id, []).append(worker)
            self._assigned.setdefault(worker.gpu_id, 0)
        self._waiters: deque[Ticket] = deque()  # requests with no worker yet

    def acquire(self, timeout: float, cancelled: threading.Event | None = None) -> Worker | None:
        """A worker from the least-loaded GPU, or None if none frees up in time
        or ``cancelled`` is set first."""
        with self._lock:
            if self._closed:
                return None
            worker = self._claim_least_loaded()
            if worker is not None:
                return worker
            if timeout <= 0:
                return None
            ticket = Ticket()
            self._waiters.append(ticket)
        if not _wait_unless(ticket.event, timeout, cancelled):
            with self._lock:
                if ticket.value is None and not self._closed:  # nothing arrived while we timed out
                    self._waiters.remove(ticket)
                    return None
        return ticket.value

    def release(self, worker: Worker) -> None:
        with self._lock:
            self._assigned[worker.gpu_id] -= 1
            if self._closed:
                return
            self._idle[worker.gpu_id].append(worker)
            if self._waiters:
                ticket = self._waiters.popleft()
                ticket.value = self._claim_least_loaded()  # never None: one just returned
                ticket.event.set()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            while self._waiters:
                self._waiters.popleft().event.set()

    def _claim_least_loaded(self) -> Worker | None:
        """A free worker from the GPU with fewest out, marked out. Needs ``_lock``."""
        with_a_free_worker = [gpu for gpu, workers in self._idle.items() if workers]
        if not with_a_free_worker:
            return None
        gpu_id = min(with_a_free_worker, key=lambda gpu: self._assigned[gpu])
        self._assigned[gpu_id] += 1
        return self._idle[gpu_id].pop()

    def snapshot(self) -> tuple[set[int], int]:
        """``id()`` of every idle worker, and the number of requests waiting."""
        with self._lock:
            idle = {id(w) for workers in self._idle.values() for w in workers}
            return idle, len(self._waiters)


def _wait_unless(event: threading.Event, timeout: float, cancelled: threading.Event | None) -> bool:
    """``event.wait(timeout)`` that also gives up once ``cancelled`` is set."""
    if cancelled is None:
        return event.wait(timeout)
    deadline = time.monotonic() + timeout
    while not cancelled.is_set():
        if event.wait(min(0.1, max(0.0, deadline - time.monotonic()))):
            return True
        if time.monotonic() >= deadline:
            return False
    return event.is_set()


class _EitherEvent:
    """Read-only ``is_set`` over two events."""

    def __init__(self, first: threading.Event, second: threading.Event | None) -> None:
        self._events = (first, second) if second is not None else (first,)

    def is_set(self) -> bool:
        return any(event.is_set() for event in self._events)


class MixedTargets(Exception):
    """The configured GPUs do not share one compilation target."""


class PoolBusy(Exception):
    def __init__(self, message: str, queue_ms: float = 0.0):
        super().__init__(message)
        self.queue_ms = queue_ms


@dataclass
class SubmitOutcome:
    execution: object
    gpu_id: int | None
    queue_ms: float
    elapsed_ms: float
    lease_wait_ms: float = 0.0
    lease_held_ms: float = 0.0
    worker_id: str = ""
    finish_reason: str = "completed"
    interfered_request_id: str | None = None  # who held the GPU when a cpu_only call touched it
    gpu_ids: tuple[int, ...] = ()


class WorkerPool:
    def __init__(
        self,
        gpus: list[int],
        runtime_factory: Callable,
        termination_grace_seconds: float = 5.0,
        kill_lease_seconds: float = 0.0,
        workers_per_gpu: int = 1,
        max_requests_per_worker: int = 1,
        cpu_workers: int | None = None,
        events: EventLogger | None = None,
        sandbox: str = "bubblewrap",
        sandbox_readonly_paths: tuple[Path, ...] = (),
        lease_policy: LeasePolicy = "fifo",
        gpu_lock_dir: Path | None = None,
    ) -> None:
        if max_requests_per_worker < 0:
            raise ValueError("max_requests_per_worker must be non-negative")
        if workers_per_gpu < 1:
            raise ValueError(f"workers_per_gpu must be at least 1, got {workers_per_gpu}")
        if cpu_workers is not None and cpu_workers < 1:
            raise ValueError(f"cpu_workers must be at least 1, got {cpu_workers}")
        check_kill_lease_seconds(kill_lease_seconds, termination_grace_seconds, sandbox)
        if gpus and cpu_workers is not None:
            raise ValueError("a worker pool cannot mix CPU and GPU workers")
        if not gpus and cpu_workers is None:
            raise ValueError("a GPU worker pool needs at least one GPU")
        self._factory = runtime_factory
        self._termination_grace_seconds = termination_grace_seconds
        self._kill_lease_seconds = kill_lease_seconds
        self._events = events or EventLogger(None)
        capture_dir = self._events.subdir("output")
        # (device, index) pairs: the index names a worker within its device, so a
        # CPU pool's workers stay distinguishable in the log without a GPU id.
        devices: list[tuple[int | None, int]]
        if cpu_workers is not None:
            devices = [(None, index) for index in range(cpu_workers)]
        else:
            devices = [(gpu, index) for gpu in gpus for index in range(workers_per_gpu)]
        self._closing = threading.Event()
        self._condition = threading.Condition()
        self._active = 0
        self._shutdown_lock = threading.Lock()
        self._shutdown_done = False
        self._workers = []
        self._transient_workers: set[Worker] = set()
        self._host_locks = None
        if gpu_lock_dir is not None and cpu_workers is None:
            # Named by UUID: an index would name different cards in different containers.
            uuids = {gpu: nvml.device_uuid(gpu) for gpu in gpus}
            if unnamed := [gpu for gpu, uuid in uuids.items() if uuid is None]:
                raise RuntimeError(
                    f"NVML cannot name GPUs {unnamed} for host GPU locks; "
                    "give containers the 'utility' driver capability or set --gpu-lock-dir ''"
                )
            self._host_locks = HostGPULocks(gpu_lock_dir, uuids)
        try:
            for device, index in devices:
                self._workers.append(
                    Worker(
                        device,
                        runtime_factory,
                        termination_grace_seconds=termination_grace_seconds,
                        kill_lease_seconds=kill_lease_seconds,
                        max_requests=max_requests_per_worker,
                        index=index,
                        events=self._events,
                        capture_dir=str(capture_dir) if capture_dir is not None else None,
                        sandbox=sandbox,
                        sandbox_readonly_paths=sandbox_readonly_paths,
                    )
                )
        except BaseException:
            for worker in self._workers:
                worker.close()
            if self._host_locks is not None:
                self._host_locks.close()
            raise
        self._gpus = list(dict.fromkeys(gpus))
        self._idle = IdleWorkers(self._workers)
        self._leases = (
            NoopLeases()
            if cpu_workers is not None
            else GPULeases(self._gpus, lease_policy, self._host_locks)
        )
        self._replacing: dict[threading.Thread, Worker] = {}
        self._replacing_lock = threading.Lock()  # so shutdown can copy it mid-flight
        self._require_one_target()

    def submit(
        self,
        program,
        timeout: float,
        worker_wait_timeout: float = 0.0,
        request_id: str | None = None,
        cancelled: threading.Event | None = None,
        client: str | None = None,
    ) -> SubmitOutcome:
        """Run ``program`` on a worker; setting ``cancelled`` abandons it at any
        stage with :class:`RequestCancelled`, killing the worker if it was reached."""
        gpu_count = program.options.get("gpu_count")
        if gpu_count is not None and not 1 <= gpu_count <= min(8, len(self._gpus)):
            raise ValueError("gpu_count exceeds this GPU server's configured capacity")
        with self._condition:
            if self._closing.is_set():
                raise PoolBusy("server is shutting down")
        queue_started = time.monotonic()
        worker = self._idle.acquire(worker_wait_timeout, cancelled)
        queue_ms = (time.monotonic() - queue_started) * 1000
        if worker is None:
            if cancelled is not None and cancelled.is_set():
                raise RequestCancelled("request cancelled while waiting for a worker")
            raise PoolBusy("all workers busy", queue_ms=queue_ms)
        with self._condition:
            if self._closing.is_set():
                self._idle.release(worker)
                raise PoolBusy("server is shutting down", queue_ms=queue_ms)
            if cancelled is not None and cancelled.is_set():  # granted as it was cancelled
                self._idle.release(worker)
                raise RequestCancelled("request cancelled while waiting for a worker")
            self._active += 1
        run_started = time.monotonic()
        retire_reason = None
        cleanup_failed = False
        kill_pending = False  # the worker is still running; its replacement kills it
        slot = worker
        gpu_ids = ()
        initial_wait_ms = initial_held_ms = 0.0
        worker.request_id = request_id
        worker.client = client
        try:
            if gpu_count is not None:
                allocation = self._leases.acquire_count(
                    gpu_count, slot, cancelled=_EitherEvent(self._closing, cancelled)
                )
                if allocation is None:
                    if cancelled is not None and cancelled.is_set():
                        raise RequestCancelled("request cancelled while waiting for GPUs")
                    raise PoolBusy("server is shutting down", queue_ms)
                gpu_ids, initial_wait_ms = allocation
                initialized_at = time.monotonic()
                try:
                    if self._closing.is_set():
                        raise PoolBusy("server is shutting down", queue_ms)
                    worker = Worker(
                        gpu_ids,
                        self._factory,
                        max_requests=1,
                        termination_grace_seconds=self._termination_grace_seconds,
                        kill_lease_seconds=self._kill_lease_seconds,
                        events=self._events,
                        capture_dir=slot._capture_dir,
                        sandbox=slot._sandbox_mode,
                        sandbox_readonly_paths=slot._sandbox_readonly_paths,
                        start=False,
                    )
                    with self._condition:
                        self._transient_workers.add(worker)
                        if self._closing.is_set():
                            worker.begin_shutdown()
                    worker._spawn(timeout=timeout)
                    worker.request_id = request_id
                    worker.client = client
                except WorkerCleanupError:
                    self._leases.quarantine(gpu_ids)
                    raise
                finally:
                    initial_held_ms = (time.monotonic() - initialized_at) * 1000
                    self._leases.release_many(gpu_ids, slot)
                timeout -= initial_held_ms / 1000
                if timeout <= 0:
                    raise WorkerTimeout("worker initialization exceeded the execution timeout")
            self._events.emit(
                "request_routed",
                request_id=request_id,
                worker_id=worker.worker_id,
                gpu_id=worker.gpu_id,
                gpu_ids=list(worker.gpu_ids),
                generation=worker.generation,
                pid=worker.pid,
                queue_ms=queue_ms,
            )
            # Defer a timed-out worker's kill and respawn to a background replacement,
            # unless it is transient: the finally below kills that one either way.
            result = worker.run(program, timeout, self._leases, cancelled, worker is slot)
            retire_reason = result.retire_reason
            return SubmitOutcome(
                result.execution,
                worker.gpu_id,
                queue_ms,
                (time.monotonic() - run_started) * 1000,
                initial_wait_ms + result.lease_wait_ms,
                initial_held_ms + result.lease_held_ms,
                worker.worker_id,
                result.finish_reason,
                self._interfered_request(worker, result.execution, request_id),
                gpu_ids,
            )
        except WorkerCleanupError:
            cleanup_failed = True
            self._leases.quarantine(gpu_ids or worker.gpu_ids)
            self.begin_shutdown()
            raise
        except GPUUnavailable as exc:
            raise PoolBusy(str(exc), queue_ms) from exc
        except (WorkerTimeout, WorkerCrashed) as exc:
            replace_reason = getattr(exc, "replace_reason", None)
            if replace_reason is not None:
                retire_reason, kill_pending = replace_reason, True
            exc.worker_id = worker.worker_id
            exc.gpu_id = worker.gpu_id
            exc.gpu_ids = gpu_ids
            exc.lease_wait_ms = initial_wait_ms + getattr(exc, "lease_wait_ms", 0.0)
            exc.lease_held_ms = initial_held_ms + getattr(exc, "lease_held_ms", 0.0)
            exc.queue_ms = queue_ms
            exc.elapsed_ms = (time.monotonic() - run_started) * 1000
            raise
        finally:
            try:
                if worker is not slot:
                    if not cleanup_failed:
                        worker._kill_with_gpu_lease(self._leases)
                    worker.close()
                    with self._condition:
                        self._transient_workers.discard(worker)
            except WorkerCleanupError:
                self._leases.quarantine(worker.gpu_ids)
                self.begin_shutdown()
                raise
            finally:
                if not kill_pending:
                    # Otherwise the worker may still hold the lease with a kernel
                    # running; its replacement kills it under that lease first.
                    self._leases.abandon(worker._lease_key, worker)
                worker.request_id = slot.request_id = None
                worker.client = slot.client = None
                try:
                    if worker is slot:
                        self._release_or_replace(slot, retire_reason, kill_pending)
                    else:
                        self._idle.release(slot)
                finally:
                    with self._condition:
                        self._active -= 1
                        if self._closing.is_set():
                            self._events.emit("shutdown_waiting", remaining=self._active)
                        self._condition.notify_all()

    def _interfered_request(self, worker: Worker, execution, request_id: str | None) -> str | None:
        """The request holding the GPU when this one's ``cpu_only`` call touched it."""
        error = getattr(execution, "error", None)
        if not isinstance(error, dict) or error.get("kind") != "gpu_access":
            return None
        detected_at = error.pop("detected_at_ns")
        holders = {self._leases.request_at(gpu, detected_at) for gpu in worker.gpu_ids}
        holder = holders.pop() if len(holders) == 1 else None
        return None if holder == request_id else holder  # its own release may reach us late

    def _release_or_replace(
        self, worker: Worker, retire_reason: str | None, kill_pending: bool = False
    ) -> None:
        """Hand the worker back, replacing its process first if it retired.

        A retired worker stays out of the idle set until its replacement is ready.
        Building it on its own thread keeps it out of the answered request's
        timings. A timed-out worker is still running: the replacement kills it
        first, under the GPU lease. A crash respawned in place already. Shutting
        down skips the respawn, but never the kill of a worker left running: it
        may hold the GPU lease that a draining request is waiting for.
        """
        with self._condition:
            if retire_reason is None or (self._closing.is_set() and not kill_pending):
                self._idle.release(worker)
                return
            thread = threading.Thread(
                target=self._replace, args=(worker, retire_reason, kill_pending), daemon=True
            )
            with self._replacing_lock:
                self._replacing[thread] = worker
            try:
                thread.start()
                return
            except RuntimeError:
                with self._replacing_lock:
                    self._replacing.pop(thread, None)
        # This fallback remains tracked by the active submit.
        self._replace(worker, retire_reason, kill_pending)

    def _replace(self, worker: Worker, reason: str, kill_pending: bool = False) -> None:
        try:
            if self._closing.is_set() and not kill_pending:
                return
            # A closing worker is killed under the lease and not respawned.
            worker.replace(self._leases, reason)
        except Exception as exc:
            if isinstance(exc, WorkerCleanupError):
                self._leases.quarantine(worker.gpu_ids)
                self.begin_shutdown()
            if self._closing.is_set():
                return
            # A respawn that failed leaves a dead worker; the next run revives
            # it, so unlogged this shows up only as the pool being slow.
            self._events.emit(
                "worker_replace_failed",
                level="ERROR",
                worker_id=worker.worker_id,
                gpu_id=worker.gpu_id,
                reason=reason,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._idle.release(worker)
            with self._replacing_lock:
                self._replacing.pop(threading.current_thread(), None)

    def _require_one_target(self) -> None:
        """One pool serves one target, so a client builds one library that any
        worker runs. Mixed GPUs mean two servers."""
        by_target = {}
        for worker in self._workers:
            by_target.setdefault(tuple(sorted(worker.target.items())), []).append(worker.gpu_id)
        if len(by_target) > 1:
            self.shutdown()
            grouped = "; ".join(
                f"GPU(s) {sorted(set(gpus))} are {dict(target)['arch']}"
                for target, gpus in by_target.items()
            )
            raise MixedTargets(f"a pool serves one target, but {grouped}")

    def health(self) -> dict:
        idle_ids, waiting = self._idle.snapshot()
        now = time.monotonic()
        return {
            "queue_length": waiting,
            "target": self.target(),
            "versions": self.versions(),
            "gpus": [{"gpu_id": gpu, "lease_depth": self._leases.depth(gpu)} for gpu in self._gpus],
            "workers": [
                {
                    "worker_id": w.worker_id,
                    "gpu_id": w.gpu_id,
                    "status": "idle" if id(w) in idle_ids else "busy",
                    "uptime_seconds": max(0.0, now - w.started_at),
                }
                for w in self._workers
            ],
        }

    def load(self) -> dict[str, int]:
        """Read capacity and assigned/waiting request counts."""
        with self._condition:
            idle_ids, waiting = self._idle.snapshot()
            with self._replacing_lock:
                replacing = {id(worker) for worker in self._replacing.values()} - idle_ids
                capacity = len(self._workers) - len(replacing)
            return {
                "request_capacity": 0 if self._closing.is_set() else capacity,
                "requests_in_progress": self._active,
                "requests_waiting": waiting,
            }

    def worker_status(self) -> dict[str, int]:
        """Read worker occupancy for the supervisor."""
        idle_ids, _ = self._idle.snapshot()
        return {
            "worker_count": len(self._workers),
            "busy_workers": len(self._workers) - len(idle_ids),
        }

    def target(self) -> dict[str, str]:
        """What a client must compile an uploaded library for; startup rejects a
        pool whose workers would disagree."""
        return self._workers[0].target

    def versions(self) -> dict[str, str]:
        return self._workers[0].versions

    @property
    def closing(self) -> bool:
        return self._closing.is_set()

    @property
    def active_requests(self) -> int:
        with self._condition:
            return self._active

    async def shutdown_async(self) -> None:
        # The default executor may be full of submit calls blocked on workers.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kcoral-shutdown")
        try:
            await asyncio.get_running_loop().run_in_executor(executor, self.shutdown)
        finally:
            executor.shutdown(wait=False)

    def begin_shutdown(self) -> None:
        with self._condition:
            if self._closing.is_set():
                return
            self._closing.set()
            self._idle.close()
            if self._host_locks is not None:
                self._host_locks.closing.set()
            for worker in [*self._workers, *self._transient_workers]:
                worker.begin_shutdown()
            self._events.emit("shutdown_started", remaining=self._active)

    def shutdown(self) -> None:
        self.begin_shutdown()
        with self._shutdown_lock:
            if self._shutdown_done:
                return
            with self._condition:
                while self._active:
                    self._condition.wait()
            with self._replacing_lock:
                replacing = dict(self._replacing)
            deadline = time.monotonic() + _SHUTDOWN_REPLACEMENT_WAIT_SECONDS
            abandoned = set()
            for thread, worker in replacing.items():
                thread.join(max(0.0, deadline - time.monotonic()))
                if thread.is_alive():
                    # Its kill is stuck; closing the worker would wait on it too.
                    # The daemon thread and the worker's supervisor outlive us.
                    abandoned.add(worker)
                    self._events.emit(
                        "shutdown_replacement_abandoned",
                        level="WARNING",
                        worker_id=worker.worker_id,
                        gpu_id=worker.gpu_id,
                        pid=worker.pid,
                    )
            for worker in self._workers:
                if worker not in abandoned:
                    worker.close()
            for worker in list(self._transient_workers):
                worker.close()
                self._transient_workers.remove(worker)
            if self._host_locks is not None:
                # Last: with no request, replacement or worker left, nothing can
                # still be waiting on a descriptor this closes.
                self._host_locks.close()
            self._shutdown_done = True
            self._events.emit("shutdown_complete")
