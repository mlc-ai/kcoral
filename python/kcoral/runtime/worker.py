"""A child worker process and its parent-side lifecycle handle.

The front-end never touches the GPU - it dispatches a Program to a worker over a
pipe and reads back one execution outcome. A worker runs one program at a time,
clears its per-request state after each (via the Runtime), and is replaced by a
fresh process once it has served ``max_requests`` of them. The worker's
`main` is the child entry point; :class:`Worker` is the parent-side handle with
crash/timeout kill + respawn.

Worker results carry the program outcome and an optional retirement reason.
The parent handles timeout and crash recovery when no answer arrives.
"""

from __future__ import annotations

import ctypes
import mmap
import multiprocessing as mp
import os
import socket
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from multiprocessing.connection import wait
from pathlib import Path

from kcoral.config import check_kill_lease_seconds
from kcoral.runtime.engine import (
    CapturedOutput,
    execute,
    output_limit,
    read_captured_output,
    read_captured_streams,
)
from kcoral.runtime.gpu import GPURuntime
from kcoral.runtime.lease import GPULeases, GPUUnavailable, LeaseClient, NoopLease, NoopLeases
from kcoral.schemas import BlobHandle
from kcoral.server.events import EventLogger
from kcoral.support import cuda as nvml
from kcoral.support import sandbox as sandboxing
from kcoral.support.platform import (
    _children,
    _drain_children,
    _enable_child_subreaper,
    _killed_or_uninterruptible,
    _terminate_process_tree,
    _wait_for_tree_exit,
)

if sys.platform == "linux":
    import fcntl

_WORKER_PIPE_FAILURES = (EOFError, ConnectionResetError, BrokenPipeError, OSError)

# Severity of worker lifecycle events.
RETIRE_REASON_LEVEL = {
    "request_limit": "INFO",
    "poisoned_context": "WARNING",
    "timeout": "WARNING",
    "cancelled": "INFO",
    "crashed": "ERROR",
    "sandbox_cleanup": "WARNING",
    "dead": "WARNING",  # the failed respawn before it was already logged at ERROR
}
_CANCEL_POLL_SECONDS = 0.1
# A kill that outlasts its time limit keeps the GPU until SIGKILL has reached its
# whole tree and NVML has seen no kernel running for this many consecutive polls,
# one poll per this many seconds.
_STALLED_KILL_POLL_SECONDS = 1.0
_STALLED_KILL_IDLE_POLLS = 3


@dataclass
class WorkerResult:
    execution: object
    lease_wait_ms: float
    lease_held_ms: float
    retire_reason: str | None = None

    @property
    def finish_reason(self) -> str:
        return (
            "completed"
            if getattr(self.execution, "status", None) == "COMPLETED"
            else "program_failed"
        )


_NO_EVENTS = EventLogger(None)  # a shared no-op, for a handle given no log
_OUTPUT_TAIL_BYTES = 4096  # of a killed worker's output, kept on its log record

# Large blobs cross the control socket as sealed, request-local memfds.
MEMFD_THRESHOLD = 1 << 20
_SEAL_NAMES = ("SEAL", "SHRINK", "GROW", "WRITE")


def _seals():
    return sum(getattr(fcntl, "F_SEAL_" + name, 1 << i) for i, name in enumerate(_SEAL_NAMES))


def _memfd_create():
    create = getattr(os, "memfd_create", None)
    fd = create("blob", 3) if create else ctypes.CDLL(None, use_errno=True).memfd_create(b"blob", 3)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _sealed_memfd(data):
    fd = _memfd_create()  # MFD_CLOEXEC | MFD_ALLOW_SEALING
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
        fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1033), _seals())
    except BaseException:
        os.close(fd)
        raise
    return fd


@contextmanager
def pack_blobs(blobs, cache=None):
    fds, packed = [], blobs.copy()
    with ExitStack() as cleanup:
        try:
            if sys.platform == "linux":
                for key, data in blobs.items():
                    if len(data) < MEMFD_THRESHOLD:
                        continue
                    fd = cache.borrow_memfd(key, _sealed_memfd) if cache is not None else None
                    if fd is None:
                        fd = _sealed_memfd(data)
                    cleanup.callback(os.close, fd)
                    packed[key] = BlobHandle(len(data))
                    fds.append(fd)
        except (OSError, AttributeError, NotImplementedError):
            cleanup.close()
            fds, packed = [], blobs
        yield packed, fds


def _send_handle(conn, fd):
    with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        socket.send_fds(sock, [b"\1"], [fd])


def _recv_handle(conn):
    with socket.fromfd(conn.fileno(), socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        data, fds, flags, _ = socket.recv_fds(sock, 1, 1, socket.MSG_CMSG_CLOEXEC)
    if len(fds) == 1 and data == b"\1" and not flags & socket.MSG_CTRUNC:
        return fds[0]
    for fd in fds:
        os.close(fd)
    raise OSError("invalid memfd handle message")


@contextmanager
def mapped_blobs(conn, blobs, wait_readable=lambda: None):
    # Both ends are trusted (the parent already unpickles worker messages), and
    # the sender sealed each memfd, so a handle is mapped as received.
    # ``wait_readable`` returns once the next handle can be read, or raises.
    descriptors = [(key, value) for key, value in blobs.items() if isinstance(value, BlobHandle)]
    if not descriptors:
        yield blobs
        return
    mapped = blobs.copy()
    with ExitStack() as cleanup:
        for key, descriptor in descriptors:
            wait_readable()
            fd = _recv_handle(conn)
            try:
                mapping = mmap.mmap(fd, descriptor.size, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            cleanup.callback(mapping.close)
            mapped[key] = cleanup.enter_context(memoryview(mapping))
        yield mapped


def worker_main(
    device: str | None,
    conn,
    runtime_factory: Callable,
    max_requests: int,
    capture_dir: str | None = None,
    isolated: bool = False,
    supervision=None,
) -> None:
    """Child entry point. Binds the assigned GPUs, then serves programs.

    For a GPU worker, ``device`` is the ``CUDA_VISIBLE_DEVICES`` value the parent
    resolved, using comma-separated UUIDs where available. A CPU worker receives ``None``
    and leaves the environment untouched.
    """
    # Lead a new process group, so the parent can clean up anything the submitted
    # code spawned (grandchildren included) with one killpg.
    if hasattr(os, "setsid"):
        try:
            os.setsid()
        except OSError:
            pass
    # Select all assigned GPUs before the runtime imports torch/tvm_tirx.
    # Any value the server was launched with selects nothing here, so it goes.
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        for name in (
            "RANK",
            "WORLD_SIZE",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "GROUP_RANK",
            "ROLE_RANK",
            "ROLE_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "TORCHELASTIC_RESTART_COUNT",
            "TORCHELASTIC_MAX_RESTARTS",
            "TORCHELASTIC_RUN_ID",
        ):
            os.environ.pop(name, None)
    try:
        # A factory may explicitly move dependency imports and other host-only
        # setup into ``prepare``.  Signal the parent only after that work is done;
        # it grants GPU initialization under the per-device lease below.
        prepare = getattr(runtime_factory, "prepare", None)
        prepared_factory = prepare() if prepare is not None else runtime_factory
    except Exception as exc:  # host-only preparation failed — report and exit
        conn.send({"__error__": f"runtime preparation failed: {type(exc).__name__}: {exc}"})
        return
    conn.send({"__startup__": "prepared"})
    try:
        startup = conn.recv()
    except EOFError:
        return
    if startup != {"__startup__": "initialize"}:
        return
    try:
        runtime = prepared_factory()
        described = {
            "target": runtime.target(),
            "versions": runtime.versions(),
            "device_uuid": runtime.device_uuid(),
        }
    except Exception as exc:  # runtime init failed — report and exit
        conn.send({"__error__": f"runtime init failed: {type(exc).__name__}: {exc}"})
        return
    # A GPU process describes its visible card; a CPU process reports no target.
    ready = {"__ready__": described}
    if isolated:
        ready["__pid__"] = os.getpid()
    conn.send(ready)
    lease = LeaseClient(conn) if device is not None else NoopLease()
    requests_served = 0
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message is None:  # shutdown signal
            return
        program, workspace_dir = message
        cleanup_error: BaseException | None = None
        request_state = sandboxing.RequestState() if isolated else None

        def mark_cleanup_failed(exc: BaseException) -> None:
            nonlocal cleanup_error
            if cleanup_error is None:
                cleanup_error = exc

        with mapped_blobs(conn, program.blob_bytes) as blobs:
            program.blob_bytes = (
                blobs
                if type(runtime) is GPURuntime
                else {key: bytes(value) for key, value in blobs.items()}
            )
            outcome = execute(
                program,
                runtime,
                lease=lease,
                progress=lambda index: conn.send({"__instruction__": index}),
                cleanup_failed=mark_cleanup_failed,
                capture_dir=capture_dir,
                workspace_dir=workspace_dir,
            )
        sandbox_cleanup_error = None
        if request_state is not None:
            try:
                request_state.finish()
            except Exception as exc:
                sandbox_cleanup_error = f"{type(exc).__name__}: {exc}"
        requests_served += 1
        if supervision is not None:
            # Only the supervisor can see descendants adopted after their
            # launcher exited. Keep the lease until it has checked that tree.
            supervision.send("check_children")
            has_children = supervision.recv()
        else:
            has_children = bool(_children(os.getpid()))
        # None means this worker can serve another program.
        retire_reason: str | None = None
        if sandbox_cleanup_error is not None:
            retire_reason = "sandbox_cleanup"
        elif cleanup_error is not None:
            retire_reason = "poisoned_context"
        elif (max_requests and requests_served >= max_requests) or has_children:
            # A fresh process gives every request the same context and allocator
            # state, even where native code left no detectable sticky error.
            retire_reason = "request_limit"
        # Retiring workers retain ownership until the parent waits for context teardown.
        if retire_reason is None:
            lease.release()
        response = {"__outcome__": outcome, "__retire_reason__": retire_reason}
        if sandbox_cleanup_error is not None:
            response["__sandbox_cleanup_error__"] = sandbox_cleanup_error
        if request_state is not None:
            # Thread/file cleanup errors can be reported before the child check.
            # Track live children independently: namespace exit will kill them.
            response["__sandbox_children__"] = request_state.has_children()
        result_bytes = sum(map(len, outcome.binary_parts.values()))
        if result_bytes > program.max_return_bytes:
            outcome._response_bytes = result_bytes
            outcome.binary_parts = {}
            outcome.results = {}
            conn.send(response)
        else:
            with pack_blobs(outcome.binary_parts) as (outcome.binary_parts, fds):
                conn.send(response)
                for fd in fds:
                    _send_handle(conn, fd)
        if retire_reason is not None:
            return


class WorkerCleanupError(RuntimeError):
    """The supervisor exited without confirming that the process tree is gone."""


class WorkerCrashed(Exception):
    # Attribution filled in by the pool when the failure happened under submit.
    worker_id: str | None = None
    gpu_id: int | None = None
    queue_ms: float | None = None
    elapsed_ms: float | None = None
    instruction_index: int | None = None
    exitcode: int | None = None
    output_tail: str = ""
    lease_wait_ms: float = 0.0
    lease_held_ms: float = 0.0


class RequestCancelled(Exception):
    """The request's client went away; any worker it reached was killed and replaced."""


class WorkerTimeout(Exception):
    """The program ran past its deadline.

    ``replace_reason`` set means the worker was left running: answer the request
    now and kill and replace the worker afterwards, via :meth:`Worker.replace`,
    which holds the GPU lease through the kill. The pool does this in the background.
    """

    worker_id: str | None = None
    replace_reason: str | None = None
    gpu_id: int | None = None
    queue_ms: float | None = None
    elapsed_ms: float | None = None
    output_tail: str = ""
    # Set when a run instruction's own ``timeout_seconds`` ran out, rather than
    # the program's; the front-end then answers a FAILED program, not a 504.
    instruction_index: int | None = None
    captured: CapturedOutput | None = None
    lease_wait_ms: float = 0.0
    lease_held_ms: float = 0.0


class Worker:
    """One worker bound to a CPU, one GPU, or a fixed GPU set."""

    request_id: str | None = None  # set by the pool while a request is served
    client: str | None = None  # the request's client, which the fair lease policy groups by

    # Identity for the log. ``worker_id`` names a seat on a GPU and outlives the
    # processes that sit in it; ``generation`` and ``pid`` say which one does now.
    worker_id: str = ""
    generation: int = 0
    pid: int | None = None
    _events: EventLogger = _NO_EVENTS
    _capture_dir: str | None = None

    def __init__(
        self,
        gpu_id: int | tuple[int, ...] | None,
        runtime_factory: Callable,
        spawn_timeout: float = 60.0,
        termination_grace_seconds: float = 5.0,
        max_requests: int = 1,
        index: int = 0,
        kill_lease_seconds: float = 0.0,
        events: EventLogger | None = None,
        capture_dir: str | None = None,
        sandbox: str = "bubblewrap",
        sandbox_readonly_paths: tuple[Path, ...] = (),
        start: bool = True,
    ) -> None:
        if isinstance(gpu_id, tuple) and sys.platform != "linux":
            raise ValueError("explicit GPU sets require Linux process supervision")
        self._lifecycle_lock = threading.RLock()
        self._closing = threading.Event()
        self._gpu_ids = (
            gpu_id if isinstance(gpu_id, tuple) else (() if gpu_id is None else (gpu_id,))
        )
        self.gpu_id = self._gpu_ids[0] if self._gpu_ids else None
        self.worker_id = f"cpu/w{index}" if self.gpu_id is None else f"gpu{self.gpu_id}/w{index}"
        if events is not None:
            self._events = events
        self._expected_uuid = nvml.device_uuid(self.gpu_id) if self.gpu_id is not None else None
        self._device = (
            ",".join(nvml.device_uuid(gpu) or str(gpu) for gpu in self.gpu_ids)
            if self.gpu_ids
            else None
        )
        self._factory = runtime_factory
        self._spawn_timeout = spawn_timeout
        self._termination_grace_seconds = termination_grace_seconds
        # 0: a kill holds the GPU lease until the worker's whole tree has exited.
        check_kill_lease_seconds(kill_lease_seconds, termination_grace_seconds, sandbox)
        self._kill_lease_seconds = kill_lease_seconds
        self._max_requests = max_requests
        self._capture_dir = capture_dir
        self._sandbox_mode = sandbox
        self._sandbox_readonly_paths = sandbox_readonly_paths
        self._sandbox: sandboxing.Sandbox | None = None
        self._capture_pid: int | None = None
        if sandbox not in ("none", "bubblewrap"):
            raise ValueError(f"unknown worker sandbox: {sandbox!r}")
        self._ctx = mp.get_context("spawn")  # 'spawn' — 'fork' is unsafe with CUDA
        # Pools register transient workers before spawning, so even a failed
        # initialization remains reachable for shutdown cleanup.
        if start:
            self._spawn()

    @property
    def gpu_ids(self) -> tuple[int, ...]:
        return getattr(self, "_gpu_ids", () if self.gpu_id is None else (self.gpu_id,))

    @property
    def _lease_key(self):
        return self.gpu_ids if len(self.gpu_ids) > 1 else self.gpu_id

    def _spawn(self, timeout: float | None = None) -> None:
        """Start and fully initialize a worker before it becomes available."""
        self._startup_deadline = None if timeout is None else time.monotonic() + timeout
        try:
            self._start_process()
            self._initialize_process()
        except Exception as exc:
            self._kill()
            self._log_failure("startup", exc)
            raise
        finally:
            self._startup_deadline = None

    def _startup_wait_seconds(self) -> float:
        deadline = getattr(self, "_startup_deadline", None)
        return (
            self._spawn_timeout
            if deadline is None
            else min(self._spawn_timeout, max(0, deadline - time.monotonic()))
        )

    def _raise_startup_timeout(self, phase: str) -> None:
        deadline = getattr(self, "_startup_deadline", None)
        error_type = (
            WorkerTimeout
            if deadline is not None and time.monotonic() >= deadline
            else WorkerCrashed
        )
        self._kill()
        raise error_type(f"{self._description()} timed out during {phase}")

    def _log_failure(self, phase: str, exc: BaseException) -> None:
        self._events.emit(
            "worker_failed",
            level="ERROR",
            worker_id=self.worker_id,
            gpu_id=self.gpu_id,
            generation=self.generation,
            phase=phase,
            error=f"{type(exc).__name__}: {exc}",
        )

    def _start_process(self) -> None:
        """Spawn a worker and finish its explicitly host-only preparation."""
        with self._lifecycle_lock:
            if self._closing.is_set():
                raise WorkerCrashed("worker is shutting down")
            self.started_at = time.monotonic()
            parent, child = self._ctx.Pipe()
            self._conn = parent
            self._control = None
            self._exit_status = None
            self._finish_sent = self._terminate_sent = False
            try:
                if self._sandbox_mode == "bubblewrap":
                    self._sandbox = sandboxing.Sandbox(self._sandbox_readonly_paths)
                    self._proc = sandboxing.SandboxProcess(self._sandbox, child, self._lease_key)
                    parent.send((self._device, self._factory, self._max_requests))
                else:
                    control, supervisor = self._ctx.Pipe()
                    self._conn, self._control = parent, control
                    self._proc = self._ctx.Process(
                        target=_supervise_worker,
                        args=(
                            supervisor,
                            child,
                            self._device,
                            self._factory,
                            self._max_requests,
                            self._capture_dir,
                            self._termination_grace_seconds,
                        ),
                    )
                    self._proc.start()
                    supervisor.close()
            except BaseException:
                self._kill()
                raise
            finally:
                child.close()
            self.generation += 1
            self.pid = self._proc.pid
        if self._control is not None:
            if not control.poll(self._startup_wait_seconds()):
                self._raise_startup_timeout("supervisor startup")
            status = control.recv()
            if "pid" not in status:
                raise WorkerCleanupError(f"worker supervisor startup failed: {status}")
            self.pid = status["pid"]
        msg = self._await_startup_message("prepare")
        if not (isinstance(msg, dict) and msg.get("__startup__") == "prepared"):
            self._kill()
            raise WorkerCrashed(f"worker preparation error: {msg}")

    def _initialize_process(self) -> None:
        """Create the worker runtime; GPU callers serialize this phase."""
        try:
            with self._lifecycle_lock:
                if self._closing.is_set():
                    raise WorkerCrashed("worker is shutting down")
                self._conn.send({"__startup__": "initialize"})
        except _WORKER_PIPE_FAILURES as exc:
            self._kill()
            raise WorkerCrashed(f"{self._description()} failed before initialization") from exc
        msg = self._await_startup_message("initialize")
        if not (isinstance(msg, dict) and "__ready__" in msg):
            self._kill()
            raise WorkerCrashed(f"worker init error: {msg}")
        described = msg["__ready__"]
        self._capture_pid = msg.get("__pid__", self.pid)
        self.target: dict[str, str] = described["target"]
        self.versions: dict[str, str] = described["versions"]
        self.device_uuid: str | None = described.get("device_uuid")
        self._require_expected_device()
        with self._lifecycle_lock:
            if self._closing.is_set():
                raise WorkerCrashed("worker shutdown interrupted initialization")
            self._events.emit(
                "worker_ready",
                worker_id=self.worker_id,
                gpu_id=self.gpu_id,
                generation=self.generation,
                pid=self.pid,
                device=self._device,
                arch=self.target.get("arch"),
            )

    def _require_expected_device(self) -> None:
        """Refuse a worker that came up on another card: it would measure someone
        else's GPU under the id it was asked for."""
        if self.gpu_id is None:
            return
        expected = nvml.uuid_key(self._expected_uuid)
        reported = nvml.uuid_key(self.device_uuid)
        if expected is None or reported is None or expected == reported:
            return
        self._kill()
        raise WorkerCrashed(
            f"worker for GPU {self.gpu_id} came up on device {self.device_uuid}, "
            f"not the requested {self._expected_uuid}"
        )

    def _await_startup_message(self, phase: str):
        try:
            deadline = time.monotonic() + self._startup_wait_seconds()
            ready = False
            while time.monotonic() < deadline:
                if self._closing.is_set():
                    raise WorkerCrashed("worker shutdown interrupted startup")
                if self._conn.poll(min(0.05, max(0, deadline - time.monotonic()))):
                    ready = True
                    break
            msg = self._conn.recv() if ready else None
        except _WORKER_PIPE_FAILURES as exc:
            self._kill()
            details = (
                self._proc.output_tail()
                if isinstance(self._proc, sandboxing.SandboxProcess)
                else ""
            )
            raise WorkerCrashed(f"{self._description()} failed during {phase}: {details}") from exc
        if not ready:
            self._raise_startup_timeout(phase)
        return msg

    def _poll_response(self, timeout: float | None) -> bool:
        """Wait for the next message. ``None`` waits until it arrives or the worker dies."""
        control = getattr(self, "_control", None)
        if control is None:
            return self._conn.poll(timeout)
        ready = wait([self._conn, control], timeout=None if timeout is None else max(0, timeout))
        if self._conn in ready:
            return True
        if control in ready:
            try:
                status = control.recv()
            except _WORKER_PIPE_FAILURES as exc:
                raise WorkerCleanupError("worker supervisor lost before cleanup completed") from exc
            # Descendants may have inherited the result pipe, so its EOF is not
            # sufficient to detect interpreter death. The crash handler obtains
            # the lease before authorizing the supervisor to drain that tree.
            raise EOFError(f"worker supervisor requested cleanup: {status}")
        return False

    def run(
        self,
        program,
        timeout: float,
        leases: GPULeases | NoopLeases,
        cancelled: threading.Event | None = None,
        defer_timeout_replacement: bool = False,
    ) -> WorkerResult:
        """Run a program, servicing its lease requests; kill+respawn on timeout,
        crash or ``cancelled``, then raise. With ``defer_timeout_replacement`` a
        timeout raises at once and leaves the kill and respawn to the caller
        (see :class:`WorkerTimeout`). A poisoned context is respawned after
        preserving its outcome. Returns the execution outcome, lease timings, and
        retirement reason.

        The parent owns the workspace so it is removed even when the child is
        killed before its own cleanup handlers can run.
        """
        if getattr(self, "_respawn_failed", False):
            # A failed respawn leaves the pool a worker with no process. Revive it
            # before sending the program, or this request fails for that one's sake.
            self._abandon_and_respawn(leases, "dead")
        if self._sandbox_mode == "bubblewrap":
            sandbox = self._sandbox
            if sandbox is None:
                self._abandon_and_respawn(leases, "crashed")
                sandbox = self._sandbox
            assert sandbox is not None
            try:
                sandbox.prepare()
            except OSError as exc:
                self._abandon_and_respawn(leases, "sandbox_cleanup")
                raise WorkerCrashed(f"cannot prepare sandbox workspace: {exc}") from exc
            result = self._run_in_workspace(
                program,
                timeout,
                leases,
                sandboxing.WORKSPACE,
                cancelled,
                defer_timeout_replacement,
            )
            if result.retire_reason is None:
                try:
                    sandbox.prepare()
                except OSError:
                    wait_ms, held_ms = self._kill_with_gpu_lease(leases)
                    result.lease_wait_ms += wait_ms
                    result.lease_held_ms += held_ms
                    result.retire_reason = "sandbox_cleanup"
            return result
        workspace: tempfile.TemporaryDirectory | None = tempfile.TemporaryDirectory(
            prefix="kcoral-program-"
        )
        try:
            return self._run_in_workspace(
                program, timeout, leases, workspace.name, cancelled, defer_timeout_replacement
            )
        except WorkerTimeout as exc:
            if exc.replace_reason is not None:
                # The worker is still alive until its replacement kills it, and
                # may still write here; the replacement removes it after the kill.
                self._stale_workspace, workspace = workspace, None
            raise
        finally:
            if workspace is not None:
                self._remove_workspace(workspace)

    def _run_in_workspace(
        self,
        program,
        timeout: float,
        leases: GPULeases | NoopLeases,
        workspace_dir: str,
        cancelled: threading.Event | None = None,
        defer_timeout_replacement: bool = False,
    ) -> WorkerResult:
        """Worker protocol loop for a program whose workspace already exists.

        The deadline covers only the worker's own work - time blocked on a lease
        another worker holds is not counted, or ``timeout_seconds`` would mean
        different things at different loads. A run instruction's own
        ``timeout_seconds`` is kept the same way, from the worker's report that
        it started the instruction until its next report.
        """
        remaining = timeout
        instruction_remaining: float | None = None
        finishing = False  # the instructions are over; only cleanup is left
        had_turn = False  # its instructions held the GPU
        lease_wait_ms = 0.0
        lease_held_ms = 0.0
        held_since: float | None = None
        instruction_index: int | None = None
        try:
            with pack_blobs(program.blob_bytes, program._blob_cache) as (blobs, fds):
                message = replace(program, blob_bytes=blobs, _blob_cache=None)
                self._conn.send((message, workspace_dir))
                for fd in fds:
                    _send_handle(self._conn, fd)
            while True:
                waited_from = time.monotonic()
                answered = self._await_response(
                    remaining
                    if instruction_remaining is None
                    else min(remaining, instruction_remaining),
                    cancelled,
                )
                if not answered and cancelled is not None and cancelled.is_set():
                    # A message that beat the cancel is read first; if it is the
                    # outcome, the worker finished and need not be replaced.
                    raise self._cancel(leases)
                if not answered:  # no answer by the deadline -> hung
                    if instruction_remaining is not None and instruction_remaining < remaining:
                        assert instruction_index is not None
                        limit = program.instructions[instruction_index].timeout_seconds
                        timed_out = WorkerTimeout(f"instruction exceeded {limit}s")
                        timed_out.instruction_index = instruction_index
                        # Answered as a FAILED program, which reports these.
                        timed_out.captured = read_captured_streams(
                            *self._capture_location(), output_limit(program)
                        )
                        timed_out.lease_wait_ms = lease_wait_ms
                        timed_out.lease_held_ms = lease_held_ms + (
                            0.0 if held_since is None else (time.monotonic() - held_since) * 1000
                        )
                    else:
                        timed_out = WorkerTimeout(
                            f"program exceeded {timeout}s in {self._description()}"
                        )
                    timed_out.worker_id = self.worker_id
                    timed_out.output_tail = self._output_tail()  # before the kill removes it
                    self._time_out(timed_out, leases, defer_timeout_replacement)
                    raise timed_out
                waited = time.monotonic() - waited_from
                remaining -= waited
                if instruction_remaining is not None:
                    instruction_remaining -= waited
                message = self._conn.recv()
                if isinstance(message, dict) and "__instruction__" in message:
                    # ``None`` marks the end of the instructions: cleanup follows,
                    # still attributed to the last one but not on its deadline.
                    if message["__instruction__"] is None:
                        instruction_remaining = None
                        finishing = True
                        continue
                    instruction_index = message["__instruction__"]
                    instruction_remaining = getattr(
                        program.instructions[instruction_index], "timeout_seconds", None
                    )
                    continue
                if isinstance(message, dict) and "__outcome__" in message:
                    if cleanup_error := message.get("__sandbox_cleanup_error__"):
                        self._log_failure("sandbox_cleanup", RuntimeError(cleanup_error))
                    outcome = message["__outcome__"]
                    # The worker sealed its result memfds before sending the outcome,
                    # so their handles follow at once. Like the rest of an inline
                    # response, they do not count against the execution timeout.
                    # Waiting on the supervisor still catches a worker that dies first.
                    with mapped_blobs(
                        self._conn, outcome.binary_parts, lambda: self._poll_response(None)
                    ) as blobs:
                        if blobs is not outcome.binary_parts:
                            outcome.binary_parts = {key: bytes(data) for key, data in blobs.items()}
                    if message["__retire_reason__"] is not None:
                        # An outcome precedes Python/CUDA finalizers. Keep them within
                        # the execution deadline and wait for the complete process tree.
                        status = self._wait_for_exit(max(0, remaining))
                        if status is None:
                            if held_since is not None:
                                lease_held_ms += (time.monotonic() - held_since) * 1000
                            timed_out = WorkerTimeout(
                                "worker teardown exceeded the execution timeout"
                            )
                            self._time_out(timed_out, leases, defer_timeout_replacement)
                            raise timed_out
                        if (
                            status["orphaned"]
                            or message.get("__sandbox_children__", False)
                            or status["exitcode"] != 0
                        ) and outcome.status == "COMPLETED":
                            outcome.status = "FAILED"
                            instruction = (
                                program.instructions[instruction_index]
                                if instruction_index is not None
                                else None
                            )
                            outcome.error = {
                                "kind": "runtime",
                                "message": (
                                    f"worker exited with code {status['exitcode']} during teardown"
                                    if status["exitcode"] != 0
                                    else "program left background processes running; "
                                    "they were terminated"
                                ),
                                "instruction_index": instruction_index,
                                "instruction_id": getattr(instruction, "id", None),
                                "instruction_op": getattr(instruction, "op", None),
                                "traceback": "",
                            }
                    if message["__retire_reason__"] is not None:
                        self._kill()
                    if held_since is not None:
                        lease_held_ms += (time.monotonic() - held_since) * 1000
                    leases.release(self._lease_key, self)
                    return WorkerResult(
                        outcome, lease_wait_ms, lease_held_ms, message["__retire_reason__"]
                    )
                if not (isinstance(message, dict) and "__lease__" in message):
                    # Nothing this protocol defines. Hand it up rather than read
                    # it as lease traffic: the front-end rejects what is not a
                    # ProgramOutcome, which beats failing on the message's shape.
                    if held_since is not None:
                        lease_held_ms += (time.monotonic() - held_since) * 1000
                    leases.release(self._lease_key, self)
                    return WorkerResult(message, lease_wait_ms, lease_held_ms)
                if message["__lease__"] == "acquire":
                    # The child is blocked until we answer, so this may wait freely.
                    # Cleanup goes first only after a turn: a stream of programs that
                    # never used the GPU would otherwise keep every other client out.
                    waited_ms = leases.acquire(
                        self._lease_key,
                        self,
                        cancelled=cancelled,
                        maintenance=finishing and had_turn,
                    )
                    if waited_ms is None:
                        raise self._cancel(leases)
                    lease_wait_ms += waited_ms
                    had_turn = True
                    held_since = time.monotonic()
                    self._conn.send({"__lease__": "granted"})
                else:
                    # A release; the child did not wait for an answer and has moved on.
                    if held_since is not None:
                        lease_held_ms += (time.monotonic() - held_since) * 1000
                        held_since = None
                    leases.release(self._lease_key, self)
        except _WORKER_PIPE_FAILURES as exc:
            # send, poll, recv, and lease replies can each be the first place a
            # dead worker is observed, depending on pipe timing and platform.
            if held_since is not None:
                lease_held_ms += (time.monotonic() - held_since) * 1000
            try:
                self._proc.join(timeout=0.1)
            except Exception:
                pass
            crash = WorkerCrashed(f"{self._description()} pipe failed: {exc}")
            crash.worker_id = self.worker_id
            crash.instruction_index = instruction_index
            crash.lease_wait_ms = lease_wait_ms
            crash.lease_held_ms = lease_held_ms
            crash.output_tail = self._output_tail()
            if getattr(self, "_control", None) is not None:
                self._kill_with_gpu_lease(leases)
            crash.exitcode = (
                self._exit_status["exitcode"]
                if getattr(self, "_exit_status", None) is not None
                else self._proc.exitcode
            )
            self._abandon_and_respawn(leases, "crashed")
            raise crash from exc

    def _time_out(
        self, timed_out: WorkerTimeout, leases: GPULeases | NoopLeases, defer: bool
    ) -> None:
        """Replace this worker now, or leave it running for the caller to replace.

        Deferring answers the request at once. The deferred replacement still
        kills this worker under the GPU lease, which it may hold now, so nothing
        else runs beside it.
        """
        if defer:
            timed_out.replace_reason = "timeout"
        else:
            self._abandon_and_respawn(leases, "timeout")

    def _await_response(self, timeout: float, cancelled: threading.Event | None) -> bool:
        """:meth:`_poll_response` that also returns False once ``cancelled`` is set."""
        if cancelled is None:
            return self._poll_response(timeout)
        deadline = time.monotonic() + timeout
        while not cancelled.is_set():
            remaining = deadline - time.monotonic()
            if self._poll_response(min(_CANCEL_POLL_SECONDS, max(0.0, remaining))):
                return True
            if remaining <= 0:
                return False
        return False

    def _cancel(self, leases: GPULeases | NoopLeases) -> RequestCancelled:
        self._abandon_and_respawn(leases, "cancelled")
        return RequestCancelled(f"request cancelled in {self._description()}")

    def _capture_location(self) -> tuple[str | None, int | None]:
        """Where this worker's captured output files are, and the pid naming them."""
        if self._sandbox is not None:
            return str(self._sandbox.workspace / sandboxing.PRIVATE / "output"), self._capture_pid
        return self._capture_dir, self.pid

    def _output_tail(self) -> str:
        """What the worker had printed when it stopped answering. Its own copy
        travels back in the outcome, but a worker that never answers has none."""
        return read_captured_output(*self._capture_location(), _OUTPUT_TAIL_BYTES)

    def replace(self, leases: GPULeases | NoopLeases, reason: str) -> None:
        """Swap in a fresh process, normally on the pool's replacement thread."""
        self._abandon_and_respawn(leases, reason)

    def _abandon_and_respawn(self, leases: GPULeases | NoopLeases, reason: str) -> None:
        """Replace a worker without letting its lifecycle touch an in-use GPU.

        Kill before abandoning the lease: a timed-out kernel may still be running
        until termination completes. Then prepare off-lease but initialize under it,
        or a replacement racing a waiter creates its context alongside that
        waiter's program.
        """
        self._events.emit(
            "worker_retired",
            level=RETIRE_REASON_LEVEL.get(reason, "INFO"),
            worker_id=self.worker_id,
            gpu_id=self.gpu_id,
            generation=self.generation,
            pid=self.pid,
            reason=reason,
        )
        # Until a replacement initializes, see run. Set before the kill, so a kill
        # that fails also leaves the seat to be revived rather than reused.
        self._respawn_failed = True
        self._kill_with_gpu_lease(leases)
        leases.abandon(self._lease_key, self)
        try:
            self._respawn(leases)
        finally:
            # After the respawn: removing files on a stalled disk can block, and
            # the seat should not wait for that.
            self._remove_stale_workspace()

    def _respawn(self, leases: GPULeases | NoopLeases) -> None:
        """Start the killed worker's replacement: prepare off-lease, initialize under it."""
        if getattr(self, "_closing", None) is not None and self._closing.is_set():
            return
        try:
            self._start_process()
            with leases.initialization(self.gpu_id):
                if getattr(self, "_closing", None) is not None and self._closing.is_set():
                    return
                leases.acquire(self._lease_key, self, maintenance=True)
                try:
                    self._initialize_process()
                except WorkerCleanupError:
                    # A background replacement does not pass through submit's
                    # error handler. Quarantine before release can wake waiters.
                    leases.quarantine(self.gpu_ids)
                    raise
                finally:
                    leases.release(self._lease_key, self)
            self._respawn_failed = False
        except Exception as exc:
            if isinstance(exc, WorkerCleanupError):
                leases.quarantine(self.gpu_ids)
            if getattr(self, "_closing", None) is not None and self._closing.is_set():
                return
            self._log_failure("respawn", exc)
            raise

    def _kill_with_gpu_lease(self, leases: GPULeases | NoopLeases) -> tuple[float, float]:
        """Hold the GPU lease through context teardown, even after CPU-stage timeouts."""
        process = getattr(self, "_proc", None)
        if self.gpu_id is None or process is None or not process.is_alive():
            self._kill()
            return 0.0, 0.0
        try:
            wait_ms = leases.acquire(self._lease_key, self, maintenance=True)
        except GPUUnavailable:
            # A different request may quarantine a device during our CPU phase.
            # No new job may use any part of this tree's allocation while it is
            # forcibly drained, even though a normal lease is no longer possible.
            leases.quarantine(self.gpu_ids)
            wait_ms = 0.0
        started = time.monotonic()
        limit = getattr(self, "_kill_lease_seconds", 0.0)
        try:
            if not limit:
                self._kill()
                held_ms = (time.monotonic() - started) * 1000
            elif self._kill(timeout=limit):
                held_ms = (time.monotonic() - started) * 1000
            else:
                held_ms = self._finish_stalled_kill(leases, started)
        except WorkerCleanupError:
            leases.quarantine(self.gpu_ids)
            raise
        except Exception as exc:
            # Whatever failed, the tree's exit is unconfirmed and it may still hold
            # the GPU: never hand that device to another request.
            leases.quarantine(self.gpu_ids)
            raise WorkerCleanupError(f"worker kill failed: {type(exc).__name__}: {exc}") from exc
        leases.release(self._lease_key, self)  # a no-op if the stalled kill released it
        return wait_ms, held_ms

    def _finish_stalled_kill(self, leases: GPULeases | NoopLeases, started: float) -> float:
        """Finish a kill that outlasted ``kill_lease_seconds``; return ms the lease was held.

        A process stuck in uninterruptible sleep (for example on a stalled disk)
        cannot exit, and holding the GPU for it stops every other worker. Release
        the lease only when the tree can no longer start GPU work - every survivor
        has SIGKILL pending, whatever state its threads are in - and NVML has seen
        no kernel running for several polls in a row; then wait for the tree
        off-lease. This seat stays out of service until then, since its
        replacement starts only after the kill returns.
        """
        self._events.emit(
            "worker_kill_stalled",
            level="WARNING",
            worker_id=self.worker_id,
            gpu_id=self.gpu_id,
            generation=self.generation,
            pid=self.pid,
            waited_seconds=round(time.monotonic() - started, 3),
        )
        idle_polls = 0
        while not self._kill(timeout=_STALLED_KILL_POLL_SECONDS):
            idle = _killed_or_uninterruptible(self._proc.pid) and all(
                nvml.kernel_utilization(gpu) == 0 for gpu in self.gpu_ids
            )
            idle_polls = idle_polls + 1 if idle else 0
            if idle_polls < _STALLED_KILL_IDLE_POLLS:
                continue
            held_ms = (time.monotonic() - started) * 1000
            leases.release(self._lease_key, self)
            self._events.emit(
                "worker_kill_lease_released",
                level="WARNING",
                worker_id=self.worker_id,
                gpu_id=self.gpu_id,
                generation=self.generation,
                pid=self.pid,
                lease_held_ms=held_ms,
            )
            self._kill()
            self._emit_kill_finished(started)
            return held_ms
        self._emit_kill_finished(started)
        return (time.monotonic() - started) * 1000

    def _emit_kill_finished(self, started: float) -> None:
        self._events.emit(
            "worker_kill_finished",
            level="WARNING",
            worker_id=self.worker_id,
            gpu_id=self.gpu_id,
            generation=self.generation,
            pid=self.pid,
            elapsed_seconds=round(time.monotonic() - started, 3),
        )

    def _remove_stale_workspace(self) -> None:
        """Remove the workspace a timed-out request left to this kill."""
        stale = getattr(self, "_stale_workspace", None)
        if stale is not None:
            self._stale_workspace = None
            self._remove_workspace(stale)

    def _remove_workspace(self, workspace: tempfile.TemporaryDirectory) -> None:
        """Remove a request's workspace; a failure is logged, not raised, since the
        request's own outcome is already decided."""
        try:
            workspace.cleanup()
        except OSError as exc:
            self._events.emit(
                "workspace_cleanup_failed",
                level="WARNING",
                worker_id=self.worker_id,
                gpu_id=self.gpu_id,
                path=workspace.name,
                error=f"{type(exc).__name__}: {exc}",
            )

    def _description(self) -> str:
        return "CPU worker" if self.gpu_id is None else f"worker on GPUs {self.gpu_ids}"

    def begin_shutdown(self) -> None:
        # Initialization waits must stay outside this lock.
        with self._lifecycle_lock:
            self._closing.set()

    def _wait_for_exit(self, timeout=None):
        if self._control is None:
            # Bubblewrap's PID namespace owns the entire tree. Its exit is the
            # cleanup acknowledgement, and its status includes interpreter exit.
            self._proc.join(timeout=timeout)
            if self._proc.is_alive():
                return None
            self._exit_status = {"exitcode": self._proc.exitcode, "orphaned": False}
            return self._exit_status
        deadline = None if timeout is None else time.monotonic() + timeout
        if self._exit_status is None and not getattr(self, "_finish_sent", False):
            # Once per process: a stalled kill calls this repeatedly, and unread
            # commands would eventually fill the pipe and block this send.
            self._finish_sent = True
            try:
                # A retiring request still owns its devices. Permit natural
                # exit followed by descendant cleanup under that same lease.
                self._control.send("finish")
            except _WORKER_PIPE_FAILURES:
                pass  # A terminate request may already have produced the acknowledgement.
        while self._exit_status is None:
            try:
                remaining = None if deadline is None else max(0, deadline - time.monotonic())
                if not self._control.poll(remaining):
                    return None
                status = self._control.recv()
            except _WORKER_PIPE_FAILURES as exc:
                raise WorkerCleanupError("worker supervisor lost before cleanup completed") from exc
            if "pid" in status:
                self.pid = status["pid"]
                continue
            if "__cleanup__" in status:
                continue
            if "exitcode" not in status:
                raise WorkerCleanupError(f"worker cleanup failed: {status}")
            self._exit_status = status
            self._proc.join()
        return self._exit_status

    def _kill(self, timeout: float | None = None) -> bool:
        """Kill the worker and its tree. False if a supervised tree is still
        draining after ``timeout`` seconds; call again to keep waiting."""
        if getattr(self, "_control", None) is not None:
            if self._proc.pid is not None and self._exit_status is None:
                if not getattr(self, "_terminate_sent", False):
                    self._terminate_sent = True
                    try:
                        self._control.send("terminate")
                    except _WORKER_PIPE_FAILURES:
                        pass  # A completed supervisor may already have sent its acknowledgement.
                if self._wait_for_exit(timeout) is None:
                    return False
            self._conn.close()
            self._control.close()
            return True
        process = getattr(self, "_proc", None)
        sandbox = getattr(self, "_sandbox", None)
        try:
            if process is not None:
                _terminate_process_tree(process, self._termination_grace_seconds)
        except Exception:
            pass
        if sandbox is not None and process is not None and process.is_alive():
            # Never clear a workspace while a surviving process can still use
            # it, or proceed to a new generation after failed termination.
            raise WorkerCleanupError("sandbox worker survived termination")
        try:
            self._conn.close()
        except Exception:
            pass
        if sandbox is not None:
            self._sandbox = None
            try:
                sandbox.close()
            except OSError as exc:
                self._log_failure("sandbox_cleanup", exc)
        return True

    def close(self) -> None:
        try:
            self._conn.send(None)
        except Exception:
            pass
        self._kill()
        self._remove_stale_workspace()


def _supervise_worker(control, conn, device, factory, max_requests, capture_dir, grace):
    """Own one worker and reap its descendants before acknowledging termination."""
    if hasattr(os, "setsid"):
        os.setsid()
    linux = sys.platform == "linux"
    if linux and not _enable_child_subreaper():
        control.send({"error": "cannot supervise worker descendants"})
        return
    inspection, child_inspection = mp.get_context("spawn").Pipe()
    runner = mp.get_context("spawn").Process(
        target=worker_main,
        args=(device, conn, factory, max_requests, capture_dir, False, child_inspection),
    )
    runner.start()
    child_inspection.close()
    conn.close()
    terminating = False
    cleanup_authorized = False
    inspecting = True

    def receive_command():
        nonlocal cleanup_authorized, terminating
        command = control.recv()
        if command not in ("finish", "terminate"):
            raise ValueError(f"unknown worker supervisor command: {command!r}")
        cleanup_authorized = True
        terminating = command == "terminate"

    try:
        control.send({"pid": runner.pid})
        while runner.is_alive():
            ready = wait([control, inspection] if inspecting else [control], timeout=0.02)
            if control in ready:
                receive_command()
                if terminating:
                    break
            if inspection in ready:
                try:
                    inspection.recv()
                    # Read the interpreter first, then adopted children. This
                    # order also catches a launcher exiting during inspection.
                    has_children = bool(
                        _children(runner.pid) or (_children(os.getpid()) - {runner.pid})
                    )
                    inspection.send(has_children)
                except _WORKER_PIPE_FAILURES:
                    # The interpreter may be in finalizers after closing this
                    # pipe; keep waiting for its normal exit or termination.
                    inspecting = False
            runner.join(timeout=0)
    finally:
        try:
            if not cleanup_authorized:
                # Crashes and supervisor errors can happen during an off-lease
                # CPU phase. Even this finally path must wait for the parent to
                # reacquire the devices before terminating any descendants.
                control.send({"__cleanup__": "required", "interpreter_exitcode": runner.exitcode})
                receive_command()
            if linux:
                if not terminating:
                    _wait_for_tree_exit(runner, grace)
                orphaned = _drain_children(runner, grace)
            else:
                _terminate_process_tree(runner, grace)
                orphaned = False
            control.send({"exitcode": runner.exitcode, "orphaned": orphaned})
        except Exception as exc:
            # The parent treats this as unconfirmed cleanup, as it would a lost
            # supervisor, but its event log then names the cause.
            try:
                control.send({"error": f"{type(exc).__name__}: {exc}"})
            except _WORKER_PIPE_FAILURES:
                pass
            raise
        finally:
            # Losing the control pipe before a grant leaves cleanup unconfirmed;
            # the parent quarantines the devices instead of authorizing reuse.
            control.close()
            inspection.close()


def _sandbox_main() -> None:
    """Private entry point for ``python -m kcoral.runtime.worker`` inside bubblewrap."""
    from multiprocessing.connection import Connection

    conn = Connection(os.dup(0))
    with open(os.devnull, "rb") as null:
        os.dup2(null.fileno(), 0)
    sandboxing.activate()
    # Both sides are trusted KCoral processes and use the existing protocol.
    device, factory, max_requests = conn.recv()
    worker_main(
        device,
        conn,
        factory,
        max_requests,
        capture_dir=f"{sandboxing.WORKSPACE}/{sandboxing.PRIVATE}/output",
        isolated=True,
    )


if __name__ == "__main__":
    _sandbox_main()
