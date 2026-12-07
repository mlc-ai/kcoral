"""Server configuration (limits and scheduling)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_disk_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    cache_home = Path(base) if base and Path(base).is_absolute() else Path.home() / ".cache"
    return cache_home / "kcoral" / "files"


@dataclass(frozen=True)
class ServerConfig:
    """Immutable worker, cache, logging and request-limit configuration.

    Construct with keyword arguments to override the defaults shown in the
    signature. GPU device identifiers are physical device numbers. CPU mode
    uses ``num_workers`` instead of ``workers_per_gpu`` and ignores ``gpus``.

    ``log_dir=None`` disables log files and saved programs for applications
    created directly in Python. Console events remain enabled by default;
    set ``log_console=False`` to disable them too.
    The command-line interface instead defaults its log directory to
    ``logs``. The file-cache path defaults to an absolute ``XDG_CACHE_HOME``
    followed by ``kcoral/files``, or ``~/.cache/kcoral/files`` otherwise.
    Set ``disk_cache_dir=None`` or ``disk_cache_capacity_mbytes=0`` to disable it.
    ``gpu_lock_dir=None`` (the default) leaves GPUs unlocked across servers; set
    it to a directory shared by every server on the host to make them take turns.

    See the configuration guide for the meaning and unit of every field.
    """

    gpus: list[int] = field(default_factory=lambda: [0])
    log_dir: Path | None = None  # structured event logs; None disables file logging
    log_console: bool = True  # mirror events to stderr as well as the log file
    log_programs: bool = True  # keep each request's program JSON beside the log
    cache_capacity_bytes: int = 16 * 1024**3  # 16 GB byte cache
    disk_cache_dir: Path | None = field(default_factory=_default_disk_cache_dir)
    disk_cache_capacity_mbytes: int = 16 * 1024  # MiB (1024**2 bytes); 0 disables file caching
    default_timeout_seconds: float = 300.0  # per-request execution timeout
    max_timeout_seconds: float = 900.0
    worker_wait_timeout_seconds: float = 1800.0  # wait for a free worker before 503
    workers_per_gpu: int = 8
    max_requests_per_worker: int = 1  # fresh process/context per request; 0 = unlimited
    sandbox: str = "bubblewrap"  # "none" explicitly disables filesystem isolation
    sandbox_readonly_paths: list[Path] = field(default_factory=list)
    lease_policy: str = "fifo"  # "fair" takes turns between clients on each GPU
    gpu_lock_dir: Path | None = None  # per-GPU lock files shared by all servers on the host
    worker_termination_grace_seconds: float = 5.0  # SIGTERM-to-SIGKILL window on kill
    # Opt-in (0 disables; sandbox="none" only): how long a worker kill may hold its
    # GPU lease before releasing it, once SIGKILL has reached the whole tree and the
    # GPU is idle. The worker's seat stays out of service until its tree exits.
    # Must exceed twice worker_termination_grace_seconds.
    worker_kill_lease_seconds: float = 0.0
    max_request_bytes: int = 256 * 1024**2  # 256 MB request cap
    max_response_bytes: int = 256 * 1024**2  # cap on the serialized results payload
    output_limit_bytes: int = 1024**2  # per-request stdout/stderr capture cap
    max_output_limit_bytes: int = 16 * 1024**2  # cap on a client-requested limit
    device: str = "gpu"
    num_workers: int = 1  # CPU workers; ignored in GPU mode
    router_endpoint: str | None = None  # enables outbound gRPC data slots
    node_id: str | None = None
    node_token: str | None = None


def check_kill_lease_seconds(
    kill_lease_seconds: float, termination_grace_seconds: float, sandbox: str
) -> None:
    """Reject a kill time limit that is not finite, negative, unsupported, or would
    end before the kill can have sent SIGKILL.

    0 disables it. A positive limit must exceed twice the SIGTERM-to-SIGKILL grace:
    a retiring worker's supervisor first allows that long for a clean exit, then
    SIGTERMs what is left and SIGKILLs it after the grace again. It also needs the
    supervised (``sandbox="none"``) worker, whose kill can be waited on in steps.
    """
    if not math.isfinite(kill_lease_seconds):
        raise ValueError(f"worker kill lease seconds must be finite, got {kill_lease_seconds}")
    if kill_lease_seconds < 0:
        raise ValueError("worker kill lease seconds must be non-negative (0 disables it)")
    if kill_lease_seconds == 0:
        return
    if kill_lease_seconds <= 2 * termination_grace_seconds:
        raise ValueError(
            "worker kill lease seconds must exceed twice the worker termination grace "
            f"seconds ({kill_lease_seconds} <= 2 * {termination_grace_seconds})"
        )
    if sandbox != "none":
        raise ValueError("worker kill lease seconds requires sandbox='none'")
