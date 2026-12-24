"""Process-tree inspection and signalling used to kill a worker."""

import os
import signal
import sys

import pytest

from kcoral.support import platform as platform_module

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")

KILL = 1 << (signal.SIGKILL - 1)
TERM = 1 << (signal.SIGTERM - 1)


def _fake_process(proc, pid, threads, shared_pending=0):
    """Write /proc/<pid>/status and task/<tid>/{stat,status}; threads maps tid to
    (state letter, the thread's own pending mask)."""
    root = proc / str(pid)
    (root / "task").mkdir(parents=True)
    (root / "status").write_text(
        f"Name:\tfake\nSigPnd:\t{0:016x}\nShdPnd:\t{shared_pending:016x}\n"
    )
    for tid, (state, pending) in threads.items():
        task = root / "task" / str(tid)
        task.mkdir()
        (task / "stat").write_text(f"{tid} (cuda worker) {state} 1 1 1 0 -1")
        (task / "status").write_text(f"SigPnd:\t{pending:016x}\nShdPnd:\t{shared_pending:016x}\n")


@pytest.mark.parametrize(
    "threads, shared_pending, past",
    [
        ({1: ("D", 0), 2: ("D", 0)}, KILL, True),  # stuck, but SIGKILL pending for the group
        ({1: ("D", 0), 2: ("S", KILL)}, 0, False),  # main thread in D, nothing pending there
        ({1: ("D", 0), 2: ("R", 0)}, 0, False),  # a second thread can still launch work
        ({1: ("D", KILL), 2: ("S", KILL)}, 0, True),  # SIGKILL pending on every thread
        ({1: ("Z", 0), 2: ("D", KILL)}, 0, True),  # main thread exited, the rest killed
        ({1: ("S", TERM)}, 0, False),  # only SIGTERM pending
        ({1: ("Z", 0)}, 0, True),  # exited, not yet reaped
    ],
)
def test_every_thread_must_be_killed_or_gone(tmp_path, threads, shared_pending, past):
    _fake_process(tmp_path, 100, threads, shared_pending)
    assert platform_module._past_user_code(100, proc=tmp_path) is past


def test_signalling_a_reaped_group_leader_with_live_members_is_a_no_op():
    """Some kernels report EINVAL, not ESRCH, while the pid still names a group."""
    read, write = os.pipe()
    leader = os.fork()
    if leader == 0:
        os.setsid()
        if os.fork() == 0:
            os.close(write)
            os.read(read, 1)  # stay in the group until the test ends
        os._exit(0)
    try:
        os.close(read)
        os.waitpid(leader, 0)
        platform_module._signal(leader, signal.SIGTERM)
    finally:
        os.close(write)
