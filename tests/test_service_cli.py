"""Standalone server and routed-node launchers, without a GPU."""

import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from kcoral import Client, Program
from kcoral.__main__ import main
from kcoral.server import cli as commands
from kcoral.server.cli import build_parser, config_from_args

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def launch(monkeypatch):
    for name in ("KCORAL_ROUTER_ENDPOINT", "KCORAL_NODE_ID", "KCORAL_NODE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    calls = []
    monkeypatch.setattr(commands, "exec_native_binary", lambda *a, **kw: calls.append((a, kw)))
    return calls


def test_router_forwards_options(launch):
    main(["router", "--port", "9001", "--max-queued-requests=20"])
    assert launch == [(("kcoral-router", ["--port", "9001", "--max-queued-requests=20"]), {})]


def test_routed_node_preserves_worker_options_and_python_environment(launch):
    main(
        [
            "server",
            "--router=http://router:9000",
            "--node-id=cpu-a",
            "--device=cpu",
            "--num-workers",
            "3",
            "--host",
            "0.0.0.0",
            "--port",
            "8123",
            "--log-dir=logs with spaces",
            "--no-log-console",
            "--no-log-programs",
            "--sandbox-readonly-path=/opt/compiler one",
            "--sandbox-readonly-path=/opt/compiler-two",
            "--health-interval-seconds=0.25",
            "--restart-jitter=0",
        ]
    )
    (name, argv), kwargs = launch[0]
    assert name == "kcoral-node"
    assert argv[:2] == ["--server-url", "http://127.0.0.1:8123/"]
    assert "--router-endpoint" in argv
    boundary = argv.index("--")
    assert argv[boundary + 1 : boundary + 4] == [sys.executable, "-m", "kcoral.server.cli"]
    worker_args = argv[boundary + 4 :]
    config = config_from_args(build_parser().parse_args(worker_args))
    assert config.device == "cpu" and config.num_workers == 3
    assert config.log_dir == Path("logs with spaces")
    assert config.log_console is False and config.log_programs is False
    assert config.sandbox_readonly_paths == [Path("/opt/compiler one"), Path("/opt/compiler-two")]
    assert worker_args[:5] == ["--device=cpu", "--num-workers", "3", "--host", "0.0.0.0"]
    assert "--log-dir=logs with spaces" in worker_args
    assert "--sandbox-readonly-path=/opt/compiler one" in worker_args
    assert not any(arg.startswith("--health-interval-seconds") for arg in worker_args)
    assert "--host=0.0.0.0" in worker_args
    assert "--health-interval-seconds=0.25" in argv
    assert "KCORAL_ROUTER_ENDPOINT" not in kwargs["env"]


def test_standalone_runs_in_the_current_process_without_helpers(launch, monkeypatch):
    served = []
    monkeypatch.setattr(commands, "serve", served.append)
    monkeypatch.setattr(commands.shutil, "which", lambda *a, **kw: pytest.fail("helper lookup"))
    main(["server", "--device=cpu", "--num-workers=3", "--log-dir=with spaces"])
    assert not launch
    config = config_from_args(served[0])
    assert config.device == "cpu" and config.num_workers == 3
    assert config.log_dir == Path("with spaces")


@pytest.mark.parametrize("option", ["--health-interval-seconds=2", "--restart-jitter=0.2"])
def test_standalone_rejects_router_only_options(launch, option, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["server", option])
    assert exc.value.code == 2
    assert "requires --router" in capsys.readouterr().err
    assert not launch


def test_routed_defaults_are_owned_by_the_supervisor(launch):
    main(["server", "--router", "http://router:9000", "--node-id", "cpu-a"])
    argv = launch[0][0][1]
    assert not any(
        arg.startswith("--" + name) for arg in argv for name in commands._SUPERVISOR_OPTIONS
    )


def test_only_explicit_supervisor_overrides_are_forwarded(launch):
    main(
        [
            "server",
            "--router",
            "http://router:9000",
            "--node-id",
            "cpu-a",
            "--failure-threshold=5",
            "--restart-min-delay-seconds",
            "2.5",
        ]
    )
    argv = launch[0][0][1]
    overrides = [
        arg
        for arg in argv
        if any(arg.startswith("--" + name) for name in commands._SUPERVISOR_OPTIONS)
    ]
    assert overrides == ["--failure-threshold=5", "--restart-min-delay-seconds=2.5"]


def test_advanced_supervisor_options_do_not_clutter_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["server", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--router" in help_text and "--health-interval-seconds" not in help_text


def test_routing_flags_override_environment_without_exposing_token(launch, monkeypatch):
    monkeypatch.setenv("KCORAL_ROUTER_ENDPOINT", "http://old:9000")
    monkeypatch.setenv("KCORAL_NODE_ID", "old")
    monkeypatch.setenv("KCORAL_NODE_TOKEN", "old-token")
    main(
        [
            "server",
            "--router",
            "http://new:9000",
            "--node-id",
            "new",
            "--node-token",
            "new-token",
        ]
    )
    (_, argv), kwargs = launch[0]
    assert argv[argv.index("--router-endpoint") + 1] == "http://new:9000"
    assert argv[argv.index("--node-id") + 1] == "new"
    assert "new-token" not in " ".join(argv)
    assert kwargs["env"]["KCORAL_NODE_TOKEN"] == "new-token"
    assert "KCORAL_ROUTER_ENDPOINT" not in kwargs["env"]
    assert "KCORAL_NODE_ID" not in kwargs["env"]


def test_routing_environment_alone_is_supported(launch, monkeypatch):
    monkeypatch.setenv("KCORAL_ROUTER_ENDPOINT", "http://router:9000")
    monkeypatch.setenv("KCORAL_NODE_ID", "gpu-a")
    monkeypatch.setenv("KCORAL_SERVER_HOST", "0.0.0.0")
    monkeypatch.setenv("KCORAL_SERVER_PORT", "8123")
    main(["server"])
    argv = launch[0][0][1]
    assert argv[argv.index("--router-endpoint") + 1] == "http://router:9000"
    assert argv[argv.index("--node-id") + 1] == "gpu-a"
    assert argv[argv.index("--server-url") + 1] == "http://127.0.0.1:8123/"
    assert argv[-2:] == ["--host=0.0.0.0", "--port=8123"]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--router", "http://router:9000"],
        ["--node-id", "gpu-a"],
        ["--port", "0"],
        ["--num-workers", "0"],
    ],
)
def test_invalid_settings_never_start_a_process(launch, arguments):
    with pytest.raises(SystemExit):
        route = (
            []
            if arguments[0] in {"--router", "--node-id"}
            else ["--router", "http://router:9000", "--node-id", "cpu-a"]
        )
        main(["server", *route, *arguments])
    assert not launch


def test_native_binary_prefers_current_environment_and_replaces_process(monkeypatch):
    searched, executed = [], []
    monkeypatch.setattr(
        commands.shutil, "which", lambda name, path: searched.append(path) or "/native/helper"
    )
    monkeypatch.setattr(commands.os, "execve", lambda *args: executed.append(args))
    commands.exec_native_binary("kcoral-router", ["--port", "9000"], env={"EXPLICIT": "1"})
    assert searched[0].split(os.pathsep)[0] == str(Path(sys.executable).parent)
    assert executed == [("/native/helper", ["/native/helper", "--port", "9000"], {"EXPLICIT": "1"})]


def test_missing_helper_has_installation_instructions(monkeypatch):
    monkeypatch.setattr(commands.shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(commands.sys, "platform", "linux")
    with pytest.raises(SystemExit, match="KCORAL_BUILD_RUST=1") as raised:
        commands.exec_native_binary("kcoral-node", [])
    assert "cargo build --release --locked" in str(raised.value)


def test_missing_helper_outside_linux_says_routers_need_linux(monkeypatch):
    monkeypatch.setattr(commands.shutil, "which", lambda *args, **kwargs: None)
    monkeypatch.setattr(commands.sys, "platform", "darwin")
    with pytest.raises(SystemExit, match="run only on Linux"):
        commands.exec_native_binary("kcoral-router", [])


def _binary_dir():
    binary = Path(os.environ.get("KCORAL_NODE_BIN", ROOT / "target/debug/kcoral-node"))
    if not binary.is_file() or not binary.with_name("kcoral-router").is_file():
        if os.environ.get("KCORAL_REQUIRE_GATEWAY_TESTS") == "1":
            pytest.fail("build the Rust supervisor and Router before running these tests")
        pytest.skip("build the Rust supervisor and Router to test the public launchers")
    return binary.parent


@pytest.mark.parametrize(
    "arguments",
    [
        ["--health-interval-seconds", "0"],
        ["--failure-threshold", "0"],
        ["--restart-jitter", "0.6"],
        ["--health-timeout-seconds", "nan"],
        ["--restart-min-delay-seconds", "20", "--restart-max-delay-seconds", "10"],
    ],
)
def test_rust_validates_supervisor_overrides_before_starting_a_child(arguments):
    env = {k: v for k, v in os.environ.items() if not k.startswith("KCORAL_")}
    env.update(PYTHONPATH=str(ROOT / "python"), PATH=str(_binary_dir()))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "kcoral",
            "server",
            "--router",
            "http://127.0.0.1:1",
            "--node-id",
            "invalid-config",
            "--device",
            "cpu",
            *arguments,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "started KCoral Server child" not in result.stdout + result.stderr


def _port(host="127.0.0.1", family=socket.AF_INET):
    with socket.socket(family) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


def _wait(check, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.1)
    pytest.fail("service condition timed out")


@contextmanager
def _running(tmp_path, name, *args, extra_env=None, use_helpers=True):
    log_path = tmp_path / (name + ".log")
    env = {k: v for k, v in os.environ.items() if not k.startswith("KCORAL_")}
    env.update(
        {
            "PYTHONPATH": str(ROOT / "python"),
            "PATH": str(_binary_dir()) if use_helpers else "",
            **(extra_env or {}),
        }
    )
    with log_path.open("w") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "kcoral", *args], env=env, stdout=log, stderr=log
        )
        try:
            yield proc, log_path
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            expected = (0,) if use_helpers else (0, -signal.SIGINT, -signal.SIGTERM)
            assert proc.returncode in expected, log_path.read_text()


def _healthy(url, process, log_path, previous=None):
    assert process.poll() is None, log_path.read_text()
    try:
        with httpx.Client(trust_env=False) as client:
            response = client.get(url + "/health", timeout=1)
        if response.status_code != 200:
            return None
        value = response.json()
        return value if value.get("instance_id") != previous or previous is None else None
    except httpx.TransportError:
        return None


def _program():
    program = Program()
    module = program.upload(id="module", kind="module", source="def answer():\n    return 42\n")
    fn = program.get_function(id="fn", module=module, name="answer")
    result = program.run(id="result", fn=fn)
    program.return_(key="answer", value=result)
    return program


def _server_options(tmp_path, port, *, routed=False):
    options = [
        "server",
        "--device",
        "cpu",
        "--num-workers",
        "1",
        "--sandbox",
        "none",
        "--port",
        str(port),
        "--log-dir",
        str(tmp_path / "events"),
        "--disk-cache-dir",
        "",
    ]
    if routed:
        options += [
            "--health-interval-seconds",
            "0.1",
            "--restart-min-delay-seconds",
            "0.1",
            "--restart-max-delay-seconds",
            "0.1",
            "--startup-grace-seconds",
            "10",
            "--termination-grace-seconds",
            "0.1",
        ]
    return options


def test_server_keeps_idle_connections_longer_than_the_client(monkeypatch):
    import uvicorn

    started = []

    class Server:
        def __init__(self, config, app):
            started.append(config)

        def run(self):
            pass

    components = (uvicorn, lambda config: None, Server)
    monkeypatch.setattr(commands, "server_components", lambda: components)
    commands.serve(build_parser().parse_args(["--device", "cpu"]))
    # Otherwise a delayed request can arrive on a connection that the server has just closed.
    assert started[0].timeout_keep_alive >= httpx.Limits().keepalive_expiry + 60


@pytest.mark.parametrize("routed", [False, True])
def test_public_server_runs_directly_or_supervises_a_routed_node(tmp_path, routed):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    server_port = _port()
    direct_url = f"http://127.0.0.1:{server_port}"
    with ExitStack() as stack:
        options = _server_options(tmp_path, server_port, routed=routed)
        if routed:
            router_port = _port()
            url = f"http://127.0.0.1:{router_port}"
            router, router_log = stack.enter_context(
                _running(
                    tmp_path,
                    "router",
                    "router",
                    "--port",
                    str(router_port),
                    "--recovery-threshold",
                    "1",
                    extra_env={"KCORAL_NODE_TOKEN": "test-token"},
                )
            )
            options += ["--router", url, "--node-id", "cpu-a", "--node-token", "test-token"]
        else:
            url = direct_url
        server, server_log = stack.enter_context(
            _running(tmp_path, "server", *options, use_helpers=routed)
        )
        health = _wait(lambda: _healthy(direct_url, server, server_log))
        if routed:
            _wait(lambda: _healthy(url, router, router_log))
        with Client(url) as client:
            assert client.execute(_program()).results == {"answer": 42}
        if routed:
            # The public launcher execs the supervisor, whose direct child is the
            # Python server. Kill it, then prove a new generation can execute work.
            children = {
                int(pid)
                for thread in Path(f"/proc/{server.pid}/task").iterdir()
                for pid in (thread / "children").read_text().split()
            }
            assert len(children) == 1
            child = children.pop()
            os.kill(child, signal.SIGKILL)
            _wait(lambda: _healthy(direct_url, server, server_log, health["instance_id"]))

            # A fresh slot and a fresh status report must agree before routing.
            def recovered():
                try:
                    with Client(url) as client:
                        return client.execute(_program()).results == {"answer": 42}
                except Exception:
                    return False

            _wait(recovered)
            assert "restarting KCoral Server" in server_log.read_text()
        else:
            # Each worker has a Python supervisor that is a direct child of
            # the serving process; standalone mode adds no routed-node launcher.
            identity = Program()
            module = identity.upload(
                id="identity",
                kind="module",
                source="""
import os
from pathlib import Path

def parent():
    supervisor = os.getppid()
    status = Path(f"/proc/{supervisor}/status").read_text().splitlines()
    serving = next(line.split()[1] for line in status if line.startswith("PPid:"))
    return [supervisor, int(serving)]
""",
            )
            fn = identity.get_function(id="parent", module=module, name="parent")
            result = identity.run(id="pid", fn=fn)
            identity.return_(key="pid", value=result)
            with Client(url) as client:
                supervisor, serving = client.execute(identity).results["pid"]
            assert supervisor != server.pid
            assert serving == server.pid
            assert "KCoral Server child" not in server_log.read_text()
        # A normal stop must finish accepted work even when it takes longer
        # than the grace period used for unhealthy-service restarts.
        started = tmp_path / "request-started"
        pending = Program()
        module = pending.upload(
            id="pending_module",
            kind="module",
            source=(
                "import time\nfrom pathlib import Path\n"
                f"def finish():\n    Path({str(started)!r}).touch()\n"
                "    time.sleep(0.8)\n    return 'finished'\n"
            ),
        )
        fn = pending.get_function(id="finish", module=module, name="finish")
        result = pending.run(id="result", fn=fn)
        pending.return_(key="value", value=result)
        with ThreadPoolExecutor(max_workers=1) as pool, Client(url) as client:
            future = pool.submit(client.execute, pending, timeout_seconds=10)
            _wait(started.exists)
            server.send_signal(signal.SIGTERM if routed else signal.SIGINT)
            assert future.result(timeout=15).results == {"value": "finished"}
            code = server.wait(timeout=15)
            assert code == 0 if routed else code in (0, -signal.SIGINT)

    if routed:
        assert not Path(f"/proc/{child}").exists()


@pytest.mark.parametrize("host", ["0.0.0.0", "::1", "::", "interface"])
def test_supervisor_health_with_bind_addresses(tmp_path, host):
    if host == "interface":
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            host = sock.getsockname()[0]
    ipv6 = ":" in host
    target = "::1" if ipv6 else ("127.0.0.1" if host == "0.0.0.0" else host)
    try:
        port = _port(target, socket.AF_INET6 if ipv6 else socket.AF_INET)
    except OSError:
        pytest.skip("bind address is unavailable on this host")
    url = f"http://[{target}]:{port}" if ipv6 else f"http://{target}:{port}"
    with _running(
        tmp_path,
        "bind",
        *_server_options(tmp_path, port, routed=True),
        "--router",
        "http://127.0.0.1:1",
        "--node-id",
        "bind-check",
        "--host",
        host,
    ) as (
        proc,
        log,
    ):
        _wait(lambda: _healthy(url, proc, log))
        # Observe multiple real probes after startup; a 403 or failed bind must
        # not be hidden by the startup grace period.
        time.sleep(0.5)
        assert (
            "health check failed" not in log.read_text().split("Application startup complete.")[-1]
        )
