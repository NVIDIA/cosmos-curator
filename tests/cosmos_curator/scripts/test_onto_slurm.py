# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the per-node Slurm launcher."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import attrs
import pytest

from cosmos_curator.scripts import onto_slurm
from cosmos_curator.scripts.onto_slurm import (
    _RAY_DASHBOARD_AGENT_GRPC_PORT,
    _RAY_DASHBOARD_HOST,
    _RAY_DASHBOARD_PORT,
    _RAY_GCS_SERVER_PORT,
    _RAY_METRICS_EXPORT_PORT,
    _RAY_NODE_MANAGER_PORT,
    _RAY_OBJECT_MANAGER_PORT,
    _RAY_RUNTIME_ENV_AGENT_PORT,
    RayConfig,
    RayObjectSpillingConfig,
    RayObjectSpillingParams,
    RaySystemConfig,
    SlurmEnv,
    display_nvidia_smi,
    get_ray_command,
    get_ray_worker_count,
    hostname,
    main,
    wait_for_workers,
)


class TestHostname:
    """Test the hostname function."""

    def test_hostname(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test the hostname function.

        Args:
            monkeypatch: The monkeypatch object.

        """
        monkeypatch.setattr(socket, "gethostname", lambda: "test-hostname")
        assert hostname() == "test-hostname"


class TestSlurmEnv:
    """SlurmEnv tests."""

    def test_from_env_with_required_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test from_env with required vars.

        Args:
            monkeypatch: The monkeypatch object.

        """
        SLURM_NNODES = 4
        RAY_STOP_RETRIES_AFTER = 2
        SLURM_PROCID = 1
        # Set environment variables
        monkeypatch.delenv("SLURM_JOB_NUM_NODES", raising=False)
        monkeypatch.setenv("SLURM_NNODES", str(SLURM_NNODES))
        monkeypatch.setenv("HEAD_NODE_ADDR", "head-node")
        monkeypatch.setenv("SLURMD_NODENAME", "worker1")
        monkeypatch.setenv("RAY_STOP_RETRIES_AFTER", str(RAY_STOP_RETRIES_AFTER))
        monkeypatch.setenv("SLURM_PROCID", str(SLURM_PROCID))
        slurm_env = SlurmEnv.from_env()

        assert slurm_env.num_nodes == SLURM_NNODES
        assert slurm_env.head_node == "head-node"
        assert slurm_env.nodename == "worker1"
        assert slurm_env.stop_retries_after == RAY_STOP_RETRIES_AFTER
        assert slurm_env.procid == SLURM_PROCID
        assert slurm_env.is_head_node() is False

    def test_from_env_missing_required_vars(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test from_env with missing required vars.

        Args:
            monkeypatch: The monkeypatch object.

        """
        for var in ["SLURM_NNODES", "HEAD_NODE_ADDR", "SLURMD_NODENAME", "RAY_STOP_RETRIES_AFTER", "SLURM_PROCID"]:
            if var in os.environ:
                monkeypatch.delenv(var)

        with pytest.raises(ValueError, match=r"Error: environment variable .* is not set"):
            SlurmEnv.from_env()

    def test_from_env_prefers_job_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The one-node head step must wait for all allocated nodes."""
        monkeypatch.setenv("SLURM_NNODES", "1")
        monkeypatch.setenv("SLURM_JOB_NUM_NODES", "4")
        monkeypatch.setenv("HEAD_NODE_ADDR", "head-node")
        monkeypatch.setenv("SLURMD_NODENAME", "head-node")
        monkeypatch.setenv("RAY_STOP_RETRIES_AFTER", "600")
        monkeypatch.setenv("SLURM_PROCID", "0")

        slurm_env = SlurmEnv.from_env()

        assert slurm_env.num_nodes == 4
        assert slurm_env.is_head_node() is True


class TestRayConfig:
    """RayConfig class tests."""

    def test_config_classes_serialization(self) -> None:
        """Test config classes serialization."""
        # Test constants
        TEST_SPILL_BUFFER_SIZE = 2000000

        params = RayObjectSpillingParams(directory_path=Path("/test/path"), buffer_size=TEST_SPILL_BUFFER_SIZE)
        assert params.directory_path == Path("/test/path")
        assert params.buffer_size == TEST_SPILL_BUFFER_SIZE

        config = RayObjectSpillingConfig(type="filesystem", params=params)
        config_json = config.to_json()
        assert '"type": "filesystem"' in config_json
        assert '"/test/path"' in config_json

        sys_config = RaySystemConfig(local_fs_capacity_threshold=0.85, object_spilling_config=config)
        sys_config_json = sys_config.to_json()
        assert '"local_fs_capacity_threshold": 0.85' in sys_config_json
        assert '"object_spilling_config"' in sys_config_json

    def test_from_env_with_default_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test from_env with default values.

        Args:
            monkeypatch: The monkeypatch object.

        """
        # Clear any existing environment variables
        for var in [
            "RAY_GCS_SERVER_PORT",
            "RAY_DASHBOARD_HOST",
            "RAY_DASHBOARD_PORT",
            "RAY_OBJECT_MANAGER_PORT",
            "RAY_NODE_MANAGER_PORT",
            "RAY_DASHBOARD_AGENT_GRPC_PORT",
            "RAY_RUNTIME_ENV_AGENT_PORT",
            "XENNA_RAY_METRICS_PORT",
            "COSMOS_CURATOR_RAY_IO_SLOTS_PER_NODE",
        ]:
            if var in os.environ:
                monkeypatch.delenv(var)

        config = RayConfig.from_env()

        assert config.gcs_server_port == _RAY_GCS_SERVER_PORT
        assert config.dashboard_host == _RAY_DASHBOARD_HOST
        assert config.dashboard_port == _RAY_DASHBOARD_PORT
        assert config.object_manager_port == _RAY_OBJECT_MANAGER_PORT
        assert config.node_manager_port == _RAY_NODE_MANAGER_PORT
        assert config.dashboard_agent_grpc_port == _RAY_DASHBOARD_AGENT_GRPC_PORT
        assert config.runtime_env_agent_port == _RAY_RUNTIME_ENV_AGENT_PORT
        assert config.metrics_export_port == _RAY_METRICS_EXPORT_PORT
        assert config.io_slots_per_node == 16

    def test_from_env_with_custom_values(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test from_env with custom values.

        Args:
            monkeypatch: The monkeypatch object.

        """
        monkeypatch.setenv("RAY_GCS_SERVER_PORT", "1234")
        monkeypatch.setenv("RAY_DASHBOARD_HOST", "localhost")
        monkeypatch.setenv("RAY_DASHBOARD_PORT", "5678")
        monkeypatch.setenv("RAY_OBJECT_MANAGER_PORT", "9012")
        monkeypatch.setenv("RAY_NODE_MANAGER_PORT", "3456")
        monkeypatch.setenv("RAY_DASHBOARD_AGENT_GRPC_PORT", "7890")
        monkeypatch.setenv("RAY_RUNTIME_ENV_AGENT_PORT", "1245")
        monkeypatch.setenv("XENNA_RAY_METRICS_PORT", "6789")
        monkeypatch.setenv("COSMOS_CURATOR_RAY_IO_SLOTS_PER_NODE", "9")
        config = RayConfig.from_env()

        assert config.gcs_server_port == 1234
        assert config.dashboard_host == "localhost"
        assert config.dashboard_port == 5678
        assert config.object_manager_port == 9012
        assert config.node_manager_port == 3456
        assert config.dashboard_agent_grpc_port == 7890
        assert config.runtime_env_agent_port == 1245
        assert config.metrics_export_port == 6789
        assert config.io_slots_per_node == 9


class TestGetRayCommand:
    """Test get_ray_command function."""

    @pytest.mark.parametrize(
        ("head_node", "expected_flags", "skip_values"),
        [
            (
                None,  # Head node test case
                [
                    "--head",
                    "--block",
                    "--node-ip-address",
                    "--port",
                    "--object-manager-port",
                    "--node-manager-port",
                    "--runtime-env-agent-port",
                    "--metrics-export-port",
                    "--dashboard-host",
                    "--dashboard-port",
                    "--dashboard-agent-grpc-port",
                    "--disable-usage-stats",
                ],
                [],  # No values to skip for head node
            ),
            (
                "head-node",  # Worker node test case, connect to head-node
                [
                    "--block",
                    "--address",
                    "--node-ip-address",
                    "--object-manager-port",
                    "--node-manager-port",
                    "--runtime-env-agent-port",
                    "--metrics-export-port",
                    "--dashboard-agent-grpc-port",
                    "--disable-usage-stats",
                ],
                ["dashboard_port", "dashboard_host"],  # Skip these values for worker nodes
            ),
        ],
    )
    def test_get_ray_command(
        self, monkeypatch: pytest.MonkeyPatch, head_node: str | None, expected_flags: list[str], skip_values: list[str]
    ) -> None:
        """Test get_ray_command.

        Args:
            monkeypatch: The monkeypatch object.
            head_node: The head node.
            expected_flags: The expected flags.
            skip_values: The values to skip.

        """
        host_name = "test-host"
        monkeypatch.setattr("cosmos_curator.scripts.onto_slurm.hostname", lambda: host_name)
        config = RayConfig()
        command = get_ray_command(config, head_node=head_node)

        # Basic command verification
        assert command[0] == "ray"
        assert command[1] == "start"

        # Verify expected flags are present
        for flag in expected_flags:
            assert flag in command, f"Flag {flag} not found in command"

        # Verify all config values appear in the command
        expected_values = [
            (k, v) for k, v in attrs.asdict(config).items() if k != "system_config" and k not in skip_values
        ]

        for key, value in expected_values:
            if isinstance(value, (int, float)):
                str_value = str(value)
                expected_value_found = False
                for cmd_part in command:
                    if str_value in cmd_part:
                        expected_value_found = True
                        break

                assert expected_value_found, f"Value {str_value} from {key} not found in command"

        # Additional worker-specific checks
        if head_node:
            assert f"{head_node}:{config.gcs_server_port}" in command
            assert host_name in command
        assert json.loads(command[command.index("--resources") + 1]) == {"curator_io": config.io_slots_per_node}


class TestGetRayWorkerCount:
    """Test get_ray_worker_count function."""

    @pytest.mark.parametrize("num_workers", [0, 1, 2, 3])
    def test_get_ray_worker_count(self, num_workers: int, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test get_ray_worker_count function.

        Args:
            num_workers: The number of workers.
            monkeypatch: The monkeypatch object.

        """
        mock_output = """
Status
======
Ray runtime started.
Local node IP: 192.168.1.1

Active:
"""

        for i in range(num_workers):
            mock_output += f" * node_{i} (192.168.1.{i})\n"

        mock_output += """
Pending:
 (none)
"""
        mock_result = subprocess.CompletedProcess(args=["ray", "status"], returncode=0, stdout=mock_output, stderr="")
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: mock_result)
        assert get_ray_worker_count("head-node:6379") == num_workers


@pytest.mark.parametrize("executable", [None, "/usr/bin/nvidia-smi"])
def test_display_nvidia_smi(executable: str | None) -> None:
    """GPU diagnostics are optional on CPU nodes and bounded by a timeout."""
    with patch("shutil.which", return_value=executable), patch("subprocess.run") as run:
        display_nvidia_smi()
    if executable:
        run.assert_called_once_with([executable], check=True, timeout=onto_slurm._SUBPROCESS_TERMINATE_GRACE_SECONDS)
    else:
        run.assert_not_called()


def test_display_nvidia_smi_timeout_warns_and_continues(caplog: pytest.LogCaptureFixture) -> None:
    """A hung nvidia-smi diagnostic does not block launcher startup or shutdown."""
    with (
        patch("shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["/usr/bin/nvidia-smi"], 20)),
    ):
        display_nvidia_smi()
    assert "nvidia-smi timed out" in caplog.text


def test_wait_for_all_nodes_during_gcs_startup() -> None:
    """The status CLI can run before GCS is listening; retry until all nodes join."""
    head = Mock()
    head.poll.return_value = None
    counts = [subprocess.CalledProcessError(1, "ray status"), subprocess.TimeoutExpired("ray status", 10), 1, 2]
    with patch.object(onto_slurm, "get_ray_worker_count", side_effect=counts) as count:
        assert wait_for_workers(head, "head-node:6379", 2, Mock())
        assert count.call_count == len(counts)
        with pytest.raises(TimeoutError, match="2 Ray nodes"):
            wait_for_workers(head, "head-node:6379", 2, Mock(), max_wait_seconds=0)


@pytest.mark.parametrize("node", ["head", "worker"])
@pytest.mark.parametrize(("retry_window", "attempts"), [(0, 1), (600, 5)])
def test_ray_startup_retries(tmp_path: Path, node: str, retry_window: int, attempts: int) -> None:
    """A failed blocking launch is bounded by both elapsed time and the attempt limit."""
    slurm = SlurmEnv(2, "head", node, 0, retry_window, ray_ready_file=tmp_path / "ray-ready")
    ray = Mock(returncode=17)
    ray.poll.return_value = ray.returncode
    with patch.object(onto_slurm, "_process_group", return_value=nullcontext(ray)) as start:
        assert onto_slurm._run_node(slurm, RayConfig(), Mock()) == 17
        assert start.call_count == attempts


@pytest.mark.parametrize("published_during", ["cleanup", "backoff"])
def test_worker_retry_aborts_if_readiness_published_before_relaunch(tmp_path: Path, published_during: str) -> None:
    """Readiness published during process cleanup or retry backoff prevents another worker launch."""
    ready_file = tmp_path / "ray-ready"
    slurm = SlurmEnv(2, "head", "worker", 0, 600, ray_ready_file=ready_file)
    ray = Mock(returncode=17)
    ray.poll.return_value = ray.returncode
    shutdown = Mock()

    @contextmanager
    def process_group(*_args: object) -> Iterator[Mock]:
        try:
            yield ray
        finally:
            if published_during == "cleanup":
                ready_file.touch()

    def check(delay: float = 0) -> None:
        if published_during == "backoff" and delay == onto_slurm._RAY_RETRY_SECONDS:
            ready_file.touch()

    shutdown.check.side_effect = check
    with patch.object(onto_slurm, "_process_group", side_effect=process_group) as start:
        assert onto_slurm._run_node(slurm, RayConfig(), shutdown) == 17
        assert start.call_count == 1
    if published_during == "cleanup":
        assert not any(call.args == (onto_slurm._RAY_RETRY_SECONDS,) for call in shutdown.check.call_args_list)


def test_retried_head_runs_pipeline_only_once() -> None:
    """A failed head can restart during startup, but a failed pipeline cannot."""
    slurm = SlurmEnv(2, "head", "head", 0, 600)
    with (
        patch.object(onto_slurm, "_process_group", return_value=nullcontext(Mock(returncode=1))) as start,
        patch.object(onto_slurm, "wait_for_workers", side_effect=[False, True]),
        patch.object(onto_slurm, "_run_pipeline", return_value=7) as pipeline,
    ):
        assert onto_slurm._run_node(slurm, RayConfig(), Mock()) == 7
        assert start.call_count == 2
        pipeline.assert_called_once()


@pytest.mark.parametrize(("driver_status", "expected"), [(None, 4), (0, 4), (7, 7)])
def test_head_loss_fails_a_running_or_successful_pipeline(driver_status: int | None, expected: int) -> None:
    """A failed head stops the driver but does not mask a driver failure."""
    head = Mock(returncode=4)
    head.poll.return_value = head.returncode
    with patch.object(onto_slurm, "_process_group") as group:
        group.return_value.__enter__.return_value.poll.return_value = driver_status
        assert onto_slurm._run_pipeline(head, "head:6379", Mock()) == expected
        group.return_value.__exit__.assert_called_once()


def test_multiple_tasks_on_head_rejected() -> None:
    """Only one Slurm task may run on the head."""
    with pytest.raises(RuntimeError, match="Multiple slurm tasks"):
        onto_slurm._run_node(SlurmEnv(2, "head", "head", 1, 0), RayConfig(), Mock())


@pytest.mark.parametrize("nodes", [1, 2])
def test_timeout_cleans_up_head_token_and_handlers(tmp_path: Path, nodes: int) -> None:
    """A readiness failure still unwinds the head, auth token, and both signal handlers."""
    token = tmp_path / "token"
    token.touch()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    with (
        patch.object(SlurmEnv, "from_env", return_value=SlurmEnv(nodes, "head", "head", 0, 600)),
        patch.object(onto_slurm, "display_nvidia_smi"),
        patch.object(onto_slurm, "ensure_ray_start_auth", return_value=token) as auth,
        patch.object(onto_slurm, "_process_group") as group,
        patch.object(onto_slurm, "wait_for_workers", side_effect=TimeoutError("not ready")),
        pytest.raises(TimeoutError, match="not ready"),
    ):
        main()
    auth.assert_called_once_with(single_node=nodes == 1)
    assert not token.exists()
    group.return_value.__exit__.assert_called_once()
    assert all(signal.getsignal(sig) == previous for sig, previous in handlers.items())


@pytest.fixture
def launcher_env(tmp_path: Path) -> dict[str, str]:
    """Run the real launcher with a blocking stand-in as the only ray executable on PATH."""
    ray = tmp_path / "ray"
    ray.write_text(
        f"#!{sys.executable}\n"
        r"""
import os, signal, sys, time
from pathlib import Path

signal.alarm(15)
ready = Path(__file__).with_name("ready")
if sys.argv[1] == "status":
    assert sys.argv[2:] == ["--address", "head:6379"]
    while not ready.exists():
        time.sleep(0.01)
    print("Active:\n * node_head\n * node_worker\nPending:")
    sys.exit(0)

assert sys.argv[1] == "start" and "--block" in sys.argv
def stop(*args):
    print("Ray stopped", file=sys.stderr, flush=True)
    sys.exit(1)

signal.signal(signal.SIGTERM, stop)
print("Ray started, drain=" + os.environ["RAY_GRACEFUL_SHUTDOWN_DRAIN_TIMEOUT_S"], file=sys.stderr, flush=True)
ready.write_text(str(os.getpid()))
if "WORKER_EXIT_CODE" in os.environ:
    Path(os.environ["COSMOS_CURATOR_SLURM_RAY_READY_FILE"]).touch()
    sys.exit(int(os.environ["WORKER_EXIT_CODE"]))
signal.pause()
""",
        encoding="utf-8",
    )
    ray.chmod(0o700)
    return {
        "PATH": str(tmp_path),
        "PYTHONPATH": str(Path(onto_slurm.__file__).parents[2]),
        "SLURM_JOB_NUM_NODES": "2",
        "SLURM_NNODES": "1",
        "SLURMD_NODENAME": "head",
        "SLURM_PROCID": "0",
        "HEAD_NODE_ADDR": "head",
        "COSMOS_CURATOR_SLURM_RAY_READY_FILE": str(tmp_path / "ray-ready"),
        "RAY_AUTH_MODE": "disabled",
        "RAY_STOP_RETRIES_AFTER": "600",
    }


@pytest.mark.parametrize(("status", "expected"), [(17, 17), (0, 1)])
def test_worker_exit_after_readiness_fails_without_retry(
    launcher_env: dict[str, str], status: int, expected: int
) -> None:
    """An unexpected worker exit must fail the step even inside the startup retry window."""
    launcher_env.update(SLURMD_NODENAME="worker", WORKER_EXIT_CODE=str(status))
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", onto_slurm.__name__],
        env=launcher_env,
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert result.returncode == expected, result.stderr
    assert result.stderr.count(b"Ray started") == 1


@pytest.mark.parametrize(
    ("exit_statement", "status"),
    [("sys.exit(0)", 0), ("sys.exit(7)", 7), ("signal.raise_signal(signal.SIGKILL)", 137)],
)
def test_driver_output_and_exit_code(launcher_env: dict[str, str], exit_statement: str, status: int) -> None:
    """Large, non-UTF-8 output must not block or alter the driver's exit code."""
    driver = (
        "import os, signal, sys; assert os.environ['RAY_ADDRESS'] == 'head:6379'; "
        "assert os.path.isfile(os.environ['COSMOS_CURATOR_SLURM_RAY_READY_FILE']); "
        "assert 'RAY_GRACEFUL_SHUTDOWN_DRAIN_TIMEOUT_S' not in os.environ; "
        "sys.stdout.buffer.write(b'x' * 1048576 + b'\\xff\\n'); sys.stdout.flush(); "
        f"{exit_statement}"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", onto_slurm.__name__, sys.executable, "-c", driver],
        env=launcher_env,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == status, result.stderr
    assert result.stdout == b"x" * 1048576 + b"\xff\n"
    assert result.stderr.count(b"Ray started, drain=0") == 1
    assert b"Ray stopped" in result.stderr


def _wait_until_ready(ready: Path) -> None:
    deadline = time.monotonic() + 5
    while not ready.exists():
        if time.monotonic() >= deadline:
            pytest.fail("Child did not become ready")
        time.sleep(0.01)


@pytest.mark.parametrize("node", ["head", "worker"])
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_signal_stops_owned_children_without_retry(
    launcher_env: dict[str, str], tmp_path: Path, node: str, sig: signal.Signals
) -> None:
    """Signal an isolated launcher while its Ray node and, on the head, driver are running."""
    launcher_env.update(SLURMD_NODENAME=node, RAY_GRACEFUL_SHUTDOWN_DRAIN_TIMEOUT_S="15")
    command = [sys.executable, "-m", onto_slurm.__name__]
    ready = tmp_path / "ready"
    if node == "head":
        ready = tmp_path / "driver-ready"
        driver = (
            "import pathlib, signal, sys; signal.alarm(10); "
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit('Driver stopped')); "
            f"pathlib.Path({str(ready)!r}).touch(); signal.pause()"
        )
        command.extend([sys.executable, "-c", driver])
    with subprocess.Popen(command, env=launcher_env, stderr=subprocess.PIPE) as launcher:  # noqa: S603
        try:
            _wait_until_ready(ready)
            launcher.send_signal(sig)
            _, stderr = launcher.communicate(timeout=5)
        finally:
            launcher.kill()
    expected = 0 if node == "worker" and sig == signal.SIGTERM else 128 + sig
    assert launcher.returncode == expected, stderr
    assert stderr.count(b"Ray started, drain=15") == 1
    assert b"Ray stopped" in stderr
    if node == "head":
        assert b"Driver stopped" in stderr.splitlines()


def test_teardown_escalates_only_for_owned_processes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stubborn process must be killed and reaped without affecting a co-located run."""
    monkeypatch.setattr(onto_slurm, "_SUBPROCESS_TERMINATE_GRACE_SECONDS", 0.1)
    ready = tmp_path / "ready"
    script = (
        "import pathlib, signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"signal.alarm(10); pathlib.Path({str(ready)!r}).touch(); signal.pause()"
    )
    other_command = [sys.executable, "-c", "import signal; signal.alarm(10); signal.pause()"]
    with onto_slurm._process_group(other_command, {}) as other:
        with onto_slurm._process_group([sys.executable, "-c", script], {}) as stubborn:
            _wait_until_ready(ready)
        assert stubborn.returncode == -signal.SIGKILL
        assert other.poll() is None


def test_teardown_waits_for_surviving_descendant_before_sigkill(tmp_path: Path) -> None:
    """A descendant in the process group gets its SIGTERM grace window after the direct child exits."""
    child_ready = tmp_path / "descendant-ready"
    descendant_done = tmp_path / "descendant-done"
    descendant = "\n".join(
        [
            "import pathlib, signal, sys, time",
            "signal.alarm(10)",
            "def stop(*_):",
            f"    time.sleep(0.1); pathlib.Path({str(descendant_done)!r}).touch(); sys.exit(0)",
            "signal.signal(signal.SIGTERM, stop)",
            f"pathlib.Path({str(child_ready)!r}).touch()",
            "signal.pause()",
        ]
    )
    wrapper = "\n".join(
        [
            "import pathlib, subprocess, sys, time",
            f"subprocess.Popen([sys.executable, '-c', {descendant!r}])",
            f"while not pathlib.Path({str(child_ready)!r}).exists():",
            "    time.sleep(0.01)",
        ]
    )
    with onto_slurm._process_group([sys.executable, "-c", wrapper], {}) as process:
        _wait_until_ready(child_ready)
        process.wait(timeout=5)
    assert descendant_done.exists()
