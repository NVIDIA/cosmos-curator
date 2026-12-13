#!/usr/bin/env python3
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
"""Supervise one Slurm task's Ray node and, on the head, its pipeline.

The Ray CLI exposes configuration not available through ``ray.init()``.
Keep it in the foreground with ``--block`` so teardown can target this
launch's process group, even when multiple jobs share a node.
"""

import contextlib
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Self

import attrs

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.infra.ray_auth import ensure_ray_start_auth
from cosmos_curator.core.utils.misc.json_logging import configure_stdlib_logging

logger = logging.getLogger(__name__)

# Default values for Ray configuration
_RAY_GCS_SERVER_PORT = 6379
_RAY_DASHBOARD_HOST = "0.0.0.0"  # noqa: S104
_RAY_DASHBOARD_PORT = 8265
_RAY_OBJECT_MANAGER_PORT = 8076
_RAY_NODE_MANAGER_PORT = 8077
_RAY_DASHBOARD_AGENT_GRPC_PORT = 52366
_RAY_RUNTIME_ENV_AGENT_PORT = 20267
_RAY_METRICS_EXPORT_PORT = 9002
_RAY_OBJECT_SPILL_PATH = Path(tempfile.gettempdir()) / "ray_spill"
_RAY_OBJECT_SPILL_BUFFER_SIZE = 1_000_000
_RAY_LOCAL_FS_CAPACITY_THRESHOLD = 0.90

_RAY_START_ATTEMPTS = 5
_RAY_RETRY_SECONDS = 2
_POLL_SECONDS = 0.2
_SUBPROCESS_TERMINATE_GRACE_SECONDS = 20.0
_SIGNAL_EXIT_CODE_BASE = 128


@attrs.define
class _Shutdown:
    """Record signals without taking locks or unwinding in the middle of Popen."""

    exit_zero_on_sigterm: bool = False
    _signum: int = 0

    def request(self, signum: int, _frame: object) -> None:
        if not self._signum:
            self._signum = signum

    def check(self, delay: float = 0) -> None:
        if delay and not self._signum:
            time.sleep(delay)
        if self._signum:
            status = (
                0
                if self.exit_zero_on_sigterm and self._signum == signal.SIGTERM
                else _SIGNAL_EXIT_CODE_BASE + self._signum
            )
            raise SystemExit(status)


@attrs.define
class SlurmEnv:
    """Environment variables and configuration for SLURM cluster execution."""

    num_nodes: int
    head_node: str
    nodename: str
    procid: int
    stop_retries_after: int
    ray_ready_file: Path | None = None

    def is_head_node(self) -> bool:
        """Check if the current node is the head node."""
        return self.nodename == self.head_node

    @classmethod
    def from_env(cls) -> Self:
        """Read the allocation size, not just the size of this srun step."""
        nodes_var = "SLURM_JOB_NUM_NODES" if os.getenv("SLURM_JOB_NUM_NODES") else "SLURM_NNODES"
        for var in (nodes_var, "HEAD_NODE_ADDR", "SLURMD_NODENAME", "RAY_STOP_RETRIES_AFTER", "SLURM_PROCID"):
            if var not in os.environ:
                error_message = f"Error: environment variable {var} is not set."
                raise ValueError(error_message)

        ray_ready_file = os.getenv("COSMOS_CURATOR_SLURM_RAY_READY_FILE")
        return cls(
            num_nodes=int(os.environ[nodes_var]),
            head_node=os.environ["HEAD_NODE_ADDR"],
            nodename=os.environ["SLURMD_NODENAME"],
            procid=int(os.environ["SLURM_PROCID"]),
            stop_retries_after=int(os.environ["RAY_STOP_RETRIES_AFTER"]),
            ray_ready_file=Path(ray_ready_file) if ray_ready_file else None,
        )


@attrs.define
class RayObjectSpillingParams:
    """Parameters for Ray object spilling."""

    directory_path: Path = attrs.field(default=_RAY_OBJECT_SPILL_PATH)
    buffer_size: int = attrs.field(default=_RAY_OBJECT_SPILL_BUFFER_SIZE)


# Add a custom JSON encoder for Path objects
class PathJSONEncoder(json.JSONEncoder):
    """JSON Encoder that properly serializes Path objects to strings."""

    def default(self, obj: object) -> object:
        """Convert Path objects to strings during JSON serialization.

        Args:
            obj: Object to serialize

        Returns:
            JSON serializable representation of the object

        """
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


@attrs.define
class RayObjectSpillingConfig:
    """Configuration for Ray object spilling."""

    type: str = "filesystem"
    params: RayObjectSpillingParams = attrs.field(default=RayObjectSpillingParams())

    def to_json(self) -> str:
        """Convert the configuration to a JSON string."""
        return json.dumps(attrs.asdict(self), indent=None, cls=PathJSONEncoder)


@attrs.define
class RaySystemConfig:
    """Configuration for Ray system."""

    local_fs_capacity_threshold: float = _RAY_LOCAL_FS_CAPACITY_THRESHOLD
    object_spilling_config: RayObjectSpillingConfig = attrs.field(default=RayObjectSpillingConfig())

    def to_json(self) -> str:
        """Convert the configuration to a JSON string."""
        d = {
            "local_fs_capacity_threshold": self.local_fs_capacity_threshold,
            "object_spilling_config": self.object_spilling_config.to_json(),
        }
        return json.dumps(d, indent=None, cls=PathJSONEncoder)


@attrs.define
class RayConfig:
    """Configuration for Ray."""

    gcs_server_port: int = _RAY_GCS_SERVER_PORT
    object_manager_port: int = _RAY_OBJECT_MANAGER_PORT
    node_manager_port: int = _RAY_NODE_MANAGER_PORT
    runtime_env_agent_port: int = _RAY_RUNTIME_ENV_AGENT_PORT
    metrics_export_port: int = _RAY_METRICS_EXPORT_PORT
    dashboard_host: str = _RAY_DASHBOARD_HOST
    dashboard_port: int = _RAY_DASHBOARD_PORT
    dashboard_agent_grpc_port: int = _RAY_DASHBOARD_AGENT_GRPC_PORT
    io_slots_per_node: int = attrs.field(
        default=environment.DEFAULT_CURATOR_IO_SLOTS_PER_NODE,
        validator=attrs.validators.ge(1),
    )
    system_config: RaySystemConfig = attrs.field(default=RaySystemConfig())

    @classmethod
    def from_env(cls) -> Self:
        """Create a Ray configuration from environment variables."""
        return cls(
            gcs_server_port=int(os.environ.get("RAY_GCS_SERVER_PORT", str(_RAY_GCS_SERVER_PORT))),
            dashboard_host=os.environ.get("RAY_DASHBOARD_HOST", _RAY_DASHBOARD_HOST),
            dashboard_port=int(os.environ.get("RAY_DASHBOARD_PORT", str(_RAY_DASHBOARD_PORT))),
            object_manager_port=int(os.environ.get("RAY_OBJECT_MANAGER_PORT", str(_RAY_OBJECT_MANAGER_PORT))),
            node_manager_port=int(os.environ.get("RAY_NODE_MANAGER_PORT", str(_RAY_NODE_MANAGER_PORT))),
            dashboard_agent_grpc_port=int(
                os.environ.get("RAY_DASHBOARD_AGENT_GRPC_PORT", str(_RAY_DASHBOARD_AGENT_GRPC_PORT))
            ),
            runtime_env_agent_port=int(os.environ.get("RAY_RUNTIME_ENV_AGENT_PORT", str(_RAY_RUNTIME_ENV_AGENT_PORT))),
            metrics_export_port=int(os.environ.get("XENNA_RAY_METRICS_PORT", str(_RAY_METRICS_EXPORT_PORT))),
            io_slots_per_node=int(
                os.environ.get(
                    environment.CURATOR_IO_SLOTS_PER_NODE_ENV_VAR,
                    str(environment.DEFAULT_CURATOR_IO_SLOTS_PER_NODE),
                )
            ),
        )


def hostname() -> str:
    """Get the name of the current host system."""
    return socket.gethostname()


def get_ray_command(config: RayConfig, head_node: str | None = None) -> list[str]:
    """Get the command to start Ray.

    Args:
        config (RayConfig): The Ray configuration.
        head_node (str | None): The address of the head node. If None, then
            start the head node, otherwise, start a worker node and connect
            to the specified head node.

    Returns:
        list[str]: The command to start Ray.

    """
    if head_node is None:
        system_config_str = config.system_config.to_json()
        return [
            "ray",
            "start",
            "--head",
            "--block",
            "--node-ip-address",
            hostname(),
            "--port",
            str(config.gcs_server_port),
            "--object-manager-port",
            str(config.object_manager_port),
            "--node-manager-port",
            str(config.node_manager_port),
            "--system-config",
            system_config_str,
            "--runtime-env-agent-port",
            f"{config.runtime_env_agent_port}",
            "--metrics-export-port",
            str(config.metrics_export_port),
            "--dashboard-host",
            str(config.dashboard_host),
            "--dashboard-port",
            str(config.dashboard_port),
            "--dashboard-agent-grpc-port",
            str(config.dashboard_agent_grpc_port),
            "--disable-usage-stats",
            "--resources",
            json.dumps({environment.CURATOR_IO_RESOURCE_NAME: config.io_slots_per_node}),
        ]

    return [
        "ray",
        "start",
        "--block",
        "--address",
        f"{head_node}:{config.gcs_server_port}",
        "--node-ip-address",
        hostname(),
        "--object-manager-port",
        str(config.object_manager_port),
        "--node-manager-port",
        str(config.node_manager_port),
        "--runtime-env-agent-port",
        str(config.runtime_env_agent_port),
        "--metrics-export-port",
        str(config.metrics_export_port),
        "--dashboard-agent-grpc-port",
        str(config.dashboard_agent_grpc_port),
        "--disable-usage-stats",
        "--resources",
        json.dumps({environment.CURATOR_IO_RESOURCE_NAME: config.io_slots_per_node}),
    ]


def _wait_for_process_group(process: subprocess.Popen[bytes], deadline: float) -> bool:
    """Reap ``process`` and wait until no process remains in its group, or ``deadline`` passes."""
    try:
        process.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return False

    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(_POLL_SECONDS, remaining))


@contextlib.contextmanager
def _process_group(command: list[str], env: dict[str, str]) -> Iterator[subprocess.Popen[bytes]]:
    """Inherit Slurm's output descriptors and stop only processes started by this launch."""
    logger.info("Starting %s", " ".join(command))
    process = subprocess.Popen(command, env=env, start_new_session=True)  # noqa: S603
    try:
        yield process
    finally:
        # start_new_session makes the PID the group ID. A wrapper can exit first,
        # leaving descendants behind even after wait() succeeds.
        try:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            if not _wait_for_process_group(process, time.monotonic() + _SUBPROCESS_TERMINATE_GRACE_SECONDS):
                logger.warning("Process group %s did not stop after SIGTERM; sending SIGKILL", process.pid)
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("Failed to stop process group %s: %s", process.pid, exc)


def get_ray_worker_count(address: str) -> int:
    """Count active nodes on this job's head, including the head itself."""
    command = ["ray", "status", "--address", address]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=10)  # noqa: S603

    count_nodes = False
    worker_count = 0

    for line in result.stdout.splitlines():
        if "Active:" in line:
            count_nodes = True
        elif "Pending:" in line:
            break
        elif count_nodes and "node_" in line:
            worker_count += 1

    return worker_count


def display_nvidia_smi() -> None:
    """Display the NVIDIA SMI output for the current host directly to stdout."""
    logger.info("NVIDIA SMI for %s", hostname())
    if nvidia_smi := shutil.which("nvidia-smi"):
        try:
            subprocess.run([nvidia_smi], check=True, timeout=_SUBPROCESS_TERMINATE_GRACE_SECONDS)  # noqa: S603
        except subprocess.TimeoutExpired:
            logger.warning("nvidia-smi timed out after %ss, skipping", _SUBPROCESS_TERMINATE_GRACE_SECONDS)
    else:
        logger.warning("nvidia-smi not found, skipping")


def wait_for_workers(
    head: subprocess.Popen[bytes], address: str, num_nodes: int, shutdown: _Shutdown, max_wait_seconds: int = 600
) -> bool:
    """Wait for the full allocation to join, returning False if the head exits during startup."""
    deadline = time.monotonic() + max_wait_seconds
    while head.poll() is None:
        shutdown.check()
        if time.monotonic() >= deadline:
            msg = f"Timed out waiting for {num_nodes} Ray nodes at {address}"
            raise TimeoutError(msg)
        try:
            count = get_ray_worker_count(address)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            # With --block the first status request can precede GCS startup.
            logger.info("Ray status not available yet: %s", exc)
        else:
            logger.info("Ray nodes ready: %s/%s", count, num_nodes)
            if count >= num_nodes:
                return head.poll() is None
        shutdown.check(_RAY_RETRY_SECONDS)
    return False


def _run_pipeline(head: subprocess.Popen[bytes], address: str, shutdown: _Shutdown) -> int:
    shutdown.check()
    with _process_group(sys.argv[1:], {**os.environ, "RAY_ADDRESS": address}) as driver:
        while True:
            status = driver.poll()
            if status:
                logger.error("Pipeline exited with status %s", status)
                return status
            if head.poll() is not None:
                logger.error("Ray head exited during the pipeline with status %s", head.returncode)
                return head.returncode or 1
            if status == 0:
                logger.info("Pipeline finished; stopping Ray")
                return status
            shutdown.check(_POLL_SECONDS)


def _run_node(slurm_env: SlurmEnv, config: RayConfig, shutdown: _Shutdown) -> int:
    is_head = slurm_env.is_head_node()
    if is_head and slurm_env.procid != 0:
        msg = "Multiple slurm tasks per node detected. This is not supported."
        raise RuntimeError(msg)

    address = f"{slurm_env.head_node}:{config.gcs_server_port}"
    command = get_ray_command(config, None if is_head else slurm_env.head_node)
    # Batch jobs have no Serve requests to drain, and the GCS may already be gone.
    ray_env = {"RAY_GRACEFUL_SHUTDOWN_DRAIN_TIMEOUT_S": "0", **os.environ}
    ready_file = slurm_env.ray_ready_file if slurm_env.num_nodes > 1 else None
    retry_deadline = time.monotonic() + slurm_env.stop_retries_after
    attempt = 1
    while True:
        shutdown.check()
        with _process_group(command, ray_env) as ray:
            if is_head:
                if wait_for_workers(ray, address, slurm_env.num_nodes, shutdown):
                    # Close the worker retry window before the driver can run.
                    if ready_file is not None:
                        ready_file.touch()
                    return _run_pipeline(ray, address, shutdown)
            else:
                while ray.poll() is None:
                    shutdown.check(_POLL_SECONDS)

        shutdown.check()
        logger.error("Ray exited unexpectedly with status %s (attempt %s)", ray.returncode, attempt)
        # Older batch scripts provide no marker, so a worker cannot safely assume it is still starting.
        if not is_head and (ready_file is None or ready_file.exists()):
            return ray.returncode or 1
        if attempt >= _RAY_START_ATTEMPTS or time.monotonic() + _RAY_RETRY_SECONDS >= retry_deadline:
            return ray.returncode or 1
        attempt += 1
        shutdown.check(_RAY_RETRY_SECONDS)
        if not is_head and ready_file is not None and ready_file.exists():
            return ray.returncode or 1


def main() -> int:
    """Run the local Ray node and return a shell-compatible exit status."""
    host = hostname()
    configure_stdlib_logging(text_format=f"%(asctime)s - {host} - %(levelname)s - %(message)s")
    slurm_env = SlurmEnv.from_env()
    logger.info("slurm_env: %s", slurm_env)

    with contextlib.ExitStack() as cleanup:
        # Workers exit 0 on planned SIGTERM so srun --kill-on-bad-exit=1 does not abort sibling workers.
        shutdown = _Shutdown(exit_zero_on_sigterm=not slurm_env.is_head_node())
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, shutdown.request)
            cleanup.callback(signal.signal, sig, previous or signal.SIG_DFL)
        display_nvidia_smi()
        generated_token_path = ensure_ray_start_auth(single_node=slurm_env.num_nodes == 1)
        if generated_token_path is not None:
            cleanup.callback(generated_token_path.unlink, missing_ok=True)
        status = _run_node(slurm_env, RayConfig.from_env(), shutdown)
        return _SIGNAL_EXIT_CODE_BASE - status if status < 0 else status


if __name__ == "__main__":
    sys.exit(main())
