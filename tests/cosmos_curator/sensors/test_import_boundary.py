# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keep the composable sensor package independent of other Curator packages."""

import ast
import subprocess
import sys
import textwrap
from importlib.util import resolve_name
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[3]
_SENSORS = _ROOT / "cosmos_curator/sensors"
_PREFIX = "cosmos_curator.sensors"


def test_no_external_curator_imports() -> None:
    """Sensor modules may import only this sensor package within Curator."""
    violations = []
    for path in sorted(_SENSORS.rglob("*.py")):
        package = ".".join(path.relative_to(_ROOT).parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [resolve_name("." * node.level + (node.module or ""), package)]
            else:
                continue
            violations.extend(
                f"{path.relative_to(_ROOT)}:{node.lineno}: {module}"
                for module in modules
                if (module == "cosmos_curator" or module.startswith("cosmos_curator."))
                and not (module == _PREFIX or module.startswith(_PREFIX + "."))
            )
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize("package", ["cosmos_curator.sensors", "cosmos_curator.core.sensors"])
def test_imports_with_other_curator_packages_blocked(package: str) -> None:
    """Import each library independently while rejecting imports of the other library and workflows."""
    script = textwrap.dedent(
        """
        import importlib
        import importlib.abc
        import sys
        from pathlib import Path

        package = sys.argv[1]

        class Boundary(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith('cosmos_curator.') and not (
                    fullname == package or fullname.startswith(package + '.') or package.startswith(fullname + '.')
                ):
                    raise ImportError('Blocked external Curator import: ' + fullname)

        sys.meta_path.insert(0, Boundary())
        for source in sorted(Path(package.replace('.', '/')).rglob('*.py')):
            if source.name != '__init__.py':
                importlib.import_module('.'.join(source.with_suffix('').parts))
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and import-check script.
        [sys.executable, "-c", script, package], cwd=_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_generic_sensor_has_no_concrete_decoder_or_container_imports() -> None:
    """Sensor composes protocols without choosing a container format or decoder."""
    imports = [
        node.module
        for node in ast.walk(ast.parse((_SENSORS / "sensor.py").read_text()))
        if isinstance(node, ast.ImportFrom)
    ]
    assert not any(module and module.startswith((_PREFIX + ".containers", _PREFIX + ".decoders")) for module in imports)


def test_uncalibrated_sensor_imports_without_ncore() -> None:
    """Sensor types can be imported and inspected without geometry dependencies."""
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys
        from typing import get_type_hints

        class Boundary(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'ncore', 'torch', 'ray', 'lance'}:
                    raise ImportError('Blocked runtime dependency: ' + fullname)

        sys.meta_path.insert(0, Boundary())
        from cosmos_curator.sensors.data.camera import CameraData
        from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
        from cosmos_curator.sensors.data.gps import GpsData
        from cosmos_curator.sensors.data.imu import ImuData
        from cosmos_curator.sensors.sensor import Sensor

        for sensor_type in (CameraData, EgoTrajectory, GpsData, ImuData, Sensor.__init__):
            assert "extrinsics" in get_type_hints(sensor_type)
        """
    )
    result = subprocess.run(  # noqa: S603 -- fixed interpreter and import-check script.
        [sys.executable, "-c", script], cwd=_ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_clock_primitives_have_no_measurement_batch_imports() -> None:
    """Clock arithmetic stays independent of sensor-specific batch adapters."""
    imports = [
        node.module
        for node in ast.walk(ast.parse((_SENSORS / "clocks.py").read_text()))
        if isinstance(node, ast.ImportFrom)
    ]
    assert not any(module and module.startswith(_PREFIX + ".data") for module in imports)
