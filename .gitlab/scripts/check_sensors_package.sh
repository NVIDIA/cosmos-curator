#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 path/to/cosmos_curator_sensors-VERSION-py3-none-any.whl" >&2
    exit 2
fi

repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
wheel="$(realpath "$1")"
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
python -m venv "$tmpdir/venv"
"$tmpdir/venv/bin/python" -m pip install "$wheel"
"$tmpdir/venv/bin/python" -m pip check
cd "$tmpdir"
TZ=UTC "$tmpdir/venv/bin/python" -I "$repository/tests/packaging/sensors_wheel_smoke.py" "$wheel"
"$tmpdir/venv/bin/python" -I "$repository/tests/packaging/novatel_edie_smoke.py"
