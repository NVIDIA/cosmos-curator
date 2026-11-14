# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Tests for PaddleOCR staged-weight validation."""

from pathlib import Path

import pytest

from cosmos_curator.models.paddle_ocr import _require_pinned_weights


def _touch(model_dir: Path, *names: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        (model_dir / name).write_bytes(b"x")


@pytest.mark.parametrize("graph", ["inference.json", "inference.pdmodel"])
def test_require_pinned_weights_accepts_either_graph_format(tmp_path: Path, graph: str) -> None:
    """Both the PIR (.json) and legacy (.pdmodel) exports are valid with params present."""
    _touch(tmp_path, graph, "inference.pdiparams")
    _require_pinned_weights(tmp_path)


@pytest.mark.parametrize(
    "files",
    [(), ("inference.pdiparams",), ("inference.json",), ("inference.json", "inference.yml")],
)
def test_require_pinned_weights_rejects_incomplete_dir(tmp_path: Path, files: tuple[str, ...]) -> None:
    """A missing directory, graph, or params file fails fast with a staging hint."""
    _touch(tmp_path / "w", *files)
    with pytest.raises(FileNotFoundError, match="model-download"):
        _require_pinned_weights(tmp_path / "w")
