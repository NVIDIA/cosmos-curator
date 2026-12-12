# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The RTMDet-m checkpoint identity: its label order and torch-free imports."""

import pathlib
import subprocess
import sys

import pytest

from cosmos_curator.models.rtmdet_identity import (
    COCO_CLASSES,
    coco_label_indices,
)

# Configuration code reads the identity module; none of these may load with it.
_DETECTOR_MODULES = ("torch", "torchvision", "cv2", "cosmos_curator.models.rtmdet")


def test_coco_classes_are_80_distinct_labels_with_person_first() -> None:
    """The label table has one distinct name per head output channel, in training order."""
    assert len(COCO_CLASSES) == 80
    assert len(set(COCO_CLASSES)) == 80
    assert COCO_CLASSES[0] == "person"


def test_coco_label_indices_returns_each_names_head_channel_in_order() -> None:
    """Each name maps to its output channel, in the order the names were given."""
    assert coco_label_indices(("dog", "person", "car")) == (16, 0, 2)


def test_coco_label_indices_names_every_label_the_checkpoint_does_not_detect() -> None:
    """Unknown names are refused together, so one error lists every name to fix."""
    with pytest.raises(ValueError, match=r"\['drone', 'forklift'\]"):
        coco_label_indices(("forklift", "person", "drone"))


def test_importing_the_identity_loads_no_detector_dependencies(repo_root: pathlib.Path) -> None:
    """A fresh interpreter can read the identity without loading torch, OpenCV or the detector."""
    code = (
        "import sys, importlib;"
        "importlib.import_module('cosmos_curator.models.rtmdet_identity');"
        f"print(' '.join(m for m in {_DETECTOR_MODULES!r} if m in sys.modules))"
    )
    result = subprocess.run(  # noqa: S603 - fixed args, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=repo_root,
    )
    assert result.returncode == 0, f"importing the identity failed:\n{result.stderr}"
    assert result.stdout.split() == [], f"loaded with the identity: {result.stdout.split()}"
