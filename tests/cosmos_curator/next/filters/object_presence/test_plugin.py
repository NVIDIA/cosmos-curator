# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object-presence preparation, detector lifecycle, and source-level decisions."""

from collections.abc import Sequence
from contextlib import contextmanager
from io import BytesIO
from typing import BinaryIO
from unittest.mock import Mock

import numpy as np
import pytest

from cosmos_curator.models.rtmdet import Detections, resize_for_rtmdet
from cosmos_curator.next.filters.base import FrameSample
from cosmos_curator.next.filters.object_presence.config import ObjectPresenceFilterConfig
from cosmos_curator.next.filters.object_presence.plugin import ObjectPresenceFilter
from cosmos_curator.next.filters.plugins import build_filter


def _config(
    *,
    classes: tuple[str, ...] = ("person",),
    min_score: float = 0.5,
    min_ratio: float | None = 0.5,
) -> ObjectPresenceFilterConfig:
    return ObjectPresenceFilterConfig(
        kind="object_presence",
        name="objects",
        classes=classes,
        sample_fps=2.0,
        min_score=min_score,
        min_ratio=min_ratio,
    )


def _detections(labels: Sequence[int], scores: Sequence[float]) -> Detections:
    return Detections(
        boxes=np.zeros((len(labels), 4), dtype=np.float32),
        scores=np.asarray(scores, dtype=np.float32),
        labels=np.asarray(labels, dtype=np.int64),
    )


def _loaded_filter(
    monkeypatch: pytest.MonkeyPatch,
    detections: Sequence[Detections],
    *,
    classes: tuple[str, ...] = ("person",),
    min_score: float = 0.5,
    min_ratio: float | None = 0.5,
) -> tuple[ObjectPresenceFilter, Mock]:
    detector = Mock()
    detector.detect.return_value = list(detections)

    @contextmanager
    def checkpoint() -> BinaryIO:
        yield BytesIO(b"checkpoint")

    monkeypatch.setattr("cosmos_curator.next.filters.object_presence.plugin.open_rtmdet_checkpoint", checkpoint)
    monkeypatch.setattr(
        "cosmos_curator.next.filters.object_presence.plugin.RTMDetDetector", Mock(return_value=detector)
    )
    plugin = ObjectPresenceFilter(_config(classes=classes, min_score=min_score, min_ratio=min_ratio))
    plugin.load(batch_size=8)
    return plugin, detector


def test_registry_builds_the_object_presence_plugin_for_its_config() -> None:
    """The exhaustive runtime registry maps object-presence config to its plugin."""
    config = _config()
    plugin = build_filter(config)
    assert isinstance(plugin, ObjectPresenceFilter)
    assert plugin.config is config


def test_prepare_uses_the_detector_input_transform() -> None:
    """A sampled RGB frame becomes the same keep-ratio BGR input the model contract defines."""
    rgb = np.arange(40 * 80 * 3, dtype=np.uint8).reshape(40, 80, 3)
    frame = Mock()
    frame.rgb.return_value = rgb
    np.testing.assert_array_equal(ObjectPresenceFilter(_config()).prepare(frame), resize_for_rtmdet(rgb))


def test_evaluate_leaves_unsupported_frame_dtype_for_detector_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a prepared float frame reaches the detector unchanged, so the detector's dtype check decides."""
    plugin, detector = _loaded_filter(monkeypatch, [_detections([], [])])
    frame = Mock()
    frame.rgb.return_value = np.ones((480, 854, 3), dtype=np.float32)
    prepared = plugin.prepare(frame)

    plugin.evaluate(
        [prepared],
        FrameSample(pts_ns=np.array([0], dtype=np.int64), weights=np.array([1], dtype=np.int64)),
    )

    assert detector.detect.call_args.args[0].dtype == np.float32


def test_preflight_propagates_a_missing_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Driver preflight reports the verified checkpoint API's staging failure before actors start."""
    monkeypatch.setattr(
        "cosmos_curator.next.filters.object_presence.plugin.open_rtmdet_checkpoint",
        Mock(side_effect=FileNotFoundError("RTMDet checkpoint not staged")),
    )
    with pytest.raises(FileNotFoundError, match="RTMDet checkpoint not staged"):
        ObjectPresenceFilter(_config()).preflight()


def test_class_selection_ignores_other_coco_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    """A car filter counts cars and ignores higher-scoring people."""
    plugin, _ = _loaded_filter(
        monkeypatch,
        [_detections([0, 2], [0.9, 0.8]), _detections([0], [0.95])],
        classes=("car",),
    )
    result = plugin.evaluate(
        np.zeros((2, 320, 640, 3), dtype=np.uint8),
        FrameSample(
            pts_ns=np.array([0, 500_000_000], dtype=np.int64),
            weights=np.array([1, 1], dtype=np.int64),
        ),
    )
    assert (result.score, result.passed) == (0.5, True)


def test_repeated_sampled_frame_is_weighted_in_the_presence_share(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each distinct frame's presence contributes once per nearest-grid selection."""
    plugin, detector = _loaded_filter(
        monkeypatch,
        [_detections([0], [0.9]), _detections([], [])],
    )
    frames = np.zeros((2, 320, 640, 3), dtype=np.uint8)
    result = plugin.evaluate(
        frames,
        FrameSample(
            pts_ns=np.array([0, 500_000_000], dtype=np.int64),
            weights=np.array([2, 1], dtype=np.int64),
        ),
    )
    assert result.score == pytest.approx(2 / 3)
    detector.detect.assert_called_once_with(frames, batch_size=8)


def test_ratio_boundary_passes_on_equality(monkeypatch: pytest.MonkeyPatch) -> None:
    """A presence share equal to ``min_ratio`` passes."""
    plugin, _ = _loaded_filter(
        monkeypatch,
        [_detections([0], [0.9]), _detections([], [])],
        min_ratio=0.5,
    )
    result = plugin.evaluate(
        np.zeros((2, 320, 640, 3), dtype=np.uint8),
        FrameSample(
            pts_ns=np.array([0, 500_000_000], dtype=np.int64),
            weights=np.array([1, 1], dtype=np.int64),
        ),
    )
    assert (result.score, result.passed) == (0.5, True)


def test_score_only_mode_leaves_the_decision_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting ``min_ratio`` records the presence share without deciding."""
    plugin, _ = _loaded_filter(monkeypatch, [_detections([0], [0.9])], min_ratio=None)
    result = plugin.evaluate(
        np.zeros((1, 320, 640, 3), dtype=np.uint8),
        FrameSample(pts_ns=np.array([0], dtype=np.int64), weights=np.array([1], dtype=np.int64)),
    )
    assert (result.score, result.passed) == (1.0, None)
