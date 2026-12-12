# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The staged official RTMDet-m checkpoint loads and detects on a GPU.

The test reads no reference outputs: it guards unpickling the real file under the
``weights_only`` allowlist and running it with CUDA, while ``test_rtmdet.py`` pins the
port's rules without weights. ``model-download`` does not fetch this checkpoint; stage
it where ``open_rtmdet_checkpoint`` looks for it.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from cosmos_curator.models.rtmdet import RTMDetDetector, open_rtmdet_checkpoint, resize_for_rtmdet
from cosmos_curator.models.rtmdet_identity import COCO_CLASSES, RTMDET_INPUT_SIZE, RTMDET_SCORE_THRESHOLD

_FRAME_SHAPE = (360, 640, 3)
_MAX_DETECTIONS_PER_FRAME = 300


def _frames_bgr() -> NDArray[np.uint8]:
    """Return a flat gray frame and a checkerboard, prepared for ``detect``."""
    rows, columns = np.indices(_FRAME_SHAPE[:2])
    board = ((rows // 40 + columns // 40) % 2).astype(bool)[..., None]
    checkerboard = np.where(board, [30, 30, 30], [225, 225, 225]).astype(np.uint8)
    gray = np.full(_FRAME_SHAPE, 128, dtype=np.uint8)
    return np.stack([resize_for_rtmdet(frame) for frame in (gray, checkerboard)])


@pytest.mark.env("default")
def test_staged_checkpoint_detects_on_cuda() -> None:
    """The official checkpoint loads under the allowlist and returns well-formed detections per frame on CUDA."""
    with open_rtmdet_checkpoint() as checkpoint:
        detector = RTMDetDetector(checkpoint, device="cuda")
    frames = _frames_bgr()

    detections = detector.detect(frames, batch_size=len(frames))

    assert len(detections) == len(frames)
    # RTMDET_SCORE_THRESHOLD sits below the scores the trained head gives even a flat frame,
    # so the checks below never run on an empty result.
    assert all(len(frame.scores) > 0 for frame in detections)
    for frame in detections:
        assert len(frame.scores) <= _MAX_DETECTIONS_PER_FRAME
        assert np.all((frame.scores > RTMDET_SCORE_THRESHOLD) & (frame.scores <= 1))
        assert np.all(np.diff(frame.scores) <= 0)
        assert np.all((frame.labels >= 0) & (frame.labels < len(COCO_CLASSES)))
        assert frame.boxes.shape == (len(frame.scores), 4)
        assert np.all((frame.boxes >= 0) & (frame.boxes <= RTMDET_INPUT_SIZE))
