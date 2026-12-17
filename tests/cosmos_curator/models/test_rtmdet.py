# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RTMDet-m without its weights: input preparation, checkpoint open and loading, post-processing, and detection counts.

The head-output tests build per-level logits and box distances directly, so each one
pins a single post-processing rule against hand-computed boxes. A level-0 prior at
``(row, col)`` sits at pixel ``(col * 8, row * 8)``; a logit of -100 never passes the
score threshold. The loader tests save a randomly initialized RTMDet-m state, so no
weights are checked in.
"""

import fractions
import hashlib
import math
import pathlib
import pickle
import re
from unittest import mock

import numpy as np
import pytest
import torch

from cosmos_curator.core.utils import environment
from cosmos_curator.core.utils.model.model_checksums import ChecksumVerificationError
from cosmos_curator.models import rtmdet
from cosmos_curator.models.rtmdet import resize_for_rtmdet, rtmdet_input_size
from cosmos_curator.models.rtmdet_identity import COCO_CLASSES, RTMDET_CHECKPOINT_FILE

_LEVEL_SIZES = (80, 40, 20)
_SILENT_LOGIT = -100.0
_FRAME_SHAPE = (360, 640, 3)

HeadOutputs = tuple[list[torch.Tensor], list[torch.Tensor]]


def _logit(score: float) -> float:
    return math.log(score / (1.0 - score))


def _place(
    head: HeadOutputs,
    *,
    level: int,
    row: int,
    col: int,
    label: int,
    score: float,
    distances: tuple[float, float, float, float],
) -> None:
    """Make one prior of image 0 score ``score`` for ``label`` with these left/top/right/bottom distances."""
    cls_scores, bbox_preds = head
    cls_scores[level][0, label, row, col] = _logit(score)
    bbox_preds[level][0, :, row, col] = torch.tensor(distances)


def _save(path: pathlib.Path, contents: dict[str, object]) -> pathlib.Path:
    torch.save(contents, path)
    return path


@pytest.fixture
def silent_head() -> HeadOutputs:
    """Return head outputs for one 640x640 image in which no prior scores above the threshold."""
    cls_scores = [torch.full((1, 80, size, size), _SILENT_LOGIT) for size in _LEVEL_SIZES]
    bbox_preds = [torch.ones((1, 4, size, size)) for size in _LEVEL_SIZES]
    return cls_scores, bbox_preds


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ((1920, 1080), (640, 360)),
        ((1080, 1920), (360, 640)),
        ((1280, 720), (640, 360)),
        ((640, 480), (640, 480)),
        ((320, 240), (640, 480)),
        ((854, 480), (640, 360)),
    ],
)
def test_rtmdet_input_size_fits_the_long_side_to_640(source: tuple[int, int], expected: tuple[int, int]) -> None:
    """The long side becomes 640, up or down, and the short side keeps the aspect ratio, rounded.

    854x480 pins the rounding: its short side scales to 359.7, which truncation would make 359.
    """
    assert rtmdet_input_size(*source) == expected


@pytest.mark.parametrize(("source", "expected"), [((1281, 1), (640, 1)), ((1, 1281), (1, 640))])
def test_rtmdet_input_size_never_rounds_a_side_to_zero(source: tuple[int, int], expected: tuple[int, int]) -> None:
    """A side the keep-ratio scale would round to zero stays one pixel.

    1281 is the shortest long side for which a one-pixel side would: it scales to 0.4996.
    """
    assert rtmdet_input_size(*source) == expected


def test_resize_for_rtmdet_returns_a_bgr_uint8_frame_at_the_input_size() -> None:
    """An RGB frame comes back resized to its keep-ratio size, as uint8, with channels in BGR order."""
    frame_rgb = np.empty((480, 854, 3), dtype=np.uint8)
    frame_rgb[...] = (10, 20, 30)

    resized = resize_for_rtmdet(frame_rgb)

    assert resized.shape == _FRAME_SHAPE
    assert resized.dtype == np.uint8
    assert resized[0, 0].tolist() == [30, 20, 10]


def test_resize_for_rtmdet_interpolates_bilinearly() -> None:
    """Doubling a step from 0 to 255 blends it over two columns, at the bilinear weights.

    Output columns 319 and 320 sample the source a quarter and three quarters of the way
    from its last 0 column to its first 255 column: 63.75 and 191.25, rounded.
    """
    # A 2x scale gives weights OpenCV's fixed-point resize holds exactly, so no OpenCV
    # build rounds these values differently.
    frame_rgb = np.zeros((180, 320, 3), dtype=np.uint8)
    frame_rgb[:, 160:] = 255

    resized = resize_for_rtmdet(frame_rgb)

    edge = np.array([0, 0, 0, 64, 191, 255, 255, 255], dtype=np.uint8)
    np.testing.assert_array_equal(resized[:, 316:324], np.broadcast_to(edge[:, np.newaxis], (360, 8, 3)))


def test_detect_passes_normalized_padding_to_the_network(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, silent_head: HeadOutputs
) -> None:
    """Pad the short side with 114 before normalizing each BGR channel."""
    network = mock.Mock(return_value=silent_head)
    network.to.return_value = network
    network.eval.return_value = network
    monkeypatch.setattr(rtmdet, "RTMDetM", mock.Mock(return_value=network))
    detector = rtmdet.RTMDetDetector(_save(tmp_path / "loadable.pth", {"state_dict": {}}), device="cpu")

    detector.detect(np.zeros((1, *_FRAME_SHAPE), dtype=np.uint8), batch_size=1)

    (images,) = network.call_args.args
    height, width, channels = _FRAME_SHAPE
    pad = images[:, :, height:, :]
    expected = (114 - detector._mean) / detector._std
    torch.testing.assert_close(pad, expected.expand(1, channels, width - height, width))


def test_load_checkpoint_leaves_a_caller_owned_handle_open(tmp_path: pathlib.Path) -> None:
    """Loading from an open file does not take ownership of the caller's handle."""
    path = _save(tmp_path / "loadable.pth", {"state_dict": {}})

    with mock.patch.object(torch, "load", wraps=torch.load) as torch_load, path.open("rb") as checkpoint:
        rtmdet._load_checkpoint(checkpoint)

        assert torch_load.call_args.args[0] is checkpoint
        assert not checkpoint.closed


def test_checkpoint_load_preserves_a_pre_registered_safe_global(tmp_path: pathlib.Path) -> None:
    """Preserve safe globals that another caller registered before the load."""
    path = _save(tmp_path / "loadable.pth", {"state_dict": {}})
    original = torch.serialization.get_safe_globals()
    entry = rtmdet._CHECKPOINT_GLOBALS[0]
    torch.serialization.add_safe_globals([entry])
    try:
        rtmdet._load_checkpoint(path)

        assert entry in torch.serialization.get_safe_globals()
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(original)


@pytest.fixture(scope="module")
def _module_random_state() -> dict[str, torch.Tensor]:
    """Build one randomly initialized RTMDet-m state in mmengine's layout for the module."""
    state = dict(rtmdet.RTMDetM(num_classes=len(COCO_CLASSES)).state_dict())
    state["data_preprocessor.mean"] = torch.zeros(3, 1, 1)
    state["data_preprocessor.std"] = torch.ones(3, 1, 1)
    return state


@pytest.fixture
def random_state(_module_random_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a per-test shallow copy of the module's randomly initialized RTMDet-m state."""
    return dict(_module_random_state)


@pytest.fixture(scope="module")
def random_detector(
    tmp_path_factory: pytest.TempPathFactory,
    _module_random_state: dict[str, torch.Tensor],
) -> rtmdet.RTMDetDetector:
    """Return a CPU detector loaded through the real loader from ``_module_random_state``."""
    checkpoint = tmp_path_factory.mktemp("rtmdet") / "random.pth"
    return rtmdet.RTMDetDetector(_save(checkpoint, {"state_dict": _module_random_state}), device="cpu")


def test_detector_loads_a_full_checkpoint_and_detects_every_frame(random_detector: rtmdet.RTMDetDetector) -> None:
    """A full RTMDet-m state plus the preprocessor buffers loads strictly, and detect returns one result per frame.

    Three frames in batches of two run one full and one partial forward pass through the network.
    """
    detections = random_detector.detect(np.zeros((3, 32, 640, 3), dtype=np.uint8), batch_size=2)

    assert len(detections) == 3


def test_detector_refuses_a_checkpoint_missing_a_weight(
    tmp_path: pathlib.Path, random_state: dict[str, torch.Tensor]
) -> None:
    """A checkpoint without one of the model's weights is refused rather than leaving it randomly initialized."""
    del random_state["bbox_head.rtm_cls.0.bias"]
    path = _save(tmp_path / "missing.pth", {"state_dict": random_state})

    with pytest.raises(RuntimeError, match=r"Missing key\(s\).*bbox_head\.rtm_cls\.0\.bias"):
        rtmdet.RTMDetDetector(path, device="cpu")


def test_detector_refuses_a_checkpoint_holding_an_unlisted_global(
    tmp_path: pathlib.Path, random_state: dict[str, torch.Tensor]
) -> None:
    """An otherwise loadable checkpoint holding a global outside the allowlist fails to unpickle."""
    path = _save(tmp_path / "unlisted.pth", {"state_dict": random_state, "meta": fractions.Fraction(1, 3)})

    with pytest.raises(pickle.UnpicklingError, match=r"fractions\.Fraction"):
        rtmdet.RTMDetDetector(path, device="cpu")


@pytest.mark.parametrize(
    ("frames", "batch_size", "match"),
    [
        (np.zeros((1, 32, 640, 3), dtype=np.uint8), 0, "batch_size must be at least 1, got 0"),
        (np.zeros((1, 32, 640, 3), dtype=np.float32), 1, "frames must be uint8, got float32"),
        (np.zeros((32, 640, 3), dtype=np.uint8), 1, r"\(n, height, width, 3\) BGR, got shape \(32, 640, 3\)"),
        (np.zeros((1, 32, 640, 4), dtype=np.uint8), 1, r"\(n, height, width, 3\) BGR, got shape \(1, 32, 640, 4\)"),
        (np.zeros((1, 32, 320, 3), dtype=np.uint8), 1, "with a long side of 640, got 320x32"),
    ],
    ids=["batch-size", "dtype", "unbatched", "channels", "long-side"],
)
def test_detect_refuses_input_it_would_misread(
    random_detector: rtmdet.RTMDetDetector, frames: np.ndarray, batch_size: int, match: str
) -> None:
    """Each malformed input is refused with an error naming what is wrong with it."""
    with pytest.raises(ValueError, match=match):
        random_detector.detect(frames, batch_size=batch_size)


@pytest.fixture
def staged_path(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> pathlib.Path:
    """Point the model weight root at an empty folder and return where the checkpoint belongs in it."""
    monkeypatch.setattr(environment, "CONTAINER_PATHS_MODEL_WEIGHT_CACHE_DIR", tmp_path)
    return tmp_path / "rtmdet_m_coco" / RTMDET_CHECKPOINT_FILE


def test_open_checkpoint_names_where_to_copy_the_checkpoint_when_none_is_staged(staged_path: pathlib.Path) -> None:
    """Without a staged file the open fails with the path the official checkpoint is copied to."""
    with (
        pytest.raises(FileNotFoundError, match=f"not staged at {re.escape(str(staged_path))}"),
        rtmdet.open_rtmdet_checkpoint(),
    ):
        pass


def test_open_checkpoint_does_not_report_a_staged_directory_as_missing(staged_path: pathlib.Path) -> None:
    """A directory where the checkpoint belongs fails with the open's own error, not the not-staged one."""
    staged_path.mkdir(parents=True)

    with (
        pytest.raises(IsADirectoryError) as excinfo,
        rtmdet.open_rtmdet_checkpoint(),
    ):
        pass

    assert excinfo.value.filename == str(staged_path)


def test_open_checkpoint_refuses_a_staged_file_that_is_not_the_pinned_checkpoint(staged_path: pathlib.Path) -> None:
    """A staged file with any other content is refused, with the sha256 it has."""
    staged_path.parent.mkdir()
    staged_path.write_bytes(b"not the checkpoint")

    with (
        pytest.raises(ChecksumVerificationError, match=hashlib.sha256(b"not the checkpoint").hexdigest()),
        rtmdet.open_rtmdet_checkpoint(),
    ):
        pass


def test_open_checkpoint_yields_the_pinned_content_from_offset_zero(
    staged_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open yields the staged file from its start once its sha256 is the pinned one."""
    staged_path.parent.mkdir()
    staged_path.write_bytes(b"stand-in checkpoint")
    monkeypatch.setattr(rtmdet, "RTMDET_CHECKPOINT_SHA256", hashlib.sha256(b"stand-in checkpoint").hexdigest())

    with rtmdet.open_rtmdet_checkpoint() as checkpoint:
        assert checkpoint.read() == b"stand-in checkpoint"


def test_open_checkpoint_keeps_reading_the_verified_file_after_pathname_replacement(
    staged_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Replacing the pathname after verification cannot replace the bytes read from the open descriptor."""
    verified_bytes = b"verified checkpoint"
    staged_path.parent.mkdir()
    staged_path.write_bytes(verified_bytes)
    monkeypatch.setattr(rtmdet, "RTMDET_CHECKPOINT_SHA256", hashlib.sha256(verified_bytes).hexdigest())

    with (
        mock.patch.object(rtmdet.hashlib, "file_digest", wraps=hashlib.file_digest) as file_digest,
        rtmdet.open_rtmdet_checkpoint() as checkpoint,
    ):
        replacement = staged_path.with_suffix(".replacement")
        replacement.write_bytes(b"unchecked replacement")
        replacement.replace(staged_path)

        assert checkpoint.read() == verified_bytes
        assert file_digest.call_args.args[0] is checkpoint


def test_open_checkpoint_closes_the_file_on_normal_exit(
    staged_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful context exit closes the checkpoint file."""
    checkpoint_bytes = b"stand-in checkpoint"
    staged_path.parent.mkdir()
    staged_path.write_bytes(checkpoint_bytes)
    monkeypatch.setattr(rtmdet, "RTMDET_CHECKPOINT_SHA256", hashlib.sha256(checkpoint_bytes).hexdigest())

    with rtmdet.open_rtmdet_checkpoint() as checkpoint:
        pass

    assert checkpoint.closed


def test_open_checkpoint_closes_the_file_on_exceptional_exit(
    staged_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exceptional context exit still closes the checkpoint file."""
    checkpoint_bytes = b"stand-in checkpoint"
    staged_path.parent.mkdir()
    staged_path.write_bytes(checkpoint_bytes)
    monkeypatch.setattr(rtmdet, "RTMDET_CHECKPOINT_SHA256", hashlib.sha256(checkpoint_bytes).hexdigest())

    error = "stop while loading"
    with pytest.raises(RuntimeError, match=error), rtmdet.open_rtmdet_checkpoint() as checkpoint:
        raise RuntimeError(error)

    assert checkpoint.closed


def test_min_score_comparison_is_strict() -> None:
    """Count only matching labels with scores strictly above the cutoff."""
    cutoff = np.float32(rtmdet.RTMDET_SCORE_THRESHOLD)
    just_above = np.nextafter(cutoff, np.float32(1.0), dtype=np.float32)
    detections = rtmdet.Detections(
        boxes=np.zeros((3, 4), dtype=np.float32),
        scores=np.array([just_above, just_above, cutoff], dtype=np.float32),
        labels=np.array([0, 2, 0], dtype=np.int64),
    )

    assert detections.count(np.array([0], dtype=np.int64), rtmdet.RTMDET_SCORE_THRESHOLD) == 1


def test_postprocess_decodes_each_level_from_its_stride_grid(silent_head: HeadOutputs) -> None:
    """A prior at (row, col) of a stride-s level sits at (col * s, row * s); distances are left, top, right, bottom."""
    _place(silent_head, level=0, row=2, col=7, label=0, score=0.9, distances=(1, 2, 3, 4))
    _place(silent_head, level=1, row=3, col=5, label=1, score=0.8, distances=(2, 1, 4, 3))
    _place(silent_head, level=2, row=1, col=4, label=2, score=0.7, distances=(4, 3, 2, 1))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_array_equal(detections.boxes, [[55, 14, 59, 20], [78, 47, 84, 51], [124, 29, 130, 33]])
    np.testing.assert_array_equal(detections.labels, [0, 1, 2])


def test_postprocess_keeps_only_scores_above_the_threshold(silent_head: HeadOutputs) -> None:
    """A pair scoring 0.0011 survives the 0.001 score threshold and one scoring 0.0009 does not."""
    _place(silent_head, level=0, row=10, col=10, label=0, score=0.0011, distances=(4, 4, 4, 4))
    _place(silent_head, level=0, row=30, col=30, label=0, score=0.0009, distances=(4, 4, 4, 4))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_allclose(detections.scores, [0.0011], rtol=1e-5)


@pytest.mark.parametrize(("better_pairs", "expected_scores"), [(29_999, [0.8, 0.7]), (30_000, [0.7])])
def test_postprocess_caps_the_candidates_of_each_level_separately(
    silent_head: HeadOutputs, better_pairs: int, expected_scores: list[float]
) -> None:
    """Each level passes exactly its best 30,000 pairs to NMS, however few the other levels have.

    Level 0 holds ``better_pairs`` pairs at 0.9 and one at 0.8, so the 0.8 pair is the
    level's 30,000th pair, which survives, or its 30,001st, which does not. The 0.7 pair,
    alone on level 1, survives either way; a cap over all levels together would cut it.
    """
    cls_scores, bbox_preds = silent_head
    full_classes, remainder = divmod(better_pairs, _LEVEL_SIZES[0] ** 2)
    cls_scores[0][0, :full_classes] = _logit(0.9)
    cls_scores[0][0, full_classes].view(-1)[:remainder] = _logit(0.9)
    bbox_preds[0][...] = 1000.0
    # The level's only class-5 pair: class-aware NMS cannot suppress it, so only the cap can drop it.
    cls_scores[0][0, 5, 0, 0] = _logit(0.8)
    _place(silent_head, level=1, row=10, col=10, label=5, score=0.7, distances=(1, 1, 1, 1))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_allclose(detections.scores[detections.labels == 5], expected_scores, rtol=1e-6)


def test_postprocess_clamps_boxes_to_the_padded_input(silent_head: HeadOutputs) -> None:
    """Boxes are clamped to the 640x640 network input on every side."""
    _place(silent_head, level=2, row=19, col=19, label=0, score=0.9, distances=(700, 700, 100, 100))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_array_equal(detections.boxes, [[0, 0, 640, 640]])


def test_postprocess_drops_boxes_without_area(silent_head: HeadOutputs) -> None:
    """A box of zero width is dropped before NMS, whatever its score."""
    _place(silent_head, level=0, row=10, col=10, label=0, score=0.9, distances=(0, 2, 0, 2))
    _place(silent_head, level=0, row=40, col=40, label=0, score=0.8, distances=(2, 2, 2, 2))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_allclose(detections.scores, [0.8], rtol=1e-6)


def test_postprocess_suppresses_a_same_class_box_overlapping_above_the_iou_threshold(silent_head: HeadOutputs) -> None:
    """Box (0, 0, 100, 66) overlaps the better box (0, 0, 100, 100) at IoU 0.66, above 0.65, and is suppressed."""
    _place(silent_head, level=0, row=6, col=6, label=0, score=0.9, distances=(48, 48, 52, 52))
    _place(silent_head, level=0, row=4, col=4, label=0, score=0.8, distances=(32, 32, 68, 34))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_allclose(detections.scores, [0.9], rtol=1e-6)


def test_postprocess_keeps_a_same_class_box_overlapping_below_the_iou_threshold(silent_head: HeadOutputs) -> None:
    """Box (0, 0, 100, 64) overlaps the better box (0, 0, 100, 100) at IoU 0.64, below 0.65, and is kept."""
    _place(silent_head, level=0, row=6, col=6, label=0, score=0.9, distances=(48, 48, 52, 52))
    _place(silent_head, level=0, row=2, col=2, label=0, score=0.8, distances=(16, 16, 84, 48))

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_allclose(detections.scores, [0.9, 0.8], rtol=1e-6)


def test_postprocess_suppresses_within_a_class_only(silent_head: HeadOutputs) -> None:
    """The same box scored for two classes is kept once for each."""
    cls_scores, _ = silent_head
    _place(silent_head, level=0, row=6, col=6, label=0, score=0.9, distances=(48, 48, 52, 52))
    cls_scores[0][0, 2, 6, 6] = _logit(0.8)

    (detections,) = rtmdet._postprocess(*silent_head)

    np.testing.assert_array_equal(detections.labels, [0, 2])


def test_postprocess_keeps_the_300_best_detections_best_first(silent_head: HeadOutputs) -> None:
    """Of 301 separate detections, the 300 best are returned in descending score order."""
    cls_scores, _ = silent_head
    for index, score in enumerate(np.linspace(0.5, 0.8, 301)):
        row, col = divmod(index, _LEVEL_SIZES[0])
        cls_scores[0][0, 0, row, col] = _logit(float(score))

    (detections,) = rtmdet._postprocess(*silent_head)

    assert len(detections.scores) == 300
    assert detections.scores.min() > 0.5005
    assert np.all(np.diff(detections.scores) < 0)


def test_postprocess_returns_each_images_detections_separately(silent_head: HeadOutputs) -> None:
    """In a batch, each image gets its own detections, in batch order."""
    _place(silent_head, level=0, row=6, col=6, label=0, score=0.9, distances=(4, 4, 4, 4))
    cls_scores, bbox_preds = silent_head
    batch = (
        [torch.cat([torch.full_like(level, _SILENT_LOGIT), level]) for level in cls_scores],
        [torch.cat([torch.ones_like(level), level]) for level in bbox_preds],
    )

    first, second = rtmdet._postprocess(*batch)

    assert len(first.scores) == 0
    np.testing.assert_array_equal(second.boxes, [[44, 44, 52, 52]])


def test_postprocess_returns_empty_arrays_for_an_image_without_detections(silent_head: HeadOutputs) -> None:
    """An image with no detections still gets arrays of the documented shapes and dtypes."""
    (detections,) = rtmdet._postprocess(*silent_head)

    assert detections.boxes.shape == (0, 4)
    assert detections.boxes.dtype == np.float32
    assert detections.scores.shape == (0,)
    assert detections.scores.dtype == np.float32
    assert detections.labels.shape == (0,)
    assert detections.labels.dtype == np.int64
