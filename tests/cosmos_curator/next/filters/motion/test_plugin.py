# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion metric over motion-vector records, item scoring, and real decoder vectors."""

import gc
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.motion.config import MotionFilterConfig
from cosmos_curator.next.filters.motion.plugin import MotionFilter, frame_motion
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.sensors.containers.video import make_index_and_metadata

# PyAV's MotionVectors.to_ndarray() record layout.
_VECTOR_DTYPE = np.dtype(
    [
        ("source", "int32"),
        ("w", "uint8"),
        ("h", "uint8"),
        ("src_x", "int16"),
        ("src_y", "int16"),
        ("dst_x", "int16"),
        ("dst_y", "int16"),
        ("flags", "uint64"),
        ("motion_x", "int32"),
        ("motion_y", "int32"),
        ("motion_scale", "uint16"),
    ],
    align=True,
)
_SIDE = 32


def _vectors(*blocks: tuple[int, int, int, int, int, int, int]) -> npt.NDArray[np.void]:
    """Build records from (source, w, h, dst_x, dst_y, motion_x, motion_scale) tuples, motion_y 0."""
    return np.array(
        [(source, w, h, 0, 0, x, y, 0, mx, 0, scale) for source, w, h, x, y, mx, scale in blocks],
        dtype=_VECTOR_DTYPE,
    )


def _evaluate(
    prepared: list[float | None], *, min_score: float | None = None, pts: list[int] | None = None
) -> tuple[float | None, bool | None]:
    result = MotionFilter(MotionFilterConfig(kind="motion", name="motion", min_score=min_score)).evaluate(
        prepared,
        FrameSample(
            pts_ns=np.array(pts if pts is not None else range(len(prepared)), dtype=np.int64),
            weights=np.ones(len(prepared), dtype=np.int64),
        ),
    )
    return result.score, result.passed


def test_block_area_is_clipped_to_the_frame() -> None:
    """A block reaching past the right edge counts only the 12 columns inside the frame."""
    vectors = _vectors((-1, 16, 16, 28, 8, 1, 1))
    assert frame_motion(vectors, _SIDE, _SIDE) == pytest.approx(12 * 16 / (_SIDE * _SIDE * 2 * _SIDE))


def test_bottom_row_and_right_column_clip_by_their_own_axis() -> None:
    """On a 48x40 frame a bottom-row block keeps 8 of its 16 rows and a right-column block all 16 columns."""
    vectors = _vectors((-1, 16, 16, 8, 40, 1, 1), (-1, 16, 16, 40, 8, 2, 1))
    assert frame_motion(vectors, 48, 40) == pytest.approx((16 * 8 * 1 + 16 * 16 * 2) / (48 * 40 * (48 + 40)))


def test_uncovered_area_contributes_zero() -> None:
    """A quarter-frame block moving L pixels scores L / 4 / (W + H)."""
    vectors = _vectors((-1, 16, 16, 8, 8, 2, 1))
    assert frame_motion(vectors, _SIDE, _SIDE) == pytest.approx(2 / 4 / (2 * _SIDE))


def test_motion_scale_divides_vector_length() -> None:
    """Vector components are in 1/motion_scale pixel units."""
    vectors = np.array([(-1, 16, 16, 0, 0, 8, 8, 0, 6, 8, 2)], dtype=_VECTOR_DTYPE)
    assert frame_motion(vectors, _SIDE, _SIDE) == pytest.approx(5 / 4 / (2 * _SIDE))


def test_frames_without_vectors_are_excluded_from_the_mean() -> None:
    """A frame without vectors is not a zero-motion frame; counting it as 0 would give 0.2."""
    assert _evaluate([None, 0.2, None, 0.4], min_score=None) == (pytest.approx(0.3), None)


def test_no_measured_frame_gives_null_score_and_no_decision() -> None:
    """A score-only filter with nothing measured records a null score and decides nothing."""
    assert _evaluate([None, None], min_score=None) == (None, None)


def test_deciding_filter_fails_without_measured_frames() -> None:
    """Even a zero threshold fails when no frame carried vectors."""
    assert _evaluate([None], min_score=0.0) == (None, False)


def test_deciding_filter_passes_a_measured_zero_at_a_zero_threshold() -> None:
    """A measured zero, as on a static clip, is a score that a zero threshold passes."""
    assert _evaluate([None, 0.0], min_score=0.0) == (0.0, True)


@pytest.mark.parametrize(("score", "expected"), [(0.099, False), (0.1, True), (0.101, True)])
def test_threshold_passes_at_or_above_min_score(score: float, *, expected: bool) -> None:
    """The configured minimum is inclusive."""
    assert _evaluate([None, score], min_score=0.1)[1] is expected


@pytest.mark.parametrize(
    ("prepared", "pts", "expected"),
    [
        pytest.param([None, 0.2, 0.9, 0.4], [0, 10, 30, 40], 0.3, id="doubled-step"),
        pytest.param([None, 0.2, 0.9, 0.4, 0.4], [0, 10, 14, 24, 34], 1 / 3, id="short-step"),
    ],
)
def test_excludes_only_the_frame_after_an_outlier_step(
    prepared: list[float | None], pts: list[int], expected: float
) -> None:
    """A doubled or short step excludes its ending frame and not its neighbors."""
    assert _evaluate(prepared, pts=pts)[0] == pytest.approx(expected)


def test_excludes_a_step_exactly_half_above_the_median() -> None:
    """The boundary is excluded, including with nanosecond PTS above exact float range."""
    start = 2**60
    assert _evaluate([None, 0.2, 0.9, 0.4], pts=[start, start + 10, start + 25, start + 35])[0] == pytest.approx(0.3)


def test_preserves_a_half_nanosecond_median() -> None:
    """Rounding the 3.5 median of steps 2 and 5 either way would incorrectly exclude one of the two steps."""
    assert _evaluate([None, 0.2, 0.4], pts=[0, 2, 7])[0] == pytest.approx(0.3)


def test_uniform_timeline_keeps_every_measured_frame_except_the_first() -> None:
    """There is no preceding offered frame for frame zero."""
    assert _evaluate([0.9, 0.2, 0.3, 0.7], pts=[0, 10, 20, 30])[0] == pytest.approx(0.4)


def _encode(
    path: Path,
    *,
    shift_px: int,
    gop_size: int | None = None,
    codec: str = "libopenh264",
    options: dict[str, str] | None = None,
) -> None:
    y, x = np.indices((64, 64))
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream(codec, rate=4 if codec == "libopenh264" else 25, options=options)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        if gop_size is not None:
            stream.codec_context.gop_size = gop_size
        for index in range(4 if codec == "libopenh264" else 12):
            tiles = (((x + shift_px * index) // 8 + y // 8) % 2 * 255).astype(np.uint8)
            rgb = np.repeat(tiles[..., None], 3, axis=2)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
        container.mux(stream.encode())


def _collector_score(path: Path) -> float | None:
    """Score a clip through the collector, which configures the decoder to export motion vectors."""
    plugin = build_filter(MotionFilterConfig(kind="motion", name="motion"))
    with path.open("rb") as stream:
        index, _ = make_index_and_metadata(stream)
    collector = FilterFrameCollector([plugin], index, probe_video_path(path).duration_ns)
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        collector.configure_decoder(video.codec_context)
        for frame in container.decode(video):
            if frame.pts is not None and collector.wants(frame.pts):
                collector.offer(frame.pts, frame)
    collector.finish()
    (result,) = collector.cpu_results(FilterBlockConfig(filters=(plugin.config,)))
    return result.score


def test_collector_scores_a_moving_clip_above_zero_within_its_bound(tmp_path: Path) -> None:
    """A clip moving 2 pixels per frame scores above 0 and within a 3-pixel bound over W + H = 128."""
    path = tmp_path / "clip.mp4"
    _encode(path, shift_px=2)
    score = _collector_score(path)
    assert score is not None
    assert 0 < score <= 3 / 128


def test_collector_scores_a_static_clip_exactly_zero(tmp_path: Path) -> None:
    """A static clip scores exactly 0: every vector it exports has zero length."""
    path = tmp_path / "clip.mp4"
    _encode(path, shift_px=0)
    assert _collector_score(path) == 0.0


def test_collector_scores_an_intra_only_clip_null(tmp_path: Path) -> None:
    """An intra-only clip scores null: it exports no vectors, so no frame is eligible."""
    path = tmp_path / "clip.mp4"
    _encode(path, shift_px=2, gop_size=1)
    assert _collector_score(path) is None


def test_prepared_frames_are_released_without_cyclic_gc(tmp_path: Path) -> None:
    """Release decoded frames when the caller drops them, even with cyclic GC disabled."""
    path = tmp_path / "clip.mp4"
    _encode(path, shift_px=2)
    plugin = MotionFilter(MotionFilterConfig(kind="motion", name="motion"))
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context.name
        stream.codec_context.flags2 |= av.codec.context.Flags2.export_mvs
        frames = list(container.decode(stream))
    del stream, container
    frame_ids = {id(frame) for frame in frames}
    assert frame_ids

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for frame in frames:
            plugin.prepare(FilterFrame(frame, codec))
        del frame
        frames.clear()
        retained = sum(isinstance(obj, av.VideoFrame) and id(obj) in frame_ids for obj in gc.get_objects())
    finally:
        if gc_was_enabled:
            gc.enable()
    assert retained == 0


def _decode_score(path: Path, *, has_b_frames: bool | None = None) -> float | None:
    plugin = MotionFilter(MotionFilterConfig(kind="motion", name="motion"))
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        context = stream.codec_context
        if has_b_frames is not None:
            assert context.has_b_frames is has_b_frames
        context.flags2 |= av.codec.context.Flags2.export_mvs
        prepared = [plugin.prepare(FilterFrame(frame, context.name)) for frame in container.decode(stream)]
    frame_count = len(prepared)
    sample = FrameSample(pts_ns=np.arange(frame_count, dtype=np.int64), weights=np.ones(frame_count, dtype=np.int64))
    return plugin.evaluate(prepared, sample).score


def test_mpeg2_without_b_pictures_is_measurable(tmp_path: Path) -> None:
    """The MPEG-2 context flag can be true for a stream containing only I and P pictures."""
    path = tmp_path / "clip.mpg"
    _encode(path, shift_px=2, codec="mpeg2video", options={"bf": "0"})
    assert _decode_score(path, has_b_frames=True) is not None


def test_mpeg2_with_b_pictures_is_not_measurable(tmp_path: Path) -> None:
    """A B picture excludes the item even when other frames have eligible vectors."""
    path = tmp_path / "clip.mpg"
    _encode(path, shift_px=2, codec="mpeg2video", options={"bf": "2"})
    assert _decode_score(path) is None


@pytest.mark.parametrize(
    ("codec", "measurable"),
    [("mpeg1video", True), ("mpeg4", True), ("h263p", False)],
    ids=["allowed-mpeg1video", "allowed-mpeg4", "outside-h263p"],
)
def test_vector_codec_domain_controls_measurability(tmp_path: Path, codec: str, *, measurable: bool) -> None:
    """Require an allowed codec even when the decoder exports vectors."""
    path = tmp_path / "clip.avi"
    _encode(path, shift_px=2, codec=codec, options={"bf": "0"})
    assert (_decode_score(path) is not None) is measurable


def test_interlaced_mpeg2_is_not_measurable(tmp_path: Path) -> None:
    """Reject interlaced MPEG-2 even without B pictures."""
    path = tmp_path / "clip.mpg"
    _encode(path, shift_px=2, codec="mpeg2video", options={"bf": "0", "flags": "+ildct+ilme", "top": "1"})
    assert _decode_score(path) is None
