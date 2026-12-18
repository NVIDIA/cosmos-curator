# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frame selection and CPU evaluation inside one host decode pass."""

from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import attrs
import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.filters.base import FilterFrame, FrameSample
from cosmos_curator.next.filters.blockiness.config import BlockinessFilterConfig
from cosmos_curator.next.filters.collector import FilterFrameCollector
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.config_base import RateSampledFilterConfig
from cosmos_curator.next.filters.contracts import FilterResult
from cosmos_curator.next.filters.motion.config import MotionFilterConfig
from cosmos_curator.next.media.failures import InvalidMediaError, UnsupportedMediaError
from cosmos_curator.next.media.ffmpeg import probe_video_path
from cosmos_curator.next.media.packet_index import PacketIndex, index_packets
from cosmos_curator.pipelines.video.utils.decoder_utils import sample_closest
from cosmos_curator.sensors.sampling.grid import make_ts_grid
from tests.cosmos_curator.next.filters.helpers import PlainConfig, SideDataProbe, VectorConfig
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig, stub_gpu_filter
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf


@attrs.define
class _RecordingFilter:
    config: BlockinessFilterConfig
    passed: bool | None = None
    evaluations: int = 0
    pts_ns: tuple[int, ...] = ()
    values: tuple[float, ...] = ()
    weights: tuple[int, ...] = ()

    def preflight(self) -> None:
        pass

    def prepare(self, frame: FilterFrame) -> int:
        return int(frame.rgb()[0, 0, 0])

    def load(self, *, batch_size: int) -> None:
        pass

    def evaluate(self, prepared: Sequence[int], sample: FrameSample) -> FilterResult:
        self.evaluations += 1
        values = np.asarray(prepared, dtype=np.float64)
        self.pts_ns = tuple(int(value) for value in sample.pts_ns)
        self.values = tuple(values.tolist())
        self.weights = tuple(int(value) for value in sample.weights)
        return FilterResult(
            name=self.config.name,
            kind=self.config.kind,
            passed=self.passed,
            score=float(np.average(values, weights=sample.weights)),
        )


def _index(timestamps_ns: npt.NDArray[np.int64]) -> PacketIndex:
    """Index frames presented at *timestamps_ns*, whose stream PTS are their positions."""
    return PacketIndex(
        time_base=Fraction(1, 1),
        display_pts_stream=np.arange(len(timestamps_ns), dtype=np.int64),
        display_pts_ns=timestamps_ns,
        keyframe_ticks=np.array([0], dtype=np.int64),
        codec_name="h264",
        bit_rate_bps=None,
    )


def _collect_decoded(path: Path, plugin: _RecordingFilter) -> _RecordingFilter:
    """Sample *path* inside a PyAV decode, as hosts do."""
    collector = FilterFrameCollector([plugin], index_packets(path), probe_video_path(path).duration_ns)
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.pts is not None and collector.wants(frame.pts):
                collector.offer(frame.pts, frame)
    collector.finish()
    collector.cpu_results(FilterBlockConfig(filters=(plugin.config,)))
    return plugin


def _plugin(
    *,
    name: str = "recording",
    sample_fps: float = 2.0,
    min_samples: int | None = None,
    passed: bool | None = None,
) -> _RecordingFilter:
    return _RecordingFilter(
        BlockinessFilterConfig(
            kind="blockiness",
            name=name,
            sample_fps=sample_fps,
            min_samples=min_samples,
            max_score=0.3 if passed is not None else None,
        ),
        passed=passed,
    )


def _video_frame(value: int = 0) -> av.VideoFrame:
    return av.VideoFrame.from_ndarray(np.full((2, 2, 3), value, dtype=np.uint8), format="rgb24")


def _collect(plugin: _RecordingFilter, timestamps_ns: npt.NDArray[np.int64], duration_ns: int) -> _RecordingFilter:
    collector = FilterFrameCollector([plugin], _index(timestamps_ns), duration_ns)
    for frame_position in range(len(timestamps_ns)):
        if collector.wants(frame_position):
            collector.offer(frame_position, _video_frame(frame_position))
    collector.finish()
    collector.cpu_results(FilterBlockConfig(filters=(plugin.config,)))
    return plugin


@pytest.mark.parametrize("source_fps", [24, 25, 30, 60])
def test_uniform_timeline_sampling_matches_the_legacy_result(source_fps: int) -> None:
    """The shared grid and nearest lookup select the accepted reference frames."""
    source_seconds = np.arange(source_fps, dtype=np.float32) / source_fps
    timestamps_ns = np.rint(source_seconds * 1_000_000_000).astype(np.int64)
    expected, _, _ = sample_closest(source_seconds, 2.0, endpoint=True, dedup=False)
    result = _collect(_plugin(), timestamps_ns, 1_000_000_000)
    assert np.repeat(result.values, result.weights) == pytest.approx(expected)


def test_variable_timeline_sampling_matches_the_legacy_result() -> None:
    """Nearest-frame selection stays unchanged when frame intervals vary."""
    source_seconds = np.array([0.0, 0.04, 0.12, 0.24, 0.52, 0.76, 1.0], dtype=np.float32)
    timestamps_ns = np.rint(source_seconds * 1_000_000_000).astype(np.int64)
    expected, _, _ = sample_closest(source_seconds, 4.0, endpoint=True, dedup=False)
    result = _collect(_plugin(sample_fps=4.0), timestamps_ns, 1_120_000_000)
    assert np.repeat(result.values, result.weights) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("timestamps_ns", "duration_ns", "sample_fps", "expected_values", "expected_weights"),
    [
        (np.array([0], dtype=np.int64), 0, 1.0, (0.0,), (1,)),
        (np.array([0, 490_000_000], dtype=np.int64), 980_000_000, 1.0, (0.0,), (1,)),
        (np.array([0, 510_000_000], dtype=np.int64), 1_020_000_000, 1.0, (0.0, 1.0), (1, 1)),
        (np.array([0, 1_000_000_000], dtype=np.int64), 2_000_000_000, 2.0, (0.0, 1.0), (2, 2)),
    ],
    ids=["single-frame", "short-tail", "long-tail", "supersampling-repeat"],
)
def test_sampling_endpoint_and_repeat_semantics(
    timestamps_ns: npt.NDArray[np.int64],
    duration_ns: int,
    sample_fps: float,
    expected_values: tuple[float, ...],
    expected_weights: tuple[int, ...],
) -> None:
    """Cover the probed duration and collapse repeated nearest frames into weights."""
    result = _collect(_plugin(sample_fps=sample_fps), timestamps_ns, duration_ns)
    assert result.values == expected_values
    assert result.weights == expected_weights


@pytest.mark.parametrize(
    ("timestamps_ns", "duration_ns", "min_samples", "expected_pts_ns"),
    [
        (np.array([0, 1], dtype=np.int64), 1, 1, (0, 1)),
        (np.array([0, 1, 2], dtype=np.int64), 2, 2, (0, 1, 2)),
    ],
    ids=["two-frames", "three-frames"],
)
def test_last_frame_stays_in_the_grid_when_the_half_step_rounds_to_zero(
    timestamps_ns: npt.NDArray[np.int64],
    duration_ns: int,
    min_samples: int,
    expected_pts_ns: tuple[int, ...],
) -> None:
    """Keep the last frame selectable when a minimum-sample floor raises the effective rate to one gigahertz."""
    result = _collect(_plugin(min_samples=min_samples), timestamps_ns, duration_ns)
    assert result.pts_ns == expected_pts_ns
    assert result.weights == (1,) * len(expected_pts_ns)


def test_held_last_frame_is_weighted_over_probed_extent() -> None:
    """A held last frame receives its nearest-frame share of the source duration."""
    timestamps_ns = np.arange(13, dtype=np.int64) * 500_000_000
    result = _collect(_plugin(sample_fps=2.0), timestamps_ns, 10_000_000_000)
    assert result.pts_ns[-1] == 6_000_000_000
    assert result.weights[-1] == 8
    assert sum(result.weights) == 20


@attrs.define
class _EveryFrameFilter:
    config: MotionFilterConfig
    sample: FrameSample | None = None
    prepared: tuple[int, ...] = ()
    prepare_calls: list[int] = attrs.Factory(list)

    def prepare(self, frame: FilterFrame) -> int:
        value = int(frame.rgb()[0, 0, 0])
        self.prepare_calls.append(value)
        return value

    def evaluate(self, prepared: Sequence[int], sample: FrameSample) -> FilterResult:
        self.prepared = tuple(prepared)
        self.sample = sample
        return FilterResult(name=self.config.name, kind=self.config.kind, passed=None, score=None)


@pytest.mark.parametrize("duration_ns", [1_000_000_000, 10_000_000_000], ids=["covered", "probed-past-last-frame"])
def test_every_frame_filter_takes_each_display_frame_once(duration_ns: int) -> None:
    """A filter whose config is not rate-sampled prepares every display frame once, weight 1, whatever the probed tail.

    ``test_held_last_frame_is_weighted_over_probed_extent`` is the control: a rate-sampled filter puts the
    probed tail's grid points on the last frame.
    """
    timestamps_ns = np.arange(4, dtype=np.int64) * 250_000_000
    plugin = _EveryFrameFilter(MotionFilterConfig(kind="motion", name="motion"))
    collector = FilterFrameCollector([plugin], _index(timestamps_ns), duration_ns)
    collector.configure_decoder(SimpleNamespace(name="h264", options={}))
    for position in range(len(timestamps_ns)):
        if collector.wants(position):
            collector.offer(position, _video_frame(position))
    collector.finish()
    collector.cpu_results(FilterBlockConfig(filters=(plugin.config,)))
    sample = plugin.sample
    assert sample is not None
    assert sample.pts_ns.tolist() == timestamps_ns.tolist()
    assert sample.weights.tolist() == [1, 1, 1, 1]
    assert plugin.prepared == (0, 1, 2, 3)
    assert plugin.prepare_calls == [0, 1, 2, 3]


def test_held_tail_weight_matches_grid_when_boundary_marker_rounds_inward() -> None:
    """Count a grid point whose rounded boundary marker remains inside the source."""
    timestamps_ns = np.rint(np.arange(437) * 1_000_000_000 / 24).astype(np.int64)
    duration_ns = 23_480_919_815
    collector = FilterFrameCollector([_plugin(sample_fps=3.0)], _index(timestamps_ns), duration_ns)
    _, _, full_grid_ns = make_ts_grid(0, sample_rate_hz=3.0, exclusive_end_ns=duration_ns)
    assert int(collector._samples[0].weights.sum()) == len(full_grid_ns)


@pytest.mark.parametrize(
    "media_time",
    [12 * rf.CLIP_FRAME_TICKS, 12 * rf.CLIP_FRAME_TICKS + 200],
    ids=["edit-on-a-frame", "edit-mid-frame"],
)
def test_frames_an_edit_list_leaves_out_are_not_sampling_targets(tmp_path: Path, media_time: int) -> None:
    """A trim's lead-in is decoded but never presented, so every target is a frame the decoder outputs."""
    path = tmp_path / "source.mp4"
    path.write_bytes(rf.with_edit(rf.lead_in_clip(), segment_duration=100_000, media_time=media_time))
    with av.open(str(path)) as container:
        first_frame = next(container.decode(container.streams.video[0])).to_ndarray(format="rgb24")

    result = _collect_decoded(path, _plugin(sample_fps=2.0))

    assert result.values[0] == first_frame[0, 0, 0]


def test_missing_sampled_frame_is_an_invalid_media_error() -> None:
    """A decoder/index mismatch names the missing stream timestamp."""
    collector = FilterFrameCollector(
        [_plugin(sample_fps=1.0)],
        _index(np.array([0, 1_000_000_000], dtype=np.int64)),
        1_000_000_000,
    )
    collector.offer(0, _video_frame())
    with pytest.raises(InvalidMediaError, match=r"Missing pts_stream: \[1\]"):
        collector.finish()


def test_b_frame_index_targets_match_real_pyav_decode() -> None:
    """The packet index and PyAV decoder agree on sampled raw stream PTS."""
    _collect_decoded(rf.BFRAME_CLIP, _plugin(sample_fps=2.0))


def test_min_samples_yields_at_least_requested_distinct_frames() -> None:
    """A source without a held tail supplies the requested number of distinct frames."""
    plugin = _plugin(sample_fps=2.0, min_samples=20)
    timestamps_ns = np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64)
    result = _collect(plugin, timestamps_ns, 1_000_000_000)
    assert len(result.values) >= 20


def test_held_tail_min_samples_stays_distinct_and_bounded() -> None:
    """A held tail raises weights without exceeding the distinct-frame bound."""
    plugin = _plugin(sample_fps=2.0, min_samples=20)
    timestamps_ns = np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64)
    duration_ns = 2_967_000_000
    result = _collect(plugin, timestamps_ns, duration_ns)
    bound = plugin.config.distinct_frame_ceiling(duration_ns)
    assert len(result.values) == bound == 21
    assert len(result.pts_ns) == len(result.values) == len(result.weights)
    assert result.weights[-1] == 40
    assert sum(result.weights) == 60


@pytest.mark.parametrize(
    ("timestamps_ns", "duration_ns", "sample_fps", "min_samples", "expect_tight"),
    [
        (np.array([0], dtype=np.int64), 1_000_000_000, 2.0, None, False),
        (
            np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64),
            1_000_000_000,
            2.0,
            None,
            False,
        ),
        (np.array([0, 500_000_000, 1_000_000_000], dtype=np.int64), 1_000_000_000, 2.0, None, True),
        (
            np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64),
            2_967_000_000,
            2.0,
            20,
            True,
        ),
        (
            np.array([0, 40_000_000, 120_000_000, 240_000_000, 520_000_000, 760_000_000, 1_000_000_000]),
            1_120_000_000,
            4.0,
            None,
            False,
        ),
        (
            np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64),
            1_000_000_000,
            2.0,
            20,
            False,
        ),
        (np.array([0, 500_000_000], dtype=np.int64), 999_999_999, 2.0, None, False),
        (np.array([0, 500_000_000], dtype=np.int64), 1_000_000_000, 2.0, None, False),
        (np.array([0, 500_000_000], dtype=np.int64), 1_000_000_001, 2.0, None, False),
    ],
    ids=[
        "single-frame",
        "uniform-cadence",
        "last-frame-at-duration",
        "held-tail",
        "variable-frame-rate",
        "minimum-samples-binding",
        "n-over-fps-minus-one-nanosecond",
        "n-over-fps",
        "n-over-fps-plus-one-nanosecond",
    ],
)
def test_planned_distinct_frames_do_not_exceed_shared_ceiling(
    timestamps_ns: npt.NDArray[np.int64],
    duration_ns: int,
    sample_fps: float,
    min_samples: int | None,
    *,
    expect_tight: bool,
) -> None:
    """Bound collector planning across the shared ceiling's documented input domain."""
    plugin = _plugin(sample_fps=sample_fps, min_samples=min_samples)
    result = _collect(plugin, timestamps_ns, duration_ns)
    ceiling = plugin.config.distinct_frame_ceiling(duration_ns)
    assert len(result.pts_ns) <= ceiling
    if expect_tight:
        assert len(result.pts_ns) == ceiling


@pytest.mark.parametrize(
    ("timestamps_ns", "duration_ns", "min_samples"),
    [
        (np.array([0, 1], dtype=np.int64), 10_000_000_000, 4),
        (np.array([0, 1, 2], dtype=np.int64), 10_000_000_000, 4),
        (np.array([0], dtype=np.int64), 1_000, 2_000),
    ],
    ids=["two-frames-one-nanosecond-apart", "three-frames-one-nanosecond-apart", "single-frame"],
)
def test_minimum_samples_floor_that_needs_subnanosecond_steps_is_unsupported(
    timestamps_ns: npt.NDArray[np.int64],
    duration_ns: int,
    min_samples: int,
) -> None:
    """Classify a min_samples floor whose grid cannot resolve distinct nanoseconds as unsupported media."""
    with pytest.raises(
        UnsupportedMediaError,
        match="Filter sampling grid cannot be represented as distinct signed int64 nanosecond timestamps",
    ):
        FilterFrameCollector([_plugin(min_samples=min_samples)], _index(timestamps_ns), duration_ns)


def test_display_timestamp_near_int64_limit_is_unsupported() -> None:
    """Classify a sampling grid outside signed int64 nanoseconds as unsupported media."""
    timestamp_ns = np.iinfo(np.int64).max - 10
    with pytest.raises(
        UnsupportedMediaError,
        match="Filter sampling grid cannot be represented as distinct signed int64 nanosecond timestamps",
    ):
        FilterFrameCollector(
            [_plugin()],
            _index(np.array([timestamp_ns], dtype=np.int64)),
            1_000_000_000,
        )


@pytest.mark.parametrize(
    ("timestamps_ns", "duration_ns", "min_samples", "expected_pts_ns", "expected_weights"),
    [
        (np.array([0, 1], dtype=np.int64), 10_000_000_000, None, (0, 1), (1, 19)),
        (np.array([0, 2], dtype=np.int64), 10_000_000_000, 4, (0, 2), (2, 9_999_999_998)),
        (np.array([0, 30, 60], dtype=np.int64), 10_000_000_000, 64, (0, 30, 60), (12, 21, 7_111_111_078)),
        (np.array([0], dtype=np.int64), 1_000, 1_500, (0,), (1_500,)),
        (
            np.rint(np.arange(30, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64),
            1_000_000_000,
            4,
            (0, 233_333_333, 500_000_000, 733_333_333, 966_666_667),
            (1, 1, 1, 1, 1),
        ),
    ],
    ids=["base-rate", "two-nanosecond-span", "thirty-nanosecond-spacing", "resolvable-floor", "thirty-fps"],
)
def test_resolvable_sampling_cases_keep_their_selected_frames_and_weights(
    timestamps_ns: npt.NDArray[np.int64],
    duration_ns: int,
    min_samples: int | None,
    expected_pts_ns: tuple[int, ...],
    expected_weights: tuple[int, ...],
) -> None:
    """Pin accepted sampling outputs around the subnanosecond refusal boundary."""
    result = _collect(_plugin(min_samples=min_samples), timestamps_ns, duration_ns)
    assert (result.pts_ns, result.weights) == (expected_pts_ns, expected_weights)


def test_collector_refuses_an_empty_display_timeline() -> None:
    """Refuse an index presenting no frame with the shared invalid-media message."""
    index = _index(np.array([], dtype=np.int64))
    with pytest.raises(InvalidMediaError, match="Source has no displayable frames in its packet index"):
        FilterFrameCollector([_plugin()], index, 1_000)


def test_collector_refuses_a_display_span_past_the_probed_duration() -> None:
    """Refuse an out-of-domain timeline before planning any filter samples."""
    with pytest.raises(InvalidMediaError, match="Source frames span 2 ns, past the probed duration of 1 ns"):
        FilterFrameCollector([_plugin()], _index(np.array([0, 2], dtype=np.int64)), 1)


def test_held_tail_min_samples_avoids_materializing_probed_duration_grid() -> None:
    """A raised rate over a two-frame held tail keeps full-duration weights without a huge grid."""
    plugin = _plugin(sample_fps=0.2, min_samples=4)
    timestamps_ns = np.array([0, 1_000], dtype=np.int64)
    result = _collect(plugin, timestamps_ns, 60_000_000_000)
    assert result.pts_ns == (0, 1_000)
    assert result.weights == (2, 119_999_998)
    assert sum(result.weights) == 120_000_000


def test_held_tail_grid_weights_stay_int64_past_int32_max() -> None:
    """Tail counts above int32 max stay exact in int64 sample weights."""
    plugin = _plugin(sample_fps=0.2, min_samples=4)
    timestamps_ns = np.array([0, 1_000], dtype=np.int64)
    duration_ns = 1_200 * 1_000_000_000
    collector = FilterFrameCollector([plugin], _index(timestamps_ns), duration_ns)
    sample = collector._samples[0]
    assert sample.weights.dtype == np.int64
    assert tuple(int(value) for value in sample.weights) == (2, 2_399_999_998)
    result = _collect(plugin, timestamps_ns, duration_ns)
    assert result.weights == (2, 2_399_999_998)


def test_min_samples_uses_every_frame_when_source_has_fewer_frames() -> None:
    """A timeline shorter than the minimum contributes every distinct frame."""
    timestamps_ns = np.rint(np.arange(10, dtype=np.float64) * 1_000_000_000 / 30).astype(np.int64)
    result = _collect(_plugin(sample_fps=2.0, min_samples=20), timestamps_ns, 333_333_333)
    assert result.values == tuple(float(value) for value in range(10))
    assert len(result.pts_ns) == len(result.values) == len(result.weights) == 10


def test_zero_sampling_span_keeps_base_rate() -> None:
    """A zero probed span uses the configured base rate without division."""
    timestamps_ns = np.array([0], dtype=np.int64)
    result = _collect(_plugin(sample_fps=2.0, min_samples=20), timestamps_ns, 0)
    assert np.repeat(result.values, result.weights) == pytest.approx((0.0,))


def test_cpu_evaluation_stops_after_rejection() -> None:
    """Later CPU filters do not run after an all-pass rule has failed."""
    first = _plugin(name="first", passed=False)
    second = _plugin(name="second", passed=True)
    block = FilterBlockConfig(filters=(first.config, second.config))
    collector = FilterFrameCollector([first, second], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, _video_frame())
    assert [result.name for result in collector.cpu_results(block)] == ["first"]
    assert second.evaluations == 0


def test_evaluate_all_runs_every_cpu_filter() -> None:
    """Diagnostic mode evaluates later CPU filters after a rejection."""
    first = _plugin(name="first", passed=False)
    second = _plugin(name="second", passed=True)
    block = FilterBlockConfig(evaluate_all=True, filters=(first.config, second.config))
    collector = FilterFrameCollector([first, second], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, _video_frame())
    assert [result.name for result in collector.cpu_results(block)] == ["first", "second"]


@attrs.define
class _RgbRecordingFilter(_RecordingFilter):
    arrays: list[npt.NDArray[np.uint8]] = attrs.Factory(list)

    def prepare(self, frame: FilterFrame) -> int:
        self.arrays.append(frame.rgb())
        return 0


@attrs.define
class _PixelFreeFilter(_RecordingFilter):
    def prepare(self, frame: FilterFrame) -> int:  # noqa: ARG002
        return 0


def test_plugins_sharing_a_frame_share_one_rgb_array() -> None:
    """Every plugin that selected a frame reads one RGB conversion of it."""
    first = _RgbRecordingFilter(_plugin(name="first").config)
    second = _RgbRecordingFilter(_plugin(name="second").config)
    collector = FilterFrameCollector([first, second], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, _video_frame())
    assert first.arrays[0] is second.arrays[0]


@pytest.mark.parametrize(
    ("plugin_type", "conversions"),
    [(_PixelFreeFilter, 0), (_RecordingFilter, 1)],
    ids=["pixel-free", "rgb"],
)
def test_frame_is_converted_only_when_a_plugin_reads_rgb(plugin_type: type[_RecordingFilter], conversions: int) -> None:
    """A selected frame is converted to RGB only when a plugin asks for its pixels."""
    video_frame = Mock(spec=av.VideoFrame)
    video_frame.to_ndarray.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
    collector = FilterFrameCollector([plugin_type(_plugin().config)], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, video_frame)
    assert video_frame.to_ndarray.call_count == conversions


@pytest.mark.parametrize(
    ("config", "options"),
    [
        (VectorConfig(name="vectors", sample_fps=2.0), {"export_side_data": "mvs"}),
        (_plugin().config, {}),
    ],
    ids=["declared", "undeclared"],
)
def test_decoder_exports_vectors_only_when_a_filter_declares_it(
    config: RateSampledFilterConfig, options: dict[str, str]
) -> None:
    """The decoder option for a kind of side data is set only when a plugin's config declares it."""
    codec_context = SimpleNamespace(name="h264", options={})
    collector = FilterFrameCollector([SimpleNamespace(config=config)], _index(np.array([0], dtype=np.int64)), 0)
    collector.configure_decoder(codec_context)
    assert codec_context.options == options


def test_offer_requires_decoder_configuration_for_side_data() -> None:
    """Refuse an unconfigured decoder when the plugin needs side data."""
    plugin = SideDataProbe(VectorConfig(name="vectors", sample_fps=2.0))
    collector = FilterFrameCollector([plugin], _index(np.array([0], dtype=np.int64)), 0)
    with pytest.raises(RuntimeError, match=r"configure_decoder\(codec_context\) before the first decode"):
        collector.offer(0, _video_frame())


def test_offer_accepts_configured_decoder_for_side_data() -> None:
    """Allow a side-data filter to prepare a frame after decoder configuration."""
    plugin = SideDataProbe(VectorConfig(name="vectors", sample_fps=2.0))
    collector = FilterFrameCollector([plugin], _index(np.array([0], dtype=np.int64)), 0)
    collector.configure_decoder(SimpleNamespace(name="h264", options={}))
    collector.offer(0, _video_frame())
    assert plugin.seen == [False]


def test_offer_needs_no_decoder_configuration_without_side_data() -> None:
    """Allow a plugin without declared side data to prepare a frame directly."""
    plugin = SideDataProbe(PlainConfig(name="plain", sample_fps=2.0))
    collector = FilterFrameCollector([plugin], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, _video_frame())
    assert plugin.seen == [False]


@pytest.fixture
def gpu_plugin() -> Mock:
    """Return a GPU plugin that selects both frames of a two-frame source."""
    return stub_gpu_filter(FakeGpuFilterConfig(kind="blockiness", name="gpu", sample_fps=2.0, max_score=0.5))


@pytest.fixture
def gpu_collector(gpu_plugin: Mock) -> FilterFrameCollector:
    """Plan two distinct samples, half a second apart."""
    return FilterFrameCollector([gpu_plugin], _index(np.array([0, 500_000_000], dtype=np.int64)), 1_000_000_000)


def test_gpu_prepared_frames_must_be_uint8(gpu_collector: FilterFrameCollector, gpu_plugin: Mock) -> None:
    """Refuse conversion of a plugin's prepared values to transport bytes."""
    gpu_plugin.prepare.side_effect = lambda frame: frame.rgb().astype(np.float32)

    with pytest.raises(ValueError, match=r"prepared frame must be uint8, got float32"):
        gpu_collector.offer(0, _video_frame())


def test_gpu_prepared_frame_shape_cannot_change_mid_source(gpu_collector: FilterFrameCollector) -> None:
    """Report changing frame dimensions as invalid source media."""
    gpu_collector.offer(0, _video_frame())

    with pytest.raises(InvalidMediaError, match=r"prepared frame shape \(3, 2, 3\) differs from earlier frames"):
        gpu_collector.offer(1, av.VideoFrame.from_ndarray(np.zeros((3, 2, 3), dtype=np.uint8), format="rgb24"))


def test_gpu_buffer_is_preallocated_once_for_the_distinct_frames(
    gpu_collector: FilterFrameCollector, gpu_plugin: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reserve the whole prepared buffer on the first sample and reuse it for the second."""
    block = FilterBlockConfig(filters=(gpu_plugin.config,))
    allocate = Mock(wraps=np.empty)
    first = np.full((2, 3, 3), 11, dtype=np.uint8)
    second = np.full_like(first, 29)
    first_frame = av.VideoFrame.from_ndarray(first, format="rgb24")
    second_frame = av.VideoFrame.from_ndarray(second, format="rgb24")
    with monkeypatch.context() as patch:
        patch.setattr(np, "empty", allocate)
        gpu_collector.offer(0, first_frame)
        allocate.assert_called_once_with((2, 2, 3, 3), dtype=np.uint8)
        gpu_collector.offer(1, second_frame)

    allocate.assert_called_once_with((2, 2, 3, 3), dtype=np.uint8)
    payload = gpu_collector.gpu_frames([], block)[gpu_plugin.config.name]
    np.testing.assert_array_equal(payload.frames, np.stack([first, second]))


def test_gpu_frames_omits_plugins_after_a_deciding_cpu_result(gpu_plugin: Mock) -> None:
    """Keep prepared frames only when the CPU prefix has not settled the verdict."""
    cpu = _plugin(name="cpu", passed=False)
    block = FilterBlockConfig(filters=(cpu.config, gpu_plugin.config))
    collector = FilterFrameCollector([cpu, gpu_plugin], _index(np.array([0], dtype=np.int64)), 0)
    collector.offer(0, _video_frame())
    collector.finish()

    assert gpu_plugin.config.name in collector.gpu_frames([], block)
    assert collector.gpu_frames(collector.cpu_results(block), block) == {}
