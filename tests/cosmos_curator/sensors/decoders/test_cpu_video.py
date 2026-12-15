# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Indexed cameras use the generic sensor without eagerly materializing video."""

import io
from collections.abc import Generator, Iterator
from contextlib import closing
from fractions import Fraction
from functools import partial
from itertools import pairwise
from pathlib import Path

import attrs
import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.sensors.calibration.pose import NCoreEdge
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mp4 import container as mp4_container
from cosmos_curator.sensors.containers.mp4.container import Mp4Container
from cosmos_curator.sensors.containers.mp4.index import IndexedVideo, Mp4Index, _edit_list_media_time_ticks
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import Packet, TimeAxis
from cosmos_curator.sensors.data.camera import CameraData
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecodeConfig, CpuVideoDecoder, MissingVideoFrameError
from cosmos_curator.sensors.decoders.protobuf import ProtobufDecoder
from cosmos_curator.sensors.exceptions import AlignmentError
from cosmos_curator.sensors.group import SensorGroup
from cosmos_curator.sensors.sampling.camera import read_camera_windows
from cosmos_curator.sensors.sampling.gps import GpsSampler
from cosmos_curator.sensors.sampling.grid import SamplingGrid
from cosmos_curator.sensors.sampling.nearest import NearestTimestampSampler
from cosmos_curator.sensors.sampling.policy import GpsInterpolationPolicy, NearestTimestampPolicy
from cosmos_curator.sensors.sampling.spec import SamplingSpec
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as real_mp4
from tests.cosmos_curator.sensors.helpers import identity_mounting, make_sampling_grid, one_window_spec
from tests.cosmos_curator.sensors.test_sensor import _SENSORS, _recording

_VIDEO_ROOT = Path(__file__).parents[2] / "pipelines/video/data"
_EPOCH = 1_700_000_000_123_456_789
_AXIS = TimeAxis("eof_ns", "camera_clock")


class _CountingSource(io.BytesIO):
    def __init__(self, data: bytes) -> None:
        super().__init__(data)
        self.reads: list[tuple[int, int]] = []

    def read(self, size: int = -1) -> bytes:
        self.reads.append((self.tell(), size))
        return super().read(size)


@pytest.fixture(params=["test_clip_10s.mp4", "test_clip_10s_bframes.mp4"], ids=["no-bframes", "bframes"])
def video(request: pytest.FixtureRequest) -> tuple[bytes, Mp4Index]:
    """Provide real encoded clips with measurement timestamps distinct from codec timestamps."""
    data = (_VIDEO_ROOT / request.param).read_bytes()
    indexed = index_video(io.BytesIO(data))
    frames = indexed.frame_index
    eof_ns = np.empty(len(frames), dtype=np.int64)
    eof_ns[frames.pts_sort_order] = _EPOCH + np.arange(len(frames), dtype=np.int64) * 1_000_000_000 // 30
    indexed = attrs.evolve(indexed, frame_index=attrs.evolve(frames, eof_ns=eof_ns))
    return data, Mp4Index(indexed, {_AXIS.field: _AXIS.clock})


def _camera(container: Mp4Container, index: Mp4Index, *, extrinsics: NCoreEdge | None = None) -> Sensor:
    return Sensor(
        packets=container.packets(track_id=index.video.metadata.track_id),
        decoder=CpuVideoDecoder(CpuVideoDecodeConfig(thread_type="SLICE", thread_count=1)),
        time_axis=_AXIS,
        sampler=NearestTimestampSampler(),
        extrinsics=extrinsics,
    )


def _reference_pixels(data: bytes, positions: set[int]) -> dict[int, npt.NDArray[np.uint8]]:
    selected = {}
    with av.open(io.BytesIO(data)) as reference:
        for position, frame in enumerate(reference.decode(video=0)):
            if position in positions:
                selected[position] = frame.to_ndarray(format="rgb24")
            if position == max(positions):
                break
    return selected


def test_metadata_and_sample_selection_do_not_read_media(video: tuple[bytes, Mp4Index]) -> None:
    """Select frames and expose their timestamps before touching encoded packets."""
    data, index = video
    source = _CountingSource(data)
    times = index.timestamps_ns(_AXIS)
    references = np.array([times[15], times[15] + 1, times[17]], dtype=np.int64)
    boundary = int(times[18])
    spec = SamplingSpec(
        make_sampling_grid(
            timestamps_ns=np.append(references, boundary),
            stride_ns=boundary - int(references[0]),
            duration_ns=boundary - int(references[0]),
        )
    )
    mounting = identity_mounting("camera")
    with source, Mp4Container(source, index=index) as container:
        camera = _camera(container, index, extrinsics=mounting)
        assert (camera.start_ns, camera.end_ns) == (int(times[0]), int(times[-1]))
        np.testing.assert_array_equal(np.concatenate(list(camera.stream_timestamps(batch_size=37))), times)
        (batch,) = camera.sample(spec, policy=NearestTimestampPolicy(max_delta_ns=1))
        assert batch.extrinsics is camera.extrinsics is mounting
        np.testing.assert_array_equal(batch.align_timestamps_ns, references)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, times[[15, 15, 17]])
        assert source.reads == []
        rows = list(batch.frames())
        expected = _reference_pixels(data, {15, 17})
        assert rows[0][2] is rows[1][2]
        for row, position in zip(rows, (15, 15, 17), strict=True):
            assert row[1] == times[position]
            np.testing.assert_array_equal(row[2], expected[position])
        assert source.reads
        assert sum(size for _, size in source.reads) < len(data)


def test_packet_selection_survives_caller_mutation(video: tuple[bytes, Mp4Index]) -> None:
    """Reusing the selection array cannot change a deferred decode's packet range."""
    data, index = video
    positions = np.array([15], dtype=np.int64)
    timestamp = int(index.timestamps_ns(_AXIS)[15])
    expected = _reference_pixels(data, {15})[15]
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        producer = container.packets(track_id=index.video.metadata.track_id)
        batch = CpuVideoDecoder().decode_indexed(
            producer.read(positions), index=index, positions=positions, time_axis=_AXIS
        )
        positions[0] = 2
        assert not source.reads
        with closing(batch.frames()) as frames:
            reference_ns, source_ns, pixels = next(frames)
            assert reference_ns == source_ns == timestamp
            np.testing.assert_array_equal(pixels, expected)
            with pytest.raises(StopIteration):
                next(frames)


def test_packet_selection_plans_its_decode_only_when_read(
    video: tuple[bytes, Mp4Index], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller that never iterates the packets, such as a timestamps-only reader, never needs a decode plan."""
    data, index = video

    def _unplannable(*_args: object) -> None:
        msg = "no preceding keyframe"
        raise ValueError(msg)

    monkeypatch.setattr(mp4_container, "make_streaming_decode_plan", _unplannable)
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        packets = container.packets(track_id=index.video.metadata.track_id).read(np.array([15], dtype=np.int64))
        with pytest.raises(ValueError, match="no preceding keyframe"):
            next(iter(packets))
        assert not source.reads


def test_empty_packet_selection_reads_nothing(video: tuple[bytes, Mp4Index]) -> None:
    """An empty packet selection stays closable and performs no media reads."""
    data, index = video
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        producer = container.packets(track_id=index.video.metadata.track_id)
        with closing(producer.read(np.array([], dtype=np.int64))) as packets:
            assert list(packets) == []
        assert not source.reads


def test_source_read_yields_exact_decoded_frames(video: tuple[bytes, Mp4Index]) -> None:
    """Read the source interval by measurement time while preserving pixels through reordering."""
    data, index = video
    source = _CountingSource(data)
    times = index.timestamps_ns(_AXIS)
    mounting = identity_mounting("camera")
    with Mp4Container(source, index=index) as container:
        (batch,) = _camera(container, index, extrinsics=mounting).read(int(times[15]), int(times[17]))
        assert batch.extrinsics is mounting
        assert not source.reads
        expected = _reference_pixels(data, {15, 16})
        for position, row in zip((15, 16), batch.frames(), strict=True):
            assert row[0] == row[1] == times[position]
            np.testing.assert_array_equal(row[2], expected[position])
    assert not source.closed
    source.close()


def test_closing_partial_frames_releases_decode_pass(video: tuple[bytes, Mp4Index]) -> None:
    """Cancel one frame iterator and start another request over the same borrowed source."""
    data, index = video
    source = _CountingSource(data)
    times = index.timestamps_ns(_AXIS)
    with source, Mp4Container(source, index=index) as container:
        camera = _camera(container, index)
        (batch,) = camera.read(int(times[15]), int(times[25]))
        frames = batch.frames()
        assert next(frames)[1] == times[15]
        reads_before_close = list(source.reads)
        frames.close()
        with pytest.raises(StopIteration):
            next(frames)
        assert source.reads == reads_before_close
        with pytest.raises(RuntimeError, match="single-use"):
            batch.frames()
        (earlier,) = camera.read(int(times[2]), int(times[3]))
        with closing(earlier.frames()) as fresh:
            assert next(fresh)[1] == times[2]
        assert not source.closed


@pytest.mark.parametrize("second_start", [3, 8], ids=["overlapping", "disjoint"])
def test_camera_decode_passes_can_interleave(video: tuple[bytes, Mp4Index], second_start: int) -> None:
    """Independent decoders preserve both packet positions and opaque identities on one source."""
    data, index = video
    times = index.timestamps_ns(_AXIS)
    expected = _reference_pixels(data, {2, 3, second_start, second_start + 1})
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        camera = _camera(container, index)
        (first,) = camera.read(int(times[2]), int(times[4]))
        (second,) = camera.read(int(times[second_start]), int(times[second_start + 2]))
        with closing(first.frames()) as left, closing(second.frames()) as right:
            for position, frames in ((2, left), (second_start, right), (3, left), (second_start + 1, right)):
                _, timestamp, pixels = next(frames)
                assert timestamp == times[position]
                np.testing.assert_array_equal(pixels, expected[position])


def test_tolerance_failure_precedes_media_reads(video: tuple[bytes, Mp4Index]) -> None:
    """Reject a request outside nearest-frame tolerance using index metadata alone."""
    data, index = video
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        requested = int(index.timestamps_ns(_AXIS)[10]) + 1
        with pytest.raises(AlignmentError, match="max_delta_ns"):
            list(
                _camera(container, index).sample(
                    one_window_spec(requested, requested + 1), policy=NearestTimestampPolicy(max_delta_ns=0)
                )
            )
        assert not source.reads


def test_invalid_index_range_fails_before_reading(video: tuple[bytes, Mp4Index]) -> None:
    """Refuse indexed packet claims outside the actual source bounds."""
    data, index = video
    corrupted_frames = attrs.evolve(
        index.video.frame_index,
        offset=np.full(len(index.video.frame_index), len(data) + 1, dtype=np.int64),
    )
    corrupted = Mp4Index(attrs.evolve(index.video, frame_index=corrupted_frames), index.time_axes)
    timestamp = int(index.timestamps_ns(_AXIS)[15])
    with _CountingSource(data) as source, Mp4Container(source, index=corrupted) as container:
        (batch,) = _camera(container, corrupted).read(timestamp, timestamp + 1)
        with pytest.raises(ValueError, match="packet range"), closing(batch.frames()) as frames:
            next(frames)
        assert not source.reads


def test_missing_indexed_frame_has_specific_error(
    video: tuple[bytes, Mp4Index], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A decoder that ends without the indexed frame reports a distinguishable failure."""
    data, index = video
    monkeypatch.setattr(CpuVideoDecoder, "_decode", lambda *_args: (frame for frame in ()))
    timestamp = int(index.timestamps_ns(_AXIS)[15])
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        (batch,) = _camera(container, index).read(timestamp, timestamp + 1)
        with (
            pytest.raises(MissingVideoFrameError, match="video ended before requested frame identity"),
            closing(batch.frames()) as frames,
        ):
            next(frames)


def test_declared_axis_must_be_present(video: tuple[bytes, Mp4Index]) -> None:
    """An absent measurement clock does not fall back to PTS or another timestamp field."""
    _, index = video
    frames = attrs.evolve(index.video.frame_index, eof_ns=None)
    with pytest.raises(ValueError, match="no complete eof_ns"):
        Mp4Index(IndexedVideo(frames, index.video.metadata, index.video.moov_bytes), index.time_axes)


def test_missing_index_is_built_on_demand_and_decodes(video: tuple[bytes, Mp4Index]) -> None:
    """Build once from MP4 tables, then decode selected frames through the generic sensor."""
    data, _ = video
    source = _CountingSource(data)
    axis = TimeAxis("pts_ns", "video_media_clock")
    expected = _reference_pixels(data, {15, 16})
    with Mp4Container(source, time_axes=[axis, TimeAxis("dts_ns", "decode_clock")]) as container:
        assert source.reads == []
        index = container.index
        assert index.time_axes == {"pts_ns": "video_media_clock", "dts_ns": "decode_clock"}
        index_reads = list(source.reads)
        assert index_reads
        assert container.index is index
        packets = container.packets(track_id=index.video.metadata.track_id)
        assert packets.index is index
        assert source.reads == index_reads
        times = index.timestamps_ns(axis)
        camera: Sensor = Sensor(
            packets=packets,
            decoder=CpuVideoDecoder(CpuVideoDecodeConfig(thread_type="SLICE", thread_count=1)),
            time_axis=axis,
        )
        (batch,) = camera.read(int(times[15]), int(times[17]))
        for position, row in zip((15, 16), batch.frames(), strict=True):
            assert row[0] == row[1] == times[position]
            np.testing.assert_array_equal(row[2], expected[position])
    assert not source.closed
    source.close()


def test_packet_selection_can_build_index(video: tuple[bytes, Mp4Index]) -> None:
    """Selecting a track triggers indexing when no index was supplied."""
    data, supplied = video
    with _CountingSource(data) as source, Mp4Container(source) as container:
        assert not source.reads
        packets = container.packets(track_id=supplied.video.metadata.track_id)
        assert source.reads
        assert packets.index is container.index


def test_closed_container_does_not_build_index(video: tuple[bytes, Mp4Index]) -> None:
    """Closing an unused container prevents indexing and leaves its source open."""
    data, _ = video
    with _CountingSource(data) as source:
        container = Mp4Container(source)
        container.close()
        with pytest.raises(ValueError, match="container is closed"):
            _ = container.index
        assert not source.reads
        assert not source.closed


def test_supplied_index_owns_clock_declarations(video: tuple[bytes, Mp4Index]) -> None:
    """Reject competing clock declarations without reading the source."""
    data, index = video
    with _CountingSource(data) as source:
        with pytest.raises(ValueError, match="declared in the supplied index"):
            Mp4Container(source, index=index, time_axes=[TimeAxis("pts_ns", "other_clock")])
        assert not source.reads


@pytest.mark.parametrize("duplicate_times", [False, True])
def test_consecutive_windows_share_one_decode(
    video: tuple[bytes, Mp4Index], monkeypatch: pytest.MonkeyPatch, *, duplicate_times: bool
) -> None:
    """Partition source observations, including duplicate times, through one decode pass."""
    data, index = video
    times = index.timestamps_ns(_AXIS).copy()
    if duplicate_times:
        times[5:20] = times[19]
        eof_ns = np.empty_like(times)
        eof_ns[index.observation_ids] = times
        video_index = attrs.evolve(index.video, frame_index=attrs.evolve(index.video.frame_index, eof_ns=eof_ns))
        index = Mp4Index(video_index, index.time_axes)
    decode_calls = []
    decode = CpuVideoDecoder._decode

    def tracked(packets: Iterator[Packet], context: av.VideoCodecContext) -> Generator[av.VideoFrame]:
        decode_calls.append(True)
        yield from decode(packets, context)

    monkeypatch.setattr(CpuVideoDecoder, "_decode", staticmethod(tracked))
    expected = _reference_pixels(data, set(range(31)))
    mounting = identity_mounting("camera")
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        windows = read_camera_windows(
            _camera(container, index, extrinsics=mounting),
            [(int(times[0]), int(times[20])), (int(times[20]), int(times[30]))],
        )
        with closing(windows):
            for ordinal, batch in enumerate(windows):
                assert batch.extrinsics is mounting
                positions = list(range(20)) if ordinal == 0 else list(range(20, 30))
                np.testing.assert_array_equal(batch.sensor_timestamps_ns, times[positions])
                with closing(batch.frames()) as frames:
                    for position, (_, source_ns, pixels) in zip(positions, frames, strict=True):
                        assert source_ns == times[position]
                        np.testing.assert_array_equal(pixels, expected[position])
        assert decode_calls == [True]
        assert not source.closed


def test_consecutive_windows_require_consumption(video: tuple[bytes, Mp4Index]) -> None:
    """Reject advancing past an unfinished window without closing the borrowed source."""
    data, index = video
    times = index.timestamps_ns(_AXIS)
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        with closing(
            read_camera_windows(
                _camera(container, index), [(int(times[0]), int(times[20])), (int(times[20]), int(times[30]))]
            )
        ) as windows:
            next(windows)
            with pytest.raises(RuntimeError, match="consume each"):
                next(windows)
        assert not source.closed
        assert not source.reads


def test_consecutive_windows_allow_empty_intervals(video: tuple[bytes, Mp4Index]) -> None:
    """An empty interval yields an empty window and performs no media reads."""
    data, index = video
    start = int(index.timestamps_ns(_AXIS)[0])
    with _CountingSource(data) as source, Mp4Container(source, index=index) as container:
        with closing(
            read_camera_windows(_camera(container, index), [(start - 2, start - 1), (start - 1, start)])
        ) as windows:
            for batch in windows:
                assert len(batch.sensor_timestamps_ns) == 0
                with closing(batch.frames()) as frames:
                    assert list(frames) == []
        assert not source.reads


@pytest.mark.parametrize("field", ["pts_ns", "edited_pts_ns"])
def test_windows_starting_at_exact_fractional_frame_times_hold_their_frame(field: str) -> None:
    """A 29.97 fps B-frame clip on a 90 kHz track puts frames between nanoseconds.

    Each frame time is the floor of its exact presentation time, so a half-open window
    starting there selects and decodes that frame rather than leaving it to the window before.
    """
    timescale = 90_000
    data = real_mp4.mpeg4_part2_clip(rate=Fraction(30000, 1001), max_b_frames=2, track_timescale=timescale)
    axis = TimeAxis(field, "media_clock")
    with _CountingSource(data) as source, Mp4Container(source, time_axes=[axis]) as container:
        index = container.index
        frames = index.video.frame_index
        assert frames.time_base_den == timescale
        assert frames.composition_offset_ticks is not None
        ticks = (frames.dts_ticks + frames.composition_offset_ticks)[index.observation_ids]
        if field == "edited_pts_ns":
            ticks -= _edit_list_media_time_ticks(frames.elst_bytes)
        assert np.any(ticks * 1_000_000_000 % timescale)
        times = [tick * 1_000_000_000 // timescale for tick in ticks.tolist()]
        camera: Sensor[object, CameraData] = Sensor(
            packets=container.packets(track_id=index.video.metadata.track_id),
            decoder=CpuVideoDecoder(CpuVideoDecodeConfig(thread_type="SLICE", thread_count=1)),
            time_axis=axis,
        )
        with closing(read_camera_windows(camera, list(pairwise([*times, times[-1] + 1])))) as windows:
            for frame_time, window in zip(times, windows, strict=True):
                assert window.sensor_timestamps_ns.tolist() == [frame_time]
                with closing(window.frames()) as decoded:
                    assert [source_ns for _, source_ns, _ in decoded] == [frame_time]


@pytest.mark.parametrize("indexed_mcap", [True, False])
def test_group_aligns_mcap_gps_and_mp4_camera(video: tuple[bytes, Mp4Index], *, indexed_mcap: bool) -> None:
    """Sample real MCAP and MP4 data on one clock across consecutive windows."""
    data, index = video
    source, channels = _recording(indexed=indexed_mcap, times=(0, 100_000_000, 200_000_000))
    references = _EPOCH + np.array([0, 50_000_000, 100_000_000, 150_000_000], dtype=np.int64)
    spec = SamplingSpec(
        SamplingGrid(
            start_ns=int(references[0]),
            exclusive_end_ns=_EPOCH + 200_000_000,
            timestamps_ns=references,
            stride_ns=100_000_000,
            duration_ns=100_000_000,
        )
    )
    with (
        source,
        McapContainer(source) as recording,
        _CountingSource(data) as video_source,
        Mp4Container(video_source, index=index) as container,
    ):
        gps = Sensor(
            packets=recording.packets(channel_id=channels["gps"]),
            decoder=ProtobufDecoder(
                _SENSORS / "examples/gps_protobuf_mapping.yaml",
                data_type=GpsData,
                time_axes=[TimeAxis("sensor_timestamp_ns", _AXIS.clock)],
            ),
            time_axis=TimeAxis("sensor_timestamp_ns", _AXIS.clock),
            sampler=GpsSampler(),
        )
        group = SensorGroup({"gps": gps, "camera": _camera(container, index)})
        with closing(
            group.sample(
                spec,
                policies={
                    "gps": GpsInterpolationPolicy(max_gap_ns=100_000_000),
                    "camera": NearestTimestampPolicy(max_delta_ns=20_000_000),
                },
            )
        ) as aligned:
            for window_index, (frame, window) in enumerate(zip(aligned, spec.grid, strict=True)):
                assert set(frame.sensor_data) == {"gps", "camera"}
                np.testing.assert_array_equal(frame["gps"].align_timestamps_ns, window.timestamps_ns)
                np.testing.assert_array_equal(frame["camera"].align_timestamps_ns, window.timestamps_ns)
                if window_index == 0:
                    assert not video_source.reads
                with closing(frame["camera"].frames()) as frames:
                    assert [reference for reference, _, _ in frames] == window.timestamps_ns.tolist()
        assert video_source.reads


@pytest.mark.parametrize(
    "axes",
    [["pts_ns"], [TimeAxis("pts_ns", "media")] * 2, [TimeAxis("pts_ns", "a"), TimeAxis("pts_ns", "b")]],
)
def test_invalid_axis_declarations_fail_before_reading(axes: list[TimeAxis]) -> None:
    """Require typed, unambiguous declarations before indexing or reading the source."""
    with _CountingSource(b"") as source:
        with pytest.raises((TypeError, ValueError), match=r"TimeAxis|duplicate time axis"):
            Mp4Container(source, time_axes=axes)
        assert not source.reads


def test_empty_camera_sample_keeps_mounting(video: tuple[bytes, Mp4Index]) -> None:
    """A calibrated empty sample consumes no media and remains single-use."""
    data, index = video
    source = _CountingSource(data)
    times = index.timestamps_ns(_AXIS)
    start, duration = int(times[15]), int(times[18] - times[15])
    spec = SamplingSpec(make_sampling_grid(np.array([start], dtype=np.int64), duration, duration))
    mounting = identity_mounting("camera")
    with source, Mp4Container(source, index=index) as container:
        camera = _camera(container, index, extrinsics=mounting)
        (batch,) = camera.sample(spec, policy=NearestTimestampPolicy())
        assert batch.extrinsics is camera.extrinsics is mounting
        assert list(batch.frames()) == []
        assert not source.reads
        with pytest.raises(RuntimeError, match="single-use"):
            batch.frames()


def test_decoder_mounting_reaches_camera_reads_and_windows(
    video: tuple[bytes, Mp4Index], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Propagate calibration supplied by the decoder through both camera read paths."""
    data, index = video
    start, middle, end = map(int, index.timestamps_ns(_AXIS)[15:18])
    mounting = identity_mounting("camera")
    monkeypatch.setattr(
        "cosmos_curator.sensors.decoders.cpu_video.CameraData", partial(CameraData, extrinsics=mounting)
    )
    with io.BytesIO(data) as source, Mp4Container(source, index=index) as container:
        camera = _camera(container, index)
        (batch,) = camera.read(start, middle)
        assert batch.extrinsics is mounting
        list(batch.frames())
        with closing(read_camera_windows(camera, [(start, middle), (middle, end)])) as windows:
            for _ in range(2):
                window = next(windows)
                assert window.extrinsics is mounting
                list(window.frames())
