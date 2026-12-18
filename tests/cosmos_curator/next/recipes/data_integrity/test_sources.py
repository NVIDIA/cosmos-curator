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

"""Unit tests for opening a declared sensor's file as a composed sensorlib sensor."""

import contextlib
import io
import pathlib
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, BinaryIO

import attrs
import av
import numpy as np
import numpy.typing as npt
import pytest

from cosmos_curator.next.recipes.data_integrity.cli_support import cancellable_reader
from cosmos_curator.next.recipes.data_integrity.config import SensorConfig
from cosmos_curator.next.recipes.data_integrity.sources import (
    media_clock,
    observed_size_bytes,
    open_sensor,
    open_source,
)
from cosmos_curator.sensors.containers.mp4.box_locate import get_moov_auto
from cosmos_curator.sensors.containers.mp4.index import IndexedVideo, Mp4FrameIndex, Mp4Metadata
from cosmos_curator.sensors.containers.mp4.moov import parse_video_track
from cosmos_curator.sensors.contracts import TimeAxis, TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult, EvaluationStatus
from cosmos_curator.sensors.data_integrity.instruments import NAME_ORDERING
from cosmos_curator.sensors.data_integrity.results import (
    SensorMeasurements,
)
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import CAMERA_INSTRUMENTS, measure
from tests.cosmos_curator.sensors.containers.mp4 import _real_fixtures as rf

_INDEX_URI = "/data/mp4-index/manifest.lance"

#: Epoch-scale, so a sensor timeline cannot be confused with a container's own: PTS
#: is counted from the start of one file, and starts at or near zero.
_SENSOR_EPOCH_NS = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z

#: A recorder's timeline when there is one, else the container's displayed PTS.
_EOF_OR_PTS = ("eof_ns", "edited_pts_ns")


def _camera(*, fields: tuple[str, ...] = ("eof_ns",), indexed: bool = False) -> SensorConfig:
    container: dict[str, object] = {"kind": "mp4", "timestamp_fields": list(fields)}
    if indexed:
        container["index_uri"] = _INDEX_URI
    return SensorConfig.model_validate({"type": "camera", "source": "cameras", "container": container})


def _lookups(index_lookup: object) -> dict[str, Any] | None:
    return None if index_lookup is None else {_INDEX_URI: index_lookup}


def run_checks(
    source: str,
    *,
    alignment_fields: tuple[str, ...] = ("eof_ns",),
    index_lookup: object = None,
    stream_wrapper: Callable[[BinaryIO], BinaryIO] | None = None,
) -> tuple[SensorMeasurements, dict[str, EvaluationResult]]:
    """Open *source* as one camera and run every per-sensor metric over it."""
    return measure(
        source,
        _camera(fields=alignment_fields, indexed=index_lookup is not None),
        CAMERA_INSTRUMENTS,
        index_lookups=_lookups(index_lookup),
        stream_wrapper=stream_wrapper,
    )


def _open_local(path: pathlib.Path, wrapper: object = None) -> None:
    """Read one byte from *path* through open_source, exercising the local branch."""
    with open_source(
        str(path),
        s3_profile_name=None,
        stream_wrapper=wrapper,  # type: ignore[arg-type]
    ) as stream:
        stream.read(1)


def test_a_local_path_is_opened_as_a_stream_and_wrapped(tmp_path: pathlib.Path) -> None:
    """The wrapper reaches local paths too, not just cloud URIs.

    A local path is not always a fast one: on a shared filesystem it reads like a remote
    object, so progress counting and cancellation have to apply there as well. Handing
    the sensor a Path instead would skip the wrapper entirely.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a real video")
    seen: list[bytes] = []

    def _wrap(stream: BinaryIO) -> BinaryIO:
        seen.append(stream.read(3))
        stream.seek(0)
        return stream

    _open_local(clip, _wrap)

    assert seen == [b"not"], "a local path bypassed the stream wrapper, or arrived pre-read"


def test_a_local_stream_is_closed_on_exit(tmp_path: pathlib.Path) -> None:
    """open_source owns the handle it opened, so the caller cannot leak descriptors."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"not a real video")
    captured: list[BinaryIO] = []

    with open_source(str(clip), s3_profile_name=None) as stream:
        captured.append(stream)
        assert not stream.closed

    assert captured[0].closed


def test_cancelling_stops_a_local_read_too(tmp_path: pathlib.Path) -> None:
    """Ctrl-C aborts a local read at the next read boundary, as it does for a cloud one."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"x" * 4096)
    cancel = threading.Event()

    with open_source(
        str(clip),
        s3_profile_name=None,
        stream_wrapper=lambda stream: cancellable_reader(stream, cancel),
    ) as stream:
        assert stream.read(16) == b"x" * 16
        cancel.set()
        assert stream.read(16) == b"", "kept reading a local file after the abort"


def test_an_abort_stops_a_real_local_check(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """End to end through the indexer: an abort leaves a local source with nothing to read.

    The same clip measures normally while the event is clear, so the failure is the
    abort taking effect rather than a bad file.
    """
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(h264_video(bframes=0))
    cancel = threading.Event()

    def _check() -> object:
        return run_checks(
            str(clip),
            stream_wrapper=lambda stream: cancellable_reader(stream, cancel),
            alignment_fields=_EOF_OR_PTS,
        )

    assert _check()
    cancel.set()
    with pytest.raises(ValueError, match="reads MP4/MOV files only"):
        _check()


def test_a_missing_local_path_raises_at_open(tmp_path: pathlib.Path) -> None:
    """Opening eagerly moves the failure to open_source, where a missing path is exit 2."""
    with pytest.raises(FileNotFoundError):
        _open_local(tmp_path / "nope.mp4")


def test_a_cloud_source_still_takes_the_cloud_branch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opening local paths here must not divert cloud URIs into the filesystem."""
    opened: list[str] = []

    @contextlib.contextmanager
    def _fake_open_storage_source(source: str, **_kwargs: object) -> "object":
        opened.append(source)
        yield io.BytesIO(b"cloud bytes")

    monkeypatch.setattr(
        "cosmos_curator.next.recipes.data_integrity.sources.open_storage_source", _fake_open_storage_source
    )

    with open_source("s3://bucket/key.mp4", s3_profile_name=None) as stream:
        assert stream.read() == b"cloud bytes"

    assert opened == ["s3://bucket/key.mp4"]


@pytest.mark.parametrize("field", ["eof_ns", "sof_ns", "moe_ns"])
def test_index_only_clocks_need_an_index(field: str) -> None:
    """Recorded clocks exist only in an index's output, so the config refuses them without one."""
    with pytest.raises(ValueError, match=r"need container\.index_uri"):
        _camera(fields=(field,))


@pytest.mark.parametrize("field", ["pts_ns", "edited_pts_ns"])
def test_container_pts_is_measured_from_the_media_without_an_index(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes], field: str
) -> None:
    """Read from the video itself, on that file's own media clock; PTS starts at zero."""
    clip = tmp_path / "front.mp4"
    clip.write_bytes(h264_video(frames=30))

    sensor, _ = run_checks(str(clip), alignment_fields=("eof_ns", field) if field == "edited_pts_ns" else (field,))

    assert sensor.num_samples == 30
    assert sensor.start_ns == 0
    assert sensor.timestamp_source is TimestampSource.CONTAINER_PTS
    assert sensor.time_axis == TimeAxis(field, media_clock(str(clip)))


def _index_for(video_bytes: bytes) -> IndexedVideo:
    """Build the index, metadata, and ``moov`` mp4-index would store for *video_bytes*.

    Parses the real boxes rather than hand-writing a row, so these tests go through the
    same arithmetic a manifest row did.
    """

    def _fetch(offset: int, length: int) -> bytes:
        return video_bytes[offset : offset + length]

    moov = get_moov_auto(len(video_bytes), _fetch)
    track = parse_video_track(moov)
    return IndexedVideo(
        Mp4FrameIndex.from_video_track(track), Mp4Metadata.from_video_track(track, ftyp_bytes=None), moov
    )


class _StubLookup:
    """An Mp4IndexLookup stand-in holding one prebuilt record, keyed by the path it covers.

    These tests are about which sensor ``run_checks`` chooses; the manifest read itself
    is covered in ``test_index_lookup``. ``media_size_bytes`` is recorded and not acted
    on, which is what lets these tests prove "the video was never opened" by deleting
    it -- the real guard needs the object there to size it. ``eof_ns`` stands in for
    what an index extension decodes from a recorder's own boxes; plain mp4-index output
    leaves it absent.
    """

    def __init__(self, covered: str, video_bytes: bytes, *, eof_ns: npt.NDArray[np.int64] | None = None) -> None:
        self._covered = covered
        video = _index_for(video_bytes)
        self._record = (
            video if eof_ns is None else attrs.evolve(video, frame_index=attrs.evolve(video.frame_index, eof_ns=eof_ns))
        )
        self.asked: list[str] = []
        self.sizes: list[int | None] = []

    def indexed_video_for(
        self,
        source: str,
        *,
        media_size_bytes: int | None,
    ) -> IndexedVideo | None:
        self.asked.append(source)
        self.sizes.append(media_size_bytes)
        if source != self._covered:
            return None
        return self._record


def _eof_ns(frames: int) -> npt.NDArray[np.int64]:
    """Return an end-of-frame clock on the recorder's epoch, one entry per frame."""
    return _SENSOR_EPOCH_NS + np.arange(frames, dtype=np.int64) * 33_333_333


def _opened(opened: list[str]) -> Callable[[BinaryIO], BinaryIO]:
    """Return a stream wrapper that records each stream opened, by name."""

    def _wrap(stream: BinaryIO) -> BinaryIO:
        opened.append(str(getattr(stream, "name", stream)))
        return stream

    return _wrap


def test_an_indexed_camera_is_measured_on_its_eof_clock_without_opening_the_video(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """The timeline comes from the index's EOF column; the file is deleted and nothing is opened."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    eof_ns = _eof_ns(30)
    lookup = _StubLookup(str(clip), video_bytes, eof_ns=eof_ns)
    clip.unlink()
    opened: list[str] = []

    sensor, _ = run_checks(str(clip), index_lookup=lookup, stream_wrapper=_opened(opened))

    assert sensor.num_samples == 30
    assert sensor.timestamp_source is TimestampSource.SENSOR
    assert sensor.time_axis == TimeAxis("eof_ns", "vehicle")
    assert (sensor.start_ns, sensor.end_ns) == (int(eof_ns[0]), int(eof_ns[-1]))
    assert lookup.asked == [str(clip)]
    assert opened == [], "an indexed camera opened its video"


def test_an_indexed_camera_refuses_to_read_a_frame(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """Timestamps come from the index; there are no bytes behind it to decode."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    lookup = _StubLookup(str(clip), video_bytes, eof_ns=_eof_ns(30))

    with open_sensor(str(clip), _camera(indexed=True), clock="vehicle", index_lookups=_lookups(lookup)) as sensor:
        batch = next(iter(sensor.iter_batches(5)))
        assert batch.sensor_timestamps_ns.tolist() == _eof_ns(5).tolist()
        with pytest.raises((ValueError, RuntimeError)):
            next(batch.frames())


@pytest.mark.parametrize("bframes", [0, 2])
def test_a_composed_camera_exposes_its_mp4_index(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes], bframes: int
) -> None:
    """Codec and reordering are reachable from the sensor itself, through its index."""
    clip = tmp_path / "front.mp4"
    clip.write_bytes(h264_video(frames=30, bframes=bframes))

    with open_sensor(str(clip), _camera(fields=("edited_pts_ns",)), clock="vehicle") as sensor:
        # The engine reads codec and reordering through the index's video, as it does here.
        video = getattr(sensor.index, "video", None)
        assert isinstance(video, IndexedVideo)
        assert video.metadata.codec_name == "h264"
        assert sensor.time_axis == sensor.source_time_axis, "the recipe hands the engine unmapped sensors"

    measured, _ = run_checks(str(clip), alignment_fields=("edited_pts_ns",))
    assert (measured.codec_name, measured.has_bframes) == ("h264", bool(bframes))


def test_an_indexed_eof_clock_that_steps_back_is_measured_not_refused(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """A recorder clock that runs backwards is the ordering metric's finding, not a reason to skip."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    eof_ns = _eof_ns(30)
    eof_ns[10], eof_ns[11] = eof_ns[11], eof_ns[10]

    sensor, verdicts = run_checks(str(clip), index_lookup=_StubLookup(str(clip), video_bytes, eof_ns=eof_ns))

    assert sensor.timestamp_source is TimestampSource.SENSOR
    assert verdicts[NAME_ORDERING].status is EvaluationStatus.FAIL


def test_an_indexed_camera_without_the_requested_clock_is_an_error(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """Plain mp4-index output has no EOF, and the row is current, so the video cannot supply one either."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    lookup = _StubLookup(str(clip), video_bytes)
    clip.unlink()

    with pytest.raises(ValueError, match=r"no complete camera timestamp column from \['eof_ns'\]"):
        run_checks(str(clip), index_lookup=lookup)


@pytest.mark.parametrize("field", ["pts_ns", "edited_pts_ns"])
def test_an_indexed_camera_falls_through_to_a_listed_container_clock(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    field: str,
) -> None:
    """The next listed field is read from the same row, still without opening the video."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    lookup = _StubLookup(str(clip), video_bytes)
    clip.unlink()

    sensor, _ = run_checks(str(clip), index_lookup=lookup, alignment_fields=("eof_ns", field))

    assert sensor.num_samples == 30
    assert sensor.timestamp_source is TimestampSource.CONTAINER_PTS
    assert sensor.time_axis == TimeAxis(field, media_clock(str(clip)))


def test_an_unindexed_camera_falls_back_to_opening_the_video(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """Only part of a dataset is ever indexed, so a miss has to stay an ordinary check."""
    covered = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    covered.write_bytes(video_bytes)
    other = tmp_path / "rear.mp4"
    other.write_bytes(h264_video(frames=20))
    opened: list[str] = []

    sensor, _ = run_checks(
        str(other),
        index_lookup=_StubLookup(str(covered), video_bytes),
        alignment_fields=_EOF_OR_PTS,
        stream_wrapper=_opened(opened),
    )

    assert sensor.num_samples == 20, "the fallback measured the index's video instead of this one"
    assert opened == [str(other)]


def test_an_index_miss_cannot_supply_a_recorded_clock(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """Without a row and without a container clock listed, there is nothing to measure."""
    covered = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    covered.write_bytes(video_bytes)
    other = tmp_path / "rear.mp4"
    other.write_bytes(h264_video(frames=20))

    with pytest.raises(ValueError, match="the mp4-index has no usable row"):
        run_checks(str(other), index_lookup=_StubLookup(str(covered), video_bytes))


@pytest.mark.parametrize("bframes", [0, 2])
def test_indexed_and_walked_container_pts_measure_identically(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    bframes: int,
) -> None:
    """The same clock read two ways must give the same timeline, bounds, and verdicts.

    The B-frame clip's ``ctts`` is one constant delay that its ``elst`` cancels exactly,
    so it exercises the edit list on both paths.
    """
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30, bframes=bframes)
    clip.write_bytes(video_bytes)

    walked, walked_verdicts = run_checks(str(clip), alignment_fields=("edited_pts_ns",))
    indexed, indexed_verdicts = run_checks(
        str(clip), index_lookup=_StubLookup(str(clip), video_bytes), alignment_fields=("edited_pts_ns",)
    )

    if bframes:
        offsets = _index_for(video_bytes).frame_index.composition_offset_ticks
        assert offsets is not None
        assert len(np.unique(offsets)) == 1, "the fixture is the uniform-offset case, not per-frame offsets"
        assert offsets[0] != 0
        assert indexed.has_bframes is True, "composition offsets are how the index sees reordering"
    assert indexed.timestamp_source is TimestampSource.CONTAINER_PTS
    # Outcomes compared through their verdicts: measurements are attrs classes with eq=False.
    assert attrs.evolve(indexed, outcomes={}) == attrs.evolve(walked, outcomes={})
    assert indexed_verdicts == walked_verdicts


@pytest.mark.parametrize("indexed", [False, True])
def test_edited_pts_measures_only_the_presented_frames_of_a_trimmed_video(
    tmp_path: pathlib.Path,
    indexed: bool,  # noqa: FBT001
) -> None:
    """A trim between keyframes keeps 12 lead-in samples for decoding; only the 31 presented frames are measured.

    ``pts_ns`` is the stored timeline and still measures every sample.
    """
    clip = tmp_path / "front.mp4"
    video_bytes = rf.lead_in_clip()
    clip.write_bytes(video_bytes)

    def _measure(field: str) -> SensorMeasurements:
        lookup = _StubLookup(str(clip), video_bytes) if indexed else None
        return run_checks(str(clip), alignment_fields=(field,), index_lookup=lookup)[0]

    edited, stored = _measure("edited_pts_ns"), _measure("pts_ns")

    assert (edited.num_samples, edited.start_ns) == (31, 0)
    assert stored.num_samples == 43


def test_edited_pts_selection_is_gathered_once(tmp_path: pathlib.Path) -> None:
    """Every batch shares one read-only gather of the presented frames' IDs and timeline."""
    clip = tmp_path / "front.mp4"
    clip.write_bytes(rf.lead_in_clip())

    with open_sensor(str(clip), _camera(fields=("edited_pts_ns",)), clock="vehicle") as sensor:
        index, axis = sensor.index, sensor.source_time_axis
        timeline, observation_ids = index.timestamps_ns(axis), index.observation_ids

        assert timeline is index.timestamps_ns(axis)
        assert observation_ids is index.observation_ids
        assert observation_ids.tolist() == list(range(12, 43))
        assert not timeline.flags.writeable
        assert not observation_ids.flags.writeable


def test_the_index_is_told_how_large_the_video_is_now(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
) -> None:
    """Without this the staleness guard has nothing to compare against and would never fire."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    lookup = _StubLookup(str(clip), video_bytes, eof_ns=_eof_ns(30))

    run_checks(str(clip), index_lookup=lookup)

    assert lookup.sizes == [len(video_bytes)]


def test_a_local_video_is_sized_without_being_read(tmp_path: pathlib.Path) -> None:
    """One ``os.stat``, which is the local arm of the guard's single metadata lookup."""
    clip = tmp_path / "front.mp4"
    clip.write_bytes(b"0123456789")

    assert observed_size_bytes(str(clip)) == 10


def test_a_video_that_cannot_be_sized_reports_nothing_rather_than_raising(tmp_path: pathlib.Path) -> None:
    """Being unable to decide is an answer: the caller reads the video, as it would with no index."""
    assert observed_size_bytes(str(tmp_path / "absent.mp4")) is None


@pytest.mark.parametrize("field", ["pts_ns", "edited_pts_ns"])
@pytest.mark.parametrize("indexed", [False, True])
def test_camera_timing_never_decodes_a_frame(
    tmp_path: pathlib.Path,
    h264_video: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    indexed: bool,  # noqa: FBT001
) -> None:
    """Both the media fallback and the index measure B-frame timing without opening a codec."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30, bframes=2)
    clip.write_bytes(video_bytes)

    def unexpected_codec(*_args: object, **_kwargs: object) -> None:
        pytest.fail("timestamp-only checks opened a video codec")

    codecs = SimpleNamespace(CodecContext=SimpleNamespace(create=unexpected_codec))
    monkeypatch.setattr("cosmos_curator.sensors.decoders.cpu_video.av", codecs)
    sensor, _ = run_checks(
        str(clip),
        alignment_fields=(field,),
        index_lookup=_StubLookup(str(clip), video_bytes) if indexed else None,
    )
    assert sensor.num_samples == len(_index_for(video_bytes).frame_index)
    assert sensor.timestamp_source is TimestampSource.CONTAINER_PTS


def test_index_count_mismatch_falls_back_to_media(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """An unusable manifest row still falls back to the explicitly allowed container clock."""
    clip = tmp_path / "front.mp4"
    video_bytes = h264_video(frames=30)
    clip.write_bytes(video_bytes)
    lookup = _StubLookup(str(clip), video_bytes)
    lookup._record = attrs.evolve(lookup._record, metadata=attrs.evolve(lookup._record.metadata, frame_count=31))
    opened: list[str] = []

    sensor, _ = run_checks(
        str(clip), alignment_fields=("edited_pts_ns",), index_lookup=lookup, stream_wrapper=_opened(opened)
    )

    assert sensor.num_samples == 30
    assert opened == [str(clip)]


def test_a_non_mp4_camera_is_refused_by_name(tmp_path: pathlib.Path) -> None:
    """A Matroska file has no moov box; the error says the container is the problem."""
    clip = tmp_path / "front.mkv"
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="matroska") as container:
        stream = container.add_stream("h264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for i in range(5):
            frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    clip.write_bytes(buffer.getvalue())

    with pytest.raises(ValueError, match="reads MP4/MOV files only"):
        run_checks(str(clip), alignment_fields=_EOF_OR_PTS)


def test_invalid_indexed_pts_is_rejected_before_measurement(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """An index row with non-integer timestamps is refused rather than measured."""
    clip = tmp_path / "front.mp4"
    lookup = _StubLookup(str(clip), h264_video(frames=30))
    index = lookup._record.frame_index
    lookup._record = attrs.evolve(
        lookup._record, frame_index=attrs.evolve(index, pts_ns=index.pts_ns.astype(np.float64))
    )

    with pytest.raises(ValueError, match="int64"):
        run_checks(str(clip), alignment_fields=("pts_ns",), index_lookup=lookup)
