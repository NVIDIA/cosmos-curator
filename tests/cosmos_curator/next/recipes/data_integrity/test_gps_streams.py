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

"""GPS streams measured end to end, from a synthetic LocationFix MCAP to a stream result."""

import io
import os
import pathlib
from collections.abc import Callable
from contextlib import closing
from typing import BinaryIO, cast

import numpy as np
import pytest
from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix
from mcap import reader as mcap_reader
from mcap import stream_reader as mcap_stream_reader
from mcap.writer import CompressionType, Writer

from cosmos_curator.next.recipes.data_integrity import store
from cosmos_curator.next.recipes.data_integrity.config import GpsConfig
from cosmos_curator.next.recipes.data_integrity.gps_streams import (
    RESAMPLED_FIX_SAMPLING_KEY,
    GpsIntegritySensor,
    _recorded_batches,
    measure_gps,
)
from cosmos_curator.next.recipes.data_integrity.report import render_text, report_to_dict
from cosmos_curator.next.recipes.data_integrity.session_runner import run_one_stream, run_session
from cosmos_curator.next.recipes.data_integrity.sources import run_checks
from cosmos_curator.next.recipes.data_integrity.store_cli import persist_run
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimestampSource
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data_integrity.identity import SELECTOR_MCAP_TOPIC
from cosmos_curator.sensors.data_integrity.instruments import (
    DEFAULT_THRESHOLDS,
    GPS_INSTRUMENTS,
    NAME_GAP,
    NAME_ORDERING,
)
from cosmos_curator.sensors.data_integrity.results import (
    SENSOR_TYPE_CAMERA,
    SENSOR_TYPE_GPS,
    CheckResult,
    CheckStatus,
    ExpectedHzSource,
    OverallStatus,
)
from tests.cosmos_curator.core.sensors.test_utils import GpsFix, location_fix_descriptor_set, write_location_fix_mcap

_SECOND = 1_000_000_000
_ORIGIN_NS = 9_552_949_023_997
_GPS = GpsConfig(globs=("recorder-*/gps.mcap",))


def _fixes(count: int = 20, *, skip: frozenset[int] = frozenset()) -> list[GpsFix]:
    """Build a healthy 1 Hz recording, optionally with some fixes left out."""
    return [
        GpsFix(log_time_ns=_ORIGIN_NS + i * _SECOND, latitude=37.4 + i * 1e-4) for i in range(count) if i not in skip
    ]


def _payload(tmp_path: pathlib.Path, fixes: list[GpsFix]) -> bytes:
    return write_location_fix_mcap(tmp_path / "gps.mcap", fixes).read_bytes()


def _statuses(results: list[CheckResult]) -> dict[str, CheckStatus]:
    return {result.name: result.status for result in results}


def test_a_healthy_recording_passes_the_timing_metrics_on_its_own_clock(tmp_path: pathlib.Path) -> None:
    """The four timing metrics, judged at the configured rate, on the payload timestamps."""
    results, info, resolved = measure_gps(
        io.BytesIO(_payload(tmp_path, _fixes())), gps=_GPS, thresholds=DEFAULT_THRESHOLDS
    )

    assert [result.name for result in results] == [spec.name for spec in GPS_INSTRUMENTS]
    assert all(result.status is CheckStatus.PASS for result in results)
    assert info.codec_name is None
    assert info.has_bframes is None
    assert info.num_samples == 20
    assert info.timestamp_source is TimestampSource.SENSOR
    assert (info.start_ns, info.end_ns) == (_ORIGIN_NS, _ORIGIN_NS + 19 * _SECOND)
    assert (resolved.expected_hz, resolved.expected_hz_source) == (1.0, ExpectedHzSource.USER)


def test_a_payload_clock_that_steps_backwards_fails_ordering(tmp_path: pathlib.Path) -> None:
    """Measured on the payload, so a step back is seen even though log_time is in order."""
    fixes = _fixes()
    fixes[5] = GpsFix(log_time_ns=fixes[5].log_time_ns, sensor_time_ns=fixes[3].log_time_ns)

    results, _, _ = measure_gps(io.BytesIO(_payload(tmp_path, fixes)), gps=_GPS, thresholds=DEFAULT_THRESHOLDS)

    assert _statuses(results)[NAME_ORDERING] is CheckStatus.FAIL


def test_a_clock_that_steps_back_in_both_timestamps_fails_ordering(tmp_path: pathlib.Path) -> None:
    """Read in written order, so a step back that log_time shares is not sorted away."""
    fixes = _fixes()
    fixes[4], fixes[5] = fixes[5], fixes[4]

    results, _, _ = measure_gps(io.BytesIO(_payload(tmp_path, fixes)), gps=_GPS, thresholds=DEFAULT_THRESHOLDS)

    assert _statuses(results)[NAME_ORDERING] is CheckStatus.FAIL


def test_gps_decoding_keeps_batches_order_duplicates_and_borrowed_source(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decoded fixes stay bounded and unsorted; closing a partial read retains the caller's stream."""
    monkeypatch.setattr("cosmos_curator.next.recipes.data_integrity.gps_streams._READ_BATCH_SIZE", 2)
    fixes = [GpsFix(log_time_ns=_ORIGIN_NS + i * _SECOND) for i in (3, 1, 1, 5, 4)]
    with io.BytesIO(_payload(tmp_path, fixes)) as source, McapContainer(source) as container:
        with closing(_recorded_batches(container, "/gps")) as batches:
            first = next(batches)
            assert first.sensor_timestamps_ns.tolist() == [fix.log_time_ns for fix in fixes[:2]]
            remaining = list(batches)
        assert [batch.sensor_timestamps_ns.tolist() for batch in remaining] == [
            [fix.log_time_ns for fix in fixes[2:4]],
            [fixes[4].log_time_ns],
        ]
        with closing(_recorded_batches(container, "/gps")) as batches:
            next(batches)
        assert not source.closed
        assert source.seek(0) == 0


@pytest.mark.parametrize("chunked", [False, True])
def test_topic_scan_keeps_interleaved_channels_in_recorded_order(chunked: bool) -> None:  # noqa: FBT001
    """A topic may span channels; neither channel grouping nor log-time sorting may hide a regression."""
    source = io.BytesIO()
    writer = Writer(source, use_chunking=chunked, chunk_size=1)
    writer.start()
    schema = writer.register_schema(
        name="foxglove.LocationFix", encoding="protobuf", data=location_fix_descriptor_set().SerializeToString()
    )
    channels = [writer.register_channel(topic="/gps", schema_id=schema, message_encoding="protobuf") for _ in range(2)]
    for i, seconds in enumerate((3, 1, 1, 5, 4)):
        fix = LocationFix(latitude=37.4, longitude=-122.0, altitude=10.0)
        fix.timestamp.seconds = seconds
        writer.add_message(
            channel_id=channels[i % 2], log_time=seconds * _SECOND, publish_time=0, data=fix.SerializeToString()
        )
    writer.finish()  # type: ignore[no-untyped-call]
    with McapContainer(source) as container:
        integrity = GpsIntegritySensor(_recorded_batches(container, "/gps"))
    assert integrity.timestamps_ns.tolist() == [i * _SECOND for i in (3, 1, 1, 5, 4)]
    assert (integrity.start_ns, integrity.end_ns) == (_SECOND, 5 * _SECOND)
    assert not source.closed


def test_a_resampled_split_clip_is_refused(tmp_path: pathlib.Path) -> None:
    """A clip's timestamps are its grid, so measuring them would verify the grid."""
    fixes = [
        GpsFix(
            log_time_ns=fix.log_time_ns, latitude=fix.latitude, metadata=((RESAMPLED_FIX_SAMPLING_KEY, "interpolate"),)
        )
        for fix in _fixes()
    ]

    with pytest.raises(ValueError, match="resampled fixes"):
        measure_gps(io.BytesIO(_payload(tmp_path, fixes)), gps=_GPS, thresholds=DEFAULT_THRESHOLDS)


def test_resampled_clip_rejection_decodes_only_the_first_chunk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject a resampling marker on the first fix before reading the rest of the topic."""
    fixes = [
        GpsFix(log_time_ns=fix.log_time_ns, metadata=((RESAMPLED_FIX_SAMPLING_KEY, "nearest"),)) for fix in _fixes()
    ]
    path = write_location_fix_mcap(tmp_path / "gps.mcap", fixes, chunk_size=1)
    decoded_chunks = 0
    real_breakup_chunk = mcap_stream_reader.breakup_chunk

    def counting_breakup_chunk(*args: object, **kwargs: object) -> object:
        nonlocal decoded_chunks
        decoded_chunks += 1
        return real_breakup_chunk(*args, **kwargs)  # type: ignore[arg-type]

    for module in (mcap_reader, mcap_stream_reader):
        monkeypatch.setattr(module, "breakup_chunk", counting_breakup_chunk)

    with pytest.raises(ValueError, match="resampled fixes"):
        measure_gps(io.BytesIO(path.read_bytes()), gps=_GPS, thresholds=DEFAULT_THRESHOLDS)
    assert decoded_chunks <= 2


def test_unrelated_fix_metadata_is_not_a_resampling_marker(tmp_path: pathlib.Path) -> None:
    """Only the split's own key marks a clip."""
    fixes = [GpsFix(log_time_ns=fix.log_time_ns, metadata=(("receiver", "ublox"),)) for fix in _fixes()]

    results, _, _ = measure_gps(io.BytesIO(_payload(tmp_path, fixes)), gps=_GPS, thresholds=DEFAULT_THRESHOLDS)

    assert _statuses(results)[NAME_ORDERING] is CheckStatus.PASS


def test_a_dropped_fix_fails_the_gap_metric(tmp_path: pathlib.Path) -> None:
    """A missing fix is a one-second hole at 1 Hz."""
    results, _, _ = measure_gps(
        io.BytesIO(_payload(tmp_path, _fixes(skip=frozenset({7})))), gps=_GPS, thresholds=DEFAULT_THRESHOLDS
    )

    assert _statuses(results)[NAME_GAP] is CheckStatus.FAIL


def test_the_configured_rate_is_what_the_cadence_is_judged_against(tmp_path: pathlib.Path) -> None:
    """A 1 Hz recording judged as 10 Hz is a recording missing nine fixes in ten."""
    results, _, resolved = measure_gps(
        io.BytesIO(_payload(tmp_path, _fixes())),
        gps=GpsConfig(globs=("gps.mcap",), expected_hz=10.0),
        thresholds=DEFAULT_THRESHOLDS,
    )

    assert resolved.expected_hz == 10.0
    assert _statuses(results)[NAME_GAP] is CheckStatus.FAIL


def test_an_empty_recording_is_an_error_rather_than_a_pass(tmp_path: pathlib.Path) -> None:
    """No fixes errors like a missing file, rather than passing on skipped checks."""
    write_location_fix_mcap(tmp_path / "gps.mcap", [])

    result = run_one_stream(
        str(tmp_path / "gps.mcap"),
        expected_hz=None,
        thresholds=DEFAULT_THRESHOLDS,
        batch_size=0,
        s3_profile_name=None,
        azure_profile_name="default",
        endpoint_url=None,
        gps=_GPS,
    )

    assert result.status is OverallStatus.ERROR
    assert result.error is not None
    assert "holds no GPS fixes" in result.error


def test_a_truncated_recording_reports_the_short_trailer(tmp_path: pathlib.Path) -> None:
    """Surface the malformed trailer and byte count in the stream error."""
    path = write_location_fix_mcap(tmp_path / "gps.mcap", _fixes())
    path.write_bytes(path.read_bytes()[:-1])

    result = run_one_stream(
        str(path),
        expected_hz=None,
        thresholds=DEFAULT_THRESHOLDS,
        batch_size=0,
        s3_profile_name=None,
        azure_profile_name="default",
        endpoint_url=None,
        gps=_GPS,
    )

    assert result.status is OverallStatus.ERROR
    assert result.error == "Truncated MCAP trailer: expected 8 closing bytes after the footer, got 7"


def _timestamps_only_batch(timestamps_ns: list[int]) -> GpsData:
    n = len(timestamps_ns)
    timeline = np.array(timestamps_ns, dtype=np.int64)
    return GpsData(
        clock="gps_receiver",
        align_timestamps_ns=timeline,
        sensor_timestamps_ns=timeline,
        latitude_deg=np.zeros(n),
        longitude_deg=np.zeros(n),
        altitude_m=np.zeros(n),
        position_valid=np.ones((n, 3), dtype=np.bool_),
    )


def test_the_adapter_streams_its_timeline_in_batches() -> None:
    """The adapter joins the read batches' payload timelines in file order and re-batches them on request."""
    sensor = GpsIntegritySensor(iter([_timestamps_only_batch([3, 1]), _timestamps_only_batch([2, 5, 4])]))

    assert [window.tolist() for window in sensor.stream_timestamps(2)] == [[3, 1], [2, 5], [4]]
    assert (sensor.start_ns, sensor.end_ns) == (1, 5)
    with pytest.raises(ValueError, match="batch_size"):
        list(sensor.stream_timestamps(-1))


def test_an_mcap_source_needs_a_gps_block_to_be_read(tmp_path: pathlib.Path) -> None:
    """Without a gps block nothing says which topic to read, so the stream errors."""
    path = write_location_fix_mcap(tmp_path / "gps.mcap", _fixes())

    with pytest.raises(ValueError, match="no gps block"):
        run_checks(str(path), expected_hz=None)


def test_run_checks_routes_an_mcap_source_to_gps(tmp_path: pathlib.Path) -> None:
    """GPS is routed before the camera rules, so an alignment field it lacks is no error."""
    path = write_location_fix_mcap(tmp_path / "gps.mcap", _fixes())

    results, info, _ = run_checks(str(path), expected_hz=30.0, alignment_fields=("eof_ns",), gps=_GPS)

    assert info.timestamp_source is TimestampSource.SENSOR
    assert all(result.status is CheckStatus.PASS for result in results)


class _CountingStream(io.BufferedIOBase):
    """Delegate to a seekable stream, counting the bytes read through it."""

    def __init__(self, inner: BinaryIO) -> None:
        self._inner = inner
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def read(self, size: int | None = -1, /) -> bytes:
        data = self._inner.read(-1 if size is None else size)
        self.bytes_read += len(data)
        return data

    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        return self._inner.seek(offset, whence)

    def tell(self) -> int:
        return self._inner.tell()


def test_run_checks_reads_a_gps_recording_in_one_pass(tmp_path: pathlib.Path) -> None:
    """The recording is streamed once; the resampled-clip probe reads only its first fix."""
    path = tmp_path / "gps.mcap"
    with path.open("wb") as out_file:
        writer = Writer(out_file, compression=CompressionType.NONE, chunk_size=256 * 1024)
        writer.start(library="test")
        gps_schema = writer.register_schema(
            name="foxglove.LocationFix",
            encoding="protobuf",
            data=location_fix_descriptor_set().SerializeToString(),
        )
        gps_channel = writer.register_channel(schema_id=gps_schema, topic="/gps", message_encoding="protobuf")
        blob_schema = writer.register_schema(name="blob", encoding="", data=b"")
        blob_channel = writer.register_channel(schema_id=blob_schema, topic="/lidar", message_encoding="")
        for fix in _fixes():
            message = LocationFix(latitude=fix.latitude, longitude=fix.longitude, altitude=fix.altitude)
            message.timestamp.seconds, message.timestamp.nanos = divmod(fix.log_time_ns, _SECOND)
            data = message.SerializeToString()
            writer.add_message(channel_id=gps_channel, log_time=fix.log_time_ns, data=data, publish_time=0)
        for i in range(160):
            log_time = _ORIGIN_NS + 20 * _SECOND + i
            writer.add_message(channel_id=blob_channel, log_time=log_time, data=os.urandom(64 * 1024), publish_time=0)
        writer.finish()  # type: ignore[no-untyped-call]
    streams: list[_CountingStream] = []

    def _count(stream: BinaryIO) -> BinaryIO:
        streams.append(_CountingStream(stream))
        return cast("BinaryIO", streams[-1])

    results, _, _ = run_checks(str(path), expected_hz=None, gps=_GPS, stream_wrapper=_count)

    assert all(result.status is CheckStatus.PASS for result in results)
    assert sum(stream.bytes_read for stream in streams) < path.stat().st_size * 5 // 4


def test_a_session_measures_its_gps_keyed_by_topic(tmp_path: pathlib.Path) -> None:
    """The GPS stream is keyed by its topic, and judged alone it gives the session nothing to compare."""
    write_location_fix_mcap(tmp_path / "recorder-00" / "gps.mcap", _fixes())
    write_location_fix_mcap(tmp_path / "recorder-00" / "imu.mcap", _fixes(), topic="/imu")

    report = run_session(str(tmp_path), gps=_GPS)

    (stream,) = report.streams
    assert stream.source.endswith("recorder-00/gps.mcap")
    assert stream.status is OverallStatus.PASS
    assert (stream.selector_type, stream.selector_value, stream.sensor_type) == (
        SELECTOR_MCAP_TOPIC,
        "/gps",
        SENSOR_TYPE_GPS,
    )
    assert all(result.status is CheckStatus.SKIPPED for result in report.metrics)


def test_an_unreadable_gps_stream_is_an_error_keyed_like_a_success(tmp_path: pathlib.Path) -> None:
    """A failure has to carry the selector a success would, or the two rows never meet in the store."""
    path = tmp_path / "gps.mcap"
    path.write_bytes(b"not an mcap")

    result = run_one_stream(
        str(path),
        expected_hz=None,
        thresholds=DEFAULT_THRESHOLDS,
        batch_size=0,
        s3_profile_name=None,
        azure_profile_name="default",
        endpoint_url=None,
        gps=_GPS,
    )

    assert result.status is OverallStatus.ERROR
    assert (result.selector_type, result.selector_value, result.sensor_type) == (
        SELECTOR_MCAP_TOPIC,
        "/gps",
        SENSOR_TYPE_GPS,
    )


def test_a_session_missing_its_gps_reports_it_as_an_errored_gps_stream(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """A failed GPS conversion leaves no file to match; the session must not pass on its cameras alone."""
    (tmp_path / "recorder-00").mkdir()
    (tmp_path / "recorder-00" / "front.mp4").write_bytes(h264_video())

    report = run_session(str(tmp_path), gps=_GPS, alignment_fields=("eof_ns", "edited_pts_ns"))

    camera, gps = report.streams
    assert camera.status is OverallStatus.PASS
    assert gps.status is OverallStatus.ERROR
    assert gps.source == f"{tmp_path}/recorder-*/gps.mcap"
    assert gps.error is not None
    assert "no GPS recording matched gps.globs (recorder-*/gps.mcap)" in gps.error
    assert (gps.selector_type, gps.selector_value, gps.sensor_type) == (SELECTOR_MCAP_TOPIC, "/gps", SENSOR_TYPE_GPS)
    assert report.status is OverallStatus.ERROR


def test_a_session_with_no_gps_block_never_reports_gps_missing(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """Without ``gps:``, a camera-only session stays camera-only."""
    (tmp_path / "front.mp4").write_bytes(h264_video())

    (stream,) = run_session(str(tmp_path), alignment_fields=("eof_ns", "edited_pts_ns")).streams

    assert stream.sensor_type == SENSOR_TYPE_CAMERA


def test_reports_name_a_gps_stream_by_its_topic(tmp_path: pathlib.Path) -> None:
    """A GPS stream shows its topic where a camera shows its codec."""
    write_location_fix_mcap(tmp_path / "recorder-00" / "gps.mcap", _fixes())
    report = run_session(str(tmp_path), gps=_GPS)

    assert "sensor: gps   topic: /gps" in render_text(report)
    assert "codec: None" not in render_text(report)
    (stream,) = report_to_dict(report)["streams"]  # type: ignore[misc]
    assert (stream["sensor_type"], stream["selector_type"], stream["selector_value"]) == (
        SENSOR_TYPE_GPS,
        SELECTOR_MCAP_TOPIC,
        "/gps",
    )


def test_a_gps_stream_persists_beside_the_cameras_with_no_schema_change(
    tmp_path: pathlib.Path, store_root: str
) -> None:
    """Video-only columns stay null, the topic is the selector, and every GPS verdict is stored."""
    session = tmp_path / "session"
    write_location_fix_mcap(session / "recorder-00" / "gps.mcap", _fixes())
    report = run_session(str(session), gps=_GPS)

    persist_run(
        store_root,
        report.streams,
        session_path=str(session),
        thresholds=DEFAULT_THRESHOLDS,
        tool="di",
        session_metrics=report.metrics,
    )

    (row,) = store.read_streams(store_root)
    assert (row["selector_type"], row["selector_value"]) == (SELECTOR_MCAP_TOPIC, "/gps")
    assert (row["codec_name"], row["has_bframes"]) == (None, None)
    assert row["timestamp_source"] == TimestampSource.SENSOR.value
    evaluations = store.read_evaluations(store_root)
    assert sorted(str(evaluation["metric_name"]) for evaluation in evaluations) == sorted(
        spec.name for spec in GPS_INSTRUMENTS
    )
