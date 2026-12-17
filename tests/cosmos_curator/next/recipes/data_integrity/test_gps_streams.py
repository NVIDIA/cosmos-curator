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

"""GPS sensors measured end to end, from a synthetic LocationFix MCAP to a session result."""

import io
import os
import pathlib
from collections.abc import Callable, Mapping
from typing import BinaryIO, cast

import pytest
from foxglove_schemas_protobuf.LocationFix_pb2 import LocationFix
from mcap import reader as mcap_reader
from mcap import stream_reader as mcap_stream_reader
from mcap.writer import CompressionType, Writer

from cosmos_curator.next.recipes.data_integrity import reevaluate, store
from cosmos_curator.next.recipes.data_integrity.config import ResolvedDataIntegrityConfig, SensorConfig
from cosmos_curator.next.recipes.data_integrity.gps_streams import (
    DEFAULT_GPS_CLOCK,
    GPS_TIMESTAMP_FIELD,
    RESAMPLED_FIX_SAMPLING_KEY,
    gps_sensor,
)
from cosmos_curator.next.recipes.data_integrity.report import render_text, report_to_dict
from cosmos_curator.next.recipes.data_integrity.session_runner import (
    SessionInputs,
    SessionResult,
    measure_session,
    run_session,
)
from cosmos_curator.next.recipes.data_integrity.sources import open_sensor
from cosmos_curator.next.recipes.data_integrity.store_cli import persist_run
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.contracts import TimeAxis, TimestampSource
from cosmos_curator.sensors.data_integrity.evaluation import EvaluationResult, EvaluationStatus
from cosmos_curator.sensors.data_integrity.identity import SELECTOR_MCAP_TOPIC
from cosmos_curator.sensors.data_integrity.instruments import (
    NAME_GAP,
    NAME_GPS_INVALID_POSITION,
    NAME_GPS_MAX_SPEED,
    NAME_ORDERING,
    Thresholds,
    instrument,
)
from cosmos_curator.sensors.data_integrity.metrics import GpsInvalidPositionMeasurement, GpsMaxSpeedMeasurement
from cosmos_curator.sensors.data_integrity.results import (
    SENSOR_TYPE_CAMERA,
    SENSOR_TYPE_GPS,
    ExpectedHzSource,
    OverallStatus,
    SensorMeasurements,
)
from tests.cosmos_curator.core.sensors.test_utils import GpsFix, location_fix_descriptor_set, write_location_fix_mcap
from tests.cosmos_curator.next.recipes.data_integrity._engine_fixtures import (
    GPS_METRICS,
    GPS_POSITION_METRICS,
    measure,
    resolved_config,
)

_SECOND = 1_000_000_000
_ORIGIN_NS = 9_552_949_023_997
_GPS_SPECS = tuple(instrument(name) for name in GPS_METRICS)
_GPS_POSITION_SPECS = tuple(instrument(name) for name in GPS_POSITION_METRICS)


def _gps_sensor_config(expected_hz: float = 1.0) -> SensorConfig:
    return SensorConfig.model_validate(
        {
            "type": "gps",
            "source": "gps_files",
            "expected_hz": expected_hz,
            "container": {"kind": "mcap", "topic": "/gps"},
        }
    )


def _measure(
    path: pathlib.Path, *, expected_hz: float = 1.0, **kwargs: object
) -> tuple[SensorMeasurements, dict[str, EvaluationResult]]:
    return measure(str(path), _gps_sensor_config(expected_hz), _GPS_SPECS, clock=DEFAULT_GPS_CLOCK, **kwargs)


def _gps_config(session: pathlib.Path, **checks: object) -> ResolvedDataIntegrityConfig:
    return resolved_config(str(session), **{"gps_glob": "recorder-*/gps.mcap", "cameras": False, **checks})


def _one_session(path: pathlib.Path) -> SessionResult:
    """Measure *path* as the session's one GPS input."""
    return measure_session(str(path.parent), SessionInputs(files={"gps": str(path)}), _gps_config(path.parent))


def _statuses(verdicts: Mapping[str, EvaluationResult]) -> dict[str, EvaluationStatus]:
    return {name: verdict.status for name, verdict in verdicts.items()}


def _timeline(container: McapContainer, batch_size: int = 2) -> list[list[int]]:
    return [batch.sensor_timestamps_ns.tolist() for batch in gps_sensor(container, "/gps").iter_batches(batch_size)]


def _fixes(count: int = 20, *, skip: frozenset[int] = frozenset()) -> list[GpsFix]:
    """Build a healthy 1 Hz recording, optionally with some fixes left out."""
    return [
        GpsFix(log_time_ns=_ORIGIN_NS + i * _SECOND, latitude=37.4 + i * 1e-4) for i in range(count) if i not in skip
    ]


def _payload(tmp_path: pathlib.Path, fixes: list[GpsFix]) -> pathlib.Path:
    return write_location_fix_mcap(tmp_path / "gps.mcap", fixes)


def test_a_healthy_recording_passes_the_timing_metrics_on_its_own_clock(tmp_path: pathlib.Path) -> None:
    """The four timing metrics, judged at the configured rate, on the receiver's payload timestamps."""
    sensor, verdicts = _measure(_payload(tmp_path, _fixes()))

    assert list(verdicts) == GPS_METRICS
    assert set(_statuses(verdicts).values()) == {EvaluationStatus.PASS}
    assert (sensor.codec_name, sensor.has_bframes) == (None, None)
    assert sensor.num_samples == 20
    assert sensor.timestamp_source is TimestampSource.SENSOR
    assert sensor.time_axis == TimeAxis(GPS_TIMESTAMP_FIELD, DEFAULT_GPS_CLOCK)
    assert (sensor.start_ns, sensor.end_ns) == (_ORIGIN_NS, _ORIGIN_NS + 19 * _SECOND)
    assert (sensor.expected_hz, sensor.expected_hz_source) == (1.0, ExpectedHzSource.USER)


def test_a_payload_clock_that_steps_backwards_fails_ordering(tmp_path: pathlib.Path) -> None:
    """Measured on the payload, so a step back is seen even though log_time is in order."""
    fixes = _fixes()
    fixes[5] = GpsFix(log_time_ns=fixes[5].log_time_ns, sensor_time_ns=fixes[3].log_time_ns)

    _, verdicts = _measure(_payload(tmp_path, fixes))

    assert verdicts[NAME_ORDERING].status is EvaluationStatus.FAIL


def test_a_clock_that_steps_back_in_both_timestamps_fails_ordering(tmp_path: pathlib.Path) -> None:
    """Read in recorded order, so a step back that log_time shares is not sorted away."""
    fixes = _fixes()
    fixes[4], fixes[5] = fixes[5], fixes[4]

    _, verdicts = _measure(_payload(tmp_path, fixes))

    assert verdicts[NAME_ORDERING].status is EvaluationStatus.FAIL


def test_gps_sensor_keeps_batches_order_duplicates_and_borrowed_source(tmp_path: pathlib.Path) -> None:
    """Decoded fixes stay bounded and unsorted; an early stop leaves the caller's stream open."""
    fixes = [GpsFix(log_time_ns=_ORIGIN_NS + i * _SECOND) for i in (3, 1, 1, 5, 4)]
    with io.BytesIO(_payload(tmp_path, fixes).read_bytes()) as source, McapContainer(source) as container:
        assert _timeline(container) == [
            [fix.log_time_ns for fix in fixes[:2]],
            [fix.log_time_ns for fix in fixes[2:4]],
            [fixes[4].log_time_ns],
        ]
        batches = gps_sensor(container, "/gps").iter_batches(2)
        next(batches)
        batches.close()
        assert not source.closed
        assert source.seek(0) == 0


def test_gps_sensor_is_scan_only_and_unmapped(tmp_path: pathlib.Path) -> None:
    """No index, so it reads in recording order; unmapped, so the engine checks its own clock."""
    with McapContainer(io.BytesIO(_payload(tmp_path, _fixes()).read_bytes())) as container:
        sensor = gps_sensor(container, "/gps", clock="receiver")
        assert sensor.index is None
        assert sensor.time_axis == sensor.source_time_axis == TimeAxis(GPS_TIMESTAMP_FIELD, "receiver")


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
        timeline = [t for batch in _timeline(container) for t in batch]
    assert timeline == [i * _SECOND for i in (3, 1, 1, 5, 4)]
    assert not source.closed


def test_an_empty_topic_yields_no_batches(tmp_path: pathlib.Path) -> None:
    """No fixes is no batches; the engine then refuses it as holding no samples."""
    with McapContainer(io.BytesIO(write_location_fix_mcap(tmp_path / "gps.mcap", []).read_bytes())) as container:
        assert _timeline(container) == []


def test_a_resampled_split_clip_is_refused(tmp_path: pathlib.Path) -> None:
    """A clip's timestamps are its grid, so measuring them would verify the grid."""
    fixes = [
        GpsFix(
            log_time_ns=fix.log_time_ns, latitude=fix.latitude, metadata=((RESAMPLED_FIX_SAMPLING_KEY, "interpolate"),)
        )
        for fix in _fixes()
    ]

    with pytest.raises(ValueError, match="resampled fixes"):
        _measure(_payload(tmp_path, fixes))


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
        _measure(path)
    assert decoded_chunks <= 2


def test_unrelated_fix_metadata_is_not_a_resampling_marker(tmp_path: pathlib.Path) -> None:
    """Only the split's own key marks a clip."""
    fixes = [GpsFix(log_time_ns=fix.log_time_ns, metadata=(("receiver", "ublox"),)) for fix in _fixes()]

    _, verdicts = _measure(_payload(tmp_path, fixes))

    assert verdicts[NAME_ORDERING].status is EvaluationStatus.PASS


def _write_topic(path: pathlib.Path, schemas: list[tuple[str, bytes]]) -> pathlib.Path:
    """Write one LocationFix per schema on /gps, each on its own channel and schema."""
    with path.open("wb") as out:
        writer = Writer(out)
        writer.start()
        for i, (name, data) in enumerate(schemas):
            schema = writer.register_schema(name=name, encoding="protobuf", data=data)
            channel = writer.register_channel(topic="/gps", schema_id=schema, message_encoding="protobuf")
            fix = LocationFix(latitude=37.4)
            fix.timestamp.seconds = i + 1
            writer.add_message(
                channel_id=channel, log_time=(i + 1) * _SECOND, publish_time=0, data=fix.SerializeToString()
            )
        writer.finish()  # type: ignore[no-untyped-call]
    return path


def test_a_topic_that_changes_schema_is_refused(tmp_path: pathlib.Path) -> None:
    """Decoding the rest under the first schema would be wrong."""
    descriptor = location_fix_descriptor_set().SerializeToString()
    path = _write_topic(tmp_path / "gps.mcap", [("foxglove.LocationFix", descriptor), ("foxglove.LocationFix", b"")])

    with pytest.raises(ValueError, match="changed protobuf schema"):
        _measure(path)


def test_a_topic_that_is_not_location_fix_is_refused(tmp_path: pathlib.Path) -> None:
    """Another message type on /gps is not GPS."""
    path = _write_topic(tmp_path / "gps.mcap", [("other.Message", location_fix_descriptor_set().SerializeToString())])

    with pytest.raises(ValueError, match=r"expected MCAP schema 'foxglove\.LocationFix'"):
        _measure(path)


def test_a_dropped_fix_fails_the_gap_metric(tmp_path: pathlib.Path) -> None:
    """A missing fix is a one-second hole at 1 Hz."""
    _, verdicts = _measure(_payload(tmp_path, _fixes(skip=frozenset({7}))))

    assert verdicts[NAME_GAP].status is EvaluationStatus.FAIL


def test_the_configured_rate_is_what_the_cadence_is_judged_against(tmp_path: pathlib.Path) -> None:
    """A 1 Hz recording judged as 10 Hz is a recording missing nine fixes in ten."""
    sensor, verdicts = _measure(_payload(tmp_path, _fixes()), expected_hz=10.0)

    assert sensor.expected_hz == 10.0
    assert verdicts[NAME_GAP].status is EvaluationStatus.FAIL


def test_an_empty_recording_leaves_the_session_incomplete(tmp_path: pathlib.Path) -> None:
    """No fixes is not a pass on skipped checks."""
    result = _one_session(write_location_fix_mcap(tmp_path / "gps.mcap", []))

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error is not None
    assert "holds no samples" in result.error


def test_a_truncated_recording_is_incomplete_with_the_short_trailer(tmp_path: pathlib.Path) -> None:
    """Surface the malformed trailer and byte count in the session error."""
    path = write_location_fix_mcap(tmp_path / "gps.mcap", _fixes())
    path.write_bytes(path.read_bytes()[:-1])

    result = _one_session(path)

    assert result.status is OverallStatus.INCOMPLETE
    assert result.error == "Truncated MCAP trailer: expected 8 closing bytes after the footer, got 7"


def test_an_unreadable_recording_leaves_the_session_incomplete(tmp_path: pathlib.Path) -> None:
    """A file that is not MCAP at all is a session not measured through."""
    path = tmp_path / "gps.mcap"
    path.write_bytes(b"not an mcap")

    result = _one_session(path)

    assert result.status is OverallStatus.INCOMPLETE
    assert result.measurements is None


def test_only_the_declared_metrics_run(tmp_path: pathlib.Path) -> None:
    """Nothing runs unless declared: one metric declared is one metric reported."""
    _, verdicts = measure(str(_payload(tmp_path, _fixes())), _gps_sensor_config(), (instrument(NAME_ORDERING),))
    assert list(verdicts) == [NAME_ORDERING]


def test_open_sensor_composes_a_gps_sensor_on_the_declared_clock(tmp_path: pathlib.Path) -> None:
    """The recipe opens the file and hands back a sensor reading GpsData batches in recorded order."""
    with open_sensor(str(_payload(tmp_path, _fixes())), _gps_sensor_config(), clock="gps") as sensor:
        assert sensor.source_time_axis == TimeAxis(GPS_TIMESTAMP_FIELD, "gps")
        assert [len(batch.sensor_timestamps_ns) for batch in sensor.iter_batches(8)] == [8, 8, 4]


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


def test_a_gps_recording_is_read_in_one_pass(tmp_path: pathlib.Path) -> None:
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

    _, verdicts = _measure(path, stream_wrapper=_count)

    assert set(_statuses(verdicts).values()) == {EvaluationStatus.PASS}
    assert sum(stream.bytes_read for stream in streams) < path.stat().st_size * 5 // 4


def test_a_session_measures_its_gps_alone(tmp_path: pathlib.Path) -> None:
    """One GPS input on its own clock, with no group to compare."""
    write_location_fix_mcap(tmp_path / "recorder-00" / "gps.mcap", _fixes())
    write_location_fix_mcap(tmp_path / "recorder-00" / "imu.mcap", _fixes(), topic="/imu")

    result = run_session(str(tmp_path), _gps_config(tmp_path))

    assert result.status is OverallStatus.PASS
    assert result.inputs.files["gps"].endswith("recorder-00/gps.mcap")
    assert result.measurements is not None
    (gps,) = result.measurements.sensors.values()
    assert gps.sensor_type == SENSOR_TYPE_GPS
    assert result.measurements.groups == {}


def test_a_session_missing_its_gps_is_incomplete(tmp_path: pathlib.Path, h264_video: Callable[..., bytes]) -> None:
    """A failed GPS conversion leaves no file to match; the session must not pass on its cameras alone."""
    (tmp_path / "recorder-00").mkdir()
    (tmp_path / "recorder-00" / "front.mp4").write_bytes(h264_video())

    result = run_session(str(tmp_path), resolved_config(str(tmp_path), gps_glob="recorder-*/gps.mcap"))

    assert result.inputs.unresolved == {"gps": "missing"}
    assert result.status is OverallStatus.INCOMPLETE
    assert result.measurements is None
    assert result.error is not None
    assert "sensor 'gps': missing" in result.error


def test_a_session_with_no_gps_sensor_never_reports_gps_missing(
    tmp_path: pathlib.Path, h264_video: Callable[..., bytes]
) -> None:
    """Without a GPS sensor, a camera-only session stays camera-only."""
    (tmp_path / "front.mp4").write_bytes(h264_video())

    result = run_session(str(tmp_path), resolved_config(str(tmp_path), timestamp_fields=("edited_pts_ns",)))

    assert result.measurements is not None
    assert [sensor.sensor_type for sensor in result.measurements.sensors.values()] == [SENSOR_TYPE_CAMERA]


def test_reports_show_a_gps_sensor_by_its_kind(tmp_path: pathlib.Path) -> None:
    """A GPS sensor shows its kind where a camera shows its codec."""
    write_location_fix_mcap(tmp_path / "recorder-00" / "gps.mcap", _fixes())
    result = run_session(str(tmp_path), _gps_config(tmp_path))

    text = render_text(result)
    assert "  sensor: gps   num_samples: 20" in text
    assert "codec: None" not in text
    (sensor,) = cast("list[dict[str, object]]", report_to_dict(result)["sensors"])
    assert (sensor["sensor_type"], sensor["codec_name"]) == (SENSOR_TYPE_GPS, None)


def test_a_gps_sensor_persists_keyed_by_its_topic(tmp_path: pathlib.Path, store_root: str) -> None:
    """Video-only columns stay null, the topic is the selector, and every GPS verdict is stored."""
    session = tmp_path / "session"
    write_location_fix_mcap(session / "recorder-00" / "gps.mcap", _fixes())
    config = _gps_config(session)
    result = run_session(str(session), config)

    persist_run(store_root, result, config=config, tool="di")

    (row,) = store.read_streams(store_root)
    assert (row["selector_type"], row["selector_value"], row["sensor_name"]) == (SELECTOR_MCAP_TOPIC, "/gps", "gps")
    assert (row["codec_name"], row["has_bframes"]) == (None, None)
    assert row["timestamp_source"] == TimestampSource.SENSOR.value
    evaluations = store.read_evaluations(store_root)
    assert sorted(str(evaluation["metric_name"]) for evaluation in evaluations) == sorted(GPS_METRICS)


def _measure_positions(path: pathlib.Path, **kwargs: object) -> tuple[SensorMeasurements, dict[str, EvaluationResult]]:
    return measure(str(path), _gps_sensor_config(), _GPS_POSITION_SPECS, clock=DEFAULT_GPS_CLOCK, **kwargs)


def _teleport(fixes: list[GpsFix], index: int) -> None:
    """Move one fix a degree of latitude (about 111 km) away from its neighbours."""
    fixes[index] = GpsFix(log_time_ns=fixes[index].log_time_ns, latitude=fixes[index].latitude + 1.0)


def test_a_healthy_recording_passes_the_position_metrics(tmp_path: pathlib.Path) -> None:
    """Fixes about 11 m apart at 1 Hz are valid and well under the speed limit."""
    sensor, verdicts = _measure_positions(_payload(tmp_path, _fixes()))

    assert _statuses(verdicts) == dict.fromkeys(GPS_POSITION_METRICS, EvaluationStatus.PASS)
    speed = cast("GpsMaxSpeedMeasurement", sensor.outcomes[NAME_GPS_MAX_SPEED])
    assert speed.num_pairs == 19
    assert speed.max_speed_m_s == pytest.approx(11.1, abs=0.1)


def test_a_position_jump_fails_the_speed_metric_across_a_batch_boundary(tmp_path: pathlib.Path) -> None:
    """A fix 111 km from its neighbours is caught whichever batch it lands in."""
    fixes = _fixes()
    _teleport(fixes, 4)

    sensor, verdicts = _measure_positions(_payload(tmp_path, fixes), batch_size=4)

    assert verdicts[NAME_GPS_MAX_SPEED].status is EvaluationStatus.FAIL
    assert verdicts[NAME_GPS_INVALID_POSITION].status is EvaluationStatus.PASS
    speed = cast("GpsMaxSpeedMeasurement", sensor.outcomes[NAME_GPS_MAX_SPEED])
    assert (speed.max_speed_index, speed.max_speed_interval_ns) == (4, _SECOND)
    assert speed.max_speed_m_s > 100_000
    assert "over 1000.000 ms, 19 pairs" in verdicts[NAME_GPS_MAX_SPEED].reason


def test_an_unusable_fix_fails_the_position_metric_without_being_a_jump(tmp_path: pathlib.Path) -> None:
    """A (0, 0) fix is an invalid position, and is skipped when speeds are compared."""
    fixes = _fixes()
    fixes[7] = GpsFix(log_time_ns=fixes[7].log_time_ns, latitude=0.0, longitude=0.0)

    sensor, verdicts = _measure_positions(_payload(tmp_path, fixes))

    assert verdicts[NAME_GPS_INVALID_POSITION].status is EvaluationStatus.FAIL
    assert verdicts[NAME_GPS_MAX_SPEED].status is EvaluationStatus.PASS
    invalid = cast("GpsInvalidPositionMeasurement", sensor.outcomes[NAME_GPS_INVALID_POSITION])
    assert (invalid.num_invalid, invalid.num_null_island, invalid.first_invalid_index) == (1, 1, 7)
    assert invalid.num_invalid_horizontal == 1


def test_a_stored_speed_is_re_judged_under_a_new_limit_without_a_rerun(tmp_path: pathlib.Path, store_root: str) -> None:
    """The limit is policy: a looser one passes the stored measurement, with the recording never reopened."""
    session = tmp_path / "session"
    fixes = _fixes()
    _teleport(fixes, 4)
    recording = write_location_fix_mcap(session / "recorder-00" / "gps.mcap", fixes)
    config = _gps_config(session, gps_metrics=[*GPS_METRICS, *GPS_POSITION_METRICS])
    result = run_session(str(session), config)
    assert result.status is OverallStatus.FAIL
    persist_run(store_root, result, config=config, tool="di")
    recording.unlink()

    loose = Thresholds(max_gps_speed_m_s=200_000.0)
    reevaluate.reevaluate(store_root, thresholds=loose)

    verdicts = {
        str(row["policy_id"]): row["check_status"]
        for row in store.read_evaluations(store_root, latest=False)
        if row["metric_name"] == NAME_GPS_MAX_SPEED
    }
    assert verdicts == {store.policy_id(Thresholds()): "FAIL", store.policy_id(loose): "PASS"}


def test_a_speed_with_no_usable_pair_stays_skipped_through_the_store(tmp_path: pathlib.Path, store_root: str) -> None:
    """Every fix at (0, 0): the position metric fails, and the speed is stored undefined and re-judged as skipped."""
    session = tmp_path / "session"
    fixes = [GpsFix(log_time_ns=fix.log_time_ns, latitude=0.0, longitude=0.0) for fix in _fixes()]
    write_location_fix_mcap(session / "recorder-00" / "gps.mcap", fixes)
    config = _gps_config(session, gps_metrics=GPS_POSITION_METRICS)
    result = run_session(str(session), config)
    assert result.status is OverallStatus.FAIL
    persist_run(store_root, result, config=config, tool="di")

    loose = Thresholds(max_gps_speed_m_s=200_000.0)
    reevaluate.reevaluate(store_root, thresholds=loose)

    verdicts = {
        str(row["metric_name"]): (row["check_status"], row["reason"])
        for row in store.read_evaluations(store_root, latest=False)
        if row["policy_id"] == store.policy_id(loose)
    }
    assert verdicts[NAME_GPS_MAX_SPEED] == (
        "SKIPPED",
        "measurement undefined (no two usable fixes with advancing time among 20 fixes)",
    )
    assert verdicts[NAME_GPS_INVALID_POSITION][0] == "FAIL"


def test_position_metrics_are_added_to_a_store_written_without_them(tmp_path: pathlib.Path, store_root: str) -> None:
    """The position tables are new datasets, so a store holding only timing rows takes them and still rolls up."""
    session = tmp_path / "session"
    write_location_fix_mcap(session / "recorder-00" / "gps.mcap", _fixes())
    timing_only = _gps_config(session)
    persist_run(store_root, run_session(str(session), timing_only), config=timing_only, tool="di")
    assert not store.read_measurements(store_root, NAME_GPS_MAX_SPEED)

    with_positions = _gps_config(session, gps_metrics=[*GPS_METRICS, *GPS_POSITION_METRICS])
    persist_run(store_root, run_session(str(session), with_positions), config=with_positions, tool="di")

    (speed,) = store.read_measurements(store_root, NAME_GPS_MAX_SPEED)
    assert speed["num_pairs"] == 19
    stored = {str(row["metric_name"]) for row in store.read_evaluations(store_root)}
    assert stored == {*GPS_METRICS, *GPS_POSITION_METRICS}
    assert store.session_rollup(store_root)["status"] == "PASS"
