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

"""Fixtures for ``multimodal-split`` processing tests."""

import io
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import lance
import numpy as np
import pyarrow as pa
import pytest
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory, timestamp_pb2
from mcap.exceptions import McapError
from mcap.writer import CompressionType
from mcap.writer import Writer as McapWriter

from cosmos_curator.next.recipes.mp4_index.config import ResolvedMp4IndexConfig
from cosmos_curator.next.recipes.mp4_index.contracts import VIDEO_MANIFEST_SCHEMA, make_video_id
from cosmos_curator.next.recipes.mp4_index.processing import process_one_video
from cosmos_curator.next.recipes.multimodal_split import processing
from cosmos_curator.next.recipes.multimodal_split.config import ResolvedMultimodalSplitConfig
from cosmos_curator.next.recipes.multimodal_split.contracts import SENSOR_OUTCOME_SCHEMA
from cosmos_curator.next.recipes.multimodal_split.output_index import (
    find_output_index,
    index_descriptor,
    prepare_output_index,
)
from cosmos_curator.next.recipes.multimodal_split.plan import PLANNING_RESULT_SCHEMA, group_episode_plans, span_planner
from cosmos_curator.next.recipes.multimodal_split.publication import (
    ASSEMBLY_RESULT_SCHEMA,
    assemble_sensor_outcomes,
)
from cosmos_curator.next.recipes.multimodal_split.records import EpisodeFacts, build_episode_record
from cosmos_curator.sensors.clocks import ClockMap
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import McapIndexArtifact, write_index_artifact
from cosmos_curator.sensors.containers.mcap.indexing import build_mcap_index
from cosmos_curator.sensors.containers.mp4.indexing import index_video
from cosmos_curator.sensors.contracts import Observation, Packet, TimeAxis
from tests.cosmos_curator.next.recipes.mp4_index._record_fixtures import (
    expanded_row,
    read_index_rows,
    write_index_rows,
)

_NS_PER_SECOND = 1_000_000_000


@pytest.fixture
def indexed_camera(tmp_path: Path) -> tuple[dict[str, Any], bytes, ClockMap]:
    """Build a source MP4/index and canonical episode without any consumer helpers."""
    path = tmp_path / "camera.mp4"
    with av.open(str(path), mode="w") as output:
        stream = output.add_stream("libopenh264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for position in range(10):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), position * 20, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    payload = path.read_bytes()
    indexed = index_video(io.BytesIO(payload))
    index, encoded = prepare_output_index(
        path,
        destination=str(path),
        uri=str(path) + ".index.arrow",
        source_frame_ids=np.arange(10, dtype=np.int64),
        source_frame_index=indexed.frame_index,
        time_axis=TimeAxis("pts_ns", "test_clock"),
        source_timestamps_ns=np.arange(10, dtype=np.int64) * 100_000_000,
        split_contract_digest="contract",
        storage_profile="default",
    )
    Path(index.uri).write_bytes(encoded)
    camera = {
        "camera_key": "front",
        "source_media_location": str(path),
        "source_index_uri": index.uri,
        "timestamp_field": "pts_ns",
        "media_location": str(path),
        **index_descriptor(index),
    }
    facts = EpisodeFacts(
        episode_id="episode",
        split_clip_id="split",
        source_id="source",
        source_session_id="session",
        source_session_location=str(tmp_path),
        start_ns=2_000_000_000,
        exclusive_end_ns=3_000_000_000,
        timestamp_clock="ptp_shared",
        timestamp_source="sensor",
        split_contract_digest="contract",
    )
    mapping = ClockMap(
        "test_clock",
        "ptp_shared",
        np.array([0, 1_000_000_000], dtype=np.int64),
        np.array([2_000_000_000, 3_000_000_000], dtype=np.int64),
    )
    return build_episode_record(facts, [camera]), payload, mapping


_WIDTH = 32
_HEIGHT = 16

# A recorder's clock when it started this session, taken from real footage: an
# uptime counter, nowhere near zero and nowhere near a wall-clock epoch. Fixtures
# default to it because a session that starts at zero cannot tell a sensor
# timeline apart from a presentation one, and that is the whole distinction the
# recipe now turns on.
DEVICE_ORIGIN_NS = 3_517_693_838_000


class _EnvelopeIndexDecoder:
    def __init__(self) -> None:
        self.time_axes = {"sensor_timestamp_ns": "sensor_clock", "log_time_ns": "recorder_clock"}

    def decode(self, packets: Iterator[Packet]) -> Iterator[Observation[bytes]]:
        for packet in packets:
            timestamp = packet.timestamps_ns["log_time_ns"]
            yield Observation(packet.data, {"sensor_timestamp_ns": timestamp, "log_time_ns": timestamp})


def input_mcap_manifest(root: Path) -> Path:
    """Index fixture envelopes while keeping opaque test payloads outside the recipe."""
    destination = root.with_name(f"{root.name}-mcap-index")
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for ordinal, path in enumerate(sorted(root.rglob("*.mcap"))):
        row = {
            "source_uri": str(path.resolve()),
            "source_size_bytes": path.stat().st_size,
            "source_revision": str(path.stat().st_mtime_ns),
            "index_uri": None,
            "error_stage": None,
        }
        try:
            with path.open("rb") as source, McapContainer(source) as recording:
                decoders = {channel_id: _EnvelopeIndexDecoder() for channel_id in recording.streams}
                contract = {
                    "indexing_version": 1,
                    "streams": [
                        {
                            "channel_id": channel_id,
                            "extractor_id": "test-envelope",
                            "extractor_version": "1",
                            "configuration": {},
                            "time_axes": [
                                {"field": field, "clock": clock} for field, clock in sorted(decoder.time_axes.items())
                            ],
                        }
                        for channel_id, decoder in decoders.items()
                    ],
                }
                index = build_mcap_index(source, decoders=decoders, content_contract=contract)
            artifact = McapIndexArtifact.from_index(
                index, source_id=row["source_uri"], source_revision=row["source_revision"]
            )
            index_path = destination / f"{ordinal}.index.arrow"
            with index_path.open("wb") as sink:
                write_index_artifact(artifact, sink)
            row["index_uri"] = str(index_path)
        except (EOFError, McapError):
            row["error_stage"] = "index"
        rows.append(row)
    schema = pa.schema(
        [
            ("source_uri", pa.string()),
            ("source_size_bytes", pa.int64()),
            ("source_revision", pa.string()),
            ("index_uri", pa.string()),
            ("error_stage", pa.string()),
        ]
    )
    uri = destination / "manifest.lance"
    lance.write_dataset(pa.Table.from_pylist(rows, schema=schema), str(uri), mode="overwrite")
    return uri


def input_manifest_uri(root: Path) -> Path:
    """Keep fixture indexes outside the session-discovery prefix."""
    return root.with_name(f"{root.name}-mp4-index") / "manifest.lance"


def extend_source_index(manifest: str, *, frames: int) -> None:
    """Make a fixture index claim extra packets so real decoding fails after valid clips."""
    rows = read_index_rows(manifest)
    for row in rows:
        samples = row["frames"]
        period_ticks = samples[1]["dts_ticks"] - samples[0]["dts_ticks"]
        fps_num = row["metadata"]["avg_frame_rate_num"]
        fps_den = row["metadata"]["avg_frame_rate_den"]
        while len(samples) < frames:
            samples.append(
                {
                    **samples[-1],
                    "dts_ticks": samples[-1]["dts_ticks"] + period_ticks,
                    "eof_ns": samples[0]["eof_ns"] + round(Fraction(len(samples) * _NS_PER_SECOND * fps_den, fps_num)),
                    "offset": row["media_size_bytes"],
                    "is_keyframe": False,
                }
            )
        row["metadata"]["frame_count"] = frames
    write_index_rows(rows, manifest)


@pytest.fixture(scope="session")
def make_session() -> Callable[..., Path]:
    """Return a builder for a session directory holding one camera video.

    Frame ``i`` is a flat image of brightness ``i * step``, which makes the clip
    monotonically brighten and gives a decoded frame an approximate index. It is
    only approximate: at the default step of 2, lossy encoding collides adjacent
    frames, so decoded means are ascending but not distinct. A test that needs to
    name *which* source frame was selected should read
    ``selected_source_timestamps_ns``, which is exact, or raise the step first.
    """

    def build(
        root: Path,
        session_id: str,
        *,
        frames: int = 90,
        fps: int = 30,
        uri_pattern: str = "camera/front.mp4",
        step: int = 2,
        origin_ns: int = DEVICE_ORIGIN_NS,
        sensor_timestamps: bool = True,
        gop_size: int | None = None,
    ) -> Path:
        path = root / session_id / uri_pattern
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("libopenh264", rate=fps)
            stream.width, stream.height, stream.pix_fmt = _WIDTH, _HEIGHT, "yuv420p"
            if gop_size is not None:
                stream.gop_size = gop_size
            for index in range(frames):
                image = np.full((_HEIGHT, _WIDTH, 3), (index * step) % 256, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

        manifest = input_manifest_uri(root)
        index_config = ResolvedMp4IndexConfig.resolve_data(
            {
                "schema_version": 1,
                "kind": "mp4-index",
                "input": {"uris": [str(path)], "container_kind": "nonfragmented"},
                "output": {"path": str(manifest.parent)},
            }
        )
        result = process_one_video(
            {"video_id": make_video_id(str(path)), "media_location": str(path)}, config=index_config
        )
        assert result["status"] == "success"
        row = expanded_row(result)
        if sensor_timestamps:
            for index, frame in enumerate(row["frames"]):
                frame["eof_ns"] = origin_ns + round(index * _NS_PER_SECOND / fps)
        write_index_rows([row], str(manifest), mode="append" if manifest.exists() else "create")
        return root / session_id

    return build


EGO_TOPIC = "/egotrajectory"
IMU_TOPIC = "/imu"


def _write_copied_sensor_mcap(
    session: Path,
    *,
    schema_name: str,
    first_ns: int,
    count: int,
    rate_hz: int,
    uri_pattern: str,
    topic: str,
    gap: tuple[int, int] | None,
    chunked: bool,
    extra_topic: str | None,
    channel_metadata: dict[str, str] | None = None,
    compression: CompressionType = CompressionType.ZSTD,
) -> Path:
    """Write an egotrajectory or IMU MCAP.

    Written with the upstream MCAP writer rather than the recipe's own, because
    this stands in for what a recorder produced: the recipe reads these files and
    does not write them, and the options that matter here -- chunking, a second
    topic -- are properties of the recorder, not of the cut.

    The payloads are opaque bytes rather than encoded messages. Nothing in this
    recipe decodes them: planning reads the topic's first and last ``log_time``
    from the index, and the cut copies records through unexamined. A fixture that
    encoded real payloads would assert the recipe understands a schema it is
    deliberately built not to.

    ``gap`` is a dropout, as a half-open window of indices. A recorder that
    loses the sensor for a while still writes an MCAP whose bounds span the
    whole session, which is why planning cannot see the hole.
    """
    period_ns = _NS_PER_SECOND // rate_hz
    skipped = range(*gap) if gap is not None else range(0)
    path = session / uri_pattern
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        writer = McapWriter(handle, chunk_size=10_000, use_chunking=chunked, compression=compression)
        writer.start(library="test recorder")
        schema_id = writer.register_schema(name=schema_name, encoding="test-schema", data=b"schema-bytes")
        channels = {
            name: writer.register_channel(
                schema_id=schema_id, topic=name, message_encoding="test-bytes", metadata=channel_metadata or {}
            )
            for name in ([topic] if extra_topic is None else [topic, extra_topic])
        }
        for index in range(count):
            if index in skipped:
                continue
            log_time = first_ns + index * period_ns
            for name, channel_id in channels.items():
                writer.add_message(
                    channel_id=channel_id,
                    log_time=log_time,
                    data=f"{name}-{index}".encode(),
                    publish_time=log_time,
                    sequence=index,
                )
        writer.finish()
    return path


@pytest.fixture(scope="session")
def make_ego_mcap() -> Callable[..., Path]:
    """Return a builder for a session's egotrajectory MCAP -- see _write_copied_sensor_mcap for the mechanics."""

    def build(
        session: Path,
        *,
        first_ns: int = DEVICE_ORIGIN_NS,
        # One past the camera's last frame, which is how a recorder behaves: the
        # trajectory is still logging when the camera stops. At exactly 300 the
        # trajectory would end 10ms early and cost the session its third clip,
        # which is the narrowing rule working, not a fixture quirk -- the test
        # that wants it asks for it.
        count: int = 301,
        rate_hz: int = 100,
        uri_pattern: str = "ego/egotrajectory.mcap",
        topic: str = EGO_TOPIC,
        gap: tuple[int, int] | None = None,
        chunked: bool = True,
        extra_topic: str | None = None,
        channel_metadata: dict[str, str] | None = None,
        compression: CompressionType = CompressionType.ZSTD,
    ) -> Path:
        return _write_copied_sensor_mcap(
            session,
            schema_name="test.Pose",
            first_ns=first_ns,
            count=count,
            rate_hz=rate_hz,
            uri_pattern=uri_pattern,
            topic=topic,
            gap=gap,
            chunked=chunked,
            extra_topic=extra_topic,
            channel_metadata=channel_metadata,
            compression=compression,
        )

    return build


@pytest.fixture
def make_imu_mcap() -> Callable[..., Path]:
    """Return a builder for an IMU MCAP with recorded-rate samples."""

    def build(
        session: Path,
        *,
        first_ns: int = DEVICE_ORIGIN_NS,
        # 376 at 125 Hz places the last message at exactly 3.000s, the same
        # camera-session coverage make_ego_mcap's 301-at-100-Hz default gives.
        count: int = 376,
        rate_hz: int = 125,
        uri_pattern: str = "imu/imu.mcap",
        topic: str = IMU_TOPIC,
        gap: tuple[int, int] | None = None,
        chunked: bool = True,
        extra_topic: str | None = None,
    ) -> Path:
        return _write_copied_sensor_mcap(
            session,
            schema_name="test.ImuSample",
            first_ns=first_ns,
            count=count,
            rate_hz=rate_hz,
            uri_pattern=uri_pattern,
            topic=topic,
            gap=gap,
            chunked=chunked,
            extra_topic=extra_topic,
        )

    return build


GPS_TOPIC = "/gps"

#: The Foxglove message the fleet's recorders write GPS with, reduced to the
#: fields the checked-in mapping reads plus the metadata map the real writer uses.
#:
#: Built as a descriptor rather than compiled from .proto text: a fixture that
#: shells out to protoc depends on a binary being present and executable in the
#: environment, which it is not here, and a unit test should not need a compiler.
_FIELD = descriptor_pb2.FieldDescriptorProto


def _location_fix_descriptor_set(
    *, timestamp_as_int: bool = False, singular_metadata: bool = False, missing_metadata: bool = False
) -> bytes:
    """Build the LocationFix descriptor set the fixture MCAPs carry."""
    file_proto = descriptor_pb2.FileDescriptorProto(
        name="location_fix.proto",
        package="foxglove",
        syntax="proto3",
        # The real message stamps with the well-known type, and the checked-in
        # mapping reads it as one. A lookalike of the same shape is rejected.
        dependency=["google/protobuf/timestamp.proto"],
    )

    pair_proto = file_proto.message_type.add(name="KeyValuePair")
    pair_proto.field.add(name="key", number=1, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL)
    pair_proto.field.add(name="value", number=2, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL)

    fix_proto = file_proto.message_type.add(name="LocationFix")
    if timestamp_as_int:
        fix_proto.field.add(name="timestamp", number=1, type=_FIELD.TYPE_INT64, label=_FIELD.LABEL_OPTIONAL)
    else:
        fix_proto.field.add(
            name="timestamp",
            number=1,
            type=_FIELD.TYPE_MESSAGE,
            label=_FIELD.LABEL_OPTIONAL,
            type_name=".google.protobuf.Timestamp",
        )
    fix_proto.field.add(name="frame_id", number=2, type=_FIELD.TYPE_STRING, label=_FIELD.LABEL_OPTIONAL)
    for number, name in ((3, "latitude"), (4, "longitude"), (5, "altitude")):
        fix_proto.field.add(name=name, number=number, type=_FIELD.TYPE_DOUBLE, label=_FIELD.LABEL_OPTIONAL)
    if not missing_metadata:
        fix_proto.field.add(
            name="metadata",
            number=10,
            type=_FIELD.TYPE_MESSAGE,
            label=_FIELD.LABEL_OPTIONAL if singular_metadata else _FIELD.LABEL_REPEATED,
            type_name=".foxglove.KeyValuePair",
        )

    timestamp_proto = descriptor_pb2.FileDescriptorProto()
    timestamp_proto.ParseFromString(timestamp_pb2.DESCRIPTOR.serialized_pb)
    return descriptor_pb2.FileDescriptorSet(file=[timestamp_proto, file_proto]).SerializeToString()


@pytest.fixture
def make_gps_mcap() -> Callable[..., Path]:
    """Return a builder for a session's GPS MCAP in the recorded Foxglove schema.

    Real positions rather than constants: alignment's whole job is to place a
    value between or onto fixes, so a fixture whose fixes are identical could not
    tell nearest selection from interpolation.
    """

    def build(
        session: Path,
        *,
        first_ns: int = DEVICE_ORIGIN_NS,
        count: int = 21,
        rate_hz: float = 1.0,
        uri_pattern: str = "gps/gps.mcap",
        topic: str = GPS_TOPIC,
        latitude: float = 37.4,
        longitude: float = -122.25,
        altitude: float = 30.0,
        # Roughly 11 m of latitude per fix, a plausible 11 m/s at 1 Hz. Every
        # component moves, and by a different amount, so a test can tell a
        # longitude written into the altitude field from one written correctly.
        step_deg: float = 0.0001,
        longitude_step_deg: float = 0.00025,
        altitude_step_m: float = 0.5,
        # Indices to leave out, so a test can drive the bound that refuses a row
        # whose supporting fixes are too far apart.
        dropped: frozenset[int] = frozenset(),
        topic_override: str | None = None,
        # Spell a field correctly but give it the wrong shape, so a test can
        # reach the case a name-only check would wave through.
        timestamp_as_int: bool = False,
        singular_metadata: bool = False,
        missing_metadata: bool = False,
        # Offset the payload timestamp from log_time, which is what a converter
        # that transforms one and not the other produces.
        payload_skew_ns: int = 0,
        # Indices whose fix repeats the previous fix's time, which alignment cannot
        # bracket or pick between.
        repeated: frozenset[int] = frozenset(),
        channel_metadata: dict[str, str] | None = None,
    ) -> Path:
        descriptor = _location_fix_descriptor_set(
            timestamp_as_int=timestamp_as_int,
            singular_metadata=singular_metadata,
            missing_metadata=missing_metadata,
        )
        pool = descriptor_pool.DescriptorPool()
        for file_descriptor in descriptor_pb2.FileDescriptorSet.FromString(descriptor).file:
            pool.Add(file_descriptor)
        message_cls = message_factory.GetMessageClass(pool.FindMessageTypeByName("foxglove.LocationFix"))

        period_ns = int(_NS_PER_SECOND / rate_hz)
        path = session / uri_pattern
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            writer = McapWriter(handle, chunk_size=10_000)
            writer.start(library="test recorder")
            schema_id = writer.register_schema(name="foxglove.LocationFix", encoding="protobuf", data=descriptor)
            channel_id = writer.register_channel(
                schema_id=schema_id,
                topic=topic_override or topic,
                message_encoding="protobuf",
                metadata=channel_metadata or {},
            )
            for index in range(count):
                if index in dropped:
                    continue
                log_time = first_ns + (index - 1 if index in repeated else index) * period_ns
                message = message_cls()
                payload_ns = log_time + payload_skew_ns
                if timestamp_as_int:
                    message.timestamp = payload_ns
                else:
                    message.timestamp.seconds = payload_ns // _NS_PER_SECOND
                    message.timestamp.nanos = payload_ns % _NS_PER_SECOND
                message.latitude = latitude + index * step_deg
                message.longitude = longitude + index * longitude_step_deg
                message.altitude = altitude + index * altitude_step_m
                writer.add_message(
                    channel_id=channel_id,
                    log_time=log_time,
                    data=message.SerializeToString(),
                    publish_time=log_time,
                    sequence=index,
                )
            writer.finish()
        return path

    return build


def gps_source_fixes(
    *,
    first_ns: int = DEVICE_ORIGIN_NS,
    count: int = 21,
    rate_hz: float = 1.0,
    latitude: float = 37.4,
    longitude: float = -122.25,
    altitude: float = 30.0,
    step_deg: float = 0.0001,
    longitude_step_deg: float = 0.00025,
    altitude_step_m: float = 0.5,
) -> dict[int, tuple[float, float, float]]:
    """Return what ``make_gps_mcap`` wrote, keyed by fix time.

    A test comparing a clip's rows against the source needs the source, and
    reading it back out of the fixture MCAP would let one bug hide another.
    """
    period_ns = int(_NS_PER_SECOND / rate_hz)
    return {
        first_ns + index * period_ns: (
            latitude + index * step_deg,
            longitude + index * longitude_step_deg,
            altitude + index * altitude_step_m,
        )
        for index in range(count)
    }


class LocalPipeline(processing.EpisodeSplitter):
    """Collect the production actor's streaming outputs for direct-call assertions."""

    def process(self, groups: pa.Table) -> pa.Table:
        """Return local sensor outcomes for targeted fault injection."""
        return pa.Table.from_pylist(
            [row for group in groups.to_pylist() for row in self._process_group(group)],
            schema=SENSOR_OUTCOME_SCHEMA,
        )

    def __call__(self, groups: pa.Table) -> pa.Table:
        """Collect the actor's assembled episode results."""
        batches = list(super().__call__(groups))
        return pa.concat_tables(batches) if batches else ASSEMBLY_RESULT_SCHEMA.empty_table()


def split_sensor(plan: dict[str, Any], *, config: ResolvedMultimodalSplitConfig) -> list[dict[str, Any]]:
    """Run one fixture sensor's spans through the production splitter."""
    plans = pa.Table.from_pylist(
        [
            {
                "source_session_id": entry["source_session_id"],
                "episode_id": entry["episode_id"],
                "episode": entry,
                "sources": [plan],
            }
            for entry in plan["spans"]
        ],
        schema=PLANNING_RESULT_SCHEMA,
    )
    actor = processing.EpisodeSplitter(config=config)
    return [
        outcome
        for group in group_episode_plans(plans).to_pylist()
        for outcome in (
            actor._camera({**group, "source": plan})
            if plan["sensor_type"] == "camera"
            else actor._mcap(group["episode_plans"], [plan])
        )
    ]


def assemble_outcomes(outcomes: pa.Table) -> pa.Table:
    """Supply an expectation when testing assembly from fixture sensor outcomes."""
    rows = outcomes.to_pylist()
    if not rows:
        return ASSEMBLY_RESULT_SCHEMA.empty_table()
    if any(row["sensor_type"] == "expectation" for row in rows):
        return assemble_sensor_outcomes(outcomes)
    expected = {**rows[0], "sensor_type": "expectation", "sensor_key": "", "status": "expected", "failures_json": None}
    return assemble_sensor_outcomes(pa.Table.from_pylist([expected, *rows], schema=SENSOR_OUTCOME_SCHEMA))


def sensor_plans(
    item: dict[str, Any],
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str = "default",
) -> list[dict[str, Any]]:
    """Collect fixture spans by sensor for targeted fault injection."""
    grouped: dict[str, dict[str, Any]] = {}
    plans = pa.Table.from_pylist(
        span_planner(item, config=config, storage_profile=storage_profile), schema=PLANNING_RESULT_SCHEMA
    )
    for plan in plans.to_pylist():
        for source in plan["sources"]:
            key = source["sensor_key"]
            if key not in grouped:
                grouped[key] = {
                    **source,
                    "source_session_id": item["source_session_id"],
                    "spans": [],
                    "result_kind": "camera_plan" if source["sensor_type"] == "camera" else "mcap_plan",
                }
            grouped[key]["spans"].append(plan["episode"])
    return list(grouped.values())


def split_all(
    item: dict[str, Any],
    *,
    config: ResolvedMultimodalSplitConfig,
    storage_profile: str = "default",
) -> list[dict[str, Any]]:
    """Run production stages locally and return successful camera descriptors."""
    plans = pa.Table.from_pylist(
        span_planner(item, config=config, storage_profile=storage_profile), schema=PLANNING_RESULT_SCHEMA
    )
    outcomes = LocalPipeline(config=config).process(group_episode_plans(plans)).to_pylist()
    outcomes = [row for row in outcomes if row["sensor_type"] == "camera"]
    return [
        {
            **outcome,
            "clip_id": outcome["split_clip_id"],
            "sensor_key": outcome["sensor_key"],
            "clip_location": outcome["media_location"],
            "clip_bytes": outcome["media_size_bytes"],
        }
        for outcome in outcomes
        if outcome["status"] == "success"
    ]


@pytest.fixture(scope="session")
def make_config() -> Callable[..., ResolvedMultimodalSplitConfig]:
    """Return a builder for a resolved config pointed at a temporary tree."""

    def build(
        input_root: Path,
        media_root: Path,
        *,
        duration_s: float = 1.0,
        uri_pattern: str = "camera/front.mp4",
        camera_key: str = "front",
        cameras: dict[str, str] | None = None,
        optional_cameras: frozenset[str] = frozenset(),
        camera_time_fields: dict[str, str] | None = None,
        mcap_sensors: dict[str, str] | None = None,
        optional_sensors: frozenset[str] = frozenset(),
        topic: str | None = None,
        imu_sensors: dict[str, str] | None = None,
        imu_topic: str | None = None,
        gps_sensors: dict[str, str] | None = None,
        gps_topic: str | None = None,
        video_bitrate: str = "400K",
        gop_size: int = 5,
        progress: bool = False,
        storage_profile: str = "default",
        memory_gb: float | None = None,
        planner_num_cpus: float = 0.125,
        creator_num_cpus: float = 1.0,
        read_buffer_bytes: int | None = None,
        whole_session: bool = False,
    ) -> ResolvedMultimodalSplitConfig:
        camera_map = cameras or {camera_key: uri_pattern}
        manifest = input_manifest_uri(input_root)
        if not manifest.exists():
            lance.write_dataset(VIDEO_MANIFEST_SCHEMA.empty_table(), str(manifest))
        return ResolvedMultimodalSplitConfig.model_validate(
            {
                "schema_version": 2,
                "kind": "multimodal-split",
                "input": {
                    "input_path_prefix": str(input_root),
                    "mp4_index_uri": str(manifest),
                    "mcap_index_uri": str(input_mcap_manifest(input_root))
                    if mcap_sensors or imu_sensors or gps_sensors
                    else None,
                },
                "sensors": {
                    **{
                        key: {
                            "sensor_type": "camera",
                            "uri_pattern": pattern,
                            "required": key not in optional_cameras,
                            "time_axis": {
                                "field": (camera_time_fields or {}).get(key, "eof_ns"),
                                "clock": "sensor_clock",
                            },
                        }
                        for key, pattern in camera_map.items()
                    },
                    **{
                        key: {
                            "sensor_type": "gps",
                            "time_axis": {"field": "sensor_timestamp_ns", "clock": "sensor_clock"},
                            "uri_pattern": pattern,
                            "required": key not in optional_sensors,
                            **({} if gps_topic is None else {"topic": gps_topic}),
                        }
                        for key, pattern in (gps_sensors or {}).items()
                    },
                    **{
                        key: {
                            "sensor_type": "egotrajectory",
                            "time_axis": {"field": "sensor_timestamp_ns", "clock": "sensor_clock"},
                            "uri_pattern": pattern,
                            "required": key not in optional_sensors,
                            "topic": topic,
                        }
                        for key, pattern in (mcap_sensors or {}).items()
                    },
                    **{
                        key: {
                            "sensor_type": "imu",
                            "time_axis": {"field": "sensor_timestamp_ns", "clock": "sensor_clock"},
                            "uri_pattern": pattern,
                            "required": key not in optional_sensors,
                            "topic": imu_topic,
                        }
                        for key, pattern in (imu_sensors or {}).items()
                    },
                },
                "output": {"path": str(media_root)},
                "clip": {"duration_s": duration_s, "whole_session": whole_session},
                "video": {
                    "encoder": {"video_bitrate": video_bitrate, "gop_size": gop_size},
                },
                "execution": {
                    "progress": progress,
                    "storage_profile": storage_profile,
                    "create_episode": {"memory_gb": memory_gb, "num_cpus": creator_num_cpus},
                    "span_planner": {"num_cpus": planner_num_cpus},
                    "read_buffer_bytes": read_buffer_bytes,
                },
            }
        )

    return build


def output_index_record(clip: dict[str, Any]) -> dict[str, Any]:
    """Read one committed output index by its camera descriptor."""
    table = find_output_index(
        clip.get("clip_location", clip.get("media_location")), uri=clip["index_uri"], storage_profile="default"
    )
    assert table is not None
    return table.provenance.to_pylist()[0]


def selected_source_timestamps(clip: dict[str, Any]) -> list[int]:
    """Read original source provenance in output presentation order."""
    return output_index_record(clip)["source_timestamps_ns"]
