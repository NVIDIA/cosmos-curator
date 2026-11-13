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

"""Local sensor sampling, serialization, and outcome contracts."""

import io
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

import cosmos_curator.core.sensors as cosmos_sensors
from cosmos_curator.core.sensors.alignment.gps import align_gps
from cosmos_curator.core.sensors.data.gps_data import GpsData
from cosmos_curator.core.sensors.data.streaming_camera_data import StreamingCameraData
from cosmos_curator.core.sensors.sampling.grid import SamplingGrid
from cosmos_curator.core.sensors.sampling.policy import (
    GpsInterpolationPolicy,
    GpsSamplingPolicy,
    NearestTimestampPolicy,
)
from cosmos_curator.core.sensors.sampling.spec import SamplingSpec
from cosmos_curator.core.sensors.sensors.gps_sensor import GpsSensor
from cosmos_curator.core.sensors.utils.validation import require_strictly_increasing
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.config import (
    SENSOR_TYPE_CAMERA,
    MultimodalSplitSensorConfig,
    ResolvedMultimodalSplitConfig,
)
from cosmos_curator.next.recipes.multimodal_split.cpu_video_encode import (
    encode_frames_to_path as encode_frames_to_path,  # noqa: PLC0414 -- shared encoder entry point
)
from cosmos_curator.next.recipes.multimodal_split.gps_streams import GpsClipWriter
from cosmos_curator.next.recipes.multimodal_split.grids import sampling_grid_ns, sampling_spec
from cosmos_curator.next.recipes.multimodal_split.mcap_streams import McapSpanWriter, SpanCut
from cosmos_curator.next.recipes.multimodal_split.reports import write_clip_manifest
from cosmos_curator.next.recipes.multimodal_split.setup import EpisodeSetup
from cosmos_curator.next.utils.storage import is_transient_storage_error

_GPS_SCHEMA_NAME = "foxglove.LocationFix"
_GPS_PROTOBUF_MAPPING = (
    Path(cosmos_sensors.__file__).parent / "examples" / "foxglove_location_fix_protobuf_mapping.yaml"
)


def gps_policy(sensor: MultimodalSplitSensorConfig) -> GpsSamplingPolicy:
    """Build the alignment policy the config asked for, in the units it takes."""
    if sensor.sampling == "nearest_neighbor":
        return NearestTimestampPolicy(max_delta_ns=sensor.max_delta_ns)
    return GpsInterpolationPolicy(max_gap_ns=sensor.max_gap_ns)


def read_gps_payload(payload: bytes, sensor: MultimodalSplitSensorConfig) -> tuple[GpsClipWriter, GpsData]:
    """Decode GPS and require consistent, strictly increasing source timestamps."""
    writer = GpsClipWriter(payload, sensor.topic)
    writer.verify_log_time_matches_payload()
    decoded = GpsSensor(
        io.BytesIO(payload), topic=writer.topic, schema_name=_GPS_SCHEMA_NAME, protobuf_mapping=_GPS_PROTOBUF_MAPPING
    ).read_all()
    require_strictly_increasing("GPS source align_timestamps_ns", decoded.align_timestamps_ns)
    return writer, decoded


def aligned_clip_payload(  # noqa: PLR0913 -- source data, alignment policy, output window, and encoding configuration
    writer: GpsClipWriter,
    decoded: GpsData,
    policy: GpsSamplingPolicy,
    span: Span,
    *,
    sampling: str,
    config: ResolvedMultimodalSplitConfig,
) -> bytes:
    """Align GPS to an episode grid and serialize its MCAP without remote writes."""
    grid_ns = sampling_grid_ns(span, config)
    aligned = align_gps(decoded, grid_ns, policy=policy)
    with tempfile.TemporaryDirectory() as staging:
        local = Path(staging) / "gps.mcap"
        written = writer.write_rows(aligned, sampling, local)
        if written != len(grid_ns):
            msg = f"aligned {written} rows for a clip whose grid has {len(grid_ns)}"
            raise ValueError(msg)
        return local.read_bytes()


def mcap_clip_payload(writer: McapSpanWriter, cut: SpanCut) -> bytes:
    """Serialize a cut's messages, including its preceding sample, without remote writes."""
    with tempfile.TemporaryDirectory() as staging:
        local = Path(staging) / "sensor.mcap"
        _total, own = writer.write_cut(cut, local)
        if own == 0:
            msg = (
                f"the recording has no messages between {cut.span.start_ns} and {cut.span.end_ns}, "
                "so this clip holds none of its own"
            )
            raise ValueError(msg)
        return local.read_bytes()


def write_episode_manifest(
    plan: dict[str, Any], config: ResolvedMultimodalSplitConfig, storage_profile: str, setup: EpisodeSetup
) -> None:
    """Persist the planned sensor set and shared episode facts."""
    entry = plan["episode"]
    write_clip_manifest(
        str(entry["source_session_id"]),
        str(entry["clip_id"]),
        Span(start_ns=int(entry["start_ns"]), end_ns=int(entry["exclusive_end_ns"])),
        entry["planned_camera_keys"],
        entry["planned_sensor_keys"],
        output_path=config.output.path,
        sampling_fps=config.clip.sampling_fps,
        storage_profile=storage_profile,
        client=setup.client(config.output.path, overwrite=True),
        camera_alignment_fields={
            source["sensor_key"]: source["camera_alignment_field"]
            for source in plan["sources"]
            if source["sensor_type"] == SENSOR_TYPE_CAMERA
        },
    )


def _optional_str(value: object) -> str | None:
    """Return *value* as a string, or None where a sensor has no such artifact."""
    return None if value is None else str(value)


def sensor_outcome(
    plan: dict[str, Any],
    span: dict[str, Any],
    clip: dict[str, Any] | None,
    failures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build one terminal outcome for every planned span of one sensor."""
    if clip is None:
        success_fields: dict[str, Any] = {
            "media_location": None,
            "media_size_bytes": None,
            "media_sha256": None,
            "mp4_index_uri": None,
            "index_sha256": None,
        }
    else:
        # Only cameras carry output indexes; MCAPs are self-contained.
        success_fields = {
            "media_location": str(clip["clip_location"]),
            "media_size_bytes": int(clip["clip_bytes"]),
            "media_sha256": str(clip["media_sha256"]),
            "mp4_index_uri": _optional_str(clip["mp4_index_uri"]),
            "index_sha256": _optional_str(clip["index_sha256"]),
        }
    relevant_failures = [error for error in failures or [] if error["clip_id"] in (None, span["clip_id"])]
    return {
        "status": "success" if clip is not None else "failure",
        "failures_json": json.dumps(relevant_failures) if relevant_failures else None,
        "record_schema_version": int(span["record_schema_version"]),
        "media_contract_version": int(span["media_contract_version"]),
        "episode_id": str(span["episode_id"]),
        "split_clip_id": str(span["clip_id"]),
        "source_id": str(span["source_id"]),
        "source_session_id": str(span["source_session_id"]),
        "source_session_location": str(span["source_session_location"]),
        "start_ns": int(span["start_ns"]),
        "exclusive_end_ns": int(span["exclusive_end_ns"]),
        "sampling_fps": int(span["sampling_fps"]),
        "expected_row_count": int(span["expected_row_count"]),
        "timestamp_source": str(span["timestamp_source"]),
        "split_contract_digest": str(span["split_contract_digest"]),
        "planned_camera_keys": [str(key) for key in span["planned_camera_keys"]],
        "planned_sensor_keys": [str(key) for key in span["planned_sensor_keys"]],
        "sensor_key": str(plan["sensor_key"]),
        "sensor_type": str(plan["sensor_type"]),
        "source_media_location": str(plan["sensor_uri"]),
        **success_fields,
    }


def decode_window(window: StreamingCameraData) -> Iterator[npt.NDArray[np.uint8]]:
    """Yield pixels while distinguishing decode failures from encoder failures."""
    try:
        for _align_ns, _source_ns, frame in window.frames():
            yield frame
    except Exception as error:
        if is_transient_storage_error(error):
            raise
        raise _StreamEndedError(str(error)) from error


class _StreamEndedError(Exception):
    """Frame iteration failed and the shared camera pass cannot continue."""


def spec_for_spans(spans: tuple[Span, ...], config: ResolvedMultimodalSplitConfig) -> SamplingSpec:
    """Build ordered sampling windows for the planned spans, including empty gaps."""
    timestamps = np.concatenate([sampling_spec(span, config).grid.timestamps_ns for span in spans]).astype(np.int64)
    duration_ns = spans[0].duration_ns
    return SamplingSpec(
        grid=SamplingGrid(
            spans[0].start_ns,
            spans[-1].end_ns,
            timestamps,
            stride_ns=duration_ns,
            duration_ns=duration_ns,
        )
    )
