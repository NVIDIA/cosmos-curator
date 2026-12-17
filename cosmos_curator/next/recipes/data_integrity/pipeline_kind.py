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

"""Pipeline kind for Curator Next ``data-integrity``.

Only the run imports the Ray Data pipeline, so ``pipeline template``, ``validate``,
``render`` and ``schema`` load neither Ray nor ``lance``. The kind's model is
``DataIntegrityPipelineConfig``: the Ray-free ``di`` tool shares this ``kind`` and may
leave ``output.store_root`` null, but a pipeline run may not, so every config operation
here refuses a config the run could not use.
"""

from cosmos_curator.next.core.config_kind import ConfigPipelineKind, ConfigTemplate
from cosmos_curator.next.core.pipeline_kind import PipelineRunOutput
from cosmos_curator.next.recipes.data_integrity.config import DataIntegrityPipelineConfig


def _run(config: DataIntegrityPipelineConfig) -> PipelineRunOutput:
    from cosmos_curator.next.recipes.data_integrity.pipeline import run_config  # noqa: PLC0415

    summary = run_config(config)
    # Findings are reported, never encoded in the exit status: a completed run
    # exits 0 however many streams failed their thresholds.
    message = (
        f"data-integrity: run {summary['run_id']} committed {summary['streams']} stream(s) "
        f"from {summary['sessions']} session(s); {summary['unreadable']} unreadable, "
        f"{summary['failed_metrics']} failed metric(s), {summary['failed_session_metrics']} failed session metric(s)"
    )
    # Only mentioned when there are any, unlike the counts above, which an operator
    # reads on every run. The unreachable and unlisted counts have no such branch:
    # a run that reaches this line has none, or it would have raised.
    if summary["empty_sessions"]:
        message += f"; {summary['empty_sessions']} session(s) held no streams"
    return PipelineRunOutput(json_payload=summary, message=message)


PIPELINE_KIND = ConfigPipelineKind(
    model=DataIntegrityPipelineConfig,
    template=ConfigTemplate(
        description=(
            "Measure data-integrity metrics across many sessions with Ray Data and persist "
            "the measurements and verdicts into one Lance store root."
        ),
        example={
            "input": {"sessions": ["s3://example-bucket/clips/0a1b2c/"]},
            # One source per sensor: each must match exactly one file per session.
            "sources": {
                "front_camera_file": {"glob": ["recorder-*/front.mp4"]},
                "rear_camera_file": {"glob": ["recorder-*/rear.mp4"]},
                "gps_file": {"glob": ["recorder-*/gps.mcap"]},
            },
            "sensors": {
                "front_camera": {
                    "type": "camera",
                    "source": "front_camera_file",
                    "clock": "vehicle",
                    "container": {"kind": "mp4", "timestamp_fields": ["eof_ns", "edited_pts_ns"]},
                },
                "rear_camera": {
                    "type": "camera",
                    "source": "rear_camera_file",
                    "clock": "vehicle",
                    "container": {"kind": "mp4", "timestamp_fields": ["eof_ns", "edited_pts_ns"]},
                },
                "gps": {
                    "type": "gps",
                    "source": "gps_file",
                    "expected_hz": 1.0,
                    "container": {"kind": "mcap", "topic": "/gps"},
                },
            },
            "metrics": {
                "front_camera_timing": {
                    "sensor": "front_camera",
                    "metrics": ["timestamp_ordering", "rate", "timestamp_gap", "jitter", "frame_reordering_present"],
                },
                "rear_camera_timing": {
                    "sensor": "rear_camera",
                    "metrics": ["timestamp_ordering", "rate", "timestamp_gap", "jitter", "frame_reordering_present"],
                },
                "gps_timing": {"sensor": "gps", "metrics": ["timestamp_ordering", "rate", "timestamp_gap", "jitter"]},
                "gps_position": {"sensor": "gps", "metrics": ["gps_invalid_position", "gps_max_speed"]},
                "camera_sync": {
                    "sensors": ["front_camera", "rear_camera"],
                    "metrics": ["multi_sensor_spread", "multi_sensor_overlap"],
                },
            },
            "output": {"store_root": "s3://example-bucket/di_store/"},
        },
        required=("input.sessions|input.session_list_uri|input.session_roots", "sources", "sensors", "metrics"),
    ),
    run=_run,
)
