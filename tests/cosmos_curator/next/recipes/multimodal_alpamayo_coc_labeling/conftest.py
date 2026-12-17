# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small synthetic aligned episodes and real planner/media results; no Ray startup."""

import hashlib
import json
from functools import lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lance
import numpy as np
import pyarrow as pa
import pytest
from foxglove_schemas_protobuf.PoseInFrame_pb2 import PoseInFrame
from google.protobuf import descriptor_pb2
from google.protobuf.descriptor import FileDescriptor

from cosmos_curator.next.enrichment import inputs
from cosmos_curator.next.enrichment.execution import selection_datasource
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import pipeline, preparation, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import field_names, result_contract
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.labeling import ANNOTATION_FIELDS, prompt_bytes
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from tests.cosmos_curator.core.sensors.test_utils import McapSample, write_protobuf_mcap
from tests.cosmos_curator.next.enrichment.conformance import RecipeUnderTest
from tests.cosmos_curator.next.enrichment.helpers import attempt_all
from tests.cosmos_curator.next.recipes.multimodal_caption.conftest import camera, episode, sensor

if TYPE_CHECKING:
    from ray.data import Dataset

VALID = json.dumps({"ego_behavior_schema": {"effect_on_ego_behavior": "The vehicle slows for traffic."}})
_prepare_episode = processing.prepare_episode


def recording_prepare(
    row: dict, *, config: dict, contract: dict, root: str, count_tokens: processing.TokenCounter
) -> list[dict]:
    """Record preparation even for no-event and failed-media episodes."""
    with (Path(root) / "preparation.jsonl").open("a") as log:
        log.write(json.dumps(row["episode_id"]) + "\n")
    return _prepare_episode(row, config=config, contract=contract, count_tokens=count_tokens)


def stand_inference_units(batch: pa.Table, *, root: str) -> pa.Table:
    """Generate recorded CPU responses for events while preserving episode markers."""
    rows = batch.to_pylist()
    for row in rows:
        if row["unit"] != "event":
            continue
        payload = json.loads(row["payload_json"])
        request = processing.coc_preprocess(row, sampling_params={}, request_mm_processor_kwargs={})
        assert request["messages"][1]["content"]
        with (Path(root) / "inference.jsonl").open("a") as log:
            log.write(json.dumps([row["episode_id"], payload["event_id"]]) + "\n")
        row["generated_text"] = fixed_response(row)
        row["generated_token_count"] = 12
        row["prompt_token_count"] = 100
    return processing._units_table(rows)


class CpuResponseProcessor:
    """Replace only the recipe's inference transform for CPU recovery checks."""

    def __init__(self, root: str) -> None:
        """Bind the response log directory."""
        self.root = root

    def __call__(self, dataset: "Dataset") -> "Dataset":
        """Apply stand-in generation without changing preparation or assembly."""
        return dataset.map_batches(partial(stand_inference_units, root=self.root), batch_format="pyarrow", batch_size=1)


def config_for(root: Path) -> ResolvedConfig:
    """Use an ordinary operator config with small checkpoint groups."""
    return ResolvedConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-alpamayo-coc",
            "input": {"episodes_lance_uri": str(root / "episodes.lance")},
            "context": {
                "camera_key": "front",
                "ego": {
                    "sensor_key": "ego",
                    "topic": "/ego",
                    "frame": "world_enu",
                    "pose_convention": "rfu_body_local_enu_v1",
                },
            },
            "execution": {
                "max_fragments": None,
                "rows_per_checkpoint": 1,
                "lance_read_batch_size": 1,
                "publication_memory_gib": 0.25,
            },
        }
    )


@lru_cache(maxsize=1)
def _synthetic_video_bytes() -> tuple[bytes, str]:
    """Encode the deterministic 570-frame synthetic camera MP4 once per process."""
    frames = [np.full((48, 64, 3), i % 256, dtype=np.uint8) for i in range(570)]
    payload = preparation.encode_event_video(frames, 30)
    return payload, hashlib.sha256(payload).hexdigest()


@lru_cache(maxsize=2)
def _synthetic_mcap_payload(*, stationary: bool) -> tuple[tuple[McapSample, ...], bytes]:
    """Build deterministic PoseInFrame samples and schema descriptor bytes once per trajectory variant."""
    descriptor_set = descriptor_pb2.FileDescriptorSet()
    added: set[str] = set()

    def add(descriptor: FileDescriptor) -> None:
        if descriptor.name in added:
            return
        for dependency in descriptor.dependencies:
            add(dependency)
        descriptor.CopyToProto(descriptor_set.file.add())
        added.add(descriptor.name)

    add(PoseInFrame.DESCRIPTOR.file)
    samples = []
    distance = 0.0
    for tick in range(1900):
        timestamp = tick * 10_000_000
        seconds = tick / 100
        speed = 0.0 if stationary else 5.0 if seconds < 3 or seconds >= 7 else 0.0
        distance += speed / 100
        message = PoseInFrame(frame_id="world_enu")
        message.timestamp.seconds, message.timestamp.nanos = divmod(timestamp, 1_000_000_000)
        message.pose.position.y = distance
        message.pose.orientation.w = 1.0
        samples.append(McapSample(log_time_ns=timestamp, data=message.SerializeToString()))
    return tuple(samples), descriptor_set.SerializeToString()


def synthetic_rows(root: Path, count: int = 4, *, stationary: bool = False) -> list[dict[str, Any]]:
    """Make actual MP4 and PoseInFrame clips in the aligned producer's schema."""
    root.mkdir(parents=True, exist_ok=True)
    video_bytes, video_sha = _synthetic_video_bytes()
    video = root / "camera.mp4"
    video.write_bytes(video_bytes)
    samples, schema_data = _synthetic_mcap_payload(stationary=stationary)
    mcap = root / "ego.mcap"
    # Keep MCAP container writing per call so tests can monkeypatch Writer (e.g. LZ4 compression).
    write_protobuf_mcap(
        mcap,
        list(samples),
        topic="/ego",
        schema_name="foxglove.PoseInFrame",
        schema_data=schema_data,
        library="synthetic aligned CoC fixture",
    )
    mcap_bytes = mcap.read_bytes()
    cam = camera("front", "a", location=str(video), size=len(video_bytes), media_sha256=video_sha)
    ego = sensor(location=str(mcap), size=len(mcap_bytes), media_sha256=hashlib.sha256(mcap_bytes).hexdigest())
    return [episode(i, camera_media=[cam], sensor_media=[ego], exclusive_end_ns=19_000_000_000) for i in range(count)]


def mixed_rows(root: Path) -> list[dict[str, Any]]:
    """Build all terminal input shapes using real synthetic media and canonical producer helpers."""
    rows = synthetic_rows(root, count=6)
    stopped = synthetic_rows(root / "stationary", count=1, stationary=True)[0]
    rows[3] = episode(
        3, camera_media=stopped["camera_media"], sensor_media=stopped["sensor_media"], exclusive_end_ns=19_000_000_000
    )
    missing = {**rows[4]["sensor_media"][0], "media_location": str(root / "missing.mcap")}
    rows[4] = episode(4, camera_media=rows[4]["camera_media"], sensor_media=[missing], exclusive_end_ns=19_000_000_000)
    return rows


def fixed_response(unit: dict[str, Any]) -> str:
    """Select the stand-in response needed for success, partial and all-invalid cases."""
    invalid = unit["episode_id"] == "episode-2" or (unit["episode_id"] == "episode-1" and unit["event_index"] > 0)
    if invalid:
        return "{}"
    if json.loads(unit["payload_json"])["messages"][0]["content"] == prompt_bytes().decode():
        annotation = dict.fromkeys(ANNOTATION_FIELDS)
        if unit["event_index"] > 0:
            annotation["chain_of_causation"] = "Visible traffic provides a possible reason for this action."
        return json.dumps(annotation)
    return VALID


def terminal_rows(work_rows: list[dict[str, Any]], config: ResolvedConfig, schema: pa.Schema) -> pa.Table:
    """Produce canonical results through actual planning, media preparation and assembly."""
    runtime = resolve_runtime(config)
    events_field, meta_field = field_names(runtime)
    tables = []
    for row in work_rows:
        units = processing.prepare_episode(
            row, config=runtime, contract=result_contract(runtime), count_tokens=lambda *_args: 100
        )
        for unit in units:
            if unit["unit"] == "event":
                unit["generated_text"] = fixed_response(unit)
                unit["generated_token_count"] = 12
                unit["prompt_token_count"] = 100
        tables.append(
            processing.assemble(
                processing._terminal_inference_units(processing._units_table(units)),
                result_schema=schema,
                events_field=events_field,
                meta_field=meta_field,
                labeling_mode=runtime["labeling_mode"],
                max_tokens=runtime["model_profile"]["max_tokens"],
                component=result_contract(runtime)["component"],
            )
        )
    return pa.concat_tables(tables)


@pytest.fixture(scope="session")
def _shared_mixed_table(tmp_path_factory: pytest.TempPathFactory) -> pa.Table:
    """Build the immutable synthetic media input table once per worker."""
    return pa.Table.from_pylist(mixed_rows(tmp_path_factory.mktemp("coc_mixed_media")), schema=EPISODE_SCHEMA)


@pytest.fixture
def config(tmp_path: Path) -> ResolvedConfig:
    """Resolve the public recipe config."""
    return config_for(tmp_path)


@pytest.fixture
def enrichment_input(
    config: ResolvedConfig,
    _shared_mixed_table: pa.Table,
) -> inputs.EnrichmentInput:
    """Write success, partial, all-failed, no-event and preparation-error rows across three fragments."""
    lance.write_dataset(
        _shared_mixed_table,
        config.input.episodes_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    return inputs.open_enrichment_input(resolve_bindings(config))


@pytest.fixture
def dataset(enrichment_input: inputs.EnrichmentInput) -> lance.LanceDataset:
    """Expose the registered input snapshot."""
    return enrichment_input.dataset


@pytest.fixture(scope="session")
def results(
    tmp_path_factory: pytest.TempPathFactory,
    _shared_mixed_table: pa.Table,
) -> pa.Table:
    """Compute immutable complete result rows once per worker without running Ray."""
    scratch_config = config_for(tmp_path_factory.mktemp("coc_results"))
    lance.write_dataset(
        _shared_mixed_table,
        scratch_config.input.episodes_lance_uri,
        max_rows_per_file=2,
        data_storage_version="2.2",
    )
    enrichment = inputs.open_enrichment_input(resolve_bindings(scratch_config))
    source = selection_datasource(attempt_all(enrichment), columns=EPISODE_SCHEMA.names)
    rows = [row for task in source.get_read_tasks(2) for batch in task() for row in batch.to_pylist()]
    return terminal_rows(rows, scratch_config, enrichment.bindings.spec.result_schema)


def _retune(config: ResolvedConfig) -> ResolvedConfig:
    return config.model_copy(update={"execution": config.execution.model_copy(update={"rows_per_checkpoint": 2})})


def _recontract(config: ResolvedConfig) -> ResolvedConfig:
    return config.model_copy(update={"selection": config.selection.model_copy(update={"min_duration_ticks": 11})})


@pytest.fixture
def recipe() -> RecipeUnderTest:
    """Connect shared conformance to the actual recipe entry point."""
    return RECIPE


RECIPE = RecipeUnderTest(pipeline=pipeline, resolve_bindings=resolve_bindings, retune=_retune, recontract=_recontract)
