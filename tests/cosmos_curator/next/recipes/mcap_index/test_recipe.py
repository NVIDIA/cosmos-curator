# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCAP configuration, source discovery, artifact publication, and replay boundaries."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest
import yaml
from pydantic import ValidationError

from cosmos_curator.next.recipes.mcap_index import processing
from cosmos_curator.next.recipes.mcap_index.bindings import resolve_bindings
from cosmos_curator.next.recipes.mcap_index.config import ResolvedMcapIndexConfig
from cosmos_curator.next.recipes.mcap_index.contracts import validate_results
from cosmos_curator.next.recipes.mcap_index.discovery import discover_items
from cosmos_curator.next.recipes.mcap_index.pipeline_kind import PIPELINE_KIND
from cosmos_curator.next.recipes.mcap_index.processing import IndexMcapFiles
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.media_reader import (
    MediaObjectReader,
    MediaSizeLimitError,
    MediaSystemicError,
    MediaTransportError,
)
from cosmos_curator.sensors.containers.mcap.container import McapContainer
from cosmos_curator.sensors.containers.mcap.index_artifact import InvalidIndexArtifactError, read_index_artifact
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.ego_trajectory import EgoTrajectory
from cosmos_curator.sensors.data.gps import GpsData
from cosmos_curator.sensors.data.imu import ImuData
from cosmos_curator.sensors.sensor import Sensor
from tests.cosmos_curator.next.append.conformance import AppendConformance
from tests.cosmos_curator.sensors.test_sensor import _EPOCH


class TestMcapConformance(AppendConformance):
    """The recipe satisfies the existing shared append/recovery contract."""


def test_template_resolves_and_tuning_preserves_identity(config: ResolvedMcapIndexConfig) -> None:
    """Resolved mapping contents and clock choices bind identity; worker tuning does not."""
    template = ResolvedMcapIndexConfig.resolve_data(PIPELINE_KIND.template_payload()["config"])
    assert all(rule.mapping for rule in template.index.channels)
    tuned = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["execution.max_actors=1", "execution.num_cpus=2.0"]
    )
    assert resolve_bindings(config).spec.contract_digest == resolve_bindings(tuned).spec.contract_digest
    changed = ResolvedMcapIndexConfig.resolve_data(
        config.model_dump(mode="json"), overrides=["index.indexing_version=2"]
    )
    assert resolve_bindings(config).spec.contract_digest != resolve_bindings(changed).spec.contract_digest


@pytest.mark.parametrize("override", ["execution.max_actors=0", "execution.typo=1", "index.channels=[]"])
def test_config_rejects_invalid_settings(config: ResolvedMcapIndexConfig, override: str) -> None:
    """Invalid execution knobs and empty channel selections fail before Ray starts."""
    with pytest.raises(ValidationError):
        ResolvedMcapIndexConfig.resolve_data(config.model_dump(mode="json"), overrides=[override])


def test_root_discovery_excludes_hidden_directories(config: ResolvedMcapIndexConfig) -> None:
    """Source-local working copies are excluded, while nested source MCAPs are discovered."""
    root = Path(config.input.uris[0]).parent
    hidden = root / ".cache"
    hidden.mkdir()
    (hidden / "copy.mcap").write_bytes(b"hidden")
    raw = config.model_dump(mode="json")
    raw["input"] = {"path_prefix": str(root), "globs": ["*.mcap"], "exclude_globs": ["bad.mcap"]}
    discovered = discover_items(ResolvedMcapIndexConfig.resolve_data(raw))
    assert sorted(Path(uri).name for uri in discovered["source_uri"].to_pylist()) == ["empty.mcap", "measurements.mcap"]


@pytest.mark.parametrize(
    ("decoder_number", "data_type", "field", "expected"),
    [
        (0, GpsData, "altitude_m", [20, 30]),
        (1, ImuData, "angular_velocity_rad_s", [[20, 0, 0], [30, 0, 0]]),
        (2, EgoTrajectory, "positions_m", [[20, 0, 0], [30, 0, 0]]),
    ],
)
def test_published_artifact_reads_measurements(
    config: ResolvedMcapIndexConfig,
    results: pa.Table,
    decoder_number: int,
    data_type: type[GpsData | ImuData | EgoTrajectory],
    field: str,
    expected: list[float] | list[list[float]],
) -> None:
    """The canonical result references a complete artifact that decodes original measurements."""
    validate_results(results, contract_id=canonical_digest(config.artifact_contract))
    rows = results.to_pylist()
    assert len(rows) == 3
    assert sum(row["error_stage"] is not None for row in rows) == 1
    row = next(row for row in rows if row["source_uri"].endswith("measurements.mcap"))
    with Path(row["index_uri"]).open("rb") as stream:
        artifact = read_index_artifact(stream)
    assert len(row["channels"]) == 3
    assert all(channel["message_count"] == 4 for channel in row["channels"])
    decoder = IndexMcapFiles(config).decoders[decoder_number]
    with Path(row["source_uri"]).open("rb") as source, McapContainer(source, index=artifact.mcap_index()) as container:
        sensor = Sensor(
            packets=container.packets(channel_id=decoder_number + 1),
            decoder=decoder,
            time_axis=TimeAxis("sensor_timestamp_ns", "sensor_clock"),
        )
        (batch,) = sensor.read(_EPOCH + 15, _EPOCH + 35)
        assert isinstance(batch, data_type)
        np.testing.assert_array_equal(batch.sensor_timestamps_ns, _EPOCH + np.array([20, 30]))
        np.testing.assert_array_equal(getattr(batch, field), expected)


def test_payload_written_before_failure_is_reused(config: ResolvedMcapIndexConfig) -> None:
    """A lost publication response cannot force source staging or index reconstruction on replay."""
    items = discover_items(config)
    item = next(row for row in items.to_pylist() if row["source_uri"].endswith("measurements.mcap"))
    selected = pa.Table.from_pylist([item], schema=items.schema)
    original = processing.write_if_absent

    def lost_response(*args: object, **kwargs: object) -> bool:
        original(*args, **kwargs)
        msg = "injected loss after artifact publication"
        raise ConnectionError(msg)

    with patch.object(processing, "write_if_absent", side_effect=lost_response), pytest.raises(ConnectionError):
        IndexMcapFiles(config)(selected)
    with (
        patch.object(processing, "build_mcap_index", side_effect=AssertionError("rebuilt")),
        patch.object(MediaObjectReader, "local_path", side_effect=AssertionError("staged")),
    ):
        result = IndexMcapFiles(config)(selected)
    assert result["error_stage"].null_count == 1


@pytest.mark.parametrize("failure", [MediaTransportError, MediaSystemicError, MediaSizeLimitError])
def test_transport_and_tuning_failures_are_recoverable(
    config: ResolvedMcapIndexConfig, failure: type[Exception]
) -> None:
    """Transient, environment, and execution-cap failures never become terminal source outcomes."""
    with patch.object(IndexMcapFiles, "_source_stat", side_effect=failure("injected")), pytest.raises(failure):
        IndexMcapFiles(config)(discover_items(config))


def test_pipeline_kind_round_trips_config(tmp_path: Path) -> None:
    """The registered CLI adapter shares validation, rendering, and schema defaults."""
    raw = yaml.safe_load(PIPELINE_KIND.template_yaml())
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert PIPELINE_KIND.validate(path, ()) == {"ok": True}
    rendered = json.loads(PIPELINE_KIND.render(path, ()))
    assert rendered["kind"] == "mcap-index"
    assert all(rule["mapping"] for rule in rendered["index"]["channels"])
    schema = json.loads(PIPELINE_KIND.schema_json())
    assert "mapping" not in schema["$defs"]["ChannelConfig"]["required"]
    assert callable(PIPELINE_KIND.prepare_run(path, set_overrides=[]))


def test_invalid_cached_artifact_fails_instead_of_becoming_a_source_error(
    config: ResolvedMcapIndexConfig, results: pa.Table
) -> None:
    """A damaged prior output cannot be overwritten or checkpointed as an input failure."""
    row = next(row for row in results.to_pylist() if row["source_uri"].endswith("measurements.mcap"))
    Path(row["index_uri"]).write_bytes(b"damaged output")
    items = discover_items(config)
    selected = pa.Table.from_pylist([{field: row[field] for field in items.column_names}], schema=items.schema)
    with (
        patch.object(processing, "write_if_absent", side_effect=AssertionError("overwrite")),
        pytest.raises(InvalidIndexArtifactError),
    ):
        IndexMcapFiles(config)(selected)


@pytest.mark.parametrize("defect", ["negative-count", "missing-axes", "backward-bounds", "missing-clock"])
def test_checkpoint_validation_rejects_inconsistent_summaries(
    config: ResolvedMcapIndexConfig, results: pa.Table, defect: str
) -> None:
    """A malformed summary cannot become a durable completion record."""
    rows = results.to_pylist()
    channel = next(row["channels"][0] for row in rows if row["source_uri"].endswith("measurements.mcap"))
    if defect == "negative-count":
        channel["message_count"] = -1
    elif defect == "missing-axes":
        channel["time_axes"] = []
    elif defect == "backward-bounds":
        channel["time_axes"][0]["min_ns"] = channel["time_axes"][0]["max_ns"] + 1
    else:
        channel["time_axes"][0]["clock"] = ""
    with pytest.raises(ValueError, match="MCAP"):
        validate_results(
            pa.Table.from_pylist(rows, schema=results.schema), contract_id=canonical_digest(config.artifact_contract)
        )


@pytest.mark.parametrize(
    "input_section",
    [
        {"uris": ["/data/s/u/gps.mcap"], "globs": ["*.mcap"]},
        {"uris": ["/data/s/u/gps.mcap"], "exclude_globs": []},
        {"uris": ["/data/s/u/gps.mcap"], "limit": 1},
        {"uris": ["/data/s/u/gps.mcap"], "path_prefix": "/data", "globs": ["*.mcap"]},
        {"path_prefix": "/data"},
        {"root_uri": "/data", "globs": ["*.mcap"]},
    ],
)
def test_discovery_options_match_mp4_validation(
    config: ResolvedMcapIndexConfig, input_section: dict[str, object]
) -> None:
    """Explicit and discovered selections cannot carry each other's controls."""
    raw = config.model_dump(mode="json")
    raw["input"] = input_section
    with pytest.raises(ValidationError):
        ResolvedMcapIndexConfig.resolve_data(raw)


def test_discovery_filters_and_sorts_before_limiting(config: ResolvedMcapIndexConfig) -> None:
    """Candidate limits apply after include/exclude filters, independently of publication selection caps."""
    root = Path(config.input.uris[0]).parent
    raw = config.model_dump(mode="json")
    raw["input"] = {"path_prefix": str(root), "globs": ["*.mcap"], "exclude_globs": ["bad.mcap"], "limit": 1}
    assert discover_items(ResolvedMcapIndexConfig.resolve_data(raw))["source_uri"].to_pylist() == [
        str(root / "empty.mcap")
    ]


def test_placement_is_bound_to_recovery_but_not_artifact_contents(config: ResolvedMcapIndexConfig) -> None:
    """Changed destinations require a new recovery contract; worker tuning and index bytes remain independent."""
    for override in [
        "output.index_placement.mode=beside_source",
        "output.index_placement.root=/other",
        "output.index_placement.optional_path=index",
        "execution.session_id_path_depth=1",
    ]:
        changed = ResolvedMcapIndexConfig.resolve_data(config.model_dump(mode="json"), overrides=[override])
        assert changed.artifact_contract == config.artifact_contract
        assert resolve_bindings(changed).spec.contract_digest != resolve_bindings(config).spec.contract_digest


@pytest.mark.parametrize(
    "override",
    [
        "execution.max_actors=0",
        "execution.min_actors=3",
        "execution.actor_memory_gb=0.0",
        "execution.no_progress_timeout_s=0.0",
        "execution.session_id_path_depth=0",
    ],
)
def test_common_actor_controls_reject_invalid_values(config: ResolvedMcapIndexConfig, override: str) -> None:
    """Actor bounds, memory, timeout, and session parsing are validated before runtime startup."""
    with pytest.raises(ValidationError):
        ResolvedMcapIndexConfig.resolve_data(config.model_dump(mode="json"), overrides=[override])
