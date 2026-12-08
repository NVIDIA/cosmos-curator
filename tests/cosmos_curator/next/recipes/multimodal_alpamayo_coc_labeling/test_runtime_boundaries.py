# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for runtime boundaries, execution guards and startup identity."""

import copy
import hashlib
import io
import json
from collections.abc import Generator, Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import av
import lance
import lz4.frame
import numpy as np
import pyarrow as pa
import pytest
import ray
from mcap import stream_reader
from mcap.exceptions import DecoderNotFoundError, McapError, UnsupportedCompressionError
from mcap.opcode import Opcode
from mcap.reader import FOOTER_SIZE, MAGIC_SIZE, make_reader
from mcap.writer import CompressionType, Writer
from numpy.typing import NDArray

from cosmos_curator.models import registry
from cosmos_curator.next.core import recovery_bindings
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import contracts, pipeline, preparation, processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_bindings, resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_split.records import EPISODE_SCHEMA
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.sensors.containers.mcap.index_artifact import (
    McapIndexArtifact,
    read_index_artifact,
    write_index_artifact,
)
from cosmos_curator.sensors.containers.mp4.index import Mp4Index
from cosmos_curator.sensors.contracts import TimeAxis
from cosmos_curator.sensors.data.camera import CameraData, CameraFrame
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import synthetic_rows


@pytest.fixture
def prepared(config: ResolvedConfig, tmp_path: Path) -> tuple[dict, dict]:
    """Use real synthetic media and a driver-bound runtime."""
    runtime = resolve_runtime(config)
    row = synthetic_rows(tmp_path, count=1)[0]
    row.update(fragment_id=0, row_offset=0)
    return runtime, row


def _replace_media(descriptor: dict, payload: bytes, path: Path) -> None:
    path.write_bytes(payload)
    descriptor.update(
        media_location=str(path), media_size_bytes=len(payload), media_sha256=hashlib.sha256(payload).hexdigest()
    )


def _audio_only_mp4() -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("aac", rate=8000)
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 1024), dtype=np.float32), format="fltp", layout="mono")
        frame.sample_rate = 8000
        for packet in [*stream.encode(frame), *stream.encode()]:
            container.mux(packet)
    return buffer.getvalue()


@pytest.mark.parametrize("corruption", ["truncated_mcap", "malformed_footer", "corrupt_zstd", "no_video_stream"])
def test_invalid_media_is_terminal(prepared: tuple[dict, dict], tmp_path: Path, corruption: str) -> None:
    """Valid checksums do not disguise malformed MCAP content or an MP4 without a video stream."""
    runtime, row = prepared
    if corruption == "truncated_mcap":
        descriptor = row["sensor_media"][0]
        _replace_media(descriptor, Path(descriptor["media_location"]).read_bytes()[:-20], tmp_path / "truncated.mcap")
    elif corruption == "malformed_footer":
        descriptor = row["sensor_media"][0]
        payload = bytearray(Path(descriptor["media_location"]).read_bytes())
        payload[-(FOOTER_SIZE + MAGIC_SIZE)] = Opcode.DATA_END
        damaged = bytes(payload)
        with pytest.raises(McapError, match="expected footer") as failure:
            make_reader(io.BytesIO(damaged)).get_summary()
        assert type(failure.value) is McapError
        _replace_media(descriptor, damaged, tmp_path / "malformed-footer.mcap")
    elif corruption == "corrupt_zstd":
        descriptor = row["sensor_media"][0]
        payload = Path(descriptor["media_location"]).read_bytes()
        offset = payload.index(bytes.fromhex("28b52ffd"))
        damaged = payload[:offset] + b"bad!" + payload[offset + 4 :]
        _replace_media(descriptor, damaged, tmp_path / "corrupt-zstd.mcap")
    else:
        _replace_media(row["camera_media"][0], _audio_only_mp4(), tmp_path / "audio.mp4")
    if corruption != "no_video_stream":
        artifact = read_index_artifact(Path(descriptor["index_uri"]).read_bytes())
        table = artifact.table.set_column(
            0, artifact.table.schema.field("source_id"), pa.array([descriptor["media_location"]])
        )
        table = table.set_column(
            1, table.schema.field("source_size_bytes"), pa.array([descriptor["media_size_bytes"]], type=pa.int64())
        )
        sink = io.BytesIO()
        write_index_artifact(McapIndexArtifact(table), sink)
        Path(descriptor["index_uri"]).write_bytes(sink.getvalue())
        descriptor["index_sha256"] = hashlib.sha256(sink.getvalue()).hexdigest()
    units = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) == 1
    marker = json.loads(units[0]["payload_json"])
    assert marker["expected"] is None
    assert marker["metadata"]["status"] == "error"
    assert marker["metadata"]["error_type"] == "EpisodePreparationError"
    assert marker["metadata"]["error_message"]
    if corruption == "corrupt_zstd":
        assert "ZstdError" in marker["metadata"]["error_message"]
    elif corruption == "malformed_footer":
        assert "McapError" in marker["metadata"]["error_message"]
        assert "expected footer" in marker["metadata"]["error_message"]


@pytest.mark.parametrize(
    ("damage", "diagnostic"),
    [
        ("header", "LZ4F_getFrameInfo failed"),
        ("body", "LZ4F_decompress failed"),
        ("truncated", "Frame incomplete. LZ4F_decompress returned:"),
    ],
)
def test_malformed_lz4_is_terminal(
    config: ResolvedConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, diagnostic: str
) -> None:
    """Malformed LZ4 frames inside intact MCAP records are episode errors."""
    compress = lz4.frame.compress
    monkeypatch.setattr(lz4.frame, "compress", lambda data: compress(data, store_size=False))
    monkeypatch.setattr(
        "tests.cosmos_curator.core.sensors.test_utils.Writer",
        lambda output, **kwargs: Writer(output, **{**kwargs, "compression": CompressionType.LZ4}),
    )
    row = synthetic_rows(tmp_path, count=1)[0]
    row.update(fragment_id=0, row_offset=0)
    descriptor = row["sensor_media"][0]
    path = Path(descriptor["media_location"])
    payload = path.read_bytes()
    summary = make_reader(io.BytesIO(payload)).get_summary()
    assert summary is not None
    offset = payload.index(bytes.fromhex("04224d18"))
    size = summary.chunk_indexes[0].compressed_size
    frame = bytearray(payload[offset : offset + size])
    if damage == "header":
        frame[6] ^= 0xFF
    elif damage == "body":
        # Without the content-size field, the first block follows a 7-byte header and 4-byte block length.
        frame[11:15] = b"\xff" * 4
    else:
        # Declare a final block with missing data while preserving the indexed byte offsets.
        frame[-4:] = (1).to_bytes(4, "little")
    _replace_media(descriptor, payload[:offset] + frame + payload[offset + size :], path)
    runtime = resolve_runtime(config)
    units = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) == 1
    marker = json.loads(units[0]["payload_json"])
    assert marker["expected"] is None
    assert marker["metadata"]["status"] == "error"
    assert marker["metadata"]["error_type"] == "EpisodePreparationError"
    assert diagnostic in marker["metadata"]["error_message"]


@pytest.mark.parametrize("missing_frame", [True, False], ids=["missing-frame", "unexpected-value-error"])
def test_video_decode_failure_boundary(
    prepared: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch, *, missing_frame: bool
) -> None:
    """Missing indexed frames fail one episode; unrelated decoder errors abort the attempt."""
    runtime, row = prepared
    if missing_frame:
        monkeypatch.setattr(preparation.CpuVideoDecoder, "_decode", lambda *_args: (frame for frame in ()))
    else:
        failure = ValueError("unexpected decoder failure")
        monkeypatch.setattr(preparation.CpuVideoDecoder, "_decode", Mock(side_effect=failure))
    counter = Mock(return_value=100)
    if not missing_frame:
        with pytest.raises(ValueError, match="unexpected decoder failure") as caught:
            processing.prepare_episode(
                row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=counter
            )
        assert caught.value is failure
    else:
        units = processing.prepare_episode(
            row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=counter
        )
        assert len(units) == 1
        marker = json.loads(units[0]["payload_json"])
        assert marker["expected"] is None
        assert marker["metadata"]["status"] == "error"
        assert marker["metadata"]["error_type"] == "EpisodePreparationError"
        assert "MissingVideoFrameError" in marker["metadata"]["error_message"]
    counter.assert_not_called()


def test_mixed_prepared_dimensions_fail_episode_before_admission(
    prepared: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changing decoded size is an episode error before counting, encoding or further retention."""
    runtime, row = prepared

    def decoded_batch(
        _decoder: object,
        _packets: object,
        *,
        index: Mp4Index,
        positions: NDArray[np.int64],
        time_axis: TimeAxis,
        reference_timestamps_ns: NDArray[np.int64] | None = None,
    ) -> CameraData:
        source = index.timestamps_ns(time_axis)[positions]
        references = source if reference_timestamps_ns is None else reference_timestamps_ns

        def frames() -> Generator[CameraFrame]:
            yield int(references[0]), int(source[0]), np.zeros((48, 64, 3), dtype=np.uint8)
            yield int(references[1]), int(source[1]), np.zeros((50, 64, 3), dtype=np.uint8)
            msg = "decoding continued after inconsistent retained dimensions"
            raise AssertionError(msg)

        return CameraData(references, source, clock=time_axis.clock, walk=frames())

    monkeypatch.setattr(preparation.CpuVideoDecoder, "decode_indexed", decoded_batch)
    encoder = Mock()
    counter = Mock(return_value=32768)
    monkeypatch.setattr(preparation, "encode_event_video", encoder)
    units = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=counter
    )
    assert len(units) == 1
    marker = json.loads(units[0]["payload_json"])
    assert marker["expected"] is None
    assert marker["metadata"]["status"] == "error"
    assert marker["metadata"]["error_type"] == "EpisodePreparationError"
    assert "inconsistent prepared dimensions" in marker["metadata"]["error_message"]
    counter.assert_not_called()
    encoder.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        av.codec.codec.UnknownCodecError("libopenh264"),
        ModuleNotFoundError("runtime codec dependency"),
        ValueError("unexpected encoder failure"),
    ],
)
def test_worker_encoding_failures_abort(
    prepared: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """A worker's missing codec/dependency or unexpected encoder exception is not invalid input."""
    runtime, row = prepared
    monkeypatch.setattr(preparation, "encode_event_video", Mock(side_effect=failure))
    with pytest.raises(type(failure), match=str(failure)):
        processing.prepare_episode(
            row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
        )


def test_encoder_preflight_and_static_empty_bypass(config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail before input mutation when events are possible; static empty selection needs no encoder."""
    codec = Mock(side_effect=av.codec.codec.UnknownCodecError("libopenh264"))
    monkeypatch.setattr(preparation.av.codec, "Codec", codec)
    run = Mock(side_effect=RuntimeError("past preflight"))
    monkeypatch.setattr(pipeline, "run_enrichment", run)
    with pytest.raises(RuntimeError, match="libopenh264 encoder"):
        pipeline.run_config(config)
    run.assert_not_called()
    empty = config.model_copy(update={"selection": config.selection.model_copy(update={"selected_actions": []})})
    with pytest.raises(RuntimeError, match="past preflight"):
        pipeline.run_config(empty)
    assert codec.call_count == 1


@pytest.mark.parametrize(
    "failure",
    [
        DecoderNotFoundError("decoder dependency"),
        UnsupportedCompressionError("zstandard"),
        ModuleNotFoundError("protobuf dependency"),
        RuntimeError("unexpected MCAP reader failure"),
        NotImplementedError("unsupported MCAP operation"),
    ],
)
def test_mcap_runtime_failures_abort(
    prepared: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Missing runtime support and unexpected reader failures retain attempt state."""
    runtime, row = prepared
    monkeypatch.setattr(preparation.ProtobufDecoder, "batch", Mock(side_effect=failure))
    with pytest.raises(type(failure), match=str(failure)):
        processing.prepare_episode(
            row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
        )


def test_missing_zstd_dependency_aborts_real_mcap(prepared: tuple[dict, dict], monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid compressed MCAP remains recoverable when its runtime decompressor is unavailable."""
    runtime, row = prepared
    monkeypatch.setattr(stream_reader, "zstandard", None)
    with pytest.raises(UnsupportedCompressionError, match="zstandard"):
        processing.prepare_episode(
            row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
        )


@pytest.mark.parametrize("root", ["uri", "staging_root"])
def test_s3_root_skips_media_discovery(config: ResolvedConfig, root: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A remote table or staging root already establishes compatibility setup without any scan."""
    bindings = SimpleNamespace(uri="/table.lance", staging_root="/staging")
    setattr(bindings, root, "s3://bucket/root")
    opened = Mock()
    monkeypatch.setattr(lance, "dataset", opened)
    assert pipeline._representative_s3_media(bindings, config) == ()
    opened.assert_not_called()


@pytest.mark.parametrize("source", ["camera_media", "sensor_media"])
def test_media_discovery_stops_at_first_s3(
    config: ResolvedConfig, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen current metadata with the configured profile; tolerate unvalidated missing/duplicate cameras."""
    config = config.model_copy(
        update={"execution": config.execution.model_copy(update={"storage_profile": "custom-profile"})}
    )
    camera = {"camera_key": config.context.camera_key, "media_location": "/local.mp4"}
    ego = {"sensor_key": config.context.ego.sensor_key, "sensor_type": "egotrajectory", "media_location": "/local.mcap"}
    uri = "s3://bucket/representative"
    rows = [
        {
            "camera_media": [{**camera, "camera_key": "unselected", "media_location": "s3://decoy/camera"}],
            "sensor_media": [
                {**ego, "sensor_type": "lidar", "media_location": "s3://decoy/lidar"},
                {**ego, "sensor_key": "unselected", "media_location": "s3://decoy/ego"},
            ],
        },
        {"camera_media": [], "sensor_media": []},
        *[
            {
                "camera_media": [{**camera, "media_location": malformed}],
                "sensor_media": [{**ego, "media_location": malformed}],
            }
            for malformed in (" bad://host/object", "s3://", "s3:///object", "s3://host[0]/object", "s3://bucket/\nkey")
        ],
        {
            "camera_media": [camera, {**camera, "media_location": uri if source == "camera_media" else "/other.mp4"}],
            "sensor_media": [{**ego, "media_location": uri if source == "sensor_media" else "/other.mcap"}],
        },
    ]

    def batches() -> Iterator[pa.RecordBatch]:
        yield pa.RecordBatch.from_pylist(rows)
        pytest.fail("startup scanned past the first representative S3 URI")

    dataset = Mock()
    dataset.scanner.return_value.to_batches.side_effect = batches
    credentials = {"aws_access_key_id": "test-profile", "aws_secret_access_key": "test-profile-secret"}
    options = Mock(return_value=credentials)
    monkeypatch.setattr(recovery_bindings, "get_lance_storage_options", options)
    opened = Mock(return_value=dataset)
    monkeypatch.setattr(lance, "dataset", opened)
    environment = Mock(return_value={"TEST_PROFILE": "custom-profile"})
    monkeypatch.setattr(recovery_bindings, "s3_compatibility_env_vars", environment)
    start = Mock()
    monkeypatch.setattr(pipeline, "ensure_ray_initialized", start)
    monkeypatch.setattr(pipeline, "configure_ray_data_progress", Mock())
    monkeypatch.setattr(pipeline, "configure_ray_data_stability", Mock())
    bindings = resolve_bindings(config)
    pipeline._start_ray(bindings, config=config)
    opened.assert_called_once_with(bindings.uri, storage_options=credentials)
    assert environment.call_args.args == (bindings.uri, bindings.staging_root, uri)
    assert environment.call_args.kwargs["storage_profile"] == "custom-profile"
    assert all(call.kwargs["profile_name"] == "custom-profile" for call in options.call_args_list)
    start.assert_called_once_with(runtime_env_vars={"TEST_PROFILE": "custom-profile"})


@pytest.mark.parametrize("size", [0, -1])
@pytest.mark.parametrize("source", ["camera_media", "sensor_media"])
def test_nonpositive_media_size_is_terminal(
    prepared: tuple[dict, dict], size: int, source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad immutable descriptor becomes an episode outcome before transport reads that object."""
    runtime, row = prepared
    row[source][0]["media_size_bytes"] = size
    original_read = preparation.MediaObjectReader.read

    def read(reader: preparation.MediaObjectReader, uri: str, **kwargs: object) -> bytes:
        assert uri != row[source][0]["media_location"]
        return original_read(reader, uri, **kwargs)

    monkeypatch.setattr(preparation.MediaObjectReader, "read", read)
    units = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert len(units) == 1
    marker = json.loads(units[0]["payload_json"])
    assert marker["metadata"]["status"] == "error"
    assert marker["metadata"]["error_type"] == "EpisodePreparationError"
    assert "media_size_bytes must be positive" in marker["metadata"]["error_message"]


def test_non_ego_descriptor_sharing_key_is_ignored(prepared: tuple[dict, dict], config: ResolvedConfig) -> None:
    """Readiness, preparation, startup and identity all select egotrajectory as well as the key."""
    runtime, row = prepared
    original = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
    )
    decoy = copy.deepcopy(row["sensor_media"][0])
    decoy.update(sensor_type="lidar", media_location="s3://decoy/not-ego", media_sha256="f" * 64)
    row["sensor_media"].insert(0, decoy)
    dataset = lance.write_dataset(pa.Table.from_pylist([row], schema=EPISODE_SCHEMA), config.input.episodes_lance_uri)
    preparation.validate_input(dataset, config=config, inputs=runtime["inputs"])
    assert pipeline._representative_s3_media(resolve_bindings(config), config) == ()
    observed = processing.prepare_episode(
        row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
    )
    assert [json.loads(unit["payload_json"])["event_id"] for unit in observed[1:]] == [
        json.loads(unit["payload_json"])["event_id"] for unit in original[1:]
    ]
    assert len(observed) == len(original) > 1


@pytest.mark.parametrize("limit", ["execution", "descriptor", "max_decoded_bytes", "max_event_video_bytes"])
def test_media_limits_distinguish_attempt_from_episode(prepared: tuple[dict, dict], limit: str) -> None:
    """Raising a tunable cap can resume an attempt; an immutable size mismatch is an episode error."""
    runtime, row = prepared
    descriptor = row["sensor_media"][0]
    if limit != "descriptor":
        setting = "max_media_bytes" if limit == "execution" else limit
        settings = runtime["execution"] if setting == "max_event_video_bytes" else runtime["inputs"]["media_execution"]
        settings[setting] = 1
        with pytest.raises(preparation.PreparationLimitError, match=rf"execution\.{setting}"):
            processing.prepare_episode(
                row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
            )
    else:
        descriptor["media_size_bytes"] -= 1
        units = processing.prepare_episode(
            row, config=runtime, contract=contracts.result_contract(runtime), count_tokens=lambda *_args: 100
        )
        assert len(units) == 1
        marker = json.loads(units[0]["payload_json"])
        assert marker["metadata"]["error_type"] == "EpisodePreparationError"
        assert "immutable descriptor size" in marker["metadata"]["error_message"]


@pytest.mark.parametrize("field", ["version", "source_sha256"])
def test_component_identity_requires_every_field(config: ResolvedConfig, field: str) -> None:
    """A missing bound identity field fails explicitly."""
    component = contracts.result_contract(resolve_runtime(config))["component"]
    del component[field]
    with pytest.raises(RuntimeError, match=f"missing required fields: {field}"):
        contracts.verify_component(component)


@pytest.mark.parametrize(
    ("distribution_version", "module_version"),
    [
        (None, contracts.COMPONENT_VERSION),
        (contracts.COMPONENT_VERSION, None),
        ("1.0.0", contracts.COMPONENT_VERSION),
        (contracts.COMPONENT_VERSION, "1.0.0"),
        ("1.0.0", "1.0.0"),
    ],
)
def test_component_version_is_verified(
    monkeypatch: pytest.MonkeyPatch, distribution_version: str | None, module_version: str | None
) -> None:
    """Distribution and module must agree on the supported version."""
    distribution = SimpleNamespace(version=distribution_version)
    monkeypatch.setattr(contracts.metadata, "distribution", lambda _name: distribution)
    monkeypatch.setattr(contracts.coc_labeling, "__version__", module_version)
    with pytest.raises(RuntimeError, match="version"):
        contracts.installed_component_identity()


def test_wheel_identity_and_worker_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Require the qualified build and matching driver/worker identity."""
    monkeypatch.setattr(
        contracts.metadata, "distribution", lambda _name: SimpleNamespace(version=contracts.COMPONENT_VERSION)
    )
    monkeypatch.setattr(contracts.coc_labeling, "component_source_sha256", contracts.COMPONENT_SOURCE_SHA256)
    identity = contracts.installed_component_identity()
    assert identity == {"version": contracts.COMPONENT_VERSION, "source_sha256": contracts.COMPONENT_SOURCE_SHA256}
    contracts.verify_component(identity)
    for change in ({"version": "1.0.0"}, {"source_sha256": "b" * 64}):
        with pytest.raises(RuntimeError, match="differs"):
            contracts.verify_component({**identity, **change})


def test_unsupported_vllm_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject an engine version differing from the supported pin before model construction."""
    monkeypatch.setattr(contracts.metadata, "version", lambda _name: "0.33.0")
    with pytest.raises(RuntimeError, match=r"0.34.0.*0.33.0"):
        contracts.verify_vllm_runtime()


def test_missing_vllm_names_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing engine points operators to the runtime environment."""
    monkeypatch.setattr(contracts.metadata, "version", Mock(side_effect=metadata.PackageNotFoundError("vllm")))
    with pytest.raises(RuntimeError, match=r"requires vLLM.*default environment"):
        contracts.verify_vllm_runtime()


@pytest.mark.parametrize("digest", [None, "", "f" * 64])
def test_unqualified_installed_component_digest_is_rejected(
    monkeypatch: pytest.MonkeyPatch, digest: str | None
) -> None:
    """A matching package version cannot qualify a missing or different source digest."""
    monkeypatch.setattr(
        contracts.metadata, "distribution", lambda _name: SimpleNamespace(version=contracts.COMPONENT_VERSION)
    )
    monkeypatch.setattr(contracts.coc_labeling, "__version__", contracts.COMPONENT_VERSION)
    monkeypatch.setattr(contracts.coc_labeling, "component_source_sha256", digest)
    with pytest.raises(RuntimeError, match="source SHA-256"):
        contracts.installed_component_identity()


def test_model_binding_is_shared_and_default_replica_bound(
    config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One registry resolution defines contract, metadata, model path and the event-work ceiling."""
    original = contracts.result_contract(resolve_runtime(config))
    changed = registry.RegisteredModel(
        key=config.model.variant, model_id="Test/Changed", revision="changed-revision", precision="fp8"
    )
    resolve = Mock(return_value=changed)
    monkeypatch.setattr(registry, "resolve_registered_model", resolve)
    runtime = resolve_runtime(config)
    binding = resolve_bindings(config, runtime=runtime)
    assert resolve.call_count == 1
    model = binding.spec.result_contract["model"]
    assert (model["id"], model["revision"]) == (changed.model_id, changed.revision)
    assert canonical_digest(original) != binding.spec.contract_digest
    meta = contracts.terminal_metadata(
        binding.spec.contract_digest,
        model=model,
        motion=0,
        camera=0,
        status="no_eligible_events",
        error_type=None,
        error_message=None,
    )
    assert (meta["model_id"], meta["model_revision"]) == (changed.model_id, changed.revision)
    validate = Mock(return_value=Path("/bound/model"))
    build = Mock(return_value=Mock())
    monkeypatch.setattr(processing, "validate_model_directory", validate)
    monkeypatch.setattr(processing, "verify_vllm_runtime", Mock())
    monkeypatch.setattr(processing, "build_vllm_transform", build)
    monkeypatch.setattr(ray, "available_resources", lambda: {"GPU": 1.0})
    assert runtime["execution"]["inference_concurrency"] == "auto"
    assert runtime["execution"]["max_events_per_episode"] == 64
    processing.build_processor(
        runtime, max_event_requests=3 * runtime["execution"]["max_events_per_episode"], model_dir="/bound/model"
    )
    validate.assert_not_called()
    assert build.call_args.args[0].model == "/bound/model"
    assert build.call_args.args[0].concurrency == (1, 192)
    assert build.call_args.args[0].prepare_multimodal is True
    expected = processing.VllmStageMemory.for_decoded_media(
        media_bytes_per_row=16 * 1_572_864 * 3, batch_size=runtime["execution"]["inference_batch_size"]
    )
    assert build.call_args.args[0].stage_memory == expected
    assert (
        build.call_args.args[0].prepare_multimodal_content_format
        == runtime["model_profile"]["prepare_multimodal_content_format"]
    )
    assert resolve.call_count == 1


def test_inference_context_uses_model_autoscaling(config: ResolvedConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The recipe configures the actual inference context and builds one read-rooted graph."""
    from ray.data import DataContext  # noqa: PLC0415

    context = DataContext()
    dataset = Mock(context=context)
    for name in ["repartition", "flat_map", "map_batches", "groupby", "map_groups"]:
        getattr(dataset, name).return_value = dataset
    scope = Mock(selected_rows=3)
    scope.read.return_value = dataset
    runtime = resolve_runtime(config)

    def build(_config: dict, *, max_event_requests: int, model_dir: str) -> Mock:
        assert model_dir == "/bound/model"
        assert context.autoscaling_config.actor_pool_util_downscaling_threshold == 0.0
        assert context.autoscaling_config.actor_pool_util_upscaling_threshold == 1.0
        assert max_event_requests == 3 * 64
        return Mock(return_value=dataset)

    monkeypatch.setattr(processing, "validate_model_directory", Mock(return_value=Path("/bound/model")))
    monkeypatch.setattr(processing, "build_processor", build)
    processing.process(scope, config=runtime, columns=EPISODE_SCHEMA.names, contract=contracts.result_contract(runtime))
    scope.read.assert_called_once()
    dataset.repartition.assert_called_once_with(target_num_rows_per_block=1, strict=True)
