# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode preparation, admission and terminal processing."""

import base64
import io
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import av
import numpy as np
import pyarrow as pa
import pytest
from ray.data import DataContext

from cosmos_curator.next.enrichment.contracts import canonical_results
from cosmos_curator.next.recipes.multimodal_multiview_caption import adapter as multi_view_adapter
from cosmos_curator.next.recipes.multimodal_multiview_caption import processing as multi_view
from cosmos_curator.next.recipes.multimodal_multiview_caption.adapter import (
    MultiViewAdapter,
    UnsupportedVideoShapeError,
)
from cosmos_curator.next.recipes.multimodal_multiview_caption.bindings import resolve_bindings
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_split import output_index
from cosmos_curator.next.utils.media_reader import MediaSystemicError
from cosmos_curator.sensors.decoders.cpu_video import CpuVideoDecoder, MissingVideoFrameError

from .conftest import camera, episode


def test_caption_views_runtime_boundaries(
    multi_view_config: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Preserve multi-view engine inputs and backend defaults without executing Ray work."""
    config = ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)
    contract = MultiViewContract.resolve(config)
    inference = contract.adapter.inference(len(contract.context.cameras))
    rows = Mock()
    rows.context = DataContext()
    transform = Mock()
    build = Mock(return_value=transform)
    monkeypatch.setattr(multi_view, "build_vllm_transform", build)
    monkeypatch.setattr(multi_view.ray, "available_resources", Mock(return_value={"GPU": 1}))
    monkeypatch.setattr(multi_view.ray, "init", Mock(side_effect=AssertionError("Must not start Ray")))
    actual = multi_view.caption_views(
        rows,
        contract=contract,
        execution=config.execution,
        model_dir=tmp_path,
        max_rows=4,
        result_schema=resolve_bindings(config).spec.result_schema,
    )
    assert actual is transform.return_value.map_batches.return_value
    assert rows.repartition.call_args.kwargs == {
        "target_num_rows_per_block": config.execution.media_batch_size,
        "strict": True,
    }
    processor = build.call_args.args[0]
    assert processor.runtime_env["env_vars"]["VLLM_MAX_MEDIA_PREPROCESSING_BYTES"] == str(
        contract.adapter.vllm_max_media_preprocessing_bytes
    )
    assert "VLLM_CACHE_ROOT" in processor.runtime_env["env_vars"]
    for name in ("max_num_batched_tokens", "gpu_memory_utilization"):
        assert not hasattr(config.execution, name)
        assert name not in config.execution.model_dump()
        assert name not in config.execution.model_json_schema()["properties"]
        assert name not in processor.engine_kwargs
    assert processor.max_model_len == 65_536
    assert processor.tokenize_in_engine is False
    assert processor.engine_kwargs["media_io_kwargs"] == {"video": {"num_frames": -1, "fps": 2}}
    assert processor.prepare_model_config_kwargs == dict(inference.prepare_model_config_kwargs)
    assert processor.chat_template_kwargs == dict(inference.chat_template_kwargs)
    assert processor.prepare_multimodal_content_format == "openai"
    assert processor.engine_kwargs["limit_mm_per_prompt"] == {"image": 0, "video": len(contract.context.cameras)}
    assert processor.prepare_model_config_kwargs["limit_mm_per_prompt"] == {
        "image": 0,
        "video": len(contract.context.cameras),
    }
    assert build.call_args.kwargs["preprocess"].keywords["contract"] is contract


@pytest.fixture
def prepared_source(
    tmp_path: Path, multi_view_config: dict, request: pytest.FixtureRequest
) -> tuple[dict, MultiViewContract]:
    """Build distinct real encoded synthetic camera payloads and current producer indexes."""
    descriptors = []
    count = getattr(request, "param", 2)
    keys = ["right", "front", "rear", "left", "upper", "lower"][:count]
    multi_view_config["context"]["cameras"] = [{"camera_key": key} for key in keys]
    for index, key in enumerate(keys):
        path = tmp_path / f"{key}.mp4"
        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("libopenh264", rate=10)
            stream.width, stream.height, stream.pix_fmt = 96, 64, "yuv420p"
            for _ in range(10):
                frame = av.VideoFrame.from_ndarray(
                    np.full((64, 96, 3), (40 + index * 100) % 256, dtype=np.uint8), format="rgb24"
                )
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        from hashlib import sha256  # noqa: PLC0415

        descriptors.append(
            camera(
                key,
                "a",
                location=str(path),
                size=path.stat().st_size,
                media_sha256=sha256(path.read_bytes()).hexdigest(),
            )
        )
    source = {
        "episode": episode(0, camera_media=descriptors),
        "fragment_id": 0,
        "row_offset": 0,
        "episode_id": "episode-0",
    }
    contract = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config))
    return source, contract


def _prepare(source: dict, contract: MultiViewContract) -> dict:
    return multi_view.prepare_episode(
        source, contract=contract, model_dir="/models/local", storage_profile="default", attempts=1
    )


@pytest.mark.parametrize("missing_position", [None, 0, 2])
def test_clock_mappings_are_resolved_once_per_batch(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, missing_position: int | None
) -> None:
    """Batch-local resolution preserves direct preparation output and skips missing-camera rows."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    rows = [deepcopy(source), deepcopy(source)]
    if missing_position is not None:
        missing = deepcopy(source)
        missing["episode"]["camera_media"] = missing["episode"]["camera_media"][:1]
        rows.insert(missing_position, missing)
    expected = pa.Table.from_pylist([_prepare(row, contract) for row in rows], schema=multi_view.PREPARED_SCHEMA)
    build = Mock(wraps=multi_view.build_clock_mappings)
    monkeypatch.setattr(multi_view, "build_clock_mappings", build)
    for invocation in range(2):
        actual = multi_view.prepare_batch(
            pa.Table.from_pylist(rows),
            contract=contract,
            model_dir="/models/local",
            storage_profile="default",
            attempts=1,
        )
        assert actual.equals(expected, check_metadata=True)
        assert build.call_count == invocation + 1
    build.assert_called_with(contract.config.clock_mappings)


@pytest.mark.parametrize("empty", [False, True])
def test_batches_needing_no_preparation_do_not_resolve_clocks(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, *, empty: bool
) -> None:
    """Empty and all-missing batches preserve the early return before clock construction or I/O."""
    source, contract = prepared_source
    source["episode"]["camera_media"] = source["episode"]["camera_media"][:1]
    build = Mock(side_effect=AssertionError("No episode needs clock mappings"))
    reader = Mock(side_effect=AssertionError("No episode needs media"))
    monkeypatch.setattr(multi_view, "build_clock_mappings", build)
    monkeypatch.setattr(multi_view, "_reader", reader)
    actual = multi_view.prepare_batch(
        pa.Table.from_pylist([] if empty else [source]),
        contract=contract,
        model_dir="/models/local",
        storage_profile="default",
        attempts=1,
    )
    assert actual.num_rows == (0 if empty else 1)
    assert actual.schema.equals(multi_view.PREPARED_SCHEMA, check_metadata=True)
    if not empty:
        assert actual["error_type"].to_pylist() == ["MissingCameraError"]
    build.assert_not_called()
    reader.assert_not_called()


@pytest.mark.parametrize("pre_resolved", [False, True])
def test_direct_preparation_accepts_resolved_clocks_and_preserves_fallback(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, *, pre_resolved: bool
) -> None:
    """Direct callers can supply a resolver; existing callers retain identical on-demand construction."""
    source, initial = prepared_source
    config = initial.config.model_dump()
    config["clock_mappings"] = {
        "camera": {
            "kind": "paired_values",
            "source_clock": "test_clock",
            "target_clock": "episode_clock",
            "source_timestamps_ns": [0, 1_000_000_000],
            "target_timestamps_ns": [0, 1_000_000_000],
        }
    }
    for selected_camera in config["context"]["cameras"]:
        selected_camera["clock_mapping"] = "camera"
    source["episode"]["timestamp_clock"] = "episode_clock"
    contract = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(config))
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    expected = _prepare(source, contract)
    mappings = multi_view.build_clock_mappings(contract.config.clock_mappings)
    build = Mock(wraps=multi_view.build_clock_mappings)
    monkeypatch.setattr(multi_view, "build_clock_mappings", build)
    actual = multi_view.prepare_episode(
        source,
        contract=contract,
        model_dir="/models/local",
        storage_profile="default",
        attempts=1,
        resolve_clock_mappings=(lambda: mappings) if pre_resolved else None,
    )
    assert actual == expected
    assert build.call_count == (0 if pre_resolved else 1)


@pytest.mark.parametrize("prepared_source", [2, 3, 4, 6], indirect=True)
def test_each_distinct_view_reaches_counter_and_ordered_request(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliver every ordered camera through verified preparation and separate MP4 request parts."""
    source, contract = prepared_source
    observed = []

    def count(_adapter: MultiViewAdapter, _model: str, _messages: list, videos: list) -> int:
        observed.extend(float(video.mean()) for video in videos)
        return 100

    monkeypatch.setattr(MultiViewAdapter, "count_tokens", count)
    row = _prepare(source, contract)
    assert row["error_type"] is None
    expected = [(40 + index * 100) % 256 for index in range(len(contract.context.cameras))]
    np.testing.assert_allclose(observed, expected, atol=3)
    assert [view["sample_count"] for view in row["views"]] == [2] * len(expected)
    request = multi_view.preprocess(deepcopy(row), contract=contract)
    assert request["mm_processor_kwargs"] == {"do_sample_frames": False, "do_resize": False}
    video_urls = [part["video_url"]["url"] for part in request["messages"][0]["content"] if part["type"] == "video_url"]
    means = []
    for url in video_urls:
        with av.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as video:
            frames = [frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)]
        assert len(frames) == 2
        means.append(float(np.mean(frames)))
    np.testing.assert_allclose(means, expected, atol=3)


def test_context_overflow_bypasses_encoding_and_inference(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the actual counter plus the full output allowance before encoding request media."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=contract.adapter.max_model_len))
    encode = Mock()
    monkeypatch.setattr(MultiViewAdapter, "encode", encode)
    row = _prepare(source, contract)
    assert row["error_type"] == "InputBudgetError"
    assert row["failed_stage"] == "input_budget"
    assert row["video_urls"] is None
    assert row["prepared_token_count"] == contract.adapter.max_model_len
    encode.assert_not_called()
    assert multi_view.preprocess(row, contract=contract)["__inference_error__"]


def test_actual_rgb_is_bounded_before_counter(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A passing minimum-size guard does not replace admission of actual resized pixels."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "max_request_rgb_bytes", 20_000)
    count = Mock()
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", count)
    row = _prepare(source, contract)
    assert row["error_type"] == "InputBudgetError"
    assert row["failed_camera"] == "right"
    assert row["failed_stage"] == "input_budget"
    count.assert_not_called()


def test_variable_geometry_is_rejected_before_retaining_new_pixels(multi_view_config: dict) -> None:
    """Keep the first-frame request RGB reservation sound for a variable-resolution source."""
    adapter = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)).adapter
    with pytest.raises(UnsupportedVideoShapeError, match="dimensions changed"):
        adapter.resize(np.zeros((128, 192, 3), dtype=np.uint8), expected_dimensions=(64, 96))


def test_missing_view_does_not_fetch_partial_inputs(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the complete ordered binding even when a required camera is absent."""
    source, contract = prepared_source
    present = source["episode"]["camera_media"][0]
    source["episode"] = episode(0, camera_media=[present])
    reader = Mock()
    monkeypatch.setattr(multi_view, "_reader", reader)
    row = _prepare(source, contract)
    assert row["error_type"] == "MissingCameraError"
    assert len(row["views"]) == 2
    assert row["views"][0]["media_sha256"] is None
    assert row["views"][1]["media_sha256"] == present["media_sha256"]
    reader.assert_not_called()


@pytest.mark.parametrize("failure", [MediaSystemicError("auth"), ValueError("storage setup")])
def test_media_setup_faults_abort_resumably(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """Do not turn arbitrary reader/setup ValueError into a completed episode error."""
    source, contract = prepared_source
    monkeypatch.setattr(multi_view, "_reader", lambda *_: Mock(read=Mock(side_effect=failure)))
    with pytest.raises(type(failure), match=str(failure)):
        _prepare(source, contract)


@pytest.mark.parametrize("error", [ValueError("index storage setup"), PermissionError("index access denied")])
def test_index_transport_failure_propagates(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Keep the index read outside its known-content validation catch."""
    source, contract = prepared_source
    monkeypatch.setattr(output_index, "read_media_if_present", Mock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        _prepare(source, contract)
    assert caught.value is error


def test_corrupt_index_is_episode_terminal(prepared_source: tuple[dict, MultiViewContract]) -> None:
    """Classify known post-read index corruption without aborting other episodes."""
    source, contract = prepared_source
    selected = next(camera for camera in source["episode"]["camera_media"] if camera["camera_key"] == "right")
    Path(selected["index_uri"]).write_bytes(b"not an Arrow file")
    row = _prepare(source, contract)
    assert row["error_type"] == "CameraIndexError"
    assert row["failed_camera"] == "right"
    assert row["failed_stage"] == "index"


def test_known_post_read_arrow_failure_is_episode_terminal(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use the narrow post-read content classification for multi-view preparation."""
    source, contract = prepared_source
    monkeypatch.setattr(output_index, "_read_index", Mock(side_effect=pa.ArrowIOError("Invalid index stream")))
    row = _prepare(source, contract)
    assert row["error_type"] == "CameraIndexError"
    assert row["failed_stage"] == "index"


def test_terminal_projection_preserves_all_view_evidence(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist one joint terminal result for one physical episode, with nested diagnostics."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    row = _prepare(source, contract)
    inference = {**row, "generated_text": "Road scene", "num_input_tokens": 100, "num_generated_tokens": 5}
    post = multi_view.postprocess(inference)
    schema = pa.schema(
        [
            pa.field("fragment_id", pa.int64()),
            pa.field("row_offset", pa.int64()),
            pa.field("episode_id", pa.string()),
            *contract.fields,
        ]
    )
    output = multi_view.canonicalize_batch(pa.Table.from_pylist([post]), contract=contract, result_schema=schema)
    result = output.to_pylist()[0]
    assert result[contract.fields.names[0]] == "Road scene"
    metadata = result[contract.fields.names[1]]
    assert metadata["prepared_token_count"] == 100
    assert [(view["camera_key"], view["sample_count"]) for view in metadata["views"]] == [("right", 2), ("front", 2)]


@pytest.mark.parametrize("caption", ["", " \t\n"])
def test_blank_generation_is_checkpointable_terminal_work(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, caption: str
) -> None:
    """Match single-camera string handling through projection and the durable result validator."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    row = _prepare(source, contract)
    post = multi_view.postprocess(
        {**row, "generated_text": caption, "num_input_tokens": 100, "num_generated_tokens": 0}
    )
    spec = resolve_bindings(contract.config).spec
    output = multi_view.canonicalize_batch(
        pa.Table.from_pylist([post]), contract=contract, result_schema=spec.result_schema
    )
    canonical = canonical_results(output, spec).to_pylist()[0]
    assert canonical[contract.fields.names[0]] == caption
    assert canonical[contract.fields.names[1]]["status"] == "success"


@pytest.mark.parametrize(
    "error",
    [
        av.error.InvalidDataError(1, "invalid MP4"),
        av.error.EOFError(1, "truncated MP4"),
        MissingVideoFrameError("missing indexed frame"),
    ],
)
def test_verified_video_decode_failure_is_terminal(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Content can match its source checksum yet fail to decode a requested frame."""
    source, contract = prepared_source
    monkeypatch.setattr(CpuVideoDecoder, "_decode", Mock(side_effect=error))
    row = _prepare(source, contract)
    assert row["error_type"] == type(error).__name__
    assert row["failed_stage"] == "decode"
    assert row["failed_camera"] == "right"
    assert row["video_urls"] is None
    assert multi_view.preprocess(deepcopy(row), contract=contract)["__inference_error__"]
    contract.build_terminal_row(row, caption=None, status="error")


@pytest.mark.parametrize("error", [av.codec.codec.UnknownCodecError("unavailable"), MemoryError("OOM")])
def test_decoder_availability_and_memory_failures_abort(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Keep deployment failures retryable even at the video decode boundary."""
    source, contract = prepared_source
    monkeypatch.setattr(CpuVideoDecoder, "_decode", Mock(side_effect=error))
    with pytest.raises(type(error)) as caught:
        _prepare(source, contract)
    assert caught.value is error


def test_encoder_eof_does_not_become_a_corrupt_source_result(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restrict content EOF classification to preparation/decoding, not encoder setup."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    monkeypatch.setattr(MultiViewAdapter, "encode", Mock(side_effect=av.error.EOFError(1, "encoder failure")))
    with pytest.raises(av.error.EOFError, match="encoder failure"):
        _prepare(source, contract)


def test_undersized_frame_reports_decode_stage(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shape validation precedes the RGB budget calculation."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "dimensions", Mock(side_effect=UnsupportedVideoShapeError("too small")))
    row = _prepare(source, contract)
    assert row["error_type"] == "UnsupportedVideoShapeError"
    assert row["failed_stage"] == "decode"


def test_impossible_window_is_rejected_before_reads_or_grid_allocation(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extreme corrupt interval must fail admission without allocating its sample grid."""
    source, contract = prepared_source
    source["episode"]["exclusive_end_ns"] = source["episode"]["start_ns"] + 20 * 365 * 24 * 3600 * 1_000_000_000
    forbidden = Mock(side_effect=AssertionError("Must reject before preparation"))
    monkeypatch.setattr(multi_view, "_reader", forbidden)
    monkeypatch.setattr("cosmos_curator.next.recipes.multimodal_split.episode_views.make_ts_grid", forbidden)
    row = _prepare(source, contract)
    assert row["error_type"] == "InputBudgetError"
    forbidden.assert_not_called()


@pytest.mark.parametrize("count", [True, 1.5, "10", -1])
@pytest.mark.parametrize("name", ["prompt_token_count", "generated_token_count"])
def test_canonicalization_does_not_coerce_counts(multi_view_config: dict, name: str, count: object) -> None:
    """Reject malformed engine counts before Arrow can coerce durable values."""
    contract = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config))
    with pytest.raises(ValueError, match=name):
        multi_view.canonicalize_batch(
            pa.Table.from_pylist([{name: count}]), contract=contract, result_schema=pa.schema([])
        )


def test_unclassified_inference_error_aborts(multi_view_config: dict) -> None:
    """Engine failures without a recipe-owned terminal classification remain resumable."""
    contract = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config))
    with pytest.raises(RuntimeError, match="Unclassified"):
        multi_view.canonicalize_batch(
            pa.Table.from_pylist([{"__inference_error__": "engine failed"}]),
            contract=contract,
            result_schema=pa.schema([]),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_mixed_terminal_batch_and_truncation(
    prepared_source: tuple[dict, MultiViewContract],
    monkeypatch: pytest.MonkeyPatch,
    *,
    reverse: bool,
) -> None:
    """Use pinned wrappers and Arrow at the actual mixed-row preparation boundary."""
    from collections.abc import AsyncIterator  # noqa: PLC0415
    from functools import partial  # noqa: PLC0415

    from ray.llm._internal.batch.stages.base import (  # noqa: PLC0415
        StatefulStageUDF,
        wrap_postprocess,
        wrap_preprocess,
    )

    source, contract = prepared_source
    missing = {
        **source,
        "row_offset": 1,
        "episode_id": "episode-1",
        "episode": episode(1, camera_media=source["episode"]["camera_media"][:1]),
    }
    sources = [source, missing]
    if reverse:
        sources.reverse()
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    prepared = multi_view.prepare_batch(
        pa.Table.from_pylist(sources),
        contract=contract,
        model_dir="/models/local",
        storage_profile="default",
        attempts=1,
    )
    assert sorted(prepared["error_type"].drop_null().to_pylist()) == ["MissingCameraError"]
    preprocess = wrap_preprocess(partial(multi_view.preprocess, contract=contract), "__data")
    wrapped = pa.Table.from_pylist([preprocess(row) for row in prepared.to_pylist()])
    called = []

    class Generation(StatefulStageUDF):
        async def udf(self, rows: list[dict]) -> AsyncIterator[dict]:
            for row in rows:
                called.append(row["episode_id"])
                yield {
                    self.IDX_IN_BATCH_COLUMN: row[self.IDX_IN_BATCH_COLUMN],
                    "generated_text": "Caption",
                    "num_input_tokens": 100,
                    "num_generated_tokens": contract.adapter.max_output_tokens,
                }

    generation = Generation("__data", ["messages", "sampling_params"])
    outputs = [item async for item in generation(wrapped.to_pydict())]
    assert called == [source["episode_id"]]
    postprocess = wrap_postprocess(multi_view.postprocess, "__data", include_error_column=False)
    rows = [postprocess({"__data": row}) for output in outputs for row in output["__data"]]
    # Round-trip the final mixed result too; Ray bypasses user postprocessing for errors.
    table = pa.concat_tables([pa.Table.from_pylist([row]) for row in rows], promote_options="default")
    output = multi_view.canonicalize_batch(
        table, contract=contract, result_schema=resolve_bindings(contract.config).spec.result_schema
    )
    metadata = {row["episode_id"]: row[contract.fields.names[1]] for row in output.to_pylist()}
    assert metadata[source["episode_id"]]["status"] == "truncated"
    error = metadata[missing["episode_id"]]
    assert error["status"] == "error"
    assert error["prompt_token_count"] is error["generated_token_count"] is None


def test_later_view_failure_retains_completed_diagnostics(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad second index discards joint media but preserves first-view evidence."""
    source, contract = prepared_source
    second = contract.context.cameras[1].camera_key
    descriptor = next(view for view in source["episode"]["camera_media"] if view["camera_key"] == second)
    Path(descriptor["index_uri"]).write_bytes(b"corrupt")
    counter = Mock(side_effect=AssertionError("No partial request"))
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", counter)
    row = _prepare(source, contract)
    assert row["failed_camera"] == second
    assert row["failed_stage"] == "index"
    assert row["video_urls"] is None
    assert row["views"][0]["sample_count"] == 2
    assert row["views"][1]["sample_count"] is None
    assert all(view["media_sha256"] and view["index_sha256"] for view in row["views"])
    contract.build_terminal_row(row, caption=None, status="error")
    counter.assert_not_called()


@pytest.mark.parametrize("failure", ["media", "alignment"])
def test_deterministic_source_failure_is_terminal(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Exercise checksum and nearest-sample failures before processor admission."""
    source, contract = prepared_source
    if failure == "media":
        camera = next(camera for camera in source["episode"]["camera_media"] if camera["camera_key"] == "right")
        camera["media_sha256"] = "f" * 64
    else:
        value = contract.config.model_dump()
        value["context"]["camera_max_delta_s"] = 0
        value["context"]["cameras"][0]["clock_mapping"] = "shifted"
        value["clock_mappings"] = {
            "shifted": {
                "kind": "paired_values",
                "source_clock": "test_clock",
                "target_clock": "episode_clock",
                "source_timestamps_ns": [-100_000_000, 1_000_000_000],
                "target_timestamps_ns": [-50_000_000, 1_050_000_000],
            }
        }
        source["episode"]["timestamp_clock"] = "episode_clock"
        contract = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(value))
    counter = Mock(side_effect=AssertionError("No admitted request"))
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", counter)
    row = _prepare(source, contract)
    assert row["failed_stage"] == failure
    assert row["failed_camera"] == "right"
    assert row["video_urls"] is None
    contract.build_terminal_row(row, caption=None, status="error")
    counter.assert_not_called()


@pytest.mark.parametrize(
    ("shape", "expected"), [((1080, 1920), (800, 1472)), ((65, 97), (64, 96)), ((32, 32), (32, 32))]
)
def test_actual_resize_and_grid_flooring(multi_view_config: dict, shape: tuple, expected: tuple) -> None:
    """Exercise real bicubic resizing for native large and off-grid inputs."""
    adapter = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)).adapter
    pixels = np.full((*shape, 3), 80, dtype=np.uint8)
    resized = adapter.resize(pixels)
    assert resized.shape == (*expected, 3)
    assert resized.dtype == np.uint8
    assert not np.shares_memory(pixels, resized)
    np.testing.assert_allclose(resized, 80, atol=1)


@pytest.mark.parametrize("shape", [(31, 64), (64, 31)])
def test_actual_undersized_input_is_rejected(multi_view_config: dict, shape: tuple) -> None:
    """Do not upscale source observations to satisfy the model grid."""
    adapter = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)).adapter
    with pytest.raises(UnsupportedVideoShapeError):
        adapter.resize(np.zeros((*shape, 3), dtype=np.uint8))


def test_processor_geometry_mismatch_aborts(multi_view_config: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """An incompatible staged processor is a setup fault, not a terminal episode error."""
    adapter = MultiViewContract.resolve(ResolvedMultiviewCaptionConfig.resolve_data(multi_view_config)).adapter
    processor = Mock()
    processor.video_processor.patch_size = 16
    processor.video_processor.merge_size = 3
    processor.video_processor.temporal_patch_size = 2
    monkeypatch.setattr(multi_view_adapter, "_processor", lambda _: processor)
    with pytest.raises(RuntimeError, match="geometry differs"):
        adapter.count_tokens("/models/local", [], [])
    processor.assert_not_called()


def test_token_mismatch_warns_without_aborting(
    prepared_source: tuple[dict, MultiViewContract], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep measured engine counts and the warning rather than inventing a token margin."""
    source, contract = prepared_source
    monkeypatch.setattr(MultiViewAdapter, "count_tokens", Mock(return_value=100))
    prepared = _prepare(source, contract)
    generated = multi_view.postprocess(
        {
            **prepared,
            "generated_text": "Caption",
            "num_input_tokens": 101,
            "num_generated_tokens": 1,
        }
    )
    warnings = []
    monkeypatch.setattr(multi_view.logger, "warning", lambda *args: warnings.append(args))
    output = multi_view.canonicalize_batch(
        pa.Table.from_pylist([generated]),
        contract=contract,
        result_schema=resolve_bindings(contract.config).spec.result_schema,
    )
    assert len(warnings) == 1
    metadata = output[contract.fields.names[1]][0].as_py()
    assert metadata["status"] == "success"
    assert metadata["prompt_token_count"] == 101
