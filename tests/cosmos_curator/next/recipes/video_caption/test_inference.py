# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared caption plan: media fetch, vLLM transform configuration, and terminal rows."""

import base64
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
import tenacity
from botocore.exceptions import ClientError

from cosmos_curator.core.utils.pixi_runtime_envs import ray_data_gpu_runtime_env
from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.inference.vllm import VllmProcessorConfig, VllmStageMemory
from cosmos_curator.next.recipes.video_caption import inference
from cosmos_curator.next.recipes.video_caption.config import ResolvedVideoCaptionConfig, VideoCaptionExecutionConfig
from cosmos_curator.next.recipes.video_caption.contracts import (
    DEFAULT_PROMPT,
    MAX_OUTPUT_TOKENS,
    QWEN3_8_INFERENCE,
    CaptionInferenceBindings,
    CaptionModelSpec,
    build_terminal_result_row,
    caption_contract_digest,
    resolved_sampling_params,
)
from cosmos_curator.next.recipes.video_caption.inference import (
    CaptionRequest,
    MediaColumns,
    canonicalize_llm_batch,
    caption_llm_postprocess,
    caption_llm_preprocess,
    fetch_media_batch,
)
from cosmos_curator.next.recipes.video_transcode.contracts import CLIP_SCHEMA
from cosmos_curator.next.utils import media_reader

_CLIP_MEDIA = MediaColumns(uri="clip_uri", size="clip_size_bytes")
# Rows as the shared enrichment reader yields them for READ_COLUMNS.
_WORK_SCHEMA = pa.schema(
    [
        CLIP_SCHEMA.field("clip_id"),
        CLIP_SCHEMA.field("clip_uri"),
        CLIP_SCHEMA.field("clip_size_bytes"),
        *ROW_ADDRESS_FIELDS,
    ]
)


@dataclass(frozen=True)
class _RecordedTransform:
    """The config and row hooks this recipe handed the shared vLLM builder."""

    config: VllmProcessorConfig
    preprocess: Any
    postprocess: Any


@pytest.fixture
def recorded_transforms(monkeypatch: pytest.MonkeyPatch) -> list[_RecordedTransform]:
    """Intercept the shared builder so tests assert what this recipe decides.

    Processor construction, the compatibility shim, the replica range, and exact
    batching belong to the shared builder and are tested in ``next/inference``.
    """
    recorded: list[_RecordedTransform] = []

    def record(
        config: VllmProcessorConfig,
        *,
        preprocess: Any,  # noqa: ANN401 -- the recipe's hook partials
        postprocess: Any,  # noqa: ANN401 -- the recipe's hook partials
    ) -> Callable[[Any], Any]:
        recorded.append(_RecordedTransform(config, preprocess, postprocess))
        return lambda dataset: dataset

    monkeypatch.setattr(inference, "build_vllm_transform", record)
    return recorded


def _s3_client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": "request failed"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "GetObject",
    )


def test_media_fetch_uses_exact_bytes_and_cross_node_data_url(tmp_path: Path) -> None:
    """Media bytes are length-checked and embedded in an MP4 data URL."""
    payload = b"\x00\x00\x00\x18ftypmp42"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(payload)
    source = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "row_offset": 0,
                "clip_id": "clip",
                "clip_uri": str(clip),
                "clip_size_bytes": len(payload),
            }
        ],
        schema=_WORK_SCHEMA,
    )

    fetched = fetch_media_batch(
        source,
        media=_CLIP_MEDIA,
        storage_profile="default",
        attempts=2,
    ).to_pylist()[0]

    assert fetched["video_data_url"] == f"data:video/mp4;base64,{base64.b64encode(payload).decode('ascii')}"
    assert fetched["download_error_type"] is None
    assert fetched["download_error_message"] is None


@pytest.mark.parametrize(
    ("uri", "size", "message"),
    [
        ("/does/not/exist.mp4", 10, "missing"),
        ("existing", 99, "expected 99 bytes"),
        ("https://example.com/clip.mp4", 10, "does not name a readable object"),
    ],
)
def test_item_media_failures_become_rows(
    tmp_path: Path,
    uri: str,
    size: int,
    message: str,
) -> None:
    """Deterministic missing, malformed, and unsupported media become item errors."""
    if uri == "existing":
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"short")
        uri = str(path)
    source = pa.Table.from_pylist(
        [{"fragment_id": 0, "row_offset": 0, "clip_id": "clip", "clip_uri": uri, "clip_size_bytes": size}],
        schema=_WORK_SCHEMA,
    )

    fetched = fetch_media_batch(
        source,
        media=_CLIP_MEDIA,
        storage_profile="default",
        attempts=1,
    ).to_pylist()[0]

    assert fetched["video_data_url"] is None
    assert fetched["download_error_type"] == "ItemMediaError"
    assert message in fetched["download_error_message"]


def test_invalid_recorded_sizes_do_not_stop_valid_rows(tmp_path: Path) -> None:
    """Bad row descriptors become item errors while later rows still receive media."""
    payload = b"clip"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(payload)
    source = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "row_offset": index,
                "clip_id": f"clip-{index}",
                "clip_uri": str(clip) if size > 0 else "/unused.mp4",
                "clip_size_bytes": size,
            }
            for index, size in enumerate((0, -1, len(payload)))
        ],
        schema=_WORK_SCHEMA,
    )

    rows = fetch_media_batch(source, media=_CLIP_MEDIA, storage_profile="default", attempts=1).to_pylist()

    assert [row["clip_id"] for row in rows] == ["clip-0", "clip-1", "clip-2"]
    for row, size in zip(rows[:2], (0, -1), strict=True):
        assert row["video_data_url"] is None
        assert row["download_error_type"] == "ItemMediaError"
        assert row["download_error_message"] == f"MP4: recorded size must be positive, got {size} bytes"
    assert rows[2]["video_data_url"] == f"data:video/mp4;base64,{base64.b64encode(payload).decode('ascii')}"
    assert rows[2]["download_error_type"] is None
    assert rows[2]["download_error_message"] is None


def test_shared_media_failure_stops_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated shared filesystem failures stop processing instead of becoming rows."""
    source = pa.Table.from_pylist(
        [{"fragment_id": 0, "row_offset": 0, "clip_id": "clip", "clip_uri": "/clip", "clip_size_bytes": 1}],
        schema=_WORK_SCHEMA,
    )
    attempts = 0

    def unavailable(_reader: object, uri: str) -> bytes:
        del uri
        nonlocal attempts
        attempts += 1
        msg = "shared mount unavailable"
        raise media_reader.MediaTransportError(msg)

    monkeypatch.setattr(media_reader.MediaObjectReader, "_download", unavailable)
    monkeypatch.setattr(media_reader.MediaObjectReader, "_size_bytes", lambda *_: 1)
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda _: None)

    with pytest.raises(media_reader.MediaTransportError, match="shared mount unavailable"):
        fetch_media_batch(
            source,
            media=_CLIP_MEDIA,
            storage_profile="default",
            attempts=3,
        )
    assert attempts == 3


@pytest.mark.parametrize(
    ("code", "status"),
    [("SlowDown", 503), ("RequestTimeout", 400), ("503", 503)],
)
def test_transient_s3_client_errors_use_the_retry_budget(
    code: str,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient service responses retry and can recover within the configured budget."""
    calls = 0

    def flaky_read(_prefix: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise _s3_client_error(code, status)
        return b"clip"

    monkeypatch.setattr(
        media_reader,
        "get_storage_client",
        lambda *_a, **_k: SimpleNamespace(
            stat=lambda _: SimpleNamespace(size_bytes=4), download_object_as_bytes=flaky_read
        ),
    )
    inference._media_reader.cache_clear()
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda _: None)

    payload = inference.read_and_validate_media(
        "s3://bucket/clip.mp4", storage_profile="default", attempts=3, expected_size=4
    )

    assert payload == b"clip"
    assert calls == 3


def test_permanent_s3_client_error_fails_without_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Authentication and other permanent shared failures stop the phase immediately."""
    calls = 0

    def denied(_prefix: object) -> bytes:
        nonlocal calls
        calls += 1
        code = "AccessDenied"
        raise _s3_client_error(code, 403)

    monkeypatch.setattr(media_reader, "get_storage_client", lambda *_a, **_k: SimpleNamespace(stat=denied))
    inference._media_reader.cache_clear()

    with pytest.raises(media_reader.MediaSystemicError, match="AccessDenied"):
        inference.read_and_validate_media(
            "s3://bucket/clip.mp4", storage_profile="default", attempts=3, expected_size=4
        )
    assert calls == 1


def test_preprocess_matches_the_caption_contract() -> None:
    """Preprocessing emits the exact Qwen message and does not resample prepared frames."""
    video_data_url = "data:video/mp4;base64,AAAA"
    row = {"video_data_url": video_data_url, "download_error_type": None}

    output = caption_llm_preprocess(
        row,
        request_mm_processor_kwargs=CaptionInferenceBindings().request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(CaptionInferenceBindings()),
    )

    assert output["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_data_url}},
                {"type": "text", "text": DEFAULT_PROMPT},
            ],
        }
    ]
    assert "video_data_url" not in row
    assert output["sampling_params"] == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    assert output["mm_processor_kwargs"] == {"do_sample_frames": False}


def test_download_error_bypasses_llm() -> None:
    """A terminal download failure is marked for every LLM stage to bypass."""
    output = caption_llm_preprocess(
        {"download_error_type": "ItemMediaError", "download_error_message": "missing"},
        request_mm_processor_kwargs=CaptionInferenceBindings().request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(CaptionInferenceBindings()),
    )

    assert output == {
        "__inference_error__": "ItemMediaError: missing",
        "sampling_params": resolved_sampling_params(CaptionInferenceBindings()),
    }


def test_preprocess_prefers_exact_rendered_prompt_without_formatting() -> None:
    """A context stage can supply one exact prompt while unrelated braces remain literal."""
    rendered = "context {unrelated} bytes"
    output = caption_llm_preprocess(
        {
            "video_data_url": "data:video/mp4;base64,AAAA",
            "rendered_prompt": rendered,
            "download_error_type": None,
        },
        prompt_template="fallback must not be used",
        request_mm_processor_kwargs={},
        sampling_params={"max_tokens": 1},
    )

    assert output["messages"][0]["content"][1] == {"type": "text", "text": rendered}


def test_download_error_preserves_identity_through_terminal_adapter(
    caption_spec: CaptionModelSpec,
    caption_request: CaptionRequest,
) -> None:
    """Download failure normalization retains physical identity in the terminal row."""
    source = {
        "fragment_id": 2,
        "row_offset": 3,
        "clip_id": "clip",
        "video_data_url": None,
        "download_error_type": "ItemMediaError",
        "download_error_message": "missing",
    }
    preprocessed = source | caption_llm_preprocess(
        source,
        request_mm_processor_kwargs=CaptionInferenceBindings().request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(CaptionInferenceBindings()),
    )
    terminal = canonicalize_llm_batch(
        pa.Table.from_pylist([preprocessed]),
        request=caption_request,
    ).to_pylist()[0]

    assert (terminal["fragment_id"], terminal["row_offset"], terminal["clip_id"]) == (2, 3, "clip")
    assert terminal[caption_spec.metadata_field_name]["status"] == "error"


def test_llm_processor_configures_the_shared_transform(
    caption_spec: CaptionModelSpec,
    recorded_transforms: list[_RecordedTransform],
) -> None:
    """The recipe hands the shared builder its measured reservations, exact batches, and caption hooks."""
    inference._build_llm_processor(
        VideoCaptionExecutionConfig(),
        caption_spec.runtime_model_dir,
        ("clip_id",),
        inference_bindings=QWEN3_8_INFERENCE,
        concurrency=(3, 4),
    )

    (recorded,) = recorded_transforms
    assert recorded.config == VllmProcessorConfig(
        model=str(caption_spec.runtime_model_dir),
        batch_size=32,
        concurrency=(3, 4),
        max_concurrent_batches=8,
        runtime_env=ray_data_gpu_runtime_env("default"),
        prepare_multimodal=True,
        stage_memory=VllmStageMemory(preparation=24 * 1024**3, forwarding=16 * 1024**3),
        chat_template_kwargs={"enable_thinking": False},
        tokenize_in_engine=True,
        exact_batches=True,
        engine_kwargs={"media_io_kwargs": {"video": {"num_frames": -1, "fps": 2}}},
    )
    assert recorded.preprocess.func is caption_llm_preprocess
    assert recorded.preprocess.keywords == {
        "assistant_prefill": None,
        "prompt_template": DEFAULT_PROMPT,
        "request_mm_processor_kwargs": {"do_sample_frames": False},
        "sampling_params": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "max_tokens": 2_048,
        },
    }
    assert recorded.postprocess.func is caption_llm_postprocess
    assert recorded.postprocess.keywords == {"staged_binding_columns": ("clip_id",), "carried_result_columns": ()}


def test_llm_processor_applies_model_runtime_bindings(
    caption_spec: CaptionModelSpec,
    recorded_transforms: list[_RecordedTransform],
) -> None:
    """The shared transform receives both model bindings and explicit execution settings."""
    execution = VideoCaptionExecutionConfig(max_num_batched_tokens=8_192, gpu_memory_utilization=0.9)
    bindings = CaptionInferenceBindings(
        assistant_prefill="<think></think>",
        chat_template_kwargs={},
        video_fps=4,
        prepare_model_config_kwargs={"hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]}},
        request_mm_processor_kwargs={},
        engine_kwargs={"mm_encoder_tp_mode": "data"},
    )

    inference._build_llm_processor(
        execution,
        caption_spec.runtime_model_dir,
        ("clip_id",),
        inference_bindings=bindings,
        concurrency=(1, 1),
    )

    (recorded,) = recorded_transforms
    assert recorded.preprocess.func is caption_llm_preprocess
    assert recorded.preprocess.keywords == {
        "assistant_prefill": "<think></think>",
        "prompt_template": DEFAULT_PROMPT,
        "request_mm_processor_kwargs": {},
        "sampling_params": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
            "max_tokens": 2_048,
        },
    }
    assert recorded.config.tokenize_in_engine is False
    assert recorded.config.chat_template_kwargs == {}
    assert recorded.config.prepare_model_config_kwargs == {
        "hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]},
    }
    assert recorded.config.engine_kwargs == {
        "media_io_kwargs": {"video": {"num_frames": -1, "fps": 4}},
        "mm_encoder_tp_mode": "data",
        "max_num_batched_tokens": 8_192,
        "gpu_memory_utilization": 0.9,
    }


@pytest.mark.parametrize(
    ("execution", "binding_engine_kwargs", "expected"),
    [
        pytest.param({}, {}, None, id="unset-leaves-vllm-default"),
        pytest.param({"max_model_len": 32_768}, {}, 32_768, id="execution-setting-reaches-engine"),
        pytest.param({"max_model_len": 32_768}, {"max_model_len": 8_192}, 32_768, id="execution-wins-over-binding"),
        pytest.param({}, {"max_model_len": 8_192}, 8_192, id="binding-kept-when-unset"),
    ],
)
def test_llm_processor_max_model_len_resolution(
    tmp_path: Path,
    caption_spec: CaptionModelSpec,
    recorded_transforms: list[_RecordedTransform],
    execution: dict[str, object],
    binding_engine_kwargs: dict[str, object],
    expected: int | None,
) -> None:
    """An explicit execution limit overrides the model binding; otherwise the engine default is untouched."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "input": {
                "media_root": str(tmp_path / "media"),
                "clips_lance_uri": str(tmp_path / "clips.lance"),
            },
            "model": {"name": caption_spec.variant},
            "output": {"staging_root_uri": str(tmp_path / "staging")},
            "execution": execution,
        }
    )

    inference._build_llm_processor(
        config.execution,
        caption_spec.runtime_model_dir,
        ("clip_id",),
        inference_bindings=CaptionInferenceBindings(engine_kwargs=binding_engine_kwargs),
        concurrency=(1, 1),
    )

    (recorded,) = recorded_transforms
    assert recorded.config.max_model_len == expected
    assert "max_model_len" not in recorded.config.engine_kwargs


def test_llm_processor_deep_copies_model_engine_kwargs(
    tmp_path: Path,
    caption_spec: CaptionModelSpec,
    recorded_transforms: list[_RecordedTransform],
) -> None:
    """Each processor build receives fresh nested model engine settings."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "input": {
                "media_root": str(tmp_path / "media"),
                "clips_lance_uri": str(tmp_path / "clips.lance"),
            },
            "model": {"name": caption_spec.variant},
            "output": {"staging_root_uri": str(tmp_path / "staging")},
        }
    )
    bindings = CaptionInferenceBindings(
        prepare_model_config_kwargs={"hf_overrides": {"architectures": ["Cosmos3ForConditionalGeneration"]}},
        engine_kwargs={"limit_mm_per_prompt": {"images": 0, "video": 1}},
    )

    for _ in range(2):
        inference._build_llm_processor(
            config.execution,
            caption_spec.runtime_model_dir,
            ("clip_id",),
            inference_bindings=bindings,
            concurrency=(1, 1),
        )

    first, second = (recorded.config for recorded in recorded_transforms)
    first.engine_kwargs["limit_mm_per_prompt"]["video"] = 9
    first.prepare_model_config_kwargs["hf_overrides"]["architectures"][0] = "other"

    assert second.engine_kwargs["limit_mm_per_prompt"] == {"images": 0, "video": 1}
    assert second.prepare_model_config_kwargs["hf_overrides"] == {"architectures": ["Cosmos3ForConditionalGeneration"]}
    assert bindings.prepare_model_config_kwargs["hf_overrides"] == {
        "architectures": ["Cosmos3ForConditionalGeneration"]
    }
    assert bindings.engine_kwargs["limit_mm_per_prompt"] == {"images": 0, "video": 1}


@pytest.mark.parametrize(
    ("reserved_key", "message"),
    [
        ("tensor_parallel_size", r"must not duplicate typed VllmProcessorConfig fields \['tensor_parallel_size'\]"),
        ("pipeline_parallel_size", r"must not duplicate typed VllmProcessorConfig fields \['pipeline_parallel_size'\]"),
        ("media_io_kwargs", "cannot override shared engine setting: media_io_kwargs"),
    ],
)
def test_llm_processor_rejects_model_overrides_of_shared_engine_settings(
    tmp_path: Path,
    caption_spec: CaptionModelSpec,
    reserved_key: str,
    message: str,
) -> None:
    """A model binding cannot retune parallelism or frame decode behind the shared builder."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "input": {
                "media_root": str(tmp_path / "media"),
                "clips_lance_uri": str(tmp_path / "clips.lance"),
            },
            "model": {"name": caption_spec.variant},
            "output": {"staging_root_uri": str(tmp_path / "staging")},
        }
    )
    bindings = CaptionInferenceBindings(engine_kwargs={reserved_key: "ignored"})

    with pytest.raises(ValueError, match=message):
        inference._build_llm_processor(
            config.execution,
            caption_spec.runtime_model_dir,
            ("clip_id",),
            inference_bindings=bindings,
            concurrency=(1, 1),
        )


def test_llm_processor_rejects_model_override_of_shared_preparation_setting(
    tmp_path: Path,
    caption_spec: CaptionModelSpec,
) -> None:
    """A model binding cannot replace the shared prepared-video settings."""
    config = ResolvedVideoCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-caption",
            "input": {
                "media_root": str(tmp_path / "media"),
                "clips_lance_uri": str(tmp_path / "clips.lance"),
            },
            "model": {"name": caption_spec.variant},
            "output": {"staging_root_uri": str(tmp_path / "staging")},
        }
    )

    with pytest.raises(ValueError, match=r"must not override shared model settings \['media_io_kwargs'\]"):
        inference._build_llm_processor(
            config.execution,
            caption_spec.runtime_model_dir,
            ("clip_id",),
            inference_bindings=CaptionInferenceBindings(prepare_model_config_kwargs={"media_io_kwargs": {}}),
            concurrency=(1, 1),
        )


def test_postprocess_keeps_only_small_identity_and_token_values() -> None:
    """Successful LLM output drops media and multimodal intermediates."""
    output = caption_llm_postprocess(
        {
            "fragment_id": 2,
            "row_offset": 3,
            "clip_id": "clip",
            "generated_text": "caption",
            "num_input_tokens": 4,
            "num_generated_tokens": 5,
            "video_data_url": "large",
        },
        staged_binding_columns=("clip_id",),
    )

    assert output == {
        "fragment_id": 2,
        "row_offset": 3,
        "clip_id": "clip",
        "caption_text": "caption",
        "prompt_token_count": 4,
        "generated_token_count": 5,
    }


def test_postprocess_carries_only_declared_small_context_values() -> None:
    """Context digest crosses the shared engine boundary without transient prompt or media bytes."""
    output = caption_llm_postprocess(
        {
            "fragment_id": 2,
            "row_offset": 3,
            "episode_id": "episode",
            "context_digest": "c" * 64,
            "rendered_prompt": "large prompt",
            "video_data_url": "large video",
            "generated_text": "caption",
        },
        staged_binding_columns=("episode_id",),
        carried_result_columns=("context_digest",),
    )

    assert output == {
        "fragment_id": 2,
        "row_offset": 3,
        "episode_id": "episode",
        "context_digest": "c" * 64,
        "caption_text": "caption",
        "prompt_token_count": None,
        "generated_token_count": None,
    }


def test_canonicalization_emits_success_truncated_and_error_rows(
    caption_spec: CaptionModelSpec,
    caption_request: CaptionRequest,
) -> None:
    """Ray LLM shapes normalize into all three canonical terminal states."""
    raw = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "row_offset": 0,
                "clip_id": "success",
                "caption_text": "caption",
                "prompt_token_count": 7,
                "generated_token_count": 9,
                "download_error_type": None,
                "__inference_error__": "",
            },
            {
                "fragment_id": 0,
                "row_offset": 1,
                "clip_id": "truncated",
                "caption_text": "long caption",
                "prompt_token_count": 7,
                "generated_token_count": MAX_OUTPUT_TOKENS,
                "download_error_type": None,
                "__inference_error__": "",
            },
            {
                "fragment_id": 0,
                "row_offset": 2,
                "clip_id": "error",
                "download_error_type": "ItemMediaError",
                "__inference_error__": "ItemMediaError: missing",
            },
        ]
    )

    terminal = canonicalize_llm_batch(raw, request=caption_request)
    rows = terminal.to_pylist()

    assert terminal.schema.equals(caption_request.result_schema, check_metadata=True)
    assert [row[caption_spec.metadata_field_name]["status"] for row in rows] == ["success", "truncated", "error"]
    assert rows[2][caption_spec.caption_field_name] is None
    assert rows[2][caption_spec.metadata_field_name]["error_type"] == "ItemMediaError"


def test_canonicalization_uses_the_model_bound_output_limit(
    caption_spec: CaptionModelSpec,
    caption_request: CaptionRequest,
) -> None:
    """Terminal state follows the model binding's request limit, not a module default."""
    request = replace(caption_request, inference=CaptionInferenceBindings(sampling_params={"max_tokens": 5}))
    raw = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "row_offset": 0,
                "clip_id": "model-bound-limit",
                "caption_text": "caption",
                "prompt_token_count": 7,
                "generated_token_count": 5,
                "download_error_type": None,
                "__inference_error__": "",
            }
        ]
    )

    terminal = canonicalize_llm_batch(raw, request=request).to_pylist()[0]

    assert terminal[caption_spec.metadata_field_name]["status"] == "truncated"


@pytest.mark.parametrize("count", [True, 1.5, float("nan"), float("inf"), "5"])
def test_canonicalization_rejects_invalid_token_counts(caption_request: CaptionRequest, count: object) -> None:
    """Only whole numeric counts can survive the conversion back to integers."""
    batch = pa.table({"clip_id": ["clip"], "caption_text": ["caption"], "generated_token_count": [count]})
    with pytest.raises(TypeError, match="token counts"):
        canonicalize_llm_batch(batch, request=caption_request)


def test_preprocess_pops_and_base64_encodes_in_memory_clip_bytes() -> None:
    """In-memory clip_bytes is popped and base64-encoded into the exact MP4 data URL."""
    payload = b"\x00\x00\x00\x18ftypmp42"
    row = {"clip_id": "c1", "clip_bytes": payload}

    output = caption_llm_preprocess(
        row,
        request_mm_processor_kwargs=CaptionInferenceBindings().request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(CaptionInferenceBindings()),
    )

    assert "clip_bytes" not in row
    expected_url = f"data:video/mp4;base64,{base64.b64encode(payload).decode('ascii')}"
    assert output["messages"][0]["content"][0] == {"type": "video_url", "video_url": {"url": expected_url}}

    with pytest.raises(ValueError, match="non-empty"):
        caption_llm_preprocess(
            {"clip_id": "c1", "clip_bytes": b""},
            request_mm_processor_kwargs={},
            sampling_params={"max_tokens": 1},
        )
    with pytest.raises(TypeError, match="bytes-like"):
        caption_llm_preprocess(
            {"clip_id": "c1", "clip_bytes": 123},
            request_mm_processor_kwargs={},
            sampling_params={"max_tokens": 1},
        )


@pytest.mark.parametrize(
    ("skipped", "marker"),
    [
        ({"clip_id": None}, inference._SKIP_NON_CLIP_SENTINEL),
        (
            {"clip_id": "missing", "download_error_type": "ItemMediaError", "download_error_message": "missing"},
            "ItemMediaError: missing",
        ),
    ],
    ids=["non-clip", "download-error"],
)
def test_sampling_params_stay_integral_when_ray_combines_separate_blocks(skipped: dict[str, Any], marker: str) -> None:
    """VLLM requires integer sampling parameters even when a whole input block skips inference."""
    from ray.llm._internal.batch.processor.base import wrap_preprocess  # noqa: PLC0415

    preprocess = wrap_preprocess(
        partial(
            caption_llm_preprocess,
            request_mm_processor_kwargs=QWEN3_8_INFERENCE.request_mm_processor_kwargs,
            sampling_params=resolved_sampling_params(QWEN3_8_INFERENCE),
        ),
        "__data",
    )
    clip = {"clip_id": "clip", "clip_bytes": b"mp4"}
    blocks = [pa.Table.from_pylist([preprocess(row)]) for row in (clip, skipped | {"clip_bytes": b"unused"})]
    # Ray aligns separately inferred structs and combines their chunks before NumPy conversion.
    combined = pa.concat_tables(blocks, promote_options="default")["__data"].combine_chunks()
    valid, bypassed = combined.to_numpy(zero_copy_only=False)
    assert "clip_bytes" not in valid
    assert "clip_bytes" not in bypassed
    assert bypassed["__inference_error__"] == marker
    assert bypassed["messages"] is None
    assert valid["__inference_error__"] == ""
    assert type(valid["sampling_params"]["top_k"]) is int
    assert type(valid["sampling_params"]["max_tokens"]) is int


def test_postprocess_allows_omitting_row_addresses_and_rejects_partial_address() -> None:
    """Append-mode postprocess works without fragment_id/row_offset and rejects half-addressed rows."""
    output = caption_llm_postprocess(
        {
            "source_id": "s1",
            "span_id": "sp1",
            "clip_id": "c1",
            "generated_text": "a caption",
            "num_input_tokens": 10,
            "num_generated_tokens": 4,
        },
        staged_binding_columns=("clip_id",),
        carried_result_columns=("source_id", "span_id"),
    )

    assert output == {
        "clip_id": "c1",
        "source_id": "s1",
        "span_id": "sp1",
        "caption_text": "a caption",
        "prompt_token_count": 10,
        "generated_token_count": 4,
    }

    with pytest.raises(ValueError, match="requires both fragment_id and row_offset"):
        caption_llm_postprocess(
            {"fragment_id": 0, "clip_id": "c1", "generated_text": "x"},
            staged_binding_columns=("clip_id",),
        )


def test_canonicalize_append_mode_mixed_clips_and_non_clip_rows(
    caption_spec: CaptionModelSpec,
) -> None:
    """Mixed in-memory clip and non-clip rows flow through Ray's pre/post wrappers into append schema."""
    from ray.llm._internal.batch.processor.base import wrap_postprocess, wrap_preprocess  # noqa: PLC0415

    digest = caption_contract_digest(caption_spec)
    result_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("span_id", pa.string()),
            pa.field("clip_id", pa.string()),
            pa.field("transcode_error_type", pa.string()),
            *caption_spec.fields,
        ]
    )
    request = CaptionRequest(
        media=None,
        identity_columns=("clip_id",),
        carried_result_columns=("source_id", "span_id", "transcode_error_type"),
        prompt_template=DEFAULT_PROMPT,
        build_terminal_row=partial(build_terminal_result_row, spec=caption_spec, digest=digest),
        result_schema=result_schema,
        inference=QWEN3_8_INFERENCE,
    )
    wrapped_pre = wrap_preprocess(
        partial(
            caption_llm_preprocess,
            request_mm_processor_kwargs=QWEN3_8_INFERENCE.request_mm_processor_kwargs,
            sampling_params=resolved_sampling_params(QWEN3_8_INFERENCE),
        ),
        "__data",
    )
    wrapped_post = wrap_postprocess(
        partial(
            caption_llm_postprocess,
            staged_binding_columns=request.identity_columns,
            carried_result_columns=request.carried_result_columns,
        ),
        "__data",
        include_error_column=False,
    )

    input_rows = [
        {"source_id": "s1", "span_id": "sp1", "clip_id": "c1", "transcode_error_type": None, "clip_bytes": b"mp4-1"},
        {"source_id": "s1", "span_id": "sp2", "clip_id": "c2", "transcode_error_type": None, "clip_bytes": b"mp4-2"},
        {"source_id": "s1", "span_id": "sp3", "clip_id": None, "transcode_error_type": "no_frames", "clip_bytes": None},
        {"source_id": "s2", "span_id": None, "clip_id": None, "transcode_error_type": None, "clip_bytes": None},
    ]
    # Ray packs the preprocessed rows into one Arrow struct before checking the error marker.
    preprocessed = pa.Table.from_pylist([wrapped_pre(dict(row)) for row in input_rows])
    engine_rows = preprocessed["__data"].to_pylist()
    for index, data in enumerate(engine_rows):
        assert "clip_bytes" not in data
        if data.get("__inference_error__", "") == "":
            # Simulate vLLM engine output on normal clip rows only.
            data["generated_text"] = f"caption-{index}"
            data["num_input_tokens"] = 12
            data["num_generated_tokens"] = MAX_OUTPUT_TOKENS if index == 1 else 5

    # Ray converts the engine's Arrow struct to NumPy for detokenization. Skipped rows make the counts nullable.
    detokenizer_rows = pa.array(engine_rows).to_numpy(zero_copy_only=False).tolist()
    postprocessed_rows = [wrapped_post({"__data": data}) for data in detokenizer_rows]
    terminal = canonicalize_llm_batch(pa.Table.from_pylist(postprocessed_rows), request=request)

    assert terminal.schema.equals(result_schema, check_metadata=True)
    rows = terminal.to_pylist()
    assert rows[0][caption_spec.caption_field_name] == "caption-0"
    assert rows[0][caption_spec.metadata_field_name]["status"] == "success"
    assert rows[0][caption_spec.metadata_field_name]["prompt_token_count"] == 12
    assert rows[0][caption_spec.metadata_field_name]["generated_token_count"] == 5
    assert rows[1][caption_spec.caption_field_name] == "caption-1"
    assert rows[1][caption_spec.metadata_field_name]["status"] == "truncated"
    assert rows[1][caption_spec.metadata_field_name]["generated_token_count"] == MAX_OUTPUT_TOKENS
    # Non-clip transcode error and source outcome rows pass through with null caption & metadata.
    for row, expected_source, expected_span, expected_err in (
        (rows[2], "s1", "sp3", "no_frames"),
        (rows[3], "s2", None, None),
    ):
        assert (row["source_id"], row["span_id"], row["clip_id"], row["transcode_error_type"]) == (
            expected_source,
            expected_span,
            None,
            expected_err,
        )
        assert row[caption_spec.caption_field_name] is None
        assert row[caption_spec.metadata_field_name] is None

    # All-non-clip batch produces valid typed nulls.
    all_non_clip = canonicalize_llm_batch(pa.Table.from_pylist(postprocessed_rows[2:]), request=request)
    assert all_non_clip.schema.equals(result_schema, check_metadata=True)
    assert all_non_clip[caption_spec.caption_field_name].to_pylist() == [None, None]
    assert all_non_clip[caption_spec.metadata_field_name].to_pylist() == [None, None]


def test_canonicalize_enforces_carried_result_columns_and_non_clip_projection(
    caption_spec: CaptionModelSpec,
) -> None:
    """Without enrichment tags the builder still nulls only caption fields and detects missing passthroughs."""
    digest = caption_contract_digest(caption_spec)
    result_schema = pa.schema(
        [
            pa.field("source_id", pa.string(), nullable=False),
            pa.field("clip_id", pa.string()),
            pa.field("error_message", pa.string()),
            *(field.remove_metadata() for field in caption_spec.fields),
        ]
    )
    missing_carried_request = CaptionRequest(
        media=None,
        identity_columns=("clip_id",),
        carried_result_columns=("source_id",),
        prompt_template=DEFAULT_PROMPT,
        build_terminal_row=partial(build_terminal_result_row, spec=caption_spec, digest=digest),
        result_schema=result_schema,
        inference=QWEN3_8_INFERENCE,
    )
    clip_batch = pa.Table.from_pylist(
        [
            {
                "source_id": "s1",
                "clip_id": "c1",
                "caption_text": "hello",
                "prompt_token_count": 5,
                "generated_token_count": 2,
            }
        ]
    )
    with pytest.raises(ValueError, match="error_message"):
        canonicalize_llm_batch(clip_batch, request=missing_carried_request)

    full_request = replace(missing_carried_request, carried_result_columns=("source_id", "error_message"))
    non_clip_with_stale_caption = pa.Table.from_pylist(
        [
            {
                "source_id": "s2",
                "clip_id": None,
                "error_message": "source read failed",
                caption_spec.caption_field_name: "stale-should-not-leak",
                "__inference_error__": inference._SKIP_NON_CLIP_SENTINEL,
            }
        ]
    )
    with pytest.raises(ValueError, match="error_message"):
        canonicalize_llm_batch(non_clip_with_stale_caption, request=missing_carried_request)

    canonical = canonicalize_llm_batch(non_clip_with_stale_caption, request=full_request).to_pylist()[0]
    assert canonical["source_id"] == "s2"
    assert canonical["error_message"] == "source read failed"
    assert canonical[caption_spec.caption_field_name] is None
    assert canonical[caption_spec.metadata_field_name] is None

    half_addressed_non_clip = pa.Table.from_pylist(
        [
            {
                "fragment_id": 0,
                "source_id": "s2",
                "clip_id": None,
                "error_message": None,
                "__inference_error__": inference._SKIP_NON_CLIP_SENTINEL,
            }
        ]
    )
    with pytest.raises(ValueError, match="requires both fragment_id and row_offset"):
        canonicalize_llm_batch(half_addressed_non_clip, request=full_request)
