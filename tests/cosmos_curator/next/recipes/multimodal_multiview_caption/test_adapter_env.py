# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapter delivery through the pinned parser, template, tokenizer and renderer."""

import base64
from typing import Any

import numpy as np
import pytest

from cosmos_curator.models.registry import validate_model_directory
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import ResolvedMultiviewCaptionConfig
from cosmos_curator.next.recipes.multimodal_multiview_caption.contracts import MultiViewContract
from cosmos_curator.next.recipes.multimodal_multiview_caption.processing import preprocess


@pytest.mark.env("default")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame_count", "height", "width"),
    [(1, 64, 96), (3, 64, 96), (20, 64, 96), (20, 832, 1472), (26, 832, 1472)],
)
async def test_four_views_reach_pinned_model_processor(
    frame_count: int, height: int, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deliver distinct ordered views, including native short/odd padding, without resampling."""
    config = ResolvedMultiviewCaptionConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "multimodal-multiview-caption",
            "input": {"episodes_lance_uri": "/data/episodes.lance"},
            "context": {
                "variant": "video_only",
                "cameras": [{"camera_key": key} for key in ("front", "left", "rear", "right")],
            },
            "inference": {"prompt": {"mode": "default"}},
            "execution": {"media_batch_size": 1, "inference_batch_size": 1, "max_concurrent_batches": 1},
        }
    )
    contract = MultiViewContract.resolve(config)
    monkeypatch.setenv("VLLM_MAX_MEDIA_PREPROCESSING_BYTES", str(contract.adapter.vllm_max_media_preprocessing_bytes))

    from ray.llm._internal.batch.stages.chat_template_stage import ChatTemplateUDF  # noqa: PLC0415
    from ray.llm._internal.batch.stages.prepare_multimodal_stage import PrepareMultimodalUDF  # noqa: PLC0415
    from ray.llm._internal.batch.stages.tokenize_stage import TokenizeUDF  # noqa: PLC0415
    from vllm import envs  # noqa: PLC0415
    from vllm.engine.arg_utils import EngineArgs  # noqa: PLC0415
    from vllm.renderers import renderer_from_config  # noqa: PLC0415

    assert contract.adapter.vllm_max_media_preprocessing_bytes == envs.VLLM_MAX_MEDIA_PREPROCESSING_BYTES
    model = str(validate_model_directory(contract.model.runtime_model_dir, model_key=contract.model.key))
    inference = contract.adapter.inference(4)
    videos = [np.full((frame_count, height, width, 3), 30 + index * 50, dtype=np.uint8) for index in range(4)]
    if frame_count == 3:
        for index, video in enumerate(videos):
            video[:] = np.array([18, 30, 42], dtype=np.uint8)[:, None, None, None] + index * 50
    video_urls = [
        "data:video/mp4;base64," + base64.b64encode(contract.adapter.encode(video)).decode("ascii") for video in videos
    ]
    episode = {"start_ns": 2_000_000_000, "exclusive_end_ns": 2_000_000_000 + frame_count * 500_000_000}
    messages = contract.messages(episode, video_urls)
    prepared_count = contract.adapter.count_tokens(model, messages, videos)
    contract.adapter.check_tokens(prepared_count)
    if frame_count == 26:
        assert prepared_count > 0.95 * (contract.adapter.max_model_len - contract.adapter.max_output_tokens)
    engine_config = EngineArgs(model=model, **dict(inference.engine_kwargs)).create_engine_config()
    renderer = renderer_from_config(engine_config)
    prepare = PrepareMultimodalUDF(
        "__data",
        [],
        {
            "model": model,
            **dict(inference.prepare_model_config_kwargs),
            "max_model_len": contract.adapter.max_model_len,
            "media_io_kwargs": dict(inference.engine_kwargs)["media_io_kwargs"],
        },
        "openai",
    )
    template = ChatTemplateUDF("__data", [], model, chat_template_kwargs=dict(inference.chat_template_kwargs))
    tokenize = TokenizeUDF("__data", [], model)
    row = preprocess({"episode": episode, "video_urls": video_urls, "error_type": None}, contract=contract)
    row[prepare.IDX_IN_BATCH_COLUMN] = 0
    (prepared,) = [item async for item in prepare.udf([row])]
    media = prepared["multimodal_data"]["video"]
    assert len(media) == 4
    means = []
    for index, item in enumerate(media):
        frames, metadata = item.media if hasattr(item, "media") else item
        assert frames.shape == (frame_count, height, width, 3)
        assert metadata["frames_indices"] == list(range(frame_count))
        if frame_count == 3:
            np.testing.assert_allclose(frames.mean(axis=(1, 2, 3)), np.array([18, 30, 42]) + index * 50, atol=3)
        means.append(float(frames.mean()))
    np.testing.assert_allclose(means, [30, 80, 130, 180], atol=3)
    (rendered,) = [item async for item in template.udf([prepared])]
    (tokenized,) = [item async for item in tokenize.udf([rendered])]
    request: dict[str, Any] = {
        "prompt_token_ids": tokenized["tokenized_prompt"],
        "multi_modal_data": prepared["multimodal_data"],
        "multi_modal_uuids": prepared["multimodal_uuids"],
        "mm_processor_kwargs": row["mm_processor_kwargs"],
    }
    (engine_input,) = renderer.render_cmpl([request])
    assert len(engine_input["mm_placeholders"]["video"]) == 4
    assert len(engine_input["prompt_token_ids"]) == prepared_count
