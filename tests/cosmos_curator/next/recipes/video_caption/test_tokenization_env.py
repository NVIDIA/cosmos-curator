# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pin the model inputs on both sides of the optional Ray tokenizer stage."""

import base64
from pathlib import Path

import pytest

from cosmos_curator.next.recipes.video_caption.contracts import (
    QWEN3_8_INFERENCE,
    VIDEO_NUM_FRAMES,
    resolve_model_spec,
    resolved_sampling_params,
    validate_model_directory,
)
from cosmos_curator.next.recipes.video_caption.inference import caption_llm_preprocess


@pytest.mark.env("default")
@pytest.mark.asyncio
async def test_engine_tokenization_preserves_qwen_video_prompt() -> None:
    """A rendered prompt and Ray's token IDs must expand to identical multimodal engine inputs."""
    from ray.llm._internal.batch.stages.chat_template_stage import ChatTemplateUDF  # noqa: PLC0415
    from ray.llm._internal.batch.stages.prepare_multimodal_stage import PrepareMultimodalUDF  # noqa: PLC0415
    from ray.llm._internal.batch.stages.tokenize_stage import TokenizeUDF  # noqa: PLC0415
    from vllm.engine.arg_utils import EngineArgs  # noqa: PLC0415
    from vllm.renderers import renderer_from_config  # noqa: PLC0415

    model = str(validate_model_directory(resolve_model_spec("qwen3_8_27b_fp8")))
    bindings = QWEN3_8_INFERENCE
    assert bindings.tokenize_in_engine is True
    media_io_kwargs = {"video": {"num_frames": VIDEO_NUM_FRAMES, "fps": bindings.video_fps}}
    renderer = renderer_from_config(
        EngineArgs(model=model, media_io_kwargs=media_io_kwargs, **dict(bindings.engine_kwargs)).create_engine_config()
    )
    prepare = PrepareMultimodalUDF(
        "__data",
        [],
        {**dict(bindings.prepare_model_config_kwargs), "model": model, "media_io_kwargs": media_io_kwargs},
        "string",
    )
    template = ChatTemplateUDF("__data", [], model, chat_template_kwargs=dict(bindings.chat_template_kwargs))
    tokenize = TokenizeUDF("__data", [], model)
    clip = Path(__file__).parents[3] / "pipelines/video/data/test_clip_10s.mp4"
    row = caption_llm_preprocess(
        {"video_data_url": "data:video/mp4;base64," + base64.b64encode(clip.read_bytes()).decode("ascii")},
        assistant_prefill=bindings.assistant_prefill,
        request_mm_processor_kwargs=bindings.request_mm_processor_kwargs,
        sampling_params=resolved_sampling_params(bindings),
    )
    row[prepare.IDX_IN_BATCH_COLUMN] = 0
    (prepared,) = [item async for item in prepare.udf([row])]
    (rendered,) = [item async for item in template.udf([prepared])]
    (tokenized,) = [item async for item in tokenize.udf([rendered])]
    media = {
        "multi_modal_data": prepared["multimodal_data"],
        "multi_modal_uuids": prepared["multimodal_uuids"],
        "mm_processor_kwargs": row["mm_processor_kwargs"],
    }
    reference, candidate = renderer.render_cmpl(
        [{"prompt_token_ids": tokenized["tokenized_prompt"], **media}, {"prompt": rendered["prompt"], **media}]
    )
    assert reference["mm_placeholders"]["video"]
    assert candidate["mm_placeholders"] == reference["mm_placeholders"]
    assert candidate["mm_hashes"] == reference["mm_hashes"]
    assert candidate["prompt_token_ids"] == reference["prompt_token_ids"]
