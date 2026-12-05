# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model transport and admission match the shared native processor/template boundary."""

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling import processing
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.bindings import resolve_runtime
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.config import ResolvedConfig
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.contracts import (
    EVENT_VIDEO,
    field_names,
    result_contract,
)
from cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.model_profiles import resolve_model_profile
from tests.cosmos_curator.next.recipes.multimodal_alpamayo_coc_labeling.conftest import synthetic_rows


@pytest.mark.parametrize("model", ["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano"])
def test_profile_media_matches_event_evidence(model: str) -> None:
    """Keep the model-settings boundary independent of the component while checking their shared contract."""
    video = resolve_model_profile(model)["engine_kwargs"]["media_io_kwargs"]["video"]
    assert video == {"num_frames": EVENT_VIDEO["frames"], "fps": EVENT_VIDEO["fps"]}


@pytest.mark.parametrize("mode", ["upstream", "custom"])
@pytest.mark.parametrize("model", ["qwen3_8_27b_fp8", "qwen3_8_27b", "cosmos3_nano"])
def test_template_and_counting(config: ResolvedConfig, tmp_path: Path, mode: str, model: str) -> None:
    """No engine/weights: exact adapted messages, continuation flags, media timing and kwargs reach admission."""
    config = ResolvedConfig.resolve_data(
        {**config.model_dump(), "model": {"variant": model}, "labeling": {"mode": mode}}
    )
    runtime = resolve_runtime(config)
    row = {**synthetic_rows(tmp_path, count=1)[0], "fragment_id": 0, "row_offset": 0}
    # The planner remains independent of the inference model, including in upstream mode.
    profile = runtime["model_profile"]
    hook = processing.ProcessorTokenCounter(model_dir="unused", profile=profile)
    processor = Mock(return_value={"input_ids": np.zeros((1, 321), dtype=np.int64)})
    processor.apply_chat_template.return_value = "native rendered request"
    hook.processor = processor
    units = processing.prepare_episode(row, config=runtime, contract=result_contract(runtime), count_tokens=hook)
    request = processing.coc_preprocess(
        units[1], sampling_params={}, request_mm_processor_kwargs={}, assistant_prefill=profile.get("assistant_prefill")
    )
    prefilled = model == "cosmos3_nano"
    if prefilled:
        assert request["messages"][-1] == {"role": "assistant", "content": "<think></think>"}
    else:
        assert request["messages"][-1]["role"] == "user"
    assert processor.apply_chat_template.call_args.kwargs == {
        "tokenize": False,
        "add_generation_prompt": not prefilled,
        "continue_final_message": prefilled,
        **profile["chat_template_kwargs"],
    }
    processor.tokenizer.apply_chat_template.assert_not_called()
    counted = processor.apply_chat_template.call_args.args[0]
    if prefilled:
        assert counted[-1] == request["messages"][-1]
    else:
        # Admission replaces the transport URL with the processor's video placeholder.
        assert {"type": "video"} in counted[-1]["content"]
    assert counted[0] == request["messages"][0]
    assert processor.call_args.kwargs["video_metadata"][0].fps == 2
    assert processor.call_args.kwargs["videos"][0].shape[0] == 16
    assert processor.call_args.kwargs["do_sample_frames"] is False
    assert json.loads(units[1]["payload_json"])["messages"][-1]["role"] == "user"


def test_qwen_bf16_binds_distinct_assets(config: ResolvedConfig) -> None:
    """Identical Qwen inference settings still bind separate model assets and result fields."""
    fp8_runtime = resolve_runtime(config)
    bf16 = ResolvedConfig.resolve_data({**config.model_dump(), "model": {"variant": "qwen3_8_27b"}})
    bf16_runtime = resolve_runtime(bf16)
    assert bf16_runtime["model_profile"] == fp8_runtime["model_profile"]
    model = result_contract(bf16_runtime)["model"]
    assert model["id"] == "Qwen/Qwen3.8-27B"
    assert model["revision"] == "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
    assert model["precision"] == "BF16"
    assert field_names(bf16_runtime) != field_names(fp8_runtime)


def test_nano_identity_and_explicit_config(config: ResolvedConfig) -> None:
    """Bind the exact BF16 native profile rather than accepting arbitrary registry strings."""
    config = ResolvedConfig.resolve_data({**config.model_dump(), "model": {"variant": "cosmos3_nano"}})
    runtime = resolve_runtime(config)
    model = result_contract(runtime)["model"]
    assert model["revision"] == "138d071cee76860b0d2acd253dc6a07a11e3f3c1"
    assert model["precision"] == "BF16"
    assert model["prepare_model_config_kwargs"]["hf_overrides"] == model["engine_kwargs"]["hf_overrides"]
    assert model["engine_kwargs"]["media_io_kwargs"]["video"] == {"num_frames": 16, "fps": 2}
    assert model["engine_kwargs"]["dtype"] == "bfloat16"
    assert model["max_model_len"] == 32768
    assert model["sampling_params"]["max_tokens"] == 4096
    assert model["assistant_prefill"] == "<think></think>"
    assert model["prepare_multimodal_content_format"] == "openai"
