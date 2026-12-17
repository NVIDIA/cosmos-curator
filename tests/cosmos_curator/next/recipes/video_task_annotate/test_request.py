# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the annotation hooks and terminal rows without an engine."""

from typing import Any

import pyarrow as pa
import pytest
from loguru import logger

from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.recipes.video_task_annotate import request as annotation_request
from cosmos_curator.next.recipes.video_task_annotate.bindings import resolve_bindings
from cosmos_curator.next.recipes.video_task_annotate.config import ResolvedVideoTaskAnnotateConfig
from cosmos_curator.next.recipes.video_task_annotate.contracts import TaskAnnotationContract, resolve_contract
from cosmos_curator.next.recipes.video_task_annotate.prompt import build_prompt
from cosmos_curator.next.recipes.video_task_annotate.request import build_request, read_generation, terminal_batch

# The fetch outcome MediaFetch records for an unusable clip.
_DOWNLOAD_FAILURE = {
    "media_bytes": None,
    "media_error": {"type": "MediaObjectError", "message": "Missing clip", "code": None},
}


@pytest.fixture
def config() -> ResolvedVideoTaskAnnotateConfig:
    """Resolve one synthetic question with non-default sampling and output cap."""
    return ResolvedVideoTaskAnnotateConfig.resolve_data(
        {
            "schema_version": 1,
            "kind": "video-task-annotate",
            "input": {"media_root": "s3://example-bucket/media"},
            "questions": [{"id": "example_defect", "answer_key": "example defect", "text": "Is it defective?"}],
            "generation": {
                "temperature": 0.6,
                "top_p": 0.9,
                "repetition_penalty": 1.2,
                "top_k": 32,
                "min_p": 0.05,
                "presence_penalty": 0.4,
                "max_output_tokens": 40,
            },
        }
    )


@pytest.fixture
def contract(config: ResolvedVideoTaskAnnotateConfig) -> TaskAnnotationContract:
    """Use the resolved annotation policy."""
    return resolve_contract(config)


@pytest.fixture
def bindings(config: ResolvedVideoTaskAnnotateConfig) -> EnrichmentBindings:
    """Use the result schema the writer will accept."""
    return resolve_bindings(config)


@pytest.fixture
def clip() -> dict[str, Any]:
    """Represent the projected clip row after successful download."""
    return {
        "clip_id": "clip-1",
        "fragment_id": 3,
        "row_offset": 7,
        "clip_uri": "s3://example-bucket/media/clips/clip-1.mp4",
        "clip_size_bytes": 3,
        "media_bytes": b"\x00\x01\x02",
        "media_error": None,
    }


def test_build_request_sends_video_then_prompt(clip: dict[str, Any], contract: TaskAnnotationContract) -> None:
    """Send one user message and keep model sampling separate from frame selection."""
    request = build_request(clip, contract=contract)

    assert request["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAEC"}},
                {"type": "text", "text": build_prompt(contract.questions)},
            ],
        }
    ]
    assert request["__inference_error__"] == ""
    assert request["sampling_params"] == {
        "temperature": 0.6,
        "top_p": 0.9,
        "repetition_penalty": 1.2,
        "max_tokens": 40,
        "top_k": 32,
        "min_p": 0.05,
        "presence_penalty": 0.4,
    }
    assert request["mm_processor_kwargs"] == {"do_sample_frames": False}


def test_download_error_bypasses_engine(
    clip: dict[str, Any], contract: TaskAnnotationContract, capfd: pytest.CaptureFixture[str]
) -> None:
    """Set Ray's bypass marker and omit the engine inputs when downloading fails."""
    request = build_request(clip | _DOWNLOAD_FAILURE, contract=contract)
    # Unread capfd output goes back to stderr at teardown; reading it keeps the download warning out of pytest -s.
    capfd.readouterr()

    assert request["__inference_error__"]
    assert not {"messages", "sampling_params", "mm_processor_kwargs"} & request.keys()


def test_download_error_logs_the_clip_and_reason(
    clip: dict[str, Any],
    contract: TaskAnnotationContract,
    capfd: pytest.CaptureFixture[str],
    loguru_records: list[dict[str, Any]],
) -> None:
    """Warn with the clip ID and the recorded error type and message."""
    build_request(clip | _DOWNLOAD_FAILURE, contract=contract)
    # Unread capfd output goes back to stderr at teardown; reading it keeps the download warning out of pytest -s.
    capfd.readouterr()

    expected = "Could not download clip 'clip-1': MediaObjectError: Missing clip"
    assert any(record["level"].name == "WARNING" and record["message"] == expected for record in loguru_records)


def test_success_and_bypass_leave_only_the_staged_keys(
    clip: dict[str, Any], contract: TaskAnnotationContract, capfd: pytest.CaptureFixture[str]
) -> None:
    """Simulate Ray merging preprocess into its input and bypassing postprocess on errors."""
    failed = clip | _DOWNLOAD_FAILURE
    failed.update(build_request(failed, contract=contract))
    # Unread capfd output goes back to stderr at teardown; reading it keeps the download warning out of pytest -s.
    capfd.readouterr()
    clip.update(build_request(clip, contract=contract))
    assert "media_bytes" not in clip
    assert "media_error" not in clip
    assert "clip_uri" not in clip
    staged = read_generation(clip | {"generated_text": "{}", "num_input_tokens": 23, "num_generated_tokens": 2})

    expected = {
        "clip_id",
        "fragment_id",
        "row_offset",
        "error_type",
        "error_message",
        "__inference_error__",
        "generated_text",
        "num_input_tokens",
        "num_generated_tokens",
    }
    assert staged.keys() == failed.keys() == expected


@pytest.mark.parametrize(
    ("text", "expected_status", "expected_error", "expected_counts"),
    [
        pytest.param(
            '{"tasks": "assembly", "task_description": "Assemble the parts.", "subtasks": "Pick up a bolt.", '
            '"human content type": "hand_only", "example defect": "yes"}',
            "success",
            None,
            (23, 9),
            id="success",
        ),
        pytest.param("[]", "error", "ResponseParseError", (23, 9), id="parse-error"),
        pytest.param(None, "error", "MediaObjectError", (None, None), id="download-error"),
    ],
)
def test_terminal_batch_emits_canonical_rows(
    clip: dict[str, Any],
    contract: TaskAnnotationContract,
    bindings: EnrichmentBindings,
    capfd: pytest.CaptureFixture[str],
    text: str | None,
    expected_status: str,
    expected_error: str | None,
    expected_counts: tuple[int | None, int | None],
) -> None:
    """Publish parse and download outcomes under the same result contract with the appropriate token counts."""
    if text is None:
        staged = build_request(clip | _DOWNLOAD_FAILURE, contract=contract)
    else:
        request = build_request(clip, contract=contract)
        staged = read_generation(request | {"generated_text": text, "num_input_tokens": 23, "num_generated_tokens": 9})

    result = terminal_batch(
        pa.Table.from_pylist([staged]), contract=contract, result_schema=bindings.spec.result_schema
    )
    assert result.schema.equals(bindings.spec.result_schema, check_metadata=True)
    [batch] = result.to_batches()
    bindings.spec.validate_batch(batch)
    [row] = result.to_pylist()
    metadata = row["task_annotation_metadata"]
    assert (row["clip_id"], row["fragment_id"], row["row_offset"]) == ("clip-1", 3, 7)
    assert metadata["status"] == expected_status
    assert metadata["error_type"] == expected_error
    assert (metadata["input_token_count"], metadata["output_token_count"]) == expected_counts
    assert row["defect_answers"] == ({"example_defect": True} if expected_error is None else None)
    assert (row["task_name"], row["task_description"], row["subtask_name"], row["body_type_category"]) == (
        ("assembly", "Assemble the parts.", "Pick up a bolt.", "hand_only")
        if expected_error is None
        else (None, None, None, None)
    )

    # Unread capfd output goes back to stderr at teardown; reading it keeps the parse warning out of pytest -s.
    capfd.readouterr()


def test_reply_conversion_failure_stages_a_terminal_error_row(
    clip: dict[str, Any],
    contract: TaskAnnotationContract,
    bindings: EnrichmentBindings,
    capfd: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage a valid per-clip error row even when the parser exception has no message."""

    def fail_to_parse(_response_text: str, _questions: object) -> None:
        raise MemoryError

    monkeypatch.setattr(annotation_request, "parse_response", fail_to_parse)
    request = build_request(clip, contract=contract)
    staged = read_generation(request | {"generated_text": "{}", "num_input_tokens": 23, "num_generated_tokens": 9})

    result = terminal_batch(
        pa.Table.from_pylist([staged]), contract=contract, result_schema=bindings.spec.result_schema
    )
    capfd.readouterr()

    assert result.schema.equals(bindings.spec.result_schema, check_metadata=True)
    [row] = result.to_pylist()
    metadata = row["task_annotation_metadata"]
    assert (row["clip_id"], row["fragment_id"], row["row_offset"]) == ("clip-1", 3, 7)
    assert metadata["status"] == "error"
    assert metadata["error_type"] == "MemoryError"
    assert metadata["error_message"] == "MemoryError"
    assert (metadata["input_token_count"], metadata["output_token_count"]) == (23, 9)
    assert row["defect_answers"] is None
    assert (row["task_name"], row["task_description"], row["subtask_name"], row["body_type_category"]) == (
        None,
        None,
        None,
        None,
    )
    [batch] = result.to_batches()
    bindings.spec.validate_batch(batch)


def test_parse_failure_logs_reason_without_reply(
    clip: dict[str, Any],
    contract: TaskAnnotationContract,
    bindings: EnrichmentBindings,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """Log one line with the parse reason and token counts, without the reply, a traceback, or lost metadata."""
    marker = "synthetic-private-reply-d319a8"
    request = build_request(clip, contract=contract)
    staged = read_generation(request | {"generated_text": marker, "num_input_tokens": 23, "num_generated_tokens": 9})
    messages: list[str] = []
    # Inspect rendered output: the shared loguru_records fixture only captures records.
    sink = logger.add(messages.append, level="WARNING", diagnose=True, backtrace=True)
    try:
        result = terminal_batch(
            pa.Table.from_pylist([staged]), contract=contract, result_schema=bindings.spec.result_schema
        )
    finally:
        logger.remove(sink)

    [message] = messages
    assert marker not in message
    assert marker not in capfd.readouterr().err
    assert "\n" not in message.rstrip("\n")
    assert "Could not convert reply to task annotation for clip 'clip-1'" in message
    assert "(input tokens: 23, output tokens: 9)" in message
    [row] = result.to_pylist()
    metadata = row["task_annotation_metadata"]
    expected_error = "Model response is invalid JSON: Expecting value: line 1 column 1 (char 0)"
    assert f"ResponseParseError: {expected_error}" in message
    assert metadata["error_type"] == "ResponseParseError"
    assert metadata["error_message"] == expected_error
    assert (metadata["input_token_count"], metadata["output_token_count"]) == (23, 9)
