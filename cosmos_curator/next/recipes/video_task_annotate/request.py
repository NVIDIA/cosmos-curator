# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one request per clip and convert its outcome to canonical annotation fields."""

from typing import Any, Final

import attrs
import pyarrow as pa
from loguru import logger
from pybase64 import b64encode_as_string

from cosmos_curator.next.core.lance_datasource import ROW_ADDRESS_FIELDS
from cosmos_curator.next.recipes.video_task_annotate.contracts import (
    DO_SAMPLE_FRAMES,
    MEDIA_TYPE,
    REQUEST_CONTENT_TYPES,
    REQUEST_ROLE,
    TASK_ANNOTATION_SCHEMA_VERSION,
    TEXT_CONTENT_TYPE,
    VIDEO_CONTENT_TYPE,
    AnnotationStatus,
    TaskAnnotationContract,
)
from cosmos_curator.next.recipes.video_task_annotate.parser import parse_response
from cosmos_curator.next.recipes.video_task_annotate.prompt import build_prompt

_MEDIA_BYTES_COLUMN: Final = "media_bytes"
_MEDIA_ERROR_COLUMN: Final = "media_error"
_DOWNLOAD_ERROR_TYPE_COLUMN: Final = "error_type"
_DOWNLOAD_ERROR_MESSAGE_COLUMN: Final = "error_message"
INFERENCE_ERROR_COLUMN: Final = "__inference_error__"
_GENERATED_TEXT: Final = "generated_text"
_INPUT_TOKENS: Final = "num_input_tokens"
_OUTPUT_TOKENS: Final = "num_generated_tokens"
_IDENTITY_COLUMNS: Final = ("clip_id", *(field.name for field in ROW_ADDRESS_FIELDS))
_DOWNLOAD_ERROR_COLUMNS: Final = (_DOWNLOAD_ERROR_TYPE_COLUMN, _DOWNLOAD_ERROR_MESSAGE_COLUMN)
_GENERATION_COLUMNS: Final = (_GENERATED_TEXT, _INPUT_TOKENS, _OUTPUT_TOKENS)
# Staged request columns the engine carries through unchanged; read_generation copies them beside the engine's outputs.
_STAGED_KEYS: Final = (*_IDENTITY_COLUMNS, *_DOWNLOAD_ERROR_COLUMNS)


def build_request(row: dict[str, Any], *, contract: TaskAnnotationContract) -> dict[str, Any]:
    """Clear the input row and return the staged engine request or bypass row."""
    media_error = row[_MEDIA_ERROR_COLUMN]
    error_type = None if media_error is None else media_error["type"]
    staged = {
        **{name: row[name] for name in _IDENTITY_COLUMNS},
        _DOWNLOAD_ERROR_TYPE_COLUMN: error_type,
        _DOWNLOAD_ERROR_MESSAGE_COLUMN: None if media_error is None else media_error["message"],
        **dict.fromkeys(_GENERATION_COLUMNS),
        # Ray bypasses a row whose marker is not "". error_type must be None for a read clip or a non-empty error name,
        # as the result contract requires of every error row, so only a read clip gets the no-error marker.
        INFERENCE_ERROR_COLUMN: error_type or "",
    }
    clip_bytes = row[_MEDIA_BYTES_COLUMN]
    # Ray merges the hook return into the input dict, and a bypass skips postprocess.
    # Mutate the input so neither the raw bytes nor other scanner columns survive that merge.
    row.clear()
    if error_type is not None:
        logger.warning(f"Could not download clip {staged['clip_id']!r}: {error_type}: {media_error['message']}")
        return staged

    url = f"data:{MEDIA_TYPE};base64,{b64encode_as_string(clip_bytes)}"
    payloads = {VIDEO_CONTENT_TYPE: {"url": url}, TEXT_CONTENT_TYPE: build_prompt(contract.questions)}
    return {
        **staged,
        "messages": [
            {
                "role": REQUEST_ROLE,
                "content": [{"type": name, name: payloads[name]} for name in REQUEST_CONTENT_TYPES],
            }
        ],
        "sampling_params": contract.generation.sampling_params(),
        "mm_processor_kwargs": {"do_sample_frames": DO_SAMPLE_FRAMES},
    }


def read_generation(row: dict[str, Any]) -> dict[str, Any]:
    """Project successful generations to the same columns carried by bypass rows."""
    return {
        **{name: row[name] for name in (*_STAGED_KEYS, *_GENERATION_COLUMNS)},
        INFERENCE_ERROR_COLUMN: "",
    }


def terminal_batch(batch: pa.Table, *, contract: TaskAnnotationContract, result_schema: pa.Schema) -> pa.Table:
    """Convert staged rows to the writer's result schema, without engine or download columns."""
    return pa.Table.from_pylist([_terminal_row(row, contract) for row in batch.to_pylist()], schema=result_schema)


def _terminal_row(row: dict[str, Any], contract: TaskAnnotationContract) -> dict[str, Any]:
    error_type = row[_DOWNLOAD_ERROR_TYPE_COLUMN]
    metadata = {
        "task_annotation_schema_version": TASK_ANNOTATION_SCHEMA_VERSION,
        "contract_digest": contract.digest,
        "model_id": contract.model.model_id,
        "model_revision": contract.model.revision,
        "input_token_count": row[_INPUT_TOKENS] if error_type is None else None,
        "output_token_count": row[_OUTPUT_TOKENS] if error_type is None else None,
        "error_type": error_type,
        "error_message": row[_DOWNLOAD_ERROR_MESSAGE_COLUMN],
    }
    annotation = {}
    if error_type is None:
        # Under build_vllm_transform a read clip's row holds the engine's text: it sets should_continue_on_error=False,
        # so a failed request raises instead of yielding a row.
        try:
            annotation = attrs.asdict(parse_response(row[_GENERATED_TEXT], contract.questions))
        except Exception as exc:  # noqa: BLE001 -- Isolate failures in one clip's reply conversion.
            # A failure while turning one reply into an annotation becomes that clip's error row.
            # Log one line with no exception attached: Loguru can expose the model reply through frame locals.
            # parse_response's own errors name a JSON position, limit or type, never the reply text.
            logger.warning(
                f"Could not convert reply to task annotation for clip {row['clip_id']!r}: "
                f"{type(exc).__name__}: {exc} "
                f"(input tokens: {metadata['input_token_count']}, output tokens: {metadata['output_token_count']})"
            )
            metadata.update(error_type=type(exc).__name__, error_message=str(exc) or type(exc).__name__)
    metadata["status"] = AnnotationStatus.ERROR if metadata["error_type"] is not None else AnnotationStatus.SUCCESS
    return {
        **{name: row[name] for name in _IDENTITY_COLUMNS},
        **annotation,
        "task_annotation_metadata": metadata,
    }
