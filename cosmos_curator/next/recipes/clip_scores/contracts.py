# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Define the terminal score group and check its scorer identity."""

import math
from collections.abc import Mapping
from enum import StrEnum

import pyarrow as pa

READ_COLUMNS = ("clip_uri", "clip_duration_ns")
SCORE_TYPE = pa.struct(
    [
        pa.field("score", pa.float64()),
        pa.field("status", pa.string(), nullable=False),
        pa.field("contract_id", pa.string(), nullable=False),
        pa.field("error_type", pa.string()),
    ]
)

# Bump when clip stream selection, decode/RGB conversion, duration binding,
# or terminal classification can change a previously publishable score or error
# for the same clip and scorer settings. Each plugin versions its own metric and sampling.
HOST_CONTRACT_VERSION = 1


class ScoreStatus(StrEnum):
    """Describe the terminal outcome of scoring one clip."""

    OK = "ok"
    # The clip decoded, but this scorer measured nothing in it; the score is null.
    NOT_MEASURABLE = "not_measurable"
    MEDIA_ERROR = "media_error"


class ScoreError(StrEnum):
    """Identify a terminal media fault common to all scorers in the run; its status is ``media_error``."""

    MEDIA_OBJECT = "media_object"
    INVALID_MEDIA = "invalid_media"


def score_field_name(scorer_name: str) -> str:
    """Map a configured scorer name to its persisted field."""
    return f"clip_score_{scorer_name}"


def validate_terminal_batch(batch: pa.RecordBatch, *, contracts: Mapping[str, str]) -> None:
    """Require every configured group to hold a compatible, terminal result."""
    for row in batch.to_pylist():
        outcomes = set()
        for name, contract_id in contracts.items():
            result = row[name]
            clip_id = row["clip_id"]
            if result is None:
                msg = f"Missing terminal {name} for clip {clip_id}"
                raise ValueError(msg)
            if result["contract_id"] != contract_id:
                msg = (
                    f"{name} for clip {clip_id} has a stale scorer contract; "
                    "use a new scorer name in a separate run or score on a fresh table"
                )
                raise ValueError(msg)
            score, status, error = result["score"], result["status"], result["error_type"]
            if error is None:
                valid = (status == ScoreStatus.OK and score is not None and math.isfinite(score)) or (
                    status == ScoreStatus.NOT_MEASURABLE and score is None
                )
            else:
                valid = error in ScoreError and status == ScoreStatus.MEDIA_ERROR and score is None
            if not valid:
                msg = f"Invalid terminal {name} for clip {clip_id}"
                raise ValueError(msg)
            outcomes.add(error)
        # A reader failure affects the clip, not a single scorer; the shared
        # error count can therefore read just one group's error column.
        if len(outcomes) != 1:
            msg = f"Score groups disagree on the clip outcome for clip {row['clip_id']}"
            raise ValueError(msg)
