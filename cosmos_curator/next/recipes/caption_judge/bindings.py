# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption-judge bindings for shared append publication and recovery."""

from functools import partial

from cosmos_curator.next.append.contracts import AppendBindings, AppendSpec
from cosmos_curator.next.recipes.caption_judge.config import ResolvedCaptionJudgeConfig
from cosmos_curator.next.recipes.caption_judge.contracts import (
    INPUT_SCHEMA,
    RESULT_SCHEMA,
    expand_judgments,
    judge_contract_digest,
    normalized_judge_contract,
    validate_judgment_batch,
)


def resolve_bindings(config: ResolvedCaptionJudgeConfig) -> AppendBindings:
    """Bind one pairwise caption-judge contract to shared append publication and recovery."""
    contract = normalized_judge_contract(config)
    digest = judge_contract_digest(config)
    return AppendBindings(
        uri=config.output.judgments_lance_uri,
        spec=AppendSpec(
            owner=config.kind,
            id_column="clip_id",
            input_fields=INPUT_SCHEMA,
            result_fields=RESULT_SCHEMA,
            output_fields=RESULT_SCHEMA,
            result_contract=contract,
            validate_batch=partial(validate_judgment_batch, config=config, digest=digest),
            expand=expand_judgments,
            error_column="error_type",
        ),
        staging_root=config.output.staging_root_uri,
        execution=config.execution,
    )
