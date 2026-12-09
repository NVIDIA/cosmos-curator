# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared inference transforms for explicit Curator Next Ray Data processing graphs.

Recipes use this API from ``vllm``: ``VllmProcessorConfig`` describes one vLLM
step, ``replica_range`` sizes its engine pool, ``VllmStageMemory`` sizes the
stages that carry decoded media, and ``build_vllm_transform`` turns the config
and the recipe's row hooks into a ``Dataset`` transform. Everything else in
``vllm`` is internal. For typed decisions, ``decision_questions`` holds the
question-set config, its System One rendering, and the Arrow answers struct,
and ``decisions`` holds ``VllmDecisionConfig`` and ``build_decision_transform``.
``video_sampling`` holds ``VideoSamplingConfig`` for recipes that configure
which frames and pixel bounds the model sees.
``README.md`` is the adoption guide.
"""
