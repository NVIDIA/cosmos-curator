# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared inference transforms for explicit Curator Next Ray Data processing graphs.

Recipes use this API from ``vllm``: ``VllmProcessorConfig`` describes one vLLM
step, ``replica_range`` sizes its engine pool, ``VllmStageMemory`` sizes the
stages that carry decoded media, and ``build_vllm_transform`` turns the config
and the recipe's row hooks into a ``Dataset`` transform. Everything else in
``vllm`` is internal. ``README.md`` is the adoption guide.
"""
