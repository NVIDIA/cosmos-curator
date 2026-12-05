# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Require CoC coverage in its owning environments and omit it elsewhere when unavailable."""

from importlib.util import find_spec

from cosmos_curator.core.utils.model import pixi_utils

collect_ignore: list[str] = []
if find_spec("coc_labeling") is None:
    current_env = pixi_utils.get_env_name()
    # Keep in sync with the environments that include the alpamayo-coc feature in pixi.toml.
    if current_env in {"dev", "default"}:
        msg = f"coc_labeling must be installed in the {current_env!r} Pixi environment"
        raise ImportError(msg)
    collect_ignore = ["multimodal_alpamayo_coc_labeling"]
