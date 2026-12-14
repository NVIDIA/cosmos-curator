# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared metadata gates and frame-filter plugins for Curator Next recipes.

``gates.SourceGatesConfig`` and ``gates.metadata_rejection`` are the metadata
gates: a host checks them against a source's probed metadata right after its
probe, so a rejected source is never decoded. ``contracts`` holds the persisted
rejection reasons (``GateReason``, ``FilterRejection``) and the
``filter_results`` shape of frame-filter outcomes.

Frame-filter configurations select structural ``base.FrameFilter`` plugins.
A host uses ``collector.FilterFrameCollector`` in its existing decode pass,
then one ``stage.FrameFilterStage`` per GPU plugin; a deciding host combines the
resulting ``FilterResult`` values with ``decision.decide``. Built-ins cover CPU
blockiness and GPU object presence; video-cut is the reference host and retains
the shared GPU plugin hosting. Each built-in is a package holding its
import-light ``config`` and its runtime ``plugin``; ``config.FilterBlockConfig``
unions the configs.

::

    host decode -> collector (CPU) -> GPU plugin stages -> host outcome

See ``docs/curator/design/curator-next-filters.md``.
"""
