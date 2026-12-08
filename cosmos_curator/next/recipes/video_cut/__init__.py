# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpointed fixed-stride and TransNetV2 cutting with atomic Lance appends.

Explicit sources or a recursively listed S3 prefix/local directory select
immutable MP4 files. Local paths and file:// URIs normalize to absolute paths,
which must be accessible to the driver and workers. A source ID hashes its
normalized URI; a span ID hashes that source, the first video stream, and its
zero-relative half-open nanosecond interval. Cutting settings, including any
source gates, have a separate versioned hash, which is the result contract.
Default Lance/workspace locations are ``<media_root>/lance`` and
``<media_root>/staging/video-cut``.

Video-cut is the reference recipe for shared append publication
(``cosmos_curator.next.append``), which owns selection, checkpoints, atomic
publication of all outcomes, and recovery from current rows. Each source is one work item whose result
is its complete span plan, a probed rejection, or a terminal error. Spans remain
flat rows; empty, rejected, and error outcomes each retain one row with a null
span ID.
Input storage is stable, so missing or archived objects and recognized bad
media are terminal; failures of the environment or transient conditions
propagate.

The cutting methods are peer modules that build results with ``contracts``.
TransNetV2 also receives the saved selection's source count to bound its model pools;
after resume, checkpoint filtering can make that count an upper bound on pending work.
``fixed_stride`` probes local files in
place and S3 sources remotely, falling back to a temporary download when needed;
source bytes never enter Ray. ``transnetv2`` admits source reads through actors holding
one ``curator_io`` slot each, then passes the bytes to frame decoding and scene
inference on GPU actors, with pre-staged weights matching the pinned registry
revision; the opt-in NVDEC backend decodes on the inference actor. Source
gates require the PyAV backend, whose decode tasks check them on the probed
metadata before decoding.

See ``docs/curator/design/curator-next-video-cut.md`` for configuration, media
access, recovery tests, and the limits of current deployment qualification.
"""
