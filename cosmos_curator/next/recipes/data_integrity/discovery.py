# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Discover the streams that make up a single data-integrity session.

A session is one recording -- for example a ``clips/<uuid>/`` prefix whose
per-camera videos live under ``recorder-XX/`` subprefixes. ``discover_streams``
finds those video files under a session path (a local directory, a cloud prefix,
or a single file) so the runner can open each as a ``CameraSensor``. Non-video
session files (rig calibration JSON, upload markers) are ignored by the
extension filter. GPS recordings are MCAP files, which a session also uses for
other sensors, so they are found only where ``gps_globs`` names them.

Discovery recurses, which is why it also takes ``stream_globs``: a session prefix
that holds copies of its cameras alongside the originals -- a ``__original/`` or
``triage/`` sibling of the ``recorder-XX/`` directories -- would otherwise measure
each camera several times and tell the session-grain metrics that one rig had
twenty sensors. Naming the subprefixes that hold the real streams is what lets a
session stay the whole recording without picking up its own copies.

Multi-session grouping (running many ``<uuid>`` sessions under a parent prefix)
is intentionally not handled here: it is a thin loop over the single-session
runner, not part of discovery.
"""

import pathlib

from loguru import logger

from cosmos_curator.core.sensors.data_integrity.engine import validate_non_negative_int
from cosmos_curator.core.utils.storage.storage_utils import is_remote_path
from cosmos_curator.core.utils.storage_cli import list_storage_objects, storage_object_exists

# Container suffixes CameraSensor can open (MP4 family + MKV). Lowercased for
# case-insensitive matching. MPEG-TS is intentionally excluded (rejected by the
# sensor library).
VIDEO_SUFFIXES: tuple[str, ...] = (".mp4", ".mov", ".m4v", ".mkv")

#: GPS file suffixes; found only through ``gps_globs``, since other sensors use MCAP too.
MCAP_SUFFIXES: tuple[str, ...] = (".mcap",)


def _is_video(name: str) -> bool:
    return name.lower().endswith(VIDEO_SUFFIXES)


def is_mcap(name: str) -> bool:
    """Whether ``name`` is an MCAP file (a GPS stream, once discovered)."""
    return name.lower().endswith(MCAP_SUFFIXES)


def _matches_any(relative: str, patterns: tuple[str, ...]) -> bool:
    """Whether a session-relative path matches one of ``patterns``.

    ``full_match`` rather than ``match`` because a glob here has to be anchored at
    the session: ``match`` matches from the right, so ``recorder-*/*`` would accept
    ``__original/recorder-00/front.mp4`` -- exactly the copy the pattern exists to
    exclude. Segment-wise semantics come with it, so ``*`` stops at a ``/`` and
    ``**`` is the way to span subdirectories.
    """
    candidate = pathlib.PurePosixPath(relative)
    return any(candidate.full_match(pattern) for pattern in patterns)


def _session_base(session_path: str) -> str:
    """Return the prefix every stream of ``session_path`` begins with, delimiter included."""
    return f"{session_path.rstrip('/')}/"


def _keep_under_session(streams: list[str], *, session_path: str) -> list[str]:
    """Keep the streams that are genuinely under ``session_path``.

    Both backends list by key prefix and neither knows what a directory is, so asked
    for ``clips/abc123`` they also answer with ``clips/abc123-backup/front.mp4`` -- a
    different session, whose cameras would otherwise be counted among this one's
    sensors and so could invent a cross-sensor finding. The trailing delimiter is what
    separates the two, and it is added here because :func:`identity.normalize_source`
    has already dropped it: a prefix is written both ways by hand, and the store has
    to hash one session to one id however it was spelled.
    """
    base = _session_base(session_path)
    kept: list[str] = []
    for stream in streams:
        if not stream.startswith(base):
            logger.warning("discovered stream {} is not under session {}; skipping it", stream, session_path)
            continue
        kept.append(stream)
    return kept


def _keep_matching(streams: list[str], *, session_path: str, patterns: tuple[str, ...]) -> list[str]:
    """Keep the streams whose path below ``session_path`` matches ``patterns``."""
    base = _session_base(session_path)
    return [
        stream
        for stream in _keep_under_session(streams, session_path=session_path)
        if _matches_any(stream.removeprefix(base), patterns)
    ]


def discover_streams(  # noqa: PLR0913
    session_path: str,
    *,
    limit: int = 0,
    stream_globs: tuple[str, ...] = (),
    gps_globs: tuple[str, ...] = (),
    s3_profile_name: str | None = None,
    azure_profile_name: str = "default",
    endpoint_url: str | None = None,
) -> list[str]:
    """Discover the video streams, and optionally the GPS streams, under one session path.

    ``stream_globs`` and ``limit`` apply to videos only. A ``session_path`` naming a
    single video gets no GPS; one naming a single MCAP file is that GPS stream.

    Args:
        session_path: a session directory or prefix, or a path naming one video or MCAP file.
        limit: maximum number of videos; ``0`` means no limit.
        stream_globs: session-relative globs selecting videos; empty selects every video.
        gps_globs: session-relative globs naming GPS MCAP files, with the same
            segment-wise semantics as ``stream_globs``. Empty (default) finds no GPS.
        s3_profile_name: Optional AWS profile for ``s3://`` sources.
        azure_profile_name: Azure profile for ``az://`` sources.
        endpoint_url: Optional S3 endpoint override for S3-compatible stores.

    Returns:
        Video streams in sorted order, then GPS streams in sorted order.

    Raises:
        FileNotFoundError: If a local ``session_path`` does not exist.
        ValueError: If ``limit`` is negative.

    """
    videos = _discover_videos(
        session_path,
        limit=limit,
        stream_globs=stream_globs,
        s3_profile_name=s3_profile_name,
        azure_profile_name=azure_profile_name,
        endpoint_url=endpoint_url,
    )
    if not gps_globs:
        return videos
    gps = _discover_gps(
        session_path,
        gps_globs=gps_globs,
        s3_profile_name=s3_profile_name,
        azure_profile_name=azure_profile_name,
        endpoint_url=endpoint_url,
    )
    return videos + gps


def missing_gps_source(session_path: str, sources: list[str], gps_globs: tuple[str, ...]) -> str | None:
    """Name the GPS recording a session should hold but does not, if any.

    A single-file ``session_path`` is exempt, and so is a session with no cameras, so a
    wrong session path still reads as empty rather than as missing GPS.

    Args:
        session_path: the session that was listed.
        sources: what :func:`discover_streams` returned for it.
        gps_globs: the globs GPS was looked for under; empty means GPS is not checked.

    Returns:
        The session path joined with the first glob, as the absent stream's source;
        ``None`` when nothing is missing.

    """
    if not gps_globs or _is_video(session_path) or is_mcap(session_path):
        return None
    if any(is_mcap(source) for source in sources) or not any(_is_video(source) for source in sources):
        return None
    return f"{_session_base(session_path)}{gps_globs[0]}"


def _discover_gps(
    session_path: str,
    *,
    gps_globs: tuple[str, ...],
    s3_profile_name: str | None,
    azure_profile_name: str,
    endpoint_url: str | None,
) -> list[str]:
    """Find the MCAP files matching ``gps_globs``; a path naming one MCAP file returns itself."""
    if is_remote_path(session_path):
        if _is_video(session_path):
            return []
        if is_mcap(session_path) and storage_object_exists(
            session_path,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
        ):
            return [session_path]
        listed = list_storage_objects(
            session_path,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
            limit=0,
            suffixes=MCAP_SUFFIXES,
        )
        return _keep_matching(sorted(listed), session_path=session_path, patterns=gps_globs)
    path = pathlib.Path(session_path)
    if path.is_file() and is_mcap(path.name):
        return [str(path)]
    if not path.is_dir():
        return []
    return sorted(
        str(p)
        for p in path.rglob("*")
        if p.is_file() and is_mcap(p.name) and _matches_any(p.relative_to(path).as_posix(), gps_globs)
    )


def _discover_videos(  # noqa: PLR0913
    session_path: str,
    *,
    limit: int = 0,
    stream_globs: tuple[str, ...] = (),
    s3_profile_name: str | None = None,
    azure_profile_name: str = "default",
    endpoint_url: str | None = None,
) -> list[str]:
    """Discover the video streams under a single session path.

    Args:
        session_path: A local directory, a local file, or an ``s3://`` / ``az://``
            prefix (typically one ``clips/<uuid>/``). A lone video file is also
            accepted and returned as a single-element list; a remote one is resolved
            as that exact object, so naming a video costs a metadata lookup rather
            than permission to list its bucket.
        limit: Maximum number of streams to return; ``0`` (default) means all.
            For cloud prefixes the cap is pushed into the listing so a large
            bucket is not paged in full -- unless ``stream_globs`` is set, since a
            listing capped before filtering would spend the cap on excluded keys.
            A session whose name is also the prefix of a sibling's can therefore
            come back short of the cap, the siblings having been counted by the
            listing and then dropped: a cap is a sampling convenience, and spending
            part of it is the cheaper mistake than measuring another session.
        stream_globs: Keep only streams whose path *below* ``session_path`` matches
            one of these globs; empty (default) keeps every video found. ``*`` does
            not cross ``/``, so ``recorder-*/*`` selects the cameras of every
            recorder and nothing under a sibling copy of them; ``**`` spans
            subdirectories. Ignored when ``session_path`` names a single file,
            which is already a selection of one.
        s3_profile_name: Optional AWS profile for ``s3://`` sources.
        azure_profile_name: Azure profile for ``az://`` sources.
        endpoint_url: Optional S3 endpoint override for S3-compatible stores
            (see ``s3_client.resolve_s3_endpoint_url``).

    Returns:
        Fully-qualified stream paths/URIs in sorted (discovery) order. Cloud URIs
        can be handed straight to ``storage_cli.open_storage_source``; local paths
        are absolute filesystem paths.

    Raises:
        FileNotFoundError: If a local ``session_path`` does not exist.
        ValueError: If ``limit`` is negative.

    """
    limit = validate_non_negative_int("limit", limit)
    if is_remote_path(session_path):
        if _is_video(session_path) and storage_object_exists(
            session_path,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
        ):
            # Resolved as the object it names rather than as a prefix to list under,
            # the same way the local branch below answers a file with itself. Listing
            # would spend a bucket-listing permission to come back with
            # ``clip.mp4.backup.mp4`` beside ``clip.mp4``, and a video nobody named
            # would be measured and stored against this session.
            return [session_path]
        listed = list_storage_objects(
            session_path,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
            limit=0 if stream_globs else limit,
            suffixes=VIDEO_SUFFIXES,
        )
        streams = sorted(listed)
        if not stream_globs:
            return _keep_under_session(streams, session_path=session_path)
        streams = _keep_matching(streams, session_path=session_path, patterns=stream_globs)
        return streams[:limit] if limit > 0 else streams

    path = pathlib.Path(session_path)
    if path.is_file():
        # Apply the same video-suffix filter as directory discovery so an explicit
        # non-video file (e.g. rig_meta.json) does not become a bogus stream.
        return [str(path)] if _is_video(path.name) else []
    if path.is_dir():
        candidates = (p for p in path.rglob("*") if p.is_file() and _is_video(p.name))
        if stream_globs:
            # relative_to rather than the string prefix the cloud branch strips: a
            # session named "." or "a/../b" yields walk results that do not start
            # with the path as spelled, and dropping them all would be silent.
            candidates = (p for p in candidates if _matches_any(p.relative_to(path).as_posix(), stream_globs))
        streams = sorted(str(p) for p in candidates)
        return streams[:limit] if limit > 0 else streams

    msg = f"session path does not exist: {session_path}"
    raise FileNotFoundError(msg)
