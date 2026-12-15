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
"""Validate that a video's embedded header index matches a full packet scan."""

import argparse
import enum
import pathlib
import sys
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt

from cosmos_curator.core.utils.storage.storage_utils import is_remote_path
from cosmos_curator.core.utils.storage_cli import (
    StorageCliError,
    add_storage_credential_args,
    open_storage_source,
    validate_source,
)
from cosmos_curator.sensors.containers.mp4.probing import HeaderIndexUnavailableError
from cosmos_curator.sensors.containers.video import make_index_and_metadata, resolve_auto_index_method_for_source
from cosmos_curator.sensors.contracts import VideoIndexCreationMethod
from cosmos_curator.sensors.data.video import VideoIndex

PASS_EXIT_CODE = 0
MISMATCH_EXIT_CODE = 1
ERROR_EXIT_CODE = 2


class IndexVerdict(enum.Enum):
    """Outcome of checking a file's header index against a full packet scan.

    The check answers "is the fast ``FROM_HEADER`` path safe for this file?":

    - ``CONSISTENT``: the library uses the fast header path and the header index
      matches the full scan, so the fast header path is exact.
    - ``HEADER_BYPASSED``: the library does not rely on the fast header path for
      this stream (B-frames, a ``ctts`` composition offset, or a container other
      than MOV/MP4 such as Matroska), so it indexes the stream with a full demux
      (PTS order) by default; the header index may differ and is intentionally not used. Not a defect.
    - ``PROBLEM``: the library uses the fast header path, yet the header index is
      missing or disagrees with the full scan — a genuinely inconsistent header.
    """

    CONSISTENT = "consistent"
    HEADER_BYPASSED = "header_bypassed"
    PROBLEM = "problem"


VIDEO_REQUIREMENTS_DOCS_URL = (
    "https://github.com/nvidia-cosmos/cosmos-curate/blob/main/docs/curator/design/"
    "sensor-library-efficient-video-decode.md#from_header-vs-full_demux"
)


def _format_scalar(value: object) -> str:
    if isinstance(value, np.generic):
        return repr(value.item())
    return repr(value)


def _first_array_difference(
    field_name: str,
    header_values: npt.NDArray[Any],
    full_values: npt.NDArray[Any],
) -> str | None:
    shared_len = min(len(header_values), len(full_values))
    if shared_len > 0:
        diff_indices = np.flatnonzero(header_values[:shared_len] != full_values[:shared_len])
        if len(diff_indices) > 0:
            idx = int(diff_indices[0])
            return (
                f"{field_name} first differs at packet {idx}: "
                f"header={_format_scalar(header_values[idx])}, full_demux={_format_scalar(full_values[idx])}"
            )

    if len(header_values) != len(full_values):
        return f"{field_name} length differs: header={len(header_values)}, full_demux={len(full_values)}"

    return None


def make_mismatch_details(header_index: VideoIndex, full_index: VideoIndex) -> list[str]:
    """Build compact field-level details for an index mismatch."""
    details = [
        f"Header reports {len(header_index)} packets, full demux found {len(full_index)} packets.",
    ]

    if len(header_index.kf_pts_ns) != len(full_index.kf_pts_ns):
        details.append(
            f"Header reports {len(header_index.kf_pts_ns)} keyframes, "
            f"full demux found {len(full_index.kf_pts_ns)} keyframes."
        )

    if len(header_index.display_pts_ns) != len(full_index.display_pts_ns):
        details.append(
            f"Header reports {len(header_index.display_pts_ns)} displayable packets, "
            f"full demux found {len(full_index.display_pts_ns)} displayable packets."
        )

    if header_index.time_base != full_index.time_base:
        details.append(f"Time base differs: header={header_index.time_base}, full_demux={full_index.time_base}.")

    for field_name in ("offset", "size", "pts_ns", "pts_stream", "is_keyframe", "is_discard"):
        detail = _first_array_difference(field_name, getattr(header_index, field_name), getattr(full_index, field_name))
        if detail is not None:
            details.append(detail + ".")

    return details


def _format_header_bypassed_message(details: list[str]) -> str:
    detail_lines = "\n".join(f"  - {detail}" for detail in details)
    return f"""PASS: the fast header index is intentionally bypassed for this file.

The library does not rely on the fast header path for this stream, so it indexes
it with a full packet scan in presentation-time (PTS) order by default. Either
the stream has B-frames or a ctts composition offset, and its fast header index,
stored in decode-time (DTS) order, differs from presentation order; or its
container is not MOV/MP4, as with Matroska. Any difference below is expected,
not corruption, and the library does not use the header index for this file.

Detail:
{detail_lines}
"""


def _format_header_refusal_message() -> str:
    """Format a short MOV/MP4 header refusal with its supported remedies."""
    return f"""FAIL: the embedded header index ends before the video does.

DASH and fragmented MP4 files with a segment index (sidx) use this layout by design. The library
refuses such a file rather than reading the whole file.

What to do:
  - A stream-copy remux writes a complete header index: `ffmpeg -i input.mp4 -c copy output.mp4`
  - Or index the file with the mp4-index recipe and use that index.
    Data integrity reads it through a camera sensor's `container.index_uri`.
  - For more detail, see: {VIDEO_REQUIREMENTS_DOCS_URL}
"""


def _format_mismatch_message(details: list[str]) -> str:
    detail_lines = "\n".join(f"  - {detail}" for detail in details)
    return f"""FAIL: Index mismatch detected.

This video file's table of contents (its "header") does not match what is
actually inside the file. This usually means the video was saved, copied,
or converted incorrectly and the header was not updated to match the real
contents.

What this means for you:
  - Tools that rely on the header for fast seeking may return incorrect or
    missing frames.
  - The video may still appear to play normally in a media player.

What to do:
  - For simple header/index issues, a stream-copy remux may be enough:
    `ffmpeg -i input.mp4 -c copy output.mp4`
  - Some videos with incorrect header tables may need a full re-export or
    re-encode to a standard MP4.
  - For more detail, see: {VIDEO_REQUIREMENTS_DOCS_URL}

Mismatch detail (for advanced users):
{detail_lines}
"""


@contextmanager
def _open_source(
    source: str,
    *,
    s3_profile_name: str | None,
    azure_profile_name: str,
    endpoint_url: str | None,
) -> Generator[BinaryIO]:
    """Open a fresh local or cloud binary stream for one checking phase.

    Used per phase (FROM_HEADER then FULL_DEMUX) so each phase gets its own
    cloud stream, matching the previous smart_open-per-call behaviour.
    """
    if is_remote_path(source):
        with open_storage_source(
            source,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
        ) as stream:
            yield stream
    else:
        with pathlib.Path(source).open("rb") as stream:
            yield stream


def _check_video_index(  # noqa: PLR0913
    source: str,
    *,
    stream_idx: int,
    video_format: str | None,
    s3_profile_name: str | None,
    azure_profile_name: str,
    endpoint_url: str | None = None,
) -> tuple[IndexVerdict, list[str]]:
    def _open() -> AbstractContextManager[BinaryIO]:
        return _open_source(
            source,
            s3_profile_name=s3_profile_name,
            azure_profile_name=azure_profile_name,
            endpoint_url=endpoint_url,
        )

    def _index(method: VideoIndexCreationMethod, *, allow_header_fallback: bool = True) -> VideoIndex:
        with _open() as src:
            index, _ = make_index_and_metadata(
                src,
                stream_idx=stream_idx,
                video_format=video_format,
                index_method=method,
                allow_header_fallback=allow_header_fallback,
            )
            return index

    # Ask the library which index method AUTO would pick for this file, using the
    # exact same routing (B-frames, a ctts composition offset, or a container other
    # than MOV/MP4 -> FULL_DEMUX). When the library bypasses the fast header path,
    # its header index may differ and is never used, so reporting a difference would
    # be a false positive. A MOV/MP4 header index that ends before the stream raises,
    # which main reports as FAIL with exit 1.
    with _open() as src:
        resolved = resolve_auto_index_method_for_source(src, stream_idx, video_format)

    full_index = _index(VideoIndexCreationMethod.FULL_DEMUX)

    if resolved is VideoIndexCreationMethod.FULL_DEMUX:
        return IndexVerdict.HEADER_BYPASSED, [
            f"Full demux found {len(full_index)} packets, "
            f"{len(full_index.kf_pts_ns)} keyframes, "
            f"{len(full_index.display_pts_ns)} displayable packets.",
        ]

    # The library uses the fast header path for this file, so the header index
    # should match the full scan exactly. A missing or divergent header index here
    # is a genuine inconsistency.
    try:
        header_index = _index(VideoIndexCreationMethod.FROM_HEADER, allow_header_fallback=False)
    except HeaderIndexUnavailableError as e:
        return IndexVerdict.PROBLEM, [
            f"Header index could not be read from the file: {e}.",
            f"Full demux found {len(full_index)} packets.",
            f"Full demux found {len(full_index.kf_pts_ns)} keyframes.",
            f"Full demux found {len(full_index.display_pts_ns)} displayable packets.",
        ]

    if header_index == full_index:
        return IndexVerdict.CONSISTENT, []
    return IndexVerdict.PROBLEM, make_mismatch_details(header_index, full_index)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether an MP4's fast header index is safe to use (matches a full packet scan).",
        epilog=(
            "Exit codes: 0 = header path safe (consistent) or not relied upon for the stream (bypassed); "
            "1 = inconsistent header index or a MOV/MP4 header index that ends before the stream; "
            "2 = input, configuration, or runtime error, including a source the library cannot index, such as a "
            "MOV/MP4 cut through its sample data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", required=True, help="Local path, s3:// URI, or az:// URI to the MP4 file.")
    parser.add_argument("--stream-idx", type=int, default=0, help="Video stream index.")
    parser.add_argument(
        "--video-format", default=None, help="Optional container format hint passed to the video loader."
    )
    add_storage_credential_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the video index check."""
    args = _parse_args(argv)

    try:
        validate_source(args.source)
        verdict, details = _check_video_index(
            args.source,
            stream_idx=args.stream_idx,
            video_format=args.video_format,
            s3_profile_name=args.s3_profile_name,
            azure_profile_name=args.azure_profile_name,
            endpoint_url=args.endpoint_url,
        )
    except StorageCliError as e:
        sys.stderr.write(f"error: {e}\n")
        return ERROR_EXIT_CODE
    except HeaderIndexUnavailableError:
        # The library's refusal text also offers FULL_DEMUX, which this CLI has no option for, so only
        # this module's remedies are printed.
        sys.stdout.write(_format_header_refusal_message())
        return MISMATCH_EXIT_CODE
    except Exception as e:  # noqa: BLE001
        # A source the library refuses to index (UnindexableVideoError) lands here on purpose, even for an index entry
        # outside the file: the header-versus-scan comparison never ran, so it is an ERROR, as ``session_cli`` reports
        # a stream it cannot measure.
        sys.stderr.write(f"error: could not check video index for {args.source!r}: {e}\n")
        return ERROR_EXIT_CODE

    if verdict is IndexVerdict.CONSISTENT:
        sys.stdout.write("PASS: Video index is consistent.\n\n")
        sys.stdout.write(
            "The header index matches the full packet scan, so the fast header path is safe for this file.\n"
        )
        return PASS_EXIT_CODE

    if verdict is IndexVerdict.HEADER_BYPASSED:
        sys.stdout.write(_format_header_bypassed_message(details))
        return PASS_EXIT_CODE

    sys.stdout.write(_format_mismatch_message(details))
    return MISMATCH_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
