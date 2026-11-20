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

"""Config for discovering, extracting, and indexing MP4 video files, fragmented or not."""

from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from cosmos_curator.next.core.config import ConfigSection, RecipeConfig
from cosmos_curator.next.recipes.mp4_index.contracts import Indexer
from cosmos_curator.next.utils.identity import canonical_digest
from cosmos_curator.next.utils.uris import normalize_location
from cosmos_curator.sensors.containers.mp4.index_artifact import FORMAT_VERSION as INDEX_ARTIFACT_FORMAT_VERSION

SchemaVersion = Literal[1]
Mp4IndexKind = Literal["mp4-index"]
ContainerKind = Literal["fragmented", "nonfragmented"]
IndexPlacementMode = Literal["separate_root", "beside_source"]

#: Bumped manually when extraction semantics change.
_EXTRACTION_VERSION = 2


def _join(root: str, name: str) -> str:
    """Append *name* as a path segment onto *root*, preserving a URI's scheme separators."""
    if "://" not in root:
        return f"{root.rstrip('/')}/{name}"
    parsed = urlsplit(root)
    return parsed._replace(path=f"{parsed.path.rstrip('/')}/{name}").geturl()


class Mp4IndexInputConfig(ConfigSection):
    """Exactly one of an explicit object set or a discovered root+glob set."""

    uris: tuple[str, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit media locations -- no discovery, no globs, no limit. Set exactly one of uris or path_prefix."
        ),
        examples=[["s3://example-bucket/raw/session-01/unit-00/front.mp4"]],
    )
    path_prefix: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Local directory or s3:// prefix scanned recursively for candidate videos, in place of uris; requires "
            "globs. For example, path_prefix: s3://example-bucket/raw with globs: [unit-*/*.mp4]."
        ),
        examples=["s3://example-bucket/raw"],
    )
    globs: tuple[str, ...] = Field(
        default=(),
        description=(
            "Required when path_prefix is set. A video matches if any pattern matches, applied "
            "against each object's path relative to path_prefix."
        ),
        examples=[["unit-*/*.mp4"]],
    )
    exclude_globs: tuple[str, ...] | None = Field(
        default=None,
        description="Only meaningful with path_prefix. A video is dropped if any pattern matches a globs hit.",
    )
    limit: int | None = Field(
        default=None,
        ge=1,
        description="Only meaningful with path_prefix. Optional cap applied after discovery.",
    )
    container_kind: ContainerKind = Field(
        description=(
            "MP4 container shape of every input video: fragmented also walks each file for moof boxes, while "
            "nonfragmented reads moov alone."
        ),
    )

    @field_validator("uris", "globs", "exclude_globs", mode="before")
    @classmethod
    def _coerce_tuples(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("uris")
    @classmethod
    def _validate_uris(cls, uris: tuple[str, ...] | None) -> tuple[str, ...] | None:
        return None if uris is None else tuple(normalize_location(uri) for uri in uris)

    @field_validator("path_prefix")
    @classmethod
    def _validate_path_prefix(cls, prefix: str | None) -> str | None:
        return None if prefix is None else normalize_location(prefix)

    @model_validator(mode="after")
    def _validate_input_mode(self) -> Self:
        if (self.uris is None) == (self.path_prefix is None):
            msg = "input must set exactly one of 'uris' or 'path_prefix'"
            raise ValueError(msg)
        if self.path_prefix is not None and not self.globs:
            msg = "input.globs is required when path_prefix is set"
            raise ValueError(msg)
        if self.uris is not None and (self.globs or self.exclude_globs is not None or self.limit is not None):
            msg = "input.globs/exclude_globs/limit are only meaningful with path_prefix, not uris"
            raise ValueError(msg)
        return self


class Mp4IndexPlacementConfig(ConfigSection):
    """Where each video's index artifact is written: ``{root}/{session}/{optional_path}/{below session}``."""

    mode: IndexPlacementMode = Field(
        default="separate_root",
        description=(
            "separate_root writes under root, mirroring sessions; beside_source writes into each "
            "source's own tree and needs write access there."
        ),
    )
    root: str | None = Field(
        default=None,
        min_length=1,
        description="separate_root only: artifact root, or null for {output.path}/index.",
        examples=["s3://example-bucket/mp4-index-artifacts"],
    )
    optional_path: str | None = Field(
        default=None,
        min_length=1,
        description="Relative path inserted below each session directory, e.g. derived/mp4-index.",
        examples=["derived/mp4-index"],
    )

    @field_validator("root")
    @classmethod
    def _validate_root(cls, root: str | None) -> str | None:
        return None if root is None else normalize_location(root)

    @field_validator("optional_path")
    @classmethod
    def _validate_optional_path(cls, optional_path: str | None) -> str | None:
        if optional_path is None:
            return None
        segments = optional_path.split("/")
        if any(segment in ("", ".", "..") for segment in segments) or "://" in optional_path:
            msg = "optional_path must be a relative path of non-empty segments, without '.', '..', or a scheme"
            raise ValueError(msg)
        return optional_path

    @model_validator(mode="after")
    def _validate_mode(self) -> Self:
        if self.mode == "beside_source" and self.root is not None:
            msg = "output.index_placement.root is only meaningful with mode separate_root"
            raise ValueError(msg)
        return self


class Mp4IndexOutputConfig(ConfigSection):
    """Canonical datasets under one output root, and where index artifacts are placed."""

    path: str = Field(
        min_length=1,
        description="Root that will contain manifest.lance, errors.lance, and, by default, index artifacts.",
    )
    index_placement: Mp4IndexPlacementConfig = Field(
        default_factory=Mp4IndexPlacementConfig,
        description=(
            "Index artifacts go under {output.path}/index unless root is set, or mode: beside_source writes them "
            "into each source's tree, with optional_path nesting them below each session."
        ),
    )

    @property
    def manifest_lance_uri(self) -> str:
        """``{path}/manifest.lance``."""
        return _join(self.path, "manifest.lance")

    @property
    def errors_lance_uri(self) -> str:
        """``{path}/errors.lance``."""
        return _join(self.path, "errors.lance")

    @property
    def index_root(self) -> str | None:
        """The separate artifact root (default ``{path}/index``), or ``None`` beside the source."""
        if self.index_placement.mode == "beside_source":
            return None
        return self.index_placement.root or _join(self.path, "index")

    @field_validator("path")
    @classmethod
    def _validate_path(cls, path: str) -> str:
        return normalize_location(path)


class Mp4IndexExecutionConfig(ConfigSection):
    """Settings that decide how a run is carried out -- mostly never what it produces.

    One exception: ``session_id_path_depth`` changes ``source_session_id``/``camera_key`` for
    identical input bytes. It lives here, not in ``input``, because it configures *how to parse*
    an already-chosen path, not *which* videos are chosen.
    """

    session_id_path_depth: int = Field(
        default=2,
        ge=1,
        description=(
            "How many directories up from media_location the session segment sits, for deriving "
            "source_session_id/camera_key generically from the path. Defaults to 2, matching a "
            "{prefix}/{session}/unit-NN/camera_X.mp4 layout; a layout one directory deeper "
            "({prefix}/{session}/unit-NN/extra/camera_X.mp4) needs depth=3 set explicitly. One "
            "run still assumes a single, uniform depth across every video it indexes -- a corpus "
            "mixing both layouts in one run is not yet supported."
        ),
    )
    storage_profile: str = Field(
        default="default",
        min_length=1,
        description="Profile name used to build storage clients for sources, index artifacts, and Lance datasets.",
    )
    min_actors: int = Field(
        default=2,
        ge=1,
        description=(
            "Minimum Ray Data actor pool size. Ray Data's own unconstrained autoscaling shrinks "
            "the pool as the remaining queue thins, serializing a batch's last items onto a "
            "single actor; a floor above 1 keeps that from happening."
        ),
    )
    max_actors: int | None = Field(
        default=None,
        ge=1,
        description="Maximum Ray Data actor pool size, or null to let Ray Data bound it by available resources.",
    )
    actor_memory_gb: float | None = Field(
        default=0.5,
        gt=0.0,
        description="Amount of heap one indexing actor reserves, in GiB, or null to accept Ray Data's own default.",
    )
    skip_known_failures: bool = Field(
        default=True,
        description="Skip a candidate whose video_id already has a row in errors_lance_uri, rather than retrying.",
    )
    videos_per_fragment: int = Field(
        default=1_000,
        ge=1,
        description=(
            "Manifest rows per staged Lance fragment, and therefore per driver-side commit. "
            "Smaller means more frequent commits (less recomputation lost to a mid-run crash), "
            "at the cost of more, smaller Lance fragments to compact later."
        ),
    )
    progress: bool = Field(default=False, description="Draw Ray Data progress bars. Off by default.")
    chunk_bytes: int = Field(
        default=64 * 1024 * 1024,
        ge=1,
        description=(
            "Bytes fetched per request while walking a fragmented file for moof boxes. Only "
            "exercised when input.container_kind == 'fragmented' and no reusable index artifact exists."
        ),
    )
    no_progress_timeout_s: float = Field(
        default=3600.0,
        ge=1.0,
        description=(
            "Ray Data's execution_no_progress_timeout_s: the conditional moof-walk branch can "
            "run for tens of minutes on a single large fragmented file with no block boundary "
            "crossed, indistinguishable from a hang to Ray Data's own 1800s default."
        ),
    )


class Mp4IndexRunConfig(RecipeConfig):
    """Shared settings and extraction contract for MP4 indexing recipes.

    Each recipe subclasses this with its own single-value ``kind`` ``Literal``, which
    ``extraction_contract`` binds, and builds its pipeline kind from that subclass.
    """

    schema_version: SchemaVersion
    kind: str
    input: Mp4IndexInputConfig = Field(
        description=(
            "Videos to index: set exactly one of uris, or path_prefix with globs to discover them recursively "
            "beneath a prefix."
        ),
    )
    output: Mp4IndexOutputConfig
    execution: Mp4IndexExecutionConfig = Field(
        default_factory=Mp4IndexExecutionConfig,
        description=(
            "How a run is carried out. Only session_id_path_depth changes what it produces, so only it joins "
            "the extraction contract."
        ),
    )

    def artifact_contract(self, *, indexer: Indexer) -> dict[str, object]:
        """Describe what determines an index artifact's content for identical input bytes.

        Embedded in every artifact. Identity, placement, and execution tuning are excluded, since
        none changes the artifact. *indexer* is ``INDEXER_PYAV`` or ``INDEXER_BOX_WALKER``, whose
        timestamps and metadata can differ for the same file. ``kind`` separates recipes that share
        an indexer but produce different frame columns, so one never reuses another's artifact.
        """
        return {
            "kind": self.kind,
            "format_version": INDEX_ARTIFACT_FORMAT_VERSION,
            "extraction_version": _EXTRACTION_VERSION,
            "indexer": indexer,
            "container_kind": self.input.container_kind,
        }

    def extraction_contract(self, *, indexer: Indexer) -> dict[str, object]:
        """Describe extraction-time manifest semantics, independently of execution tuning.

        The artifact contract plus ``session_id_path_depth``, which changes the manifest's
        identity columns for identical input bytes.
        """
        return {
            **self.artifact_contract(indexer=indexer),
            "session_id_path_depth": self.execution.session_id_path_depth,
        }

    def extraction_contract_id(self, *, indexer: Indexer) -> str:
        """Identify compatible extraction work by *indexer*."""
        return canonical_digest(self.extraction_contract(indexer=indexer))


class ResolvedMp4IndexConfig(Mp4IndexRunConfig):
    """Canonical execution contract for the ``mp4-index`` recipe."""

    kind: Mp4IndexKind
