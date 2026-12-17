# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Joint episode result identity, ordered source bindings and terminal validation."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa

from cosmos_curator.models.registry import RegisteredModel, resolve_registered_model
from cosmos_curator.next.enrichment.contracts import FIELD_SET_METADATA, OWNER_METADATA
from cosmos_curator.next.recipes.multimodal_alignment import seconds_to_ns
from cosmos_curator.next.recipes.multimodal_multiview_caption.adapter import MultiViewAdapter
from cosmos_curator.next.recipes.multimodal_multiview_caption.config import (
    MultiViewContextConfig,
    ResolvedMultiviewCaptionConfig,
)
from cosmos_curator.next.recipes.multimodal_split.identities import MEDIA_CONTRACT_VERSION
from cosmos_curator.next.recipes.multimodal_split.records import RECORD_SCHEMA_VERSION
from cosmos_curator.next.utils.identity import canonical_digest

CAPTION_SCHEMA_VERSION = 1
_SHA256_HEX_LENGTH = 64

if TYPE_CHECKING:
    from lance.fragment import LanceFragment

DEFAULT_TASK = (
    "Describe the scene and events across the supplied views. Identify relevant camera labels and distinguish "
    "observations from uncertainty. Keep any reported timestamps within the shared episode interval."
)
SHARED_TIME_PREAMBLE = (
    "The following videos show simultaneous views of the same episode. "
    "All views share episode-relative time [0, {duration_s}) seconds; "
    "t=0 is the same instant. They are not consecutive time segments."
)
VIEW_HEADER = "Camera {camera_key}{label_suffix}. Shared interval [0, {duration_s}) seconds."
VIEW_TYPE = pa.struct(
    [
        pa.field("camera_key", pa.string(), nullable=False),
        pa.field("label", pa.string(), nullable=False),
        pa.field("media_sha256", pa.string()),
        pa.field("index_sha256", pa.string()),
        pa.field("sample_count", pa.int32()),
        pa.field("effective_frame_count", pa.int32()),
        pa.field("max_residual_ns", pa.int64()),
    ]
)
VIEWS_FIELD = pa.field("views", pa.large_list(pa.field("item", VIEW_TYPE, nullable=False)), nullable=False)


def strict_token_count(value: object, name: str) -> int | None:
    """Accept nullable nonnegative integer counts without coercing persisted evidence."""
    if value is None:
        return None
    if type(value) is not int or value < 0:
        msg = f"Invalid {name}"
        raise ValueError(msg)
    return value


def _duration_text(duration_ns: int) -> str:
    seconds, nanos = divmod(duration_ns, 1_000_000_000)
    return str(seconds) if not nanos else f"{seconds}.{nanos:09d}".rstrip("0")


def _logical_fields(config: ResolvedMultiviewCaptionConfig) -> pa.Schema:
    caption_name = f"caption_{config.context.variant}_{config.effective_result_key}_{config.model.variant}_views_v1"
    metadata_fields = [
        pa.field("caption_schema_version", pa.int32(), nullable=False),
        pa.field("result_key", pa.string(), nullable=False),
        pa.field("context_variant", pa.string(), nullable=False),
        pa.field("contract_digest", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("materialization_digest", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("model_key", pa.string(), nullable=False),
        pa.field("model_id", pa.string(), nullable=False),
        pa.field("model_revision", pa.string(), nullable=False),
        pa.field("model_precision", pa.string(), nullable=False),
        pa.field("prompt", pa.large_string(), nullable=False),
        pa.field("prompt_token_count", pa.int64()),
        pa.field("generated_token_count", pa.int64()),
        pa.field("error_type", pa.string()),
        pa.field("error_message", pa.large_string()),
        VIEWS_FIELD,
        pa.field("prepared_token_count", pa.int64()),
        pa.field("failed_camera", pa.string()),
        pa.field("failed_stage", pa.string()),
    ]
    ownership = {OWNER_METADATA: b"multimodal-multiview-caption", FIELD_SET_METADATA: caption_name.encode()}
    return pa.schema(
        [
            pa.field(caption_name, pa.large_string(), metadata=ownership),
            pa.field(f"{caption_name}_metadata", pa.struct(metadata_fields), metadata=ownership),
        ]
    )


@dataclass(frozen=True)
class MultiViewContract:
    """Resolved multi-view contract shared by preparation, inference and recovery."""

    config: ResolvedMultiviewCaptionConfig
    context: MultiViewContextConfig
    model: RegisteredModel
    adapter: MultiViewAdapter
    task: str
    identity_payload: dict[str, Any]
    fields: pa.Schema
    digest: str

    @property
    def caption_field_name(self) -> str:
        """Name the owned joint caption field."""
        return cast("str", self.fields.names[0])

    @property
    def metadata_field_name(self) -> str:
        """Name the owned source-bound metadata field."""
        return cast("str", self.fields.names[1])

    @classmethod
    def resolve(cls, config: ResolvedMultiviewCaptionConfig) -> "MultiViewContract":
        """Resolve metadata and identity without loading processors or model weights."""
        context = config.context
        model = resolve_registered_model(config.model.variant)
        adapter = MultiViewAdapter(
            video_fps=2,
            max_pixels_per_frame=832 * 1472,
            spatial_multiple=32,
            temporal_multiple=2,
            max_model_len=65_536,
            max_output_tokens=2_048,
            bitrate_bps=8_000_000,
            gop_size=30,
        )
        prompt = config.inference.prompt
        task = DEFAULT_TASK if prompt.mode == "default" else prompt.template
        logical = _logical_fields(config)
        identity_payload = {
            "caption_schema_version": CAPTION_SCHEMA_VERSION,
            "family": "separate_camera_videos_v1",
            "context_variant": context.variant,
            "result_key": config.effective_result_key,
            "cameras": [camera.model_dump() for camera in context.cameras],
            "clocks": {key: value.model_dump(mode="json") for key, value in config.clock_mappings.items()},
            "camera_max_delta_ns": seconds_to_ns(context.camera_max_delta_s),
            "sampling": "episode_grid_nearest_inclusive_tolerance_earlier_ties_v1",
            "task": task,
            "shared_time_preamble": SHARED_TIME_PREAMBLE,
            "camera_header": VIEW_HEADER,
            "duration_rendering": "integer_ns_decimal_seconds_v1",
            "model": {"id": model.model_id, "revision": model.revision, "precision": model.precision},
            "adapter": adapter.contract(len(context.cameras)),
            "episode_contract": {
                "record_schema_version": RECORD_SCHEMA_VERSION,
                "media_contract_version": MEDIA_CONTRACT_VERSION,
            },
            "fields": [_arrow_field_contract(field) for field in logical],
        }
        digest = canonical_digest(identity_payload)
        return cls(config, context, model, adapter, task, identity_payload, logical, digest)

    def messages(self, episode: dict[str, Any], video_urls: list[str]) -> list[dict[str, Any]]:
        """Assemble the shared-time preamble, camera headers/videos and final caption instruction."""
        if len(video_urls) != len(self.context.cameras):
            msg = "Every selected view must have exactly one video payload"
            raise ValueError(msg)
        duration = _duration_text(episode["exclusive_end_ns"] - episode["start_ns"])
        content: list[dict[str, Any]] = [{"type": "text", "text": SHARED_TIME_PREAMBLE.format(duration_s=duration)}]
        for camera, url in zip(self.context.cameras, video_urls, strict=True):
            suffix = "" if camera.label == camera.camera_key else f": {camera.label}"
            content.extend(
                [
                    {
                        "type": "text",
                        "text": VIEW_HEADER.format(
                            camera_key=camera.camera_key, label_suffix=suffix, duration_s=duration
                        ),
                    },
                    {"type": "video_url", "video_url": {"url": url}},
                ]
            )
        content.append({"type": "text", "text": self.task})
        return [{"role": "user", "content": content}]

    def source_views(self, episode: dict[str, Any]) -> list[dict[str, Any]]:
        """Keep known hashes and explicit absence even for an unprepared error row."""
        views = []
        for selected in self.context.cameras:
            matches = [camera for camera in episode["camera_media"] if camera["camera_key"] == selected.camera_key]
            if len(matches) > 1:
                msg = f"Ambiguous camera descriptors for {selected.camera_key!r}"
                raise ValueError(msg)
            camera = matches[0] if matches else {}
            views.append(
                {
                    "camera_key": selected.camera_key,
                    "label": selected.label,
                    "media_sha256": camera.get("media_sha256"),
                    "index_sha256": camera.get("index_sha256"),
                    "sample_count": None,
                    "effective_frame_count": None,
                    "max_residual_ns": None,
                }
            )
        return views

    def validate_fragment(self, fragment: "LanceFragment") -> None:
        """Recheck every published success/error against the pinned ordered source bindings."""
        columns = ["episode_id", "materialization_digest", "camera_media", *self.fields.names]
        caption_field, metadata_field = self.fields.names
        for batch in fragment.scanner(
            columns=columns, filter=f"{caption_field} IS NOT NULL OR {metadata_field} IS NOT NULL"
        ).to_batches():
            for row in batch.to_pylist():
                caption, metadata = (row[name] for name in self.fields.names)
                if metadata is None:
                    if caption is not None:
                        msg = "Pending multi-view metadata cannot have a visible caption"
                        raise ValueError(msg)
                    continue
                self.validate_value(caption, metadata, episode=row)

    def build_terminal_row(
        self,
        row: dict[str, Any],
        *,
        caption: str | None,
        status: str,
        prompt_token_count: int | None = None,
        generated_token_count: int | None = None,
    ) -> dict[str, Any]:
        """Persist all ordered view evidence inside the owned canonical field pair."""
        episode = row["episode"]
        metadata = {
            "caption_schema_version": CAPTION_SCHEMA_VERSION,
            "result_key": self.config.effective_result_key,
            "context_variant": self.context.variant,
            "contract_digest": self.digest,
            "episode_id": episode["episode_id"],
            "materialization_digest": episode["materialization_digest"],
            "model_key": self.model.key,
            "model_id": self.model.model_id,
            "model_revision": self.model.revision,
            "model_precision": self.model.precision,
            "prompt": self.task,
            "status": status,
            "views": row["views"],
            "prompt_token_count": prompt_token_count,
            "generated_token_count": generated_token_count,
            "prepared_token_count": row.get("prepared_token_count"),
            **{name: row.get(name) for name in ("error_type", "error_message", "failed_camera", "failed_stage")},
        }
        self.validate_value(caption, metadata, episode=episode)
        return {
            "fragment_id": row["fragment_id"],
            "row_offset": row["row_offset"],
            "episode_id": episode["episode_id"],
            self.fields.names[0]: caption,
            self.fields.names[1]: metadata,
        }

    def validate_value(self, caption: object, metadata: object, *, episode: dict[str, Any] | None = None) -> None:
        """Reject incompatible reuse and incomplete or contradictory terminal evidence."""
        if not isinstance(metadata, dict):
            msg = "A terminal multi-view result requires metadata"
            raise ValueError(msg)  # noqa: TRY004 -- reject invalid persisted values consistently.
        self._validate_identity(metadata)
        status = self._validate_terminal(caption, metadata)
        views = self._validate_views(metadata, status=status)
        if episode is not None:
            self._validate_source(metadata, views, episode=episode)

    def _validate_identity(self, metadata: dict[str, Any]) -> None:
        """Check persisted identity before interpreting terminal status or view evidence."""
        if type(metadata.get("caption_schema_version")) is not int:
            msg = "Invalid caption schema version"
            raise ValueError(msg)
        if not isinstance(metadata.get("episode_id"), str) or not metadata["episode_id"].strip():
            msg = "Terminal episode ID must be nonempty"
            raise ValueError(msg)
        _require_sha256(metadata.get("materialization_digest"), "Terminal materialization digest")
        expected = {
            "caption_schema_version": CAPTION_SCHEMA_VERSION,
            "result_key": self.config.effective_result_key,
            "context_variant": self.context.variant,
            "contract_digest": self.digest,
            "model_key": self.model.key,
            "model_id": self.model.model_id,
            "model_revision": self.model.revision,
            "model_precision": self.model.precision,
            "prompt": self.task,
        }
        if any(metadata.get(key) != value for key, value in expected.items()):
            msg = "Multi-view terminal contract identity differs from the selected contract"
            raise ValueError(msg)

    def _validate_terminal(self, caption: object, metadata: dict[str, Any]) -> str:
        """Check caption/error consistency and token counts in their original order."""
        status = metadata.get("status")
        if status not in {"success", "truncated", "error"}:
            msg = "Invalid multi-view terminal status"
            raise ValueError(msg)
        if status == "error":
            if caption is not None or any(
                not isinstance(metadata.get(name), str) or not metadata[name].strip()
                for name in ("error_type", "error_message", "failed_stage")
            ):
                msg = "An error requires a null caption and error details"
                raise ValueError(msg)
            if any(metadata.get(name) is not None for name in ("prompt_token_count", "generated_token_count")):
                msg = "Multi-view errors require null inference token counts"
                raise ValueError(msg)
        elif not isinstance(caption, str) or any(
            metadata.get(name) is not None for name in ("error_type", "error_message", "failed_camera", "failed_stage")
        ):
            msg = "A successful multi-view result requires caption text without error details"
            raise ValueError(msg)
        for name in ("prepared_token_count", "prompt_token_count", "generated_token_count"):
            strict_token_count(metadata.get(name), name)
        prepared = metadata.get("prepared_token_count")
        if status != "error" and prepared is None:
            msg = "Successful metadata requires a prepared token count"
            raise ValueError(msg)
        failed_camera = metadata.get("failed_camera")
        if failed_camera is not None and failed_camera not in {camera.camera_key for camera in self.context.cameras}:
            msg = "Failed camera is outside the ordered selection"
            raise ValueError(msg)
        generated = metadata.get("generated_token_count")
        if (
            status != "error"
            and generated is not None
            and ((status == "truncated") != (generated >= self.adapter.max_output_tokens))
        ):
            msg = "Terminal status differs from the generated-token cutoff"
            raise ValueError(msg)
        return cast("str", status)

    def _validate_views(self, metadata: dict[str, Any], *, status: str) -> list[dict[str, Any]]:
        """Validate the complete ordered selection and each view's preparation evidence."""
        views = metadata.get("views")
        if not isinstance(views, list) or len(views) != len(self.context.cameras):
            msg = "Terminal metadata must retain every selected view"
            raise ValueError(msg)
        for selected, view in zip(self.context.cameras, views, strict=True):
            _validate_view(view, camera_key=selected.camera_key, label=selected.label, status=status)
        return views

    def _validate_source(
        self, metadata: dict[str, Any], views: list[dict[str, Any]], *, episode: dict[str, Any]
    ) -> None:
        """Bind validated terminal evidence back to the current canonical source row."""
        if any(metadata.get(name) != episode[name] for name in ("episode_id", "materialization_digest")):
            msg = "Terminal source episode identity changed"
            raise ValueError(msg)
        for known, persisted in zip(self.source_views(episode), views, strict=True):
            if any(
                known[name] != persisted.get(name) for name in ("camera_key", "label", "media_sha256", "index_sha256")
            ):
                msg = "Terminal ordered source bindings changed"
                raise ValueError(msg)


def _validate_view(view: object, *, camera_key: str, label: str | None, status: str) -> None:
    """Check one view after selection shape and before source-binding validation."""
    if not isinstance(view, dict):
        msg = "Invalid terminal view metadata"
        raise ValueError(msg)  # noqa: TRY004 -- persisted result validation.
    if view.get("camera_key") != camera_key or view.get("label") != label:
        msg = "Terminal camera order or labels differ from the selection"
        raise ValueError(msg)
    if (view.get("media_sha256") is None) != (view.get("index_sha256") is None):
        msg = "Terminal view hashes must be present or absent together"
        raise ValueError(msg)
    for name in ("media_sha256", "index_sha256"):
        value = view.get(name)
        if value is None and status == "error":
            continue
        _require_sha256(value, f"Terminal view {name}")
    for name in ("sample_count", "effective_frame_count", "max_residual_ns"):
        value = view.get(name)
        if value is None and status == "error":
            continue
        if type(value) is not int or value < (0 if name == "max_residual_ns" else 1):
            msg = f"Invalid terminal view {name}"
            raise ValueError(msg)


def _require_sha256(value: object, label: str) -> None:
    if (
        not isinstance(value, str)
        or len(value) != _SHA256_HEX_LENGTH
        or any(character not in "0123456789abcdef" for character in value)
    ):
        msg = f"{label} must be a lowercase SHA-256 digest"
        raise ValueError(msg)


def _arrow_field_contract(field: pa.Field) -> dict[str, Any]:
    field_type: dict[str, Any] = (
        {"name": "struct", "fields": [_arrow_field_contract(child) for child in field.type]}
        if pa.types.is_struct(field.type)
        else {"name": str(field.type)}
    )
    if pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
        field_type = {
            "name": "large_list" if pa.types.is_large_list(field.type) else "list",
            "item": _arrow_field_contract(field.type.value_field),
        }
    metadata = {key.decode(): value.decode() for key, value in sorted((field.metadata or {}).items())}
    return {
        "name": field.name,
        "type": field_type,
        "nullable": field.nullable,
        "metadata": metadata,
    }
