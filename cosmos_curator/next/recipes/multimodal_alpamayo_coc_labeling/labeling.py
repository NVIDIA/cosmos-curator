# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two explicit labeling contracts sharing the component's event selection and media."""

import hashlib
import json
import math
from importlib.resources import files
from typing import Any, Literal, TypedDict

import numpy as np
from coc_labeling import api  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, StrictStr, ValidationError, field_validator
from pydantic_core import PydanticCustomError

LabelingMode = Literal["upstream", "custom"]
MOTION_POLICY = "structured_motion_v1"
ANNOTATION_FIELDS = (
    "critical_components_analysis",
    "ego_vehicle_motion_analysis",
    "trajectory_analysis",
    "chain_of_causation",
)


class StructuredAnnotation(BaseModel):
    """Required nullable analyses; null is accepted even when every field is absent in evidence."""

    model_config = ConfigDict(extra="forbid", strict=True)
    critical_components_analysis: StrictStr | None
    ego_vehicle_motion_analysis: StrictStr | None
    trajectory_analysis: StrictStr | None
    chain_of_causation: StrictStr | None

    @field_validator("*")
    @classmethod
    def nonblank(cls, value: str | None) -> str | None:
        """Preserve supplied strings verbatim and reject unsupported blank values."""
        if value is not None and not value.strip():
            error_type = "blank_analysis"
            msg = "analysis must be nonblank or null"
            raise PydanticCustomError(error_type, msg)
        return value


def prompt_bytes() -> bytes:
    """Read actual packaged UTF-8 prompt bytes, also used by identity."""
    return files(__package__).joinpath("prompts/structured_v1.txt").read_bytes()


class ResolvedPrompt(TypedDict):
    """Driver-resolved instructions shared by request construction and result identity."""

    text: str
    version: str
    sha256: str


def resolve_prompt(system_prompt: str | None) -> ResolvedPrompt:
    """Resolve the effective custom instructions once, preserving their UTF-8 content."""
    content = prompt_bytes() if system_prompt is None else system_prompt.encode("utf-8")
    return {
        "text": content.decode("utf-8"),
        "version": "structured_v1" if system_prompt is None else "inline",
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def response_schema(mode: LabelingMode) -> dict[str, Any]:
    """Return the schema used by both constrained decoding and acceptance."""
    return (StructuredAnnotation if mode == "custom" else api.OutputSchema).model_json_schema()


def labeling_identity(mode: LabelingMode, *, prompt: ResolvedPrompt | None = None) -> dict[str, Any]:
    """Keep planner provenance separate from the labeling prompt and acceptance."""
    if mode == "upstream":
        version, digest = api.prompt_identity()
    else:
        if prompt is None:
            msg = "custom labeling requires a resolved prompt"
            raise ValueError(msg)
        version, digest = prompt["version"], prompt["sha256"]
    return {
        "mode": mode,
        "prompt_version": version,
        "prompt_sha256": digest,
        "response_schema": response_schema(mode),
        "acceptance": "direct_json_nonblank_effect_v1" if mode == "upstream" else "strict_nullable_nonblank_v1",
        "motion_rendering": None if mode == "upstream" else MOTION_POLICY,
    }


def _reject_constant(value: str) -> None:
    msg = f"non-JSON constant: {value}"
    raise ValueError(msg)


def accept_structured(text: str, count: int | None, *, max_tokens: int) -> tuple[dict[str, Any] | None, str | None]:
    """Accept direct strict JSON, giving token-limit precedence only to rejected outputs."""
    reason = None
    accepted = None
    if not text.strip():
        reason = "blank"
    else:
        try:
            parsed = json.loads(text, parse_constant=_reject_constant)
        except (ValueError, TypeError, RecursionError):
            reason = "unparseable"
        else:
            try:
                accepted = StructuredAnnotation.model_validate(parsed).model_dump()
            except ValidationError as exc:
                reason = "blank" if all(error["type"] == "blank_analysis" for error in exc.errors()) else "schema"
    if reason and count is not None and count >= max_tokens:
        reason = "token_limit"
    return (accepted, None) if reason is None else (None, reason)


def _fixed(value: float, digits: int) -> str:
    rounded = round(float(value), digits)
    return f"{0.0 if rounded == 0 else rounded:.{digits}f}"


def render_motion(event: api.CocEventRequest, motion: dict[str, Any]) -> str:
    """Render 12 scalars from public event ticks, with attitude frames and wrap-safe turns."""
    h, a, f = event.speed_ticks[0], event.start_tick, event.speed_ticks[-1]
    timing = api.DEFAULT_EVENT_TIMING
    tick_seconds = timing.sample_interval_s / timing.sample_interval_ticks
    xy, heading, velocity = (motion[key] for key in ("xy", "heading", "velocity_xy"))
    forward = np.array([math.cos(heading[a]), math.sin(heading[a])])
    left = np.array([-forward[1], forward[0]])
    lines = [
        f"Motion context ({MOTION_POLICY}): forward-positive longitudinal; left-positive lateral and turns.",
        "Times below are relative to the anchor.",
        "Velocities use instantaneous vehicle-heading frames, including at rest/reverse (m/s).",
    ]
    for tick in (h, a, f):
        theta = heading[tick]
        longitudinal = velocity[tick] @ np.array([math.cos(theta), math.sin(theta)])
        lateral = velocity[tick] @ np.array([-math.sin(theta), math.cos(theta)])
        lines.append(
            f"t={_fixed((tick - a) * tick_seconds, 1)}s: "
            f"longitudinal={_fixed(longitudinal, 2)}, lateral={_fixed(lateral, 2)}"
        )
    lines.append(
        "Net displacements use the fixed anchor-heading frame (m); "
        "heading changes accumulate consecutive 10 Hz turns (degrees)."
    )
    for name, start, end in (("history past-to-anchor", h, a), ("future anchor-to-end", a, f)):
        displacement = xy[end] - xy[start]
        deltas = np.diff(heading[start : end + 1])
        turn = np.arctan2(np.sin(deltas), np.cos(deltas)).sum()
        lines.append(
            f"{name}: longitudinal={_fixed(displacement @ forward, 2)}, "
            f"lateral={_fixed(displacement @ left, 2)}, heading_change={_fixed(math.degrees(turn), 1)}"
        )
    lines.append(
        f"Video context: {len(event.frame_ticks)} ordered frames at {timing.sampled_fps:g} Hz, "
        f"from t={_fixed((event.frame_ticks[0] - a) * tick_seconds, 1)}s "
        f"through t={_fixed((event.frame_ticks[-1] - a) * tick_seconds, 1)}s relative to the anchor; "
        f"terminal motion at t={_fixed((f - a) * tick_seconds, 1)}s extends beyond the final camera sample."
    )
    return "\n".join(lines)


def event_messages(
    mode: LabelingMode, event: api.CocEventRequest, motion: dict[str, Any], *, prompt: ResolvedPrompt | None
) -> list[dict[str, Any]]:
    """Use upstream logical messages verbatim, or a separate Curator-defined task."""
    if mode == "upstream":
        return list(event.messages)
    if prompt is None:
        msg = "custom labeling requires a resolved prompt"
        raise ValueError(msg)
    context = (
        f"Selected action: {event.action}\n"
        f"Half-open interval: [{event.start_tick}, {event.end_tick}) ticks at 10 Hz; "
        f"episode-relative [{_fixed(event.start_tick / 10, 1)}, {_fixed(event.end_tick / 10, 1)}) seconds.\n"
        f"Anchor: tick {event.start_tick}, episode-relative {_fixed(event.start_tick / 10, 1)} seconds.\n"
        + render_motion(event, motion)
    )
    return [
        {"role": "system", "m_type": "text", "content": prompt["text"]},
        {"role": "user", "m_type": "text", "content": context},
        {"role": "user", "m_type": "video", "content": None},
    ]
