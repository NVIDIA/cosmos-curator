# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supported aligned-episode CoC recipe using shared enrichment publication."""

from collections import Counter
from functools import partial
from typing import Any

import lance

from cosmos_curator.next.core.ray_runtime import (
    configure_ray_data_progress,
    configure_ray_data_stability,
    ensure_ray_initialized,
)
from cosmos_curator.next.enrichment.contracts import EnrichmentBindings
from cosmos_curator.next.enrichment.execution import run_enrichment
from cosmos_curator.next.utils.local_uri import uri_scheme
from cosmos_curator.next.utils.uris import normalize_s3_uri

from .bindings import resolve_bindings, resolve_runtime
from .config import ResolvedConfig
from .contracts import field_names
from .labeling import ANNOTATION_FIELDS
from .preparation import ensure_event_encoder
from .processing import process


def _discovery_s3_uri(location: str) -> str | None:
    """Ignore malformed unpinned descriptors; discovery only establishes S3 access."""
    if not location.lower().startswith("s3://"):
        return None
    try:
        return normalize_s3_uri(location)
    except ValueError:
        return None


def _representative_s3_media(bindings: EnrichmentBindings, config: ResolvedConfig) -> tuple[str, ...]:
    """Find one matching S3 descriptor; all-local discovery scans the current table's metadata."""
    if any(uri_scheme(uri) == "s3" for uri in (bindings.uri, bindings.staging_root)):
        return ()
    # Supported updates preserve existing input/media. Discovery can see appended rows and enable S3
    # unnecessarily; processing/recovery remain pinned.
    dataset = lance.dataset(bindings.uri, storage_options=bindings.storage_options)
    for batch in dataset.scanner(columns=["camera_media", "sensor_media"], batch_size=1024).to_batches():
        for row in batch.to_pylist():
            for camera in row["camera_media"] or ():
                if (
                    camera["camera_key"] == config.context.camera_key
                    and (location := _discovery_s3_uri(str(camera["media_location"]))) is not None
                ):
                    return (location,)
            for sensor in row["sensor_media"] or ():
                if (
                    sensor["sensor_key"] == config.context.ego.sensor_key
                    and sensor["sensor_type"] == "egotrajectory"
                    and (location := _discovery_s3_uri(str(sensor["media_location"]))) is not None
                ):
                    return (location,)
    return ()


def _start_ray(bindings: EnrichmentBindings, *, config: ResolvedConfig) -> None:
    # Storage setup is independent of validate_input: durable readiness proof can skip it on resume.
    locations = _representative_s3_media(bindings, config)
    ensure_ray_initialized(runtime_env_vars=bindings.storage_env_vars(*locations))
    configure_ray_data_progress(progress=config.execution.progress)
    configure_ray_data_stability(disable_high_memory_detector=True)


def run_config(config: ResolvedConfig) -> dict[str, Any]:  # noqa: C901 -- aggregate complete selected results, including recovery
    """Publish one terminal result per selected episode and report the complete attempt."""
    runtime = resolve_runtime(config)
    bindings = resolve_bindings(config, runtime=runtime)
    ensure_event_encoder(selected_actions=config.selection.selected_actions)
    outcome = run_enrichment(
        bindings,
        start_ray=partial(_start_ray, config=config),
        process=partial(
            process,
            config=runtime,
            contract=bindings.spec.result_contract,
            columns=list(bindings.spec.input_fields.names),
        ),
    )
    events_field, meta_field = field_names(runtime)
    episodes: Counter[str] = Counter()
    events: Counter[str] = Counter()
    invalid: Counter[str] = Counter()
    # Counts episode and event error occurrences; the sum is not a failed-episode count.
    errors: Counter[str] = Counter()
    exclusions = {"motion": 0, "camera": 0}
    presence = dict.fromkeys(ANNOTATION_FIELDS, 0)
    for fragment_id in outcome.attempt.selected:
        fragment = outcome.dataset.get_fragment(fragment_id)
        if fragment is None:
            msg = f"selected fragment disappeared: {fragment_id}"
            raise RuntimeError(msg)
        for batch in fragment.scanner(columns=[events_field, meta_field]).to_batches():
            for row in batch.to_pylist():
                meta = row[meta_field]
                episodes[meta["status"]] += 1
                if meta["error_type"]:
                    errors[meta["error_type"]] += 1
                for name in exclusions:
                    exclusions[name] += meta[f"excluded_{name}_count"] or 0
                for event in row[events_field] or ():
                    events[event["status"]] += 1
                    if config.labeling.mode == "custom" and event["status"] == "success":
                        for name in presence:
                            presence[name] += event["annotation"][name] is not None
                    if event["invalid_reason"]:
                        invalid[event["invalid_reason"]] += 1
                    if event["error_type"]:
                        errors[event["error_type"]] += 1
    return {
        **outcome.summary(),
        "episodes_lance_uri": config.input.episodes_lance_uri,
        "episodes_lance_version": int(outcome.dataset.version),
        "resolved_config": config.model_dump(mode="json"),
        "result_contract": bindings.spec.result_contract,
        "alpamayo_coc": {
            "labeling_mode": config.labeling.mode,
            "prompt_source": (
                "upstream"
                if runtime["labeling_prompt"] is None
                else "packaged"
                if runtime["labeling_prompt"]["version"] == "structured_v1"
                else "inline"
            ),
            "prompt_sha256": bindings.spec.result_contract["labeling"]["prompt_sha256"],
            **({"annotation_presence": presence} if config.labeling.mode == "custom" else {}),
            "episodes": dict(episodes),
            "events": dict(events),
            "invalid_reasons": dict(invalid),
            "error_types": dict(errors),
            "exclusions": exclusions,
        },
    }
