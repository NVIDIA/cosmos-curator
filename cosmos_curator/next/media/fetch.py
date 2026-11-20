# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch whole media objects in a lazy Ray Data map, with one concurrent read per IO slot."""

from typing import Any, Literal, Self

from pydantic import Field, model_validator
from ray.data import ActorPoolStrategy, Dataset

from cosmos_curator.core.utils import environment
from cosmos_curator.next.core.config import Concurrency, ConfigSection
from cosmos_curator.next.core.ray_autoscaling import configure_download_actor_autoscaling
from cosmos_curator.next.utils.media_reader import (
    MediaIntegrityError,
    MediaObjectError,
    MediaObjectReader,
    MediaSizeLimitError,
)


class MediaFetch(ConfigSection):
    """Bind a row's media descriptor and its fetch policy.

    ``apply(rows)`` preserves the input columns and adds ``media_bytes`` and ``media_error``.
    On success these hold the encoded bytes and null. With ``on_object_error="record"``,
    an unusable object yields null bytes and an error with ``type``, ``message``, and the
    optional integrity ``code``. Transport and systemic failures propagate. Exceeding
    an execution limit raises when increasing it could admit the object.
    """

    uri_column: str = Field(min_length=1, description="Column containing the whole object's location.")
    expected_size_column: str | None = Field(
        default=None, min_length=1, description="Column containing the exact byte count."
    )
    expected_sha256_column: str | None = Field(
        default=None, min_length=1, description="Column containing the expected SHA-256 hex digest."
    )
    max_bytes: int | None = Field(
        default=None, ge=1, description="Execution byte limit per object. A recorded size also bounds the read."
    )
    on_object_error: Literal["raise", "record"] = Field(
        default="raise", description="Raise an object failure or return it in media_error."
    )
    storage_profile: str = Field(default="default", min_length=1, description="Credential profile for media reads.")
    max_attempts: int = Field(default=3, ge=1, description="Total attempts per read for transient storage faults.")
    concurrency: Concurrency = Field(
        default="auto", description="Maximum fetch actors in this operator's pool. Auto follows live IO capacity."
    )

    @model_validator(mode="after")
    def _require_byte_bound(self) -> Self:
        if self.max_bytes is None and self.expected_size_column is None:
            msg = "MediaFetch requires max_bytes or expected_size_column to bound each read"
            raise ValueError(msg)
        return self

    def apply(self, rows: Dataset) -> Dataset:
        """Append the fetch operator. Each worker holds a curator_io slot and accepts one task at a time."""
        configure_download_actor_autoscaling(rows.context)
        return rows.map(
            FetchMediaBytes,  # type: ignore[arg-type]  # Ray accepts worker classes with constructor arguments.
            fn_constructor_args=(self,),
            compute=ActorPoolStrategy(
                min_size=1,
                max_size=None if self.concurrency == "auto" else self.concurrency,
                max_tasks_in_flight_per_actor=1,
                max_concurrent_calls_per_actor=1,
            ),
            num_cpus=0.25,
            resources={environment.CURATOR_IO_RESOURCE_NAME: 1.0},
            # Ray can exhaust finite task retries on ActorUnavailableError while a lost
            # node is still being detected. Reads can replay once a worker rejoins.
            max_restarts=-1,
            max_task_retries=-1,
        )


class FetchMediaBytes:
    """Worker callable for MediaFetch. It can also read individual rows without starting Ray."""

    def __init__(self, fetch: MediaFetch) -> None:
        """Create a reader for this worker incarnation."""
        self._fetch = fetch
        self._reader = MediaObjectReader(storage_profile=fetch.storage_profile, max_attempts=fetch.max_attempts)

    def __call__(self, row: dict[str, Any]) -> dict[str, Any]:
        """Fetch one row, preserving its identity, other columns, and failure boundary."""
        if "media_bytes" in row or "media_error" in row:
            msg = "MediaFetch input already contains a reserved output column (media_bytes or media_error)"
            raise ValueError(msg)
        fetch = self._fetch
        uri = row[fetch.uri_column]
        if not isinstance(uri, str):
            msg = f"{fetch.uri_column} must contain a media URI or local path, got {uri!r}"
            raise TypeError(msg)
        expected_size = None
        limit = fetch.max_bytes
        if fetch.expected_size_column is not None:
            expected_size = row[fetch.expected_size_column]
            if type(expected_size) is not int or expected_size < 1:
                msg = (
                    f"{fetch.expected_size_column} must contain a positive byte count for {uri}, got {expected_size!r}"
                )
                raise ValueError(msg)
            limit = expected_size if limit is None else min(limit, expected_size)
        assert limit is not None  # MediaFetch requires a fixed or per-row bound.
        digest = None
        if fetch.expected_sha256_column is not None:
            digest = row[fetch.expected_sha256_column]
            if not isinstance(digest, str):
                msg = f"{fetch.expected_sha256_column} must contain a SHA-256 hex digest for {uri}"
                raise TypeError(msg)
        try:
            payload = self._reader.read(uri, max_bytes=limit, expected_size=expected_size, expected_sha256=digest)
        except MediaObjectError as exc:
            # Exceeding the recorded size proves a bad descriptor even if the execution limit is raised.
            if fetch.on_object_error == "raise" or (isinstance(exc, MediaSizeLimitError) and limit != expected_size):
                raise
            return row | {
                "media_bytes": None,
                "media_error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "code": exc.code if isinstance(exc, MediaIntegrityError) else None,
                },
            }
        return row | {"media_bytes": payload, "media_error": None}
