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

"""Read MCAP topic bounds and cut spans without decoding message payloads.

Preserve the source topic, schema, channel metadata, payloads, timestamps, and sequence numbers.
"""

import io
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, cast

from mcap.reader import make_reader
from mcap.records import Channel, Message, Schema
from mcap.summary import Summary

from cosmos_curator.core.sensors.utils.mcap import (
    McapMessageRecord,
    McapSchemaSpec,
    McapStreamSpec,
    channel_for_topic,
    iter_messages_log_time_ns,
    load_start_end_ns,
    schema_for_channel,
    write_mcap_messages,
)
from cosmos_curator.next.media.spans import Span
from cosmos_curator.next.recipes.multimodal_split.reports import InputDataError

McapMessage = tuple[Schema | None, Channel, Message]


def _log_time(message: McapMessage) -> int:
    """Return the MCAP envelope log time in nanoseconds."""
    return int(message[2].log_time)


@dataclass(frozen=True)
class SpanCut:
    """Messages for a half-open span, with an optional preceding message.

    body contains messages in [start_ns, end_ns); leading is the last message
    strictly before start_ns, or None.
    """

    span: Span
    leading: McapMessage | None
    body: list[McapMessage]


_LIBRARY = "cosmos-curator multimodal-split"

# Past any recorder's clock. The reader takes a half-open interval and there is
# no sentinel for "to the end", so the whole topic is asked for as one.
_NO_END = 2**63 - 1


def resolve_topic(summary: Summary | None, configured: str | None) -> str:
    """Return the configured topic, or the sole topic in the summary.

    Require a summary and an explicit topic when multiple topics exist.
    """
    if summary is None:
        msg = "MCAP has no summary, so its topics cannot be listed without reading it whole"
        raise InputDataError(msg)
    if configured is not None:
        return configured
    topics = sorted({channel.topic for channel in summary.channels.values()})
    if not topics:
        msg = "MCAP carries no channels, so there is no topic to cut"
        raise InputDataError(msg)
    if len(topics) > 1:
        msg = f"MCAP carries {len(topics)} topics, so one must be named in config: {', '.join(topics)}"
        raise InputDataError(msg)
    return topics[0]


def read_bounds(stream: io.BufferedIOBase, configured_topic: str | None) -> tuple[int, int]:
    """Return inclusive first and last log times for the selected topic, in nanoseconds."""
    reader = make_reader(cast("BinaryIO", stream))
    topic = resolve_topic(reader.get_summary(), configured_topic)
    return load_start_end_ns(reader, topic)


class McapTopicWriter:
    """Read a buffered MCAP and preserve its topic, schema, and channel metadata for clip writers."""

    def __init__(self, mcap_bytes: bytes, configured_topic: str | None) -> None:
        """Open the MCAP bytes and resolve the output topic and schema."""
        self._reader = make_reader(io.BytesIO(mcap_bytes))
        summary = self._reader.get_summary()
        if summary is None:
            msg = "MCAP has no summary, so its channels cannot be read without reading it whole"
            raise InputDataError(msg)
        self.topic = resolve_topic(summary, configured_topic)
        channel = channel_for_topic(summary, self.topic)
        if channel is None:
            msg = f"MCAP carries no channel for topic {self.topic!r}"
            raise InputDataError(msg)
        schema = schema_for_channel(summary, channel, self.topic)
        self.schema_name = schema.name
        self._stream = McapStreamSpec(
            topic=self.topic,
            schema=McapSchemaSpec(
                name=schema.name,
                encoding=schema.encoding,
                data=schema.data,
                message_encoding=channel.message_encoding,
            ),
            channel_metadata=channel.metadata,
            library=_LIBRARY,
        )


class McapSpanWriter(McapTopicWriter):
    """Cut a buffered MCAP topic into a file per span."""

    def iter_spans(self, spans: Sequence[Span]) -> Iterator[SpanCut]:
        """Select messages for ascending, non-overlapping spans in one forward pass.

        Each cut contains messages inside [start_ns, end_ns) and the last preceding
        message, if present. Source-read exceptions propagate and terminate the iterator.
        """
        previous: McapMessage | None = None
        messages = iter_messages_log_time_ns(self._reader, self.topic, 0, _NO_END)
        pending = next(messages, None)
        last_end_ns: int | None = None
        for span in spans:
            if last_end_ns is not None and span.start_ns < last_end_ns:
                msg = f"spans must ascend and not overlap, but {span.start_ns} follows {last_end_ns}"
                raise InputDataError(msg)
            last_end_ns = span.end_ns

            # Everything before the span is behind the cursor; the last of them is
            # the bracket. Keeping only the last is what bounds this to a clip's
            # worth of messages rather than the session's.
            while pending is not None and _log_time(pending) < span.start_ns:
                previous = pending
                pending = next(messages, None)
            body: list[McapMessage] = []
            while pending is not None and _log_time(pending) < span.end_ns:
                body.append(pending)
                pending = next(messages, None)

            yield SpanCut(span=span, leading=previous, body=body)
            if body:
                previous = body[-1]

    def write_cut(self, cut: SpanCut, dest: Path) -> tuple[int, int]:
        """Write a cut's half-open body and optional preceding message to dest.

        Return (total messages written, messages inside the span).
        """
        selected = ([cut.leading] if cut.leading is not None else []) + cut.body
        stats = write_mcap_messages(
            dest,
            stream=self._stream,
            records=(
                McapMessageRecord(
                    data=message.data,
                    log_time_ns=message.log_time,
                    publish_time_ns=message.publish_time,
                    sequence=message.sequence,
                )
                for _schema, _channel, message in selected
            ),
        )
        return stats.message_count, len(cut.body)
