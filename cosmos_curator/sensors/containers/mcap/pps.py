# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write public clock-correlation messages while retaining integer source readings."""

from collections.abc import Iterable, Iterator
from typing import BinaryIO

import numpy as np
import numpy.typing as npt
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from mcap.writer import Writer  # type: ignore[import-untyped]

from cosmos_curator.sensors.containers.mcap.writer import _BorrowedStream, _require_empty_sink
from cosmos_curator.sensors.data.pps import PpsData
from cosmos_curator.sensors.decoders.pps import MAX_PPS_MESSAGE_BYTES, PPS_SCHEMA, validate_pps_sample
from cosmos_curator.sensors.schemas.pps_pb2 import DESCRIPTOR, PpsSample


def write_pps_mcap(
    batches: Iterable[tuple[PpsData, npt.NDArray[np.int64]]],
    sink: BinaryIO,
    *,
    log_clock_id: str,
    topic: str = "pps",
) -> int:
    """Write one source's batches; callers own both storage and publication.

    Each batch carries the recorded MCAP times on the declared recorder clock.
    Payload clock layouts must remain stable across batches. Their signed integers,
    original units, and validity are preserved independently of the MCAP timeline.
    """
    _require_empty_sink(sink)
    if not topic or not log_clock_id:
        msg = "PPS topic and recorder clock ID must be nonempty"
        raise ValueError(msg)
    descriptor = FileDescriptorSet()
    DESCRIPTOR.CopyToProto(descriptor.file.add())
    writer = Writer(_BorrowedStream(sink))
    writer.start(library="cosmos_curator public PPS v1")
    schema_id = writer.register_schema(PPS_SCHEMA, "protobuf", descriptor.SerializeToString())
    signature = None
    channel = None
    count = 0
    for batch, log_time_ns in batches:
        clock_ids = sorted(batch.clocks)
        units = [batch.clocks[name].nanoseconds_per_unit for name in clock_ids]
        current = (batch.source_id, tuple(zip(clock_ids, units, strict=True)))
        if signature is not None and signature != current:
            msg = "PPS source or clock layout changed while writing one MCAP stream"
            raise ValueError(msg)
        signature = current
        if channel is None:
            channel = writer.register_channel(
                topic, "protobuf", schema_id, {"source_id": batch.source_id, "log_clock_id": log_clock_id}
            )
        for log_time, data in pps_messages(batch, log_time_ns, log_clock_id=log_clock_id):
            writer.add_message(channel, log_time, data, log_time, sequence=count % 2**32)
            count += 1
    writer.finish()
    return count


def pps_messages(
    batch: PpsData, log_time_ns: npt.NDArray[np.int64], *, log_clock_id: str
) -> Iterator[tuple[int, bytes]]:
    """Pair serialized PPS rows with their supplied MCAP log times."""
    if not isinstance(log_time_ns, np.ndarray) or log_time_ns.dtype != np.int64 or log_time_ns.shape != (len(batch),):
        msg = "PPS MCAP log_time_ns requires one int64 timestamp per row"
        raise ValueError(msg)
    clock_ids = sorted(batch.clocks)
    units = [batch.clocks[name].nanoseconds_per_unit for name in clock_ids]
    for row, recorded_ns in enumerate(log_time_ns):
        log_time = int(recorded_ns)
        if log_time < 0:
            msg = "MCAP log_time cannot represent a negative recorded log timestamp"
            raise ValueError(msg)
        sample = PpsSample(
            schema_version=1,
            source_id=batch.source_id,
            log_clock_id=log_clock_id,
            clock_ids=clock_ids,
            nanoseconds_per_unit=units,
            clock_values=[int(batch.clocks[name].values[row]) for name in clock_ids],
            clock_valid=[bool(batch.clocks[name].valid[row]) for name in clock_ids],
        )
        validate_pps_sample(sample)
        data = sample.SerializeToString()
        if len(data) > MAX_PPS_MESSAGE_BYTES:
            msg = "PPS message exceeds the size limit"
            raise ValueError(msg)
        yield log_time, data
