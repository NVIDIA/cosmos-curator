# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ray Data actor stage hosting one GPU frame-filter plugin."""

from typing import Any, Final, cast

import pyarrow as pa

from cosmos_curator.next.filters.base import FrameSample
from cosmos_curator.next.filters.config import FilterBlockConfig, FrameFilterConfig
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterResult
from cosmos_curator.next.filters.decision import FilterOutcome, decide, should_evaluate
from cosmos_curator.next.filters.frames import GpuFrames, frames_column
from cosmos_curator.next.filters.plugins import build_filter
from cosmos_curator.next.utils.arrow_utils import null_selected_rows

SOURCE_BYTES_COLUMN: Final = "source_bytes"


class FrameFilterStage:
    """Evaluate exactly one GPU plugin in a shared Ray Data actor step.

    Each actor loads one plugin model. A null frame row passes through because
    an earlier result made this plugin unnecessary. Frame bytes are read from
    Arrow child buffers without ``to_pylist()`` or scalar conversion. When an
    optional ``source_bytes`` column rides on the batch, accepted rows retain it
    zero-copy and rejected rows null it immediately.
    """

    def __init__(self, *, filter_config: FrameFilterConfig, block: FilterBlockConfig, batch_size: int) -> None:
        """Build and load the actor-local plugin."""
        self._plugin = build_filter(filter_config)
        self._plugin.load(batch_size=batch_size)
        self._block = block
        # Rejecting source_bytes does not affect later score-only or evaluate_all plugins,
        # so evaluate rejection without waiting for remaining filters once failure is fixed.
        self._rejection_block = block.model_copy(update={"evaluate_all": False}) if block.evaluate_all else block
        self._column = frames_column(filter_config.name)
        gpu_filters = block.gpu_filters()
        names = [config.name for config in gpu_filters]
        # GPU plugins after this one. Once this result fixes the outcome, their
        # frame columns are nulled so those actors skip the row.
        self._later = gpu_filters[names.index(filter_config.name) + 1 :]

    def __call__(self, batch: pa.Table) -> pa.Table:
        """Append this plugin's result, drop its frames, and prune later work."""
        frame_column = batch[self._column]
        result_entries = batch[FILTER_RESULTS_FIELD.name].to_pylist()
        null_later = {config.name: [False] * batch.num_rows for config in self._later}
        has_source_bytes = SOURCE_BYTES_COLUMN in batch.schema.names
        null_source_bytes = [False] * batch.num_rows if has_source_bytes else []
        for row, frames in enumerate(GpuFrames.from_arrow(frame_column)):
            if frames is None:
                if has_source_bytes and result_entries[row]:
                    existing = FilterResult.from_column(result_entries[row])
                    null_source_bytes[row] = decide(existing, self._rejection_block).outcome is FilterOutcome.REJECT
                continue
            # NumPy arrays provide sequence indexing at runtime, although their
            # stubs do not inherit collections.abc.Sequence.
            prepared = cast("Any", frames.frames)
            result = self._plugin.evaluate(
                prepared,
                FrameSample(pts_ns=frames.pts_ns, weights=frames.weights),
            )
            row_results = (*FilterResult.from_column(result_entries[row]), result)
            result_entries[row] = FilterResult.to_column(row_results)
            for config in self._later:
                null_later[config.name][row] = not should_evaluate(config, row_results, self._block)
            if has_source_bytes:
                null_source_bytes[row] = decide(row_results, self._rejection_block).outcome is FilterOutcome.REJECT

        output = batch.drop_columns([self._column])
        result_position = output.schema.get_field_index(FILTER_RESULTS_FIELD.name)
        output = output.set_column(
            result_position,
            FILTER_RESULTS_FIELD,
            pa.array(result_entries, type=FILTER_RESULTS_FIELD.type),
        )
        for config in self._later:
            selected = null_later[config.name]
            if not any(selected):
                continue
            name = frames_column(config.name)
            position = output.schema.get_field_index(name)
            output = output.set_column(
                position,
                output.schema.field(name),
                null_selected_rows(output[name], selected),
            )
        if has_source_bytes and any(null_source_bytes):
            position = output.schema.get_field_index(SOURCE_BYTES_COLUMN)
            output = output.set_column(
                position,
                output.schema.field(SOURCE_BYTES_COLUMN),
                null_selected_rows(output[SOURCE_BYTES_COLUMN], null_source_bytes),
            )
        return output
