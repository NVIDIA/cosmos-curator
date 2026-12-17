# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise GPU frame-filter hosting and Arrow payload pruning on CPU."""

from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest

from cosmos_curator.next.core.fanout_checkpoints import FANOUT_RESUME_COLUMN, FANOUT_RESUME_FIELD
from cosmos_curator.next.filters import stage
from cosmos_curator.next.filters.config import FilterBlockConfig
from cosmos_curator.next.filters.contracts import FILTER_RESULTS_FIELD, FilterResult
from cosmos_curator.next.filters.frames import GPU_FRAMES_TYPE, GpuFrames, frames_column
from cosmos_curator.next.utils.arrow_utils import null_selected_rows
from tests.cosmos_curator.next.gpu_filter_fakes import FakeGpuFilterConfig, stub_gpu_filter

type StartStage = Callable[[FilterBlockConfig], tuple[stage.FrameFilterStage, Mock]]


@pytest.fixture
def first() -> FakeGpuFilterConfig:
    """Return the deciding GPU filter under test."""
    return FakeGpuFilterConfig(kind="blockiness", name="first", sample_fps=2.0, max_score=0.5)


@pytest.fixture
def start_stage(first: FakeGpuFilterConfig, monkeypatch: pytest.MonkeyPatch) -> StartStage:
    """Construct the actor locally with a recorded plugin lifecycle."""

    def start(block: FilterBlockConfig) -> tuple[stage.FrameFilterStage, Mock]:
        plugin = stub_gpu_filter(first)
        monkeypatch.setattr(stage, "build_filter", Mock(return_value=plugin))
        return stage.FrameFilterStage(filter_config=first, block=block, batch_size=7), plugin

    return start


def _frames(value: int) -> pa.StructArray:
    return GpuFrames(
        frames=np.full((2, 2, 3, 3), value, dtype=np.uint8),
        pts_ns=np.array([0, 500_000_000], dtype=np.int64),
        weights=np.array([1, 2], dtype=np.int64),
    ).to_arrow()


def _stage_input(**columns: pa.ChunkedArray) -> pa.Table:
    row_count = len(next(iter(columns.values())))
    return pa.table({FILTER_RESULTS_FIELD.name: pa.array([[]] * row_count, type=FILTER_RESULTS_FIELD.type), **columns})


def test_loads_filter_once_with_configured_batch_size(first: FakeGpuFilterConfig, start_stage: StartStage) -> None:
    """Load the plugin once when the host constructs its actor."""
    _, plugin = start_stage(FilterBlockConfig(filters=(first,)))

    plugin.load.assert_called_once_with(batch_size=7)


def test_null_frame_row_skips_evaluation(first: FakeGpuFilterConfig, start_stage: StartStage) -> None:
    """Consume a null frame column without evaluating the source."""
    actor, plugin = start_stage(FilterBlockConfig(filters=(first,)))
    batch = _stage_input(**{frames_column(first.name): pa.chunked_array([pa.nulls(1, GPU_FRAMES_TYPE)])})

    assert actor(batch).equals(batch.drop_columns([frames_column(first.name)]))
    plugin.evaluate.assert_not_called()


def test_evaluates_multichunk_slices_without_copying(first: FakeGpuFilterConfig, start_stage: StartStage) -> None:
    """Keep pixels as views even when the first chunk starts at a nonzero row offset."""
    actor, plugin = start_stage(FilterBlockConfig(filters=(first,)))
    left = pa.concat_arrays([_frames(1), _frames(2)]).slice(1)
    right = _frames(3)
    batch = _stage_input(**{frames_column(first.name): pa.chunked_array([left, right])})
    passed = FilterResult(name=first.name, kind=first.kind, passed=True, score=0.25)
    failed = FilterResult(name=first.name, kind=first.kind, passed=False, score=0.75)
    plugin.evaluate.side_effect = [passed, failed]

    output = actor(batch)

    assert [FilterResult.from_column(row) for row in output[FILTER_RESULTS_FIELD.name].to_pylist()] == [
        (passed,),
        (failed,),
    ]
    assert frames_column(first.name) not in output.column_names
    for evaluation, chunk, pixel in zip(plugin.evaluate.call_args_list, (left, right), (2, 3), strict=True):
        frames, sample = evaluation.args
        assert np.shares_memory(frames, np.frombuffer(chunk.field("frames").buffers()[2], dtype=np.uint8))
        assert np.all(frames == pixel)
        np.testing.assert_array_equal(sample.pts_ns, [0, 500_000_000])
        np.testing.assert_array_equal(sample.weights, [1, 2])


@pytest.mark.parametrize(
    ("decision", "first_passed", "later_threshold", "later_null_count"),
    [
        ("all_pass", False, 0.5, 1),
        ("any_pass", True, 0.5, 1),
        ("any_pass", True, None, 0),
    ],
    ids=["early-reject", "early-accept", "keep-score-only"],
)
def test_prunes_only_unneeded_later_frames(
    first: FakeGpuFilterConfig,
    start_stage: StartStage,
    decision: str,
    later_threshold: float | None,
    later_null_count: int,
    *,
    first_passed: bool,
) -> None:
    """Keep later payloads only for filters that still owe a result."""
    later = FakeGpuFilterConfig(kind="blockiness", name="later", sample_fps=2.0, max_score=later_threshold)
    block = FilterBlockConfig.model_validate({"filters": (first, later), "decision": decision})
    actor, plugin = start_stage(block)
    plugin.evaluate.return_value = FilterResult(
        name=first.name, kind=first.kind, passed=first_passed, score=0.0 if first_passed else 1.0
    )
    first_column, later_column = frames_column(first.name), frames_column(later.name)
    batch = _stage_input(**{first_column: pa.chunked_array([_frames(1)]), later_column: pa.chunked_array([_frames(2)])})

    assert actor(batch)[later_column].null_count == later_null_count


def test_null_selected_rows_preserves_retained_payload_views_across_chunks() -> None:
    """Null only selected rows and retain the other's original slice and buffer."""
    left = pa.concat_arrays([_frames(1), _frames(2)])
    right = pa.concat_arrays([_frames(3), _frames(4)])

    output = null_selected_rows(pa.chunked_array([left, right]), [True, False, False, True])

    first, second, third, fourth = GpuFrames.from_arrow(output)
    assert first is fourth is None
    assert second is not None
    assert third is not None
    for retained, source, pixel in ((second, left, 2), (third, right, 3)):
        assert np.all(retained.frames == pixel)
        assert np.shares_memory(retained.frames, np.frombuffer(source.field("frames").buffers()[2], dtype=np.uint8))


def test_rejection_nulls_only_its_own_row_across_chunks(first: FakeGpuFilterConfig, start_stage: StartStage) -> None:
    """Keep each row's result and preserve the frame buffers of non-rejected rows."""
    later = FakeGpuFilterConfig(kind="blockiness", name="later", sample_fps=2.0, max_score=0.5)
    actor, plugin = start_stage(FilterBlockConfig(filters=(first, later)))
    rejected = FilterResult(name=first.name, kind=first.kind, passed=False, score=1.0)
    accepted = FilterResult(name=first.name, kind=first.kind, passed=True, score=0.0)
    # Distinct accepted scores on either side of the chunk boundary expose a row swap.
    also_accepted = FilterResult(name=first.name, kind=first.kind, passed=True, score=0.25)
    plugin.evaluate.side_effect = [rejected, accepted, also_accepted]
    later_left, later_right = pa.concat_arrays([_frames(4), _frames(5)]), _frames(6)
    later_column = frames_column(later.name)
    batch = _stage_input(
        **{
            frames_column(first.name): pa.chunked_array([pa.concat_arrays([_frames(1), _frames(2)]), _frames(3)]),
            later_column: pa.chunked_array([later_left, later_right]),
        }
    )

    output = actor(batch)

    assert [FilterResult.from_column(row) for row in output[FILTER_RESULTS_FIELD.name].to_pylist()] == [
        (rejected,),
        (accepted,),
        (also_accepted,),
    ]
    pruned, second, third = GpuFrames.from_arrow(output[later_column])
    assert pruned is None
    assert second is not None
    assert third is not None
    for retained, source, pixel in ((second, later_left, 5), (third, later_right, 6)):
        assert np.all(retained.frames == pixel)
        assert np.shares_memory(retained.frames, np.frombuffer(source.field("frames").buffers()[2], dtype=np.uint8))


def test_source_bytes_preserved_zero_copy_for_accepted_and_nulled_for_rejected(
    first: FakeGpuFilterConfig, start_stage: StartStage
) -> None:
    """Keep source_bytes zero-copy on accepted rows while nulling rejected rows immediately."""
    actor, plugin = start_stage(FilterBlockConfig(filters=(first,)))
    rejected = FilterResult(name=first.name, kind=first.kind, passed=False, score=0.9)
    accepted = FilterResult(name=first.name, kind=first.kind, passed=True, score=0.1)
    also_accepted = FilterResult(name=first.name, kind=first.kind, passed=True, score=0.2)
    plugin.evaluate.side_effect = [rejected, accepted, also_accepted]
    left_bytes = pa.array([b"drop-me" * 16, b"keep-left" * 16], type=pa.large_binary())
    right_bytes = pa.array([b"keep-right" * 16], type=pa.large_binary())
    resume = pa.array(
        [
            None,
            {"expected_subitem_count": 2, "completed_subitem_ids": ["sp0"]},
            None,
        ],
        type=FANOUT_RESUME_FIELD.type,
    )
    batch = _stage_input(
        **{
            frames_column(first.name): pa.chunked_array([pa.concat_arrays([_frames(1), _frames(2)]), _frames(3)]),
            stage.SOURCE_BYTES_COLUMN: pa.chunked_array([left_bytes, right_bytes]),
            FANOUT_RESUME_COLUMN: pa.chunked_array([resume]),
        }
    )

    output = actor(batch)

    out_bytes = output[stage.SOURCE_BYTES_COLUMN]
    assert out_bytes.type == pa.large_binary()
    assert out_bytes.to_pylist() == [None, b"keep-left" * 16, b"keep-right" * 16]
    # Accepted rows retain the original Arrow data buffers without copying.
    assert out_bytes.chunk(1).buffers()[2].address == left_bytes.buffers()[2].address
    assert out_bytes.chunk(2).buffers()[2].address == right_bytes.buffers()[2].address
    assert output[FANOUT_RESUME_COLUMN].to_pylist() == resume.to_pylist()


def test_source_bytes_nulled_immediately_on_rejection_even_under_evaluate_all(
    first: FakeGpuFilterConfig, start_stage: StartStage
) -> None:
    """Under evaluate_all, later filters still keep their frames while source_bytes nulls immediately."""
    later = FakeGpuFilterConfig(kind="blockiness", name="later", sample_fps=2.0, max_score=0.5)
    actor, plugin = start_stage(FilterBlockConfig(filters=(first, later), evaluate_all=True))
    plugin.evaluate.return_value = FilterResult(name=first.name, kind=first.kind, passed=False, score=0.9)
    source_bytes = pa.array([b"doomed-source"], type=pa.large_binary())
    batch = _stage_input(
        **{
            frames_column(first.name): pa.chunked_array([_frames(1)]),
            frames_column(later.name): pa.chunked_array([_frames(2)]),
            stage.SOURCE_BYTES_COLUMN: pa.chunked_array([source_bytes]),
        }
    )

    output = actor(batch)

    assert output[frames_column(later.name)].null_count == 0
    assert output[stage.SOURCE_BYTES_COLUMN].type == pa.large_binary()
    assert output[stage.SOURCE_BYTES_COLUMN].to_pylist() == [None]


def test_source_bytes_preserved_for_already_accepted_skipped_row(
    first: FakeGpuFilterConfig, start_stage: StartStage
) -> None:
    """A skipped row whose earlier result already accepted keeps source_bytes zero-copy."""
    early = FakeGpuFilterConfig(kind="blockiness", name="early", sample_fps=2.0, max_score=0.5)
    block = FilterBlockConfig.model_validate({"filters": (early, first), "decision": "any_pass"})
    actor, plugin = start_stage(block)
    accepted_early = FilterResult.to_column((FilterResult(name="early", kind="blockiness", passed=True, score=0.1),))
    source_bytes = pa.array([b"already-accepted" * 16], type=pa.large_binary())
    batch = pa.table(
        {
            FILTER_RESULTS_FIELD.name: pa.array([accepted_early], type=FILTER_RESULTS_FIELD.type),
            frames_column(first.name): pa.chunked_array([pa.nulls(1, GPU_FRAMES_TYPE)]),
            stage.SOURCE_BYTES_COLUMN: pa.chunked_array([source_bytes]),
        }
    )

    output = actor(batch)

    plugin.evaluate.assert_not_called()
    assert output[stage.SOURCE_BYTES_COLUMN].to_pylist() == [b"already-accepted" * 16]
    assert output[stage.SOURCE_BYTES_COLUMN].chunk(0).buffers()[2].address == source_bytes.buffers()[2].address
