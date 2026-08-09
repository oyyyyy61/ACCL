import json
import os
from pathlib import Path

import pytest

from offload import (
    AgentKVOffloadManager,
    BenchmarkSegment,
    CPUBlockBuffer,
    InMemoryGPUBlockAllocator,
    SegmentAction,
    SegmentType,
    block_segment_types,
    build_agencybench_segments,
    load_tokenizer,
    map_segments_to_token_blocks,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = Path(
    os.environ.get(
        "ACCL_TEST_TOKENIZER_PATH",
        REPOSITORY_ROOT / "models/Qwen3-0.6B",
    )
).expanduser()
DATA_ROOT = Path(
    os.environ.get("ACCL_DATA_ROOT", REPOSITORY_ROOT / "datasets")
).expanduser()
AGENCYBENCH_JSONL = DATA_ROOT / "agencybench_v2.jsonl"


def _tokenizer():
    if not TOKENIZER_PATH.is_dir():
        pytest.skip(f"optional Qwen3-0.6B tokenizer is unavailable: {TOKENIZER_PATH}")
    pytest.importorskip("transformers")
    return load_tokenizer(str(TOKENIZER_PATH))


def _agency_record(min_subtasks: int = 3) -> dict[str, object]:
    with AGENCYBENCH_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if int(record.get("subtask_count", 0) or 0) >= min_subtasks:
                return record
    raise RuntimeError("no AgencyBench record found")


def test_qwen_tokenizer_maps_agencybench_segments_to_monotonic_spans():
    record = _agency_record()
    segments = build_agencybench_segments(
        record,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )
    mapping = map_segments_to_token_blocks(
        segments,
        _tokenizer(),
        block_size=16,
    )

    assert mapping.token_ids
    assert mapping.segment_spans[0].start_token == 0
    assert mapping.segment_spans[-1].end_token == len(mapping.token_ids)
    for prev, cur in zip(mapping.segment_spans, mapping.segment_spans[1:]):
        assert prev.end_token <= cur.start_token
    assert mapping.block_spans[0].start_token == 0
    assert mapping.block_spans[-1].end_token == len(mapping.token_ids)
    assert {span.segment_type for span in mapping.segment_spans} >= {
        SegmentType.L0,
        SegmentType.L1,
        SegmentType.L2_RESUME,
    }


def test_boundary_block_uses_protective_segment_label():
    segments = [
        BenchmarkSegment("l0", "global shared prefix", SegmentType.L0),
        BenchmarkSegment("l1", "task role prefix", SegmentType.L1),
        BenchmarkSegment("l2", "subtask local details", SegmentType.L2_RESUME),
    ]
    mapping = map_segments_to_token_blocks(
        segments,
        _tokenizer(),
        block_size=4096,
    )

    assert len(mapping.block_spans) == 1
    block = mapping.block_spans[0]
    assert block.primary_segment_type == SegmentType.L0
    assert block.segment_types == (
        SegmentType.L0,
        SegmentType.L1,
        SegmentType.L2_RESUME,
    )


def test_token_block_segment_types_feed_layered_policy():
    record = _agency_record()
    segments = build_agencybench_segments(
        record,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )
    mapping = map_segments_to_token_blocks(
        segments,
        _tokenizer(),
        block_size=16,
    )
    gpu_blocks = list(range(10, 10 + len(mapping.block_spans)))
    segment_types = block_segment_types(mapping.block_spans)
    ref_counts = [
        16 if segment_type == SegmentType.L0 else 4 if segment_type == SegmentType.L1 else 1
        for segment_type in segment_types
    ]
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=len(gpu_blocks), block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=4096,
            initially_allocated=gpu_blocks,
        ),
    )
    manager.register_request(
        "agency-tokenized",
        "planner",
        gpu_blocks,
        segment_types=segment_types,
        ref_counts=ref_counts,
    )

    decisions = manager.segment_decisions(
        "agency-tokenized",
        predicted_tool_ms=3000.0,
        gpu_pressure=0.9,
    )
    protected = [decision for decision in decisions if decision.action == SegmentAction.PROTECT]
    offloaded = [
        decision
        for decision in decisions
        if decision.action == SegmentAction.OFFLOAD_CPU
    ]

    assert protected
    assert all(
        decision.segment_type in {SegmentType.L0, SegmentType.L1}
        for decision in protected
    )
    assert offloaded
    assert all(
        decision.segment_type in {SegmentType.L2_RESUME, SegmentType.L2_HISTORY}
        for decision in offloaded
    )
