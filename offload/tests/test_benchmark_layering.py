import json
import os
from pathlib import Path

from offload import (
    AgentKVOffloadManager,
    CPUBlockBuffer,
    InMemoryGPUBlockAllocator,
    SegmentAction,
    SegmentType,
    build_agencybench_segments,
    segment_types_for_blocks,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(
    os.environ.get("ACCL_DATA_ROOT", REPOSITORY_ROOT / "datasets")
).expanduser()
AGENCYBENCH_JSONL = DATA_ROOT / "agencybench_v2.jsonl"


def _load_agencybench_records(
    limit: int = 8,
    min_subtasks: int = 3,
) -> list[dict[str, object]]:
    records = []
    with AGENCYBENCH_JSONL.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if int(record.get("subtask_count", 0) or 0) < min_subtasks:
                    continue
                records.append(record)
            if len(records) >= limit:
                break
    return records


def test_agencybench_mapping_distinguishes_l0_l1_l2_text_scopes():
    records = _load_agencybench_records(limit=8)

    l0_texts = []
    l1_texts = []
    l2_texts = []
    for record in records:
        segments = build_agencybench_segments(
            record,
            active_subtask_index=2,
            dead_subtask_index=int(record["subtask_count"]),
        )
        l0_texts.extend(
            segment.text for segment in segments if segment.segment_type == SegmentType.L0
        )
        l1_texts.extend(
            segment.text for segment in segments if segment.segment_type == SegmentType.L1
        )
        l2_texts.extend(
            segment.text for segment in segments if segment.segment_type.name.startswith("L2")
        )

    assert len(records) == 8
    assert len(set(l0_texts)) == 1
    assert len(set(l1_texts)) == len(records)
    assert len(l2_texts) >= 8 * 3
    assert all("Query:" in text for text in l2_texts)


def test_agencybench_layered_policy_protects_shared_prefixes():
    record = _load_agencybench_records(limit=1)[0]
    segments = build_agencybench_segments(record, active_subtask_index=2)
    gpu_blocks = list(range(10, 10 + len(segments)))
    ref_counts = [16 if segment.segment_type == SegmentType.L0 else 1 for segment in segments]
    ref_counts[1] = 4
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=8, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=64,
            initially_allocated=gpu_blocks,
        ),
    )
    manager.register_request(
        "agency-1",
        "planner",
        gpu_blocks,
        segment_types=segment_types_for_blocks(segments),
        ref_counts=ref_counts,
    )

    decisions = manager.segment_decisions(
        "agency-1",
        predicted_tool_ms=3000.0,
        gpu_pressure=0.9,
    )
    by_type = {decision.segment_type: decision.action for decision in decisions[:2]}

    assert by_type[SegmentType.L0] == SegmentAction.PROTECT
    assert by_type[SegmentType.L1] == SegmentAction.PROTECT
    assert any(
        decision.action == SegmentAction.OFFLOAD_CPU
        and decision.segment_type in {SegmentType.L2_RESUME, SegmentType.L2_HISTORY}
        for decision in decisions
    )


def test_agencybench_capacity_limited_offload_prefers_l2_over_l1():
    record = _load_agencybench_records(limit=1)[0]
    segments = build_agencybench_segments(
        record,
        active_subtask_index=3,
        dead_subtask_index=int(record["subtask_count"]),
    )
    gpu_blocks = list(range(20, 20 + len(segments)))
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=2, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=64,
            initially_allocated=gpu_blocks,
        ),
    )
    manager.register_request(
        "agency-1",
        "planner",
        gpu_blocks,
        segment_types=segment_types_for_blocks(segments),
    )

    handle = manager.call_start(
        "agency-1",
        predicted_tool_ms=3000.0,
        gpu_pressure=0.95,
    )

    assert handle is not None
    selected_types = [
        segments[logical_block_id].segment_type
        for logical_block_id in handle.logical_block_ids
    ]
    assert selected_types == [SegmentType.L2_HISTORY, SegmentType.L2_HISTORY]


def test_agencybench_l2_dead_is_released_not_reload_candidate():
    record = _load_agencybench_records(limit=1)[0]
    segments = build_agencybench_segments(
        record,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )
    gpu_blocks = list(range(30, 30 + len(segments)))
    manager = AgentKVOffloadManager(
        cpu_buffer=CPUBlockBuffer(num_blocks=8, block_size_bytes=16),
        gpu_allocator=InMemoryGPUBlockAllocator(
            num_blocks=64,
            initially_allocated=gpu_blocks,
        ),
    )
    manager.register_request(
        "agency-1",
        "planner",
        gpu_blocks,
        segment_types=segment_types_for_blocks(segments),
    )

    decisions = manager.segment_decisions("agency-1")
    dead_decisions = [
        decision
        for decision in decisions
        if decision.segment_type == SegmentType.L2_DEAD
    ]
    handle = manager.call_start("agency-1")

    assert len(dead_decisions) == 1
    assert dead_decisions[0].action == SegmentAction.RELEASE
    assert handle is not None
    assert dead_decisions[0].logical_block_id not in handle.logical_block_ids
