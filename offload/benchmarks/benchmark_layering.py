"""Build L0/L1/L2 KV segment labels from benchmark records."""

from dataclasses import dataclass

from offload.core.types import SegmentType


AGENCYBENCH_L0_PREFIX = (
    "Agentrix multi-agent workflow shared prefix.\n"
    "All agents follow the same planning, execution, validation, and reporting "
    "protocol. Preserve global task rules, tool contracts, and grading criteria."
)


@dataclass(frozen=True)
class BenchmarkSegment:
    name: str
    text: str
    segment_type: SegmentType


def build_agencybench_segments(
    record: dict[str, object],
    *,
    active_subtask_index: int = 2,
    dead_subtask_index: int | None = None,
    mark_dead_subtask: bool = True,
) -> list[BenchmarkSegment]:
    """Map one AgencyBench record into semantic KV cache segments.

    L0 is the global shared workflow prefix. L1 is task/scenario context shared
    by task agents. L2 is per-subtask dynamic context.
    """

    subtask_count = int(record.get("subtask_count", 0) or 0)
    if subtask_count <= 0:
        raise ValueError("AgencyBench record has no subtasks")
    if active_subtask_index < 1 or active_subtask_index > subtask_count:
        raise ValueError("active_subtask_index is out of range")
    if dead_subtask_index is None and mark_dead_subtask:
        dead_subtask_index = subtask_count
    if (
        dead_subtask_index is not None
        and (dead_subtask_index < 1 or dead_subtask_index > subtask_count)
    ):
        raise ValueError("dead_subtask_index is out of range")

    segments = [
        BenchmarkSegment(
            name="l0_global_workflow",
            text=AGENCYBENCH_L0_PREFIX,
            segment_type=SegmentType.L0,
        ),
        BenchmarkSegment(
            name="l1_task_context",
            text=(
                f"category={record.get('category', '')}\n"
                f"scenario={record.get('scenario', '')}\n"
                f"scenario_id={record.get('scenario_id', '')}\n"
                "Shared by planner, executor, reviewer, and validator agents."
            ),
            segment_type=SegmentType.L1,
        ),
    ]

    for index in range(1, subtask_count + 1):
        text = str(record.get(f"subtask{index}", "") or "")
        if not text:
            continue
        if mark_dead_subtask and index == dead_subtask_index:
            segment_type = SegmentType.L2_DEAD
        elif index < active_subtask_index:
            segment_type = SegmentType.L2_HISTORY
        else:
            segment_type = SegmentType.L2_RESUME
        segments.append(
            BenchmarkSegment(
                name=f"l2_subtask_{index}",
                text=text,
                segment_type=segment_type,
            )
        )
    return segments


def segment_types_for_blocks(segments: list[BenchmarkSegment]) -> list[SegmentType]:
    return [segment.segment_type for segment in segments]


def audit_agencybench_dag_input_fidelity(
    record: dict[str, object],
    *,
    shared_text: str,
    branch_texts: list[str] | tuple[str, ...],
) -> dict[str, object]:
    """Check whether a DAG-shaped input still covers the source task.

    The audit is intentionally textual because Agentrix task records do not
    expose one uniform accuracy label across all datasets. It catches the
    adapter failure mode that would most directly change accuracy: dropping
    task-bearing fields or subtasks before generation.
    """

    required_fields = {
        key: str(record.get(key, "") or "").strip()
        for key in ("category", "scenario", "scenario_id")
    }
    required_fields = {
        key: value for key, value in required_fields.items() if value
    }
    subtask_count = int(record.get("subtask_count", 0) or 0)
    source_subtasks = {
        index: str(record.get(f"subtask{index}", "") or "").strip()
        for index in range(1, subtask_count + 1)
    }
    source_subtasks = {
        index: value for index, value in source_subtasks.items() if value
    }

    missing_shared_fields = [
        key for key, value in required_fields.items() if value not in shared_text
    ]
    included_subtask_indices = [
        index
        for index, value in source_subtasks.items()
        if any(value in branch_text for branch_text in branch_texts)
    ]
    missing_subtask_indices = [
        index for index in source_subtasks if index not in included_subtask_indices
    ]
    source_chars = sum(len(value) for value in required_fields.values()) + sum(
        len(value) for value in source_subtasks.values()
    )
    included_chars = sum(
        len(value)
        for key, value in required_fields.items()
        if key not in missing_shared_fields
    ) + sum(len(source_subtasks[index]) for index in included_subtask_indices)
    coverage_ratio = included_chars / source_chars if source_chars else 1.0
    valid = not missing_shared_fields and not missing_subtask_indices
    return {
        "valid_dag_input_fidelity": valid,
        "acc_drop_risk": "low" if valid else "high",
        "source_subtask_count": subtask_count,
        "source_nonempty_subtask_count": len(source_subtasks),
        "included_subtask_indices": included_subtask_indices,
        "missing_subtask_indices": missing_subtask_indices,
        "missing_subtask_count": len(missing_subtask_indices),
        "missing_shared_fields": missing_shared_fields,
        "source_task_chars": source_chars,
        "included_task_chars": included_chars,
        "content_coverage_ratio": round(coverage_ratio, 4),
    }
