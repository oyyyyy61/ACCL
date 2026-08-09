import json
import os
from pathlib import Path

import pytest

from offload import (
    CacheClass,
    DAGExecutionObserver,
    PromptSegmentAnnotator,
    SegmentType,
    TTLState,
    WorkflowPhase,
    agencybench_program_id,
    load_tokenizer,
    stable_content_hash,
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


def test_dag_execution_observer_tracks_workflow_node_and_tool_events():
    observer = DAGExecutionObserver()

    state = observer.workflow_start(
        "program-1",
        l0_texts=["shared workflow prefix"],
        successors={"planner": ["agent_1", "agent_2"]},
        timestamp_ms=0.0,
    )
    assert state.workflow_phase == WorkflowPhase.ACTIVE
    assert state.successors["planner"] == ("agent_1", "agent_2")
    assert state.current_l0_hashes == {
        stable_content_hash("shared workflow prefix")
    }

    observer.node_start("planner", timestamp_ms=10.0)
    assert observer.state.active_node_id == "planner"
    assert observer.state.branch_state["planner"] == "active"

    observer.llm_finish_with_tool_call(
        "planner",
        request_id="req-planner",
        tool_name="search",
        predicted_duration_ms=120.0,
        timestamp_ms=20.0,
    )
    assert observer.state.workflow_phase == WorkflowPhase.TOOL_WAITING
    assert observer.state.branch_state["planner"] == "tool_waiting"
    assert observer.state.tool_records[-1].request_id == "req-planner"

    observer.tool_finish("planner", request_id="req-planner", timestamp_ms=55.0)
    assert observer.state.workflow_phase == WorkflowPhase.ACTIVE
    assert observer.state.tool_records[-1].actual_duration_ms == 35.0

    observer.node_finish("planner", timestamp_ms=60.0)
    observer.branch_inactive("agent_2", reason="dag_dead", timestamp_ms=70.0)
    observer.workflow_done(timestamp_ms=100.0)

    assert observer.state.workflow_phase == WorkflowPhase.DONE
    assert "planner" in observer.state.finished_nodes
    assert observer.state.branch_state["agent_2"] == "dag_dead"
    assert [event.event_type for event in observer.events] == [
        "workflow_start",
        "node_start",
        "llm_finish_with_tool_call",
        "tool_finish",
        "node_finish",
        "branch_inactive",
        "workflow_done",
    ]


def test_prompt_segment_annotator_uses_program_state_ttl_epoch():
    record = _agency_record(min_subtasks=5)
    program_id = agencybench_program_id(record)
    observer = DAGExecutionObserver()
    state = observer.workflow_start(program_id)
    l1_segment_id = f"{program_id}:l1_task_context"
    observer.bump_ttl_epoch_for_segments([l1_segment_id])

    annotation = PromptSegmentAnnotator(_tokenizer(), block_size=16).annotate_agencybench_record(
        record,
        program_state=state,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )

    assert annotation.program_state is state
    assert annotation.token_mapping.block_spans
    assert len(annotation.segments) == int(record["subtask_count"]) + 2

    by_tier = {}
    for segment in annotation.segments:
        by_tier.setdefault(segment.task_tier, []).append(segment)
        assert segment.token_range is not None
        assert segment.logical_block_range is not None
        assert segment.logical_block_ids

    l0 = by_tier[SegmentType.L0][0]
    l1 = by_tier[SegmentType.L1][0]
    dead = by_tier[SegmentType.L2_DEAD][0]

    assert l0.content_hash in state.current_l0_hashes
    assert l1.ttl_epoch == 1
    assert dead.cache_class == CacheClass.RECLAIMABLE
    assert dead.ttl_state == TTLState.TTL_INVALID
    assert dead.reclaimable
