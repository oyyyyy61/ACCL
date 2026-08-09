import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from offload import (
    CacheClass,
    ReuseScope,
    SegmentType,
    TTLState,
    WorkflowPhase,
    build_agencybench_schema,
    load_tokenizer,
    program_state_from_langgraph_state,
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


@dataclass(frozen=True)
class FakeNode:
    node_id: str


@dataclass(frozen=True)
class FakeWorkflow:
    shared_text: str
    nodes: list[FakeNode]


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


def test_agencybench_schema_adapter_builds_program_state_from_real_record():
    record = _agency_record(min_subtasks=5)
    result = build_agencybench_schema(
        record,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )

    assert result.program_state.program_id.endswith(str(record["scenario_id"]))
    assert result.program_state.workflow_phase == WorkflowPhase.ACTIVE
    assert result.program_state.active_node_id == "agent_2"
    assert "planner" in result.program_state.finished_nodes
    assert result.program_state.branch_state["agent_1"] == "finished"
    assert result.program_state.branch_state["agent_2"] == "active"
    assert result.program_state.branch_state[
        f"agent_{record['subtask_count']}"
    ] == "dag_dead"
    assert len(result.program_state.current_l0_hashes) == 1


def test_agencybench_schema_adapter_builds_segment_meta_with_token_blocks():
    record = _agency_record(min_subtasks=5)
    result = build_agencybench_schema(
        record,
        tokenizer=_tokenizer(),
        block_size=16,
        active_subtask_index=2,
        dead_subtask_index=int(record["subtask_count"]),
    )

    assert result.token_mapping is not None
    assert result.token_mapping.block_spans
    assert len(result.segments) == int(record["subtask_count"]) + 2

    by_tier = {}
    for segment in result.segments:
        by_tier.setdefault(segment.task_tier, []).append(segment)
        assert segment.program_id == result.program_state.program_id
        assert segment.request_id.startswith("agencybench-request:")
        assert segment.content_hash
        assert segment.token_range is not None
        assert segment.logical_block_range is not None
        assert segment.logical_block_ids

    l0 = by_tier[SegmentType.L0][0]
    l1 = by_tier[SegmentType.L1][0]
    dead = by_tier[SegmentType.L2_DEAD][0]

    assert l0.node_id == "workflow"
    assert l0.reuse_scope == ReuseScope.WORKFLOW_LOCAL
    assert l0.fanout > 1
    assert l1.node_id == "planner"
    assert l1.must_restore
    assert dead.cache_class == CacheClass.RECLAIMABLE
    assert dead.ttl_state == TTLState.TTL_INVALID
    assert dead.reclaimable
    assert dead.node_id == f"agent_{record['subtask_count']}"


def test_langgraph_state_adapter_uses_existing_state_shape():
    workflow = FakeWorkflow(
        shared_text="shared workflow prefix",
        nodes=[
            FakeNode("planner"),
            FakeNode("agent_1"),
            FakeNode("agent_2"),
            FakeNode("reviewer"),
        ],
    )
    state = {
        "outputs_by_node": {
            "planner": "plan",
            "agent_1": "branch result",
        },
        "prefetched_node_ids": {"agent_2"},
    }

    program_state = program_state_from_langgraph_state(
        workflow=workflow,
        langgraph_state=state,
        program_id="program-langgraph",
        active_node_id="agent_2",
    )

    assert program_state.workflow_phase == WorkflowPhase.ACTIVE
    assert program_state.finished_nodes == {"planner", "agent_1"}
    assert program_state.branch_state["planner"] == "finished"
    assert program_state.branch_state["agent_1"] == "finished"
    assert program_state.branch_state["agent_2"] == "active"
    assert program_state.branch_state["reviewer"] == "pending"
    assert program_state.current_l0_hashes == {
        stable_content_hash("shared workflow prefix")
    }
