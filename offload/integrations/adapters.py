"""Adapters that feed benchmark and LangGraph state into the fusion schema."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from offload.benchmarks.benchmark_layering import (
    AGENCYBENCH_L0_PREFIX,
    BenchmarkSegment,
    build_agencybench_segments,
)
from offload.core.schema import (
    CacheClass,
    ProgramState,
    ReuseScope,
    SegmentMeta,
    TTLState,
    WorkflowPhase,
)
from offload.integrations.token_mapping import TokenBlockMapping, map_segments_to_token_blocks
from offload.core.types import KVLocation, SegmentType


@dataclass(frozen=True)
class SchemaAdapterResult:
    program_state: ProgramState
    segments: list[SegmentMeta]
    token_mapping: TokenBlockMapping | None = None


def stable_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def agencybench_program_id(record: dict[str, Any]) -> str:
    scenario_id = str(record.get("scenario_id") or "").strip()
    if scenario_id:
        return f"agencybench:{scenario_id}"
    payload = "|".join(
        str(record.get(key) or "")
        for key in ("category", "scenario", "source_path", "version")
    )
    return f"agencybench:{stable_content_hash(payload)[:16]}"


def program_state_from_agencybench_record(
    record: dict[str, Any],
    *,
    active_subtask_index: int = 2,
    dead_subtask_index: int | None = None,
    workflow_phase: WorkflowPhase = WorkflowPhase.ACTIVE,
    program_id: str | None = None,
) -> ProgramState:
    subtask_count = int(record.get("subtask_count", 0) or 0)
    if subtask_count <= 0:
        raise ValueError("AgencyBench record has no subtasks")
    if active_subtask_index < 1 or active_subtask_index > subtask_count:
        raise ValueError("active_subtask_index is out of range")
    if dead_subtask_index is None:
        dead_subtask_index = subtask_count
    if dead_subtask_index < 1 or dead_subtask_index > subtask_count:
        raise ValueError("dead_subtask_index is out of range")

    branch_state: dict[str, str] = {}
    finished_nodes = {"planner"}
    for index in range(1, subtask_count + 1):
        node_id = f"agent_{index}"
        if index == dead_subtask_index:
            branch_state[node_id] = "dag_dead"
            continue
        if index < active_subtask_index:
            branch_state[node_id] = "finished"
            finished_nodes.add(node_id)
        elif index == active_subtask_index:
            branch_state[node_id] = "active"
        else:
            branch_state[node_id] = "pending"
    branch_state["reviewer"] = "pending"

    return ProgramState(
        program_id=program_id or agencybench_program_id(record),
        workflow_phase=workflow_phase,
        active_node_id=f"agent_{active_subtask_index}",
        finished_nodes=finished_nodes,
        branch_state=branch_state,
        current_l0_hashes={stable_content_hash(AGENCYBENCH_L0_PREFIX)},
    )


def program_state_from_langgraph_state(
    *,
    workflow: Any,
    langgraph_state: dict[str, Any],
    program_id: str,
    active_node_id: str | None = None,
    workflow_phase: WorkflowPhase | None = None,
) -> ProgramState:
    nodes = list(getattr(workflow, "nodes", []) or [])
    outputs_by_node = dict(langgraph_state.get("outputs_by_node", {}) or {})
    prefetched = set(langgraph_state.get("prefetched_node_ids", set()) or set())
    finished_nodes = set(outputs_by_node)
    if workflow_phase is None:
        workflow_phase = WorkflowPhase.DONE if _all_nodes_finished(nodes, finished_nodes) else WorkflowPhase.ACTIVE

    branch_state: dict[str, str] = {}
    for node in nodes:
        node_id = str(getattr(node, "node_id"))
        if active_node_id == node_id:
            branch_state[node_id] = "active"
        elif node_id in finished_nodes:
            branch_state[node_id] = "finished"
        elif node_id in prefetched:
            branch_state[node_id] = "prefetched"
        else:
            branch_state[node_id] = "pending"

    shared_text = str(getattr(workflow, "shared_text", "") or "")
    current_l0_hashes = {stable_content_hash(shared_text)} if shared_text else set()
    return ProgramState(
        program_id=program_id,
        workflow_phase=workflow_phase,
        active_node_id=active_node_id,
        finished_nodes=finished_nodes,
        branch_state=branch_state,
        current_l0_hashes=current_l0_hashes,
    )


def segment_meta_from_agencybench_record(
    record: dict[str, Any],
    *,
    tokenizer: Any | None = None,
    block_size: int = 16,
    active_subtask_index: int = 2,
    dead_subtask_index: int | None = None,
    program_id: str | None = None,
    request_id: str | None = None,
) -> tuple[list[SegmentMeta], TokenBlockMapping | None]:
    if dead_subtask_index is None:
        dead_subtask_index = int(record.get("subtask_count", 0) or 0)
    segments = build_agencybench_segments(
        record,
        active_subtask_index=active_subtask_index,
        dead_subtask_index=dead_subtask_index,
    )
    mapping = (
        map_segments_to_token_blocks(segments, tokenizer, block_size)
        if tokenizer is not None
        else None
    )
    return (
        segment_meta_from_segments(
            segments,
            program_id=program_id or agencybench_program_id(record),
            request_id=request_id or _agencybench_request_id(record),
            token_mapping=mapping,
            active_subtask_index=active_subtask_index,
            dead_subtask_index=dead_subtask_index,
            subtask_count=int(record.get("subtask_count", 0) or 0),
        ),
        mapping,
    )


def build_agencybench_schema(
    record: dict[str, Any],
    *,
    tokenizer: Any | None = None,
    block_size: int = 16,
    active_subtask_index: int = 2,
    dead_subtask_index: int | None = None,
    workflow_phase: WorkflowPhase = WorkflowPhase.ACTIVE,
) -> SchemaAdapterResult:
    program_id = agencybench_program_id(record)
    if dead_subtask_index is None:
        dead_subtask_index = int(record.get("subtask_count", 0) or 0)
    program_state = program_state_from_agencybench_record(
        record,
        active_subtask_index=active_subtask_index,
        dead_subtask_index=dead_subtask_index,
        workflow_phase=workflow_phase,
        program_id=program_id,
    )
    segments, mapping = segment_meta_from_agencybench_record(
        record,
        tokenizer=tokenizer,
        block_size=block_size,
        active_subtask_index=active_subtask_index,
        dead_subtask_index=dead_subtask_index,
        program_id=program_id,
    )
    return SchemaAdapterResult(
        program_state=program_state,
        segments=segments,
        token_mapping=mapping,
    )


def segment_meta_from_segments(
    segments: list[BenchmarkSegment],
    *,
    program_id: str,
    request_id: str,
    token_mapping: TokenBlockMapping | None = None,
    active_subtask_index: int = 2,
    dead_subtask_index: int | None = None,
    subtask_count: int | None = None,
) -> list[SegmentMeta]:
    token_spans_by_name = {}
    block_ranges_by_name = {}
    if token_mapping is not None:
        token_spans_by_name = {
            span.name: (span.start_token, span.end_token)
            for span in token_mapping.segment_spans
        }
        block_ranges_by_name = _block_ranges_by_segment_name(token_mapping)

    metas = []
    for index, segment in enumerate(segments):
        segment_index = _segment_index(segment.name)
        metas.append(
            SegmentMeta(
                segment_id=f"{program_id}:{segment.name}",
                program_id=program_id,
                request_id=request_id,
                node_id=_node_id_for_segment(segment.name),
                task_tier=segment.segment_type,
                workflow_active=True,
                reuse_scope=_reuse_scope_for_segment(segment.segment_type),
                cache_class=_cache_class_for_segment(segment.segment_type),
                fanout=_fanout_for_segment(
                    segment.segment_type,
                    subtask_count=subtask_count or len(segments),
                ),
                recent_access_count=1 if _recently_active_segment(segment, active_subtask_index) else 0,
                recently_active=_recently_active_segment(segment, active_subtask_index),
                content_hash=stable_content_hash(segment.text),
                token_range=token_spans_by_name.get(segment.name),
                logical_block_range=block_ranges_by_name.get(segment.name)
                or ((index, index + 1) if token_mapping is None else None),
                ttl_epoch=0,
                ttl_state=_ttl_state_for_segment(segment.segment_type),
                next_use_uncertain=segment.segment_type
                in {SegmentType.L1, SegmentType.L2_RESUME, SegmentType.L2_HISTORY},
                must_restore=segment.segment_type in {SegmentType.L1, SegmentType.L2_RESUME},
                location=KVLocation.GPU,
                reclaimable=segment.segment_type == SegmentType.L2_DEAD,
                ref_count=_fanout_for_segment(
                    segment.segment_type,
                    subtask_count=subtask_count or len(segments),
                ),
            )
        )
        if dead_subtask_index is not None and segment_index == dead_subtask_index:
            metas[-1].cache_class = CacheClass.RECLAIMABLE
    return metas


def _all_nodes_finished(nodes: list[Any], finished_nodes: set[str]) -> bool:
    return bool(nodes) and all(str(getattr(node, "node_id")) in finished_nodes for node in nodes)


def _agencybench_request_id(record: dict[str, Any]) -> str:
    scenario_id = str(record.get("scenario_id") or "").strip()
    return f"agencybench-request:{scenario_id or stable_content_hash(str(record))[:16]}"


def _block_ranges_by_segment_name(
    token_mapping: TokenBlockMapping,
) -> dict[str, tuple[int, int]]:
    block_ids: dict[str, list[int]] = {}
    for block in token_mapping.block_spans:
        for segment_name in block.covered_tokens_by_segment:
            block_ids.setdefault(segment_name, []).append(block.logical_block_id)
    return {
        name: (min(ids), max(ids) + 1)
        for name, ids in block_ids.items()
        if ids
    }


def _node_id_for_segment(segment_name: str) -> str:
    if segment_name.startswith("l0_"):
        return "workflow"
    if segment_name.startswith("l1_"):
        return "planner"
    index = _segment_index(segment_name)
    if index is not None:
        return f"agent_{index}"
    return segment_name


def _segment_index(segment_name: str) -> int | None:
    if not segment_name.startswith("l2_subtask_"):
        return None
    try:
        return int(segment_name.rsplit("_", 1)[1])
    except ValueError:
        return None


def _reuse_scope_for_segment(segment_type: SegmentType) -> ReuseScope:
    if segment_type in {SegmentType.L0, SegmentType.L1}:
        return ReuseScope.WORKFLOW_LOCAL
    return ReuseScope.BRANCH_LOCAL


def _cache_class_for_segment(segment_type: SegmentType) -> CacheClass:
    if segment_type == SegmentType.L2_DEAD:
        return CacheClass.RECLAIMABLE
    return CacheClass.CURRENT_WORKFLOW


def _fanout_for_segment(segment_type: SegmentType, *, subtask_count: int) -> int:
    if segment_type == SegmentType.L0:
        return max(1, subtask_count + 2)
    if segment_type == SegmentType.L1:
        return max(1, subtask_count)
    return 1


def _recently_active_segment(
    segment: BenchmarkSegment,
    active_subtask_index: int,
) -> bool:
    if segment.segment_type in {SegmentType.L0, SegmentType.L1}:
        return True
    segment_index = _segment_index(segment.name)
    return segment_index == active_subtask_index


def _ttl_state_for_segment(segment_type: SegmentType) -> TTLState:
    if segment_type == SegmentType.L2_DEAD:
        return TTLState.TTL_INVALID
    return TTLState.TTL_PROTECTED
