"""Application metadata generation for live and TTL-only policies."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

from offload.benchmarks.dag_policy.models import DAGNode, WorkflowSpec
from offload.core.estimators import NextUseEstimator, TTLEstimator, TTLEstimatorConfig
from offload.core.metadata_bridge import MetadataBridge
from offload.core.observer import DAGExecutionObserver
from offload.core.placement import PlacementPolicyEngine
from offload.core.schema import (
    CacheClass,
    PolicyIntent,
    PolicyIntentAction,
    ReuseScope,
    SegmentMeta,
    TTLState,
)
from offload.core.types import KVLocation, SegmentType
from offload.runtime.runtime_integration import build_application_kv_metadata


def _workflow_successors(workflow: WorkflowSpec) -> dict[str, tuple[str, ...]]:
    successors: dict[str, list[str]] = {node.node_id: [] for node in workflow.nodes}
    for node in workflow.nodes:
        for dep in node.deps:
            successors.setdefault(dep, []).append(node.node_id)
    return {node_id: tuple(values) for node_id, values in successors.items()}


def _segment_meta_for_prompt_blocks(
    *,
    program_id: str,
    request_id: str,
    node: DAGNode,
    prompt_token_count: int,
    block_size: int,
    segment_types: list[SegmentType],
) -> list[SegmentMeta]:
    segments: list[SegmentMeta] = []
    for logical_block_id, segment_type in enumerate(segment_types):
        token_start = logical_block_id * block_size
        token_end = min(prompt_token_count, token_start + block_size)
        segments.append(
            SegmentMeta(
                segment_id=(
                    f"{request_id}:block:{logical_block_id}:{segment_type.value}"
                ),
                program_id=program_id,
                request_id=request_id,
                node_id=_node_id_for_segment(node, segment_type),
                task_tier=segment_type,
                reuse_scope=_reuse_scope_for_segment_type(segment_type),
                cache_class=_cache_class_for_segment_type(segment_type),
                fanout=_fanout_for_live_segment(node, segment_type),
                recent_access_count=1
                if segment_type in {SegmentType.L0, SegmentType.L1}
                else 0,
                recently_active=segment_type in {SegmentType.L0, SegmentType.L1},
                content_hash=_live_segment_hash(
                    request_id=request_id,
                    logical_block_id=logical_block_id,
                    segment_type=segment_type,
                ),
                token_range=(token_start, token_end),
                logical_block_range=(logical_block_id, logical_block_id + 1),
                must_restore=segment_type in {SegmentType.L1, SegmentType.L2_RESUME},
                reclaimable=segment_type == SegmentType.L2_DEAD,
                ref_count=max(1, _fanout_for_live_segment(node, segment_type)),
            )
        )
    return segments


def _node_id_for_segment(node: DAGNode, segment_type: SegmentType) -> str:
    if segment_type == SegmentType.L0:
        return "workflow"
    if segment_type == SegmentType.L1:
        return "planner"
    return node.node_id


def _reuse_scope_for_segment_type(segment_type: SegmentType) -> ReuseScope:
    if segment_type in {SegmentType.L0, SegmentType.L1}:
        return ReuseScope.WORKFLOW_LOCAL
    return ReuseScope.BRANCH_LOCAL


def _cache_class_for_segment_type(segment_type: SegmentType) -> CacheClass:
    if segment_type == SegmentType.L2_DEAD:
        return CacheClass.RECLAIMABLE
    return CacheClass.CURRENT_WORKFLOW


def _fanout_for_live_segment(node: DAGNode, segment_type: SegmentType) -> int:
    if segment_type == SegmentType.L0:
        return 2 if node.node_type == "reviewer" else 1
    if segment_type == SegmentType.L1:
        return 1 if node.node_type == "planner" else max(1, len(node.deps))
    return 1


def _live_segment_hash(
    *,
    request_id: str,
    logical_block_id: int,
    segment_type: SegmentType,
) -> str:
    raw = f"{request_id}:{logical_block_id}:{segment_type.value}".encode()
    return hashlib.sha256(raw).hexdigest()


def build_live_application_metadata(
    *,
    phase: str,
    workflow: WorkflowSpec,
    node: DAGNode,
    request_id: str,
    prompt_token_count: int,
    segment_types: list[SegmentType],
    block_size: int,
    predicted_tool_ms: float | None,
    gpu_pressure: float | None,
    current_time_ms: float,
    prefetch_request: bool = False,
) -> dict[str, Any]:
    program_id = f"benchmark:{phase}"
    observer = DAGExecutionObserver()
    observer.workflow_start(
        program_id,
        l0_texts=[workflow.shared_text],
        successors=_workflow_successors(workflow),
        timestamp_ms=current_time_ms,
    )
    observer.node_start(node.node_id, timestamp_ms=current_time_ms)
    observer.llm_finish_with_tool_call(
        node.node_id,
        request_id=request_id,
        predicted_duration_ms=predicted_tool_ms,
        timestamp_ms=current_time_ms,
    )
    segments = _segment_meta_for_prompt_blocks(
        program_id=program_id,
        request_id=request_id,
        node=node,
        prompt_token_count=prompt_token_count,
        block_size=block_size,
        segment_types=segment_types,
    )
    TTLEstimator().start_tool_wait_ttl(
        observer.state,
        segments,
        current_time_ms=current_time_ms,
        predicted_tool_ms=predicted_tool_ms,
        gpu_pressure=gpu_pressure,
    )
    TTLEstimator().refresh_ttl_states(
        segments,
        current_time_ms=current_time_ms + max(0.0, predicted_tool_ms or 0.0),
    )
    if prefetch_request:
        for segment in segments:
            if segment.task_tier in {SegmentType.L1, SegmentType.L2_RESUME}:
                segment.location = KVLocation.CPU
                segment.prefetch_start = current_time_ms
    NextUseEstimator().estimate(
        observer.state,
        segments,
        current_time_ms=current_time_ms,
        node_eta_ms={node.node_id: predicted_tool_ms or 0.0},
    )
    intents = PlacementPolicyEngine().decide(
        observer.state,
        segments,
        current_time_ms=current_time_ms + max(0.0, predicted_tool_ms or 0.0),
        gpu_pressure=gpu_pressure,
    )
    metadata = build_application_kv_metadata(
        program_id=program_id,
        segments=segments,
        intents=intents,
        bridge=MetadataBridge(),
        extra={
            "kv_request_node_id": node.node_id,
            "kv_request_phase": phase,
            "kv_prefetch_request": prefetch_request,
            "kv_policy_scope": "full",
        },
    )
    metadata["kv_intent_action_counts"] = dict(
        sorted(Counter(intent.action.value for intent in intents).items())
    )
    return metadata


def build_phase_application_metadata(
    *,
    mode: str,
    phase: str,
    workflow: WorkflowSpec,
    node: DAGNode,
    request_id: str,
    prompt_token_count: int,
    segment_types: list[SegmentType],
    block_size: int,
    predicted_tool_ms: float | None,
    gpu_pressure: float | None,
    current_time_ms: float,
    ttl_only_duration_ms: float | None = None,
    ttl_only_refresh_at: str = "request_start",
    ttl_cost_prefill_ms_per_token: float = 0.05,
    ttl_cost_queue_wait_ms: float | None = None,
    ttl_cost_memoryfulness: float = 1.0,
    ttl_cost_pressure_factor: float = 0.0,
) -> dict[str, Any] | None:
    if mode == "none":
        return None
    if mode == "ttl_only":
        return build_ttl_only_application_metadata(
            phase=phase,
            workflow=workflow,
            node=node,
            request_id=request_id,
            prompt_token_count=prompt_token_count,
            segment_types=segment_types,
            block_size=block_size,
            predicted_tool_ms=predicted_tool_ms,
            gpu_pressure=gpu_pressure,
            current_time_ms=current_time_ms,
            ttl_only_duration_ms=ttl_only_duration_ms,
            ttl_only_refresh_at=ttl_only_refresh_at,
            ttl_cost_prefill_ms_per_token=ttl_cost_prefill_ms_per_token,
            ttl_cost_queue_wait_ms=ttl_cost_queue_wait_ms,
            ttl_cost_memoryfulness=ttl_cost_memoryfulness,
            ttl_cost_pressure_factor=ttl_cost_pressure_factor,
        )
    if mode == "full":
        return build_live_application_metadata(
            phase=phase,
            workflow=workflow,
            node=node,
            request_id=request_id,
            prompt_token_count=prompt_token_count,
            segment_types=segment_types,
            block_size=block_size,
            predicted_tool_ms=predicted_tool_ms,
            gpu_pressure=gpu_pressure,
            current_time_ms=current_time_ms,
        )
    raise ValueError(f"unsupported metadata mode: {mode}")


def build_ttl_only_application_metadata(
    *,
    phase: str,
    workflow: WorkflowSpec,
    node: DAGNode,
    request_id: str,
    prompt_token_count: int,
    segment_types: list[SegmentType],
    block_size: int,
    predicted_tool_ms: float | None,
    gpu_pressure: float | None,
    current_time_ms: float,
    ttl_only_duration_ms: float | None = None,
    ttl_only_refresh_at: str = "request_start",
    ttl_cost_prefill_ms_per_token: float = 0.05,
    ttl_cost_queue_wait_ms: float | None = None,
    ttl_cost_memoryfulness: float = 1.0,
    ttl_cost_pressure_factor: float = 0.0,
) -> dict[str, Any]:
    program_id = f"benchmark:{phase}"
    observer = DAGExecutionObserver()
    observer.workflow_start(
        program_id,
        l0_texts=[workflow.shared_text],
        successors={},
        timestamp_ms=current_time_ms,
    )
    observer.node_start(node.node_id, timestamp_ms=current_time_ms)
    observer.llm_finish_with_tool_call(
        node.node_id,
        request_id=request_id,
        predicted_duration_ms=predicted_tool_ms,
        timestamp_ms=current_time_ms,
    )
    segments = _segment_meta_for_prompt_blocks(
        program_id=program_id,
        request_id=request_id,
        node=node,
        prompt_token_count=prompt_token_count,
        block_size=block_size,
        segment_types=segment_types,
    )
    if ttl_only_duration_ms is not None:
        ttl_config = TTLEstimatorConfig(default_ttl_ms=ttl_only_duration_ms)
        ttl_model = "fixed"
    else:
        mean_tool_ms = max(1.0, predicted_tool_ms or 1000.0)
        queue_wait_ms = (
            ttl_cost_queue_wait_ms
            if ttl_cost_queue_wait_ms is not None
            else mean_tool_ms * 2.0
        )
        ttl_config = TTLEstimatorConfig(
            default_ttl_ms=mean_tool_ms,
            max_ttl_ms=mean_tool_ms * 4.0,
            pressure_cost_factor=ttl_cost_pressure_factor,
            cost_model_enabled=True,
            cold_start_mean_tool_ms=mean_tool_ms,
            prefill_reload_ms_per_token=ttl_cost_prefill_ms_per_token,
            queue_wait_ms=queue_wait_ms,
            memoryfulness=ttl_cost_memoryfulness,
            average_memory_blocks=1.0,
        )
        ttl_model = "cost_benefit"
    ttl_estimator = TTLEstimator(ttl_config)
    ttl_estimator.start_tool_wait_ttl(
        observer.state,
        segments,
        current_time_ms=current_time_ms,
        predicted_tool_ms=predicted_tool_ms
        if ttl_only_duration_ms is None and ttl_only_refresh_at == "after_tool_wait"
        else None,
        gpu_pressure=gpu_pressure,
    )
    refresh_time_ms = current_time_ms
    if ttl_only_refresh_at == "after_tool_wait":
        refresh_time_ms = current_time_ms + max(0.0, predicted_tool_ms or 0.0)
    ttl_estimator.refresh_ttl_states(
        segments,
        current_time_ms=refresh_time_ms,
    )
    intents = []
    for segment in segments:
        intent = _ttl_only_intent(segment, gpu_pressure=gpu_pressure)
        if intent is not None:
            intents.append(intent)
    metadata = build_application_kv_metadata(
        program_id=program_id,
        segments=segments,
        intents=intents,
        bridge=MetadataBridge(),
        extra={
            "kv_request_node_id": node.node_id,
            "kv_request_phase": phase,
            "kv_policy_scope": "ttl_only",
            "ttl_model": ttl_model,
            "ttl_only_refresh_at": ttl_only_refresh_at,
            "ttl_only_duration_ms": ttl_only_duration_ms,
            "ttl_cost_prefill_ms_per_token": ttl_cost_prefill_ms_per_token,
            "ttl_cost_queue_wait_ms": ttl_cost_queue_wait_ms,
            "ttl_cost_memoryfulness": ttl_cost_memoryfulness,
            "ttl_cost_pressure_factor": ttl_cost_pressure_factor,
        },
    )
    metadata["kv_intent_action_counts"] = dict(
        sorted(Counter(intent.action.value for intent in intents).items())
    )
    return metadata


def _ttl_only_intent(
    segment: SegmentMeta,
    *,
    gpu_pressure: float | None,
) -> PolicyIntent | None:
    if segment.task_tier == SegmentType.L2_DEAD:
        return None
    if segment.task_tier == SegmentType.L0:
        action = PolicyIntentAction.KEEP_GPU_PROTECTED
        priority = 0
        reason = "TTL-only root prefix protected"
    elif segment.ttl_state == TTLState.TTL_PROTECTED:
        action = PolicyIntentAction.KEEP_GPU_PROTECTED
        priority = 40
        reason = "TTL-only window active"
    elif segment.ttl_state == TTLState.OFFLOAD_ELIGIBLE:
        if gpu_pressure is not None and gpu_pressure >= 0.85:
            action = PolicyIntentAction.OFFLOAD_REQUEST
            priority = 60
            reason = "TTL-only expired under GPU pressure"
        else:
            action = PolicyIntentAction.OFFLOAD_ELIGIBLE
            priority = 70
            reason = "TTL-only expired"
    else:
        action = PolicyIntentAction.KEEP_GPU_PROTECTED
        priority = 90
        reason = "TTL-only default keep"
    return PolicyIntent(
        action=action,
        program_id=segment.program_id,
        request_id=segment.request_id,
        segment_id=segment.segment_id,
        logical_block_ids=segment.logical_block_ids,
        task_tier=segment.task_tier,
        priority=priority,
        reason=reason,
        ttl_epoch=segment.ttl_epoch,
        metadata={
            "node_id": segment.node_id,
            "ttl_state": segment.ttl_state.value,
            "scope": "ttl_only",
        },
    )
