"""LangGraph state and prefetch audit transitions."""

from __future__ import annotations

import json
from offload.benchmarks.dag_policy.models import (
    DAGNode,
    PreloadMetric,
    RequestMetric,
)
from offload.benchmarks.dag_policy.sidecar import SidecarRunner
from pathlib import Path
from typing import Any
from offload.benchmarks.langgraph.models import LangGraphState


def initial_langgraph_state() -> LangGraphState:
    return {
        "outputs_by_node": {},
        "tool_results": {},
        "branch_tasks": {},
        "metrics": [],
        "prefetch_metrics": [],
        "sidecar_events": [],
        "overlap_events": [],
        "prefetch_audit_events": [],
        "dag_trace": [],
        "prefetched_node_ids": set(),
        "prefetch_shared_residency": "unknown",
    }


def append_llm_result(
    *,
    state: LangGraphState,
    node: DAGNode,
    metric: RequestMetric,
    generated_text: str,
    sidecar: SidecarRunner | None,
    workflow: Any,
    preload_metric: PreloadMetric,
    prefetch_metric: RequestMetric | None = None,
    overlap_event: dict[str, Any] | None = None,
    prefetch_audit_event: dict[str, Any] | None = None,
    prefetched_node_id: str | None = None,
) -> LangGraphState:
    sidecar_event = (
        sidecar.process_node(
            phase=metric.phase,
            node=node,
            prompt_tokens=metric.prompt_tokens,
            workflow=workflow,
            preload_metric=preload_metric,
        )
        if sidecar is not None
        else None
    )
    return append_state(
        state,
        output={node.node_id: generated_text},
        metric=metric,
        sidecar_event=sidecar_event,
        prefetch_metric=prefetch_metric,
        overlap_event=overlap_event,
        prefetch_audit_event=prefetch_audit_event,
        prefetched_node_id=prefetched_node_id,
    )


def append_state(
    state: LangGraphState,
    *,
    output: dict[str, str] | None = None,
    tool_result: dict[str, Any] | None = None,
    branch_tasks: dict[str, str] | None = None,
    metric: RequestMetric | None = None,
    sidecar_event: Any | None = None,
    prefetch_metric: RequestMetric | None = None,
    overlap_event: dict[str, Any] | None = None,
    prefetch_audit_event: dict[str, Any] | None = None,
    prefetched_node_id: str | None = None,
) -> LangGraphState:
    next_state: LangGraphState = dict(state)
    if output:
        outputs = dict(next_state.get("outputs_by_node", {}))
        outputs.update(output)
        next_state["outputs_by_node"] = outputs
    if tool_result:
        tools = dict(next_state.get("tool_results", {}))
        tools.update(tool_result)
        next_state["tool_results"] = tools
    if branch_tasks:
        tasks = dict(next_state.get("branch_tasks", {}))
        tasks.update(branch_tasks)
        next_state["branch_tasks"] = tasks
    if metric is not None:
        metrics = list(next_state.get("metrics", []))
        metrics.append(metric)
        next_state["metrics"] = metrics
    if sidecar_event is not None:
        sidecar_events = list(next_state.get("sidecar_events", []))
        sidecar_events.append(sidecar_event)
        next_state["sidecar_events"] = sidecar_events
    if prefetch_metric is not None:
        prefetch_metrics = list(next_state.get("prefetch_metrics", []))
        prefetch_metrics.append(prefetch_metric)
        next_state["prefetch_metrics"] = prefetch_metrics
    if overlap_event is not None:
        overlap_events = list(next_state.get("overlap_events", []))
        overlap_events.append(overlap_event)
        next_state["overlap_events"] = overlap_events
    if prefetch_audit_event is not None:
        audit_events = list(next_state.get("prefetch_audit_events", []))
        audit_events.append(prefetch_audit_event)
        next_state["prefetch_audit_events"] = audit_events
    if prefetched_node_id is not None:
        prefetched = set(next_state.get("prefetched_node_ids", set()))
        prefetched.add(prefetched_node_id)
        next_state["prefetched_node_ids"] = prefetched
    return next_state


def next_prefetch_target(
    *,
    current: LangGraphState,
    nodes: list[DAGNode],
    current_node: DAGNode,
    background_prefetch: bool,
    skip_reviewer: bool = False,
    target_priority: str = "next",
) -> DAGNode | None:
    if not background_prefetch or current_node.node_type != "branch":
        return None
    prefetched = current.get("prefetched_node_ids", set())
    node_ids = [node.node_id for node in nodes]
    current_index = node_ids.index(current_node.node_id)
    candidates = [
        candidate
        for candidate in nodes[current_index + 1 :]
        if candidate.deps
        and candidate.node_id not in prefetched
        and candidate.node_type in {"branch", "reviewer"}
        and not (skip_reviewer and candidate.node_type == "reviewer")
    ]
    if not candidates:
        return None
    if target_priority == "late_branch":
        late_branches = [
            candidate for candidate in candidates if candidate.node_type == "branch"
        ]
        return late_branches[-1] if late_branches else candidates[-1]
    if target_priority == "reviewer_first":
        reviewers = [
            candidate for candidate in candidates if candidate.node_type == "reviewer"
        ]
        if reviewers:
            return reviewers[0]
        late_branches = [
            candidate for candidate in candidates if candidate.node_type == "branch"
        ]
        return late_branches[-1] if late_branches else candidates[0]
    return candidates[0]


def native_store_completed_so_far(trace_file: Path) -> int:
    if not trace_file.exists():
        return 0
    completed = 0
    with trace_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "store_complete":
                completed += int(row.get("native_store_completed_keys", 0) or 0)
    return completed


def prefetch_audit_event(
    *,
    target_node: DAGNode,
    reason: str,
    outcome: str | None = None,
    trace_id: str | None = None,
    residency: str | None = None,
    admission: dict[str, Any] | None = None,
    source: str,
) -> dict[str, Any]:
    return {
        "event": "native_prefetch_audit",
        "target_node_id": target_node.node_id,
        "target_node_type": target_node.node_type,
        "reason": reason,
        "outcome": outcome,
        "trace_id": trace_id,
        "residency": residency,
        "admission": admission or {},
        "source": source,
    }


def prefetch_residency_rejection(
    *,
    state: LangGraphState,
    trace_file: Path,
    target_node: DAGNode,
    source: str,
    workflow: Any | None = None,
    prefetch_prompt_tokens: int | None = None,
) -> dict[str, Any] | None:
    residency = state.get("prefetch_shared_residency", "unknown")
    shared_only_prompt = True
    if workflow is not None and prefetch_prompt_tokens is not None:
        shared_only_prompt = prefetch_prompt_tokens <= int(
            getattr(workflow, "shared_token_count", 0) or 0
        )
    if residency == "gpu" and shared_only_prompt:
        return prefetch_audit_event(
            target_node=target_node,
            reason="already_gpu",
            outcome="already_gpu",
            residency="already_gpu",
            source=source,
        )
    if native_store_completed_so_far(trace_file) <= 0:
        return prefetch_audit_event(
            target_node=target_node,
            reason="not_stored",
            outcome="not_stored",
            residency="not_stored",
            source=source,
        )
    return None


def prefetch_budget_rejection_reason(
    *,
    prefetch_params: dict[str, Any],
    overlap_gap_ms: float | None,
) -> str:
    admission = prefetch_params.get("native_prefetch_admission")
    if not isinstance(admission, dict):
        return "no_budget"
    if int(admission.get("candidate_blocks", 0) or 0) <= 0:
        return "not_stored"
    if overlap_gap_ms is not None and overlap_gap_ms <= 0.0:
        return "no_gap"
    if float(admission.get("net_benefit_ms", 0.0) or 0.0) <= 0.0:
        return "negative_benefit"
    return "no_budget"


def update_prefetch_residency_hint(
    state: LangGraphState,
    prefetch_metric: RequestMetric,
) -> LangGraphState:
    if (
        prefetch_metric.scheduler_prefetch_completed
        or prefetch_metric.cached_tokens > 0
    ):
        next_state = dict(state)
        next_state["prefetch_shared_residency"] = "gpu"
        return next_state
    if prefetch_metric.scheduler_prefetch_reason == "no external KV hit":
        next_state = dict(state)
        next_state["prefetch_shared_residency"] = "not_stored"
        return next_state
    return state
