"""LangGraph phase, case, and aggregate guardrails."""

from __future__ import annotations

import argparse
from collections import Counter
from offload.benchmarks.dag_policy.models import RequestMetric
from typing import Any
from offload.benchmarks.langgraph.tools import planner_gap_trace_source


def build_phase_guardrail_audit(
    *,
    phase: str,
    workflow: Any,
    metrics: list[RequestMetric],
    prefetch_metrics: list[RequestMetric],
    overlap_events: list[dict[str, Any]],
    prefetch_audit_events: list[dict[str, Any]] | None,
    native_trace_rows: list[dict[str, Any]],
    dag_trace: list[dict[str, Any]],
    args: argparse.Namespace,
    background_prefetch: bool,
) -> dict[str, Any]:
    failures: list[str] = []
    branch_count = sum(1 for node in workflow.nodes if node.node_type == "branch")
    expected_graph_nodes = ["planner", args.planner_gap_source] + [
        f"branch_{index}" for index in range(1, branch_count + 1)
    ] + ["reviewer"]
    graph_counts = Counter(row.get("graph_node") for row in dag_trace)
    missing_graph_nodes = [
        node for node in expected_graph_nodes if graph_counts.get(node, 0) != 1
    ]
    if missing_graph_nodes:
        failures.append("langgraph_trace_node_count_mismatch")

    outcome_counts = Counter(
        (event.get("prefetch_guardrail") or {}).get("outcome")
        for event in overlap_events
    )
    gap_counts = Counter(event.get("gap_source") for event in overlap_events)
    completed_gap_counts = Counter(
        event.get("gap_source") for event in overlap_events if event.get("prefetch_completed")
    )
    prefetch_audit_events = prefetch_audit_events or []
    audited_reject_count = sum(
        1
        for event in prefetch_audit_events
        if event.get("outcome") == "rejected" or event.get("reason")
    )
    guardrail_failures = [
        {
            "node_id": event.get("node_id"),
            "trace_id": event.get("prefetch_trace_id"),
            "failures": (event.get("prefetch_guardrail") or {}).get("failures", []),
        }
        for event in overlap_events
        if not (event.get("prefetch_guardrail") or {}).get("passed", True)
    ]
    if guardrail_failures:
        failures.append("prefetch_event_guardrail_failure")

    completed_prefetches = sum(
        1 for metric in prefetch_metrics if metric.scheduler_prefetch_completed
    )
    prefetch_load_hit_tokens = sum(metric.native_load_hit_tokens for metric in prefetch_metrics)
    formal_load_hit_tokens = sum(metric.native_load_hit_tokens for metric in metrics)
    formal_gpu_hit_tokens = sum(metric.native_gpu_hit_tokens for metric in metrics)
    cache_registration_trace_present = any(
        row.get("event") in {"cache_blocks", "cache_metadata_registered"}
        for row in native_trace_rows
    )
    cache_registration_inferred = (
        completed_prefetches > 0
        and prefetch_load_hit_tokens > 0
        and formal_gpu_hit_tokens >= prefetch_load_hit_tokens
    )

    if background_prefetch:
        expected_overlap_events = branch_count + 1
        if len(overlap_events) + audited_reject_count < expected_overlap_events:
            failures.append("overlap_event_count_mismatch")
        expected_first_gap = planner_gap_trace_source(args)
        first_gap_rejected = any(
            event.get("source") == "planner_gap" for event in prefetch_audit_events
        )
        if gap_counts.get(expected_first_gap, 0) != 1 and not first_gap_rejected:
            failures.append("first_gap_source_missing")
        if gap_counts.get("sibling_branch_llm", 0) + audited_reject_count < branch_count:
            failures.append("sibling_gap_source_count_mismatch")
        if completed_prefetches <= 0 and audited_reject_count <= 0:
            failures.append("scheduler_prefetch_completion_missing")
        if prefetch_load_hit_tokens <= 0 and audited_reject_count <= 0:
            failures.append("prefetch_cpu_load_missing")
        if formal_gpu_hit_tokens <= 0:
            failures.append("formal_gpu_hit_missing")

    return {
        "phase": phase,
        "valid_phase_guardrails": not failures,
        "failures": failures,
        "langgraph_expected_nodes": expected_graph_nodes,
        "langgraph_node_counts": dict(graph_counts),
        "missing_or_duplicate_graph_nodes": missing_graph_nodes,
        "native_trace_events": len(native_trace_rows),
        "overlap_events": len(overlap_events),
        "gap_source_counts": dict(gap_counts),
        "completed_gap_source_counts": dict(completed_gap_counts),
        "prefetch_outcome_counts": dict(outcome_counts),
        "prefetch_audit_reject_count": audited_reject_count,
        "prefetch_event_guardrail_failures": guardrail_failures,
        "scheduler_prefetch_completed": completed_prefetches,
        "prefetch_load_hit_tokens": prefetch_load_hit_tokens,
        "formal_native_gpu_hit_tokens": formal_gpu_hit_tokens,
        "formal_native_load_hit_tokens": formal_load_hit_tokens,
        "cache_metadata_registration_trace_present": cache_registration_trace_present,
        "cache_metadata_registration_inferred": cache_registration_inferred,
    }


def build_case_guardrail_audit(
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    failures: list[str] = []
    phase_by_name = {phase["name"]: phase for phase in case["phases"]}
    background = phase_by_name["cpu_offload_background_prefetch_policy"]
    policy = phase_by_name["cpu_offload_preload_policy"]
    background_guardrail = background.get("guardrail_audit", {})
    policy_load = policy["summary"]["native_load_hit_tokens"]
    background_load = background["summary"]["native_load_hit_tokens"]
    prefetch_load = background["summary"]["native_prefetch_load_hit_tokens"]
    if not background_guardrail.get("valid_phase_guardrails"):
        failures.append("background_phase_guardrails_failed")
    if policy_load <= 0:
        failures.append("policy_request_start_load_missing")
    if background_load >= policy_load:
        failures.append("background_load_not_reduced")
    if prefetch_load <= 0:
        failures.append("background_prefetch_load_missing")
    output_guardrail = case.get("output_consistency_guardrail") or {}
    if output_guardrail and not output_guardrail.get("valid_output_consistency"):
        failures.append("output_consistency_failed")
    final_accuracy_guardrail = case.get("final_accuracy_guardrail") or {}
    if final_accuracy_guardrail and not final_accuracy_guardrail.get(
        "valid_final_accuracy_guardrail"
    ):
        failures.append("final_accuracy_guardrail_failed")
    original_vs_dag_guardrail = case.get("original_vs_dag_output_guardrail") or {}
    original_dag_equal = original_vs_dag_guardrail.get(
        "valid_original_dag_output_equivalence"
    )
    if (
        args.strict_original_dag_output
        and original_vs_dag_guardrail
        and not original_dag_equal
    ):
        failures.append("original_dag_output_mismatch")

    expected_gap_source = planner_gap_trace_source(args)
    gap_counts = background_guardrail.get("gap_source_counts", {})
    completed_gap_counts = background_guardrail.get("completed_gap_source_counts", {})
    if gap_counts.get(expected_gap_source, 0) != 1:
        failures.append("expected_first_gap_source_missing")
    if completed_gap_counts.get(expected_gap_source, 0) != 1:
        failures.append("expected_first_gap_prefetch_not_completed")

    return {
        "valid_stage5_guardrails": not failures,
        "failures": failures,
        "expected_first_gap_source": expected_gap_source,
        "policy_native_load_hit_tokens": policy_load,
        "background_native_load_hit_tokens": background_load,
        "background_prefetch_load_hit_tokens": prefetch_load,
        "background_phase_valid": background_guardrail.get("valid_phase_guardrails"),
        "output_consistency_valid": output_guardrail.get(
            "valid_output_consistency"
        ),
        "final_accuracy_valid": final_accuracy_guardrail.get(
            "valid_final_accuracy_guardrail"
        ),
        "relative_acc_preserved": final_accuracy_guardrail.get(
            "relative_acc_preserved"
        ),
        "acc_delta_vs_vanilla": final_accuracy_guardrail.get(
            "acc_delta_vs_vanilla"
        ),
        "original_dag_output_equivalent": original_dag_equal,
        "original_dag_output_failures": original_vs_dag_guardrail.get(
            "failures", []
        ),
        "cache_metadata_registration_trace_present": background_guardrail.get(
            "cache_metadata_registration_trace_present"
        ),
        "cache_metadata_registration_inferred": background_guardrail.get(
            "cache_metadata_registration_inferred"
        ),
    }


def aggregate_guardrail_audit(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {}
    audits = [case.get("guardrail_audit", {}) for case in cases]
    valid_count = sum(1 for audit in audits if audit.get("valid_stage5_guardrails"))
    failure_counts: Counter[str] = Counter()
    for audit in audits:
        failure_counts.update(audit.get("failures", []))
    return {
        "total_cases": len(cases),
        "valid_stage5_guardrail_cases": valid_count,
        "invalid_stage5_guardrail_cases": len(cases) - valid_count,
        "failure_counts": dict(sorted(failure_counts.items())),
    }
