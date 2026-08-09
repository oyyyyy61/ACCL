"""Phase summaries, comparisons, pressure audits, and case aggregation."""

from __future__ import annotations

import argparse
import statistics
from collections import Counter
from typing import Any

from offload.benchmarks.benchmark_v34_metrics import (
    build_v34_benchmark_metrics,
    mean_v34_metrics,
)
from offload.benchmarks.dag_policy.config import (
    CPU_CAPACITY_LIMITED_PHASE,
    NATIVE_CPU_DRAM_PHASE,
    TTL_ONLY_PHASE,
)
from offload.benchmarks.dag_policy.models import (
    CachePollutionMetric,
    RequestMetric,
    SidecarEvent,
)


def summarize(
    metrics: list[RequestMetric],
    sidecar_events: list[SidecarEvent],
    wall_ms: float,
    prefetch_metrics: list[RequestMetric] | None = None,
    overlap_events: list[dict[str, Any]] | None = None,
    prefetch_audit_events: list[dict[str, Any]] | None = None,
    *,
    block_size: int = 16,
    sidecar_block_bytes: int = 256,
    cache_pollution_metrics: list[CachePollutionMetric] | None = None,
    raw_phase_wall_ms: float | None = None,
    ssd_tier_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prefetch_metrics = prefetch_metrics or []
    overlap_events = overlap_events or []
    prefetch_audit_events = prefetch_audit_events or []
    cache_pollution_metrics = cache_pollution_metrics or []
    completed_overlap_events = [
        event for event in overlap_events if event.get("prefetch_completed")
    ]
    overlap_prefetch_ms = sum(
        float(event.get("prefetch_wall_ms", 0.0) or 0.0) for event in overlap_events
    )
    overlap_hidden_ms = sum(
        float(event.get("overlap_ms", 0.0) or 0.0) for event in overlap_events
    )
    overlap_tool_gap_ms = sum(
        float(event.get("tool_gap_wall_ms", 0.0) or 0.0) for event in overlap_events
    )
    overlap_exposed_ms = sum(
        float(event.get("exposed_prefetch_ms", 0.0) or 0.0) for event in overlap_events
    )
    overlap_saved_ms = sum(
        float(event.get("wall_saved_ms", 0.0) or 0.0) for event in overlap_events
    )
    completed_overlap_prefetch_ms = sum(
        float(event.get("prefetch_wall_ms", 0.0) or 0.0)
        for event in completed_overlap_events
    )
    completed_overlap_hidden_ms = sum(
        float(event.get("overlap_ms", 0.0) or 0.0) for event in completed_overlap_events
    )
    completed_overlap_saved_ms = sum(
        float(event.get("wall_saved_ms", 0.0) or 0.0)
        for event in completed_overlap_events
    )
    e2e = [metric.e2e_latency_ms for metric in metrics]
    prefetch_e2e = [metric.e2e_latency_ms for metric in prefetch_metrics]
    native_prefetch_wall_ms = sum(prefetch_e2e)
    overlap_prefetch_trace_ids = {
        event.get("prefetch_trace_id")
        for event in overlap_events
        if event.get("prefetch_trace_id")
    }
    untraced_overlap_events = sum(
        1 for event in overlap_events if not event.get("prefetch_trace_id")
    )
    nonoverlap_prefetch_wall_ms = 0.0
    for metric in prefetch_metrics:
        if metric.native_trace_id in overlap_prefetch_trace_ids:
            continue
        if metric.native_trace_id is None and untraced_overlap_events > 0:
            untraced_overlap_events -= 1
            continue
        nonoverlap_prefetch_wall_ms += metric.e2e_latency_ms
    scheduler_prefetch_requests = sum(
        1 for metric in prefetch_metrics if metric.prefetch_mode == "scheduler"
    )
    scheduler_prefetch_started = sum(
        1 for metric in prefetch_metrics if metric.scheduler_prefetch_started
    )
    scheduler_prefetch_completed = sum(
        1 for metric in prefetch_metrics if metric.scheduler_prefetch_completed
    )
    scheduler_prefetch_coalesced = sum(
        1 for metric in prefetch_metrics if metric.scheduler_prefetch_coalesced
    )
    scheduler_prefetch_partial_coalesced = sum(
        1 for metric in prefetch_metrics if metric.scheduler_prefetch_partial_coalesced
    )
    issued_prefetch_outcomes: Counter[str] = Counter()
    for metric in prefetch_metrics:
        if metric.scheduler_prefetch_coalesced and metric.scheduler_prefetch_completed:
            issued_prefetch_outcomes["coalesced_load_reuse"] += 1
        elif metric.scheduler_prefetch_completed:
            issued_prefetch_outcomes["completed_load"] += 1
        elif (
            metric.scheduler_prefetch_reason == "no external KV hit"
            and metric.cached_tokens > 0
        ):
            issued_prefetch_outcomes["already_gpu"] += 1
        elif metric.scheduler_prefetch_reason == "no external KV hit":
            issued_prefetch_outcomes["no_external_kv_hit"] += 1
        elif metric.scheduler_prefetch_started or metric.scheduler_prefetch_reason:
            issued_prefetch_outcomes["failed_or_deferred"] += 1
    overlap_prefetch_outcomes = Counter(
        (event.get("prefetch_guardrail") or {}).get("outcome")
        for event in overlap_events
        if (event.get("prefetch_guardrail") or {}).get("outcome")
    )
    prefetch_reject_reasons = Counter(
        str(event.get("reason"))
        for event in prefetch_audit_events
        if event.get("outcome") == "rejected" or event.get("reason")
    )
    prefetch_exposed_ms = nonoverlap_prefetch_wall_ms + overlap_exposed_ms
    prefetch_hidden_ms = overlap_hidden_ms
    native_prefetch_estimated_exposed_ms = sum(
        metric.native_prefetch_exposed_ms for metric in prefetch_metrics
    )
    native_prefetch_saved_recompute_ms = sum(
        metric.native_prefetch_saved_recompute_ms for metric in prefetch_metrics
    )
    native_prefetch_net_benefit_ms = sum(
        metric.native_prefetch_net_benefit_ms for metric in prefetch_metrics
    )
    native_prefetch_hidden_ratios = [
        metric.native_prefetch_hidden_ratio
        for metric in prefetch_metrics
        if metric.native_prefetch_hidden_ratio is not None
    ]
    admission_score_sum = sum(metric.native_admission_score_sum for metric in metrics)
    admission_score_count = sum(
        metric.native_admission_score_count for metric in metrics
    )
    gap_normalized_wall_ms = max(0.0, wall_ms - overlap_tool_gap_ms)
    ttft = [metric.ttft_ms for metric in metrics if metric.ttft_ms is not None]
    prompt_tokens = sum(metric.prompt_tokens for metric in metrics)
    cached_tokens = sum(metric.cached_tokens for metric in metrics)
    computed_tokens = sum(metric.computed_prompt_tokens for metric in metrics)
    pollution_prompt_tokens = sum(
        metric.prompt_tokens for metric in cache_pollution_metrics
    )
    pollution_cached_tokens = sum(
        metric.cached_tokens for metric in cache_pollution_metrics
    )
    pollution_e2e_ms = sum(metric.e2e_latency_ms for metric in cache_pollution_metrics)
    sidecar_policy_actions: Counter[str] = Counter()
    sidecar_shared_actions: Counter[str] = Counter()
    for event in sidecar_events:
        sidecar_policy_actions.update(event.policy_actions)
        sidecar_shared_actions.update(event.shared_policy_actions)
    v34_metrics = build_v34_benchmark_metrics(
        requests=metrics,
        sidecar_events=sidecar_events,
        prefetch_requests=prefetch_metrics,
        overlap_events=overlap_events,
        block_size=block_size,
        sidecar_block_bytes=sidecar_block_bytes,
    )
    ssd_summary = ssd_tier_summary or {"enabled": False}
    ssd_write_ms = float(ssd_summary.get("ssd_write_ms", 0.0) or 0.0)
    ssd_read_ms = float(ssd_summary.get("ssd_read_ms", 0.0) or 0.0)
    ssd_critical_restore_ms = float(
        ssd_summary.get("ssd_critical_restore_ms", 0.0) or 0.0
    )
    ssd_capacity_benefit_ms = float(
        ssd_summary.get("ssd_capacity_benefit_ms", 0.0) or 0.0
    )
    cpu_capacity_recompute_ms = float(
        ssd_summary.get("cpu_capacity_limited_recompute_ms", 0.0) or 0.0
    )
    ssd_file_write_ms = float(ssd_summary.get("ssd_file_write_ms", 0.0) or 0.0)
    ssd_file_read_ms = float(ssd_summary.get("ssd_file_read_ms", 0.0) or 0.0)
    ssd_conservative_exposed_ms = ssd_write_ms + ssd_critical_restore_ms
    ssd_adjusted_wall_ms = wall_ms + ssd_conservative_exposed_ms
    ssd_net_adjusted_wall_ms = max(
        0.0,
        ssd_adjusted_wall_ms - ssd_capacity_benefit_ms,
    )
    cpu_capacity_adjusted_wall_ms = wall_ms + cpu_capacity_recompute_ms
    gap_normalized_cpu_capacity_wall_ms = max(
        0.0,
        cpu_capacity_adjusted_wall_ms - overlap_tool_gap_ms,
    )
    gap_normalized_ssd_adjusted_wall_ms = max(
        0.0,
        ssd_adjusted_wall_ms - overlap_tool_gap_ms,
    )
    gap_normalized_ssd_net_adjusted_wall_ms = max(
        0.0,
        ssd_net_adjusted_wall_ms - overlap_tool_gap_ms,
    )

    return {
        "requests": len(metrics),
        "workflow_wall_ms": round(wall_ms, 3),
        "gap_normalized_workflow_wall_ms": round(gap_normalized_wall_ms, 3),
        "net_wall_after_overlap_ms": round(gap_normalized_wall_ms, 3),
        "cpu_capacity_adjusted_workflow_wall_ms": round(
            cpu_capacity_adjusted_wall_ms, 3
        ),
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms": round(
            gap_normalized_cpu_capacity_wall_ms, 3
        ),
        "ssd_adjusted_workflow_wall_ms": round(ssd_adjusted_wall_ms, 3),
        "gap_normalized_ssd_adjusted_workflow_wall_ms": round(
            gap_normalized_ssd_adjusted_wall_ms, 3
        ),
        "ssd_net_adjusted_workflow_wall_ms": round(ssd_net_adjusted_wall_ms, 3),
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms": round(
            gap_normalized_ssd_net_adjusted_wall_ms, 3
        ),
        "ssd_tier_transfer_ms": round(
            ssd_write_ms + ssd_read_ms + ssd_file_write_ms + ssd_file_read_ms,
            3,
        ),
        "ssd_tier_conservative_exposed_ms": round(ssd_conservative_exposed_ms, 3),
        "ssd_tier_capacity_benefit_ms": round(ssd_capacity_benefit_ms, 3),
        "raw_phase_wall_ms": round(
            raw_phase_wall_ms if raw_phase_wall_ms is not None else wall_ms,
            3,
        ),
        "cache_pollution_requests": len(cache_pollution_metrics),
        "cache_pollution_wall_ms": round(pollution_e2e_ms, 3),
        "cache_pollution_prompt_tokens": pollution_prompt_tokens,
        "cache_pollution_cached_tokens": pollution_cached_tokens,
        "cache_pollution_computed_prompt_tokens": sum(
            metric.computed_prompt_tokens for metric in cache_pollution_metrics
        ),
        "cache_pollution_hit_ratio": round(
            pollution_cached_tokens / pollution_prompt_tokens,
            4,
        )
        if pollution_prompt_tokens
        else 0.0,
        "sum_e2e_latency_ms": round(sum(e2e), 3),
        "foreground_sum_e2e_latency_ms": round(sum(e2e), 3),
        "native_prefetch_requests": len(prefetch_metrics),
        "native_scheduler_prefetch_requests": scheduler_prefetch_requests,
        "native_scheduler_prefetch_started": scheduler_prefetch_started,
        "native_scheduler_prefetch_completed": scheduler_prefetch_completed,
        "native_scheduler_prefetch_coalesced": scheduler_prefetch_coalesced,
        "native_scheduler_prefetch_partial_coalesced": (
            scheduler_prefetch_partial_coalesced
        ),
        "native_scheduler_prefetch_coalesced_common_blocks": sum(
            metric.scheduler_prefetch_coalesced_common_blocks
            for metric in prefetch_metrics
        ),
        "native_scheduler_prefetch_coalesced_common_tokens": sum(
            metric.scheduler_prefetch_coalesced_common_tokens
            for metric in prefetch_metrics
        ),
        "prefetch_completion_ratio": round(
            scheduler_prefetch_completed / scheduler_prefetch_requests,
            4,
        )
        if scheduler_prefetch_requests
        else None,
        "native_scheduler_prefetch_loaded_tokens": sum(
            metric.scheduler_prefetch_loaded_tokens for metric in prefetch_metrics
        ),
        "native_scheduler_prefetch_steps": sum(
            metric.scheduler_prefetch_steps for metric in prefetch_metrics
        ),
        "prefetch_outcome_counts": dict(issued_prefetch_outcomes),
        "prefetch_overlap_outcome_counts": dict(overlap_prefetch_outcomes),
        "prefetch_reject_reason_counts": dict(prefetch_reject_reasons),
        "prefetch_rejected_already_gpu": prefetch_reject_reasons.get("already_gpu", 0),
        "prefetch_rejected_not_stored": prefetch_reject_reasons.get("not_stored", 0),
        "prefetch_rejected_no_gap": prefetch_reject_reasons.get("no_gap", 0),
        "prefetch_rejected_negative_benefit": prefetch_reject_reasons.get(
            "negative_benefit", 0
        ),
        "prefetch_completed_load": issued_prefetch_outcomes.get("completed_load", 0),
        "prefetch_completed_already_gpu": issued_prefetch_outcomes.get(
            "already_gpu", 0
        ),
        "prefetch_coalesced_load_reuse": issued_prefetch_outcomes.get(
            "coalesced_load_reuse", 0
        ),
        "prefetch_duplicate_target_suppressed": prefetch_reject_reasons.get(
            "duplicate_target", 0
        ),
        "native_prefetch_wall_ms": round(native_prefetch_wall_ms, 3),
        "prefetch_exposed_ms": round(prefetch_exposed_ms, 3),
        "prefetch_hidden_ms": round(prefetch_hidden_ms, 3),
        "native_prefetch_hidden_ratio": round(
            statistics.mean(native_prefetch_hidden_ratios),
            4,
        )
        if native_prefetch_hidden_ratios
        else None,
        "native_prefetch_exposed_ms": round(
            native_prefetch_estimated_exposed_ms,
            3,
        ),
        "native_prefetch_estimated_exposed_ms": round(
            native_prefetch_estimated_exposed_ms,
            3,
        ),
        "native_prefetch_observed_exposed_ms": round(prefetch_exposed_ms, 3),
        "native_prefetch_saved_recompute_ms": round(
            native_prefetch_saved_recompute_ms,
            3,
        ),
        "native_prefetch_net_benefit_ms": round(
            native_prefetch_net_benefit_ms,
            3,
        ),
        "native_prefetch_cached_tokens": sum(
            metric.cached_tokens for metric in prefetch_metrics
        ),
        "native_prefetch_gpu_hit_tokens": sum(
            metric.native_gpu_hit_tokens for metric in prefetch_metrics
        ),
        "native_prefetch_load_hit_tokens": sum(
            metric.native_load_hit_tokens for metric in prefetch_metrics
        ),
        "native_prefetch_load_completed_keys": sum(
            metric.native_load_completed_keys for metric in prefetch_metrics
        ),
        "overlap_prefetch_events": len(overlap_events),
        "overlap_completed_prefetch_events": len(completed_overlap_events),
        "overlap_prefetch_wall_ms": round(overlap_prefetch_ms, 3),
        "overlap_tool_gap_ms": round(overlap_tool_gap_ms, 3),
        "overlap_hidden_prefetch_ms": round(overlap_hidden_ms, 3),
        "overlap_exposed_prefetch_ms": round(overlap_exposed_ms, 3),
        "overlap_wall_saved_ms": round(overlap_saved_ms, 3),
        "overlap_completed_hidden_prefetch_ms": round(completed_overlap_hidden_ms, 3),
        "overlap_completed_wall_saved_ms": round(completed_overlap_saved_ms, 3),
        "overlap_prefetch_hidden_ratio": round(
            overlap_hidden_ms / overlap_prefetch_ms, 4
        )
        if overlap_prefetch_ms > 0
        else None,
        "overlap_completed_prefetch_hidden_ratio": round(
            completed_overlap_hidden_ms / completed_overlap_prefetch_ms, 4
        )
        if completed_overlap_prefetch_ms > 0
        else None,
        "mean_e2e_latency_ms": round(statistics.mean(e2e), 3),
        "median_e2e_latency_ms": round(statistics.median(e2e), 3),
        "mean_ttft_ms": round(statistics.mean(ttft), 3) if ttft else None,
        "total_prompt_tokens": prompt_tokens,
        "total_cached_tokens": cached_tokens,
        "total_computed_prompt_tokens": computed_tokens,
        "cache_hit_ratio": round(cached_tokens / prompt_tokens, 4)
        if prompt_tokens
        else 0.0,
        "native_gpu_hit_tokens": sum(
            metric.native_gpu_hit_tokens for metric in metrics
        ),
        "native_load_hit_tokens": sum(
            metric.native_load_hit_tokens for metric in metrics
        ),
        "native_load_scheduled_keys": sum(
            metric.native_load_scheduled_keys for metric in metrics
        ),
        "native_load_completed_keys": sum(
            metric.native_load_completed_keys for metric in metrics
        ),
        "native_store_candidate_keys": sum(
            metric.native_store_candidate_keys for metric in metrics
        ),
        "native_store_scheduled_keys": sum(
            metric.native_store_scheduled_keys for metric in metrics
        ),
        "native_store_completed_keys": sum(
            metric.native_store_completed_keys for metric in metrics
        ),
        "native_store_prefix_cache_evict_blocks": sum(
            metric.native_store_prefix_cache_evict_blocks for metric in metrics
        ),
        "native_store_lease_protected_blocks": sum(
            metric.native_store_lease_protected_blocks for metric in metrics
        ),
        "native_store_tier_distribution_blocks": sum(
            metric.native_store_tier_distribution_blocks for metric in metrics
        ),
        "native_store_tier_distribution_nonempty_blocks": sum(
            metric.native_store_tier_distribution_nonempty_blocks for metric in metrics
        ),
        "native_store_rejected_gpu_hot_keys": sum(
            metric.native_store_rejected_gpu_hot_keys for metric in metrics
        ),
        "native_store_rejected_keys": sum(
            metric.native_store_rejected_keys for metric in metrics
        ),
        "native_dag_preload_events": sum(
            metric.native_dag_preload_events for metric in metrics
        ),
        "native_admission_candidates": sum(
            metric.native_admission_candidates for metric in metrics
        ),
        "native_admission_admitted_blocks": sum(
            metric.native_admission_admitted_blocks for metric in metrics
        ),
        "native_admission_rejected_near_next_use": sum(
            metric.native_admission_rejected_near_next_use for metric in metrics
        ),
        "native_admission_rejected_negative_benefit": sum(
            metric.native_admission_rejected_negative_benefit for metric in metrics
        ),
        "native_admission_rejected_l0_protected": sum(
            metric.native_admission_rejected_l0_protected for metric in metrics
        ),
        "native_admission_rejected_no_budget": sum(
            metric.native_admission_rejected_no_budget for metric in metrics
        ),
        "native_admission_score_mean": round(
            admission_score_sum / admission_score_count,
            6,
        )
        if admission_score_count > 0
        else None,
        "sidecar_offloaded_blocks": sum(
            event.offloaded_blocks for event in sidecar_events
        ),
        "sidecar_reloaded_blocks": sum(
            event.reloaded_blocks for event in sidecar_events
        ),
        "sidecar_preloaded_blocks": sum(
            event.preloaded_blocks for event in sidecar_events
        ),
        "sidecar_d2h_ms": round(sum(event.d2h_ms for event in sidecar_events), 3),
        "sidecar_h2d_ms": round(sum(event.h2d_ms for event in sidecar_events), 3),
        "sidecar_preload_h2d_ms": round(
            sum(event.preload_h2d_ms for event in sidecar_events),
            3,
        ),
        "sidecar_blocking_h2d_ms": round(
            sum(event.blocking_h2d_ms for event in sidecar_events),
            3,
        ),
        "sidecar_payload_verified": all(
            event.payload_verified for event in sidecar_events
        )
        if sidecar_events
        else None,
        "sidecar_policy_actions": dict(sorted(sidecar_policy_actions.items())),
        "sidecar_shared_policy_actions": dict(sorted(sidecar_shared_actions.items())),
        "v34_metrics": v34_metrics,
        "ssd_tier": ssd_summary,
    }


def build_comparisons(phases: list[dict[str, Any]]) -> dict[str, Any]:
    by_name = {phase["name"]: phase["summary"] for phase in phases}
    baseline = by_name.get("baseline_vllm")
    shared_prefix = by_name.get("shared_prefix_only")
    cpu_dram = by_name.get(NATIVE_CPU_DRAM_PHASE)
    cpu_capacity = by_name.get(CPU_CAPACITY_LIMITED_PHASE)
    ttl_only = by_name.get(TTL_ONLY_PHASE)
    policy = by_name.get("cpu_offload_preload_policy")
    comparisons = {}
    if shared_prefix is not None and baseline is not None:
        comparisons["shared_prefix_only_vs_baseline"] = compare(
            shared_prefix,
            baseline,
        )
    if policy is not None and baseline is not None:
        comparisons["policy_vs_baseline"] = compare(policy, baseline)
    if policy is not None and shared_prefix is not None:
        comparisons["policy_vs_shared_prefix_only"] = compare(policy, shared_prefix)
    if ttl_only is not None and baseline is not None:
        comparisons["ttl_only_vs_baseline"] = compare(ttl_only, baseline)
    if ttl_only is not None and shared_prefix is not None:
        comparisons["ttl_only_vs_shared_prefix_only"] = compare(ttl_only, shared_prefix)
    if ttl_only is not None and policy is not None:
        comparisons["policy_vs_ttl_only"] = compare(policy, ttl_only)
    if cpu_dram is not None and baseline is not None:
        comparisons["cpu_dram_offloading_vs_baseline"] = compare(cpu_dram, baseline)
    if cpu_dram is not None and policy is not None:
        comparisons["policy_vs_cpu_dram_offloading"] = compare(policy, cpu_dram)
    if cpu_dram is not None and shared_prefix is not None:
        comparisons["shared_prefix_only_vs_cpu_dram_offloading"] = compare(
            shared_prefix, cpu_dram
        )
    if cpu_dram is not None and ttl_only is not None:
        comparisons["ttl_only_vs_cpu_dram_offloading"] = compare(ttl_only, cpu_dram)
    if cpu_capacity is not None and policy is not None:
        capacity_reference = cpu_dram if cpu_dram is not None else baseline
        if capacity_reference is not None:
            comparisons["cpu_capacity_limited_vs_cpu_dram_offloading"] = compare(
                cpu_capacity,
                capacity_reference,
            )
        comparisons["policy_vs_cpu_capacity_limited"] = compare(
            policy,
            cpu_capacity,
        )
    if "cpu_offload_background_prefetch_policy" in by_name:
        background = by_name["cpu_offload_background_prefetch_policy"]
        if baseline is not None:
            comparisons["background_prefetch_vs_baseline"] = compare(
                background, baseline
            )
        if policy is not None:
            comparisons["background_prefetch_vs_policy"] = compare(background, policy)
        if shared_prefix is not None:
            comparisons["background_prefetch_vs_shared_prefix_only"] = compare(
                background, shared_prefix
            )
        if cpu_dram is not None:
            comparisons["background_prefetch_vs_cpu_dram_offloading"] = compare(
                background, cpu_dram
            )
        if cpu_capacity is not None:
            comparisons["background_prefetch_vs_cpu_capacity_limited"] = compare(
                background,
                cpu_capacity,
            )
    return comparisons


def build_pressure_audit(
    case: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    phase_by_name = {phase["name"]: phase["summary"] for phase in case["phases"]}
    required_phases = {
        "baseline_vllm",
        "shared_prefix_only",
        "cpu_offload_preload_policy",
    }
    missing_phases = sorted(required_phases - phase_by_name.keys())
    if missing_phases:
        return {
            "applicable": False,
            "reason": "native offload pressure phases were not run",
            "missing_phases": missing_phases,
        }
    baseline = phase_by_name["baseline_vllm"]
    shared_prefix = phase_by_name["shared_prefix_only"]
    cpu_dram = phase_by_name.get(NATIVE_CPU_DRAM_PHASE)
    ttl_only = phase_by_name.get(TTL_ONLY_PHASE)
    policy = phase_by_name["cpu_offload_preload_policy"]
    background = phase_by_name.get("cpu_offload_background_prefetch_policy")
    policy_hit_ratio = policy["cache_hit_ratio"]
    baseline_hit_ratio = baseline["cache_hit_ratio"]
    shared_prefix_hit_ratio = shared_prefix["cache_hit_ratio"]
    full_retention_suspected = policy_hit_ratio >= args.max_valid_policy_hit_ratio
    baseline_pollution_suspected = (
        baseline_hit_ratio > args.max_valid_evict_hit_ratio
        or baseline["native_load_hit_tokens"] > 0
        or baseline["native_load_completed_keys"] > 0
    )
    shared_prefix_native_load_suspected = (
        shared_prefix["native_load_hit_tokens"] > 0
        or shared_prefix["native_load_completed_keys"] > 0
    )
    cpu_offload_load_missing = (
        policy["native_load_hit_tokens"] <= 0
        or policy["native_load_completed_keys"] <= 0
    )
    cpu_offload_store_missing = policy["native_store_completed_keys"] <= 0
    dag_preload_missing = False
    background_prefetch_missing = True
    background_scheduler_prefetch_missing = True
    background_actual_gpu_hit_missing = True
    background_actual_load_not_reduced = True
    background_overlap_missing = True
    if background is not None:
        background_prefetch_missing = (
            background["native_prefetch_load_hit_tokens"] <= 0
            or background["native_prefetch_load_completed_keys"] <= 0
        )
        background_scheduler_prefetch_missing = (
            background["native_scheduler_prefetch_completed"] <= 0
        )
        background_actual_gpu_hit_missing = background["native_gpu_hit_tokens"] <= 0
        background_actual_load_not_reduced = (
            background["native_load_hit_tokens"] >= policy["native_load_hit_tokens"]
        )
        background_overlap_missing = (
            background.get("overlap_completed_prefetch_events", 0) <= 0
            or background.get("overlap_completed_hidden_prefetch_ms", 0) <= 0
            or background.get("overlap_completed_wall_saved_ms", 0) <= 0
        )
    hit_improvement = round(policy_hit_ratio - baseline_hit_ratio, 4)
    offload_window_tokens = None
    min_tokens = case["native_effective_policy_min_offload_tokens"]
    max_tokens = case["native_effective_policy_max_offload_tokens"]
    if min_tokens is not None and max_tokens is not None:
        offload_window_tokens = max(0, max_tokens - min_tokens)

    return {
        "applicable": True,
        "max_valid_policy_hit_ratio": args.max_valid_policy_hit_ratio,
        "max_valid_evict_hit_ratio": args.max_valid_evict_hit_ratio,
        "policy_cache_hit_ratio": policy_hit_ratio,
        "baseline_cache_hit_ratio": baseline_hit_ratio,
        "shared_prefix_cache_hit_ratio": shared_prefix_hit_ratio,
        "cpu_dram_cache_hit_ratio": cpu_dram["cache_hit_ratio"]
        if cpu_dram is not None
        else None,
        "ttl_only_cache_hit_ratio": ttl_only["cache_hit_ratio"]
        if ttl_only is not None
        else None,
        "policy_hit_improvement": hit_improvement,
        "cpu_dram_native_load_hit_tokens": cpu_dram["native_load_hit_tokens"]
        if cpu_dram is not None
        else 0,
        "cpu_dram_native_load_completed_keys": cpu_dram["native_load_completed_keys"]
        if cpu_dram is not None
        else 0,
        "cpu_dram_native_store_completed_keys": cpu_dram["native_store_completed_keys"]
        if cpu_dram is not None
        else 0,
        "ttl_only_native_load_hit_tokens": ttl_only["native_load_hit_tokens"]
        if ttl_only is not None
        else 0,
        "ttl_only_native_load_completed_keys": ttl_only["native_load_completed_keys"]
        if ttl_only is not None
        else 0,
        "ttl_only_native_store_completed_keys": ttl_only["native_store_completed_keys"]
        if ttl_only is not None
        else 0,
        "ttl_only_native_dag_preload_events": ttl_only["native_dag_preload_events"]
        if ttl_only is not None
        else 0,
        "policy_native_load_hit_tokens": policy["native_load_hit_tokens"],
        "policy_native_load_completed_keys": policy["native_load_completed_keys"],
        "policy_native_store_completed_keys": policy["native_store_completed_keys"],
        "policy_native_dag_preload_events": policy["native_dag_preload_events"],
        "native_dag_preload_tracking_required": False,
        "background_prefetch_load_hit_tokens": background[
            "native_prefetch_load_hit_tokens"
        ]
        if background is not None
        else 0,
        "background_scheduler_prefetch_completed": background[
            "native_scheduler_prefetch_completed"
        ]
        if background is not None
        else 0,
        "background_actual_native_gpu_hit_tokens": background["native_gpu_hit_tokens"]
        if background is not None
        else 0,
        "background_actual_native_load_hit_tokens": background["native_load_hit_tokens"]
        if background is not None
        else 0,
        "background_overlap_prefetch_events": background.get(
            "overlap_prefetch_events", 0
        )
        if background is not None
        else 0,
        "background_overlap_completed_prefetch_events": background.get(
            "overlap_completed_prefetch_events", 0
        )
        if background is not None
        else 0,
        "background_overlap_hidden_prefetch_ms": background.get(
            "overlap_hidden_prefetch_ms", 0
        )
        if background is not None
        else 0,
        "background_overlap_exposed_prefetch_ms": background.get(
            "overlap_exposed_prefetch_ms", 0
        )
        if background is not None
        else 0,
        "background_overlap_wall_saved_ms": background.get("overlap_wall_saved_ms", 0)
        if background is not None
        else 0,
        "background_overlap_completed_hidden_prefetch_ms": background.get(
            "overlap_completed_hidden_prefetch_ms", 0
        )
        if background is not None
        else 0,
        "background_overlap_completed_wall_saved_ms": background.get(
            "overlap_completed_wall_saved_ms", 0
        )
        if background is not None
        else 0,
        "background_overlap_hidden_ratio": background.get(
            "overlap_prefetch_hidden_ratio"
        )
        if background is not None
        else None,
        "full_retention_suspected": full_retention_suspected,
        "baseline_pollution_suspected": baseline_pollution_suspected,
        "shared_prefix_native_load_suspected": shared_prefix_native_load_suspected,
        "cpu_offload_load_missing": cpu_offload_load_missing,
        "cpu_offload_store_missing": cpu_offload_store_missing,
        "dag_preload_missing": dag_preload_missing,
        "background_prefetch_missing": background_prefetch_missing,
        "background_scheduler_prefetch_missing": background_scheduler_prefetch_missing,
        "background_actual_gpu_hit_missing": background_actual_gpu_hit_missing,
        "background_actual_load_not_reduced": background_actual_load_not_reduced,
        "background_overlap_missing": background_overlap_missing,
        "valid_pressure": (
            not full_retention_suspected
            and not baseline_pollution_suspected
            and not shared_prefix_native_load_suspected
            and not cpu_offload_load_missing
            and not cpu_offload_store_missing
            and not dag_preload_missing
            and hit_improvement > 0
        ),
        "valid_background_prefetch": (
            not background_prefetch_missing
            and not background_scheduler_prefetch_missing
            and not background_actual_gpu_hit_missing
            and not background_actual_load_not_reduced
        ),
        "valid_background_wall_overlap": (
            not background_prefetch_missing
            and not background_scheduler_prefetch_missing
            and not background_actual_gpu_hit_missing
            and not background_actual_load_not_reduced
            and not background_overlap_missing
        ),
        "effective_offload_window_tokens": offload_window_tokens,
    }


def aggregate_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {}
    grouped: dict[
        tuple[float, int, int | None, int, int],
        list[dict[str, Any]],
    ] = {}
    for case in cases:
        key = (
            case["native_vllm_kv_offloading_size_gb"],
            case["num_gpu_blocks_override"],
            case["native_policy_offload_window_tokens"],
            case["shared_token_count"],
            case["branches"],
        )
        grouped.setdefault(key, []).append(case)

    by_config = []
    for (
        kv_offloading_size,
        gpu_blocks,
        offload_window_tokens,
        shared_tokens,
        branches,
    ), config_cases in sorted(grouped.items(), key=group_sort_key):
        by_config.append(
            {
                "native_vllm_kv_offloading_size_gb": kv_offloading_size,
                "num_gpu_blocks_override": gpu_blocks,
                "native_policy_offload_window_tokens": offload_window_tokens,
                "shared_token_count": shared_tokens,
                "branches": branches,
                "cases": len(config_cases),
                "policy_vs_baseline": mean_comparison(
                    config_cases,
                    "policy_vs_baseline",
                ),
                "shared_prefix_only_vs_baseline": mean_comparison(
                    config_cases,
                    "shared_prefix_only_vs_baseline",
                ),
                "policy_vs_shared_prefix_only": mean_comparison(
                    config_cases,
                    "policy_vs_shared_prefix_only",
                ),
                "ttl_only_vs_baseline": mean_comparison(
                    config_cases,
                    "ttl_only_vs_baseline",
                ),
                "ttl_only_vs_shared_prefix_only": mean_comparison(
                    config_cases,
                    "ttl_only_vs_shared_prefix_only",
                ),
                "ttl_only_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "ttl_only_vs_cpu_dram_offloading",
                ),
                "policy_vs_ttl_only": mean_comparison(
                    config_cases,
                    "policy_vs_ttl_only",
                ),
                "cpu_dram_offloading_vs_baseline": mean_comparison(
                    config_cases,
                    "cpu_dram_offloading_vs_baseline",
                ),
                "policy_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "policy_vs_cpu_dram_offloading",
                ),
                "shared_prefix_only_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "shared_prefix_only_vs_cpu_dram_offloading",
                ),
                "cpu_capacity_limited_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "cpu_capacity_limited_vs_cpu_dram_offloading",
                ),
                "policy_vs_cpu_capacity_limited": mean_comparison(
                    config_cases,
                    "policy_vs_cpu_capacity_limited",
                ),
                "background_prefetch_vs_baseline": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_baseline",
                ),
                "background_prefetch_vs_policy": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_policy",
                ),
                "background_prefetch_vs_shared_prefix_only": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_shared_prefix_only",
                ),
                "background_prefetch_vs_cpu_dram_offloading": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_cpu_dram_offloading",
                ),
                "background_prefetch_vs_cpu_capacity_limited": mean_comparison(
                    config_cases,
                    "background_prefetch_vs_cpu_capacity_limited",
                ),
                "policy_phase": mean_phase_summary(
                    config_cases,
                    "cpu_offload_preload_policy",
                ),
                "cpu_dram_offloading_phase": mean_phase_summary(
                    config_cases,
                    NATIVE_CPU_DRAM_PHASE,
                ),
                "cpu_capacity_limited_phase": mean_phase_summary(
                    config_cases,
                    CPU_CAPACITY_LIMITED_PHASE,
                ),
                "ttl_only_phase": mean_phase_summary(
                    config_cases,
                    TTL_ONLY_PHASE,
                ),
                "background_prefetch_phase": mean_phase_summary(
                    config_cases,
                    "cpu_offload_background_prefetch_policy",
                ),
                "baseline_phase": mean_phase_summary(config_cases, "baseline_vllm"),
                "shared_prefix_phase": mean_phase_summary(
                    config_cases, "shared_prefix_only"
                ),
                "pressure_audit": summarize_pressure_audits(config_cases),
                "v34_cpu_dram_offloading_phase": mean_v34_phase_metrics(
                    config_cases, NATIVE_CPU_DRAM_PHASE
                ),
                "v34_ttl_only_phase": mean_v34_phase_metrics(
                    config_cases, TTL_ONLY_PHASE
                ),
                "v34_policy_phase": mean_v34_phase_metrics(
                    config_cases, "cpu_offload_preload_policy"
                ),
                "v34_background_prefetch_phase": mean_v34_phase_metrics(
                    config_cases, "cpu_offload_background_prefetch_policy"
                ),
            }
        )
    return {
        "case_count": len(cases),
        "by_config": by_config,
        "best_by_policy_vs_baseline_speedup": max(
            by_config,
            key=lambda item: (
                item["policy_vs_baseline"]["workflow_wall_speedup_mean"] or 0.0
            ),
        ),
        "best_by_policy_cache_hit_ratio": max(
            by_config,
            key=lambda item: item["policy_phase"]["cache_hit_ratio_mean"],
        ),
        "best_valid_pressure_by_speedup": best_valid_pressure_config(by_config),
    }


def group_sort_key(
    item: tuple[
        tuple[float, int, int | None, int, int],
        list[dict[str, Any]],
    ],
) -> tuple[float, int, int, int, int]:
    (
        kv_size,
        gpu_blocks,
        window,
        shared_tokens,
        branches,
    ) = item[0]
    return (
        kv_size,
        gpu_blocks,
        -1 if window is None else window,
        shared_tokens,
        branches,
    )


def summarize_pressure_audits(cases: list[dict[str, Any]]) -> dict[str, Any]:
    audits = [
        case["pressure_audit"]
        for case in cases
        if case["pressure_audit"].get("applicable", True)
    ]
    if not audits:
        return {
            "applicable_cases": 0,
            "valid_pressure_cases": 0,
            "full_retention_suspected_cases": 0,
            "baseline_pollution_suspected_cases": 0,
            "shared_prefix_native_load_suspected_cases": 0,
            "cpu_offload_load_missing_cases": 0,
            "cpu_offload_store_missing_cases": 0,
            "dag_preload_missing_cases": 0,
            "valid_background_prefetch_cases": 0,
            "background_prefetch_missing_cases": 0,
            "background_actual_gpu_hit_missing_cases": 0,
            "background_actual_load_not_reduced_cases": 0,
            "valid_background_wall_overlap_cases": 0,
            "background_overlap_missing_cases": 0,
            "background_overlap_hidden_prefetch_ms_mean": None,
            "background_overlap_wall_saved_ms_mean": None,
            "background_overlap_completed_hidden_prefetch_ms_mean": None,
            "background_overlap_completed_wall_saved_ms_mean": None,
            "policy_hit_improvement_mean": None,
        }
    valid_count = sum(1 for audit in audits if audit["valid_pressure"])
    full_retention_count = sum(
        1 for audit in audits if audit["full_retention_suspected"]
    )
    baseline_pollution_count = sum(
        1 for audit in audits if audit["baseline_pollution_suspected"]
    )
    shared_prefix_native_load_count = sum(
        1 for audit in audits if audit["shared_prefix_native_load_suspected"]
    )
    missing_load_count = sum(1 for audit in audits if audit["cpu_offload_load_missing"])
    missing_store_count = sum(
        1 for audit in audits if audit["cpu_offload_store_missing"]
    )
    missing_dag_preload_count = sum(
        1 for audit in audits if audit["dag_preload_missing"]
    )
    valid_background_prefetch_count = sum(
        1 for audit in audits if audit["valid_background_prefetch"]
    )
    background_prefetch_missing_count = sum(
        1 for audit in audits if audit["background_prefetch_missing"]
    )
    background_actual_gpu_hit_missing_count = sum(
        1 for audit in audits if audit["background_actual_gpu_hit_missing"]
    )
    background_actual_load_not_reduced_count = sum(
        1 for audit in audits if audit["background_actual_load_not_reduced"]
    )
    valid_background_wall_overlap_count = sum(
        1 for audit in audits if audit.get("valid_background_wall_overlap")
    )
    background_overlap_missing_count = sum(
        1 for audit in audits if audit.get("background_overlap_missing")
    )
    overlap_hidden_values = [
        audit["background_overlap_hidden_prefetch_ms"]
        for audit in audits
        if audit.get("background_overlap_hidden_prefetch_ms") is not None
    ]
    overlap_saved_values = [
        audit["background_overlap_wall_saved_ms"]
        for audit in audits
        if audit.get("background_overlap_wall_saved_ms") is not None
    ]
    completed_overlap_hidden_values = [
        audit["background_overlap_completed_hidden_prefetch_ms"]
        for audit in audits
        if audit.get("background_overlap_completed_hidden_prefetch_ms") is not None
    ]
    completed_overlap_saved_values = [
        audit["background_overlap_completed_wall_saved_ms"]
        for audit in audits
        if audit.get("background_overlap_completed_wall_saved_ms") is not None
    ]
    hit_improvements = [audit["policy_hit_improvement"] for audit in audits]
    return {
        "applicable_cases": len(audits),
        "valid_pressure_cases": valid_count,
        "full_retention_suspected_cases": full_retention_count,
        "baseline_pollution_suspected_cases": baseline_pollution_count,
        "shared_prefix_native_load_suspected_cases": shared_prefix_native_load_count,
        "cpu_offload_load_missing_cases": missing_load_count,
        "cpu_offload_store_missing_cases": missing_store_count,
        "dag_preload_missing_cases": missing_dag_preload_count,
        "valid_background_prefetch_cases": valid_background_prefetch_count,
        "background_prefetch_missing_cases": background_prefetch_missing_count,
        "background_actual_gpu_hit_missing_cases": (
            background_actual_gpu_hit_missing_count
        ),
        "background_actual_load_not_reduced_cases": (
            background_actual_load_not_reduced_count
        ),
        "valid_background_wall_overlap_cases": valid_background_wall_overlap_count,
        "background_overlap_missing_cases": background_overlap_missing_count,
        "background_overlap_hidden_prefetch_ms_mean": round(
            statistics.mean(overlap_hidden_values), 3
        )
        if overlap_hidden_values
        else None,
        "background_overlap_wall_saved_ms_mean": round(
            statistics.mean(overlap_saved_values), 3
        )
        if overlap_saved_values
        else None,
        "background_overlap_completed_hidden_prefetch_ms_mean": round(
            statistics.mean(completed_overlap_hidden_values), 3
        )
        if completed_overlap_hidden_values
        else None,
        "background_overlap_completed_wall_saved_ms_mean": round(
            statistics.mean(completed_overlap_saved_values), 3
        )
        if completed_overlap_saved_values
        else None,
        "policy_hit_improvement_mean": round(statistics.mean(hit_improvements), 4)
        if hit_improvements
        else None,
    }


def aggregate_pressure_audit(cases: list[dict[str, Any]]) -> dict[str, Any]:
    if not cases:
        return {}
    summary = summarize_pressure_audits(cases)
    summary["total_cases"] = len(cases)
    return summary


def best_valid_pressure_config(
    by_config: list[dict[str, Any]],
) -> dict[str, Any] | None:
    valid_configs = [
        item
        for item in by_config
        if item["pressure_audit"]["valid_pressure_cases"] > 0
        and item["pressure_audit"]["full_retention_suspected_cases"] == 0
        and item["pressure_audit"]["baseline_pollution_suspected_cases"] == 0
        and item["pressure_audit"]["shared_prefix_native_load_suspected_cases"] == 0
        and item["pressure_audit"]["cpu_offload_load_missing_cases"] == 0
        and item["pressure_audit"]["cpu_offload_store_missing_cases"] == 0
        and item["pressure_audit"]["dag_preload_missing_cases"] == 0
    ]
    if not valid_configs:
        return None
    return max(
        valid_configs,
        key=lambda item: (
            item["policy_vs_baseline"]["workflow_wall_speedup_mean"] or 0.0
        ),
    )


def mean_comparison(
    cases: list[dict[str, Any]],
    comparison_name: str,
) -> dict[str, Any]:
    keys = [
        "workflow_wall_speedup",
        "gap_normalized_workflow_wall_speedup",
        "cpu_capacity_adjusted_workflow_wall_speedup",
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_speedup",
        "ssd_adjusted_workflow_wall_speedup",
        "gap_normalized_ssd_adjusted_workflow_wall_speedup",
        "ssd_net_adjusted_workflow_wall_speedup",
        "gap_normalized_ssd_net_adjusted_workflow_wall_speedup",
        "computed_prompt_token_reduction",
        "cache_hit_ratio_reference",
        "cache_hit_ratio_candidate",
        "requests_per_second_reference",
        "requests_per_second_candidate",
        "requests_per_second_speedup",
        "tokens_per_second_reference",
        "tokens_per_second_candidate",
        "tokens_per_second_speedup",
    ]
    result = {}
    for key in keys:
        values = [
            case["comparisons"][comparison_name][key]
            for case in cases
            if comparison_name in case["comparisons"]
            and case["comparisons"][comparison_name][key] is not None
        ]
        result[f"{key}_mean"] = round(statistics.mean(values), 4) if values else None
    return result


def mean_phase_summary(
    cases: list[dict[str, Any]],
    phase_name: str,
) -> dict[str, Any]:
    keys = [
        "workflow_wall_ms",
        "gap_normalized_workflow_wall_ms",
        "net_wall_after_overlap_ms",
        "cpu_capacity_adjusted_workflow_wall_ms",
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms",
        "ssd_adjusted_workflow_wall_ms",
        "gap_normalized_ssd_adjusted_workflow_wall_ms",
        "ssd_net_adjusted_workflow_wall_ms",
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms",
        "ssd_tier_transfer_ms",
        "ssd_tier_conservative_exposed_ms",
        "ssd_tier_capacity_benefit_ms",
        "foreground_sum_e2e_latency_ms",
        "workload_wall_ms",
        "workload_requests_per_second",
        "workload_tokens_per_second",
        "workload_p50_e2e_latency_ms",
        "workload_p95_e2e_latency_ms",
        "workload_error_count",
        "workload_timeout_count",
        "total_cached_tokens",
        "total_computed_prompt_tokens",
        "cache_hit_ratio",
        "native_prefetch_requests",
        "native_scheduler_prefetch_requests",
        "native_scheduler_prefetch_started",
        "native_scheduler_prefetch_completed",
        "native_scheduler_prefetch_coalesced",
        "native_scheduler_prefetch_partial_coalesced",
        "native_scheduler_prefetch_coalesced_common_blocks",
        "native_scheduler_prefetch_coalesced_common_tokens",
        "prefetch_completion_ratio",
        "native_scheduler_prefetch_loaded_tokens",
        "native_scheduler_prefetch_steps",
        "prefetch_rejected_already_gpu",
        "prefetch_rejected_not_stored",
        "prefetch_rejected_no_gap",
        "prefetch_rejected_negative_benefit",
        "prefetch_completed_load",
        "prefetch_completed_already_gpu",
        "prefetch_coalesced_load_reuse",
        "prefetch_duplicate_target_suppressed",
        "native_prefetch_wall_ms",
        "prefetch_exposed_ms",
        "prefetch_hidden_ms",
        "native_prefetch_hidden_ratio",
        "native_prefetch_exposed_ms",
        "native_prefetch_saved_recompute_ms",
        "native_prefetch_net_benefit_ms",
        "native_prefetch_cached_tokens",
        "native_prefetch_gpu_hit_tokens",
        "native_prefetch_load_hit_tokens",
        "native_prefetch_load_completed_keys",
        "overlap_prefetch_events",
        "overlap_completed_prefetch_events",
        "overlap_prefetch_wall_ms",
        "overlap_tool_gap_ms",
        "overlap_hidden_prefetch_ms",
        "overlap_exposed_prefetch_ms",
        "overlap_wall_saved_ms",
        "overlap_completed_hidden_prefetch_ms",
        "overlap_completed_wall_saved_ms",
        "overlap_prefetch_hidden_ratio",
        "overlap_completed_prefetch_hidden_ratio",
        "native_gpu_hit_tokens",
        "native_load_hit_tokens",
        "native_load_scheduled_keys",
        "native_load_completed_keys",
        "native_store_candidate_keys",
        "native_store_scheduled_keys",
        "native_store_completed_keys",
        "native_store_prefix_cache_evict_blocks",
        "native_store_lease_protected_blocks",
        "native_store_tier_distribution_blocks",
        "native_store_tier_distribution_nonempty_blocks",
        "native_store_rejected_gpu_hot_keys",
        "native_store_rejected_keys",
        "native_dag_preload_events",
        "native_admission_candidates",
        "native_admission_admitted_blocks",
        "native_admission_rejected_near_next_use",
        "native_admission_rejected_negative_benefit",
        "native_admission_rejected_l0_protected",
        "native_admission_rejected_no_budget",
        "native_admission_score_mean",
        "sidecar_offloaded_blocks",
        "sidecar_reloaded_blocks",
        "sidecar_preloaded_blocks",
        "sidecar_preload_h2d_ms",
        "sidecar_blocking_h2d_ms",
        "ssd_tier_cpu_capacity_blocks",
        "ssd_tier_cpu_peak_blocks",
        "ssd_tier_cpu_final_blocks",
        "ssd_tier_ssd_final_blocks",
        "ssd_tier_cpu_pressure_events",
        "ssd_tier_demote_events",
        "ssd_tier_demote_blocks",
        "ssd_tier_warmup_events",
        "ssd_tier_warmup_blocks",
        "ssd_tier_critical_restore_blocks",
        "ssd_tier_prefetch_admission_checks",
        "ssd_tier_prefetch_admitted",
        "ssd_tier_prefetch_admitted_blocks",
        "ssd_tier_prefetch_admitted_after_ssd_demote",
        "ssd_tier_prefetch_skipped_no_cpu_space",
        "ssd_tier_prefetch_cost_budget_blocks",
        "ssd_tier_prefetch_cost_capped_events",
        "ssd_tier_prefetch_skipped_cost_budget",
        "ssd_tier_prefetch_estimated_transfer_ms",
        "ssd_tier_prefetch_estimated_hidden_ms",
        "ssd_tier_prefetch_estimated_exposed_ms",
        "ssd_tier_prefetch_estimated_benefit_ms",
        "ssd_tier_prefetch_critical_budget_blocks",
        "ssd_tier_prefetch_critical_capped_events",
        "ssd_tier_write_ms",
        "ssd_tier_read_ms",
        "ssd_tier_critical_restore_ms",
        "ssd_tier_cpu_only_evicted_blocks",
        "ssd_tier_cpu_capacity_limited_miss_blocks",
        "ssd_tier_cpu_capacity_limited_recompute_ms",
        "ssd_tier_ssd_capacity_saved_blocks",
        "ssd_tier_ssd_capacity_benefit_ms",
        "ssd_tier_ssd_file_write_ms",
        "ssd_tier_ssd_file_read_ms",
        "ssd_tier_cpu_occupancy_ratio",
    ]
    summaries = []
    for case in cases:
        phase_by_name = {phase["name"]: phase["summary"] for phase in case["phases"]}
        if phase_name in phase_by_name:
            summaries.append(phase_by_name[phase_name])
    result = {}
    for key in keys:
        values = [
            phase_summary_value(summary, key)
            for summary in summaries
            if phase_summary_value(summary, key) is not None
        ]
        result[f"{key}_mean"] = round(statistics.mean(values), 4) if values else None
    return result


def phase_summary_value(summary: dict[str, Any], key: str) -> Any:
    if key in summary:
        return summary.get(key)
    if key.startswith("ssd_tier_"):
        ssd_key = key.removeprefix("ssd_tier_")
        ssd_summary = summary.get("ssd_tier", {})
        if ssd_key in ssd_summary:
            return ssd_summary.get(ssd_key)
        return ssd_summary.get(f"ssd_{ssd_key}")
    return summary.get(key)


def mean_v34_phase_metrics(
    cases: list[dict[str, Any]],
    phase_name: str,
) -> dict[str, Any]:
    metrics_items = []
    for case in cases:
        phase_by_name = {phase["name"]: phase["summary"] for phase in case["phases"]}
        if phase_name in phase_by_name and "v34_metrics" in phase_by_name[phase_name]:
            metrics_items.append(phase_by_name[phase_name]["v34_metrics"])
    return mean_v34_metrics(metrics_items)


def compare(candidate: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    ref_wall = reference["workflow_wall_ms"]
    cand_wall = candidate["workflow_wall_ms"]
    ref_gap_wall = reference.get("gap_normalized_workflow_wall_ms", ref_wall)
    cand_gap_wall = candidate.get("gap_normalized_workflow_wall_ms", cand_wall)
    ref_cpu_capacity_wall = reference.get(
        "cpu_capacity_adjusted_workflow_wall_ms",
        ref_wall,
    )
    cand_cpu_capacity_wall = candidate.get(
        "cpu_capacity_adjusted_workflow_wall_ms",
        cand_wall,
    )
    ref_gap_cpu_capacity_wall = reference.get(
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms",
        ref_cpu_capacity_wall,
    )
    cand_gap_cpu_capacity_wall = candidate.get(
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms",
        cand_cpu_capacity_wall,
    )
    ref_ssd_wall = reference.get("ssd_adjusted_workflow_wall_ms", ref_wall)
    cand_ssd_wall = candidate.get("ssd_adjusted_workflow_wall_ms", cand_wall)
    ref_gap_ssd_wall = reference.get(
        "gap_normalized_ssd_adjusted_workflow_wall_ms",
        ref_ssd_wall,
    )
    cand_gap_ssd_wall = candidate.get(
        "gap_normalized_ssd_adjusted_workflow_wall_ms",
        cand_ssd_wall,
    )
    ref_ssd_net_wall = reference.get("ssd_net_adjusted_workflow_wall_ms", ref_wall)
    cand_ssd_net_wall = candidate.get("ssd_net_adjusted_workflow_wall_ms", cand_wall)
    ref_gap_ssd_net_wall = reference.get(
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms",
        ref_ssd_net_wall,
    )
    cand_gap_ssd_net_wall = candidate.get(
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms",
        cand_ssd_net_wall,
    )
    ref_computed = reference["total_computed_prompt_tokens"]
    cand_computed = candidate["total_computed_prompt_tokens"]
    ref_rps = reference.get("workload_requests_per_second")
    cand_rps = candidate.get("workload_requests_per_second")
    ref_tps = reference.get("workload_tokens_per_second")
    cand_tps = candidate.get("workload_tokens_per_second")
    ref_cache_hit = reference["cache_hit_ratio"]
    cand_cache_hit = candidate["cache_hit_ratio"]
    ref_native_load_hits = reference.get("native_load_hit_tokens", 0) or 0
    cand_native_load_hits = candidate.get("native_load_hit_tokens", 0) or 0
    ref_prefetch_loaded = (
        reference.get("native_scheduler_prefetch_loaded_tokens", 0) or 0
    )
    cand_prefetch_loaded = (
        candidate.get("native_scheduler_prefetch_loaded_tokens", 0) or 0
    )
    ref_native_store_completed = reference.get("native_store_completed_keys", 0) or 0
    cand_native_store_completed = candidate.get("native_store_completed_keys", 0) or 0
    ref_native_load_completed = reference.get("native_load_completed_keys", 0) or 0
    cand_native_load_completed = candidate.get("native_load_completed_keys", 0) or 0
    return {
        "workflow_wall_ms_reference": ref_wall,
        "workflow_wall_ms_candidate": cand_wall,
        "workflow_wall_ms_delta": round(cand_wall - ref_wall, 3),
        "workflow_wall_speedup": round(ref_wall / cand_wall, 4) if cand_wall else None,
        "gap_normalized_workflow_wall_ms_reference": ref_gap_wall,
        "gap_normalized_workflow_wall_ms_candidate": cand_gap_wall,
        "gap_normalized_workflow_wall_speedup": round(
            ref_gap_wall / cand_gap_wall,
            4,
        )
        if cand_gap_wall
        else None,
        "cpu_capacity_adjusted_workflow_wall_ms_reference": ref_cpu_capacity_wall,
        "cpu_capacity_adjusted_workflow_wall_ms_candidate": cand_cpu_capacity_wall,
        "cpu_capacity_adjusted_workflow_wall_speedup": round(
            ref_cpu_capacity_wall / cand_cpu_capacity_wall,
            4,
        )
        if cand_cpu_capacity_wall
        else None,
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms_reference": (
            ref_gap_cpu_capacity_wall
        ),
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_ms_candidate": (
            cand_gap_cpu_capacity_wall
        ),
        "gap_normalized_cpu_capacity_adjusted_workflow_wall_speedup": round(
            ref_gap_cpu_capacity_wall / cand_gap_cpu_capacity_wall,
            4,
        )
        if cand_gap_cpu_capacity_wall
        else None,
        "ssd_adjusted_workflow_wall_ms_reference": ref_ssd_wall,
        "ssd_adjusted_workflow_wall_ms_candidate": cand_ssd_wall,
        "ssd_adjusted_workflow_wall_speedup": round(
            ref_ssd_wall / cand_ssd_wall,
            4,
        )
        if cand_ssd_wall
        else None,
        "gap_normalized_ssd_adjusted_workflow_wall_ms_reference": ref_gap_ssd_wall,
        "gap_normalized_ssd_adjusted_workflow_wall_ms_candidate": cand_gap_ssd_wall,
        "gap_normalized_ssd_adjusted_workflow_wall_speedup": round(
            ref_gap_ssd_wall / cand_gap_ssd_wall,
            4,
        )
        if cand_gap_ssd_wall
        else None,
        "ssd_net_adjusted_workflow_wall_ms_reference": ref_ssd_net_wall,
        "ssd_net_adjusted_workflow_wall_ms_candidate": cand_ssd_net_wall,
        "ssd_net_adjusted_workflow_wall_speedup": round(
            ref_ssd_net_wall / cand_ssd_net_wall,
            4,
        )
        if cand_ssd_net_wall
        else None,
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms_reference": (
            ref_gap_ssd_net_wall
        ),
        "gap_normalized_ssd_net_adjusted_workflow_wall_ms_candidate": (
            cand_gap_ssd_net_wall
        ),
        "gap_normalized_ssd_net_adjusted_workflow_wall_speedup": round(
            ref_gap_ssd_net_wall / cand_gap_ssd_net_wall,
            4,
        )
        if cand_gap_ssd_net_wall
        else None,
        "computed_prompt_tokens_reference": ref_computed,
        "computed_prompt_tokens_candidate": cand_computed,
        "computed_prompt_token_reduction": ref_computed - cand_computed,
        "cache_hit_ratio_reference": ref_cache_hit,
        "cache_hit_ratio_candidate": cand_cache_hit,
        "cache_hit_ratio_delta": round(cand_cache_hit - ref_cache_hit, 4),
        "native_load_hit_tokens_reference": ref_native_load_hits,
        "native_load_hit_tokens_candidate": cand_native_load_hits,
        "native_load_hit_tokens_delta": cand_native_load_hits - ref_native_load_hits,
        "prefetch_loaded_tokens_reference": ref_prefetch_loaded,
        "prefetch_loaded_tokens_candidate": cand_prefetch_loaded,
        "prefetch_loaded_tokens_delta": cand_prefetch_loaded - ref_prefetch_loaded,
        "native_store_completed_keys_reference": ref_native_store_completed,
        "native_store_completed_keys_candidate": cand_native_store_completed,
        "native_store_completed_keys_delta": (
            cand_native_store_completed - ref_native_store_completed
        ),
        "native_load_completed_keys_reference": ref_native_load_completed,
        "native_load_completed_keys_candidate": cand_native_load_completed,
        "native_load_completed_keys_delta": (
            cand_native_load_completed - ref_native_load_completed
        ),
        "requests_per_second_reference": ref_rps,
        "requests_per_second_candidate": cand_rps,
        "requests_per_second_speedup": round(cand_rps / ref_rps, 4)
        if ref_rps and cand_rps
        else None,
        "tokens_per_second_reference": ref_tps,
        "tokens_per_second_candidate": cand_tps,
        "tokens_per_second_speedup": round(cand_tps / ref_tps, 4)
        if ref_tps and cand_tps
        else None,
    }
