"""Summarize the single three-arm ACCL adaptive-headroom development block."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ml_ttl.p4z_ttft_development_summary import (
    _load_json,
    _load_jsonl,
    _mapping,
    _timing_breakdowns,
    telemetry_coverage,
)
from ml_ttl.p4z_workflow_metrics import summarize_workflow_baseline

SCHEMA_VERSION = "ml_ttl_p4z_adaptive_headroom_development_result_v1"
MATRIX_ID = "p4z_accl_adaptive_headroom_c512_dev_d2_v3"
REPEAT_BLOCK_ID = "D2"
CURRENT_ACCL_MODE = "accl-v5-action-c768"
ADAPTIVE_HEADROOM_MODE = "accl-v5-adaptive-headroom-c768"
CONTINUUM_MODE = "continuum-v6-c768"
MODES = (CURRENT_ACCL_MODE, ADAPTIVE_HEADROOM_MODE, CONTINUUM_MODE)
GPU_TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S.%f"
BACKBONE_NODES = frozenset(
    {
        "research_supervisor",
        "supervisor",
        "compress_research",
        "final_report_generation",
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _workflow_task_map(workflows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    mapping = {
        str(row.get("workflow_id") or ""): str(row.get("task_id") or "")
        for row in workflows
    }
    if "" in mapping or any(not value for value in mapping.values()):
        raise ValueError("workflow and task identifiers must be non-empty")
    if len(mapping) != len(workflows):
        raise ValueError("workflow identifiers must be unique")
    return mapping


def classify_computed_tokens(
    requests: Sequence[Mapping[str, Any]],
    coordinators: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    branches_by_workflow: dict[str, set[str]] = {}
    winners_by_workflow: dict[str, set[str]] = {}
    for coordinator in coordinators:
        workflow_id = str(coordinator.get("workflow_id") or "")
        branches_by_workflow[workflow_id] = {
            str(row.get("program_id") or "")
            for row in coordinator.get("branches") or ()
        } - {""}
        winners_by_workflow[workflow_id] = {
            str(value) for value in coordinator.get("selected_program_ids") or ()
        } - {""}

    buckets: dict[str, dict[str, int]] = defaultdict(
        lambda: {"request_count": 0, "computed_prompt_tokens": 0}
    )
    rows = []
    for request in requests:
        workflow_id = str(request.get("workflow_id") or "")
        program_id = str(request.get("program_id") or "")
        node = str(request.get("node") or "")
        branches = branches_by_workflow.get(workflow_id, set())
        winners = winners_by_workflow.get(workflow_id, set())
        if program_id in winners:
            path_class = "critical_winner_branch"
        elif program_id in branches:
            path_class = "off_critical_branch"
        elif node in BACKBONE_NODES:
            path_class = "critical_backbone_or_fan_in"
        else:
            path_class = "setup_or_unclassified"
        computed = int(request.get("computed_prompt_tokens", 0) or 0)
        if computed < 0:
            raise ValueError("computed_prompt_tokens must be non-negative")
        buckets[path_class]["request_count"] += 1
        buckets[path_class]["computed_prompt_tokens"] += computed
        rows.append(
            {
                "request_id": request.get("request_id"),
                "workflow_id": workflow_id,
                "program_id": program_id,
                "node": node,
                "path_class": path_class,
                "computed_prompt_tokens": computed,
            }
        )

    critical = sum(
        bucket["computed_prompt_tokens"]
        for name, bucket in buckets.items()
        if name.startswith("critical_")
    )
    off_critical = buckets["off_critical_branch"]["computed_prompt_tokens"]
    total = sum(bucket["computed_prompt_tokens"] for bucket in buckets.values())
    return {
        "classification_contract": (
            "frozen realized DAG: selected branch plus backbone/fan-in are critical; "
            "unselected branches are off-critical"
        ),
        "critical_computed_prompt_tokens": critical,
        "off_critical_computed_prompt_tokens": off_critical,
        "setup_or_unclassified_computed_prompt_tokens": buckets[
            "setup_or_unclassified"
        ]["computed_prompt_tokens"],
        "all_computed_prompt_tokens": total,
        "buckets": dict(sorted(buckets.items())),
        "rows": rows,
    }


def summarize_gpu_samples(path: Path, *, submitted_workflows: int) -> dict[str, Any]:
    if submitted_workflows <= 0:
        raise ValueError("submitted_workflows must be positive")
    samples = []
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw.strip():
            continue
        fields = [field.strip() for field in raw.split(",")]
        if len(fields) != 4:
            raise ValueError(f"{path}:{line_number} must have four CSV fields")
        timestamp = datetime.strptime(fields[0], GPU_TIMESTAMP_FORMAT).timestamp()
        utilization = float(fields[1])
        power_w = float(fields[2])
        memory_mib = float(fields[3])
        if (
            not all(
                math.isfinite(value)
                for value in (timestamp, utilization, power_w, memory_mib)
            )
            or not 0.0 <= utilization <= 100.0
        ):
            raise ValueError(f"{path}:{line_number} has invalid GPU telemetry")
        samples.append((timestamp, utilization, power_w, memory_mib))
    if len(samples) < 2:
        raise ValueError("GPU telemetry requires at least two samples")
    samples.sort()
    intervals = [right[0] - left[0] for left, right in zip(samples, samples[1:])]
    if any(interval <= 0.0 for interval in intervals):
        raise ValueError("GPU sample timestamps must be strictly increasing")
    tail_interval = statistics.median(intervals)
    durations = [*intervals, tail_interval]
    observation_s = sum(durations)
    gpu_equivalent_s = sum(
        duration * sample[1] / 100.0
        for duration, sample in zip(durations, samples, strict=True)
    )
    energy_j = sum(
        duration * sample[2]
        for duration, sample in zip(durations, samples, strict=True)
    )
    return {
        "sample_count": len(samples),
        "sample_interval_ms_median": 1000.0 * tail_interval,
        "observation_s": observation_s,
        "mean_gpu_utilization_percent": 100.0 * gpu_equivalent_s / observation_s,
        "gpu_equivalent_seconds": gpu_equivalent_s,
        "gpu_equivalent_seconds_per_workflow": (gpu_equivalent_s / submitted_workflows),
        "allocated_gpu_seconds_per_workflow": observation_s / submitted_workflows,
        "energy_j": energy_j,
        "energy_kwh": energy_j / 3_600_000.0,
        "energy_j_per_workflow": energy_j / submitted_workflows,
        "mean_power_w": energy_j / observation_s,
        "peak_memory_mib": max(sample[3] for sample in samples),
        "source": {"path": str(path.resolve()), "sha256": _sha256(path)},
    }


def _scheduler_service_summary(requests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    candidates = [
        (
            _finite(row.get("finish_mono"), "finish_mono"),
            _mapping(
                _mapping(row.get("response_kv_transfer_params")).get("continuum_stats")
            ),
            _mapping(
                _mapping(row.get("response_kv_transfer_params")).get(
                    "continuum_retained_block_ms_snapshot"
                )
            ),
        )
        for row in requests
        if row.get("finish_mono") is not None
        and _mapping(row.get("response_kv_transfer_params")).get("continuum_stats")
    ]
    if not candidates:
        raise ValueError("request telemetry has no scheduler stats")
    _, stats, retained = max(candidates, key=lambda row: row[0])
    steps = int(stats.get("schedule_steps", 0) or 0)
    if steps <= 0:
        raise ValueError("scheduler stats have no schedule steps")
    return {
        "schedule_steps": steps,
        "active_sequences_mean": float(stats["schedule_active_sequences_sum"]) / steps,
        "active_sequences_max": int(stats["schedule_active_sequences_max"]),
        "active_sequence_occupancy_mean": float(
            stats["schedule_active_sequence_occupancy_sum"]
        )
        / steps,
        "scheduled_sequences_mean": float(stats["schedule_scheduled_sequences_sum"])
        / steps,
        "scheduled_sequences_max": int(stats["schedule_scheduled_sequences_max"]),
        "batch_tokens_mean": float(stats["schedule_batch_tokens_sum"]) / steps,
        "batch_tokens_max": int(stats["schedule_batch_tokens_max"]),
        "batch_token_occupancy_mean": float(stats["schedule_batch_token_occupancy_sum"])
        / steps,
        "admission_probe_overhead_ms": float(
            stats.get("hard_admission_probe_duration_ns", 0)
        )
        / 1_000_000.0,
        "adaptive_headroom_events": int(
            stats.get("hard_admission_adaptive_headroom_events", 0)
        ),
        "adaptive_headroom_extra_leases": int(
            stats.get("hard_admission_adaptive_headroom_extra_leases", 0)
        ),
        "adaptive_headroom_extra_blocks": int(
            stats.get("hard_admission_adaptive_headroom_extra_blocks", 0)
        ),
        "ranked_fallback_events": int(
            stats.get("hard_admission_ranked_fallback_events", 0)
        ),
        "ranked_fallback_leases": int(
            stats.get("hard_admission_ranked_fallback_leases", 0)
        ),
        "ranked_fallback_reclaimed_blocks": int(
            stats.get("hard_admission_ranked_fallback_reclaimed_blocks", 0)
        ),
        "ranked_fallback_evaluations": int(
            stats.get("hard_admission_ranked_fallback_evaluations", 0)
        ),
        "ranked_fallback_overshoot_blocks": int(
            stats.get("hard_admission_ranked_fallback_overshoot_blocks", 0)
        ),
        "retained_block_ms": dict(retained),
    }


def _stage_timing(
    requests: Sequence[Mapping[str, Any]],
    tool_events: Sequence[Mapping[str, Any]],
    workflow_tasks: Mapping[str, str],
) -> dict[str, Any]:
    by_workflow_node: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in requests:
        by_workflow_node[str(row["workflow_id"])][str(row["node"])].append(row)

    tool_pairs: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for event in tool_events:
        tool_pairs[str(event.get("run_id") or "")][str(event.get("event") or "")] = (
            event
        )
    tool_by_workflow: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pair in tool_pairs.values():
        if set(pair) != {"tool_start", "tool_end"}:
            continue
        start = pair["tool_start"]
        end = pair["tool_end"]
        duration_ms = 1000.0 * (
            _finite(end.get("mono"), "tool_end.mono")
            - _finite(start.get("mono"), "tool_start.mono")
        )
        tool_by_workflow[str(start.get("workflow_id") or "")][
            str(start.get("tool_name") or "")
        ].append(duration_ms)

    return {
        "request_stage_by_node": {
            workflow_id: {
                node: {
                    "request_count": len(rows),
                    "wall_ms_sum": sum(float(row["wall_ms"]) for row in rows),
                    "admission_wait_ms_sum": sum(
                        float(row["admission_wait_ms"]) for row in rows
                    ),
                    "ttft_ms_sum": sum(float(row["ttft_ms"]) for row in rows),
                    "decode_ms_sum": sum(float(row["decode_ms"]) for row in rows),
                }
                for node, rows in sorted(node_rows.items())
            }
            for workflow_id, node_rows in sorted(by_workflow_node.items())
        },
        "tool_stage": {
            workflow_id: {
                tool: {
                    "call_count": len(values),
                    "wall_ms_sum": sum(values),
                    "wall_ms_mean": statistics.fmean(values),
                }
                for tool, values in sorted(tool_rows.items())
            }
            for workflow_id, tool_rows in sorted(tool_by_workflow.items())
        },
        "workflow_task_map": workflow_tasks,
    }


def _action_lineage_summary(
    decision: Mapping[str, Any],
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    target = _mapping(decision.get("target_probe"))
    extra_ids = {
        str(value) for value in target.get("adaptive_headroom_extra_lease_ids") or ()
    }
    winner_ids = {
        str(value) for value in target.get("winner_candidate_lease_ids") or ()
    }
    fanin_ids = {
        str(value) for value in target.get("fanout_join_candidate_lease_ids") or ()
    }
    critical_ids = winner_ids | fanin_ids
    lease_program_turn = _mapping(target.get("lease_program_turn"))
    pruned_programs = {str(value) for value in target.get("pruned_program_ids") or ()}
    extra_programs = {
        str(_mapping(lease_program_turn.get(lease_id)).get("program_id") or "")
        for lease_id in extra_ids
    } - {""}
    extra_critical = sorted(extra_ids & critical_ids)
    extra_pruned_branch = sorted(
        lease_id
        for lease_id in extra_ids
        if str(_mapping(lease_program_turn.get(lease_id)).get("program_id") or "")
        in pruned_programs
    )
    action_ids = {
        str(row.get("action_id") or "") for row in actions if row.get("action_id")
    }
    victim_ids = {
        str(value)
        for row in actions
        for value in row.get("owner_victim_generation_ids") or ()
    }
    victim = _mapping(decision.get("victim_accounting"))
    return {
        "raw_action_row_count": len(actions),
        "unique_action_count": len(action_ids),
        "unique_owner_victim_generation_count": len(victim_ids),
        "decision_actual_victim_count": int(
            victim.get("actual_victim_count", len(victim_ids)) or 0
        ),
        "decision_actual_reclaimed_blocks": int(
            victim.get("actual_reclaimed_blocks", 0) or 0
        ),
        "adaptive_extra_lease_ids": sorted(extra_ids),
        "adaptive_extra_program_ids": sorted(extra_programs),
        "adaptive_extra_critical_lease_ids": extra_critical,
        "adaptive_extra_pruned_branch_lease_ids": extra_pruned_branch,
        "adaptive_extra_is_low_value_off_critical": bool(extra_ids)
        and not extra_critical
        and len(extra_pruned_branch) == len(extra_ids),
        "decision_precedes_final_topk": target.get("decision_precedes_final_topk"),
        "lineage_contract": (
            "winner or fanout-join candidates are critical; a low-value extra "
            "victim must be a pruned branch and disjoint from critical candidates"
        ),
    }


def summarize_cell(
    cell_dir: Path,
    *,
    expected_mode: str,
    gpu_samples: Path,
    slo_jct_ms: float,
) -> dict[str, Any]:
    result = _load_json(cell_dir / "result.json")
    requests = _load_jsonl(cell_dir / "requests.jsonl")
    workflows = _load_jsonl(cell_dir / "workflows.jsonl")
    sessions = _load_jsonl(cell_dir / "sessions.jsonl")
    actions = _load_jsonl(cell_dir / "actions.jsonl")
    tools = _load_jsonl(cell_dir / "tool_events.jsonl")
    if (
        result.get("mode") != expected_mode
        or result.get("matrix_id") != MATRIX_ID
        or result.get("repeat_block_id") != REPEAT_BLOCK_ID
    ):
        raise ValueError(f"{cell_dir} does not match the frozen D2 cell identity")
    workflow_tasks = _workflow_task_map(workflows)
    baseline = summarize_workflow_baseline(
        requests,
        workflows,
        sessions,
        slo_jct_ms=slo_jct_ms,
        acted_pressure_rows=(),
    )
    decision = _mapping(result.get("decision"))
    false_checks = sorted(
        str(key)
        for key, value in _mapping(decision.get("checks")).items()
        if value is False
    )
    source_names = (
        "result.json",
        "requests.jsonl",
        "workflows.jsonl",
        "sessions.jsonl",
        "actions.jsonl",
        "tool_events.jsonl",
    )
    return {
        "identity": {
            "mode": expected_mode,
            "arm_key": result.get("arm_key"),
            "arm_position": result.get("arm_position"),
        },
        "raw_status": decision.get("status"),
        "raw_passed": decision.get("passed"),
        "raw_false_checks": false_checks,
        "analysis_status": (
            "VALID_WITH_NONBLOCKING_TERMINAL_MISSING"
            if false_checks == ["hard_continuation_state_not_missing"]
            else decision.get("status")
        ),
        "workflow_metrics": baseline,
        "request_timing": _timing_breakdowns(requests, workflow_tasks),
        "telemetry_coverage": telemetry_coverage(requests),
        "computed_tokens_by_path": classify_computed_tokens(
            requests, result.get("coordinators") or ()
        ),
        "scheduler_service": _scheduler_service_summary(requests),
        "gpu": summarize_gpu_samples(
            gpu_samples,
            submitted_workflows=int(baseline["workflows"]["submitted"]),
        ),
        "workflow_stage_timing": _stage_timing(requests, tools, workflow_tasks),
        "action_lineage": _action_lineage_summary(decision, actions),
        "source_artifacts": {
            name: {
                "path": str((cell_dir / name).resolve()),
                "sha256": _sha256(cell_dir / name),
            }
            for name in source_names
        },
    }


def _point(cell: Mapping[str, Any]) -> dict[str, float]:
    baseline = _mapping(cell["workflow_metrics"])
    workflows = _mapping(baseline["workflows"])
    sessions = _mapping(baseline["sessions"])
    return {
        "failure_inclusive_mean_jct_ms": float(
            workflows["failure_inclusive_jct_ms_mean"]
        ),
        "failure_inclusive_p95_jct_ms": float(
            workflows["failure_inclusive_jct_ms_p95"]
        ),
        "throughput_workflows_per_s": float(sessions["throughput_workflows_per_s"]),
        "slo_goodput_workflows_per_s": float(sessions["slo_goodput_workflows_per_s"]),
    }


def _pairwise(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    left_point = _point(left)
    right_point = _point(right)
    return {
        metric: {
            "left": left_point[metric],
            "right": right_point[metric],
            "left_minus_right": left_point[metric] - right_point[metric],
            "percent_delta_vs_right": (
                100.0 * (left_point[metric] - right_point[metric]) / right_point[metric]
                if right_point[metric] != 0.0
                else None
            ),
        }
        for metric in left_point
    }


def _diagnosis(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    current = cells[CURRENT_ACCL_MODE]
    adaptive = cells[ADAPTIVE_HEADROOM_MODE]
    continuum = cells[CONTINUUM_MODE]
    current_point = _point(current)
    adaptive_point = _point(adaptive)
    continuum_point = _point(continuum)
    current_tokens = _mapping(current["computed_tokens_by_path"])
    adaptive_tokens = _mapping(adaptive["computed_tokens_by_path"])
    adaptive_service = _mapping(adaptive["scheduler_service"])
    adaptive_lineage = _mapping(adaptive["action_lineage"])

    extra_compute = int(adaptive_tokens["all_computed_prompt_tokens"]) > int(
        current_tokens["all_computed_prompt_tokens"]
    )
    extra_off_critical_compute = int(
        adaptive_tokens["off_critical_computed_prompt_tokens"]
    ) > int(current_tokens["off_critical_computed_prompt_tokens"])
    extra_critical_compute = int(
        adaptive_tokens["critical_computed_prompt_tokens"]
    ) > int(current_tokens["critical_computed_prompt_tokens"])
    treatment_applied = int(adaptive_service["adaptive_headroom_events"]) > 0
    low_value_lineage_contrast = (
        adaptive_lineage.get("adaptive_extra_is_low_value_off_critical") is True
    )
    critical_extra_victim = bool(
        adaptive_lineage.get("adaptive_extra_critical_lease_ids")
    )
    e2e_improved = (
        adaptive_point["failure_inclusive_mean_jct_ms"]
        < current_point["failure_inclusive_mean_jct_ms"]
        and adaptive_point["failure_inclusive_p95_jct_ms"]
        < current_point["failure_inclusive_p95_jct_ms"]
        and adaptive_point["slo_goodput_workflows_per_s"]
        > current_point["slo_goodput_workflows_per_s"]
        and adaptive_point["throughput_workflows_per_s"]
        > current_point["throughput_workflows_per_s"]
    )
    any_e2e_improved = (
        adaptive_point["failure_inclusive_mean_jct_ms"]
        < current_point["failure_inclusive_mean_jct_ms"]
        or adaptive_point["failure_inclusive_p95_jct_ms"]
        < current_point["failure_inclusive_p95_jct_ms"]
        or adaptive_point["slo_goodput_workflows_per_s"]
        > current_point["slo_goodput_workflows_per_s"]
        or adaptive_point["throughput_workflows_per_s"]
        > current_point["throughput_workflows_per_s"]
    )
    current_best = (
        current_point["failure_inclusive_mean_jct_ms"]
        <= min(
            adaptive_point["failure_inclusive_mean_jct_ms"],
            continuum_point["failure_inclusive_mean_jct_ms"],
        )
        and current_point["failure_inclusive_p95_jct_ms"]
        <= min(
            adaptive_point["failure_inclusive_p95_jct_ms"],
            continuum_point["failure_inclusive_p95_jct_ms"],
        )
        and current_point["slo_goodput_workflows_per_s"]
        >= max(
            adaptive_point["slo_goodput_workflows_per_s"],
            continuum_point["slo_goodput_workflows_per_s"],
        )
        and current_point["throughput_workflows_per_s"]
        >= max(
            adaptive_point["throughput_workflows_per_s"],
            continuum_point["throughput_workflows_per_s"],
        )
    )

    if not treatment_applied:
        branch = "no_adaptive_headroom_treatment_contrast"
    elif critical_extra_victim or not low_value_lineage_contrast:
        branch = "headroom_treatment_without_low_value_live_victim_contrast"
    elif extra_off_critical_compute and e2e_improved:
        branch = "release_budget_missing_mechanism_supported"
    elif treatment_applied and extra_compute and not any_e2e_improved:
        branch = (
            "bounded_headroom_action_cost_or_scheduler_bottleneck"
            if extra_critical_compute
            else "scheduler_batching_or_workload_sync_bottleneck_supported"
        )
    elif current_best:
        branch = "current_accl_best_verify_on_new_workflows"
    else:
        branch = "mixed_development_signal"
    return {
        "branch": branch,
        "treatment_applied": treatment_applied,
        "release_budget_inference_eligible": (
            treatment_applied and low_value_lineage_contrast
        ),
        "low_value_lineage_contrast": low_value_lineage_contrast,
        "critical_extra_victim": critical_extra_victim,
        "extra_compute": extra_compute,
        "extra_off_critical_compute": extra_off_critical_compute,
        "aggregate_token_deltas_are_causal_victim_evidence": False,
        "extra_critical_compute": extra_critical_compute,
        "all_required_end_to_end_metrics_improved": e2e_improved,
        "any_required_end_to_end_metric_improved": any_e2e_improved,
        "current_accl_best_across_three_arms": current_best,
        "next_step": (
            "run the preregistered new real multi-workflow prospective experiment; "
            "do not modify the frozen v5 score"
        ),
    }


def _resource_budget(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    total_gpu_hours = (
        sum(float(cell["gpu"]["observation_s"]) for cell in cells.values()) / 3600.0
    )
    total_energy_kwh = sum(float(cell["gpu"]["energy_kwh"]) for cell in cells.values())
    amplifications = {
        mode: float(cell["workflow_metrics"]["compute_amplification"]["ratio"])
        for mode, cell in cells.items()
    }
    current_gpu = float(
        cells[CURRENT_ACCL_MODE]["gpu"]["gpu_equivalent_seconds_per_workflow"]
    )
    adaptive_gpu = float(
        cells[ADAPTIVE_HEADROOM_MODE]["gpu"]["gpu_equivalent_seconds_per_workflow"]
    )
    current_energy = float(cells[CURRENT_ACCL_MODE]["gpu"]["energy_j_per_workflow"])
    adaptive_energy = float(
        cells[ADAPTIVE_HEADROOM_MODE]["gpu"]["energy_j_per_workflow"]
    )
    checks = {
        "total_gpu_hours_within_0_5": total_gpu_hours <= 0.5,
        "total_energy_kwh_within_0_25": total_energy_kwh <= 0.25,
        "compute_amplification_each_within_0_60": all(
            value <= 0.60 for value in amplifications.values()
        ),
        "adaptive_gpu_seconds_per_workflow_within_1_5x_current": (
            current_gpu > 0.0 and adaptive_gpu <= 1.5 * current_gpu
        ),
        "adaptive_energy_per_workflow_within_1_5x_current": (
            current_energy > 0.0 and adaptive_energy <= 1.5 * current_energy
        ),
    }
    return {
        "acceptable": all(checks.values()),
        "computed_token_direction_is_a_gate": False,
        "checks": checks,
        "observed": {
            "total_gpu_hours": total_gpu_hours,
            "total_energy_kwh": total_energy_kwh,
            "compute_amplification": amplifications,
            "adaptive_vs_current_gpu_seconds_per_workflow_ratio": (
                adaptive_gpu / current_gpu if current_gpu else None
            ),
            "adaptive_vs_current_energy_per_workflow_ratio": (
                adaptive_energy / current_energy if current_energy else None
            ),
        },
    }


def build_summary(
    *,
    manifest_path: Path,
    cell_dirs: Mapping[str, Path],
    gpu_samples: Mapping[str, Path],
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("matrix_id") != MATRIX_ID:
        raise ValueError("manifest does not match D2")
    if tuple(cell_dirs) != MODES or set(gpu_samples) != set(MODES):
        raise ValueError("D2 summary requires the three frozen arms")
    slo_jct_ms = _finite(manifest.get("slo_jct_ms"), "slo_jct_ms")
    cells = {
        mode: summarize_cell(
            cell_dirs[mode],
            expected_mode=mode,
            gpu_samples=gpu_samples[mode],
            slo_jct_ms=slo_jct_ms,
        )
        for mode in MODES
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": MATRIX_ID,
        "repeat_block_id": REPEAT_BLOCK_ID,
        "study_role": "bounded_development",
        "claim_boundary": "development_only_no_paper_system_claim",
        "mainline_question": manifest.get("research_question"),
        "selector_score_frozen": manifest.get("selector_score_frozen") is True,
        "computed_token_success_direction": None,
        "manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": _sha256(manifest_path),
        },
        "cells": cells,
        "pairwise": {
            "adaptive_vs_current": _pairwise(
                cells[ADAPTIVE_HEADROOM_MODE], cells[CURRENT_ACCL_MODE]
            ),
            "current_vs_continuum": _pairwise(
                cells[CURRENT_ACCL_MODE], cells[CONTINUUM_MODE]
            ),
            "adaptive_vs_continuum": _pairwise(
                cells[ADAPTIVE_HEADROOM_MODE], cells[CONTINUUM_MODE]
            ),
        },
        "resource_budget": _resource_budget(cells),
        "diagnosis": _diagnosis(cells),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    for mode in MODES:
        key = mode.replace("-", "_")
        parser.add_argument(
            f"--{mode}-dir", dest=f"{key}_dir", type=Path, required=True
        )
        parser.add_argument(
            f"--{mode}-gpu-samples",
            dest=f"{key}_gpu_samples",
            type=Path,
            required=True,
        )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    cell_dirs = {mode: getattr(args, f"{mode.replace('-', '_')}_dir") for mode in MODES}
    gpu_samples = {
        mode: getattr(args, f"{mode.replace('-', '_')}_gpu_samples") for mode in MODES
    }
    payload = build_summary(
        manifest_path=args.manifest,
        cell_dirs=cell_dirs,
        gpu_samples=gpu_samples,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256(args.output),
                "diagnosis": payload["diagnosis"]["branch"],
                "resource_cost_acceptable": payload["resource_budget"]["acceptable"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
