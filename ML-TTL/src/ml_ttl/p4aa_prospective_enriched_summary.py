"""Build the enriched summary for the completed P4aa prospective matrix."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl import p4aa_prospective_workload as workload
from ml_ttl.p4aa_prospective_exposure import (
    SCHEMA_VERSION as EXPOSURE_SCHEMA_VERSION,
)
from ml_ttl.p4aa_prospective_exposure import (
    audit_cell,
)
from ml_ttl.p4z_adaptive_headroom_development_summary import (
    _scheduler_service_summary,
    _stage_timing,
    _workflow_task_map,
    classify_computed_tokens,
    summarize_gpu_samples,
)
from ml_ttl.p4z_baseline_matrix_summary import (
    aggregate_matrix,
    discover_formal_cells,
)
from ml_ttl.p4z_ttft_development_summary import (
    TIMING_FIELDS,
    _load_json,
    _load_jsonl,
    _timing_breakdowns,
    telemetry_coverage,
)

SCHEMA_VERSION = "ml_ttl_p4aa_prospective_enriched_result_v1"
RESOURCE_BUDGET_KEYS = (
    "compute_amplification_max",
    "energy_per_workflow_relative_to_fixed_max",
    "gpu_seconds_per_workflow_relative_to_fixed_max",
    "total_energy_kwh_max",
    "total_gpu_hours_max",
)
TIMING_MEAN_FIELDS = (
    "mean_wall_ms",
    "mean_admission_wait_ms",
    "mean_ttft_ms",
    "mean_decode_ms",
    "mean_request_tpot_ms",
)
SERVICE_MEAN_FIELDS = (
    "active_sequences_mean",
    "active_sequence_occupancy_mean",
    "scheduled_sequences_mean",
    "batch_tokens_mean",
    "batch_token_occupancy_mean",
)
SERVICE_MAX_FIELDS = (
    "active_sequences_max",
    "scheduled_sequences_max",
    "batch_tokens_max",
)


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _mapping(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be an object")
    return value


def _timing_ready(row: Mapping[str, Any]) -> bool:
    return all(row.get(field) is not None for field in TIMING_FIELDS)


def _observed_timing(
    requests: Sequence[Mapping[str, Any]],
    workflow_tasks: Mapping[str, str],
) -> dict[str, Any]:
    coverage = telemetry_coverage(requests)
    observed = [row for row in requests if _timing_ready(row)]
    return {
        "coverage": coverage,
        "observed_request_count": len(observed),
        "summary": _timing_breakdowns(observed, workflow_tasks) if observed else None,
    }


def _observed_stage_timing(
    requests: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    workflow_tasks: Mapping[str, str],
) -> dict[str, Any]:
    fields = ("wall_ms", "admission_wait_ms", "ttft_ms", "decode_ms")
    observed = [
        row for row in requests if all(row.get(field) is not None for field in fields)
    ]
    summary = _stage_timing(observed, tools, workflow_tasks)
    summary["request_stage_telemetry"] = {
        "observed_request_count": len(observed),
        "missing_request_count": len(requests) - len(observed),
    }
    return summary


def _token_summary(
    requests: Sequence[Mapping[str, Any]],
    coordinators: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    summary = classify_computed_tokens(requests, coordinators)
    summary.pop("rows")
    missing = sum(row.get("computed_prompt_tokens") is None for row in requests)
    summary["telemetry_complete"] = missing == 0
    summary["telemetry_missing_count"] = missing
    return summary


def _gpu_sample_path(
    gpu_log_root: Path,
    expected: Mapping[str, Any],
) -> Path:
    return gpu_log_root / (
        f"{expected['repeat_block_id']}_p{expected['arm_position']}_"
        f"{expected['mode']}_gpu_samples.csv"
    )


def _exposure_summary(
    cell_dir: Path,
    expected: Mapping[str, Any],
) -> dict[str, Any]:
    path = cell_dir / "prospective_exposure_audit.json"
    if path.is_file():
        audit = _load_json(path)
        source = {"kind": "saved_audit", "path": str(path.resolve())}
    else:
        audit = audit_cell(cell_dir)
        source = {"kind": "derived_in_memory", "path": None}
    if audit.get("schema_version") != EXPOSURE_SCHEMA_VERSION:
        raise ValueError(f"{cell_dir} has an invalid prospective exposure schema")
    identity = _mapping(audit.get("identity"), f"{cell_dir} exposure identity")
    for field in ("matrix_id", "repeat_block_id", "arm_key", "mode"):
        if identity.get(field) != expected[field]:
            raise ValueError(f"{cell_dir} exposure identity mismatch: {field}")
    if audit.get("offline_diagnostic_only") is not True:
        raise ValueError(f"{cell_dir} exposure audit must be diagnostic only")
    if audit.get("affects_cell_validity") is not False:
        raise ValueError(f"{cell_dir} exposure audit cannot alter endpoint validity")

    actions = audit.get("actions") or ()
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise TypeError(f"{cell_dir} exposure actions must be an array")
    action_rows = [
        _mapping(action, f"{cell_dir} exposure action") for action in actions
    ]
    reasons = Counter(
        str(reason)
        for action in action_rows
        for reason in action.get("nonqualifying_reasons") or ()
    )
    check_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"true": 0, "false": 0}
    )
    for action in action_rows:
        checks = _mapping(action.get("checks"), "checks")
        for name, passed in checks.items():
            if passed is True:
                check_counts[str(name)]["true"] += 1
            elif passed is False:
                check_counts[str(name)]["false"] += 1
    low_value_recompute_rows = [
        _mapping(row, "low-value live recompute evidence")
        for action in action_rows
        for row in action.get("low_value_live_recompute_evidence") or ()
    ]
    qualifying_rows = [
        action
        for action in action_rows
        if action.get("meets_mainline_exposure") is True
    ]
    return {
        "status": audit.get("status"),
        "applied_action_count": int(audit.get("applied_action_count", 0)),
        "auditable_action_count": int(audit.get("auditable_action_count", 0)),
        "qualifying_action_count": int(audit.get("qualifying_action_count", 0)),
        "qualifying_action_ids": list(audit.get("qualifying_action_ids") or ()),
        "actions_with_protected_critical_count": sum(
            bool(action.get("protected_critical_lease_ids")) for action in action_rows
        ),
        "actions_with_released_critical_count": sum(
            bool(action.get("released_critical_lease_ids")) for action in action_rows
        ),
        "qualifying_actions_with_protected_critical_count": sum(
            bool(action.get("protected_critical_lease_ids"))
            for action in qualifying_rows
        ),
        "qualifying_actions_without_released_critical_count": sum(
            not bool(action.get("released_critical_lease_ids"))
            for action in qualifying_rows
        ),
        "low_value_live_recompute_event_count": len(low_value_recompute_rows),
        "low_value_live_recompute_computed_prompt_tokens": sum(
            int(row.get("computed_prompt_tokens", 0))
            for row in low_value_recompute_rows
        ),
        "nonqualifying_reason_counts": dict(sorted(reasons.items())),
        "action_check_counts": dict(sorted(check_counts.items())),
        "source": source,
    }


def summarize_cell(
    cell_dir: Path,
    *,
    expected: Mapping[str, Any],
    endpoint: Mapping[str, Any],
    gpu_sample_path: Path,
    candidate_arm: str,
) -> dict[str, Any]:
    result_path = cell_dir / "result.json"
    request_path = cell_dir / "requests.jsonl"
    workflow_path = cell_dir / "workflows.jsonl"
    tool_path = cell_dir / "tool_events.jsonl"
    result = _load_json(result_path)
    requests = _load_jsonl(request_path)
    workflows = _load_jsonl(workflow_path)
    tools = _load_jsonl(tool_path)
    for field in (
        "matrix_id",
        "repeat_block_id",
        "arm_key",
        "mode",
        "arm_position",
    ):
        if result.get(field) != expected[field]:
            raise ValueError(f"{cell_dir} identity mismatch: {field}")
    workflow_tasks = _workflow_task_map(workflows)
    coordinators = result.get("coordinators") or ()
    if isinstance(coordinators, (str, bytes)) or not isinstance(coordinators, Sequence):
        raise TypeError(f"{cell_dir} coordinators must be an array")

    return {
        "identity": {
            field: expected[field]
            for field in (
                "matrix_id",
                "repeat_block_id",
                "arm_key",
                "mode",
                "arm_position",
                "order_id",
            )
        },
        "failure_inclusive_endpoints": endpoint,
        "computed_tokens_by_path": _token_summary(requests, coordinators),
        "request_timing": _observed_timing(requests, workflow_tasks),
        "scheduler_service": _scheduler_service_summary(requests),
        "gpu": summarize_gpu_samples(
            gpu_sample_path,
            submitted_workflows=len(workflows),
        ),
        "workflow_stage_times": _observed_stage_timing(requests, tools, workflow_tasks),
        "candidate_exposure": (
            _exposure_summary(cell_dir, expected)
            if expected["arm_key"] == candidate_arm
            else None
        ),
        "source_artifacts": {
            path.name: {"path": str(path.resolve())}
            for path in (result_path, request_path, workflow_path, tool_path)
        },
    }


def _aggregate_coverage(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fields: dict[str, dict[str, int]] = defaultdict(
        lambda: {"present_count": 0, "missing_count": 0}
    )
    request_count = 0
    for cell in cells:
        coverage = _mapping(
            _mapping(cell["request_timing"], "request_timing").get("coverage"),
            "timing coverage",
        )
        request_count += int(coverage["request_count"])
        for field, row in _mapping(coverage.get("fields"), "coverage fields").items():
            item = _mapping(row, f"coverage.{field}")
            fields[str(field)]["present_count"] += int(item["present_count"])
            fields[str(field)]["missing_count"] += int(item["missing_count"])
    rendered = {
        name: {
            **counts,
            "coverage_fraction": (
                counts["present_count"] / request_count if request_count else None
            ),
        }
        for name, counts in sorted(fields.items())
    }
    return {
        "request_count": request_count,
        "fields": rendered,
        "complete": all(row["missing_count"] == 0 for row in rendered.values()),
    }


def _aggregate_timing(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [
        _mapping(
            _mapping(
                _mapping(cell["request_timing"], "request_timing").get("summary"),
                "timing summary",
            ).get("overall"),
            "timing overall",
        )
        for cell in cells
        if _mapping(cell["request_timing"], "request_timing").get("summary") is not None
    ]
    request_count = sum(int(row["request_count"]) for row in rows)
    transitions = sum(int(row["decode_transition_tokens"]) for row in rows)
    decode_ms = sum(
        float(row["mean_decode_ms"]) * int(row["request_count"]) for row in rows
    )
    union_span_ms = sum(float(row["decode_union_span_ms"]) for row in rows)
    result: dict[str, Any] = {
        "request_count": request_count,
        "telemetry_coverage": _aggregate_coverage(cells),
    }
    for field in TIMING_MEAN_FIELDS:
        result[field] = (
            sum(float(row[field]) * int(row["request_count"]) for row in rows)
            / request_count
            if request_count
            else None
        )
    result.update(
        {
            "weighted_tpot_ms": decode_ms / transitions if transitions else None,
            "total_output_tokens": sum(int(row["total_output_tokens"]) for row in rows),
            "total_computed_prompt_tokens": sum(
                int(row["total_computed_prompt_tokens"]) for row in rows
            ),
            "decode_union_span_ms_sum": union_span_ms,
            "decode_transition_tokens": transitions,
            "aggregate_decode_throughput_tps": (
                1000.0 * transitions / union_span_ms if union_span_ms else None
            ),
        }
    )
    return result


def _aggregate_scheduler(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    services = [
        _mapping(cell["scheduler_service"], "scheduler_service") for cell in cells
    ]
    steps = sum(int(row["schedule_steps"]) for row in services)
    retained: dict[str, float] = defaultdict(float)
    for row in services:
        for name, value in _mapping(
            row.get("retained_block_ms"), "retained_block_ms"
        ).items():
            retained[str(name)] += float(value)
    result: dict[str, Any] = {
        "schedule_steps": steps,
        "retained_block_ms": dict(sorted(retained.items())),
        "admission_probe_overhead_ms": sum(
            float(row["admission_probe_overhead_ms"]) for row in services
        ),
        "adaptive_headroom_events": sum(
            int(row["adaptive_headroom_events"]) for row in services
        ),
        "adaptive_headroom_extra_leases": sum(
            int(row["adaptive_headroom_extra_leases"]) for row in services
        ),
        "adaptive_headroom_extra_blocks": sum(
            int(row["adaptive_headroom_extra_blocks"]) for row in services
        ),
        "ranked_fallback_events": sum(
            int(row.get("ranked_fallback_events", 0)) for row in services
        ),
        "ranked_fallback_leases": sum(
            int(row.get("ranked_fallback_leases", 0)) for row in services
        ),
        "ranked_fallback_reclaimed_blocks": sum(
            int(row.get("ranked_fallback_reclaimed_blocks", 0))
            for row in services
        ),
        "ranked_fallback_evaluations": sum(
            int(row.get("ranked_fallback_evaluations", 0)) for row in services
        ),
        "ranked_fallback_overshoot_blocks": sum(
            int(row.get("ranked_fallback_overshoot_blocks", 0))
            for row in services
        ),
    }
    for field in SERVICE_MEAN_FIELDS:
        result[field] = (
            sum(float(row[field]) * int(row["schedule_steps"]) for row in services)
            / steps
            if steps
            else None
        )
    for field in SERVICE_MAX_FIELDS:
        result[field] = max(int(row[field]) for row in services)
    return result


def _aggregate_gpu(
    cells: Sequence[Mapping[str, Any]],
    *,
    submitted_workflows: int,
) -> dict[str, Any]:
    rows = [_mapping(cell["gpu"], "gpu") for cell in cells]
    observation_s = sum(float(row["observation_s"]) for row in rows)
    gpu_seconds = sum(float(row["gpu_equivalent_seconds"]) for row in rows)
    energy_j = sum(float(row["energy_j"]) for row in rows)
    return {
        "sample_count": sum(int(row["sample_count"]) for row in rows),
        "observation_s": observation_s,
        "mean_gpu_utilization_percent": (
            100.0 * gpu_seconds / observation_s if observation_s else None
        ),
        "gpu_equivalent_seconds": gpu_seconds,
        "gpu_equivalent_seconds_per_workflow": (
            gpu_seconds / submitted_workflows if submitted_workflows else None
        ),
        "allocated_gpu_seconds_per_workflow": (
            observation_s / submitted_workflows if submitted_workflows else None
        ),
        "energy_j": energy_j,
        "energy_kwh": energy_j / 3_600_000.0,
        "energy_j_per_workflow": (
            energy_j / submitted_workflows if submitted_workflows else None
        ),
        "mean_power_w": energy_j / observation_s if observation_s else None,
        "peak_memory_mib": max(float(row["peak_memory_mib"]) for row in rows),
    }


def _aggregate_tokens(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = [
        _mapping(cell["computed_tokens_by_path"], "computed_tokens_by_path")
        for cell in cells
    ]
    fields = (
        "critical_computed_prompt_tokens",
        "off_critical_computed_prompt_tokens",
        "setup_or_unclassified_computed_prompt_tokens",
        "all_computed_prompt_tokens",
        "telemetry_missing_count",
    )
    result = {field: sum(int(row[field]) for row in rows) for field in fields}
    result["telemetry_complete"] = all(
        row["telemetry_complete"] is True for row in rows
    )
    return result


def _aggregate_stage_times(cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    request_rows: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "request_count": 0,
                "wall_ms_sum": 0.0,
                "admission_wait_ms_sum": 0.0,
                "ttft_ms_sum": 0.0,
                "decode_ms_sum": 0.0,
            }
        )
    )
    tool_rows: dict[str, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(lambda: {"call_count": 0, "wall_ms_sum": 0.0})
    )
    for cell in cells:
        stage = _mapping(cell["workflow_stage_times"], "workflow_stage_times")
        task_map = _mapping(stage.get("workflow_task_map"), "workflow_task_map")
        for workflow_id, node_rows in _mapping(
            stage.get("request_stage_by_node"), "request_stage_by_node"
        ).items():
            task_id = str(task_map[workflow_id])
            for node, values in _mapping(node_rows, "node rows").items():
                target = request_rows[task_id][str(node)]
                item = _mapping(values, "request stage")
                for field in target:
                    target[field] += float(item[field])
        for workflow_id, tool_values in _mapping(
            stage.get("tool_stage"), "tool_stage"
        ).items():
            task_id = str(task_map[workflow_id])
            for tool, values in _mapping(tool_values, "tool rows").items():
                target = tool_rows[task_id][str(tool)]
                item = _mapping(values, "tool stage")
                target["call_count"] += int(item["call_count"])
                target["wall_ms_sum"] += float(item["wall_ms_sum"])

    rendered_requests = {}
    for task_id, node_rows in sorted(request_rows.items()):
        rendered_requests[task_id] = {}
        for node, values in sorted(node_rows.items()):
            count = int(values["request_count"])
            rendered_requests[task_id][node] = {
                **values,
                "wall_ms_mean": values["wall_ms_sum"] / count if count else None,
                "admission_wait_ms_mean": (
                    values["admission_wait_ms_sum"] / count if count else None
                ),
                "ttft_ms_mean": values["ttft_ms_sum"] / count if count else None,
                "decode_ms_mean": values["decode_ms_sum"] / count if count else None,
            }
    rendered_tools = {
        task_id: {
            tool: {
                **values,
                "wall_ms_mean": (
                    values["wall_ms_sum"] / values["call_count"]
                    if values["call_count"]
                    else None
                ),
            }
            for tool, values in sorted(tool_values.items())
        }
        for task_id, tool_values in sorted(tool_rows.items())
    }
    return {
        "request_stage_by_task_node": rendered_requests,
        "tool_stage_by_task": rendered_tools,
    }


def _aggregate_arm(
    cells: Sequence[Mapping[str, Any]],
    pooled_endpoint: Mapping[str, Any],
) -> dict[str, Any]:
    submitted = int(
        _mapping(pooled_endpoint.get("workflows"), "workflows")["submitted"]
    )
    return {
        "failure_inclusive_endpoints": pooled_endpoint,
        "computed_tokens_by_path": _aggregate_tokens(cells),
        "request_timing": _aggregate_timing(cells),
        "scheduler_service": _aggregate_scheduler(cells),
        "gpu": _aggregate_gpu(cells, submitted_workflows=submitted),
        "workflow_stage_times": _aggregate_stage_times(cells),
    }


def _candidate_exposure_audit(
    cells: Sequence[Mapping[str, Any]],
    requirements: Sequence[Any],
) -> dict[str, Any]:
    rows = [
        _mapping(cell.get("candidate_exposure"), "candidate_exposure") for cell in cells
    ]
    applied = sum(int(row["applied_action_count"]) for row in rows)
    auditable = sum(int(row["auditable_action_count"]) for row in rows)
    qualifying = sum(int(row["qualifying_action_count"]) for row in rows)
    qualifying_blocks = [
        str(cell["identity"]["repeat_block_id"])
        for cell, row in zip(cells, rows, strict=True)
        if int(row["qualifying_action_count"]) > 0
    ]
    return {
        "required_exposures": [str(value) for value in requirements],
        "candidate_cell_count": len(rows),
        "applied_action_count": applied,
        "auditable_action_count": auditable,
        "qualifying_action_count": qualifying,
        "actions_with_protected_critical_count": sum(
            int(row["actions_with_protected_critical_count"]) for row in rows
        ),
        "actions_with_released_critical_count": sum(
            int(row["actions_with_released_critical_count"]) for row in rows
        ),
        "qualifying_actions_with_protected_critical_count": sum(
            int(row["qualifying_actions_with_protected_critical_count"]) for row in rows
        ),
        "qualifying_actions_without_released_critical_count": sum(
            int(row["qualifying_actions_without_released_critical_count"])
            for row in rows
        ),
        "low_value_live_recompute_event_count": sum(
            int(row["low_value_live_recompute_event_count"]) for row in rows
        ),
        "low_value_live_recompute_computed_prompt_tokens": sum(
            int(row["low_value_live_recompute_computed_prompt_tokens"]) for row in rows
        ),
        "qualifying_repeat_block_ids": qualifying_blocks,
        "any_mainline_exposure_observed": qualifying > 0,
        "all_applied_actions_auditable": auditable == applied,
        "mainline_mechanism_interpretation_eligible": (
            qualifying > 0 and auditable == applied
        ),
        "affects_endpoint_inclusion": False,
        "cells": [
            {
                "repeat_block_id": cell["identity"]["repeat_block_id"],
                **row,
            }
            for cell, row in zip(cells, rows, strict=True)
        ],
    }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator in (None, 0.0):
        return None
    return numerator / denominator


def _resource_budget(
    arms: Mapping[str, Mapping[str, Any]],
    limits: Mapping[str, Any],
    *,
    candidate_arm: str,
    fixed_arm: str,
) -> dict[str, Any]:
    parsed_limits = {
        key: _finite(limits.get(key), f"resource_budgets.{key}")
        for key in RESOURCE_BUDGET_KEYS
    }
    total_gpu_hours = (
        sum(float(arm["gpu"]["observation_s"]) for arm in arms.values()) / 3600.0
    )
    total_energy_kwh = sum(float(arm["gpu"]["energy_kwh"]) for arm in arms.values())
    amplification_observations = {}
    for arm_key, arm in arms.items():
        recomputation = _mapping(
            _mapping(
                arm["failure_inclusive_endpoints"], "failure_inclusive_endpoints"
            ).get("recomputation"),
            "recomputation",
        )
        amplification = _mapping(
            recomputation.get("compute_amplification"), "compute_amplification"
        )
        ratio_value = amplification.get("ratio")
        ratio = (
            None
            if ratio_value is None
            else _finite(ratio_value, f"{arm_key}.compute_amplification.ratio")
        )
        computed_value = amplification.get("computed_prompt_tokens")
        effective_value = amplification.get("effective_prompt_tokens")
        computed = (
            None
            if computed_value is None
            else _finite(computed_value, f"{arm_key}.computed_prompt_tokens")
        )
        effective = (
            None
            if effective_value is None
            else _finite(effective_value, f"{arm_key}.effective_prompt_tokens")
        )
        amplification_observations[arm_key] = {
            "defined": amplification.get("defined") is True,
            "ratio": ratio,
            "observed_lower_bound_ratio": _ratio(computed, effective),
            "token_telemetry_complete": (
                recomputation.get("token_telemetry_complete") is True
            ),
            "token_telemetry_missing_count": recomputation.get(
                "token_telemetry_missing_count"
            ),
        }
    candidate_gpu = float(
        arms[candidate_arm]["gpu"]["gpu_equivalent_seconds_per_workflow"]
    )
    fixed_gpu = float(arms[fixed_arm]["gpu"]["gpu_equivalent_seconds_per_workflow"])
    candidate_energy = float(arms[candidate_arm]["gpu"]["energy_j_per_workflow"])
    fixed_energy = float(arms[fixed_arm]["gpu"]["energy_j_per_workflow"])
    gpu_ratio = _ratio(candidate_gpu, fixed_gpu)
    energy_ratio = _ratio(candidate_energy, fixed_energy)
    checks = {
        "total_gpu_hours": {
            "observed": total_gpu_hours,
            "limit": parsed_limits["total_gpu_hours_max"],
            "passed": total_gpu_hours <= parsed_limits["total_gpu_hours_max"],
        },
        "total_energy_kwh": {
            "observed": total_energy_kwh,
            "limit": parsed_limits["total_energy_kwh_max"],
            "passed": total_energy_kwh <= parsed_limits["total_energy_kwh_max"],
        },
        "candidate_compute_amplification": {
            "observed": amplification_observations[candidate_arm]["ratio"],
            "limit": parsed_limits["compute_amplification_max"],
            "passed": (
                None
                if amplification_observations[candidate_arm]["ratio"] is None
                else amplification_observations[candidate_arm]["ratio"]
                <= parsed_limits["compute_amplification_max"]
            ),
            "scope": "candidate_only",
        },
        "candidate_gpu_seconds_per_workflow_vs_fixed": {
            "observed": gpu_ratio,
            "limit": parsed_limits["gpu_seconds_per_workflow_relative_to_fixed_max"],
            "passed": gpu_ratio is not None
            and gpu_ratio
            <= parsed_limits["gpu_seconds_per_workflow_relative_to_fixed_max"],
        },
        "candidate_energy_per_workflow_vs_fixed": {
            "observed": energy_ratio,
            "limit": parsed_limits["energy_per_workflow_relative_to_fixed_max"],
            "passed": energy_ratio is not None
            and energy_ratio
            <= parsed_limits["energy_per_workflow_relative_to_fixed_max"],
        },
    }
    actual_budget_exceeded = any(row["passed"] is False for row in checks.values())
    all_candidate_cost_budgets_verified = all(
        row["passed"] is True for row in checks.values()
    )
    acceptable = (
        False
        if actual_budget_exceeded
        else True
        if all_candidate_cost_budgets_verified
        else None
    )
    return {
        "acceptable": acceptable,
        "status": (
            "PREREGISTERED_RESOURCE_BUDGET_EXCEEDED"
            if actual_budget_exceeded
            else "WITHIN_PREREGISTERED_RESOURCE_BUDGETS"
            if all_candidate_cost_budgets_verified
            else "RESOURCE_BUDGET_AUDIT_INDETERMINATE"
        ),
        "actual_budget_exceeded": actual_budget_exceeded,
        "all_candidate_cost_budgets_verified": all_candidate_cost_budgets_verified,
        "computed_token_direction_is_a_gate": False,
        "baseline_compute_amplification_is_a_gate": False,
        "only_resource_budget_overrun_marks_cost_unacceptable": True,
        "compute_amplification_observations": amplification_observations,
        "limits": parsed_limits,
        "checks": checks,
    }


def _scalar_contrast(candidate: float, baseline: float) -> dict[str, float | None]:
    return {
        "candidate": candidate,
        "baseline": baseline,
        "candidate_minus_baseline": candidate - baseline,
        "percent_delta_vs_baseline": (
            100.0 * (candidate - baseline) / baseline if baseline else None
        ),
    }


def _enriched_contrast(
    candidate: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    token_metrics = {
        "critical_computed_prompt_tokens",
        "off_critical_computed_prompt_tokens",
        "all_computed_prompt_tokens",
    }
    paths = {
        "critical_computed_prompt_tokens": ("computed_tokens_by_path",),
        "off_critical_computed_prompt_tokens": ("computed_tokens_by_path",),
        "all_computed_prompt_tokens": ("computed_tokens_by_path",),
        "retained_total_block_ms": ("scheduler_service", "retained_block_ms"),
        "mean_ttft_ms": ("request_timing",),
        "weighted_tpot_ms": ("request_timing",),
        "active_sequence_occupancy_mean": ("scheduler_service",),
        "batch_token_occupancy_mean": ("scheduler_service",),
        "mean_gpu_utilization_percent": ("gpu",),
        "gpu_equivalent_seconds_per_workflow": ("gpu",),
        "energy_j_per_workflow": ("gpu",),
    }
    result = {}
    for metric, parents in paths.items():
        key = "total_block_ms" if metric == "retained_total_block_ms" else metric
        left: Any = candidate
        right: Any = baseline
        for parent in parents:
            left = left[parent]
            right = right[parent]
        contrast: dict[str, Any] = _scalar_contrast(float(left[key]), float(right[key]))
        if metric in token_metrics:
            candidate_tokens = _mapping(
                candidate["computed_tokens_by_path"], "candidate computed tokens"
            )
            baseline_tokens = _mapping(
                baseline["computed_tokens_by_path"], "baseline computed tokens"
            )
            comparison_complete = (
                candidate_tokens.get("telemetry_complete") is True
                and baseline_tokens.get("telemetry_complete") is True
            )
            contrast.update(
                {
                    "candidate_telemetry_complete": candidate_tokens.get(
                        "telemetry_complete"
                    )
                    is True,
                    "candidate_telemetry_missing_count": int(
                        candidate_tokens.get("telemetry_missing_count", 0)
                    ),
                    "baseline_telemetry_complete": baseline_tokens.get(
                        "telemetry_complete"
                    )
                    is True,
                    "baseline_telemetry_missing_count": int(
                        baseline_tokens.get("telemetry_missing_count", 0)
                    ),
                    "comparison_complete": comparison_complete,
                    "interpretation": (
                        "complete_observed_totals"
                        if comparison_complete
                        else "descriptive_observed_totals_with_incomplete_coverage"
                    ),
                }
            )
        result[metric] = contrast
    return result


def build_summary(
    *,
    results_root: Path,
    manifest_path: Path,
    gpu_log_root: Path | None = None,
) -> dict[str, Any]:
    manifest = _load_json(manifest_path)
    if manifest.get("schema_version") != workload.MATRIX_SCHEMA:
        raise ValueError("manifest does not match the P4aa prospective schema")
    if manifest.get("matrix_id") != workload.MATRIX_ID:
        raise ValueError("manifest does not match the P4aa prospective matrix")
    if manifest.get("workload_profile") != workload.PROFILE_ID:
        raise ValueError("manifest does not match the P4aa workload profile")
    if manifest.get("computed_token_success_direction") is not None:
        raise ValueError("P4aa computed-token direction must not be a success gate")
    candidate_arm = str(manifest.get("candidate_arm_key") or "")
    baseline_arms = tuple(
        str(value) for value in manifest.get("baseline_arm_keys") or ()
    )
    if candidate_arm != "accl_v5_adaptive_headroom_c768" or baseline_arms != (
        "fixed_observe_c768",
        "continuum_v6_c768",
    ):
        raise ValueError("manifest arm contract does not match P4aa")

    endpoint_summary = aggregate_matrix(results_root, manifest_path)
    cell_dirs = discover_formal_cells(results_root, manifest)
    expected_cells = {
        (str(cell["repeat_block_id"]), str(cell["arm_key"])): cell
        for cell in manifest.get("cells") or ()
    }
    endpoint_cells = {
        (str(row["repeat_block_id"]), arm_key): row["point_metrics"]
        for arm_key, arm in endpoint_summary["arms"].items()
        for row in arm["repeat_blocks"]
    }
    gpu_root = results_root / "server_logs" if gpu_log_root is None else gpu_log_root
    cells = {
        key: summarize_cell(
            path,
            expected=expected_cells[key],
            endpoint=endpoint_cells[key],
            gpu_sample_path=_gpu_sample_path(gpu_root, expected_cells[key]),
            candidate_arm=candidate_arm,
        )
        for key, path in sorted(cell_dirs.items())
    }
    arm_keys = (candidate_arm, *baseline_arms)
    arm_cells = {
        arm_key: [
            cells[(repeat_block_id, arm_key)]
            for repeat_block_id in endpoint_summary["repeat_block_ids"]
        ]
        for arm_key in arm_keys
    }
    arms = {
        arm_key: _aggregate_arm(
            arm_cells[arm_key],
            endpoint_summary["arms"][arm_key]["pooled_point_metrics"],
        )
        for arm_key in arm_keys
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": workload.MATRIX_ID,
        "workload_profile": workload.PROFILE_ID,
        "failure_inclusive": True,
        "computed_token_success_direction": None,
        "manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": endpoint_summary["matrix_manifest_sha256"],
        },
        "failure_inclusive_endpoints": {
            "arms": {
                arm_key: endpoint_summary["arms"][arm_key]["pooled_point_metrics"]
                for arm_key in arm_keys
            },
            "comparisons": endpoint_summary["comparisons"],
            "cell_inclusion_audit": endpoint_summary["cell_inclusion_audit"],
        },
        "cells": {f"{key[0]}:{key[1]}": cell for key, cell in sorted(cells.items())},
        "arms": arms,
        "enriched_point_contrasts": {
            f"{candidate_arm}_vs_{baseline_arm}": _enriched_contrast(
                arms[candidate_arm], arms[baseline_arm]
            )
            for baseline_arm in baseline_arms
        },
        "resource_budget": _resource_budget(
            arms,
            _mapping(manifest.get("resource_budgets"), "resource_budgets"),
            candidate_arm=candidate_arm,
            fixed_arm=baseline_arms[0],
        ),
        "candidate_exposure_audit": _candidate_exposure_audit(
            arm_cells[candidate_arm], manifest.get("exposure_requirements") or ()
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--matrix-manifest", type=Path, required=True)
    parser.add_argument("--gpu-log-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        parser.error("--output already exists; pass --overwrite to replace it")
    payload = build_summary(
        results_root=args.results_root,
        manifest_path=args.matrix_manifest,
        gpu_log_root=args.gpu_log_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "matrix_id": payload["matrix_id"],
                "resource_budget": payload["resource_budget"]["status"],
                "mainline_exposure": payload["candidate_exposure_audit"][
                    "any_mainline_exposure_observed"
                ],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
