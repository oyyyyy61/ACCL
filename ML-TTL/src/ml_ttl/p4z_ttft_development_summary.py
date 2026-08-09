from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ml_ttl.p4z_workflow_metrics import linear_percentile

SCHEMA_VERSION = "ml_ttl_p4z_ttft_development_result_v1"
MATRIX_ID = "p4z_accl_continuum_c512_dev_d1_v1"
REPEAT_BLOCK_ID = "D1"
STUDY_ROLE = "bounded_development"
CLAIM_BOUNDARY = "development_only_no_paper_system_claim"
ACCL_MODE = "accl-v5-action-c768"
CONTINUUM_MODE = "continuum-v6-c768"
ACCL_RAW_HOLD = "HOLD_P4Z_BASELINE_CELL"
MISSING_STATE_CHECK = "hard_continuation_state_not_missing"
ADMISSION_RELEASE_REASONS = frozenset(
    {
        "admission_flip_revocation",
        "admission_episode_selective_revocation",
        "admission_episode_progress_fallback",
    }
)
TIMING_FIELDS = (
    "wall_ms",
    "admission_wait_ms",
    "ttft_ms",
    "decode_ms",
    "tpot_ms",
    "output_tokens",
    "computed_prompt_tokens",
    "first_token_mono",
    "last_token_mono",
)
TIMING_METRICS = (
    "mean_wall_ms",
    "mean_admission_wait_ms",
    "mean_ttft_ms",
    "mean_decode_ms",
    "mean_request_tpot_ms",
    "weighted_tpot_ms",
    "total_output_tokens",
    "total_computed_prompt_tokens",
    "decode_union_span_ms",
    "decode_transition_tokens",
    "aggregate_decode_throughput_tps",
)
CELL_COMPARISON_METRICS = (
    "workflow_jct_ms_mean",
    "workflow_jct_ms_p95",
    "actual_victim_count",
    "actual_reclaimed_blocks",
    "physical_generation_victim_count",
    "physical_protection_generation_edge_count",
    "computed_prompt_tokens",
    "continuation_computed_prompt_tokens",
    "compute_amplification",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError(f"{path}:{line_number} must contain a JSON object")
        rows.append(value)
    return rows


def _finite(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _sequence(value: object) -> Sequence[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()


def telemetry_coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("request telemetry must not be empty")
    fields = {}
    for field in TIMING_FIELDS:
        present = sum(row.get(field) is not None for row in rows)
        fields[field] = {
            "present_count": present,
            "missing_count": len(rows) - present,
            "coverage_fraction": present / len(rows),
        }
    return {
        "request_count": len(rows),
        "required_fields": list(TIMING_FIELDS),
        "fields": fields,
        "complete": all(item["missing_count"] == 0 for item in fields.values()),
    }


def summarize_timing(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int | float | None]:
    if not rows:
        raise ValueError("timing group must not be empty")
    values = {
        field: [_finite(row.get(field), field) for row in rows]
        for field in (
            "wall_ms",
            "admission_wait_ms",
            "ttft_ms",
            "decode_ms",
            "tpot_ms",
            "first_token_mono",
            "last_token_mono",
        )
    }
    outputs = [
        _nonnegative_int(row.get("output_tokens"), "output_tokens") for row in rows
    ]
    computed = [
        _nonnegative_int(
            row.get("computed_prompt_tokens"), "computed_prompt_tokens"
        )
        for row in rows
    ]
    if any(output < 1 for output in outputs):
        raise ValueError("output_tokens must be positive for TPOT aggregation")
    if any(last < first for first, last in zip(
        values["first_token_mono"], values["last_token_mono"], strict=True
    )):
        raise ValueError("last_token_mono must not precede first_token_mono")

    transition_tokens = sum(output - 1 for output in outputs)
    sum_decode_ms = sum(values["decode_ms"])
    decode_union_span_ms = 1000.0 * (
        max(values["last_token_mono"]) - min(values["first_token_mono"])
    )
    weighted_tpot_ms = (
        sum_decode_ms / transition_tokens if transition_tokens else None
    )
    aggregate_decode_throughput_tps = (
        1000.0 * transition_tokens / decode_union_span_ms
        if decode_union_span_ms > 0.0
        else None
    )
    return {
        "request_count": len(rows),
        "mean_wall_ms": statistics.fmean(values["wall_ms"]),
        "mean_admission_wait_ms": statistics.fmean(values["admission_wait_ms"]),
        "mean_ttft_ms": statistics.fmean(values["ttft_ms"]),
        "mean_decode_ms": statistics.fmean(values["decode_ms"]),
        "mean_request_tpot_ms": statistics.fmean(values["tpot_ms"]),
        "weighted_tpot_ms": weighted_tpot_ms,
        "total_output_tokens": sum(outputs),
        "total_computed_prompt_tokens": sum(computed),
        "decode_union_span_ms": decode_union_span_ms,
        "decode_transition_tokens": transition_tokens,
        "aggregate_decode_throughput_tps": aggregate_decode_throughput_tps,
    }


def _timing_breakdowns(
    requests: Sequence[Mapping[str, Any]],
    workflow_tasks: Mapping[str, str],
) -> dict[str, Any]:
    by_node: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_task_node: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in requests:
        node = str(row.get("node") or "")
        workflow_id = str(row.get("workflow_id") or "")
        if not node:
            raise ValueError("request node must be non-empty")
        if workflow_id not in workflow_tasks:
            raise ValueError(f"request references unknown workflow: {workflow_id}")
        task_id = workflow_tasks[workflow_id]
        by_node[node].append(row)
        by_task_node[task_id][node].append(row)
    return {
        "overall": summarize_timing(requests),
        "by_node": {
            node: summarize_timing(rows) for node, rows in sorted(by_node.items())
        },
        "by_task_node": {
            task_id: {
                node: summarize_timing(rows)
                for node, rows in sorted(node_rows.items())
            }
            for task_id, node_rows in sorted(by_task_node.items())
        },
    }


def _workflow_summary(
    workflows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, str]]:
    if not workflows:
        raise ValueError("workflow rows must not be empty")
    workflow_tasks: dict[str, str] = {}
    jct_values = []
    rows = []
    valid_completed = 0
    for row in workflows:
        workflow_id = str(row.get("workflow_id") or "")
        task_id = str(row.get("task_id") or "")
        if not workflow_id or not task_id:
            raise ValueError("workflow_id and task_id must be non-empty")
        if workflow_id in workflow_tasks or task_id in workflow_tasks.values():
            raise ValueError("workflow_id and task_id must be unique within a cell")
        workflow_tasks[workflow_id] = task_id
        submit = _finite(row.get("workflow_submit_mono"), "workflow_submit_mono")
        terminal_raw = row.get("workflow_terminal_mono")
        outcome = str(row.get("outcome") or "")
        valid = row.get("valid") is True
        successful = outcome == "completed" and valid and terminal_raw is not None
        terminal = (
            _finite(terminal_raw, "workflow_terminal_mono")
            if successful
            else _finite(row.get("drain_deadline_mono"), "drain_deadline_mono")
        )
        if terminal < submit:
            raise ValueError("workflow terminal must not precede submission")
        jct_ms = 1000.0 * (terminal - submit)
        jct_values.append(jct_ms)
        valid_completed += int(successful)
        rows.append(
            {
                "task_id": task_id,
                "workflow_id": workflow_id,
                "outcome": outcome,
                "valid": valid,
                "failure_inclusive_jct_ms": jct_ms,
            }
        )
    return (
        {
            "submitted": len(workflows),
            "valid_completed": valid_completed,
            "failure_inclusive_jct_ms_mean": statistics.fmean(jct_values),
            "failure_inclusive_jct_ms_p95": linear_percentile(jct_values, 0.95),
            "rows": sorted(rows, key=lambda row: row["task_id"]),
        },
        workflow_tasks,
    )


def _victim_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    accounting = _mapping(_mapping(result.get("decision")).get("victim_accounting"))
    return {
        "unit_contract": accounting.get("unit_contract"),
        "action_count": accounting.get("action_count"),
        "actual_victim_count": accounting.get("actual_victim_count"),
        "actual_reclaimed_blocks": accounting.get("actual_reclaimed_blocks"),
        "physical_generation_victim_count": accounting.get(
            "physical_generation_victim_count"
        ),
        "physical_protection_generation_edge_count": accounting.get(
            "physical_protection_generation_edge_count"
        ),
        "accounting_passed": accounting.get("passed") is True,
    }


def _recompute_summary(
    requests: Sequence[Mapping[str, Any]], workflows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    prompt = sum(
        _nonnegative_int(row.get("prompt_tokens"), "prompt_tokens")
        for row in requests
    )
    cached = sum(
        _nonnegative_int(row.get("cached_prompt_tokens"), "cached_prompt_tokens")
        for row in requests
    )
    computed = sum(
        _nonnegative_int(
            row.get("computed_prompt_tokens"), "computed_prompt_tokens"
        )
        for row in requests
    )
    continuation_computed = sum(
        _nonnegative_int(
            row.get("computed_prompt_tokens"), "computed_prompt_tokens"
        )
        for row in requests
        if row.get("is_continuation") is True
    )
    effective = sum(
        _nonnegative_int(
            row.get("effective_prompt_tokens"), "effective_prompt_tokens"
        )
        for row in workflows
    )
    return {
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "computed_prompt_tokens": computed,
        "continuation_computed_prompt_tokens": continuation_computed,
        "effective_prompt_tokens": effective,
        "compute_amplification": computed / effective if effective else None,
    }


def bounded_accl_adjudication(
    result: Mapping[str, Any],
    state_events: Sequence[Mapping[str, Any]],
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    decision = _mapping(result.get("decision"))
    raw_checks = _mapping(decision.get("checks"))
    failed_raw_checks = sorted(
        key for key, value in raw_checks.items() if value is not True
    )
    missing_events = [
        row
        for row in state_events
        if _mapping(row.get("result")).get("status") == "missing"
    ]
    event = missing_events[0] if len(missing_events) == 1 else {}
    event_result = _mapping(event.get("result"))
    retention_key = _sequence(event_result.get("retention_key"))
    event_program = str(event.get("program_id") or "")
    event_child = event.get("expected_child_turn_index")

    target_probe = _mapping(decision.get("target_probe"))
    lease_program_turn = _mapping(target_probe.get("lease_program_turn"))
    matching_leases = sorted(
        str(lease_id)
        for lease_id, mapping_raw in lease_program_turn.items()
        for mapping in (_mapping(mapping_raw),)
        if mapping.get("program_id") == event_program
        and mapping.get("expected_child_turn_index") == event_child
    )
    lease_id = matching_leases[0] if len(matching_leases) == 1 else None
    target_revoked = set(map(str, _sequence(target_probe.get("revoked_lease_ids"))))
    matching_actions = [
        row
        for row in actions
        if lease_id is not None
        and lease_id in set(map(str, _sequence(row.get("revoked_lease_ids"))))
        and lease_id
        in set(map(str, _sequence(row.get("applied_revoked_lease_ids"))))
    ]
    action = matching_actions[0] if len(matching_actions) == 1 else {}
    decision_mono_raw = action.get("decision_mono")
    event_mono_raw = event.get("event_mono")
    prior_action = False
    if decision_mono_raw is not None and event_mono_raw is not None:
        prior_action = _finite(decision_mono_raw, "decision_mono") < _finite(
            event_mono_raw, "event_mono"
        )
    acknowledged = set(
        map(str, _sequence(action.get("release_acknowledged_lease_ids")))
    )
    action_programs = _mapping(action.get("lease_program_ids"))
    checks = {
        "raw_status_is_hold": decision.get("status") == ACCL_RAW_HOLD,
        "raw_decision_failed": decision.get("passed") is False,
        "only_failed_raw_check_is_missing_state": failed_raw_checks
        == [MISSING_STATE_CHECK],
        "exactly_one_missing_state_event": len(missing_events) == 1,
        "missing_state_is_terminal_confirmed": event.get("state")
        == "terminal_confirmed"
        and event_result.get("state") == "terminal_confirmed",
        "missing_state_source_is_topk_pruned": event.get("source")
        == "topk_pruned",
        "missing_state_retention_key_matches_event": len(retention_key) >= 2
        and retention_key[-2] == event_program
        and retention_key[-1] == event_child,
        "program_child_maps_to_exactly_one_lease": len(matching_leases) == 1,
        "mapped_lease_is_target_probe_revoked": lease_id in target_revoked,
        "target_probe_revocation_applied": target_probe.get("revocation_applied")
        is True,
        "exactly_one_applied_action_revoked_lease": len(matching_actions) == 1,
        "action_program_matches_missing_event": lease_id is not None
        and action_programs.get(lease_id) == event_program,
        "admission_action_precedes_missing_event": prior_action,
        "action_is_admission_revocation": action.get("action_release_reason")
        in ADMISSION_RELEASE_REASONS,
        "action_admitted_after_revocation": action.get("actual_outcome")
        == "admitted",
        "revocation_release_acknowledged": lease_id in acknowledged,
    }
    passed = all(checks.values())
    return {
        "scope": "development_timing_only",
        "raw_status": decision.get("status"),
        "raw_passed": decision.get("passed"),
        "raw_failed_checks": failed_raw_checks,
        "raw_status_unchanged": True,
        "bounded_exception_applies": passed,
        "development_timing_usable": passed,
        "paper_system_claim_authorized": False,
        "checks": checks,
        "evidence": {
            "missing_state_event_count": len(missing_events),
            "missing_state_event": dict(event) if event else None,
            "matching_lease_ids": matching_leases,
            "revoked_lease_id": lease_id,
            "matching_admission_action_count": len(matching_actions),
            "admission_action": (
                {
                    "action_id": action.get("action_id"),
                    "decision_mono": action.get("decision_mono"),
                    "action_release_reason": action.get("action_release_reason"),
                    "actual_outcome": action.get("actual_outcome"),
                    "revoked_lease_ids": action.get("revoked_lease_ids"),
                    "applied_revoked_lease_ids": action.get(
                        "applied_revoked_lease_ids"
                    ),
                    "release_acknowledged_lease_ids": action.get(
                        "release_acknowledged_lease_ids"
                    ),
                }
                if action
                else None
            ),
        },
    }


def _source_artifacts(cell_dir: Path) -> dict[str, Any]:
    names = (
        "result.json",
        "requests.jsonl",
        "workflows.jsonl",
        "actions.jsonl",
        "state_events.jsonl",
    )
    files = {}
    for name in names:
        path = cell_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        files[name] = {"path": str(path.resolve()), "sha256": _sha256(path)}
    return {"cell_dir": str(cell_dir.resolve()), "files": files}


def summarize_cell(cell_dir: Path, *, expected_mode: str) -> dict[str, Any]:
    sources = _source_artifacts(cell_dir)
    result = _load_json(cell_dir / "result.json")
    requests = _load_jsonl(cell_dir / "requests.jsonl")
    workflows = _load_jsonl(cell_dir / "workflows.jsonl")
    actions = _load_jsonl(cell_dir / "actions.jsonl")
    state_events = _load_jsonl(cell_dir / "state_events.jsonl")
    if result.get("mode") != expected_mode:
        raise ValueError(f"expected mode {expected_mode}, found {result.get('mode')}")
    if result.get("matrix_id") != MATRIX_ID:
        raise ValueError("cell matrix_id does not match the D1 development matrix")
    if result.get("repeat_block_id") != REPEAT_BLOCK_ID:
        raise ValueError("cell repeat_block_id does not match D1")

    workflow_summary, workflow_tasks = _workflow_summary(workflows)
    coverage = telemetry_coverage(requests)
    decision = _mapping(result.get("decision"))
    return {
        "identity": {
            "mode": result.get("mode"),
            "arm_key": result.get("arm_key"),
            "matrix_id": result.get("matrix_id"),
            "repeat_block_id": result.get("repeat_block_id"),
            "arm_position": result.get("arm_position"),
        },
        "source_artifacts": sources,
        "status": {
            "raw_status": decision.get("status"),
            "raw_passed": decision.get("passed"),
            "raw_failed_checks": sorted(
                key
                for key, value in _mapping(decision.get("checks")).items()
                if value is not True
            ),
            "performance_claim_authorized": decision.get(
                "performance_claim_authorized"
            ),
        },
        "telemetry_coverage": {
            **coverage,
            "runner_request_primary_telemetry_complete": decision.get(
                "request_primary_telemetry_complete"
            ),
            "runner_request_primary_telemetry_missing_count": decision.get(
                "request_primary_telemetry_missing_count"
            ),
        },
        "workflow_jct": workflow_summary,
        "victim": _victim_summary(result),
        "recompute": _recompute_summary(requests, workflows),
        "timing": _timing_breakdowns(requests, workflow_tasks),
        "bounded_adjudication": (
            bounded_accl_adjudication(result, state_events, actions)
            if expected_mode == ACCL_MODE
            else None
        ),
    }


def _metric_delta(accl: object, continuum: object) -> dict[str, Any]:
    if accl is None or continuum is None:
        return {
            "accl": accl,
            "continuum": continuum,
            "absolute_delta_accl_minus_continuum": None,
            "percent_delta_vs_continuum": None,
            "percent_delta_undefined_reason": "metric_unavailable",
        }
    accl_value = _finite(accl, "accl metric")
    continuum_value = _finite(continuum, "continuum metric")
    absolute = accl_value - continuum_value
    return {
        "accl": accl_value,
        "continuum": continuum_value,
        "absolute_delta_accl_minus_continuum": absolute,
        "percent_delta_vs_continuum": (
            100.0 * absolute / continuum_value if continuum_value != 0.0 else None
        ),
        "percent_delta_undefined_reason": (
            "continuum_zero" if continuum_value == 0.0 else None
        ),
    }


def compare_metric_maps(
    accl: Mapping[str, Any],
    continuum: Mapping[str, Any],
    metric_names: Iterable[str],
) -> dict[str, Any]:
    return {
        metric: _metric_delta(accl.get(metric), continuum.get(metric))
        for metric in metric_names
    }


def _timing_comparison(
    accl: Mapping[str, Any], continuum: Mapping[str, Any]
) -> dict[str, Any]:
    accl_nodes = _mapping(accl.get("by_node"))
    continuum_nodes = _mapping(continuum.get("by_node"))
    if set(accl_nodes) != set(continuum_nodes):
        raise ValueError("ACCL and Continuum node sets must match")
    accl_tasks = _mapping(accl.get("by_task_node"))
    continuum_tasks = _mapping(continuum.get("by_task_node"))
    if set(accl_tasks) != set(continuum_tasks):
        raise ValueError("ACCL and Continuum task sets must match")
    by_task_node = {}
    for task_id in sorted(accl_tasks):
        accl_task = _mapping(accl_tasks[task_id])
        continuum_task = _mapping(continuum_tasks[task_id])
        if set(accl_task) != set(continuum_task):
            raise ValueError(f"node sets must match for task {task_id}")
        by_task_node[task_id] = {
            node: compare_metric_maps(
                _mapping(accl_task[node]),
                _mapping(continuum_task[node]),
                TIMING_METRICS,
            )
            for node in sorted(accl_task)
        }
    return {
        "overall": compare_metric_maps(
            _mapping(accl.get("overall")),
            _mapping(continuum.get("overall")),
            TIMING_METRICS,
        ),
        "by_node": {
            node: compare_metric_maps(
                _mapping(accl_nodes[node]),
                _mapping(continuum_nodes[node]),
                TIMING_METRICS,
            )
            for node in sorted(accl_nodes)
        },
        "by_task_node": by_task_node,
    }


def _cell_comparison_values(cell: Mapping[str, Any]) -> dict[str, Any]:
    workflow = _mapping(cell.get("workflow_jct"))
    victim = _mapping(cell.get("victim"))
    recompute = _mapping(cell.get("recompute"))
    return {
        "workflow_jct_ms_mean": workflow.get("failure_inclusive_jct_ms_mean"),
        "workflow_jct_ms_p95": workflow.get("failure_inclusive_jct_ms_p95"),
        "actual_victim_count": victim.get("actual_victim_count"),
        "actual_reclaimed_blocks": victim.get("actual_reclaimed_blocks"),
        "physical_generation_victim_count": victim.get(
            "physical_generation_victim_count"
        ),
        "physical_protection_generation_edge_count": victim.get(
            "physical_protection_generation_edge_count"
        ),
        "computed_prompt_tokens": recompute.get("computed_prompt_tokens"),
        "continuation_computed_prompt_tokens": recompute.get(
            "continuation_computed_prompt_tokens"
        ),
        "compute_amplification": recompute.get("compute_amplification"),
    }


def build_development_summary(accl_dir: Path, continuum_dir: Path) -> dict[str, Any]:
    accl = summarize_cell(accl_dir, expected_mode=ACCL_MODE)
    continuum = summarize_cell(continuum_dir, expected_mode=CONTINUUM_MODE)
    adjudication = _mapping(accl.get("bounded_adjudication"))
    timing_use_checks = {
        "accl_bounded_adjudication_passed": adjudication.get(
            "bounded_exception_applies"
        )
        is True,
        "accl_timing_telemetry_complete": _mapping(
            accl.get("telemetry_coverage")
        ).get("complete")
        is True,
        "continuum_timing_telemetry_complete": _mapping(
            continuum.get("telemetry_coverage")
        ).get("complete")
        is True,
        "accl_workflows_complete": _mapping(accl.get("workflow_jct")).get(
            "valid_completed"
        )
        == _mapping(accl.get("workflow_jct")).get("submitted"),
        "continuum_workflows_complete": _mapping(
            continuum.get("workflow_jct")
        ).get("valid_completed")
        == _mapping(continuum.get("workflow_jct")).get("submitted"),
        "continuum_raw_cell_valid": _mapping(continuum.get("status")).get(
            "raw_passed"
        )
        is True,
    }
    timing_comparison = _timing_comparison(
        _mapping(accl.get("timing")), _mapping(continuum.get("timing"))
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "matrix_id": MATRIX_ID,
        "repeat_block_id": REPEAT_BLOCK_ID,
        "study_role": STUDY_ROLE,
        "claim_boundary": CLAIM_BOUNDARY,
        "development_timing_use": {
            "usable": all(timing_use_checks.values()),
            "scope": "development_timing_only",
            "raw_statuses_unchanged": True,
            "paper_system_claim_authorized": False,
            "checks": timing_use_checks,
        },
        "metric_contract": {
            "primary_timing_metric": "weighted_tpot_ms",
            "mean_request_tpot_ms": "arithmetic mean of request tpot_ms",
            "weighted_tpot_ms": (
                "sum(decode_ms) / sum(output_tokens - 1)"
            ),
            "decode_union_span_ms": (
                "1000 * (max(last_token_mono) - min(first_token_mono))"
            ),
            "decode_transition_tokens": "sum(output_tokens - 1)",
            "aggregate_decode_throughput_tps": (
                "decode_transition_tokens / (decode_union_span_ms / 1000)"
            ),
            "percent_delta_direction": "ACCL_vs_Continuum",
            "percent_delta_denominator": "Continuum",
            "percent_delta_formula": (
                "100 * (ACCL - Continuum) / Continuum"
            ),
        },
        "cells": {"accl": accl, "continuum": continuum},
        "comparison": {
            "cell_metrics": compare_metric_maps(
                _cell_comparison_values(accl),
                _cell_comparison_values(continuum),
                CELL_COMPARISON_METRICS,
            ),
            "timing": timing_comparison,
            "primary_timing_readout": {
                "metric": "weighted_tpot_ms",
                "overall": timing_comparison["overall"]["weighted_tpot_ms"],
                "by_node": {
                    node: metrics["weighted_tpot_ms"]
                    for node, metrics in timing_comparison["by_node"].items()
                },
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accl-dir", type=Path, required=True)
    parser.add_argument("--continuum-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must not already exist")
    payload = build_development_summary(args.accl_dir, args.continuum_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": _sha256(args.output),
                "development_timing_usable": payload["development_timing_use"][
                    "usable"
                ],
                "accl_raw_status": payload["cells"]["accl"]["status"][
                    "raw_status"
                ],
                "paper_system_claim_authorized": False,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
