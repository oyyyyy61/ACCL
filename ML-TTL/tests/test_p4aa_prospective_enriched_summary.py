from __future__ import annotations

import copy
import json
from pathlib import Path

from ml_ttl import p4aa_prospective_enriched_summary as summary

CANDIDATE = "accl_v5_adaptive_headroom_c768"
FIXED = "fixed_observe_c768"
CONTINUUM = "continuum_v6_c768"
MODES = {
    CANDIDATE: "accl-v5-adaptive-headroom-c768",
    FIXED: "fixed-observe-c768",
    CONTINUUM: "continuum-v6-c768",
}
ORDERS = {
    "P1": (CANDIDATE, FIXED, CONTINUUM),
    "P2": (FIXED, CONTINUUM, CANDIDATE),
    "P3": (CONTINUUM, CANDIDATE, FIXED),
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _scheduler_stats(*, candidate: bool) -> dict[str, object]:
    return {
        "schedule_steps": 10,
        "schedule_active_sequences_sum": 20,
        "schedule_active_sequences_max": 4,
        "schedule_active_sequence_occupancy_sum": 5.0,
        "schedule_scheduled_sequences_sum": 15,
        "schedule_scheduled_sequences_max": 3,
        "schedule_batch_tokens_sum": 1_000,
        "schedule_batch_tokens_max": 200,
        "schedule_batch_token_occupancy_sum": 1.25,
        "hard_admission_probe_duration_ns": 1_000_000,
        "hard_admission_adaptive_headroom_events": int(candidate),
        "hard_admission_adaptive_headroom_extra_leases": int(candidate),
        "hard_admission_adaptive_headroom_extra_blocks": 8 if candidate else 0,
    }


def _make_cell(
    root: Path,
    gpu_root: Path,
    *,
    repeat_id: str,
    arm_key: str,
    position: int,
) -> tuple[Path, dict[str, object]]:
    mode = MODES[arm_key]
    order_id = ">".join(MODES[value] for value in ORDERS[repeat_id])
    expected = {
        "matrix_id": "p4aa_three_arm_c768_p1_p3_v1",
        "repeat_block_id": repeat_id,
        "arm_key": arm_key,
        "mode": mode,
        "arm_position": position,
        "order_id": order_id,
        "retention_contract": "fixture",
    }
    cell = root / f"cell_{repeat_id}_{arm_key}"
    cell.mkdir()
    workflow_ids = [f"{repeat_id}-{arm_key}-workflow-{index}" for index in range(3)]
    workflows = [
        {
            "workflow_id": workflow_id,
            "task_id": f"task-{index}",
            "workflow_submit_mono": 0.0,
            "workflow_terminal_mono": 1.0,
            "drain_deadline_mono": 2.0,
            "outcome": "completed",
            "valid": True,
            "effective_prompt_tokens": 100,
        }
        for index, workflow_id in enumerate(workflow_ids)
    ]
    programs = ("program-winner", "program-loser", "")
    nodes = ("researcher", "researcher", "compress_research")
    computed = (10, 20, 30)
    requests = []
    for index, (program_id, node, tokens) in enumerate(
        zip(programs, nodes, computed, strict=True)
    ):
        row: dict[str, object] = {
            "request_id": f"request-{index}",
            "workflow_id": workflow_ids[0],
            "program_id": program_id,
            "node": node,
            "wall_ms": 100.0 + index,
            "admission_wait_ms": 1.0 + index,
            "ttft_ms": 10.0 + index,
            "decode_ms": 80.0 + index,
            "tpot_ms": 20.0 + index,
            "output_tokens": 5,
            "computed_prompt_tokens": tokens,
            "first_token_mono": 1.0 + index,
            "last_token_mono": 1.08 + index,
            "finish_mono": 2.0 + index,
        }
        if index == 2:
            row["response_kv_transfer_params"] = {
                "continuum_stats": _scheduler_stats(candidate=arm_key == CANDIDATE),
                "continuum_retained_block_ms_snapshot": {
                    "hard_block_ms": 100.0,
                    "soft_block_ms": 0.0,
                    "total_block_ms": 100.0,
                },
            }
        requests.append(row)
    if arm_key == FIXED and repeat_id == "P1":
        requests[0]["ttft_ms"] = None

    _write_jsonl(cell / "requests.jsonl", requests)
    _write_jsonl(cell / "workflows.jsonl", workflows)
    _write_jsonl(
        cell / "tool_events.jsonl",
        [
            {
                "run_id": "tool-1",
                "event": "tool_start",
                "workflow_id": workflow_ids[0],
                "tool_name": "frozen_search",
                "mono": 3.0,
            },
            {
                "run_id": "tool-1",
                "event": "tool_end",
                "workflow_id": workflow_ids[0],
                "tool_name": "frozen_search",
                "mono": 3.2,
            },
        ],
    )
    _write_json(
        cell / "result.json",
        {
            **expected,
            "coordinators": [
                {
                    "workflow_id": workflow_ids[0],
                    "branches": [
                        {"program_id": "program-winner"},
                        {"program_id": "program-loser"},
                    ],
                    "selected_program_ids": ["program-winner"],
                }
            ],
        },
    )
    if arm_key == CANDIDATE:
        _write_json(
            cell / "prospective_exposure_audit.json",
            {
                "schema_version": "ml_ttl_p4aa_prospective_exposure_v1",
                "status": "MAINLINE_EXPOSURE_OBSERVED",
                "offline_diagnostic_only": True,
                "affects_cell_validity": False,
                "identity": expected,
                "applied_action_count": 1,
                "auditable_action_count": 1,
                "qualifying_action_count": 1,
                "qualifying_action_ids": [f"action-{repeat_id}"],
                "actions": [
                    {
                        "meets_mainline_exposure": True,
                        "protected_critical_lease_ids": ["critical-1"],
                        "released_critical_lease_ids": [],
                        "low_value_live_recompute_evidence": [
                            {"computed_prompt_tokens": 10}
                        ],
                        "checks": {
                            "dead_candidates_cannot_flip_admission": True,
                            "released_low_value_live_recompute_observed": True,
                            "winner_or_fan_in_candidate_simultaneous": True,
                        },
                        "nonqualifying_reasons": [],
                    }
                ],
            },
        )
    gpu_path = gpu_root / f"{repeat_id}_p{position}_{mode}_gpu_samples.csv"
    gpu_path.write_text(
        "2026/08/06 12:00:00.000, 50, 100, 1000\n"
        "2026/08/06 12:00:01.000, 50, 100, 1100\n",
        encoding="utf-8",
    )
    return cell, expected


def _pooled_endpoint(*, amplification: float | None) -> dict[str, object]:
    telemetry_complete = amplification is not None
    return {
        "workflows": {
            "submitted": 9,
            "valid_completed": 9,
            "invalid_completed": 0,
            "deadline_missed": 0,
            "completed": 9,
            "failed": 0,
            "truncated": 0,
            "cancelled": 0,
            "timed_out": 0,
            "failure_inclusive_jct_ms_mean": 1_000.0,
            "failure_inclusive_jct_ms_p95": 1_100.0,
        },
        "throughput_workflows_per_s": 1.0,
        "slo": {
            "jct_ms": 75_000.0,
            "good_workflows": 9,
            "goodput_workflows_per_s": 1.0,
        },
        "observation_wall_s": 9.0,
        "admission_wait_ms": {},
        "recomputation": {
            "computed_prompt_tokens_observed": 180,
            "continuation_computed_prompt_tokens_observed": 120,
            "token_telemetry_complete": telemetry_complete,
            "token_telemetry_missing_count": 0 if telemetry_complete else 1,
            "compute_amplification": {
                "computed_prompt_tokens": 180,
                "effective_prompt_tokens": 300,
                "defined": telemetry_complete,
                "ratio": amplification,
            },
        },
        "victim_accounting": {
            "unit": "retained_owner_victim_generation",
            "actual_victim_count": 1,
            "actual_reclaimed_blocks": 8,
        },
    }


def _endpoint_summary(cells: list[dict[str, object]]) -> dict[str, object]:
    amplifications = {CANDIDATE: 0.4, FIXED: None, CONTINUUM: None}
    arms = {}
    for arm_key in (CANDIDATE, FIXED, CONTINUUM):
        endpoint = _pooled_endpoint(amplification=amplifications[arm_key])
        arms[arm_key] = {
            "pooled_point_metrics": endpoint,
            "repeat_blocks": [
                {
                    "repeat_block_id": repeat_id,
                    "point_metrics": copy.deepcopy(endpoint),
                }
                for repeat_id in ("P1", "P2", "P3")
            ],
        }
    return {
        "matrix_manifest_sha256": "manifest-sha",
        "repeat_block_ids": ["P1", "P2", "P3"],
        "arms": arms,
        "comparisons": {"paired": {"fixture": True}},
        "cell_inclusion_audit": [
            {
                "repeat_block_id": cell["repeat_block_id"],
                "arm_key": cell["arm_key"],
                "included": True,
            }
            for cell in cells
        ],
    }


def _matrix_fixture(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    results_root = tmp_path / "results"
    gpu_root = results_root / "server_logs"
    results_root.mkdir()
    gpu_root.mkdir()
    cells = []
    cell_dirs = {}
    for repeat_id, order in ORDERS.items():
        for position, arm_key in enumerate(order, start=1):
            cell_dir, expected = _make_cell(
                results_root,
                gpu_root,
                repeat_id=repeat_id,
                arm_key=arm_key,
                position=position,
            )
            cells.append(expected)
            cell_dirs[(repeat_id, arm_key)] = cell_dir
    manifest = {
        "schema_version": "ml_ttl_p4aa_prospective_matrix_v1",
        "matrix_id": "p4aa_three_arm_c768_p1_p3_v1",
        "workload_profile": "p4aa-three-workflow-prospective-v1",
        "candidate_arm_key": CANDIDATE,
        "baseline_arm_keys": [FIXED, CONTINUUM],
        "computed_token_success_direction": None,
        "exposure_requirements": ["dead insufficient", "live recompute", "critical"],
        "resource_budgets": {
            "compute_amplification_max": 0.6,
            "energy_per_workflow_relative_to_fixed_max": 1.5,
            "gpu_seconds_per_workflow_relative_to_fixed_max": 1.5,
            "total_energy_kwh_max": 0.75,
            "total_gpu_hours_max": 1.5,
        },
        "cells": cells,
    }
    manifest_path = tmp_path / "matrix.json"
    _write_json(manifest_path, manifest)
    endpoints = _endpoint_summary(cells)
    monkeypatch.setattr(summary, "aggregate_matrix", lambda *_: endpoints)
    monkeypatch.setattr(summary, "discover_formal_cells", lambda *_: cell_dirs)
    return results_root, manifest_path


def test_build_summary_enriches_failure_inclusive_nine_cell_matrix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    results_root, manifest_path = _matrix_fixture(tmp_path, monkeypatch)

    result = summary.build_summary(
        results_root=results_root,
        manifest_path=manifest_path,
    )

    assert result["schema_version"] == "ml_ttl_p4aa_prospective_enriched_result_v1"
    assert result["failure_inclusive"] is True
    assert result["computed_token_success_direction"] is None
    assert len(result["cells"]) == 9
    assert result["failure_inclusive_endpoints"]["comparisons"] == {
        "paired": {"fixture": True}
    }
    candidate = result["arms"][CANDIDATE]
    assert candidate["failure_inclusive_endpoints"]["workflows"]["submitted"] == 9
    assert candidate["computed_tokens_by_path"] == {
        "critical_computed_prompt_tokens": 120,
        "off_critical_computed_prompt_tokens": 60,
        "setup_or_unclassified_computed_prompt_tokens": 0,
        "all_computed_prompt_tokens": 180,
        "telemetry_missing_count": 0,
        "telemetry_complete": True,
    }
    assert candidate["scheduler_service"]["retained_block_ms"]["total_block_ms"] == 300
    assert candidate["scheduler_service"]["active_sequences_mean"] == 2.0
    assert candidate["scheduler_service"]["batch_token_occupancy_mean"] == 0.125
    assert candidate["request_timing"]["request_count"] == 9
    assert candidate["request_timing"]["mean_ttft_ms"] == 11.0
    assert candidate["gpu"]["mean_gpu_utilization_percent"] == 50.0
    assert candidate["gpu"]["gpu_equivalent_seconds_per_workflow"] == 1 / 3
    stage = candidate["workflow_stage_times"]["request_stage_by_task_node"]
    assert stage["task-0"]["compress_research"]["request_count"] == 3

    fixed = result["arms"][FIXED]
    assert fixed["failure_inclusive_endpoints"]["workflows"]["submitted"] == 9
    assert fixed["request_timing"]["request_count"] == 8
    assert fixed["request_timing"]["telemetry_coverage"]["complete"] is False
    assert result["resource_budget"]["acceptable"] is True
    assert result["resource_budget"]["actual_budget_exceeded"] is False
    assert (
        result["resource_budget"]["baseline_compute_amplification_is_a_gate"] is False
    )
    assert (
        result["resource_budget"]["checks"]["candidate_compute_amplification"]["passed"]
        is True
    )
    assert result["resource_budget"]["compute_amplification_observations"][FIXED] == {
        "defined": False,
        "ratio": None,
        "observed_lower_bound_ratio": 0.6,
        "token_telemetry_complete": False,
        "token_telemetry_missing_count": 1,
    }
    assert result["resource_budget"]["computed_token_direction_is_a_gate"] is False
    token_contrast = result["enriched_point_contrasts"][f"{CANDIDATE}_vs_{FIXED}"][
        "off_critical_computed_prompt_tokens"
    ]
    assert token_contrast["comparison_complete"] is True
    assert token_contrast["interpretation"] == "complete_observed_totals"
    exposure = result["candidate_exposure_audit"]
    assert exposure["qualifying_action_count"] == 3
    assert exposure["actions_with_protected_critical_count"] == 3
    assert exposure["actions_with_released_critical_count"] == 0
    assert exposure["qualifying_actions_with_protected_critical_count"] == 3
    assert exposure["qualifying_actions_without_released_critical_count"] == 3
    assert exposure["low_value_live_recompute_event_count"] == 3
    assert exposure["low_value_live_recompute_computed_prompt_tokens"] == 30
    assert exposure["qualifying_repeat_block_ids"] == ["P1", "P2", "P3"]
    assert exposure["mainline_mechanism_interpretation_eligible"] is True
    assert exposure["affects_endpoint_inclusion"] is False


def test_resource_budget_is_the_only_compute_cost_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    results_root, manifest_path = _matrix_fixture(tmp_path, monkeypatch)
    result = summary.build_summary(
        results_root=results_root,
        manifest_path=manifest_path,
    )
    arms = copy.deepcopy(result["arms"])
    limits = result["resource_budget"]["limits"]
    arms[CANDIDATE]["gpu"]["gpu_equivalent_seconds_per_workflow"] = 2.0

    budget = summary._resource_budget(
        arms,
        limits,
        candidate_arm=CANDIDATE,
        fixed_arm=FIXED,
    )

    assert budget["acceptable"] is False
    assert budget["status"] == "PREREGISTERED_RESOURCE_BUDGET_EXCEEDED"
    assert budget["actual_budget_exceeded"] is True
    assert (
        budget["checks"]["candidate_gpu_seconds_per_workflow_vs_fixed"]["passed"]
        is False
    )
    assert budget["computed_token_direction_is_a_gate"] is False
    assert budget["only_resource_budget_overrun_marks_cost_unacceptable"] is True
