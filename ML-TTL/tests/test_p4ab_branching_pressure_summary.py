from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_ttl import p4ab_branching_pressure_summary as summary

ARMS = {
    "aware": ("accl_v5_adaptive_headroom_c768", "accl-v5-adaptive-headroom-c768",),
    "criticality_blind": (
        "accl_v5_adaptive_headroom_criticality_blind_c768",
        "accl-v5-adaptive-headroom-criticality-blind-c768",
    ),
    "fixed": ("fixed_observe_c768", "fixed-observe-c768"),
    "adaptive_continuum": ("continuum_v6_adaptive_c768", "continuum-v6-adaptive-c768",),
}
ORDERS = {
    "Q1": ("aware", "criticality_blind", "fixed", "adaptive_continuum"),
    "Q2": ("criticality_blind", "fixed", "adaptive_continuum", "aware"),
    "Q3": ("fixed", "adaptive_continuum", "aware", "criticality_blind"),
    "Q4": ("adaptive_continuum", "aware", "criticality_blind", "fixed"),
}
DURATIONS = {
    "aware": (2.0, 2.5, 3.0, 3.5),
    "criticality_blind": (3.0, 3.5, 4.0, 4.5),
    "fixed": (4.0, 4.5, 5.0, 5.5),
    "adaptive_continuum": (3.5, 4.0, 4.5, 5.0),
}
WAITS = {
    "aware": 0.1,
    "criticality_blind": 0.2,
    "fixed": 0.4,
    "adaptive_continuum": 0.3,
}
VICTIMS = {
    "aware": (1, 4),
    "criticality_blind": (1, 4),
    "fixed": (0, 0),
    "adaptive_continuum": (2, 6),
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _criticality_action(
    common: dict[str, object], *, role: str, block_index: int
) -> dict[str, object]:
    aware_ids = [f"low-value-{block_index}"]
    blind_ids = [f"critical-{block_index}"]
    mechanism: dict[str, object] = {
        "action_id": f"action-{block_index}",
        "selected_subset_lease_ids": (aware_ids if role == "aware" else blind_ids),
        "criticality_aware_shadow_subset_lease_ids": aware_ids,
        "criticality_blind_budget_matched_subset_lease_ids": blind_ids,
        "criticality_aware_shadow_reclaimable_blocks": 4,
        "criticality_blind_budget_matched_reclaimable_blocks": 4,
        "criticality_blind_budget_match": True,
        "criticality_blind_deficit_match": True,
        "criticality_blind_matching_contract": (
            "same_admission_flip_arrived_count_and_victim_count"
        ),
        "criticality_blind_budget_matched_candidate_count": 2,
        "criticality_blind_victim_contrast": True,
        "criticality_release_lease_count_delta": 0,
        "criticality_release_reclaim_blocks_delta": 0,
        "progress_fallback_applied": (
            block_index == 0 if role == "aware" else block_index in {1, 3}
        ),
        "release_overshoot_blocks": (
            block_index + 1 if role == "aware" else 2 * (block_index + 1)
        ),
        "criticality_aware_shadow_subset": {
            "confirmed_pending_lease_count": 0,
            "critical_pending_lease_count": 0,
            "critical_path_weight": 0.1,
        },
        "criticality_blind_selected_subset": {
            "confirmed_pending_lease_count": 1,
            "critical_pending_lease_count": 1,
            "critical_path_weight": 2.0,
        },
        "owner_victim_generation_ids": [
            aware_ids[0] if role == "aware" else blind_ids[0]
        ],
        "owner_victim_generation_count": 1,
        "actual_reclaimed_blocks": 4,
    }
    if block_index < 2:
        return {**common, **mechanism}
    return {
        **common,
        "action_id": mechanism["action_id"],
        "probe": mechanism,
    }


def _fixture_matrix(root: Path) -> tuple[Path, dict[tuple[str, str], Path]]:
    cells: list[dict[str, object]] = []
    paths: dict[tuple[str, str], Path] = {}
    block_ids = list(ORDERS)
    for block_index, block_id in enumerate(block_ids):
        order = ORDERS[block_id]
        order_id = ">".join(ARMS[role][1] for role in order)
        for position, role in enumerate(order, start=1):
            arm_key, mode = ARMS[role]
            cell = {
                "matrix_id": "p4ab-fixture",
                "repeat_block_id": block_id,
                "arm_key": arm_key,
                "mode": mode,
                "order_id": order_id,
                "arm_position": position,
            }
            cells.append(cell)
            cell_dir = root / f"artifact-{block_id}-{role}"
            cell_dir.mkdir()
            paths[(block_id, role)] = cell_dir
            session_id = f"session-{block_id}-{role}"
            workflow_id = "workflow-1"
            timed_out = role == "fixed" and block_id == "Q4"
            duration = DURATIONS[role][block_index]
            drain = 12.0
            common = {
                "matrix_id": "p4ab-fixture",
                "repeat_block_id": block_id,
                "arm_key": arm_key,
            }
            _write_jsonl(
                cell_dir / "requests.jsonl",
                [
                    {
                        **common,
                        "request_id": "request-1",
                        "session_id": session_id,
                        "workflow_id": workflow_id,
                        "scheduler_add_request_mono": 1.0,
                        "first_admission_mono": 1.0 + WAITS[role],
                        "drain_deadline_mono": drain,
                        "kv_blocked_before_admission": role != "fixed",
                        "prompt_tokens": 100,
                        "cached_prompt_tokens": 60 - block_index,
                        "is_continuation": True,
                        "request_outcome": ("timed_out" if timed_out else "completed"),
                    }
                ],
            )
            _write_jsonl(
                cell_dir / "workflows.jsonl",
                [
                    {
                        **common,
                        "session_id": session_id,
                        "workflow_id": workflow_id,
                        "workflow_submit_mono": 1.0,
                        "workflow_terminal_mono": (
                            None if timed_out else 1.0 + duration
                        ),
                        "drain_deadline_mono": drain,
                        "outcome": "timed_out" if timed_out else "completed",
                        "valid": not timed_out,
                        "effective_prompt_tokens": 100,
                    }
                ],
            )
            _write_jsonl(
                cell_dir / "sessions.jsonl",
                [
                    {
                        **common,
                        "session_id": session_id,
                        "observation_start_mono": 0.0,
                        "observation_end_mono": 15.0,
                    }
                ],
            )
            actions = (
                [_criticality_action(common, role=role, block_index=block_index)]
                if role in {"aware", "criticality_blind"}
                else []
            )
            _write_jsonl(cell_dir / "actions.jsonl", actions)
            victim_count, reclaimed = VICTIMS[role]
            pressure_observed = not (role == "fixed" and block_id == "Q2")
            _write_json(
                cell_dir / "result.json",
                {
                    **cell,
                    "decision": {
                        "status": (
                            "CELL_VALID" if pressure_observed else "HOLD_NO_EXPOSURE"
                        ),
                        "passed": pressure_observed,
                        "checks": {"causal_pressure_probe_observed": pressure_observed},
                        "victim_accounting": {
                            "actual_victim_count": victim_count,
                            "actual_reclaimed_blocks": reclaimed,
                            "unit_contract": {
                                "primary_actual_victim_count_unit": (
                                    "retained_owner_victim_generation"
                                )
                            },
                        },
                    },
                },
            )

    manifest = root / "matrix.json"
    _write_json(
        manifest,
        {
            "matrix_id": "p4ab-fixture",
            "planned_repeat_count": 4,
            "bootstrap_draws": 300,
            "bootstrap_seed": 20260807,
            "slo_jct_ms": 5_500,
            "candidate_arm_key": ARMS["aware"][0],
            "baseline_arm_keys": [
                ARMS["criticality_blind"][0],
                ARMS["fixed"][0],
                ARMS["adaptive_continuum"][0],
            ],
            "computed_token_success_direction": None,
            "victim_accounting": {
                "primary_actual_victim_count_unit": ("retained_owner_victim_generation")
            },
            "cells": cells,
        },
    )
    return manifest, paths


def test_aggregate_is_failure_inclusive_and_keeps_complete_no_exposure_cell(
    tmp_path: Path,
) -> None:
    manifest, _ = _fixture_matrix(tmp_path)

    result = summary.aggregate_matrix(tmp_path, manifest)

    aware = ARMS["aware"][0]
    fixed = ARMS["fixed"][0]
    assert result["failure_inclusive"] is True
    assert result["uncertainty_interpretation"] == {
        "repeat_block_count": 4,
        "paired_repeat_block_bootstrap_informative": True,
        "confidence_interval_status": "available_across_repeat_blocks",
        "reporting_rule": "report paired repeat-block bootstrap intervals",
    }
    assert len(result["cell_inclusion_audit"]) == 16
    no_exposure = next(
        row
        for row in result["cell_inclusion_audit"]
        if row["repeat_block_id"] == "Q2" and row["arm_key"] == fixed
    )
    assert no_exposure["decision_passed"] is False
    assert no_exposure["included"] is True
    assert no_exposure["exposure_diagnostics"]["used_for_endpoint_inclusion"] is False
    fixed_metrics = result["arms"][fixed]["pooled_point_metrics"]["workflows"]
    assert fixed_metrics["submitted"] == 4
    assert fixed_metrics["valid_completed"] == 3
    assert fixed_metrics["timed_out"] == 1
    assert fixed_metrics["failure_inclusive_jct_ms_mean"] == pytest.approx(6125.0)

    assert len(result["comparisons"]) == 3
    comparison = result["comparisons"][f"{aware}_vs_{fixed}"]
    metrics = comparison["paired_bootstrap"]["metrics"]
    assert metrics["failure_inclusive_jct_ms_mean"]["absolute_delta"] < 0
    assert metrics["failure_inclusive_jct_ms_p95"]["absolute_delta"] < 0
    assert metrics["throughput_workflows_per_s"]["absolute_delta"] > 0
    assert metrics["slo_goodput_workflows_per_s"]["absolute_delta"] > 0
    assert metrics["admission_wait_p95_ms"]["absolute_delta"] < 0
    assert metrics["actual_victim_count"]["analysis_role"] == ("mechanism_descriptor")
    assert "actual_reclaimed_blocks" in metrics
    assert metrics["continuation_computed_tokens"]["favorable_direction"] is None
    assert metrics["continuation_computed_tokens"]["analysis_role"] == (
        "descriptive_compute_cost"
    )
    assert (
        result["computed_token_interpretation"]["directional_success_requirement"]
        is None
    )


def test_single_repeat_uncertainty_is_explicitly_point_estimate_only() -> None:
    assert summary._uncertainty_interpretation(("H1",)) == {
        "repeat_block_count": 1,
        "paired_repeat_block_bootstrap_informative": False,
        "confidence_interval_status": "unavailable_single_repeat",
        "reporting_rule": (
            "report point estimates only; numeric bootstrap quantiles collapse to "
            "the single repeat and do not measure run-to-run uncertainty"
        ),
    }


def test_action_contrast_accepts_flat_and_probe_telemetry(tmp_path: Path) -> None:
    manifest, _ = _fixture_matrix(tmp_path)

    result = summary.aggregate_matrix(tmp_path, manifest)

    aware = result["criticality_treatment_evidence"]["aware_action_contrast"]
    blind = result["criticality_treatment_evidence"]["blind_action_contrast"]
    assert aware["criticality_contrast_action_count"] == 4
    assert aware["nested_probe_compatibility_action_count"] == 2
    assert aware["reported_budget_matched_action_count"] == 4
    assert aware["reported_deficit_matched_action_count"] == 4
    assert aware["multiple_matched_candidate_action_count"] == 4
    assert aware["victim_identity_contrast_action_count"] == 4
    assert aware["runtime_selection_matches_treatment_action_count"] == 4
    assert blind["runtime_selection_matches_treatment_action_count"] == 4
    assert aware["aware_releases_fewer_critical_pending_leases_action_count"] == 4
    assert aware["aware_releases_fewer_confirmed_pending_leases_action_count"] == 4
    assert aware["aware_has_lower_critical_path_weight_action_count"] == 4
    conservation = aware["release_budget_delta_conservation"]
    assert conservation["derived_release_lease_count_delta_total"] == 0
    assert conservation["derived_release_reclaim_blocks_delta_total"] == 0
    assert conservation["recorded_delta_mismatch_action_ids"] == []
    assert conservation["conserved"] is True


def test_controller_exposure_is_aggregated_for_each_arm(tmp_path: Path) -> None:
    manifest, _ = _fixture_matrix(tmp_path)

    result = summary.aggregate_matrix(tmp_path, manifest)

    aware = result["arms"][ARMS["aware"][0]]["action_level_controller_exposure"]
    blind = result["arms"][ARMS["criticality_blind"][0]][
        "action_level_controller_exposure"
    ]
    fixed = result["arms"][ARMS["fixed"][0]]["action_level_controller_exposure"]
    assert aware == {
        "action_row_count": 4,
        "progress_fallback_telemetry_action_count": 4,
        "progress_fallback_telemetry_complete": True,
        "progress_fallback_applied_action_count": 1,
        "progress_fallback_applied_observed_action_count": 1,
        "release_overshoot_telemetry_action_count": 4,
        "release_overshoot_telemetry_complete": True,
        "release_overshoot_positive_action_count": 4,
        "release_overshoot_positive_observed_action_count": 4,
        "release_overshoot_blocks_total": 10,
        "release_overshoot_blocks_observed_total": 10,
        "release_overshoot_blocks_mean_per_reported_action": 2.5,
    }
    assert blind["progress_fallback_applied_action_count"] == 2
    assert blind["release_overshoot_blocks_total"] == 20
    assert blind["release_overshoot_blocks_mean_per_reported_action"] == 5.0
    assert fixed["action_row_count"] == 0
    assert fixed["progress_fallback_applied_action_count"] == 0
    assert fixed["release_overshoot_blocks_total"] == 0

    legacy = summary._action_controller_exposure_summary([{"action_id": "legacy"}])
    assert legacy["progress_fallback_telemetry_complete"] is False
    assert legacy["progress_fallback_applied_action_count"] is None
    assert legacy["release_overshoot_telemetry_complete"] is False
    assert legacy["release_overshoot_blocks_total"] is None


def test_d2_legacy_intermediate_truncation_is_normalized_in_memory() -> None:
    requests = [
        {
            "session_id": "session-d2",
            "workflow_id": "workflow-d2",
            "request_id": "compress",
            "node": "compress_research",
            "program_id": "workflow-d2:single:compress_research:one",
            "finish_reason": "length",
            "truncated": True,
            "failure": False,
            "drain_deadline_mono": 20.0,
        },
        {
            "session_id": "session-d2",
            "workflow_id": "workflow-d2",
            "request_id": "final",
            "node": "final_report_generation",
            "program_id": "workflow-d2:single:final_report_generation:two",
            "finish_reason": "stop",
            "truncated": False,
            "failure": False,
            "drain_deadline_mono": 20.0,
        },
    ]
    workflows = [
        {
            "session_id": "session-d2",
            "workflow_id": "workflow-d2",
            "task_id": "deepresearchbench-en-094",
            "workflow_submit_mono": 1.0,
            "workflow_terminal_mono": None,
            "execution_terminal_mono": 8.0,
            "drain_deadline_mono": 20.0,
            "frozen_drain_deadline_mono": 20.0,
            "outcome": "truncated",
            "valid": False,
            "final_report": "complete report",
        }
    ]
    sessions = [
        {
            "session_id": "session-d2",
            "observation_start_mono": 0.0,
            "observation_end_mono": 20.0,
        }
    ]
    raw = json.dumps([requests, workflows, sessions], sort_keys=True)

    (
        normalized_requests,
        normalized_workflows,
        normalized_sessions,
        audit,
    ) = summary._normalize_legacy_intermediate_truncations(
        requests,
        workflows,
        sessions,
        matrix_id="deepresearchbench_odr_mainline_validation_c512_d2_v1",
        repeat_block_id="D2",
    )

    assert json.dumps([requests, workflows, sessions], sort_keys=True) == raw
    assert normalized_workflows[0]["outcome"] == "completed"
    assert normalized_workflows[0]["valid"] is True
    assert normalized_workflows[0]["workflow_terminal_mono"] == 8.0
    assert normalized_workflows[0]["drain_deadline_mono"] == 8.0
    assert normalized_workflows[0]["intermediate_truncated_request_nodes"] == [
        "compress_research"
    ]
    assert normalized_sessions[0]["observation_end_mono"] == 8.0
    assert {row["drain_deadline_mono"] for row in normalized_requests} == {8.0}
    assert audit["raw_artifacts_modified"] is False
    assert audit["candidate_workflow_count"] == 1
    assert audit["normalized_workflow_count"] == 1
    assert audit["normalized_session_count"] == 1
    assert audit["request_drain_update_count"] == 2
    candidate = audit["workflow_candidates"][0]
    assert candidate["normalized"] is True
    assert all(candidate["checks"].values())
    assert candidate["truncated_nodes"] == ["compress_research"]


def test_d2_legacy_normalization_preserves_final_truncation_and_failure() -> None:
    requests = [
        {
            "session_id": "session-d2",
            "workflow_id": "final-truncated",
            "node": "final_report_generation",
            "finish_reason": "length",
            "truncated": True,
            "failure": False,
            "drain_deadline_mono": 20.0,
        },
        {
            "session_id": "session-d2",
            "workflow_id": "request-failed",
            "node": "compress_research",
            "finish_reason": "length",
            "truncated": True,
            "failure": False,
            "drain_deadline_mono": 20.0,
        },
        {
            "session_id": "session-d2",
            "workflow_id": "request-failed",
            "node": "final_report_generation",
            "finish_reason": "stop",
            "truncated": False,
            "failure": True,
            "drain_deadline_mono": 20.0,
        },
    ]
    workflows = [
        {
            "session_id": "session-d2",
            "workflow_id": workflow_id,
            "workflow_submit_mono": 1.0,
            "workflow_terminal_mono": None,
            "execution_terminal_mono": 8.0,
            "drain_deadline_mono": 20.0,
            "frozen_drain_deadline_mono": 20.0,
            "outcome": "truncated",
            "valid": False,
            "final_report": "report",
        }
        for workflow_id in ("final-truncated", "request-failed")
    ]
    sessions = [
        {
            "session_id": "session-d2",
            "observation_start_mono": 0.0,
            "observation_end_mono": 20.0,
        }
    ]

    (
        _,
        normalized_workflows,
        normalized_sessions,
        audit,
    ) = summary._normalize_legacy_intermediate_truncations(
        requests,
        workflows,
        sessions,
        matrix_id="deepresearchbench_odr_mainline_validation_c512_d2_v1",
        repeat_block_id="D2",
    )

    assert [row["outcome"] for row in normalized_workflows] == [
        "truncated",
        "truncated",
    ]
    assert normalized_sessions[0]["observation_end_mono"] == 20.0
    assert audit["candidate_workflow_count"] == 2
    assert audit["normalized_workflow_count"] == 0
    by_id = {row["workflow_id"]: row for row in audit["workflow_candidates"]}
    assert (
        by_id["final-truncated"]["checks"]["all_truncated_nodes_non_final_report"]
        is False
    )
    assert by_id["request-failed"]["checks"]["no_request_failure_or_timeout"] is False


def test_missing_action_artifact_fails_only_when_no_complete_cell_exists(
    tmp_path: Path,
) -> None:
    manifest, paths = _fixture_matrix(tmp_path)
    (paths[("Q2", "fixed")] / "actions.jsonl").unlink()

    with pytest.raises(ValueError, match="missing complete artifact directories"):
        summary.aggregate_matrix(tmp_path, manifest)


def test_cli_writes_summary(tmp_path: Path) -> None:
    manifest, _ = _fixture_matrix(tmp_path)
    output = tmp_path / "summary" / "result.json"

    assert (
        summary.main(
            [
                "--results-root",
                str(tmp_path),
                "--matrix-manifest",
                str(manifest),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    value = json.loads(output.read_text(encoding="utf-8"))
    assert value["schema_version"] == summary.SCHEMA_VERSION
    assert len(value["cell_inclusion_audit"]) == 16


def test_gpu_sample_path_accepts_arm_key_named_logs(tmp_path: Path) -> None:
    expected = {
        "repeat_block_id": "Q1",
        "arm_position": 2,
        "mode": "accl-v5-adaptive-headroom-c768",
        "arm_key": "accl_v5_adaptive_headroom_c768",
    }
    arm_key_path = tmp_path / "Q1_p2_accl_v5_adaptive_headroom_c768_gpu_samples.csv"
    arm_key_path.write_text("sample\n", encoding="utf-8")

    assert summary._gpu_sample_path_for_cell(tmp_path, expected) == arm_key_path
