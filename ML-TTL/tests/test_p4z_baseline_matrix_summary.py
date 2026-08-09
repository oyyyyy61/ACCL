from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_ttl import p4z_baseline_matrix_summary as matrix_summary

ARMS = {
    "accl_v5_action_c768": "accl-v5-action-c768",
    "fixed_observe_c768": "fixed-observe-c768",
    "continuum_v6_c768": "continuum-v6-c768",
}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fixture_matrix(root: Path) -> Path:
    block_orders = {
        "B1": (
            "accl_v5_action_c768",
            "fixed_observe_c768",
            "continuum_v6_c768",
        ),
        "B5": (
            "continuum_v6_c768",
            "accl_v5_action_c768",
            "fixed_observe_c768",
        ),
    }
    durations = {
        "accl_v5_action_c768": {"B1": 2.0, "B5": 3.0},
        "fixed_observe_c768": {"B1": 5.0, "B5": 8.0},
        "continuum_v6_c768": {"B1": 3.0, "B5": 4.0},
    }
    victims = {
        "accl_v5_action_c768": {"B1": (1, 7), "B5": (2, 9)},
        "fixed_observe_c768": {"B1": (0, 0), "B5": (0, 0)},
        "continuum_v6_c768": {"B1": (1, 5), "B5": (2, 6)},
    }
    cells = []
    for block_id, order in block_orders.items():
        order_id = ">".join(ARMS[arm] for arm in order)
        for position, arm_key in enumerate(order, start=1):
            mode = ARMS[arm_key]
            cell = {
                "matrix_id": "fixture-matrix",
                "repeat_block_id": block_id,
                "arm_key": arm_key,
                "mode": mode,
                "order_id": order_id,
                "arm_position": position,
            }
            cells.append(cell)
            cell_dir = root / f"formal_{arm_key}__{block_id}"
            cell_dir.mkdir()
            session_id = f"{arm_key}-{block_id}"
            workflow_id = "workflow-1"
            duration = durations[arm_key][block_id]
            timed_out = arm_key == "fixed_observe_c768" and block_id == "B5"
            drain = 9.0
            terminal = None if timed_out else 1.0 + duration
            common = {
                "matrix_id": "fixture-matrix",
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
                        "first_admission_mono": 1.1,
                        "drain_deadline_mono": drain,
                        "kv_blocked_before_admission": False,
                        "prompt_tokens": 20,
                        "cached_prompt_tokens": 5,
                        "is_continuation": True,
                        "request_outcome": "timed_out" if timed_out else "completed",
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
                        "workflow_terminal_mono": terminal,
                        "drain_deadline_mono": drain,
                        "outcome": "timed_out" if timed_out else "completed",
                        "valid": not timed_out,
                        "effective_prompt_tokens": 30,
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
                        "observation_end_mono": 10.0,
                    }
                ],
            )
            victim_count, reclaimed = victims[arm_key][block_id]
            adjudicated_overlap = arm_key == "continuum_v6_c768" and block_id == "B5"
            decision_checks = {
                "policy_contract_exact": True,
                "retention_contract_exact": True,
                "workflow_rows_failure_inclusive": True,
                "scientific_status_clean": True,
                "request_rows_auditable": True,
                "final_clean": True,
                "runtime_errors_recorded": True,
            }
            if adjudicated_overlap:
                decision_checks.update(
                    {
                        "continuum_v6_owner_victims_conserved": True,
                        "continuum_v6_physical_generations_conserved": True,
                        "continuum_v6_reclaimed_blocks_conserved": True,
                        "continuum_v6_action_telemetry_exact": False,
                        "victim_accounting_valid": False,
                    }
                )
            victim_checks = (
                {
                    "action_ids_unique": True,
                    "owner_victim_generations_unique": True,
                    "physical_generations_unique": False,
                    "reclaimed_blocks_one_value_per_action": True,
                    "row_shapes_valid": True,
                }
                if adjudicated_overlap
                else {}
            )
            _write_json(
                cell_dir / "result.json",
                {
                    **cell,
                    "decision": {
                        "status": (
                            "HOLD_P4Z_BASELINE_CELL"
                            if adjudicated_overlap
                            else "BASELINE_CELL_VALID"
                        ),
                        "passed": not adjudicated_overlap,
                        "checks": decision_checks,
                        "victim_accounting": {
                            "passed": not adjudicated_overlap,
                            "action_ids": (
                                ["action-1", "action-2"] if adjudicated_overlap else []
                            ),
                            "checks": victim_checks,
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
            _write_jsonl(
                cell_dir / "actions.jsonl",
                (
                    [
                        {
                            "action_id": "action-1",
                            "owner_victim_generation_ids": ["owner-1"],
                            "owner_victim_generation_count": 1,
                            "actual_reclaimed_blocks": 2,
                            "physical_generation_victim_count": 2,
                            "physical_generation_victim": physical,
                        }
                        for physical in (
                            {
                                "physical_slot": 1,
                                "allocation_generation": 1,
                                "logical_block_id": 1,
                            },
                            {
                                "physical_slot": 2,
                                "allocation_generation": 1,
                                "logical_block_id": 2,
                            },
                        )
                    ]
                    + [
                        {
                            "action_id": "action-2",
                            "owner_victim_generation_ids": ["owner-2"],
                            "owner_victim_generation_count": 1,
                            "actual_reclaimed_blocks": 4,
                            "physical_generation_victim_count": 2,
                            "physical_generation_victim": physical,
                        }
                        for physical in (
                            {
                                "physical_slot": 2,
                                "allocation_generation": 1,
                                "logical_block_id": 2,
                            },
                            {
                                "physical_slot": 3,
                                "allocation_generation": 1,
                                "logical_block_id": 3,
                            },
                        )
                    ]
                    if adjudicated_overlap
                    else []
                ),
            )

    failed_dir = root / "failed_accl_v5_action_c768__B1_failed_guard"
    failed_dir.mkdir()
    _write_json(
        failed_dir / "result.json",
        {
            "matrix_id": "fixture-matrix",
            "repeat_block_id": "B1",
            "arm_key": "accl_v5_action_c768",
        },
    )
    manifest_path = root / "matrix.json"
    _write_json(
        manifest_path,
        {
            "matrix_id": "fixture-matrix",
            "planned_repeat_count": 2,
            "bootstrap_draws": 200,
            "bootstrap_seed": 17,
            "slo_jct_ms": 7_500,
            "victim_accounting": {
                "primary_actual_victim_count_unit": ("retained_owner_victim_generation")
            },
            "cells": cells,
        },
    )
    return manifest_path


def test_aggregate_matrix_pools_duplicate_local_request_ids_and_compares_arms(
    tmp_path: Path,
) -> None:
    manifest = _fixture_matrix(tmp_path)

    result = matrix_summary.aggregate_matrix(tmp_path, manifest)

    assert result["repeat_block_ids"] == ["B1", "B5"]
    assert result["bootstrap"] == {"draws": 200, "seed": 17}
    assert len(result["cell_inclusion_audit"]) == 6
    assert all(row["included"] for row in result["cell_inclusion_audit"])
    assert result["legacy_diagnostic_adjudication"] == [
        {
            "repeat_block_id": "B5",
            "arm_key": "continuum_v6_c768",
            "artifact_directory": "formal_continuum_v6_c768__B5",
            "included": True,
            "legacy_failed_check": (
                "physical_generations_unique_global_across_actions"
            ),
            "cause": "cross_owner_physical_generation_overlap",
            "cross_action_overlap_count": 1,
            "distinct_overlapping_physical_generation_count": 1,
            "owner_victim_generations_conserved": True,
            "action_reclaimed_blocks_conserved": True,
            "per_action": [
                {
                    "action_id": "action-1",
                    "owner_victim_generation_ids": ["owner-1"],
                    "actual_reclaimed_blocks": 2,
                    "physical_generation_count": 2,
                    "physical_generations_unique_within_action": True,
                },
                {
                    "action_id": "action-2",
                    "owner_victim_generation_ids": ["owner-2"],
                    "actual_reclaimed_blocks": 4,
                    "physical_generation_count": 2,
                    "physical_generations_unique_within_action": True,
                },
            ],
            "inclusion_basis": (
                "primary retained-owner victim generations and action-attributed "
                "reclaimed blocks are conserved; the failed global physical "
                "uniqueness diagnostic is outside the common victim unit"
            ),
        }
    ]
    accl = result["arms"]["accl_v5_action_c768"]["pooled_point_metrics"]
    assert accl["workflows"]["submitted"] == 2
    assert accl["workflows"]["failure_inclusive_jct_ms_mean"] == 2_500.0
    assert accl["throughput_workflows_per_s"] == 0.1
    assert accl["slo"]["goodput_workflows_per_s"] == 0.1
    assert accl["recomputation"]["computed_prompt_tokens_observed"] == 30
    assert accl["victim_accounting"] == {
        "unit": "retained_owner_victim_generation",
        "actual_victim_count": 3,
        "actual_reclaimed_blocks": 16,
    }

    fixed = result["comparisons"]["accl_v5_action_c768_vs_fixed_observe_c768"][
        "paired_bootstrap"
    ]
    assert fixed["repeat_block_count"] == 2
    assert fixed["metrics"]["actual_victim_count"]["accl"] == 3
    assert fixed["metrics"]["actual_reclaimed_blocks"]["accl"] == 16
    assert fixed["metrics"]["actual_reclaimed_blocks"]["baseline"] == 0
    assert (
        fixed["metrics"]["actual_reclaimed_blocks"]["percent_delta_undefined_reason"]
        == "baseline_zero"
    )

    continuum = result["comparisons"]["accl_v5_action_c768_vs_continuum_v6_c768"][
        "paired_bootstrap"
    ]
    reclaimed = continuum["metrics"]["actual_reclaimed_blocks"]
    assert reclaimed["accl"] == 16
    assert reclaimed["baseline"] == 11
    assert reclaimed["absolute_delta"] == 5.0
    assert reclaimed["absolute_delta_95ci"] == [4.0, 6.0]
    favorable = result["comparisons"]["accl_v5_action_c768_vs_continuum_v6_c768"][
        "favorable_pair_counts"
    ]
    assert favorable["failure_inclusive_jct_ms_mean"]["accl_favorable_pair_count"] == 2
    assert favorable["actual_reclaimed_blocks"]["accl_favorable_pair_count"] is None


def test_prospective_accl_cross_action_physical_overlap_is_nonblocking(
    tmp_path: Path,
) -> None:
    cell = tmp_path / "prospective-accl"
    cell.mkdir()
    expected = {
        "matrix_id": "p4aa-matrix",
        "repeat_block_id": "P1",
        "arm_key": "accl_v5_adaptive_headroom_c768",
    }
    decision_checks = {
        "policy_contract_exact": True,
        "retention_contract_exact": True,
        "workflow_rows_failure_inclusive": True,
        "scientific_status_clean": True,
        "request_rows_auditable": True,
        "final_clean": True,
        "runtime_errors_recorded": True,
        "hard_action_rows_match_counters": True,
        "hard_action_rows_match_observations": True,
        "hard_applied_observations_valid": True,
        "victim_accounting_valid": False,
    }
    victim = {
        "passed": False,
        "action_ids": ["action-1", "action-2"],
        "action_count": 2,
        "actual_victim_generation_ids": ["owner-1", "owner-2"],
        "actual_victim_count": 2,
        "actual_reclaimed_blocks": 6,
        "physical_generation_victim_count": 3,
        "physical_protection_generation_edge_count": 4,
        "checks": {
            "action_ids_unique": True,
            "owner_victim_generations_unique": True,
            "physical_generations_unique": False,
            "reclaimed_blocks_one_value_per_action": True,
            "row_shapes_valid": True,
        },
    }
    decision = {
        "status": "HOLD_P4Z_BASELINE_CELL",
        "passed": False,
        "checks": decision_checks,
        "victim_accounting": victim,
    }
    shared = {
        "physical_slot": 2,
        "allocation_generation": 1,
    }
    _write_jsonl(
        cell / "actions.jsonl",
        [
            {
                "action_id": "action-1",
                "owner_victim_generation_ids": ["owner-1"],
                "owner_victim_generation_count": 1,
                "actual_reclaimed_blocks": 2,
                "physical_generation_victim_count": 2,
                "physical_generation_victims": [
                    {
                        "physical_slot": 1,
                        "allocation_generation": 1,
                    },
                    shared,
                ],
            },
            {
                "action_id": "action-2",
                "owner_victim_generation_ids": ["owner-2"],
                "owner_victim_generation_count": 1,
                "actual_reclaimed_blocks": 4,
                "physical_generation_victim_count": 2,
                "physical_generation_victims": [
                    shared,
                    {
                        "physical_slot": 3,
                        "allocation_generation": 1,
                    },
                ],
            },
        ],
    )

    adjudication = matrix_summary._legacy_physical_overlap_adjudication(
        cell, expected, decision, victim
    )
    assert adjudication is not None
    inclusion = matrix_summary._cell_inclusion_audit(
        cell, expected, {}, decision, adjudication
    )

    assert inclusion["included"] is True
    assert inclusion["allowed_diagnostic"] == (
        "cross_action_physical_overlap_outside_primary_victim_unit"
    )


def test_recorded_workflow_failure_remains_in_failure_inclusive_endpoints(
    tmp_path: Path,
) -> None:
    cell = tmp_path / "failed-workflow"
    cell.mkdir()
    expected = {
        "matrix_id": "p4aa-matrix",
        "repeat_block_id": "P1",
        "arm_key": "fixed_observe_c768",
    }
    _write_jsonl(
        cell / "workflows.jsonl",
        [
            {
                **expected,
                "workflow_id": "workflow-failed",
                "outcome": "failed",
                "valid": False,
            }
        ],
    )
    clean_snapshot = {
        "used_blocks": 0,
        "continuum_hard_retention_snapshot": {
            "active_retention_pointers": 0,
            "active_recovery_pointers": 0,
            "active_leases": 0,
            "terminal_event_reservations": 0,
        },
    }
    _write_json(cell / "initial_snapshot.json", clean_snapshot)
    _write_json(cell / "post_reset_snapshot.json", clean_snapshot)
    decision = {
        "status": "HOLD_P4Z_BASELINE_CELL",
        "passed": False,
        "checks": {
            "policy_contract_exact": True,
            "retention_contract_exact": True,
            "workflow_rows_failure_inclusive": True,
            "scientific_status_clean": True,
            "request_rows_auditable": True,
            "final_clean": False,
            "runtime_errors_recorded": True,
        },
    }
    result = {
        "errors": [
            {
                "exception_type": "RuntimeError",
                "message": "recorded workflow failure",
                "workflow_id": "workflow-failed",
            }
        ]
    }

    inclusion = matrix_summary._cell_inclusion_audit(
        cell, expected, result, decision, None
    )

    assert inclusion["included"] is True
    assert inclusion["allowed_diagnostic"] == (
        "recorded_workflow_failure_included_in_endpoints"
    )
    assert (
        inclusion["failure_inclusive_adjudication"]["failure_inclusive_jct_rule"]
        == "deadline_censored"
    )


def test_aggregate_matrix_rejects_incomparable_victim_units(tmp_path: Path) -> None:
    manifest = _fixture_matrix(tmp_path)
    result_path = tmp_path / "formal_continuum_v6_c768__B5" / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["decision"]["victim_accounting"]["unit_contract"][
        "primary_actual_victim_count_unit"
    ] = "physical_generation"
    _write_json(result_path, result)

    with pytest.raises(ValueError, match="victim unit"):
        matrix_summary.aggregate_matrix(tmp_path, manifest)
