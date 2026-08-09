from __future__ import annotations

from collections import Counter

from ml_ttl import p4j_subset_limit4_canary as p4j


def _selected():
    predictions, _ = p4j.p4h.frozen_gate_population()
    config = p4j.p4h.prospective_config()
    return p4j.p4h.select_workflows(config, predictions)


def test_only_intervention_is_subset_limit() -> None:
    assert p4j.ARMS == (
        "event_grace_selective_v2_limit3",
        "event_grace_selective_v3_limit4",
    )
    assert p4j.ARM_SUBSET_LIMITS == {
        p4j.LIMIT3_ARM: 3,
        p4j.LIMIT4_ARM: 4,
    }
    assert p4j.EXPECTED_SESSIONS == 8
    assert p4j.EXPECTED_WORKFLOW_RUNS == 120


def test_ttl_values_are_identical_between_arms() -> None:
    for workflow in _selected():
        assert p4j.ttl_values(workflow, p4j.LIMIT3_ARM) == p4j.ttl_values(
            workflow, p4j.LIMIT4_ARM
        )


def test_arm_order_is_balanced() -> None:
    positions = {arm: Counter() for arm in p4j.ARMS}
    for repeat_index in range(p4j.REPEATS):
        for position, arm in enumerate(p4j.arm_order(0, repeat_index)):
            positions[arm][position] += 1
    assert all(
        positions[arm] == Counter({0: 2, 1: 2}) for arm in p4j.ARMS
    )


def test_p4i_overload_workflow_shifts_are_reproduced() -> None:
    assert [p4j.workflow_shift(index) for index in range(4)] == [10, 10, 13, 13]


def test_workflow_order_is_complete() -> None:
    workflows = _selected()
    for repeat_index in range(p4j.REPEATS):
        ordered = p4j.workflow_order(workflows, 0, repeat_index)
        assert len(ordered) == 15
        assert len({row["workflow_id"] for row in ordered}) == 15


def test_action_efficiency_counts_fallback_excess() -> None:
    row = {
        "actual_outcome": "admitted",
        "capture_repeat_index": 2,
        "prediction_consistent": True,
        "probe": {
            "revocation_applied": True,
            "progress_fallback_applied": True,
            "lease_ids": ["a", "b", "c", "d"],
            "revoked_lease_ids": ["a", "b", "c", "d"],
            "revoked_marginal_reclaimable_blocks": 255,
            "selected_subset_lease_ids": [],
            "selection_scope": (
                "exact_subsets_up_to_3_with_full_release_progress_fallback"
            ),
            "subset_counterfactuals": [],
            "subset_enumeration_complete": False,
            "counterfactual": {
                "kv_admission_flip": True,
                "marginal_reclaimable_blocks": 255,
                "full_required_blocks_now": 98,
                "full_available_blocks_now": 96,
                "step_required_blocks_now": 98,
                "step_available_blocks_now": 96,
            },
        },
    }
    summary = p4j._action_efficiency([row])
    assert summary["fallback_action_count"] == 1
    assert summary["fallback_reclaimed_blocks"] == 255
    assert summary["fallback_required_deficit_blocks"] == 2
    assert summary["fallback_repeat_indices"] == [2]
    assert summary["four_lease_action_count"] == 1
    assert summary["four_lease_exact_action_count"] == 0
    assert summary["four_lease_full_release_action_count"] == 1


def test_action_efficiency_proves_exact_four_lease_strict_subset() -> None:
    row = {
        "actual_outcome": "admitted",
        "capture_repeat_index": 3,
        "prediction_consistent": True,
        "probe": {
            "revocation_applied": True,
            "progress_fallback_applied": False,
            "lease_ids": ["a", "b", "c", "d"],
            "revoked_lease_ids": ["a"],
            "revoked_marginal_reclaimable_blocks": 64,
            "selected_subset_lease_ids": ["a"],
            "selection_scope": (
                "exact_subsets_up_to_4_with_full_release_progress_fallback"
            ),
            "subset_counterfactuals": [
                {"lease_ids": [f"lease-{index}"]} for index in range(14)
            ]
            + [{"lease_ids": ["a"]}],
            "subset_enumeration_complete": True,
            "counterfactual": {
                "kv_admission_flip": True,
                "marginal_reclaimable_blocks": 255,
                "full_required_blocks_now": 98,
                "full_available_blocks_now": 96,
                "step_required_blocks_now": 98,
                "step_available_blocks_now": 96,
            },
        },
    }
    summary = p4j._action_efficiency([row])
    assert summary["four_lease_flip_all_enumerated_15"] is True
    assert summary["four_lease_exact_action_count"] == 1
    assert summary["four_lease_strict_subset_action_count"] == 1
    assert summary["four_lease_full_release_action_count"] == 0
    assert summary["four_lease_full_release_blocks_avoided"] == 191
    assert summary["four_lease_all_actions_admit_same_step"] is True


def test_action_efficiency_handles_no_exposure() -> None:
    summary = p4j._action_efficiency([])
    assert summary["action_count"] == 0
    assert summary["reclaimed_blocks_per_action"] is None
    assert summary["four_lease_flip_probe_count"] == 0
    assert summary["four_lease_flip_all_enumerated_15"] is False
    assert summary["four_lease_all_actions_admit_same_step"] is False


def test_order_integrity_reads_actual_session_metadata() -> None:
    workflows = _selected()
    sessions = []
    for repeat_index in range(p4j.REPEATS):
        order = p4j.arm_order(0, repeat_index)
        ordered_workflows = p4j.workflow_order(workflows, 0, repeat_index)
        workflow_ids = [row["workflow_id"] for row in ordered_workflows]
        for arm_index, arm in enumerate(order):
            sessions.append(
                {
                    "repeat_index": repeat_index,
                    "arm": arm,
                    "arm_order": list(order),
                    "arm_order_index": arm_index,
                    "workflow_order": workflow_ids,
                    "workflow_rows": ordered_workflows,
                    "p4j_workflow_shift": p4j.workflow_shift(repeat_index),
                }
            )
    assert all(p4j._order_integrity(sessions, workflows).values())
    sessions[0]["arm_order_index"] = 1
    checks = p4j._order_integrity(sessions, workflows)
    assert checks["actual_arm_positions_match_frozen"] is False
    assert checks["arm_position_balanced"] is False


def test_parent_result_and_manifest_are_frozen() -> None:
    assert p4j.p4b._sha256(p4j.P4I_RESULT) == p4j.P4I_RESULT_SHA256
    assert p4j.p4b._sha256(p4j.P4I_MANIFEST) == p4j.P4I_MANIFEST_SHA256


def test_source_manifest_includes_parent_and_direct_dependencies() -> None:
    paths = p4j._source_paths()
    assert p4j.P4I_RESULT in paths
    assert p4j.Path(p4j.p4i.__file__) in paths
    for relative_path in (
        "src/ml_ttl/e1d_benefit_calibration.py",
        "src/ml_ttl/e1f_physical_ttl_value.py",
        "src/ml_ttl/e1h_workflow_holdout.py",
        "src/ml_ttl/e1l_action_reliability.py",
        "src/ml_ttl/e1o_gated_physical_canary.py",
        "src/ml_ttl/e1s_concurrency_canary.py",
        "src/ml_ttl/e1u_load_calibration.py",
    ):
        assert p4j.PROJECT_ROOT / relative_path in paths
    assert p4j.WORKSPACE_ROOT / "offload/core/continuum_ttl.py" in paths
    assert all(path in paths for path in p4j._base_config_paths())
