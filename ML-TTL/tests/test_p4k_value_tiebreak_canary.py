from __future__ import annotations

from collections import Counter

from ml_ttl import p4k_value_tiebreak_canary as p4k


def _selected():
    predictions, _ = p4k.p4h.frozen_gate_population()
    config = p4k.p4h.prospective_config()
    return p4k.p4h.select_workflows(config, predictions)


def test_matrix_is_matched_value_tiebreak_ablation() -> None:
    assert p4k.ARMS == (
        "event_grace_selective_v2_legacy_limit4",
        "event_grace_selective_v3_ttl_value_limit4",
    )
    assert p4k.ARM_POLICIES == {
        p4k.LEGACY_ARM: "selective_episode_v2",
        p4k.VALUE_ARM: "selective_episode_v3",
    }
    assert p4k.ARM_SUBSET_LIMITS == {
        p4k.LEGACY_ARM: 4,
        p4k.VALUE_ARM: 4,
    }
    assert p4k.REPEATS == 6
    assert p4k.EXPECTED_SESSIONS == 12
    assert p4k.EXPECTED_WORKFLOW_RUNS == 180


def test_arm_order_is_balanced_and_workflow_shift_is_fixed() -> None:
    positions = {arm: Counter() for arm in p4k.ARMS}
    workflows = _selected()
    expected_order = workflows[13:] + workflows[:13]
    for repeat_index in range(p4k.REPEATS):
        for position, arm in enumerate(p4k.arm_order(0, repeat_index)):
            positions[arm][position] += 1
        assert p4k.workflow_shift(repeat_index) == 13
        assert p4k.workflow_order(workflows, 0, repeat_index) == expected_order
    assert all(
        positions[arm] == Counter({0: 3, 1: 3}) for arm in p4k.ARMS
    )


def test_ttl_values_are_identical_between_arms() -> None:
    for workflow in _selected():
        assert p4k.ttl_values(workflow, p4k.LEGACY_ARM) == p4k.ttl_values(
            workflow, p4k.VALUE_ARM
        )


def test_parent_artifacts_and_scoped_source_drift_are_frozen() -> None:
    assert p4k.p4b._sha256(p4k.P4J_RESULT) == p4k.P4J_RESULT_SHA256
    assert p4k.p4b._sha256(p4k.P4J_MANIFEST) == p4k.P4J_MANIFEST_SHA256
    assert (
        p4k.p4b._sha256(p4k.P4J_SOURCE_MANIFEST)
        == p4k.P4J_SOURCE_MANIFEST_SHA256
    )
    assert p4k._manifest_valid(p4k.P4J_RUN_DIR, p4k.P4J_MANIFEST)
    assert set(p4k._parent_source_drift()) == {
        str(path) for path in p4k.ALLOWED_PARENT_SOURCE_DRIFT
    }


def test_parent_conformance_replays_expected_signal() -> None:
    conformance = p4k._parent_conformance()
    assert conformance["passed"] is True
    metrics = conformance["metrics"]
    assert metrics["exact_action_count"] == 27
    assert metrics["legacy_replay_match_count"] == 27
    assert metrics["value_changed_action_count"] == 2
    assert metrics["value_strictly_better_action_count"] == 2
    assert metrics["runtime_reuse_loss_tokens"] == 27648
    assert metrics["value_reuse_loss_tokens"] == 25600
    assert metrics["runtime_reclaimed_blocks"] == 2034
    assert metrics["value_reclaimed_blocks"] == 2034


def test_shadow_trace_attributes_same_cost_hindsight_gain() -> None:
    arm = p4k.VALUE_ARM
    session_id = f"overload_3p8-r0-{arm}"
    workflow_id = "scenario_n::workflow-a"
    needed_program = f"e1t-{session_id}-{workflow_id}-agent-0"
    unused_program = f"e1t-{session_id}-{workflow_id}-agent-1"
    sessions = [
        {
            "arm": arm,
            "session_id": session_id,
            "workflow_rows": [
                {
                    "workflow_id": workflow_id,
                    "agents": [
                        {
                            "agent_index": 0,
                            "load_hard_lease_id": "lease-a",
                            "model_ttl_ms": 40.0,
                            "continuation_requested": True,
                        },
                        {
                            "agent_index": 1,
                            "load_hard_lease_id": "lease-b",
                            "model_ttl_ms": 10.0,
                            "continuation_requested": False,
                        },
                    ],
                }
            ],
        }
    ]
    lease_rows = [
        {
            "capture_arm": arm,
            "event_type": "acquired",
            "lease_id": "lease-a",
            "workflow_id": needed_program,
            "physical_slot": 1,
        },
        {
            "capture_arm": arm,
            "event_type": "acquired",
            "lease_id": "lease-b",
            "workflow_id": unused_program,
            "physical_slot": 2,
        },
    ]

    def subset(lease_id: str, value: float) -> dict:
        return {
            "lease_ids": [lease_id],
            "arrived_lease_count": 0,
            "retained_tokens": 16,
            "logical_ttl_token_ms": value,
            "counterfactual": {
                "kv_admission_flip": True,
                "marginal_reclaimable_blocks": 1,
                "full_available_blocks_after": 4,
                "full_required_blocks_after": 3,
                "step_available_blocks_after": 4,
                "step_required_blocks_after": 3,
            },
        }

    rows = [
        {
            "capture_repeat_index": 0,
            "prediction_consistent": True,
            "actual_outcome": "admitted",
            "probe": {
                "attempt_id": "probe-1",
                "probe_duration_ns": 100,
                "revocation_policy": "selective_episode_v3",
                "revocation_applied": True,
                "progress_fallback_applied": False,
                "subset_enumeration_complete": True,
                "lease_ids": ["lease-a", "lease-b"],
                "subset_counterfactuals": [
                    subset("lease-a", 640.0),
                    subset("lease-b", 160.0),
                ],
                "legacy_selected_subset_lease_ids": ["lease-a"],
                "ttl_value_selected_subset_lease_ids": ["lease-b"],
                "selected_subset_lease_ids": ["lease-b"],
                "revoked_lease_ids": ["lease-b"],
                "revoked_marginal_reclaimable_blocks": 1,
                "counterfactual": {"kv_admission_flip": True},
            },
        }
    ]
    trace = p4k._shadow_trace(rows, sessions, lease_rows, arm)
    assert trace["shadow_replay_exact"] is True
    assert trace["executed_policy_exact"] is True
    assert trace["changed_action_count"] == 1
    assert trace["changed_actions_same_cost"] is True
    assert trace["changed_actions_value_strictly_lower"] is True
    assert trace["changed_action_legacy_reuse_loss_tokens"] == 16
    assert trace["changed_action_value_reuse_loss_tokens"] == 0
    assert trace["changed_actions_hindsight_strict_total_gain"] is True


def test_source_manifest_includes_direct_and_parent_dependencies() -> None:
    paths = p4k._source_paths()
    assert p4k.Path(p4k.__file__) in paths
    assert p4k.PROJECT_ROOT / "tests/test_p4k_value_tiebreak_canary.py" in paths
    assert p4k.P4J_RESULT in paths
    assert p4k.P4J_MANIFEST in paths
    assert p4k.P4J_SOURCE_MANIFEST in paths
    assert all(path in paths for path in p4k.p4j._source_paths())
