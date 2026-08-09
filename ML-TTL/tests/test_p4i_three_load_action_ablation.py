from __future__ import annotations

from collections import Counter, defaultdict

from ml_ttl import p4i_three_load_action_ablation as p4i


def _selected():
    predictions, _ = p4i.p4h.frozen_gate_population()
    config = p4i.p4h.prospective_config()
    return p4i.p4h.select_workflows(config, predictions)


def test_matrix_is_frozen_to_two_grace_matched_arms() -> None:
    assert p4i.ARMS == (
        "event_grace_observe",
        "event_grace_selective_v2",
    )
    assert p4i.ARM_POLICIES == {
        "event_grace_observe": "observe_only",
        "event_grace_selective_v2": "selective_episode_v2",
    }
    assert p4i.EXPECTED_SESSIONS == 24
    assert p4i.EXPECTED_WORKFLOW_RUNS == 360


def test_both_arms_use_identical_frozen_ttl_values() -> None:
    workflows = _selected()
    for workflow in workflows:
        observe = p4i.ttl_values(workflow, p4i.OBSERVE_ARM)
        selective = p4i.ttl_values(workflow, p4i.SELECTIVE_ARM)
        assert observe == selective
        assert observe == workflow["gated_conditional_ttls_ms"]


def test_arm_order_is_balanced_within_every_load() -> None:
    for load_index in range(len(p4i.LOAD_LEVELS)):
        positions: dict[str, Counter[int]] = {
            arm: Counter() for arm in p4i.ARMS
        }
        for repeat_index in range(p4i.REPEATS):
            order = p4i.arm_order(load_index, repeat_index)
            assert set(order) == set(p4i.ARMS)
            for position, arm in enumerate(order):
                positions[arm][position] += 1
        assert all(
            positions[arm] == Counter({0: 2, 1: 2}) for arm in p4i.ARMS
        )


def test_arm_and_workflow_order_are_crossed_independently() -> None:
    for load_index in range(len(p4i.LOAD_LEVELS)):
        orders_by_shift: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        for repeat_index in range(p4i.REPEATS):
            shift = p4i.workflow_shift(load_index, repeat_index)
            orders_by_shift[shift].add(
                p4i.arm_order(load_index, repeat_index)
            )
        assert len(orders_by_shift) == 2
        assert all(len(orders) == 2 for orders in orders_by_shift.values())


def test_workflow_order_is_paired_and_complete() -> None:
    workflows = _selected()
    for load_index in range(len(p4i.LOAD_LEVELS)):
        for repeat_index in range(p4i.REPEATS):
            ordered = p4i.workflow_order(
                workflows, load_index, repeat_index
            )
            assert len(ordered) == 15
            assert len({row["workflow_id"] for row in ordered}) == 15


def test_observe_trace_requires_no_actions() -> None:
    rows = [
        {
            "prediction_consistent": True,
            "probe": {
                "revocation_policy": "observe_only",
                "revocation_applied": False,
            },
        }
    ]
    summary = p4i._observe_trace(rows)
    assert summary["probe_count"] == 1
    assert summary["action_count"] == 0
    assert all(summary["checks"].values())


def test_parent_result_hash_is_frozen() -> None:
    assert p4i.p4b._sha256(p4i.P4H_RESULT) == p4i.P4H_RESULT_SHA256


def test_source_manifest_includes_direct_p4g_dependency() -> None:
    assert p4i.Path(p4i.p4g.__file__) in p4i._source_paths()
