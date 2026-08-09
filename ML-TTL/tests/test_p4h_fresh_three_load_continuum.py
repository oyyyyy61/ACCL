from __future__ import annotations

from collections import Counter, defaultdict

from ml_ttl import p4h_fresh_three_load_continuum as p4h


def _selected():
    predictions, _ = p4h.frozen_gate_population()
    config = p4h.prospective_config()
    return predictions, p4h.select_workflows(config, predictions)


def test_frozen_population_is_label_free_and_complete() -> None:
    rows, event_denominator = p4h.frozen_gate_population()
    assert event_denominator == 1944
    assert len(rows) == 208
    assert all(
        set(row)
        == {
            "workflow_id",
            "scenario_id",
            "workflow_type",
            "harm_probability",
            "fallback_to_per_tool",
        }
        for row in rows
    )
    assert Counter(
        (
            row["workflow_type"],
            "fallback" if row["fallback_to_per_tool"] else "retain",
        )
        for row in rows
    ) == {
        ("join", "fallback"): 32,
        ("join", "retain"): 24,
        ("race", "fallback"): 8,
        ("race", "retain"): 96,
        ("screen", "retain"): 48,
    }


def test_collection_config_manifest_accepts_recorded_relative_path() -> None:
    manifest = {
        "ML-TTL/experiments/e1u/p4h_fresh_collection_v1.json": "frozen"
    }
    assert p4h._manifest_digest_for(manifest, p4h.COLLECTION_CONFIG) == "frozen"


def test_selection_is_frozen_scenario_balanced_and_stratified() -> None:
    _, workflows = _selected()
    assert tuple(row["workflow_id"] for row in workflows) == p4h.EXPECTED_WORKFLOW_IDS
    assert Counter(row["scenario_id"] for row in workflows) == {
        "scenario_m": 4,
        "scenario_n": 4,
        "scenario_o": 4,
        "scenario_p": 3,
    }
    assert Counter(
        (row["workflow_type"], row["gate_action"]) for row in workflows
    ) == {stratum: 3 for stratum in p4h.STRATA}


def test_ttl_sources_are_arm_scoped() -> None:
    _, workflows = _selected()
    spec = workflows[1]
    assert p4h.ttl_values(spec, p4h.UNPROTECTED_ARM) == [0.0, 0.0, 0.0]
    assert p4h.ttl_values(spec, p4h.CONTINUUM_ARM) == spec[
        "per_tool_value_ttls_ms"
    ]
    assert p4h.ttl_values(spec, p4h.FIXED_ARM) == spec[
        "gated_conditional_ttls_ms"
    ]
    assert p4h.ttl_values(spec, p4h.ACCL_ARM) == spec[
        "gated_conditional_ttls_ms"
    ]


def test_arm_order_balances_every_position_within_each_load() -> None:
    for load_index in range(len(p4h.LOAD_LEVELS)):
        positions: dict[str, list[int]] = defaultdict(list)
        for repeat_index in range(p4h.REPEATS):
            order = p4h.arm_order(load_index, repeat_index)
            assert set(order) == set(p4h.ARMS)
            for position, arm in enumerate(order):
                positions[arm].append(position)
        assert all(
            sorted(positions[arm]) == list(range(len(p4h.ARMS)))
            for arm in p4h.ARMS
        )


def test_workflow_order_is_paired_and_uses_frozen_shifts() -> None:
    _, workflows = _selected()
    for load_index in range(len(p4h.LOAD_LEVELS)):
        for repeat_index in range(p4h.REPEATS):
            ordered = p4h.workflow_order(workflows, load_index, repeat_index)
            shift = p4h.workflow_shift(load_index, repeat_index)
            assert ordered == workflows[shift:] + workflows[:shift]
            assert len({row["workflow_id"] for row in ordered}) == 15


def test_selective_v2_accepts_exact_and_progress_fallback_actions() -> None:
    exact_subset = {
        "lease_ids": ["lease-a"],
        "counterfactual": {"kv_admission_flip": True},
    }
    common = {
        "revocation_policy": "selective_episode_v2",
        "revocation_applied": True,
        "counterfactual": {"kv_admission_flip": True},
        "episode_attempt_index": 2,
        "episode_blocked_ms": 0.0,
    }
    rows = [
        {
            "actual_outcome": "admitted",
            "prediction_consistent": True,
            "probe": {
                **common,
                "lease_ids": ["lease-a", "lease-b"],
                "subset_enumeration_complete": True,
                "subset_counterfactuals": [exact_subset],
                "selected_subset_lease_ids": ["lease-a"],
                "revoked_lease_ids": ["lease-a"],
                "progress_fallback_applied": False,
            },
        },
        {
            "actual_outcome": "admitted",
            "prediction_consistent": True,
            "probe": {
                **common,
                "lease_ids": ["lease-c", "lease-d", "lease-e", "lease-f"],
                "subset_enumeration_complete": False,
                "subset_counterfactuals": [],
                "selected_subset_lease_ids": [],
                "revoked_lease_ids": [
                    "lease-c",
                    "lease-d",
                    "lease-e",
                    "lease-f",
                ],
                "progress_fallback_applied": True,
            },
        },
    ]
    summary = p4h._selective_v2_trace(rows)
    assert summary["action_count"] == 2
    assert summary["exact_subset_action_count"] == 1
    assert summary["progress_fallback_action_count"] == 1
    assert all(summary["checks"].values())
