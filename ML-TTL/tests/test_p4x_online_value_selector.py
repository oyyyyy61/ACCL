from dataclasses import replace

from ml_ttl import p4x_online_value_selector as p4x


def _branch(
    lease_id: str,
    blocks: int,
    benefit_ms: float,
    probability: float,
    actual_critical: bool,
) -> p4x.BranchLease:
    return p4x.BranchLease(
        lease_id=lease_id,
        workflow_id="workflow",
        blocks=blocks,
        benefit_ms=benefit_ms,
        critical_probability=probability,
        actual_critical=actual_critical,
    )


def test_expected_loss_can_trade_one_large_critical_for_two_low_value_leases():
    branches = (
        _branch("large", 128, 200.0, 0.9, True),
        _branch("small-a", 48, 40.0, 0.1, False),
        _branch("small-b", 48, 40.0, 0.1, False),
    )

    v4 = p4x.select_release(
        branches,
        capacity_blocks=128,
        policy="v4_cardinality_first",
    )
    online = p4x.select_release(
        branches,
        capacity_blocks=128,
        policy="online_expected_loss",
    )

    assert v4.lease_ids == ("large",)
    assert online.lease_ids == ("small-a", "small-b")
    assert online.realized_loss_ms == 0.0
    assert v4.realized_loss_ms == 200.0


def test_online_selection_does_not_consume_posterior_critical_labels():
    branches = (
        _branch("a", 64, 100.0, 0.8, True),
        _branch("b", 64, 100.0, 0.2, False),
        _branch("c", 64, 100.0, 0.1, False),
    )
    counterfactual_labels = tuple(
        replace(branch, actual_critical=not branch.actual_critical)
        for branch in branches
    )

    observed = p4x.select_release(
        branches,
        capacity_blocks=128,
        policy="online_expected_loss",
    )
    relabeled = p4x.select_release(
        counterfactual_labels,
        capacity_blocks=128,
        policy="online_expected_loss",
    )

    assert observed.lease_ids == relabeled.lease_ids == ("c",)


def test_frozen_holdout_population_has_exact_race_topology():
    workflows = p4x.load_race_workflows()

    assert len(workflows) == 54
    assert all(len(branches) == 3 for branches in workflows.values())
    assert all(
        sum(branch.actual_critical for branch in branches) == 1
        for branches in workflows.values()
    )


def test_small_analysis_qualifies_the_mechanism_direction():
    result = p4x.analyze(
        pairing_repetitions=5,
        bootstrap_repetitions=499,
        shuffle_repetitions=99,
    )

    assert result["primary_pooled"]["online_gain_vs_v4_ms"] > 0.0
    assert result["pairing_robustness"]["gain_vs_v4_ms"][
        "positive_repetitions"
    ] == 5
    assert result["decision"]["checks"]["posterior_top1_exact"]
