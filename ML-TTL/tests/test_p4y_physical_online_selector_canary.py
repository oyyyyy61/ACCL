from copy import deepcopy

from ml_ttl import p4y_physical_online_selector_canary as p4y


def _subset(
    lease_ids: tuple[str, ...],
    *,
    blocks: int,
    weight: float,
    critical: int,
    confirmed: int = 0,
) -> dict:
    return {
        "lease_ids": list(lease_ids),
        "arrived_lease_count": 0,
        "confirmed_pending_lease_count": confirmed,
        "critical_pending_lease_count": critical,
        "critical_path_weight": weight,
        "remaining_horizon_token_ms": 1.0,
        "logical_ttl_token_ms": 1.0,
        "retained_tokens": blocks * 16,
        "counterfactual": {
            "kv_admission_flip": True,
            "marginal_reclaimable_blocks": blocks,
        },
    }


def test_frozen_pair_has_equal_reclaim_and_different_choices():
    branches = p4y.selected_pair()
    v4 = p4y.p4x.select_release(
        branches, p4y.P4X_CAPACITY_BLOCKS, "v4_cardinality_first"
    )
    v5 = p4y.p4x.select_release(
        branches, p4y.P4X_CAPACITY_BLOCKS, "online_expected_loss"
    )

    assert sum(branch.blocks for branch in branches) == 416
    assert v4.released_blocks == v5.released_blocks == 160
    assert tuple(sorted(v4.lease_ids)) == tuple(
        sorted(p4y.EXPECTED_SELECTIONS["v4_cardinality_first"])
    )
    assert tuple(sorted(v5.lease_ids)) == tuple(
        sorted(p4y.EXPECTED_SELECTIONS["online_expected_loss"])
    )
    assert v5.realized_loss_ms == 0.0
    assert v4.realized_loss_ms > 0.0


def test_v5_trades_cardinality_for_lower_expected_loss():
    subsets = [
        _subset(("large",), blocks=160, weight=120.0, critical=1),
        _subset(("small-a", "small-b"), blocks=160, weight=5.0, critical=2),
    ]

    assert p4y.select_v4_shadow(deepcopy(subsets))["lease_ids"] == ["large"]
    assert p4y.select_v5_shadow(deepcopy(subsets))["lease_ids"] == [
        "small-a",
        "small-b",
    ]


def test_confirmed_continuation_overrides_expected_loss():
    subsets = [
        _subset(("confirmed",), blocks=160, weight=0.1, critical=1, confirmed=1),
        _subset(("uncertain",), blocks=160, weight=20.0, critical=1),
    ]

    selected = p4y.select_v5_shadow(subsets)

    assert selected["lease_ids"] == ["uncertain"]


def test_runtime_signal_excludes_posterior_label():
    branch = p4y.selected_pair()[0]

    signal = p4y.online_signal(branch)

    assert set(signal) == {
        "source",
        "critical_probability",
        "prefix_benefit_ms",
        "expected_critical_loss_ms",
    }
    assert signal["expected_critical_loss_ms"] == branch.expected_loss_ms


def test_engine_request_suffix_matches_only_the_same_logical_request():
    logical = "p4y-pressure-0001"

    assert p4y._request_matches(logical, logical)
    assert p4y._request_matches(logical, f"{logical}-81ff0206")
    assert not p4y._request_matches(logical, "p4y-pressure-00010-81ff0206")
