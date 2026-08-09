import copy

import pytest

from offload.benchmarks.measurement.design import (
    build_schedule,
    validate_schedule,
)
from offload.benchmarks.measurement.stats import (
    control_repeatability,
    paired_effect,
)


def test_randomized_schedule_is_reproducible_and_paired():
    kwargs = {
        "phases": ["control", "candidate", "oracle"],
        "regimes": [{"regime_id": "short", "tokens": 256}],
        "seeds": [0, 1, 2],
        "repeats": 2,
        "design": "randomized",
        "randomization_seed": 20260723,
    }

    first = build_schedule(**kwargs)
    second = build_schedule(**kwargs)

    assert first == second
    assert validate_schedule(first) == []
    assert len(first["rows"]) == 18
    assert len({row["run_id"] for row in first["rows"]}) == 18


def test_abba_schedule_rejects_digest_tampering():
    schedule = build_schedule(
        phases=["control", "candidate"],
        regimes=[{"regime_id": "pressure"}],
        seeds=[10, 11],
        repeats=1,
        design="abba",
        randomization_seed=7,
    )
    assert validate_schedule(schedule) == []

    tampered = copy.deepcopy(schedule)
    tampered["rows"][0]["phase"] = "candidate"

    assert "schedule_sha256 mismatch" in validate_schedule(tampered)


def test_paired_effect_clusters_reused_seeds():
    rows = []
    for regime, control_value in (("a", 100.0), ("b", 200.0)):
        for seed in (0, 1, 2):
            rows.extend(
                [
                    {
                        "regime_id": regime,
                        "workload_seed": seed,
                        "repeat": 0,
                        "phase": "control",
                        "jct_ms": control_value,
                    },
                    {
                        "regime_id": regime,
                        "workload_seed": seed,
                        "repeat": 0,
                        "phase": "candidate",
                        "jct_ms": control_value / 1.1,
                    },
                ]
            )

    result = paired_effect(
        rows,
        control="control",
        candidate="candidate",
        metric="jct_ms",
        lower_is_better=True,
    )

    assert result["paired_blocks"] == 6
    assert result["independent_clusters"] == 3
    assert result["geometric_mean_ratio"] == pytest.approx(1.1)
    assert result["ci95_ratio_low"] == pytest.approx(1.1)


def test_control_repeatability_applies_relative_ci_gate():
    rows = []
    for seed, second in ((0, 100.5), (1, 99.5), (2, 100.2), (3, 99.8), (4, 100.0)):
        for position, value in ((0, 100.0), (3, second)):
            rows.append(
                {
                    "regime_id": "pressure",
                    "workload_seed": seed,
                    "repeat": 0,
                    "position": position,
                    "phase": "control",
                    "jct_ms": value,
                }
            )

    result = control_repeatability(
        rows,
        control="control",
        metric="jct_ms",
    )

    assert result["independent_clusters"] == 5
    assert result["relative_ci95_half_width"] < 0.05
    assert result["gate_passed"] is True
