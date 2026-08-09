import json
from types import SimpleNamespace

import pytest

from offload.benchmarks.continuum_ttl.config import (
    parse_args as parse_continuum_args,
)
from offload.benchmarks.continuum_ttl.runner import (
    _needs_independent_native_reload_calibration,
)
from offload.benchmarks.measurement.phase_order import (
    build_phase_order,
    require_phase_set,
)
from offload.benchmarks.tokencake.aggregate import SUMMARY_FIELDS, aggregate_results
from offload.benchmarks.tokencake.config import (
    DEFAULT_TOKENCAKE_PHASES,
)
from offload.benchmarks.tokencake.config import (
    parse_args as parse_tokencake_args,
)

PHASES = ("control", "candidate-a", "candidate-b", "oracle")


def test_fixed_phase_order_preserves_requested_order_and_is_reproducible():
    first = build_phase_order(
        PHASES,
        mode="fixed",
        workload_seed=7,
        order_seed=20260723,
    )
    second = build_phase_order(
        PHASES,
        mode="fixed",
        workload_seed=7,
        order_seed=20260723,
    )

    assert first == second
    assert first.requested_order == PHASES
    assert first.execution_order == PHASES
    assert len(first.digest_sha256) == 64
    assert first.to_dict()["execution_order"] == list(PHASES)


def test_continuum_cli_defaults_to_fixed_phase_order(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "continuum",
            "--model",
            "test-model",
            "--data-dir",
            "test-data",
            "--output",
            "result.json",
        ],
    )

    args = parse_continuum_args()

    assert args.phase_order == "fixed"
    assert args.phase_order_seed == 0


def test_tokencake_cli_accepts_randomized_phase_order(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "tokencake",
            "--output",
            "result.json",
            "--phase-order",
            "randomized",
            "--phase-order-seed",
            "29",
        ],
    )

    args = parse_tokencake_args()

    assert args.phase_order == "randomized"
    assert args.phase_order_seed == 29


def test_randomized_phase_order_is_stable_for_both_seeds():
    first = build_phase_order(
        PHASES,
        mode="randomized",
        workload_seed=11,
        order_seed=23,
    )
    second = build_phase_order(
        PHASES,
        mode="randomized",
        workload_seed=11,
        order_seed=23,
    )

    assert first == second
    assert set(first.execution_order) == set(PHASES)
    assert len(first.execution_order) == len(PHASES)

    observed_orders = {
        build_phase_order(
            PHASES,
            mode="randomized",
            workload_seed=seed,
            order_seed=23,
        ).execution_order
        for seed in range(8)
    }
    assert len(observed_orders) > 1


def test_phase_order_digest_covers_order_mode_and_seeds():
    baseline = build_phase_order(
        PHASES,
        mode="randomized",
        workload_seed=1,
        order_seed=2,
    )
    variants = (
        build_phase_order(
            PHASES,
            mode="fixed",
            workload_seed=1,
            order_seed=2,
        ),
        build_phase_order(
            PHASES,
            mode="randomized",
            workload_seed=2,
            order_seed=2,
        ),
        build_phase_order(
            PHASES,
            mode="randomized",
            workload_seed=1,
            order_seed=3,
        ),
        build_phase_order(
            tuple(reversed(PHASES)),
            mode="randomized",
            workload_seed=1,
            order_seed=2,
        ),
    )

    assert all(item.digest_sha256 != baseline.digest_sha256 for item in variants)


def test_phase_set_validation_accepts_permutations_and_rejects_duplicates():
    require_phase_set(reversed(PHASES), PHASES, label="trial")

    with pytest.raises(ValueError, match="incomplete phase set"):
        require_phase_set(
            ("control", "candidate-a", "candidate-a", "oracle"),
            PHASES,
            label="trial",
        )


def test_randomized_native_reference_requires_independent_calibration():
    args = SimpleNamespace(
        phase_order="randomized",
        offload_reload_cost_source="native_reference",
    )

    assert _needs_independent_native_reload_calibration(
        args,
        ("adaptive_ttl_offload", "program_fcfs_offload"),
    )

    args.phase_order = "fixed"
    assert not _needs_independent_native_reload_calibration(
        args,
        ("adaptive_ttl_offload", "program_fcfs_offload"),
    )

    args.phase_order = "randomized"
    args.offload_reload_cost_source = "prefill"
    assert not _needs_independent_native_reload_calibration(
        args,
        ("adaptive_ttl_offload", "program_fcfs_offload"),
    )


def test_tokencake_aggregate_accepts_randomized_phase_order(tmp_path):
    summary = {field: 1.0 for field in SUMMARY_FIELDS}
    summary.update(
        {
            "tokencake_time": {
                "offloaded_calls": 1,
                "offload_rate": 0.5,
                "fallback_prefetches": 0,
            },
            "tokencake_transfer_events": 1,
            "tokencake_space_updates": 1,
            "gpu_kv_usage_ratio_samples": [0.5],
        }
    )
    paths = []
    for seed, order in enumerate(
        (DEFAULT_TOKENCAKE_PHASES, tuple(reversed(DEFAULT_TOKENCAKE_PHASES)))
    ):
        path = tmp_path / f"seed-{seed}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": "tokencake_reproduction_v1",
                    "paper": "Tokencake",
                    "model": "test-model",
                    "dataset": "test-dataset",
                    "config": {"seed": seed},
                    "guardrail": {"valid": True},
                    "phases": [{"name": phase, "summary": summary} for phase in order],
                }
            ),
            encoding="utf-8",
        )
        paths.append(path)

    aggregate = aggregate_results(paths)

    assert aggregate["runs"] == 2
    assert set(aggregate["phases"]) == set(DEFAULT_TOKENCAKE_PHASES)
