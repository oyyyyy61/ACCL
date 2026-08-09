import json
from pathlib import Path

import pytest

from offload.benchmarks.measurement.history_audit import audit_history, main

TOKEN_PHASES = [
    "baseline_vllm",
    "tokencake_time",
    "oracle_keep",
    "oracle_prefetch",
    "oracle_lifecycle",
]
CONTINUUM_PHASES = [
    "program_fcfs",
    "program_fcfs_offload",
    "static_ttl_offload",
    "adaptive_ttl_offload",
]


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _legacy_trace_rows():
    return [
        {
            "event": "store_scheduled",
            "request_id": "request-1",
            "native_store_keys": 2,
        },
        {
            "event": "store_complete",
            "request_id": "request-1",
            "native_store_completed_keys": 2,
        },
        {
            "event": "load_scheduled",
            "request_id": "request-1",
            "native_load_keys": 2,
        },
        {
            "event": "load_complete",
            "request_id": "request-1",
            "native_load_completed_keys": 2,
        },
        {
            "event": "store_prefix_cache_evict_requested",
            "request_id": "request-1",
        },
    ]


def _canonical_event(event_id, action, status, operation_id):
    return {
        "schema_version": "kv_lifecycle_event_v1",
        "event_id": event_id,
        "run_id": "run-1",
        "phase": "candidate",
        "request_id": "request-1",
        "operation_id": operation_id,
        "action": action,
        "status": status,
        "timestamp_ns": len(event_id),
        "block_ids": ["block-1"],
        "block_count": 1,
        "byte_count": 1024,
    }


def _canonical_trace_rows():
    rows = []
    for action in ("save", "load", "prefetch"):
        rows.extend(
            [
                _canonical_event(
                    f"{action}-scheduled",
                    action,
                    "scheduled",
                    f"{action}-operation",
                ),
                _canonical_event(
                    f"{action}-completed",
                    action,
                    "completed",
                    f"{action}-operation",
                ),
            ]
        )
    for action in ("evict", "release", "expiry"):
        rows.append(
            _canonical_event(action, action, "completed", f"{action}-operation")
        )
    return rows


def _token_trial(seed, trace_file):
    walls = {
        "baseline_vllm": 100.0,
        "tokencake_time": 80.0,
        "oracle_keep": 90.0,
        "oracle_prefetch": 75.0,
        "oracle_lifecycle": 70.0,
    }
    phases = [
        {"name": name, "summary": {"workflow_wall_ms": walls[name]}}
        for name in TOKEN_PHASES
    ]
    phases[0]["trace_file"] = str(trace_file)
    return {"config": {"seed": seed}, "phases": phases}


def _continuum_trial(
    seed,
    cost,
    control_jct,
    trace_file,
    *,
    complete_mechanism,
):
    jct = {
        "program_fcfs": control_jct,
        "program_fcfs_offload": control_jct / 1.1,
        "static_ttl_offload": control_jct / 1.08,
        "adaptive_ttl_offload": control_jct / 1.155,
    }
    phases = []
    for name in CONTINUUM_PHASES:
        lifecycle_active = name in {"static_ttl_offload", "adaptive_ttl_offload"}
        summary_outcome = 1 if complete_mechanism and lifecycle_active else 0
        phases.append(
            {
                "name": name,
                "summary": {
                    "job_completion_ms_mean": jct[name],
                    "continuum_stats": {
                        "expired_unpins": summary_outcome,
                        "forced_unpins": summary_outcome,
                    },
                },
                "kv_cache_snapshot": {
                    "ttl_retention": {
                        "expired_blocks": 2 if lifecycle_active else 0,
                        "forced_evict_blocks": 1 if lifecycle_active else 0,
                    }
                },
            }
        )
    phases[0]["trace_file"] = str(trace_file)
    return {
        "config": {
            "seed": seed,
            "num_gpu_blocks_override": 128,
            "arrival_rate_jps": 4.0,
            "native_reload_cost_multiplier": cost,
        },
        "phases": phases,
    }


def _history_fixture(tmp_path, *, complete_components=False):
    root = tmp_path / "history"
    trace_file = root / "traces" / "events.jsonl"
    trace_rows = (
        _canonical_trace_rows() if complete_components else _legacy_trace_rows()
    )
    _write_jsonl(trace_file, trace_rows)

    for index in range(2):
        _write_json(
            root / "tokencake" / f"trial_{index}.json",
            _token_trial(0, trace_file),
        )

    for seed in (0, 1):
        for cost in (0.5, 1.0, 2.0):
            if complete_components:
                control_jct = 100.0 + (cost - 1.0) * 0.2
            elif seed == 0:
                control_jct = 100.0
            else:
                control_jct = {0.5: 80.0, 1.0: 100.0, 2.0: 120.0}[cost]
            _write_json(
                root
                / "continuum"
                / f"matrix_blocks128_jps4_cost{cost}_seed{seed}.json",
                _continuum_trial(
                    seed,
                    cost,
                    control_jct,
                    trace_file,
                    complete_mechanism=complete_components,
                ),
            )
    return root


def test_history_audit_detects_m1_failures(tmp_path):
    root = _history_fixture(tmp_path)

    report = audit_history(root)

    token_effect = report["tokencake"]["headline_speedups"]["tokencake_time"]
    assert token_effect["historical_trial_level"]["mean"] == pytest.approx(1.25)
    assert report["tokencake"]["phase_order"]["fixed_order"] is True
    assert (
        report["tokencake"]["seed_reuse"][
            "pseudoreplication_if_trials_are_inference_units"
        ]
        is True
    )

    control = report["continuum"]["control_precision"]
    assert control["relative_range"]["mean"] == pytest.approx(0.2)
    assert control["relative_range"]["ci95_half_width"] > 0.05
    assert control["gate_passed"] is False

    mechanism = report["continuum"]["mechanism_accounting"]
    assert mechanism["snapshot_block_outcomes"] > 0
    assert mechanism["summary_release_outcomes"] == 0
    assert mechanism["counter_level_mismatch"] is True

    traces = report["traces"]
    assert (
        traces["aggregate_transfer_conservation"]["save_or_store"]["conserved"] is True
    )
    assert traces["aggregate_transfer_conservation"]["load"]["conserved"] is True
    assert {"release", "prefetch", "expiry"} <= set(traces["missing_families"])
    assert traces["canonical_rows"] == 0
    assert traces["gate_passed"] is False

    assert report["gates"]["passed"] is False
    assert {finding["code"] for finding in report["findings"]} == {
        "fixed_or_unbalanced_phase_order",
        "seed_pseudoreplication",
        "control_precision_above_target",
        "lifecycle_counter_level_mismatch",
        "trace_schema_incomplete",
    }


def test_history_audit_component_gates_accept_complete_evidence(tmp_path, capsys):
    root = _history_fixture(tmp_path, complete_components=True)

    assert main([str(root)]) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["continuum"]["control_precision"]["gate_passed"] is True
    assert report["continuum"]["mechanism_accounting"]["gate_passed"] is True
    assert report["traces"]["missing_families"] == []
    assert report["traces"]["canonical_row_fraction"] == 1.0
    assert report["traces"]["gate_passed"] is True
