from __future__ import annotations

import json
from pathlib import Path

from ml_ttl import p4ab_continuum_calibration as p4ab


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _request(
    *,
    turn: int,
    finish: float,
    submit: float,
    tool: str,
    evicted: bool = False,
    queue_wait_ms: float | None = None,
) -> dict:
    return {
        "session_id": "session-1",
        "program_id": "program-1",
        "node": "researcher",
        "turn_index": turn,
        "sequence": turn,
        "finish_mono": finish,
        "submit_mono": submit,
        "tool_names": [tool],
        "prior_kv_evicted": evicted,
        "queue_wait_ms": queue_wait_ms,
        "continuing": True,
        "prompt_tokens_local": 1024,
    }


def test_build_calibration_uses_only_included_cells_and_adjacent_gaps(tmp_path: Path):
    results_root = tmp_path / "results"
    included = results_root / "included"
    excluded = results_root / "excluded"
    included.mkdir(parents=True)
    excluded.mkdir(parents=True)
    _write_jsonl(
        included / "requests.jsonl",
        [
            _request(turn=0, finish=10.0, submit=9.0, tool="frozen_search"),
            _request(
                turn=1,
                finish=12.0,
                submit=10.5,
                tool="think_tool",
                evicted=True,
                queue_wait_ms=25.0,
            ),
            _request(turn=2, finish=14.0, submit=12.25, tool="frozen_fetch"),
        ],
    )
    _write_jsonl(
        excluded / "requests.jsonl",
        [_request(turn=0, finish=1.0, submit=0.0, tool="excluded_tool")],
    )
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "matrix_id": "calibration-matrix",
                "results_root": str(results_root),
                "cell_inclusion_audit": [
                    {
                        "included": True,
                        "repeat_block_id": "B1",
                        "arm_key": "continuum",
                        "artifact_directory": "included",
                    },
                    {
                        "included": False,
                        "repeat_block_id": "B1",
                        "arm_key": "excluded",
                        "artifact_directory": "excluded",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    bundle = p4ab.build_calibration_bundle(summary_path)

    assert bundle["source"]["included_cell_count"] == 1
    assert bundle["observation_counts"]["total_gap_observations"] == 2
    assert bundle["observation_counts"]["per_tool"] == {
        "frozen_search": 1,
        "think_tool": 1,
    }
    assert bundle["history_state"]["tool_durations_ms"]["frozen_search"] == [500.0]
    assert bundle["history_state"]["tool_durations_ms"]["think_tool"] == [250.0]
    assert bundle["queue_wait_calibration"]["samples"] == 1
    assert bundle["history_state"]["evicted_queue_wait_ms"] == [25.0]
    assert "excluded_tool" not in bundle["history_state"]["tool_durations_ms"]


def test_load_controller_and_replay_use_frozen_policy_inputs():
    calibration = {
        "schema_version": p4ab.SCHEMA_VERSION,
        "controller_config": {
            **p4ab.DEFAULT_CONTROLLER_CONFIG,
            "history_threshold": 1,
        },
        "policy_inputs": dict(p4ab.DEFAULT_POLICY_INPUTS),
        "history_state": {
            "schema_version": p4ab.HISTORY_SCHEMA_VERSION,
            "global_tool_durations_ms": [100.0, 200.0],
            "tool_durations_ms": {"frozen_search": [100.0, 200.0]},
            "evicted_queue_wait_ms": [],
        },
    }
    controller = p4ab.load_controller(calibration)

    result = p4ab.replay_request_decision(
        controller,
        calibration,
        {
            "continuing": True,
            "tool_names": ["frozen_search"],
            "prompt_tokens_local": 1024,
        },
        prefill_reload=lambda _: 500.0,
    )

    assert result["ttl_ms"] in {100.0, 200.0}
    assert result["ttl_decision"]["history_source"] == "tool"
    assert result["ttl_decision"]["queue_wait_ms"] == 0.0
    assert result["ttl_decision"]["natural_retention_guard_applied"] is False
    assert result["replay_uses_observed_tool_name"] is True


def test_load_frozen_controller_returns_unchanged_metadata(tmp_path: Path):
    calibration = {
        "schema_version": p4ab.SCHEMA_VERSION,
        "controller_config": dict(p4ab.DEFAULT_CONTROLLER_CONFIG),
        "policy_inputs": dict(p4ab.DEFAULT_POLICY_INPUTS),
        "history_state": {
            "schema_version": p4ab.HISTORY_SCHEMA_VERSION,
            "global_tool_durations_ms": [10.0],
            "tool_durations_ms": {"think_tool": [10.0]},
            "evicted_queue_wait_ms": [],
        },
        "artifact_marker": {"sha256": "frozen"},
    }
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(calibration), encoding="utf-8")

    controller, metadata = p4ab.load_frozen_controller(path)

    assert metadata == calibration
    assert metadata["artifact_marker"] == {"sha256": "frozen"}
    assert controller.export_state() == calibration["history_state"]


def test_replay_returns_zero_for_non_continuation():
    calibration = {
        "schema_version": p4ab.SCHEMA_VERSION,
        "controller_config": dict(p4ab.DEFAULT_CONTROLLER_CONFIG),
        "policy_inputs": dict(p4ab.DEFAULT_POLICY_INPUTS),
        "history_state": {
            "schema_version": p4ab.HISTORY_SCHEMA_VERSION,
            "global_tool_durations_ms": [],
            "tool_durations_ms": {},
            "evicted_queue_wait_ms": [],
        },
    }
    controller = p4ab.load_controller(calibration)

    result = p4ab.replay_request_decision(
        controller,
        calibration,
        {"continuing": False, "tool_names": [], "prompt_tokens_local": 50},
        prefill_reload=100.0,
    )

    assert result["ttl_ms"] == 0.0
    assert result["ttl_decision"]["history_source"] == "non_continuation_or_no_tool"
