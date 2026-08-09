from __future__ import annotations

import json

import pytest
from ml_ttl import p4aa_prospective_exposure as exposure

RUN_ID = "run-1"
PHASE = "phase-1"


def _lease_events(prefix: str, *, decision: float) -> list[dict[str, object]]:
    programs = {
        f"{prefix}-dead": f"{prefix}:dead",
        f"{prefix}-live": f"{prefix}:live",
        f"{prefix}-critical": f"{prefix}:critical",
    }
    rows = [
        {
            "event_type": "acquired",
            "run_id": RUN_ID,
            "phase": PHASE,
            "lease_id": lease_id,
            "workflow_id": program_id,
            "source_turn_index": 0,
            "expected_child_turn_index": 1,
            "timestamp": decision - 1.0,
        }
        for lease_id, program_id in programs.items()
    ]
    rows.append(
        {
            "event_type": "terminal",
            "run_id": RUN_ID,
            "phase": PHASE,
            "lease_id": f"{prefix}-live",
            "workflow_id": programs[f"{prefix}-live"],
            "source_turn_index": 0,
            "expected_child_turn_index": 1,
            "timestamp": decision,
            "reason": exposure.SELECTIVE_RELEASE_REASON,
            "terminal_status": "cancelled",
            "operation_id": f"release-{prefix}",
        }
    )
    return rows


def _observation(
    prefix: str,
    *,
    decision: float,
    dead_flips: bool = False,
) -> dict[str, object]:
    dead = f"{prefix}-dead"
    live = f"{prefix}-live"
    critical = f"{prefix}-critical"
    return {
        "actual_outcome": "admitted",
        "prediction_consistent": True,
        "probe": {
            "attempt_id": f"action-{prefix}",
            "decision_time": decision,
            "required_reclaim_blocks": 8,
            "subset_enumeration_complete": True,
            "revocation_applied": True,
            "lease_ids": [dead, live, critical],
            "revoked_lease_ids": [live],
            "subset_counterfactuals": [
                {
                    "lease_ids": [dead],
                    "counterfactual": {
                        "kv_admission_flip": dead_flips,
                        "marginal_reclaimable_blocks": 4,
                    },
                }
            ],
        },
    }


def _requests(prefix: str, *, decision: float) -> list[dict[str, object]]:
    rows = []
    for kind in ("dead", "live", "critical"):
        rows.append(
            {
                "request_id": f"source-{prefix}-{kind}",
                "program_id": f"{prefix}:{kind}",
                "turn_index": 0,
                "scheduler_add_request_mono": decision - 2.0,
                "produced_dependency_wait_class": (
                    exposure.FANOUT_JOIN_PENDING
                    if kind == "critical"
                    else "immediate_child_pending"
                ),
            }
        )
    rows.append(
        {
            "request_id": f"child-{prefix}-live",
            "program_id": f"{prefix}:live",
            "turn_index": 1,
            # A queued child remains live until its post-action admission.
            "scheduler_add_request_mono": decision - 0.5,
            "first_admission_mono": decision + 1.0,
            "prior_kv_evicted": True,
            "computed_prompt_tokens": 32,
        }
    )
    return rows


def _coordinator(prefixes: list[str]) -> list[dict[str, object]]:
    branches = [
        {"program_id": f"{prefix}:{kind}"}
        for prefix in prefixes
        for kind in ("dead", "live", "critical")
    ]
    return [
        {
            "workflow_id": "workflow-1",
            "branches": branches,
            "selected_program_ids": [f"{prefix}:critical" for prefix in prefixes],
        }
    ]


def _fixture(*, dead_flips: bool = False) -> tuple[dict, list[dict], list[dict]]:
    decision = 10.0
    return (
        {
            "continuum_hard_admission_observations": [
                _observation("a", decision=decision, dead_flips=dead_flips)
            ],
            "continuum_hard_lease_events": _lease_events("a", decision=decision),
        },
        _requests("a", decision=decision),
        _coordinator(["a"]),
    )


def test_audit_scans_past_first_action_to_find_mainline_exposure():
    first_decision = 10.0
    second_decision = 20.0
    snapshot = {
        "continuum_hard_admission_observations": [
            _observation("first", decision=first_decision, dead_flips=True),
            _observation("second", decision=second_decision),
        ],
        "continuum_hard_lease_events": [
            *_lease_events("first", decision=first_decision),
            *_lease_events("second", decision=second_decision),
        ],
    }
    requests = [
        *_requests("first", decision=first_decision),
        *_requests("second", decision=second_decision),
    ]

    result = exposure.audit_exposure(
        snapshot,
        requests,
        _coordinator(["first", "second"]),
        run_id=RUN_ID,
        phase=PHASE,
    )

    assert result["status"] == exposure.MAINLINE_EXPOSURE_OBSERVED
    assert result["applied_action_count"] == 2
    assert result["qualifying_action_ids"] == ["action-second"]
    qualifying = result["actions"][1]
    assert qualifying["hindsight_dead_lease_ids"] == ["second-dead"]
    assert qualifying["low_value_live_lease_ids"] == ["second-live"]
    assert qualifying["simultaneous_critical_lease_ids"] == ["second-critical"]
    assert qualifying["protected_critical_lease_ids"] == ["second-critical"]
    assert (
        qualifying["low_value_live_recompute_evidence"][0]["computed_prompt_tokens"]
        == 32
    )
    assert (
        qualifying["low_value_live_recompute_evidence"][0]["child_first_admission_mono"]
        == 21.0
    )


def test_empty_dead_set_is_insufficient_without_becoming_an_audit_failure():
    snapshot, requests, coordinators = _fixture()
    probe = snapshot["continuum_hard_admission_observations"][0]["probe"]
    probe["lease_ids"].remove("a-dead")

    result = exposure.audit_exposure(
        snapshot,
        requests,
        coordinators,
        run_id=RUN_ID,
        phase=PHASE,
    )

    action = result["actions"][0]
    assert result["status"] == exposure.MAINLINE_EXPOSURE_OBSERVED
    assert action["hindsight_dead_lease_ids"] == []
    assert action["checks"]["hindsight_dead_candidate_present"] is False
    assert action["checks"]["dead_union_counterfactual_exact"] is True
    assert action["checks"]["dead_candidates_cannot_flip_admission"] is True
    assert action["dead_union_marginal_reclaimable_blocks"] == 0


@pytest.mark.parametrize(
    "corruption,expected_reason",
    [
        ("dead_flips", "dead_candidates_can_flip_admission"),
        ("child_not_evicted", "no_released_low_value_live_recompute"),
        ("critical_absent", "no_simultaneous_winner_or_fan_in_candidate"),
    ],
)
def test_missing_mainline_condition_is_diagnostic_only(corruption, expected_reason):
    snapshot, requests, coordinators = _fixture(dead_flips=corruption == "dead_flips")
    if corruption == "child_not_evicted":
        requests[-1]["prior_kv_evicted"] = False
    elif corruption == "critical_absent":
        probe = snapshot["continuum_hard_admission_observations"][0]["probe"]
        probe["lease_ids"].remove("a-critical")

    result = exposure.audit_exposure(
        snapshot,
        requests,
        coordinators,
        run_id=RUN_ID,
        phase=PHASE,
    )

    assert result["status"] == exposure.NO_MAINLINE_EXPOSURE
    assert result["affects_cell_validity"] is False
    assert expected_reason in result["actions"][0]["nonqualifying_reasons"]


def test_cell_cli_reads_artifacts_and_writes_json(tmp_path, capsys):
    snapshot, requests, coordinators = _fixture()
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / "scheduler_snapshot.json").write_text(
        json.dumps(snapshot), encoding="utf-8"
    )
    (cell / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests), encoding="utf-8"
    )
    (cell / "result.json").write_text(
        json.dumps(
            {
                "matrix_id": "matrix-1",
                "repeat_block_id": "P1",
                "arm_key": "accl_v5_adaptive_headroom_c768",
                "mode": "accl-v5-adaptive-headroom-c768",
                "run_id": RUN_ID,
                "phase": PHASE,
                "coordinators": coordinators,
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "audit.json"

    assert exposure.main([str(cell), "--output", str(output)]) == 0

    written = json.loads(output.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert written == printed
    assert written["status"] == exposure.MAINLINE_EXPOSURE_OBSERVED
    assert written["identity"]["repeat_block_id"] == "P1"
    assert set(written["source_artifacts"]) == {
        "requests.jsonl",
        "result.json",
        "scheduler_snapshot.json",
    }
