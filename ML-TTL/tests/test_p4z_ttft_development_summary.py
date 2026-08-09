import copy

import pytest
from ml_ttl import p4z_ttft_development_summary as summary


def _request(
    *,
    wall_ms,
    admission_wait_ms,
    ttft_ms,
    decode_ms,
    tpot_ms,
    output_tokens,
    computed_prompt_tokens,
    first_token_mono,
    last_token_mono,
):
    return {
        "wall_ms": wall_ms,
        "admission_wait_ms": admission_wait_ms,
        "ttft_ms": ttft_ms,
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "output_tokens": output_tokens,
        "computed_prompt_tokens": computed_prompt_tokens,
        "first_token_mono": first_token_mono,
        "last_token_mono": last_token_mono,
    }


def test_timing_summary_keeps_weighted_tpot_and_concurrent_decode_span():
    rows = [
        _request(
            wall_ms=100.0,
            admission_wait_ms=10.0,
            ttft_ms=20.0,
            decode_ms=80.0,
            tpot_ms=40.0,
            output_tokens=3,
            computed_prompt_tokens=100,
            first_token_mono=1.0,
            last_token_mono=1.08,
        ),
        _request(
            wall_ms=120.0,
            admission_wait_ms=20.0,
            ttft_ms=30.0,
            decode_ms=90.0,
            tpot_ms=30.0,
            output_tokens=4,
            computed_prompt_tokens=50,
            first_token_mono=1.02,
            last_token_mono=1.11,
        ),
    ]

    timing = summary.summarize_timing(rows)
    delta = summary.compare_metric_maps(
        timing,
        {**timing, "weighted_tpot_ms": 40.0},
        ["weighted_tpot_ms"],
    )

    assert timing["mean_request_tpot_ms"] == pytest.approx(35.0)
    assert timing["weighted_tpot_ms"] == pytest.approx(34.0)
    assert timing["decode_union_span_ms"] == pytest.approx(110.0)
    assert timing["decode_transition_tokens"] == 5
    assert timing["aggregate_decode_throughput_tps"] == pytest.approx(5000 / 110)
    assert delta["weighted_tpot_ms"]["percent_delta_vs_continuum"] == pytest.approx(
        -15.0
    )


def test_bounded_adjudication_requires_prior_matching_admission_revocation():
    result = {
        "decision": {
            "status": summary.ACCL_RAW_HOLD,
            "passed": False,
            "checks": {
                summary.MISSING_STATE_CHECK: False,
                "other_check": True,
            },
            "target_probe": {
                "revocation_applied": True,
                "revoked_lease_ids": ["lease-1"],
                "lease_program_turn": {
                    "lease-1": {
                        "program_id": "program-1",
                        "expected_child_turn_index": 3,
                    }
                },
            },
        }
    }
    state_events = [
        {
            "program_id": "program-1",
            "expected_child_turn_index": 3,
            "state": "terminal_confirmed",
            "source": "topk_pruned",
            "event_mono": 10.0,
            "result": {
                "status": "missing",
                "state": "terminal_confirmed",
                "retention_key": ["run", "phase", "program-1", 3],
            },
        }
    ]
    actions = [
        {
            "action_id": "action-1",
            "decision_mono": 9.0,
            "action_release_reason": "admission_episode_selective_revocation",
            "actual_outcome": "admitted",
            "revoked_lease_ids": ["lease-1"],
            "applied_revoked_lease_ids": ["lease-1"],
            "release_acknowledged_lease_ids": ["lease-1"],
            "lease_program_ids": {"lease-1": "program-1"},
        }
    ]

    adjudication = summary.bounded_accl_adjudication(
        result, state_events, actions
    )

    assert adjudication["raw_status"] == summary.ACCL_RAW_HOLD
    assert adjudication["raw_status_unchanged"] is True
    assert adjudication["development_timing_usable"] is True
    assert adjudication["paper_system_claim_authorized"] is False

    wrong_source = copy.deepcopy(state_events)
    wrong_source[0]["source"] = "cleanup"
    rejected = summary.bounded_accl_adjudication(result, wrong_source, actions)
    assert rejected["development_timing_usable"] is False
    assert rejected["checks"]["missing_state_source_is_topk_pruned"] is False

    late_action = copy.deepcopy(actions)
    late_action[0]["decision_mono"] = 11.0
    rejected = summary.bounded_accl_adjudication(result, state_events, late_action)
    assert rejected["development_timing_usable"] is False
    assert rejected["checks"]["admission_action_precedes_missing_event"] is False
