from __future__ import annotations

from ml_ttl.p4ac_capacity_matched_summary import _point_contrasts, _treatment_summary


def test_treatment_summary_requires_and_records_identity_intervention():
    actions = [
        {
            "action_id": "a1",
            "required_reclaim_blocks": 8,
            "candidate_count": 4,
            "owner_victim_generation_count": 2,
            "criticality_aware_shadow_reclaimable_blocks": 83,
            "actual_reclaimed_blocks": 84,
            "criticality_blind_capacity_block_delta": 1,
            "criticality_blind_capacity_match": True,
            "criticality_blind_alternative_candidate_count": 1,
            "criticality_blind_forced_alternative": True,
            "criticality_blind_victim_contrast": True,
            "criticality_blind_critical_tuple_contrast": True,
            "criticality_aware_shadow_subset_lease_ids": ["aware", "shared"],
            "selected_subset_lease_ids": ["blind", "shared"],
            "criticality_aware_shadow_subset": {"critical_path_weight": 1.0},
            "criticality_blind_selected_subset": {"critical_path_weight": 2.0},
        }
    ]

    summary = _treatment_summary(actions, tolerance_blocks=2)

    assert summary["treatment_applied"] is True
    assert summary["forced_alternative_count"] == 1
    assert summary["max_absolute_capacity_block_delta"] == 1


def test_point_contrasts_respect_endpoint_directions():
    aware = {
        "workflows": {
            "failure_inclusive_jct_ms_mean": 90.0,
            "failure_inclusive_jct_ms_p95": 110.0,
        },
        "throughput_workflows_per_s": 3.0,
        "slo": {"goodput_workflows_per_s": 2.0},
        "admission_wait_ms": {"all": {"p95_ms": 8.0}},
        "recomputation": {
            "computed_prompt_tokens_observed": 120.0,
            "continuation_computed_prompt_tokens_observed": 80.0,
            "compute_amplification": {"ratio": 0.4},
        },
        "victim_accounting": {
            "actual_victim_count": 6,
            "actual_reclaimed_blocks": 84,
        },
    }
    treatment = {
        "workflows": {
            "failure_inclusive_jct_ms_mean": 100.0,
            "failure_inclusive_jct_ms_p95": 100.0,
        },
        "throughput_workflows_per_s": 2.0,
        "slo": {"goodput_workflows_per_s": 1.0},
        "admission_wait_ms": {"all": {"p95_ms": 10.0}},
        "recomputation": {
            "computed_prompt_tokens_observed": 100.0,
            "continuation_computed_prompt_tokens_observed": 70.0,
            "compute_amplification": {"ratio": 0.3},
        },
        "victim_accounting": {
            "actual_victim_count": 6,
            "actual_reclaimed_blocks": 83,
        },
    }

    contrasts = _point_contrasts(aware, treatment)

    assert (
        contrasts["failure_inclusive_mean_jct_ms"][
            "aware_favorable_improvement_percent"
        ]
        == 10.0
    )
    assert (
        contrasts["throughput_workflows_per_s"][
            "aware_favorable_improvement_percent"
        ]
        == 50.0
    )
    assert contrasts["all_computed_tokens"]["favorable_direction"] is None
