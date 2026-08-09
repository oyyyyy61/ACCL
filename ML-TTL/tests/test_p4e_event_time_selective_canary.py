import unittest

from ml_ttl.p4e_event_time_selective_canary import (
    ARMS,
    COARSE_ARM,
    GRACE_ARM,
    SELECTIVE_ARM,
    SHORT_ARM,
    _arm_order,
    evaluate,
    extended_admission_counters,
    oracle_reuse_ttls,
    physical_ttl_ms,
)


def _counterfactual(flip=True):
    return {
        "kv_admission_flip": flip,
        "marginal_reclaimable_blocks": 3,
        "candidate_overlap_blocks": 0,
        "effective_capacity_gain": 3,
    }


def _observation(action=True):
    return {
        "actual_outcome": "admitted" if action else "kv_blocked",
        "prediction_consistent": True,
        "probe": {
            "episode_id": "episode-1",
            "episode_attempt_index": 2,
            "lease_ids": ["a", "b"],
            "counterfactual": _counterfactual(),
            "subset_counterfactuals": [
                {"lease_ids": ["a"], "counterfactual": _counterfactual()},
                {"lease_ids": ["b"], "counterfactual": _counterfactual(False)},
                {"lease_ids": ["a", "b"], "counterfactual": _counterfactual()},
            ],
            "probe_duration_ns": 1200,
            "revocation_applied": action,
            "revoked_lease_ids": ["a"] if action else [],
            "revoked_marginal_reclaimable_blocks": 3 if action else 0,
        },
    }


def _cell(arm, *, jct, throughput, computed, actions=0, action_leases=0):
    return {
        "arm": arm,
        "sessions": 2,
        "workflow_runs": 30,
        "workflow_jct_ms_mean": jct,
        "workflow_jct_ms_p95": jct * 2,
        "throughput_workflows_per_s_pooled": throughput,
        "computed_continuation_tokens": computed,
        "cached_continuation_tokens": 1000,
        "hard_lease_sources": 34,
        "hard_scientific_valid": True,
        "event_time": {"classified_event_time_edges": 30},
        "hard_admission_counters": {
            "hard_admission_prediction_mismatches": 0,
            "hard_admission_action_events": actions,
            "hard_admission_action_leases": action_leases,
        },
    }


def _summary():
    cells = {
        SHORT_ARM: _cell(SHORT_ARM, jct=100, throughput=2.0, computed=120),
        GRACE_ARM: _cell(GRACE_ARM, jct=140, throughput=1.5, computed=90),
        COARSE_ARM: _cell(
            COARSE_ARM,
            jct=95,
            throughput=2.1,
            computed=110,
            actions=4,
            action_leases=8,
        ),
        SELECTIVE_ARM: _cell(
            SELECTIVE_ARM,
            jct=90,
            throughput=2.2,
            computed=108,
            actions=4,
            action_leases=4,
        ),
    }
    cells[SHORT_ARM]["event_time"]["classified_event_time_edges"] = 12
    return {
        "selection_funnel": {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "cells": cells,
        "comparisons": {
            "grace_vs_short": {
                "computed_token_delta": -30,
            },
            "selective_vs_grace": {
                "mean_jct_improvement_pct": 35.0,
                "throughput_change_pct": 40.0,
            },
            "selective_vs_coarse": {
                "mean_jct_improvement_pct": 5.0,
                "computed_token_change_pct": -2.0,
            },
            "selective_vs_short": {
                "mean_jct_improvement_pct": 10.0,
            },
        },
        "repeat_comparisons": {
            "selective_vs_grace": [
                {"mean_jct_improvement_pct": 4.0},
                {"mean_jct_improvement_pct": -1.0},
            ]
        },
        "telemetry": {"integrity_checks": {"trace": True}},
        "session_matrix": {
            "session_count": 8,
            "workflow_run_count": 120,
            "unique_cells": 8,
            "workflow_population_matched": True,
            "paired_workflow_order_matched": True,
        },
        "runtime_provenance": {"vllm_module_matches": True},
    }


class P4eEventTimeSelectiveCanaryTests(unittest.TestCase):
    def test_oracle_source_filter_preserves_logical_ttls(self):
        spec = {"raw_outcomes": ["reuse", "drop", "reuse"]}
        from ml_ttl import p4b_factorized_headroom as p4b

        original = p4b._base_ttls
        try:
            p4b._base_ttls = lambda _spec: [10.0, 20.0, 0.0]
            self.assertEqual(oracle_reuse_ttls(spec), [10.0, 0.0, 0.0])
        finally:
            p4b._base_ttls = original

    def test_physical_ttl_factorization_and_arm_balance(self):
        self.assertEqual(physical_ttl_ms(10.0, SHORT_ARM), 10.0)
        self.assertEqual(physical_ttl_ms(10.0, GRACE_ARM), 250.0)
        self.assertEqual(_arm_order(0, 0), ARMS)
        self.assertEqual(_arm_order(0, 1), tuple(reversed(ARMS)))

    def test_extended_counters_include_subset_cost_and_episode(self):
        counters = extended_admission_counters([_observation()])
        self.assertEqual(counters["hard_admission_subset_counterfactuals"], 3)
        self.assertEqual(counters["hard_admission_probe_duration_ns"], 1200)
        self.assertEqual(counters["hard_admission_episodes"], 1)
        self.assertEqual(counters["max_active_lease_count"], 2)
        self.assertEqual(counters["min_action_episode_attempt"], 2)

    def test_gate_accepts_positive_selective_canary_without_unanimous_repeats(self):
        decision = evaluate(_summary())
        self.assertEqual(decision["status"], "GO_SELECTIVE_MECHANISM_CANARY")
        self.assertTrue(decision["worth_continuing"])
        self.assertEqual(
            decision["signal_checks"]["selective_positive_repeat_count"], 1
        )

    def test_gate_holds_integrity_failures(self):
        summary = _summary()
        summary["telemetry"]["integrity_checks"]["trace"] = False
        self.assertEqual(evaluate(summary)["status"], "HOLD_RUNTIME_INTEGRITY")


if __name__ == "__main__":
    unittest.main()
