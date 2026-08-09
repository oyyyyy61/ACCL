import tempfile
import unittest
from pathlib import Path

from ml_ttl import p4e_event_time_selective_canary as p4e
from ml_ttl.p4g_fresh_workflow_prospective import (
    EXPECTED_PRIOR_PHYSICAL_WORKFLOWS,
    EXPECTED_SESSIONS,
    EXPECTED_SOURCE_LEASES_PER_SESSION,
    EXPECTED_WORKFLOW_IDS,
    EXPECTED_WORKFLOW_RUNS,
    deployable_ttls,
    evaluate,
    preflight,
    prior_physical_workflow_ids,
)


def _comparison(jct=10.0, throughput=5.0, p95=-4.0, computed=-2.0):
    return {
        "mean_jct_improvement_pct": jct,
        "throughput_change_pct": throughput,
        "p95_jct_change_pct": p95,
        "computed_token_change_pct": computed,
    }


def _cell(arm):
    actions = 8 if arm in (p4e.COARSE_ARM, p4e.SELECTIVE_ARM) else 0
    leases = 12 if arm == p4e.COARSE_ARM else actions
    return {
        "sessions": 4,
        "workflow_runs": 60,
        "hard_lease_sources": 4 * EXPECTED_SOURCE_LEASES_PER_SESSION,
        "hard_scientific_valid": True,
        "hard_admission_counters": {
            "hard_admission_action_events": actions,
            "hard_admission_action_leases": leases,
            "hard_admission_prediction_mismatches": 0,
        },
    }


def _summary():
    order_cells = [
        {
            "comparisons": {"selective_vs_grace": _comparison()},
            "selective_action": {"events": 2},
        }
        for _ in range(4)
    ]
    cells = {arm: _cell(arm) for arm in p4e.ARMS}
    return {
        "mechanism": {
            "cells": cells,
            "comparisons": {
                "selective_vs_grace": _comparison(12.0, 6.0, -5.0, 3.0),
                "selective_vs_short": _comparison(8.0, 4.0, -3.0, -1.0),
                "selective_vs_coarse": _comparison(3.0, 2.0, -1.0, -4.0),
            },
            "telemetry": {"integrity_checks": {"exact": True}},
            "runtime_provenance": {"vllm_module_matches": True},
            "session_matrix": {
                "session_count": EXPECTED_SESSIONS,
                "workflow_run_count": EXPECTED_WORKFLOW_RUNS,
                "unique_cells": EXPECTED_SESSIONS,
                "workflow_population_matched": True,
                "paired_workflow_order_matched": True,
            },
        },
        "order_cells": order_cells,
        "order_integrity": {"factorial": True},
        "prospective_selection": {
            "workflow_ids": list(EXPECTED_WORKFLOW_IDS),
            "prior_physical_workflow_count": EXPECTED_PRIOR_PHYSICAL_WORKFLOWS,
            "prior_physical_ids_excluded": True,
            "hindsight_reuse_filter": False,
            "selection_funnel": {
                "workflow_count": 15,
                "continuation_count": 24,
                "base_selected_sources": 25,
                "oracle_selected_sources": 18,
                "filtered_false_positive_sources": 7,
            },
        },
    }


class P4gFreshWorkflowProspectiveTests(unittest.TestCase):
    def test_fresh_selection_is_exact_and_excludes_prior_physical_ids(self):
        prior = prior_physical_workflow_ids()
        self.assertEqual(len(prior), EXPECTED_PRIOR_PHYSICAL_WORKFLOWS)
        self.assertTrue(set(EXPECTED_WORKFLOW_IDS).isdisjoint(prior))
        with tempfile.TemporaryDirectory() as directory:
            check, _config, workflows = preflight(Path(directory))
        self.assertTrue(check["passed"], check["checks"])
        self.assertEqual(
            tuple(row["workflow_id"] for row in workflows), EXPECTED_WORKFLOW_IDS
        )

    def test_deployable_policy_preserves_false_positive_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            _check, _config, workflows = preflight(Path(directory))
        false_positive = next(
            row
            for row in workflows
            if any(
                ttl > 0.0 and outcome != "reuse"
                for ttl, outcome in zip(
                    deployable_ttls(row), row["raw_outcomes"], strict=True
                )
            )
        )
        self.assertTrue(
            any(
                ttl > 0.0 and outcome != "reuse"
                for ttl, outcome in zip(
                    deployable_ttls(false_positive),
                    false_positive["raw_outcomes"],
                    strict=True,
                )
            )
        )

    def test_gate_advances_material_prospective_transfer(self):
        decision = evaluate(_summary())
        self.assertEqual(decision["status"], "GO_PROSPECTIVE_TRANSFER_CANARY")
        self.assertEqual(decision["next_gate"], "FRESH_CORPUS_THREE_LOAD_CONTINUUM")

    def test_gate_reports_mixed_positive_transfer_for_replication(self):
        summary = _summary()
        summary["order_cells"][0]["comparisons"]["selective_vs_grace"] = _comparison(
            -2.0, -1.0
        )
        summary["order_cells"][1]["comparisons"]["selective_vs_grace"] = _comparison(
            -1.0, -1.0
        )
        self.assertEqual(
            evaluate(summary)["status"], "CONTINUE_PROSPECTIVE_REPLICATION"
        )

    def test_gate_holds_integrity_failure(self):
        summary = _summary()
        summary["prospective_selection"]["hindsight_reuse_filter"] = True
        self.assertEqual(
            evaluate(summary)["status"], "HOLD_PROSPECTIVE_RUNTIME_INTEGRITY"
        )


if __name__ == "__main__":
    unittest.main()
