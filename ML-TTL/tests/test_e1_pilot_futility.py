import unittest

from ml_ttl.e1_pilot_futility import (
    assign_program_folds,
    crossfit_family,
    make_futility_decision,
    permute_family_features,
    render_futility_report,
)
from ml_ttl.e1_trace import MEASURED_DURATION_ORIGIN, TraceEvent


def _events(signal: bool = True) -> tuple[TraceEvent, ...]:
    rows = []
    for repo_index in range(5):
        for program_index in range(6):
            large = program_index % 2 == 1
            for turn_index in range(5):
                duration = 600.0 if signal and large else 80.0
                rows.append(
                    TraceEvent(
                        event_id=(
                            f"repo-{repo_index}-program-{program_index}-"
                            f"turn-{turn_index}"
                        ),
                        dataset="swebench_verified",
                        program_id=f"repo-{repo_index}-program-{program_index}",
                        repo=f"owner/repo-{repo_index}",
                        tool_name="search",
                        turn_index=turn_index,
                        decision_time_s=float(len(rows)),
                        next_arrival_time_s=float(len(rows) + 1),
                        duration_ms=duration,
                        outcome="reuse",
                        duration_origin=MEASURED_DURATION_ORIGIN,
                        source_id="fixture",
                        source_order=float(program_index),
                        features={
                            "payload_size": 100 if large else 1,
                            "turn_index": turn_index,
                        },
                    )
                )
    return tuple(rows)


def _config() -> dict:
    return {
        "baseline": {"history_threshold": 100, "default_mean_ms": 1000.0},
        "model": {
            "max_numeric_thresholds": 3,
            "max_categories": 3,
            "min_branch_samples": 10,
            "min_branch_programs": 3,
            "min_branch_repos": 2,
            "branch_prior_strength": 2.0,
            "tool_prior_strength": 2.0,
            "min_validation_habs_reduction_fraction": 0.01,
        },
        "cross_fitting": {
            "folds": 5,
            "seed": 7,
            "inner_validation_offset": 1,
        },
        "metrics": {
            "horizons_ms": [100.0, 250.0, 500.0, 1000.0],
            "ttl_candidates_ms": [0.0, 100.0, 250.0, 500.0, 1000.0],
            "benefit_grid_ms": [500.0, 1000.0],
        },
        "statistics": {
            "bootstrap_scheme": "repo_program_hierarchical_nonparametric",
            "bootstrap_resamples": 100,
            "bootstrap_seed": 8,
            "shuffle_scheme": "program_trajectory_within_length_outcome",
            "shuffle_repetitions": 19,
            "shuffle_seed": 9,
        },
        "decision": {
            "min_habs_reduction_fraction": 0.05,
            "min_normalized_utility_headroom_fraction": 0.05,
            "min_nonnegative_outer_folds": 4,
            "max_development_upper_tail_p_value": 0.10,
        },
    }


class FoldAssignmentTests(unittest.TestCase):
    def test_programs_are_balanced_and_never_split(self):
        events = _events()
        assignments = assign_program_folds(events, 5, 7)
        counts = [list(assignments.values()).count(fold) for fold in range(5)]
        self.assertEqual(sorted(counts), [6, 6, 6, 6, 6])
        self.assertEqual(len(assignments), 30)


class PermutationTests(unittest.TestCase):
    def test_trajectory_permutation_preserves_labels_and_moves_features(self):
        events = _events()
        permuted, diagnostics = permute_family_features(
            events, ("payload_size",), 10
        )
        self.assertTrue(diagnostics["labels_preserved"])
        self.assertEqual(diagnostics["moved_programs"], 30)
        before = [(row.event_id, row.duration_ms, row.outcome) for row in events]
        after = [(row.event_id, row.duration_ms, row.outcome) for row in permuted]
        self.assertEqual(before, after)
        self.assertNotEqual(
            [row.features["payload_size"] for row in events],
            [row.features["payload_size"] for row in permuted],
        )


class CrossFitTests(unittest.TestCase):
    def test_clear_program_level_signal_improves_crossfit_habs(self):
        events = _events()
        assignments = assign_program_folds(events, 5, 7)
        result = crossfit_family(
            events, assignments, ("payload_size",), _config()
        )
        self.assertGreater(
            result.summary["metrics"]["habs_reduction_fraction"], 0.05
        )
        self.assertGreaterEqual(result.summary["nonnegative_outer_folds"], 4)
        self.assertEqual(result.summary["metrics"]["events"], len(events))


class DecisionTests(unittest.TestCase):
    @staticmethod
    def _family(
        observed: float, p_value: float, ceiling_habs: float, utility: float
    ) -> dict:
        return {
            "metrics": {"habs_reduction_fraction": observed},
            "nonnegative_outer_folds": 5,
            "shuffle_control": {
                "upper_tail_p_value": p_value,
                "null_habs_reduction": {"q95": 0.01},
            },
            "ceiling_habs": {"habs_reduction_fraction": ceiling_habs},
            "ttl": {
                "500.0": {"ceiling_normalized_gain_fraction": utility}
            },
        }

    def test_dynamic_support_requests_analysis_revision(self):
        weak = self._family(0.0, 1.0, 0.02, 0.02)
        strong = self._family(0.10, 0.05, 0.12, 0.08)
        families = {
            "static": weak,
            "action": strong,
            "stage": weak,
            "history": weak,
            "combined": strong,
        }
        decision = make_futility_decision(
            families, {"passed": True}, _config()
        )
        self.assertEqual(
            decision["status"], "REVISE_ANALYSIS_BEFORE_CONTINUE"
        )

    def test_low_optimistic_ceiling_stops(self):
        weak = self._family(0.0, 1.0, 0.02, 0.02)
        families = {
            name: weak
            for name in ("static", "action", "stage", "history", "combined")
        }
        decision = make_futility_decision(
            families, {"passed": True}, _config()
        )
        self.assertEqual(decision["status"], "FUTILITY_STOP")


class ReportTests(unittest.TestCase):
    def test_report_uses_canonical_reuse_event_key(self):
        family = {
            "metrics": {
                "habs_reduction_pct": 1.0,
                "habs_reduction_95ci_pct": [-1.0, 2.0],
            },
            "nonnegative_outer_folds": 3,
            "shuffle_control": {
                "null_habs_reduction": {"q95": 0.02},
                "upper_tail_p_value": 0.5,
            },
            "ceiling_habs": {"habs_reduction_fraction": 0.03},
            "ttl": {
                "500.0": {"ceiling_normalized_gain_fraction": 0.01}
            },
        }
        report = render_futility_report(
            {
                "dataset": {
                    "events": 10,
                    "programs": 2,
                    "repos": 1,
                    "reuse_events": 8,
                },
                "integrity": {"passed": True},
                "families": {"static": family},
                "decision": {"status": "INCONCLUSIVE", "rationale": "test"},
                "claim_boundary": ["development only"],
            }
        )
        self.assertIn("reuse gaps=8", report)


if __name__ == "__main__":
    unittest.main()
