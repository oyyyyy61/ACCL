import unittest

from ml_ttl.e1_predictability import (
    PaperEcdf,
    grouped_chronological_split,
    permute_split_feature_trajectories,
    run_predictability,
)
from ml_ttl.e1_trace import MEASURED_DURATION_ORIGIN, TraceEvent


def _event(
    repo_index: int,
    program_index: int,
    turn_index: int,
    large_payload: bool,
    duration_ms: float | None = None,
) -> TraceEvent:
    observed_duration = (
        300.0 if large_payload else 20.0
    ) if duration_ms is None else duration_ms
    program_id = f"repo-{repo_index}-program-{program_index}"
    return TraceEvent(
        event_id=f"{program_id}-turn-{turn_index}",
        dataset="swebench_verified",
        program_id=program_id,
        repo=f"owner/repo-{repo_index}",
        tool_name="bash",
        turn_index=turn_index,
        decision_time_s=float(repo_index * 1000 + program_index * 100 + turn_index),
        next_arrival_time_s=None,
        duration_ms=observed_duration,
        outcome="reuse",
        duration_origin=MEASURED_DURATION_ORIGIN,
        source_id="fixture",
        source_order=float(repo_index),
        features={"payload_size": 100 if large_payload else 1},
    )


def _signal_events() -> tuple[TraceEvent, ...]:
    return tuple(
        _event(
            repo_index,
            program_index,
            turn_index,
            large_payload=program_index % 2 == 1,
        )
        for repo_index in range(10)
        for program_index in range(4)
        for turn_index in range(10)
    )


def _config() -> dict:
    return {
        "schema_version": "ml_ttl_e1_predictability_config_v2",
        "experiment_id": "fixture",
        "mode": "confirmatory",
        "data": {"source_id": "fixture"},
        "split": {"group_field": "repo", "ratios": [0.6, 0.2, 0.2]},
        "methods": {
            "baseline": {
                "history_threshold": 100,
                "default_mean_ms": 1000,
            },
            "conditional": {
                "features": ["payload_size"],
                "max_numeric_thresholds": 3,
                "max_categories": 3,
                "min_branch_samples": 10,
                "min_branch_programs": 3,
                "min_branch_repos": 2,
                "branch_prior_strength": 2,
                "tool_prior_strength": 2,
                "min_validation_habs_reduction_fraction": 0.01,
            },
        },
        "metrics": {"horizons_ms": [25, 50, 100, 200, 400]},
        "statistics": {
            "bootstrap_scheme": "repo_program_hierarchical_nonparametric",
            "bootstrap_resamples": 200,
            "bootstrap_seed": 4,
            "permutation": {
                "scheme": "program_trajectory_within_signature",
                "calibration_repetitions": 19,
                "evaluation_repetitions": 19,
                "seed": 5,
                "selection_alpha": 0.05,
                "test_alpha": 0.05,
                "min_permutable_validation_programs": 2,
            },
        },
        "readiness": {
            "min_reuse_events": 100,
            "min_programs": 20,
            "min_repos": 5,
        },
        "gates": {
            "min_habs_reduction_fraction": 0.05,
            "max_calibration_relative_degradation": 0.1,
            "max_abs_control_habs_reduction_fraction": 0.05,
            "max_null_selection_rate": 0.1,
        },
        "claim_boundary": ["fixture"],
    }


class E1SplitTest(unittest.TestCase):
    def test_repo_groups_never_cross_splits(self):
        split = grouped_chronological_split(
            _signal_events(), "repo", (0.6, 0.2, 0.2)
        )
        train = set(split.train_groups)
        validation = set(split.validation_groups)
        test = set(split.test_groups)
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)

    def test_repo_stratified_program_split_keeps_programs_disjoint(self):
        split = grouped_chronological_split(
            _signal_events(),
            "program_id",
            (0.6, 0.2, 0.2),
            "repo",
        )
        train = set(split.train_groups)
        validation = set(split.validation_groups)
        test = set(split.test_groups)
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(len({event.repo for event in split.validation}), 10)
        self.assertEqual(len({event.repo for event in split.test}), 10)


class E1ModelTest(unittest.TestCase):
    def test_paper_ecdf_uses_global_fallback_at_k_boundary(self):
        events = _signal_events()[:100]
        baseline = PaperEcdf(events, history_threshold=100, default_mean_ms=1000)
        self.assertEqual(baseline.source(events[0]), "fixed_exponential")

        baseline = PaperEcdf(
            _signal_events()[:101],
            history_threshold=100,
            default_mean_ms=1000,
        )
        self.assertEqual(baseline.source(events[0]), "per_tool")

    def test_conditional_signal_reduces_held_out_brier_score(self):
        result = run_predictability(_signal_events(), _config())
        self.assertTrue(result["model_selection"]["selected"])
        self.assertGreater(
            result["test_metrics"]["habs_reduction_fraction"], 0.05
        )
        self.assertLessEqual(
            result["permutation_control"]["observed_upper_tail_p_value"],
            0.05,
        )
        self.assertTrue(result["readiness"]["confirmatory_eligible"])

    def test_permutation_is_deterministic_and_preserves_labels(self):
        split = grouped_chronological_split(
            _signal_events(), "repo", (0.6, 0.2, 0.2)
        )
        first, first_diagnostics = permute_split_feature_trajectories(split, 7)
        second, second_diagnostics = permute_split_feature_trajectories(split, 7)
        self.assertEqual(first, second)
        self.assertEqual(first_diagnostics, second_diagnostics)
        original_labels = [
            (event.event_id, event.duration_ms, event.outcome)
            for event in (*split.train, *split.validation, *split.test)
        ]
        permuted_labels = [
            (event.event_id, event.duration_ms, event.outcome)
            for event in (*first.train, *first.validation, *first.test)
        ]
        self.assertEqual(original_labels, permuted_labels)

    def test_permutation_control_is_exactly_reproducible(self):
        first = run_predictability(_signal_events(), _config())
        second = run_predictability(_signal_events(), _config())
        self.assertEqual(
            first["permutation_control"], second["permutation_control"]
        )


if __name__ == "__main__":
    unittest.main()
