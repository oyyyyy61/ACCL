import unittest
from pathlib import Path

from ml_ttl.e1l_action_reliability import (
    _gate_summary,
    fit_logistic,
    grouped_folds,
    load_config,
    load_examples,
    predict_probability,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1l" / "configs" / "action_reliability_development_v1.json"
CONFIG_V3 = ROOT / "experiments" / "e1l" / "configs" / "action_reliability_development_v3.json"
CONFIG_E1M = ROOT / "experiments" / "e1m" / "configs" / "scenario_held_out_reliability_v1.json"


class E1lActionReliabilityTests(unittest.TestCase):
    def test_examples_have_expected_coverage(self):
        config = load_config(CONFIG)
        examples, denominator = load_examples(config)
        self.assertEqual(denominator, 486)
        self.assertEqual(len(examples), 52)
        self.assertEqual(sum(row["harmful_conditional"] for row in examples), 12)

    def test_grouped_folds_do_not_leak_cells(self):
        config = load_config(CONFIG)
        examples, _ = load_examples(config)
        folds = grouped_folds(examples, 4, 7)
        seen = set()
        for fold in folds:
            groups = {examples[index]["cv_group"] for index in fold}
            self.assertTrue(seen.isdisjoint(groups))
            seen.update(groups)
        self.assertEqual(seen, {row["cv_group"] for row in examples})

    def test_logistic_fit_is_finite(self):
        config = load_config(CONFIG)
        examples, _ = load_examples(config)
        model = fit_logistic(examples, 0.1, config)
        probabilities = [predict_probability(model, row) for row in examples]
        self.assertTrue(all(0.0 < value < 1.0 for value in probabilities))
        self.assertTrue(all(math_is_finite(value) for value in model["weights"]))

    def test_gate_summary_uses_fold_specific_thresholds(self):
        rows = [
            {"harmful_conditional": True, "beneficial_conditional": False,
             "fallback_gain_ms": 2.0},
            {"harmful_conditional": False, "beneficial_conditional": True,
             "fallback_gain_ms": -1.0},
        ]
        summary = _gate_summary(rows, [0.7, 0.7], [0.65, 0.8], 2)
        self.assertEqual(summary["fallbacks"], 1)
        self.assertEqual(summary["fallback_gain_ms_total"], 2.0)

    def test_v3_has_nonzero_prediction_risk_features(self):
        config = load_config(CONFIG_V3)
        examples, _ = load_examples(config)
        self.assertTrue(any(row["selected_min_cell_support"] > 0 for row in examples))
        self.assertTrue(any(row["selected_utility_uncertainty_ms"] > 0 for row in examples))
        model = fit_logistic(examples, 0.1, config)
        self.assertEqual(model["sample_weighting"], "absolute_fallback_gain")

    def test_e1m_folds_hold_out_complete_scenarios(self):
        config = load_config(CONFIG_E1M)
        examples, denominator = load_examples(config)
        self.assertEqual(denominator, 1944)
        folds = grouped_folds(examples, 4, 11)
        self.assertTrue(all(
            len({examples[index]["scenario_id"] for index in fold}) == 1
            for fold in folds
        ))


def math_is_finite(value):
    return value == value and abs(value) != float("inf")


if __name__ == "__main__":
    unittest.main()
