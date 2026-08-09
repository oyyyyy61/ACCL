import unittest
from pathlib import Path

from ml_ttl.e1n_freeze_reliability import read_config
from ml_ttl.e1n_confirmatory_evaluation import _cluster_bootstrap, load_config as load_evaluation
from ml_ttl.e1m_multi_scenario_development import load_config as load_collection


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "experiments" / "e1n" / "configs" / "frozen_gate_v1.json"
COLLECTION = ROOT / "experiments" / "e1n" / "configs" / "confirmatory_collection_v1.json"
EVALUATION = ROOT / "experiments" / "e1n" / "configs" / "confirmatory_evaluation_v1.json"


class E1nConfirmatoryTests(unittest.TestCase):
    def test_gate_is_frozen(self):
        config = read_config(FREEZE)
        self.assertEqual(config["model"]["l2_penalty"], 0.001)
        self.assertEqual(config["model"]["threshold"], 0.65)
        self.assertEqual(config["confirmatory_gates"]["min_positive_scenarios"], 7)

    def test_holdout_has_eight_new_unfiltered_scenarios(self):
        config = load_collection(COLLECTION)
        self.assertEqual(config["expected_scenarios"], 8)
        self.assertEqual(config["expected_existing_scenarios"], 0)
        self.assertFalse(config["require_scenario_coverage"])
        self.assertTrue(all(not row.get("existing") for row in config["scenarios"]))

    def test_evaluation_gates_match_protocol(self):
        config = load_evaluation(EVALUATION)
        self.assertEqual(config["frozen_gates"]["threshold"], 0.65)
        self.assertEqual(config["statistics"]["bootstrap_resamples"], 10000)

    def test_cluster_bootstrap_preserves_constant_gain(self):
        interval = _cluster_bootstrap([48.6] * 8, 486, 100, 9)
        self.assertAlmostEqual(interval[0], 0.1)
        self.assertAlmostEqual(interval[1], 0.1)


if __name__ == "__main__":
    unittest.main()
