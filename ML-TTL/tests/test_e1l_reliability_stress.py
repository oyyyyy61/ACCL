import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ml_ttl.e1l_reliability_stress import evaluate_coverage, execute, load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1l" / "configs" / "reliability_stress_development_v1.json"


class E1lReliabilityStressTests(unittest.TestCase):
    def test_config_is_frozen(self):
        config = load_config(CONFIG)
        self.assertEqual(config["collection"]["replicates_per_cell"], 6)
        self.assertEqual(config["utility"]["capacity_blocks"], 128)

    def test_coverage_gate_advances(self):
        config = load_config(CONFIG)
        summary = {
            "workflows": 162, "selection_conflicts": 50,
            "harmful_conflicts": 12, "beneficial_conflicts": 25,
            "equal_conflicts": 13,
            "harmful_by_workflow_type": {"join": 6, "race": 6},
            "beneficial_by_workflow_type": {"race": 10, "screen": 15},
            "harmful_by_value_profile": {}, "beneficial_by_value_profile": {},
        }
        decision = evaluate_coverage(summary, config)
        self.assertTrue(decision["passed"])

    def test_single_harmful_topology_holds(self):
        config = load_config(CONFIG)
        summary = {
            "workflows": 162, "selection_conflicts": 50,
            "harmful_conflicts": 12, "beneficial_conflicts": 25,
            "equal_conflicts": 13,
            "harmful_by_workflow_type": {"race": 12},
            "beneficial_by_workflow_type": {"race": 10, "screen": 15},
            "harmful_by_value_profile": {}, "beneficial_by_value_profile": {},
        }
        decision = evaluate_coverage(summary, config)
        self.assertFalse(decision["checks"]["harmful_topology_coverage"])

    def test_execute_passes_verified_corpus_to_collector(self):
        corpus_root = Path("/tmp/e1l-contract-corpus")
        manifest = {"files": []}
        sentinel = RuntimeError("collector contract reached")
        with TemporaryDirectory() as output_root:
            with patch(
                "ml_ttl.e1l_reliability_stress.ensure_corpus",
                return_value=(corpus_root, manifest),
            ), patch(
                "ml_ttl.e1l_reliability_stress.collect_events",
                side_effect=sentinel,
            ) as collector:
                with self.assertRaisesRegex(RuntimeError, "collector contract reached"):
                    execute(CONFIG, Path(output_root), "test")
        collector.assert_called_once()
        args = collector.call_args.args
        self.assertEqual(args[1:], (corpus_root, manifest))


if __name__ == "__main__":
    unittest.main()
