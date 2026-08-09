import unittest
from pathlib import Path

from ml_ttl.e1k_conditional_reliability import (
    apply_threshold,
    load_config,
    select_development_threshold,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1k" / "configs" / "development_select_v1.json"


class E1kConditionalReliabilityTests(unittest.TestCase):
    def test_config_freezes_threshold_grid(self):
        config = load_config(CONFIG)
        self.assertEqual(config["utility"]["capacity_blocks"], 128)
        self.assertEqual(config["gate"]["candidate_advantage_thresholds_ms"][-1], "inf")

    def test_gate_only_falls_back_on_low_advantage_conflict(self):
        rows = [
            {
                "selection_conflict": True, "conditional_advantage_ms": 1.0,
                "per_tool_action_ms": [20.0, 0.0, 0.0],
                "conditional_action_ms": [0.0, 20.0, 0.0],
                "per_tool_utility_ms": 10.0, "conditional_utility_ms": -5.0,
            },
            {
                "selection_conflict": True, "conditional_advantage_ms": 8.0,
                "per_tool_action_ms": [20.0, 0.0, 0.0],
                "conditional_action_ms": [0.0, 20.0, 0.0],
                "per_tool_utility_ms": 0.0, "conditional_utility_ms": 20.0,
            },
            {
                "selection_conflict": False, "conditional_advantage_ms": 0.0,
                "per_tool_action_ms": [20.0, 0.0, 0.0],
                "conditional_action_ms": [20.0, 0.0, 0.0],
                "per_tool_utility_ms": 10.0, "conditional_utility_ms": 10.0,
            },
        ]
        applied = apply_threshold(rows, 2.0)
        self.assertTrue(applied[0]["fallback_to_per_tool"])
        self.assertFalse(applied[1]["fallback_to_per_tool"])
        self.assertFalse(applied[2]["fallback_to_per_tool"])

    def test_development_selection_uses_realized_utility(self):
        config = load_config(CONFIG)
        config["gate"]["candidate_advantage_thresholds_ms"] = [0.0, 2.0, "inf"]
        rows = [
            {
                "selection_conflict": True, "conditional_advantage_ms": 1.0,
                "per_tool_action_ms": [20.0], "conditional_action_ms": [40.0],
                "per_tool_utility_ms": 10.0, "conditional_utility_ms": -10.0,
                "oracle_utility_ms": 10.0,
            },
            {
                "selection_conflict": True, "conditional_advantage_ms": 8.0,
                "per_tool_action_ms": [20.0], "conditional_action_ms": [40.0],
                "per_tool_utility_ms": 0.0, "conditional_utility_ms": 30.0,
                "oracle_utility_ms": 30.0,
            },
        ]
        selected, _ = select_development_threshold(rows, config)
        self.assertEqual(selected, 2.0)


if __name__ == "__main__":
    unittest.main()
