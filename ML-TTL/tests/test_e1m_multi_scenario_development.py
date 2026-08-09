import unittest
from pathlib import Path

from ml_ttl.e1m_multi_scenario_development import load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1m" / "configs" / "multi_scenario_development_v1.json"


class E1mMultiScenarioTests(unittest.TestCase):
    def test_four_unique_scenarios(self):
        config = load_config(CONFIG)
        identifiers = [row["scenario_id"] for row in config["scenarios"]]
        self.assertEqual(len(identifiers), 4)
        self.assertEqual(len(set(identifiers)), 4)
        self.assertEqual(sum(bool(row.get("existing")) for row in config["scenarios"]), 1)


if __name__ == "__main__":
    unittest.main()
