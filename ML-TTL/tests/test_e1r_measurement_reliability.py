import copy
import unittest
from pathlib import Path

from ml_ttl.e1r_measurement_reliability import control_equivalence, load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1r" / "configs" / "measurement_reliability_single_4090_v1.json"


def _details():
    rows = []
    for index in range(72):
        difference = 0
        if index == 0:
            difference = 1008
        elif index == 1:
            difference = -1008
        control = [[32, 1024], [1040, 16], [None, None]]
        gated = copy.deepcopy(control)
        if difference > 0:
            gated[0] = [1040, 16]
        elif difference < 0:
            control[0] = [1040, 16]
        rows.append({
            "workflow_id": f"workflow-{index % 6}",
            "repeat_index": index // 6,
            "token_agreement": difference == 0,
            "gated_token_signature": gated,
            "control_token_signature": control,
            "jct_difference_ms": difference / 10.5,
        })
    return rows


class E1rMeasurementReliabilityTests(unittest.TestCase):
    def test_resolved_config_is_frozen(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["repeats"], 12)
        self.assertEqual(config["measurement"]["expected_trials"], 216)
        self.assertEqual(config["gates"]["expected_same_action_pairs"], 72)

    def test_balanced_discrete_events_have_zero_mean_bias(self):
        config = load_config(CONFIG)
        result = control_equivalence(_details(), config)
        self.assertEqual(result["pairs"], 72)
        self.assertEqual(result["mean_computed_token_difference"], 0.0)
        self.assertGreater(result["token_agreement_fraction"], 0.9)
        self.assertLessEqual(abs(result["jct_difference_90ci_ms"][0]), 10.0)
        self.assertLessEqual(abs(result["jct_difference_90ci_ms"][1]), 10.0)


if __name__ == "__main__":
    unittest.main()
