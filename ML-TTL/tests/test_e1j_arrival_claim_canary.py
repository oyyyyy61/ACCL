import unittest
from pathlib import Path

from ml_ttl.e1j_arrival_claim_canary import arm_order, evaluate_gates, load_config, summarize_trials


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1j" / "configs" / "arrival_claim_canary_single_4090_v2.json"


def _samples():
    rows = []
    for repeat in range(2):
        for scenario in ("on_time", "late"):
            for arm in arm_order(repeat):
                claimed = 127 if scenario == "on_time" and arm == "arrival_claim" else 0
                cached = 2032 if claimed else 16
                rows.append({
                    "scenario": scenario, "arm": arm, "cached_tokens": cached,
                    "computed_tokens": 2080 - cached, "queue_wait_ms": 200.0,
                    "ttft_ms": 50.0 if claimed else 200.0,
                    "workflow_wall_ms": 300.0 if claimed else 450.0,
                    "arrival_claimed_blocks": claimed,
                    "arrival_claim_released_blocks": claimed,
                })
    return rows


class E1jArrivalClaimCanaryTests(unittest.TestCase):
    def test_frozen_config_and_order(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["expected_trials"], 8)
        self.assertEqual(arm_order(1), tuple(reversed(arm_order(0))))

    def test_summary_and_gates(self):
        config = load_config(CONFIG)
        summary = summarize_trials(_samples(), config)
        environment = {"final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}}
        decision = evaluate_gates(summary, environment, config)
        self.assertTrue(decision["passed"])
        self.assertEqual(decision["status"], "ADVANCE_TO_E1J_WORKFLOW_AB")


if __name__ == "__main__":
    unittest.main()
