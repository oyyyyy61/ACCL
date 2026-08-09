import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1f_physical_ttl_value import (
    evaluate_gates,
    load_config,
    policy_order_for_repeat,
    summarize_samples,
)


def _config():
    root = Path(__file__).resolve().parents[1]
    return load_config(
        root / "experiments" / "e1f" / "configs" / "smoke_single_4090_v1.json"
    )


def _rows(config):
    rows = []
    for scenario in config["scenarios"]:
        high_tokens = int(scenario["high"]["tokens"])
        low_tokens = int(scenario["low"]["tokens"])
        hit_ttft = {"high": 20.0, "low": 20.0}
        miss_ttft = {
            "high": 20.0 + float(scenario["high"]["benefit_ms"]),
            "low": 20.0 + float(scenario["low"]["benefit_ms"]),
        }
        for probe in ("high", "low"):
            for repeat in range(int(config["measurement"]["repeats"])):
                for policy in ("lru", "protect_high", "protect_low"):
                    selected = policy == f"protect_{probe}"
                    lru_hit = probe == "low"
                    hit = selected or (policy == "lru" and lru_hit)
                    if policy == "protect_low" and probe == "high":
                        hit = False
                    if policy == "protect_high" and probe == "low":
                        hit = False
                    tokens = high_tokens if probe == "high" else low_tokens
                    rows.append(
                        {
                            "scenario": scenario["id"],
                            "probe": probe,
                            "policy": policy,
                            "repeat_index": repeat,
                            "cached_tokens": tokens if hit else 0,
                            "computed_tokens": 32 if hit else tokens + 32,
                            "ttft_ms": hit_ttft[probe] if hit else miss_ttft[probe],
                            "wall_ms": hit_ttft[probe] if hit else miss_ttft[probe],
                            "continuation_was_pinned": selected,
                            "prior_kv_outcome": "reused" if selected else "unprotected",
                            "ttl_delta_after_load": {
                                "registered_blocks": tokens // 16 if policy != "lru" else 0
                            },
                            "ttl_delta_after_pressure": {
                                "skipped_evict_blocks": 4 if policy == "protect_high" else 0,
                                "forced_evict_blocks": 0,
                                "expired_blocks": 0,
                            },
                        }
                    )
    return rows


class E1fPhysicalTTLValueTests(unittest.TestCase):
    def test_smoke_config_validates(self):
        config = _config()
        self.assertEqual(config["engine"]["num_gpu_blocks_override"], 256)
        self.assertEqual(len(config["scenarios"]), 2)

    def test_invalid_scenario_order_fails_closed(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "experiments" / "e1f" / "configs" / "smoke_single_4090_v1.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        config["scenarios"].reverse()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "two frozen"):
                load_config(path)

    def test_policy_order_reverses(self):
        self.assertEqual(
            policy_order_for_repeat(0), ("lru", "protect_high", "protect_low")
        )
        self.assertEqual(
            policy_order_for_repeat(1), ("protect_low", "protect_high", "lru")
        )

    def test_summary_and_gates_recover_value_selection(self):
        config = _config()
        summary = summarize_samples(_rows(config), config)
        self.assertEqual(summary["trials"], 24)
        by_id = {item["scenario"]: item for item in summary["scenarios"]}
        self.assertEqual(by_id["probability_signal"]["observed_best_policy"], "protect_high")
        self.assertEqual(
            by_id["benefit_probability_conflict"]["observed_best_policy"],
            "protect_high",
        )
        self.assertTrue(evaluate_gates(summary, config)["passed"])


if __name__ == "__main__":
    unittest.main()
