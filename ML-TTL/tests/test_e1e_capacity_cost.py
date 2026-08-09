import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1e_capacity_cost import (
    evaluate_gates,
    load_config,
    policy_order_for_repeat,
    summarize_samples,
)


def _rows():
    rows = []
    cached = {
        "low": {
            "target": {"protect_target": 1024, "protect_victim": 1024},
            "victim": {"protect_target": 1024, "protect_victim": 1024},
        },
        "boundary": {
            "target": {"protect_target": 1024, "protect_victim": 0},
            "victim": {"protect_target": 0, "protect_victim": 1024},
        },
        "overload": {
            "target": {"protect_target": 0, "protect_victim": 0},
            "victim": {"protect_target": 0, "protect_victim": 0},
        },
    }
    counts = {"low": 1, "boundary": 3, "overload": 5}
    for level in counts:
        for probe in ("target", "victim"):
            for repeat in range(2):
                for policy in ("protect_target", "protect_victim"):
                    hit = cached[level][probe][policy] > 0
                    rows.append(
                        {
                            "pressure_level": level,
                            "pressure_prefix_count": counts[level],
                            "probe": probe,
                            "policy": policy,
                            "repeat_index": repeat,
                            "cached_tokens": cached[level][probe][policy],
                            "ttft_ms": 20.0 if hit else 110.0,
                        }
                    )
    return rows


class E1eCapacityCostTests(unittest.TestCase):
    def test_smoke_config_validates(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(
            root / "experiments" / "e1e" / "configs" / "smoke_single_4090_v1.json"
        )
        self.assertEqual(config["engine"]["num_gpu_blocks_override"], 256)

    def test_invalid_pressure_order_fails_closed(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "experiments" / "e1e" / "configs" / "smoke_single_4090_v1.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        config["measurement"]["pressure_levels"][1]["id"] = "middle"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "low, boundary, and overload"):
                load_config(path)

    def test_policy_order_is_abba(self):
        self.assertEqual(
            policy_order_for_repeat(0), ("protect_target", "protect_victim")
        )
        self.assertEqual(
            policy_order_for_repeat(1), ("protect_victim", "protect_target")
        )
        self.assertEqual(
            policy_order_for_repeat(2), ("protect_victim", "protect_target")
        )
        self.assertEqual(
            policy_order_for_repeat(3), ("protect_target", "protect_victim")
        )

    def test_summary_recovers_symmetric_boundary_cost(self):
        summary = summarize_samples(_rows())
        boundary = summary["levels"][1]
        self.assertEqual(boundary["target_saved_ms_median"], 90.0)
        self.assertEqual(boundary["victim_cost_ms_median"], 90.0)
        self.assertEqual(boundary["net_value_ms_median"], 0.0)
        config = {
            "mode": "smoke",
            "measurement": {"object_tokens": 1024},
            "gates": {
                "min_hit_fraction": 0.9,
                "max_miss_cached_tokens": 0,
                "min_boundary_effect_ms": 40.0,
                "max_symmetric_net_abs_ms": 20.0,
            },
        }
        self.assertTrue(evaluate_gates(summary, config)["passed"])


if __name__ == "__main__":
    unittest.main()

