import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1d_benefit_calibration import (
    evaluate_smoke_gates,
    kv_geometry,
    load_config,
    order_for_repeat,
    summarize_samples,
)


class E1dBenefitCalibrationTests(unittest.TestCase):
    def test_smoke_config_validates(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "experiments" / "e1d" / "configs" / "smoke_single_4090.json")
        self.assertEqual(config["mode"], "smoke")

    def test_invalid_single_repeat_fails_closed(self):
        root = Path(__file__).resolve().parents[1]
        source = root / "experiments" / "e1d" / "configs" / "smoke_single_4090.json"
        config = json.loads(source.read_text(encoding="utf-8"))
        config["measurement"]["repeats"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two repeats"):
                load_config(path)

    def test_qwen3_geometry(self):
        geometry = kv_geometry(
            {
                "num_hidden_layers": 36,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "torch_dtype": "bfloat16",
            },
            block_size=16,
        )
        self.assertEqual(geometry["bytes_per_token"], 147456)
        self.assertEqual(geometry["bytes_per_block"], 2359296)

    def test_abba_order(self):
        self.assertEqual(order_for_repeat(0), ("cold", "hit"))
        self.assertEqual(order_for_repeat(1), ("hit", "cold"))
        self.assertEqual(order_for_repeat(2), ("hit", "cold"))
        self.assertEqual(order_for_repeat(3), ("cold", "hit"))

    def test_summary_and_mechanism_gate(self):
        rows = []
        for repeat, order in enumerate(("cold_then_hit", "hit_then_cold")):
            rows.extend(
                [
                    {
                        "target_prefix_tokens": 256,
                        "repeat_index": repeat,
                        "pair_order": order,
                        "condition": "cold",
                        "ttft_ms": 30.0 + repeat,
                        "wall_ms": 31.0 + repeat,
                        "cached_tokens": 0,
                    },
                    {
                        "target_prefix_tokens": 256,
                        "repeat_index": repeat,
                        "pair_order": order,
                        "condition": "hit",
                        "ttft_ms": 10.0 + repeat,
                        "wall_ms": 11.0 + repeat,
                        "cached_tokens": 256,
                    },
                ]
            )
        geometry = {"bytes_per_token": 147456}
        summary = summarize_samples(rows, geometry)
        self.assertEqual(summary["prefixes"][0]["ttft_saved_ms_median"], 20.0)
        self.assertEqual(summary["prefixes"][0]["ttft_saved_ms_ci95"], [20.0, 20.0])
        self.assertEqual(summary["overall"]["positive_pair_fraction"], 1.0)
        config = {
            "gates": {
                "max_cold_cached_tokens": 0,
                "min_hit_cached_tokens": 128,
                "min_positive_pair_fraction": 0.5,
            }
        }
        self.assertTrue(evaluate_smoke_gates(summary, config)["passed"])

    def test_development_config_validates(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(
            root
            / "experiments"
            / "e1d"
            / "configs"
            / "development_single_4090_v1.json"
        )
        self.assertEqual(config["measurement"]["repeats"], 8)


if __name__ == "__main__":
    unittest.main()
