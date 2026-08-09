import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ml_ttl.e0b_sweep import (
    binary_mutual_information_bits,
    build_scenarios,
    load_sweep_config,
    posterior_slow_probability,
    run_single_scenario,
    scenario_means_ms,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "experiments" / "e0b" / "configs"


def _field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value[name]
    return getattr(value, name)


class E0BSweepMathTest(unittest.TestCase):
    def test_balanced_posterior_tracks_symmetric_feature_flip(self):
        expected = {
            0.0: (0.0, 1.0),
            0.25: (0.25, 0.75),
            0.5: (0.5, 0.5),
        }
        for flip_probability, (given_fast, given_slow) in expected.items():
            with self.subTest(flip_probability=flip_probability):
                self.assertAlmostEqual(
                    posterior_slow_probability(
                        False,
                        slow_fraction=0.5,
                        flip_probability=flip_probability,
                    ),
                    given_fast,
                )
                self.assertAlmostEqual(
                    posterior_slow_probability(
                        True,
                        slow_fraction=0.5,
                        flip_probability=flip_probability,
                    ),
                    given_slow,
                )

    def test_scenario_means_preserve_arithmetic_mean_and_ratio(self):
        fast_mean_ms, slow_mean_ms = scenario_means_ms(
            average_duration_ms=225.0,
            mean_ratio=8.0,
        )

        self.assertAlmostEqual(fast_mean_ms, 50.0)
        self.assertAlmostEqual(slow_mean_ms, 400.0)
        self.assertAlmostEqual((fast_mean_ms + slow_mean_ms) / 2.0, 225.0)
        self.assertAlmostEqual(slow_mean_ms / fast_mean_ms, 8.0)

        equal_fast_ms, equal_slow_ms = scenario_means_ms(
            average_duration_ms=225.0,
            mean_ratio=1.0,
        )
        self.assertAlmostEqual(equal_fast_ms, 225.0)
        self.assertAlmostEqual(equal_slow_ms, 225.0)

    def test_binary_mutual_information_endpoints(self):
        self.assertAlmostEqual(binary_mutual_information_bits(0.0), 1.0)
        self.assertAlmostEqual(binary_mutual_information_bits(0.5), 0.0)


class E0BSweepIntegrationTest(unittest.TestCase):
    def _scenarios(self, config_name: str):
        config = load_sweep_config(CONFIG_DIR / config_name)
        return build_scenarios(config)

    def test_main_and_smoke_scenario_ids_are_unique(self):
        for config_name in ("main.json", "smoke.json"):
            with self.subTest(config_name=config_name):
                scenarios = self._scenarios(config_name)
                self.assertGreater(len(scenarios), 0)
                scenario_ids = [_field(item, "scenario_id") for item in scenarios]
                self.assertEqual(len(scenario_ids), len(set(scenario_ids)))

    def test_small_scenario_is_exactly_reproducible(self):
        scenario = self._scenarios("smoke.json")[0]

        first = run_single_scenario(scenario)
        second = run_single_scenario(scenario)

        self.assertEqual(first, second)

    def test_half_flip_has_identical_conditional_oracle_ttls(self):
        scenarios = self._scenarios("smoke.json")
        scenario = next(
            item
            for item in scenarios
            if abs(
                float(_field(item, "feature_flip_probability")) - 0.5
            ) < 1e-12
        )

        result = run_single_scenario(scenario)
        summary = _field(result, "summary")

        self.assertAlmostEqual(
            _field(summary, "conditional_oracle_fast_ttl_ms"),
            _field(summary, "conditional_oracle_slow_ttl_ms"),
        )


if __name__ == "__main__":
    unittest.main()
