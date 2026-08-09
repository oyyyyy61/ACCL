import unittest
from pathlib import Path

from ml_ttl.e1t_online_load_canary import ARMS
from ml_ttl.e1u_load_calibration import (
    LOAD_NAMES,
    LOAD_NAMES_V2,
    load_config,
    select_workflows,
    summarize_sessions,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1u" / "configs"
    / "open_loop_load_calibration_single_4090_v1.json"
)
CONFIG_V2 = (
    ROOT / "experiments" / "e1u" / "configs"
    / "open_loop_load_calibration_single_4090_v2.json"
)


def _workflow(index: int, queue_ms: float) -> dict:
    return {
        "workflow_id": f"w{index}",
        "workflow_wall_ms": 300.0 + queue_ms,
        "arrival_lag_ms": 0.1,
        "start_offset_ms": float(index),
        "cleanup_offset_ms": float(index + 10),
        "agents": [{
            "computed_tokens": 100,
            "cached_tokens": 20,
            "queue_wait_ms": queue_ms,
            "arrival_claimed_blocks": 2,
            "arrival_claim_released_blocks": 2,
        }],
    }


def _session(load: str, arm: str, offered: float, throughput: float) -> dict:
    queue = 100.0 if offered < 2.0 else (500.0 if offered < 2.5 else 1500.0)
    return {
        "load_level": load,
        "arm": arm,
        "repeat_index": 0,
        "offered_workflows_per_s": offered,
        "throughput_workflows_per_s": throughput,
        "drain_after_last_arrival_ms": queue,
        "realized_max_overlap": max(1, round(offered * 3)),
        "workflow_rows": [_workflow(index, queue) for index in range(15)],
    }


class E1uLoadCalibrationTests(unittest.TestCase):
    def test_config_and_fresh_selection_are_frozen(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        self.assertEqual(
            [row["workflow_id"] for row in workflows],
            config["selection"]["resolved_workflow_ids"],
        )
        self.assertTrue(set(config["selection"]["resolved_workflow_ids"]).isdisjoint(
            config["selection"]["excluded_workflow_ids"]
        ))

    def test_summary_selects_three_distinct_capacity_regimes(self):
        config = load_config(CONFIG)
        offered = [1.0, 1.6, 2.1, 2.5, 3.3]
        realized = [1.0, 1.58, 2.05, 2.08, 2.07]
        sessions = [
            _session(load, arm, rate, throughput)
            for load, rate, throughput in zip(LOAD_NAMES, offered, realized)
            for arm in ARMS
        ]
        summary = summarize_sessions(sessions, config)
        regimes = summary["regime_calibration"]["selected_regimes"]
        self.assertEqual(regimes["sub_saturation"]["load_level"], "rate_1p0")
        self.assertEqual(regimes["knee"]["load_level"], "rate_2p1")
        self.assertEqual(regimes["overload"]["load_level"], "rate_3p3")

    def test_calibration_does_not_emit_policy_comparisons(self):
        config = load_config(CONFIG)
        sessions = [
            _session(load, arm, rate, min(rate, 2.0))
            for load, rate in zip(LOAD_NAMES, [1.0, 1.6, 2.1, 2.5, 3.3])
            for arm in ARMS
        ]
        self.assertNotIn("comparisons", summarize_sessions(sessions, config))

    def test_v2_extension_adds_only_the_overload_point(self):
        v1 = load_config(CONFIG)
        v2 = load_config(CONFIG_V2)
        self.assertEqual(tuple(row["name"] for row in v2["measurement"]["load_levels"]), LOAD_NAMES_V2)
        self.assertEqual(v2["measurement"]["load_levels"][:-1], v1["measurement"]["load_levels"])
        self.assertAlmostEqual(
            1000.0 / v2["measurement"]["load_levels"][-1]["interarrival_ms"],
            3.8,
        )
        self.assertEqual(v2["measurement"]["expected_sessions"], 24)
        self.assertEqual(v2["measurement"]["expected_workflow_runs"], 360)


if __name__ == "__main__":
    unittest.main()
