import unittest
from pathlib import Path

from ml_ttl.e1t_online_load_canary import (
    ARMS,
    arm_order,
    load_config,
    select_workflows,
    summarize_sessions,
    ttl_values,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1t" / "configs"
    / "prospective_open_loop_load_canary_single_4090_v1.json"
)
CONFIG_V2 = (
    ROOT / "experiments" / "e1t" / "configs"
    / "prospective_open_loop_load_canary_single_4090_v2.json"
)


def _workflow(index: int, jct: float, computed: int) -> dict:
    return {
        "workflow_id": f"w{index}",
        "workflow_wall_ms": jct,
        "arrival_lag_ms": 0.1,
        "start_offset_ms": float(index),
        "cleanup_offset_ms": float(index + 10),
        "agents": [{
            "computed_tokens": computed,
            "cached_tokens": 100,
            "queue_wait_ms": 1.0,
            "arrival_claimed_blocks": 1,
            "arrival_claim_released_blocks": 1,
        }],
    }


def _session(load: str, arm: str, repeat: int) -> dict:
    scale = 0.9 if load == "high" and arm == "raw_conditional" else 1.0
    return {
        "load_level": load,
        "arm": arm,
        "repeat_index": repeat,
        "offered_workflows_per_s": 2.0 if load == "moderate" else 4.0,
        "throughput_workflows_per_s": 2.0 / scale,
        "drain_after_last_arrival_ms": 100.0 * scale,
        "realized_max_overlap": 2 if load == "moderate" else 4,
        "workflow_rows": [
            _workflow(index, 100.0 * scale, int(10 * scale))
            for index in range(15)
        ],
    }


class E1tOnlineLoadCanaryTests(unittest.TestCase):
    def test_config_and_selection_are_frozen(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        self.assertEqual(len(workflows), 15)
        self.assertEqual(
            [row["workflow_id"] for row in workflows],
            config["selection"]["resolved_workflow_ids"],
        )
        self.assertTrue(
            set(config["selection"]["resolved_workflow_ids"]).isdisjoint(
                config["selection"]["excluded_workflow_ids"]
            )
        )

    def test_arm_orders_cover_all_first_positions(self):
        first = {
            arm_order(load_index, repeat)[0]
            for load_index in range(2) for repeat in range(3)
        }
        self.assertEqual(first, set(ARMS))

    def test_v2_balances_every_arm_position_twice(self):
        config = load_config(CONFIG_V2)
        self.assertEqual(config["measurement"]["repeats"], 8)
        for load_index in range(2):
            positions = {arm: [] for arm in ARMS}
            for repeat in range(8):
                for position, arm in enumerate(arm_order(load_index, repeat)):
                    positions[arm].append(position)
            self.assertTrue(all(
                positions[arm].count(position) == 2
                for arm in ARMS for position in range(4)
            ))

    def test_unprotected_ttl_is_zero(self):
        self.assertEqual(ttl_values({}, "unprotected_lru"), [0.0, 0.0, 0.0])

    def test_summary_detects_high_load_raw_value(self):
        config = load_config(CONFIG)
        sessions = [
            _session(load, arm, repeat)
            for load in ("moderate", "high")
            for arm in ARMS
            for repeat in range(3)
        ]
        summary = summarize_sessions(sessions, config)
        primary = summary["comparisons"][
            "high::raw_conditional_vs_per_tool"
        ]
        self.assertGreater(primary["throughput_gain_pct"], 10.0)
        self.assertLess(primary["computed_token_difference"], 0)


if __name__ == "__main__":
    unittest.main()
