import unittest
from pathlib import Path

from ml_ttl.e1s_concurrency_canary import (
    arrival_claim_accounting_is_bounded,
    e1s_arm_order,
    e1s_workflow_order,
    load_config,
    summarize_sessions,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1s" / "configs"
    / "multi_workflow_concurrency_canary_single_4090_v1.json"
)


def _workflow(index: int, jct: float, computed: int) -> dict:
    return {
        "workflow_id": f"w{index}",
        "workflow_wall_ms": jct,
        "start_offset_ms": float(index),
        "cleanup_offset_ms": float(index + 10),
        "agents": [{
            "computed_tokens": computed,
            "cached_tokens": 100,
            "arrival_claimed_blocks": 0,
            "arrival_claim_released_blocks": 0,
        }],
    }


def _session(concurrency: int, arm: str, repeat: int, wall: float) -> dict:
    scale = 0.95 if arm == "gated_conditional" and concurrency == 4 else 1.0
    return {
        "concurrency": concurrency,
        "arm": arm,
        "repeat_index": repeat,
        "session_wall_ms": wall * scale,
        "throughput_workflows_per_s": 6.0 / (wall * scale / 1000.0),
        "realized_max_overlap": concurrency,
        "workflow_rows": [
            _workflow(index, 100.0 * scale, 10) for index in range(6)
        ],
    }


class E1sConcurrencyCanaryTests(unittest.TestCase):
    def test_config_is_frozen(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["concurrency_levels"], [1, 2, 4])
        self.assertEqual(config["measurement"]["expected_sessions"], 27)
        self.assertEqual(config["measurement"]["expected_workflow_runs"], 162)
        self.assertEqual(config["engine"]["max_num_seqs"], 4)

    def test_orders_are_balanced(self):
        for concurrency_index in range(3):
            first_positions = {
                e1s_arm_order(concurrency_index, repeat)[0]
                for repeat in range(3)
            }
            self.assertEqual(len(first_positions), 3)
        workflows = [{"workflow_id": f"w{index}"} for index in range(6)]
        orders = [
            e1s_workflow_order(workflows, 0, repeat) for repeat in range(3)
        ]
        self.assertEqual([row[0]["workflow_id"] for row in orders], ["w0", "w2", "w4"])

    def test_summary_detects_positive_concurrency_interaction(self):
        config = load_config(CONFIG)
        sessions = [
            _session(concurrency, arm, repeat, 600.0 / concurrency)
            for concurrency in (1, 2, 4)
            for arm in ("per_tool_value", "raw_conditional", "gated_conditional")
            for repeat in range(3)
        ]
        summary = summarize_sessions(sessions, config)
        self.assertGreater(
            summary["comparisons"][
                "c4::gated_conditional_vs_per_tool"
            ]["throughput_gain_pct"],
            5.0,
        )
        self.assertGreater(
            summary["primary_interaction"]["amplification_percentage_points"],
            5.0,
        )

    def test_partial_arrival_claim_release_is_bounded(self):
        sessions = [{
            "workflow_rows": [{
                "agents": [{
                    "arrival_claimed_blocks": 64,
                    "arrival_claim_released_blocks": 1,
                }]
            }]
        }]
        self.assertTrue(arrival_claim_accounting_is_bounded(sessions))
        sessions[0]["workflow_rows"][0]["agents"][0][
            "arrival_claim_released_blocks"
        ] = 65
        self.assertFalse(arrival_claim_accounting_is_bounded(sessions))


if __name__ == "__main__":
    unittest.main()
