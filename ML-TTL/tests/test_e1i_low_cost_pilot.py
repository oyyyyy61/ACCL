import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1i_low_cost_pilot import (
    evaluate_gates,
    load_config,
    paired_comparison,
    policy_order,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1i" / "configs" / "low_cost_pilot_single_4090_v1.json"


def _samples(config, conditional_wall=90.0, per_tool_wall=100.0, lru_wall=120.0):
    rows = []
    walls = {"conditional_value": conditional_wall, "per_tool_value": per_tool_wall, "lru": lru_wall}
    for repeat in range(2):
        for template_index, workflow in enumerate(config["workflows"]):
            continuation_agents = [i for i, outcome in enumerate(workflow["raw_outcomes"]) if outcome == "reuse"]
            for order_index, policy in enumerate(policy_order(template_index, repeat)):
                ttls = [0.0] * 3 if policy == "lru" else workflow[f"{policy}_ttls_ms"]
                agents = []
                for agent, (tokens, ttl, matches) in enumerate(zip(workflow["prefix_tokens"], ttls, workflow["raw_match_counts"], strict=True)):
                    continuation = agent in continuation_agents
                    cached = tokens if continuation and policy != "lru" else 0 if continuation else None
                    agents.append({
                        "selected": ttl > 0, "continuation_requested": continuation,
                        "cached_tokens": cached, "computed_tokens": (tokens + 32 - (cached or 0)) if continuation else None,
                        "prefix_tokens": tokens, "ttft_ms": 20.0 if continuation else None,
                        "queue_wait_ms": 1.0 if continuation else None,
                        "prior_kv_outcome": "reused" if cached else "unprotected",
                        "tool_match_count": matches, "raw_match_count": matches,
                        "load_retention": {},
                    })
                registered = sum(tokens // 16 for tokens, ttl in zip(workflow["prefix_tokens"], ttls, strict=True) if ttl > 0)
                rows.append({
                    "workflow_id": workflow["workflow_id"], "repeat_index": repeat,
                    "policy": policy, "policy_order_index": order_index,
                    "ttl_action_divergent": workflow["per_tool_value_ttls_ms"] != workflow["conditional_value_ttls_ms"],
                    "continuation_agents": continuation_agents, "agents": agents,
                    "workflow_wall_ms": walls[policy] + template_index,
                    "decision_overhead_us": 2.0,
                    "ttl_delta_after_load": {"registered_blocks": registered},
                    "ttl_delta_after_runtime": {"expired_blocks": 0, "forced_evict_blocks": 0},
                })
    return rows


class E1iLowCostPilotTests(unittest.TestCase):
    def test_config_and_order_are_frozen(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["expected_trials"], 54)
        self.assertEqual(policy_order(0, 1), tuple(reversed(policy_order(0, 0))))
        self.assertEqual(policy_order(1, 0)[0], "conditional_value")

    def test_changed_ttl_action_count_fails_closed(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config["workflows"][0]["conditional_value_ttls_ms"] = [0.0, 0.0, 20.0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "divergence"):
                load_config(path)

    def test_paired_summary_and_advance_gate(self):
        config = load_config(CONFIG)
        samples = _samples(config)
        summary = summarize_trials(samples, config)
        comparison = paired_comparison(samples, "conditional_value", "per_tool_value", config)
        self.assertEqual(comparison["paired_units"], 18)
        self.assertGreater(comparison["mean_gain_ms"], 0)
        environment = {"final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}}
        decision = evaluate_gates(summary, samples, environment, config)
        self.assertEqual(decision["status"], "ADVANCE_TO_CONFIRMATORY_PHYSICAL_AB")
        self.assertTrue(decision["passed"])

    def test_integrity_failure_holds(self):
        config = load_config(CONFIG)
        samples = _samples(config)[:-1]
        with self.assertRaises(KeyError):
            summarize_trials(samples, config)

    def test_one_tail_block_per_selected_object_is_allowed(self):
        config = load_config(CONFIG)
        samples = _samples(config)
        for row in samples:
            if row["policy"] != "lru":
                row["ttl_delta_after_load"]["registered_blocks"] -= sum(
                    agent["selected"] for agent in row["agents"]
                )
        summary = summarize_trials(samples, config)
        environment = {"final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}}
        decision = evaluate_gates(summary, samples, environment, config)
        self.assertTrue(decision["integrity_checks"]["per_tool_registration_bounded"])
        self.assertTrue(decision["integrity_checks"]["conditional_registration_bounded"])


if __name__ == "__main__":
    unittest.main()
