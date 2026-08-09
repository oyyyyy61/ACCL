import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1i_physical_workflow_canary import (
    evaluate_gates,
    load_config,
    policy_order_for_workflow,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1i" / "configs" / "physical_canary_single_4090_v1.json"


def _samples(config):
    rows = []
    for index, workflow in enumerate(config["workflows"]):
        for policy in policy_order_for_workflow(index):
            ttls = [0.0, 0.0, 0.0] if policy == "lru" else workflow[f"{policy}_ttls_ms"]
            agents = []
            for agent, (tokens, ttl, matches) in enumerate(
                zip(workflow["prefix_tokens"], ttls, workflow["raw_match_counts"], strict=True)
            ):
                selected = ttl > 0
                continuation = workflow["raw_outcomes"][agent] == "reuse"
                cached = tokens if selected and continuation else 0 if continuation else None
                agents.append(
                    {
                        "selected": selected,
                        "continuation_requested": continuation,
                        "cached_tokens": cached,
                        "prefix_tokens": tokens,
                        "computed_tokens": (tokens + 32 - (cached or 0)) if continuation else None,
                        "continuation_was_pinned": selected and continuation,
                        "prior_kv_outcome": "reused" if selected and continuation else "unprotected",
                        "tool_match_count": matches,
                        "raw_match_count": matches,
                        "ttft_ms": 20.0 if continuation else None,
                        "load_retention": {},
                    }
                )
            registered = sum(tokens // 16 for tokens, ttl in zip(workflow["prefix_tokens"], ttls, strict=True) if ttl > 0)
            rows.append(
                {
                    "workflow_id": workflow["workflow_id"],
                    "policy": policy,
                    "selection_divergent": workflow["selection_divergent"],
                    "agents": agents,
                    "ttl_delta_after_load": {"registered_blocks": registered},
                    "ttl_delta_after_pressure": {"skipped_evict_blocks": registered, "forced_evict_blocks": 0, "expired_blocks": 0},
                    "workflow_wall_ms": 100.0,
                }
            )
    return rows


class E1iPhysicalWorkflowCanaryTests(unittest.TestCase):
    def test_config_is_bounded_and_frozen(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["expected_trials"], 18)
        self.assertEqual(len(config["workflows"]), 6)

    def test_policy_order_rotates(self):
        self.assertEqual(policy_order_for_workflow(0), ("lru", "per_tool_value", "conditional_value"))
        self.assertEqual(policy_order_for_workflow(1)[0], "conditional_value")
        self.assertEqual(policy_order_for_workflow(2)[0], "per_tool_value")

    def test_fourth_divergent_workflow_fails_closed(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config["workflows"][3]["conditional_value_ttls_ms"] = [20.0, 0.0, 0.0]
        config["workflows"][3]["selection_divergent"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "three selection-divergent"):
                load_config(path)

    def test_summary_and_mechanism_gates(self):
        config = load_config(CONFIG)
        samples = _samples(config)
        summary = summarize_trials(samples, config)
        environment = {"final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}}
        decision = evaluate_gates(summary, samples, environment, config)
        self.assertEqual(summary["trials"], 18)
        self.assertTrue(decision["passed"])


if __name__ == "__main__":
    unittest.main()
