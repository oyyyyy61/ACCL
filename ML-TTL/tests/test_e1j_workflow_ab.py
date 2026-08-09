import copy
import unittest
from pathlib import Path

from ml_ttl.e1j_workflow_ab import (
    arm_order,
    evaluate_gates,
    frozen_e1i_config,
    load_config,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1j" / "configs" / "workflow_ab_single_4090_v2.json"


def _samples(config, claim_wall=90.0, current_wall=100.0):
    base = frozen_e1i_config(config)
    rows = []
    for repeat in range(2):
        for template_index, workflow in enumerate(base["workflows"]):
            continuations = [
                i for i, outcome in enumerate(workflow["raw_outcomes"])
                if outcome == "reuse"
            ]
            for order_index, arm in enumerate(arm_order(template_index, repeat)):
                agents = []
                for agent, (tokens, ttl, matches) in enumerate(zip(
                    workflow["prefix_tokens"],
                    workflow["per_tool_value_ttls_ms"],
                    workflow["raw_match_counts"], strict=True,
                )):
                    continuation = agent in continuations
                    claimable = arm == "arrival_claim" and continuation and ttl > 0
                    cached = tokens if claimable else 0 if continuation else None
                    claimed = tokens // 16 if claimable else 0
                    agents.append({
                        "prefix_tokens": tokens, "model_ttl_ms": ttl,
                        "selected": ttl > 0,
                        "tool_match_count": matches, "raw_match_count": matches,
                        "continuation_requested": continuation,
                        "cached_tokens": cached,
                        "computed_tokens": tokens + 32 - (cached or 0)
                        if continuation else None,
                        "queue_wait_ms": 50.0 if continuation else None,
                        "arrival_claimed_blocks": claimed,
                        "arrival_claim_released_blocks": claimed,
                    })
                planned = sum(
                    tokens // 16 for tokens, ttl in zip(
                        workflow["prefix_tokens"],
                        workflow["per_tool_value_ttls_ms"], strict=True,
                    ) if ttl > 0
                )
                rows.append({
                    "workflow_id": workflow["workflow_id"],
                    "repeat_index": repeat, "arm": arm,
                    "continuation_agents": continuations, "agents": agents,
                    "workflow_wall_ms": (
                        claim_wall if arm == "arrival_claim" else current_wall
                    ) + template_index,
                    "ttl_delta_after_load": {"registered_blocks": planned},
                    "ttl_delta_after_runtime": {"forced_evict_blocks": 0},
                })
    return rows


class E1jWorkflowABTests(unittest.TestCase):
    def test_frozen_config_and_reversed_order(self):
        config = load_config(CONFIG)
        self.assertEqual(config["measurement"]["expected_trials"], 36)
        self.assertEqual(config["engine"]["max_num_seqs"], 1)
        self.assertEqual(len(frozen_e1i_config(config)["workflows"]), 9)
        self.assertEqual(arm_order(0, 1), tuple(reversed(arm_order(0, 0))))
        self.assertEqual(arm_order(1, 1), tuple(reversed(arm_order(1, 0))))

    def test_positive_synthetic_result_advances(self):
        config = load_config(CONFIG)
        rows = _samples(config)
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {
                "ttl_retention": {"active_protections": 0}
            }
        }
        decision = evaluate_gates(summary, rows, environment, config)
        self.assertEqual(summary["comparison"]["paired_units"], 18)
        self.assertGreater(summary["claim_computed_reduction_tokens"], 0)
        self.assertEqual(
            decision["status"], "ADVANCE_TO_CONDITIONAL_RELIABILITY_GATE"
        )
        self.assertTrue(decision["passed"])

    def test_unreleased_claim_holds(self):
        config = load_config(CONFIG)
        rows = _samples(config)
        changed = copy.deepcopy(rows)
        claim_agent = next(
            agent for row in changed if row["arm"] == "arrival_claim"
            for agent in row["agents"] if agent["arrival_claimed_blocks"] > 0
        )
        claim_agent["arrival_claim_released_blocks"] = 0
        summary = summarize_trials(changed, config)
        environment = {
            "final_kv_cache_snapshot": {
                "ttl_retention": {"active_protections": 0}
            }
        }
        decision = evaluate_gates(summary, changed, environment, config)
        self.assertFalse(decision["integrity_checks"]["claim_auditable"])
        self.assertEqual(decision["status"], "HOLD_AND_DIAGNOSE")


if __name__ == "__main__":
    unittest.main()
