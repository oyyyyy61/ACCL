import copy
import unittest
from pathlib import Path

from ml_ttl.e1o_gated_physical_canary import (
    ARMS,
    arm_order,
    evaluate_gates,
    load_config,
    policy_ttls,
    select_workflows,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1o" / "configs"
    / "gated_physical_canary_single_4090_v1.json"
)


def _samples(config, workflows):
    rows = []
    for template_index, spec in enumerate(workflows):
        continuations = [
            index for index, outcome in enumerate(spec["raw_outcomes"])
            if outcome == "reuse"
        ]
        for order_index, arm in enumerate(arm_order(template_index)):
            ttls = policy_ttls(spec, arm)
            agents = []
            for agent, (tokens, ttl, matches) in enumerate(zip(
                spec["prefix_tokens"], ttls, spec["raw_match_counts"], strict=True
            )):
                continuation = agent in continuations
                claimable = continuation and ttl > 0
                claimed = tokens // 16 if claimable else 0
                cached = tokens if claimable else 0 if continuation else None
                agents.append({
                    "prefix_tokens": tokens,
                    "model_ttl_ms": ttl,
                    "selected": ttl > 0,
                    "tool_match_count": matches,
                    "raw_match_count": matches,
                    "continuation_requested": continuation,
                    "computed_tokens": tokens + 32 - (cached or 0)
                    if continuation else None,
                    "cached_tokens": cached,
                    "arrival_claimed_blocks": claimed,
                    "arrival_claim_released_blocks": claimed,
                    "load_retention": {"cpu_connector_enabled": False},
                })
            planned = sum(
                tokens // 16 for tokens, ttl in zip(
                    spec["prefix_tokens"], ttls, strict=True
                ) if ttl > 0
            )
            wall_offset = {
                "per_tool_value": 8.0,
                "raw_conditional": 5.0,
                "gated_conditional": 4.0,
            }[arm]
            rows.append({
                "workflow_id": spec["workflow_id"],
                "workflow_type": spec["workflow_type"],
                "gate_action": spec["gate_action"],
                "arm": arm,
                "continuation_agents": continuations,
                "agents": agents,
                "workflow_wall_ms": 100.0 + template_index + wall_offset,
                "ttl_delta_after_load": {"registered_blocks": planned},
                "ttl_delta_after_runtime": {"forced_evict_blocks": 0},
                "arm_order_index": order_index,
            })
    return rows


class E1oGatedPhysicalCanaryTests(unittest.TestCase):
    def test_label_blind_frozen_selection(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        self.assertEqual(len(workflows), 6)
        self.assertEqual(
            [(row["workflow_type"], row["gate_action"]) for row in workflows],
            [
                ("race", "fallback"),
                ("join", "fallback"),
                ("join", "retain"),
                ("race", "fallback"),
                ("race", "retain"),
                ("screen", "retain"),
            ],
        )
        for row in workflows:
            expected = (
                row["per_tool_value_ttls_ms"]
                if row["gate_action"] == "fallback"
                else row["raw_conditional_ttls_ms"]
            )
            self.assertEqual(row["gated_conditional_ttls_ms"], expected)
            self.assertNotEqual(
                {i for i, value in enumerate(row["per_tool_value_ttls_ms"]) if value > 0},
                {i for i, value in enumerate(row["raw_conditional_ttls_ms"]) if value > 0},
            )

    def test_balanced_arm_rotations(self):
        orders = [arm_order(index) for index in range(6)]
        self.assertTrue(all(set(order) == set(ARMS) for order in orders))
        self.assertEqual([order[0] for order in orders].count("per_tool_value"), 2)
        self.assertEqual([order[0] for order in orders].count("raw_conditional"), 2)
        self.assertEqual([order[0] for order in orders].count("gated_conditional"), 2)

    def test_synthetic_integrity_passes(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = _samples(config, workflows)
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertEqual(summary["trials"], 18)
        self.assertTrue(decision["passed"])
        self.assertEqual(
            decision["status"], "READY_FOR_BOUNDED_CONFIRMATORY_PHYSICAL_AB"
        )

    def test_unreleased_claim_holds(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = copy.deepcopy(_samples(config, workflows))
        claimed = next(
            agent for row in rows for agent in row["agents"]
            if agent["arrival_claimed_blocks"] > 0
        )
        claimed["arrival_claim_released_blocks"] = 0
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertFalse(decision["integrity_checks"]["claim_auditable"])
        self.assertEqual(decision["status"], "HOLD_AND_DIAGNOSE_PHYSICAL_CANARY")


if __name__ == "__main__":
    unittest.main()
