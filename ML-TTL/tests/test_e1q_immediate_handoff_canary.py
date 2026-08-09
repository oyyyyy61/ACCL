import copy
import unittest
from pathlib import Path

from ml_ttl.e1o_gated_physical_canary import ARMS, policy_ttls
from ml_ttl.e1q_immediate_handoff_canary import (
    e1q_arm_order,
    evaluate_gates,
    load_config,
    select_workflows,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1q" / "configs"
    / "immediate_handoff_canary_single_4090_v1.json"
)


def _samples(config, workflows):
    rows = []
    for repeat in range(3):
        for template_index, spec in enumerate(workflows):
            continuations = [
                index for index, outcome in enumerate(spec["raw_outcomes"])
                if outcome == "reuse"
            ]
            order = e1q_arm_order(template_index, repeat)
            for arm in order:
                ttls = policy_ttls(spec, arm)
                agents = []
                for agent, (tokens, ttl, matches) in enumerate(zip(
                    spec["prefix_tokens"], ttls, spec["raw_match_counts"], strict=True
                )):
                    continuation = agent in continuations
                    cached = tokens if continuation and ttl > 0 else 0 if continuation else None
                    claimed = tokens // 16 if continuation and ttl > 0 else 0
                    agents.append({
                        "prefix_tokens": tokens, "model_ttl_ms": ttl,
                        "selected": ttl > 0,
                        "tool_match_count": matches, "raw_match_count": matches,
                        "continuation_requested": continuation,
                        "computed_tokens": tokens + 32 - (cached or 0)
                        if continuation else None,
                        "cached_tokens": cached,
                        "arrival_claimed_blocks": claimed,
                        "arrival_claim_released_blocks": claimed,
                        "load_to_tool_start_ms": 0.4 + agent * 0.1,
                        "load_retention": {"cpu_connector_enabled": False},
                    })
                planned = sum(
                    tokens // 16 for tokens, ttl in zip(
                        spec["prefix_tokens"], ttls, strict=True
                    ) if ttl > 0
                )
                same_action = (
                    arm == "gated_conditional"
                    or (spec["gate_action"] == "fallback" and arm == "per_tool_value")
                    or (spec["gate_action"] == "retain" and arm == "raw_conditional")
                )
                rows.append({
                    "workflow_id": spec["workflow_id"],
                    "workflow_type": spec["workflow_type"],
                    "gate_action": spec["gate_action"],
                    "arm": arm, "repeat_index": repeat,
                    "arm_order": list(order),
                    "handoff_mode": "per_agent_load_to_immediate_tool",
                    "continuation_agents": continuations,
                    "agents": agents,
                    "workflow_wall_ms": 100.0 + template_index + repeat + (0.5 if same_action else 3.0),
                    "ttl_delta_trial": {"registered_blocks": planned},
                    "ttl_delta_after_runtime": {"forced_evict_blocks": 0},
                })
    return rows


class E1qImmediateHandoffCanaryTests(unittest.TestCase):
    def test_each_arm_occupies_each_order_position(self):
        for template_index in range(6):
            orders = [e1q_arm_order(template_index, repeat) for repeat in range(3)]
            for position in range(3):
                self.assertEqual({order[position] for order in orders}, set(ARMS))

    def test_frozen_diagnostic_workflows(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        self.assertEqual(
            [row["workflow_id"] for row in workflows],
            config["selection"]["workflow_ids"],
        )
        self.assertEqual(len(workflows), 6)

    def test_synthetic_measurement_passes(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = _samples(config, workflows)
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertEqual(summary["trials"], 54)
        self.assertEqual(summary["same_action_controls"]["pairs"], 18)
        self.assertEqual(summary["same_action_controls"]["token_agreement_fraction"], 1.0)
        self.assertTrue(decision["passed"])
        self.assertEqual(
            decision["status"], "HANDOFF_VALIDATED_FOR_NEW_CONFIRMATORY_AB"
        )

    def test_token_disagreement_holds(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = copy.deepcopy(_samples(config, workflows))
        changed = 0
        for row in rows:
            if row["arm"] == "gated_conditional" and changed < 2:
                agent = next(
                    value for value in row["agents"]
                    if value["continuation_requested"]
                )
                agent["computed_tokens"] += 16
                changed += 1
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertFalse(decision["measurement_checks"]["same_action_token_agreement"])
        self.assertEqual(
            decision["status"], "HOLD_AND_DIAGNOSE_HANDOFF_MEASUREMENT"
        )

    def test_slow_handoff_holds(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = copy.deepcopy(_samples(config, workflows))
        for row in rows:
            for agent in row["agents"]:
                agent["load_to_tool_start_ms"] = 6.0
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertFalse(decision["measurement_checks"]["immediate_tool_start_p95"])


if __name__ == "__main__":
    unittest.main()
