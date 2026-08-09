import copy
import unittest
from pathlib import Path

from ml_ttl.e1o_gated_physical_canary import ARMS, arm_order, policy_ttls, select_workflows
from ml_ttl.e1p_confirmatory_physical_ab import (
    evaluate_gates,
    load_config,
    summarize_trials,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    ROOT / "experiments" / "e1p" / "configs"
    / "confirmatory_physical_ab_single_4090_v1.json"
)


def _samples(config, workflows, gated_gain=10.0):
    rows = []
    for repeat in range(2):
        for template_index, spec in enumerate(workflows):
            continuations = [
                index for index, outcome in enumerate(spec["raw_outcomes"])
                if outcome == "reuse"
            ]
            order = arm_order(template_index, repeat)
            for arm in order:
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
                        "prefix_tokens": tokens, "model_ttl_ms": ttl,
                        "selected": ttl > 0,
                        "tool_match_count": matches, "raw_match_count": matches,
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
                base_wall = 100.0 + template_index + repeat
                wall = {
                    "per_tool_value": base_wall,
                    "raw_conditional": base_wall - 2.0,
                    "gated_conditional": base_wall - gated_gain,
                }[arm]
                rows.append({
                    "workflow_id": spec["workflow_id"],
                    "workflow_type": spec["workflow_type"],
                    "gate_action": spec["gate_action"],
                    "arm": arm, "repeat_index": repeat,
                    "arm_order": list(order),
                    "continuation_agents": continuations,
                    "agents": agents, "workflow_wall_ms": wall,
                    "ttl_delta_after_load": {"registered_blocks": planned},
                    "ttl_delta_after_runtime": {"forced_evict_blocks": 0},
                })
    return rows


class E1pConfirmatoryPhysicalABTests(unittest.TestCase):
    def test_frozen_population(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        self.assertEqual(len(workflows), 20)
        self.assertFalse(
            {row["workflow_id"] for row in workflows}
            & set(config["selection"]["excluded_workflow_ids"])
        )
        counts = {}
        for row in workflows:
            key = (row["workflow_type"], row["gate_action"])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(set(counts.values()), {4})

    def test_positive_synthetic_result_passes(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = _samples(config, workflows)
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertEqual(summary["trials"], 120)
        self.assertEqual(
            summary["comparisons"]["gated_vs_per_tool"]["paired_units"], 40
        )
        self.assertTrue(decision["passed"])
        self.assertEqual(decision["status"], "PHYSICAL_AB_PRIMARY_PASS")

    def test_negative_jct_is_not_a_primary_pass(self):
        config = load_config(CONFIG)
        workflows = select_workflows(config)
        rows = _samples(config, workflows, gated_gain=-2.0)
        summary = summarize_trials(rows, config)
        environment = {
            "final_kv_cache_snapshot": {"ttl_retention": {"active_protections": 0}}
        }
        decision = evaluate_gates(summary, rows, environment, config, workflows)
        self.assertFalse(decision["performance_checks"]["positive_mean_jct_gain"])
        self.assertEqual(
            decision["status"], "PHYSICAL_RECOMPUTE_NONINFERIOR_JCT_UNRESOLVED"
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
        self.assertEqual(decision["status"], "HOLD_AND_DIAGNOSE_PHYSICAL_AB")


if __name__ == "__main__":
    unittest.main()
