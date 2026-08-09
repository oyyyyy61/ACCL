import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    _candidate_ttls,
    _workflow_plan,
    load_config,
    permute_timing_features,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1h" / "configs" / "confirmatory_holdout_v1.json"


def _event(workflow: int, agent: int, tokens: int = 1024) -> HoldoutEvent:
    return HoldoutEvent(
        event_id=f"w{workflow}:a{agent}", workflow_id=f"w{workflow}",
        workflow_index=workflow, agent_index=agent, workflow_type="screen",
        team_profile="balanced", context_profile="crossed",
        query_class=("common", "sparse", "absent")[agent],
        scope_profile=("small", "medium", "large")[agent], scope_files=agent + 1,
        prefix_tokens=tokens, benefit_ms=88.0, team_prefix_blocks=192,
        pressure_ratio=1.5, holding_cost_rate=0.5, outcome="reuse",
        duration_ms=10.0, terminal_reason=None, decision_ns=1, tool_start_ns=2,
        tool_finish_ns=3, next_arrival_ns=4, tool_wall_ms=1.0, match_count=1,
        output_sha256="hash", query_pattern="pattern", target_digest="targets",
        cache_blocks=tokens // 16, conflict_role="neutral",
    )


class E1hWorkflowHoldoutTests(unittest.TestCase):
    def test_frozen_holdout_geometry(self):
        config = load_config(CONFIG)
        plan = _workflow_plan(config)
        self.assertEqual(len(plan), 162)
        self.assertEqual(sum(row["value_profile"] == "crossed" for row in plan), 54)

    def test_changed_selected_features_fail_closed(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config["model"]["selected_features"] = ["workflow_type"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "selected features"):
                load_config(path)

    def test_capacity_candidates_never_exceed_budget(self):
        config = load_config(CONFIG)
        events = (_event(0, 0, 2048), _event(0, 1, 512), _event(0, 2, 1024))
        candidates = list(_candidate_ttls(events, config))
        self.assertTrue(candidates)
        self.assertTrue(
            all(
                sum(e.cache_blocks for e, ttl in zip(events, ttls, strict=True) if ttl > 0)
                <= config["utility"]["capacity_blocks"]
                for ttls in candidates
            )
        )

    def test_crossed_profile_creates_probability_value_roles(self):
        config = load_config(CONFIG)
        crossed = config["collection"]["value_profiles"]["crossed"]
        self.assertLess(crossed["common"], crossed["sparse"])

    def test_shuffle_preserves_value_and_labels(self):
        events = tuple(_event(workflow, agent, (512, 2048, 1024)[agent]) for workflow in range(6) for agent in range(3))
        shuffled = permute_timing_features(events, 17)
        for before, after in zip(events, shuffled, strict=True):
            self.assertEqual(before.event_id, after.event_id)
            self.assertEqual(before.outcome, after.outcome)
            self.assertEqual(before.duration_ms, after.duration_ms)
            self.assertEqual(before.prefix_tokens, after.prefix_tokens)
            self.assertEqual(before.benefit_ms, after.benefit_ms)


if __name__ == "__main__":
    unittest.main()
