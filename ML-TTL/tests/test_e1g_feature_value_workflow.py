import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ml_ttl.e1g_feature_value_workflow import (
    ConditionalCIF,
    WorkflowEvent,
    _workflow_plan,
    assign_workflow_folds,
    load_config,
    permute_timing_features,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "e1g" / "configs" / "development_pilot_v1.json"


def _event(workflow: int, agent: int, kind: str, outcome: str, duration: float | None):
    return WorkflowEvent(
        event_id=f"w{workflow}:a{agent}",
        workflow_id=f"w{workflow}",
        workflow_index=workflow,
        agent_index=agent,
        workflow_type=kind,
        team_profile="balanced",
        context_profile="mixed",
        query_class=("common", "sparse", "absent")[agent],
        scope_profile=("small", "medium", "large")[agent],
        scope_files=(1, 32, 256)[agent],
        prefix_tokens=(512, 1024, 2048)[agent],
        benefit_ms=(39.0, 88.0, 185.0)[agent],
        team_prefix_blocks=224,
        pressure_ratio=224 / 255,
        holding_cost_rate=0.2,
        outcome=outcome,
        duration_ms=duration,
        terminal_reason=None if outcome == "reuse" else "empty_result",
        decision_ns=1,
        tool_start_ns=2,
        tool_finish_ns=3,
        next_arrival_ns=4 if outcome == "reuse" else None,
        tool_wall_ms=1.0,
        match_count=1 if outcome == "reuse" else 0,
        output_sha256="hash",
    )


class E1gFeatureValueWorkflowTests(unittest.TestCase):
    def test_config_and_factorial_plan(self):
        config = load_config(CONFIG)
        plan = _workflow_plan(config)
        self.assertEqual(len(plan), 135)
        self.assertEqual({row["workflow_type"] for row in plan}, {"join", "screen", "race"})

    def test_invalid_fold_geometry_fails_closed(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        config["cross_fitting"]["folds"] = 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replicates"):
                load_config(path)

    def test_conditional_cif_uses_terminal_events_in_denominator(self):
        events = (
            _event(0, 0, "screen", "reuse", 5.0),
            _event(1, 0, "screen", "terminal", None),
        )
        model = ConditionalCIF(events, (10.0,), (), prior_strength=1.0)
        self.assertEqual(model.probability(events[0], 10.0), 0.5)

    def test_fold_assignment_keeps_workflows_together(self):
        events = tuple(
            _event(workflow, agent, ("join", "screen", "race")[workflow % 3], "reuse", 5.0)
            for workflow in range(10)
            for agent in range(3)
        )
        assignments = assign_workflow_folds(events, 5, 17)
        self.assertEqual(set(assignments), {f"w{workflow}" for workflow in range(10)})
        self.assertTrue(all(0 <= fold < 5 for fold in assignments.values()))

    def test_frozen_factorial_geometry_covers_all_folds(self):
        config = load_config(CONFIG)
        events = []
        for index, item in enumerate(_workflow_plan(config)):
            for agent in range(3):
                events.append(
                    replace(
                        _event(index, agent, item["workflow_type"], "reuse", 5.0),
                        workflow_id=f"e1g-workflow-{index:04d}",
                        event_id=f"e1g-workflow-{index:04d}:agent-{agent}",
                        team_profile=item["team_profile"],
                        context_profile=item["context_profile"],
                    )
                )
        assignments = assign_workflow_folds(events, 5, 17)
        counts = [sum(fold == value for value in assignments.values()) for fold in range(5)]
        self.assertEqual(counts, [27, 27, 27, 27, 27])

    def test_shuffle_preserves_labels_and_object_value(self):
        events = tuple(
            _event(workflow, agent, ("join", "screen", "race")[workflow % 3], "reuse", 5.0 + workflow)
            for workflow in range(6)
            for agent in range(3)
        )
        shuffled = permute_timing_features(events, 19)
        for before, after in zip(events, shuffled, strict=True):
            self.assertEqual(before.event_id, after.event_id)
            self.assertEqual(before.outcome, after.outcome)
            self.assertEqual(before.duration_ms, after.duration_ms)
            self.assertEqual(before.prefix_tokens, after.prefix_tokens)
            self.assertEqual(before.benefit_ms, after.benefit_ms)


if __name__ == "__main__":
    unittest.main()
