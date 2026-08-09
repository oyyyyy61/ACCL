import unittest

from ml_ttl.e1_action_features import EnrichedEvent
from pathlib import Path

from ml_ttl.e1_selective_stage_a import load_config, permute_action_trajectories
from ml_ttl.e1_trace import TraceEvent


def _row(program, turn, profile, duration):
    event = TraceEvent(
        event_id=f"src:{program}:{turn}",
        dataset="swebench_verified",
        program_id=program,
        repo="repo/x",
        tool_name="grep",
        turn_index=turn,
        decision_time_s=1.0 + turn,
        next_arrival_time_s=2.0 + turn,
        duration_ms=duration,
        outcome="reuse",
        duration_origin="measured_server_inter_request",
        source_id="src",
        source_order=float(turn),
        features={},
        action_hash="hash",
    )
    family, scope = profile.split(":")
    return EnrichedEvent(
        event=event,
        split="train",
        action=profile,
        action_family=family,
        action_scope=scope,
        action_profile=profile,
        command_count=1,
        path_count=1,
        has_recursive=False,
        has_regex=False,
        has_wildcard=False,
        active_requests=1,
        pressure_bin="low",
    )


class StageAPermutationTests(unittest.TestCase):
    def test_all_stage_a_configs_validate(self):
        root = Path(__file__).resolve().parents[1]
        for name in (
            "selective_stage_a_pilot_dev_v1.json",
            "selective_stage_a_pilot_dev_v2.json",
            "selective_stage_a_main_s00_s02_v1.json",
        ):
            with self.subTest(name=name):
                config = load_config(root / "experiments" / "e1" / "configs" / name)
                self.assertEqual(
                    config["schema_version"],
                    "ml_ttl_e1_selective_stage_a_config_v1",
                )

    def test_program_shuffle_is_deterministic_and_preserves_labels(self):
        rows = tuple(
            _row(program, turn, profile, 10.0 + turn)
            for program, profile in (("a", "search:narrow"), ("b", "read:broad"))
            for turn in range(3)
        )
        first, diagnostics = permute_action_trajectories(rows, 7)
        second, _ = permute_action_trajectories(rows, 7)
        self.assertEqual(first, second)
        self.assertTrue(diagnostics["labels_preserved"])
        self.assertEqual(diagnostics["permutable_programs"], 2)
        self.assertEqual(
            [(row.event.event_id, row.event.duration_ms) for row in rows],
            [(row.event.event_id, row.event.duration_ms) for row in first],
        )
        self.assertNotEqual(
            [row.action_profile for row in rows],
            [row.action_profile for row in first],
        )


if __name__ == "__main__":
    unittest.main()
