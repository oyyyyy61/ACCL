import json
import unittest
from pathlib import Path

from ml_ttl.e1c_collection import load_collection_config


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "experiments" / "e1c" / "configs"
AGENT_CONFIG = (
    CONFIG_ROOT / "agents" / "swebench_qwen3_nothink_obs2k_v3.yaml"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class E1cPilotV3RevisionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.agent_config = AGENT_CONFIG.read_text(encoding="utf-8")

    def test_qwen3_soft_switch_is_last_system_instruction(self) -> None:
        system_section = self.agent_config.split(
            "  instance_template: |", maxsplit=1
        )[0]
        self.assertTrue(system_section.rstrip().endswith("/no_think"))
        self.assertEqual(system_section.count("/no_think"), 1)

    def test_normal_observation_retains_exactly_head_and_tail(self) -> None:
        section = self.agent_config.split(
            "  action_observation_template: |", maxsplit=1
        )[1].split("  timeout_template: |", maxsplit=1)[0]
        self.assertIn("output.output | length <= 2000", section)
        self.assertIn("output.output | length - 2000", section)
        self.assertIn("output.output[:1000]", section)
        self.assertIn("output.output[-1000:]", section)

    def test_timeout_observation_uses_same_bound(self) -> None:
        section = self.agent_config.split(
            "  timeout_template: |", maxsplit=1
        )[1].split("  format_error_template: |", maxsplit=1)[0]
        self.assertIn("output | length <= 2000", section)
        self.assertIn("output | length - 2000", section)
        self.assertIn("output[:1000]", section)
        self.assertIn("output[-1000:]", section)

    def test_repair_canary_targets_five_observed_failures(self) -> None:
        path = CONFIG_ROOT / "canary_pilot_repair_single_4090_v3.json"
        config = load_collection_config(path)

        self.assertEqual(config["stage"], "canary")
        self.assertEqual(config["runtime"]["workers"], 1)
        self.assertEqual(config["integrity"]["expected_task_count"], 5)
        self.assertEqual(
            config["integrity"]["max_truncated_no_action_fraction"],
            0.05,
        )
        self.assertEqual(config["integrity"]["max_context_failures"], 0)
        self.assertEqual(
            config["selection"]["instance_ids"],
            [
                "django__django-11099",
                "pydata__xarray-3677",
                "scikit-learn__scikit-learn-9288",
                "pylint-dev__pylint-6528",
                "sympy__sympy-13852",
            ],
        )

    def test_pilot_v3_preserves_v2_selection_and_runtime(self) -> None:
        for block in range(3):
            with self.subTest(block=block):
                old_path = CONFIG_ROOT / f"pilot_b{block}_single_4090_v2.json"
                new_path = CONFIG_ROOT / f"pilot_b{block}_single_4090_v3.json"
                old = _load_json(old_path)
                new = load_collection_config(new_path)

                self.assertEqual(new["selection"], old["selection"])
                self.assertEqual(new["runtime"], old["runtime"])
                self.assertEqual(new["server"], old["server"])
                self.assertEqual(new["agent"], old["agent"])
                self.assertEqual(new["integrity"], old["integrity"])
                self.assertEqual(
                    new["paths"]["agent_config_path"], str(AGENT_CONFIG)
                )
                self.assertEqual(
                    new["data_generating_process"]["revision_id"],
                    "qwen3_soft_nothink_obs2k_v3",
                )
                self.assertEqual(
                    new["data_generating_process"][
                        "normal_observation_output_char_cap"
                    ],
                    2000,
                )
                self.assertEqual(
                    new["data_generating_process"][
                        "timeout_observation_output_char_cap"
                    ],
                    2000,
                )

    def test_pilot_b1_retry1_changes_only_run_identity(self) -> None:
        original = _load_json(
            CONFIG_ROOT / "pilot_b1_single_4090_v3.json"
        )
        retry = load_collection_config(
            CONFIG_ROOT / "pilot_b1_single_4090_v3_retry1.json"
        )

        self.assertNotEqual(retry["run_id"], original["run_id"])
        self.assertNotEqual(retry["source_id"], original["source_id"])
        for field in ("run_id", "source_id"):
            original.pop(field)
            retry.pop(field)
        self.assertEqual(retry, original)


if __name__ == "__main__":
    unittest.main()
