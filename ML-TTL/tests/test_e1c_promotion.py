import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from ml_ttl.e1c_promotion import (
    EXPECTED_PILOT_DGP,
    _invariant_config_sha256,
    _student_t_ppf,
    build_promotion_audit,
    write_promotion_audit,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = (
        json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_pilot_definition(
    root: Path,
) -> tuple[Path, Path, list[list[dict[str, object]]]]:
    agent_config = root / "evidence" / "pilot_v3.yaml"
    agent_config.parent.mkdir(parents=True, exist_ok=True)
    agent_config.write_text("agent:\n  revision: pilot-v3\n", encoding="utf-8")
    blocks = []
    for block_index in range(3):
        blocks.append(
            [
                {
                    "execution_slot": offset,
                    "source_index": block_index * 10 + offset,
                    "instance_id": f"task-{block_index}-{offset}",
                    "repo": f"owner/repo-{offset}",
                }
                for offset in range(10)
            ]
        )
    projection_sha256 = "a" * 64
    payload = {
        "schema_version": "e1c_pilot_selection_v1",
        "projection_sha256": projection_sha256,
        "blocks": [
            {"block": index, "tasks": tasks}
            for index, tasks in enumerate(blocks)
        ],
    }
    selection_manifest = root / "evidence" / "selection.json"
    _write_json(
        selection_manifest,
        {
            "schema_version": "ml_ttl_e1c_pilot_selection_manifest_v2",
            "projection": {"sha256": projection_sha256},
            "selection_payload_sha256": _canonical_sha256(payload),
            "selection_payload": payload,
            "block_configs": [
                {
                    "block": index,
                    "block_id": f"pilot_b{index}",
                    "arrival_seed": 2026072810 + index,
                    "expected_task_count": 10,
                    "min_repo_count": 10,
                }
                for index in range(3)
            ],
            "aggregate_promotion_gate": {
                "required_block_count": 3,
                "require_all_blocks_integrity_pass": True,
                "expected_total_task_count": 30,
                "min_aggregate_reuse_events": 150,
                "benefit_labels_blinded": True,
                "exclude_all_pilot_tasks_from_confirmatory_main": True,
            },
        },
    )
    return selection_manifest, agent_config, blocks


def _resolved_config(
    run_id: str,
    block_index: int,
    tasks: list[dict[str, object]],
    selection_manifest: Path,
    agent_config: Path,
) -> dict[str, object]:
    identifiers = [str(task["instance_id"]) for task in tasks]
    return {
        "schema_version": "ml_ttl_e1c_collection_config_v3",
        "run_id": run_id,
        "stage": "pilot",
        "source_id": f"pilot-source-{block_index}",
        "executed_at_utc": f"2026-07-28T13:{block_index:02d}:00+00:00",
        "command": (
            "/project/.venv/bin/python experiments/e1c/collect.py "
            f"--config pilot_b{block_index}_single_4090_v3.json --execute"
        ),
        "raw_run": f"/project/data/e1/runs/{run_id}",
        "result_run": f"/project/results/e1c/{run_id}",
        "paths": {
            "metadata_path": "/metadata.jsonl",
            "model_path": "/model",
            "continuum_root": "/continuum",
            "vllm_executable": "/continuum/vllm",
            "mini_extra_executable": "/continuum/mini-extra",
            "agent_config_path": str(agent_config.resolve()),
        },
        "selection": {
            "instance_ids": identifiers,
            "block_id": f"pilot_b{block_index}",
            "selection_manifest": str(selection_manifest.resolve()),
            "allowed_field_projection_sha256": "a" * 64,
            "selection_payload_sha256": json.loads(
                selection_manifest.read_text(encoding="utf-8")
            )["selection_payload_sha256"],
            "method_development_only": True,
            "benefit_labels_blinded": True,
            "exclude_from_confirmatory_main": True,
        },
        "runtime": {
            "gpu_index": 0,
            "gpu_count": 1,
            "port": 8100,
            "workers": 4,
            "minimum_free_disk_gib": 80,
            "minimum_free_docker_gib": 80,
        },
        "server": {
            "scheduling_policy": "fcfs",
            "tensor_parallel_size": 1,
            "max_model_len": 16384,
            "max_num_seqs": 4,
        },
        "agent": {
            "step_limit": 10,
            "max_completion_tokens": 2048,
            "model_retry_attempts": 1,
            "arrival_mode": "workers",
            "arrival_seed": 2026072810 + block_index,
        },
        "integrity": {
            "expected_task_count": 10,
            "min_repo_count": 10,
            "min_reuse_events_per_program": 2,
        },
        "data_generating_process": deepcopy(EXPECTED_PILOT_DGP),
        "claim_boundary": ["pilot-v3"],
    }


def _make_block(
    root: Path,
    block_index: int,
    gaps: int,
    selection_manifest: Path,
    agent_config: Path,
    tasks: list[dict[str, object]],
) -> tuple[Path, Path]:
    run_id = f"pilot_block_{block_index}"
    raw_run = root / "raw" / run_id
    result_run = root / "results" / run_id
    config_path = raw_run / "config" / "resolved.json"
    selection_path = raw_run / "dataset" / "selection_manifest.json"
    events_path = raw_run / "canonical" / "events.jsonl"
    status_path = result_run / "summary" / "status.json"
    audit_path = result_run / "summary" / "bundle_audit.json"
    manifest_path = result_run / "hashes" / "MANIFEST.json"
    programs = [
        {
            "instance_id": task["instance_id"],
            "repo": task["repo"],
            "job_id": block_index * 100 + offset,
        }
        for offset, task in enumerate(tasks)
    ]
    _write_json(
        config_path,
        _resolved_config(
            run_id,
            block_index,
            tasks,
            selection_manifest,
            agent_config,
        ),
    )
    _write_json(
        selection_path,
        {
            "schema_version": "ml_ttl_e1c_selection_v1",
            "instances": programs,
        },
    )
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("w", encoding="utf-8") as handle:
        for item in programs:
            for turn in range(gaps):
                event = {
                    "schema_version": "ml_ttl_e1_event_v1",
                    "program_id": item["instance_id"],
                    "repo": item["repo"],
                    "tool_name": "shell" if turn % 2 else "cat",
                    "outcome": "reuse",
                    "duration_ms": 1000 + turn,
                    "features": {
                        "problem_chars": 100,
                        "problem_lines": 10,
                        "problem_code_fences": 0,
                    },
                }
                handle.write(json.dumps(event, sort_keys=True) + "\n")
            terminal = {
                "schema_version": "ml_ttl_e1_event_v1",
                "program_id": item["instance_id"],
                "repo": item["repo"],
                "tool_name": "submit",
                "outcome": "terminal",
                "duration_ms": None,
                "features": {
                    "problem_chars": 100,
                    "problem_lines": 10,
                    "problem_code_fences": 0,
                },
            }
            handle.write(json.dumps(terminal, sort_keys=True) + "\n")
    reuse = {str(item["instance_id"]): gaps for item in programs}
    records = [
        {
            "instance_id": item["instance_id"],
            "exit_status": "Submitted",
            "failure_categories": [],
        }
        for item in programs
    ]
    audit = {
        "schema_version": "ml_ttl_e1c_bundle_audit_v4",
        "passed": True,
        "checks": {"all_fixture_checks": True},
        "data_summary": {
            "events": 10 * (gaps + 1),
            "programs": 10,
            "repos": 10,
            "reuse_events": 10 * gaps,
            "tools": 3,
        },
        "diagnostics": {
            "canonical_program_ids": [
                item["instance_id"] for item in programs
            ],
            "programs": records,
            "reuse_events_by_program": reuse,
            "failure_counts": {},
        },
    }
    _write_json(audit_path, audit)
    _write_json(
        status_path,
        {
            "run_id": run_id,
            "stage": "pilot",
            "decision": "TRACE_PILOT_PASS",
            "audit": audit,
        },
    )
    output_paths = [
        config_path,
        selection_path,
        events_path,
        audit_path,
        status_path,
    ]
    _write_json(
        manifest_path,
        {
            "schema_version": "ml_ttl_e1c_manifest_v1",
            "inputs_and_code": [
                {
                    "path": str(agent_config.resolve()),
                    "sha256": _sha256(agent_config),
                }
            ],
            "outputs": [
                {"path": str(path.resolve()), "sha256": _sha256(path)}
                for path in output_paths
            ],
        },
    )
    return raw_run, result_run


def _refresh_manifest_outputs(result_run: Path) -> None:
    manifest_path = result_run / "hashes" / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["outputs"]:
        entry["sha256"] = _sha256(Path(entry["path"]))
    _write_json(manifest_path, manifest)


class E1cPilotPromotionTest(unittest.TestCase):
    def _blocks(
        self, root: Path, gaps: int
    ) -> tuple[list[Path], list[Path], Path, Path]:
        selection, agent, blocks = _make_pilot_definition(root)
        pairs = [
            _make_block(root, index, gaps, selection, agent, blocks[index])
            for index in range(3)
        ]
        return (
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            selection,
            agent,
        )

    @staticmethod
    def _audit(
        raw: list[Path], results: list[Path], selection: Path, agent: Path
    ) -> dict[str, object]:
        return build_promotion_audit(
            raw,
            results,
            selection_manifest=selection,
            agent_config=agent,
        )

    def test_promotes_high_yield_pilot_to_main_180(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, results, selection, agent = self._blocks(
                Path(directory), gaps=7
            )
            agent_sha256 = _sha256(agent)
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "MAIN_180")
        self.assertTrue(report["hard_gate_passed"])
        self.assertEqual(report["aggregate_counts"]["scheduled_tasks"], 30)
        self.assertEqual(report["aggregate_counts"]["reuse_gaps"], 210)
        self.assertEqual(report["gap_count_statistics"]["mean"], 7.0)
        self.assertTrue(
            report["hard_gate_checks"]["frozen_pilot_definition_verified"]
        )
        self.assertEqual(
            report["frozen_evidence"]["agent_config"]["sha256"],
            agent_sha256,
        )

    def test_promotes_medium_yield_pilot_to_main_225(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, results, selection, agent = self._blocks(
                Path(directory), gaps=5
            )
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "MAIN_225")
        self.assertEqual(report["aggregate_counts"]["reuse_gaps"], 150)

    def test_stops_when_gap_yield_is_below_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, results, selection, agent = self._blocks(
                Path(directory), gaps=4
            )
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertFalse(report["hard_gate_passed"])

    def test_missing_block_fails_without_partial_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            raw, results, selection, agent = self._blocks(
                Path(directory), gaps=7
            )
            report = self._audit(raw[:2], results[:2], selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIsNone(report["aggregate_counts"])
        self.assertIsNone(report["gap_count_statistics"])

    def test_manifest_drift_fails_closed_without_partial_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            events = raw[1] / "canonical" / "events.jsonl"
            events.write_text(events.read_text() + "\n", encoding="utf-8")
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIsNone(report["aggregate_counts"])
        self.assertIsNone(report["gap_count_statistics"])
        self.assertIn("SHA256 mismatch", report["validation_errors"][0]["error"])

    def test_task_order_swap_fails_against_frozen_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            config_path = raw[0] / "config" / "resolved.json"
            raw_selection_path = raw[0] / "dataset" / "selection_manifest.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            raw_selection = json.loads(
                raw_selection_path.read_text(encoding="utf-8")
            )
            config["selection"]["instance_ids"][0:2] = reversed(
                config["selection"]["instance_ids"][0:2]
            )
            raw_selection["instances"][0:2] = reversed(
                raw_selection["instances"][0:2]
            )
            _write_json(config_path, config)
            _write_json(raw_selection_path, raw_selection)
            _refresh_manifest_outputs(results[0])
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIn("task order", report["validation_errors"][0]["error"])

    def test_stale_selection_payload_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            config_path = raw[0] / "config" / "resolved.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["selection"]["selection_payload_sha256"] = "0" * 64
            _write_json(config_path, config)
            _refresh_manifest_outputs(results[0])
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIn("payload SHA256", report["validation_errors"][0]["error"])

    def test_stale_frozen_manifest_payload_hash_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            manifest = json.loads(selection.read_text(encoding="utf-8"))
            tasks = manifest["selection_payload"]["blocks"][0]["tasks"]
            tasks[0:2] = reversed(tasks[0:2])
            _write_json(selection, manifest)
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertFalse(
            report["hard_gate_checks"]["frozen_pilot_definition_verified"]
        )
        self.assertIn("stale", report["validation_errors"][0]["error"])

    def test_agent_config_hash_drift_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            agent.write_text("agent:\n  revision: changed\n", encoding="utf-8")
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIn("agent config", report["validation_errors"][0]["error"])

    def test_dgp_field_drift_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            config_path = raw[2] / "config" / "resolved.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["data_generating_process"][
                "normal_observation_output_char_cap"
            ] = 1999
            _write_json(config_path, config)
            _refresh_manifest_outputs(results[2])
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIn("data-generating", report["validation_errors"][0]["error"])

    def test_cross_block_runtime_drift_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            config_path = raw[1] / "config" / "resolved.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["runtime"]["workers"] = 3
            _write_json(config_path, config)
            _refresh_manifest_outputs(results[1])
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertFalse(
            report["hard_gate_checks"]["resolved_config_invariants_match"]
        )

    def test_real_resolved_execution_metadata_are_the_only_extra_ignores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection, agent, blocks = _make_pilot_definition(root)
            first = _resolved_config(
                "pilot_block_0", 0, blocks[0], selection, agent
            )
            second = _resolved_config(
                "pilot_block_1", 1, blocks[1], selection, agent
            )

            self.assertEqual(
                _invariant_config_sha256(first),
                _invariant_config_sha256(second),
            )

            runtime_drift = deepcopy(second)
            runtime_drift["runtime"]["workers"] = 3
            self.assertNotEqual(
                _invariant_config_sha256(first),
                _invariant_config_sha256(runtime_drift),
            )

            dgp_drift = deepcopy(second)
            dgp_drift["data_generating_process"]["max_model_len"] = 8192
            self.assertNotEqual(
                _invariant_config_sha256(first),
                _invariant_config_sha256(dgp_drift),
            )

    def test_audit_v4_requires_every_check_to_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            audit_path = results[0] / "summary" / "bundle_audit.json"
            status_path = results[0] / "summary" / "status.json"
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["checks"]["all_fixture_checks"] = False
            _write_json(audit_path, audit)
            status = json.loads(status_path.read_text(encoding="utf-8"))
            status["audit"] = audit
            _write_json(status_path, status)
            _refresh_manifest_outputs(results[0])
            report = self._audit(raw, results, selection, agent)

        self.assertEqual(report["decision"], "PILOT_STOP")
        self.assertIn("v4 checks failed", report["validation_errors"][0]["error"])

    def test_output_is_immutable_and_blinded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, results, selection, agent = self._blocks(root, gaps=7)
            output = root / "promotion" / "audit.json"
            report = write_promotion_audit(
                raw,
                results,
                output,
                selection_manifest=selection,
                agent_config=agent,
            )
            serialized = json.dumps(report, sort_keys=True)
            with self.assertRaises(FileExistsError):
                write_promotion_audit(
                    raw,
                    results,
                    output,
                    selection_manifest=selection,
                    agent_config=agent,
                )

        self.assertNotIn("duration_ms", serialized)
        self.assertNotIn("task-0-0", serialized)
        self.assertFalse(
            report["blinding"][
                "gap_associations_by_tool_repo_or_feature_emitted"
            ]
        )

    def test_standard_library_student_t_quantile(self):
        self.assertAlmostEqual(_student_t_ppf(0.90, 29), 1.311434, places=5)


if __name__ == "__main__":
    unittest.main()
