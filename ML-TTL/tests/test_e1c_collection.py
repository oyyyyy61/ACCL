import json
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import ml_ttl.e1c_collection as collection
from ml_ttl.e1c_collection import (
    CollectionError,
    CollectionPaths,
    SelectedInstance,
    _audit_collection,
    _bounded_stop_process_group,
    _manifest,
    _pull_missing_images,
    _selected_gpu_state,
    _signal_process_group,
    _stage_dataset,
    _trajectory_failure_categories,
    _wait_with_hard_timeout,
    build_server_command,
    build_workload_command,
    docker_image_name,
    execute_collection,
    load_collection_config,
    select_instances,
)
from ml_ttl.e1_trace import ExtractionSummary


def _config() -> dict:
    return {
        "schema_version": "ml_ttl_e1c_collection_config_v1",
        "run_id": "fixture",
        "stage": "smoke",
        "source_id": "fixture",
        "paths": {
            "metadata_path": "/data/swebench.jsonl",
            "model_path": "/models/qwen",
            "continuum_root": "/continuum",
            "vllm_executable": "/env/bin/vllm",
            "mini_extra_executable": "/env/bin/mini-extra",
            "agent_config_path": "/continuum/swebench.yaml",
        },
        "selection": {"instance_ids": ["owner__repo-2"]},
        "runtime": {
            "gpu_index": 0,
            "gpu_count": 1,
            "port": 8100,
            "workers": 1,
            "minimum_free_disk_gib": 100,
            "minimum_free_docker_gib": 100,
            "max_preflight_gpu_memory_used_mib": 1024,
            "max_preflight_gpu_utilization_pct": 20,
            "pull_missing_images": True,
            "docker_pull_timeout_s": 60,
            "server_start_timeout_s": 60,
            "workload_timeout_s": 60,
            "server_shutdown_timeout_s": 60,
        },
        "server": {
            "scheduling_policy": "fcfs",
            "tensor_parallel_size": 1,
            "dtype": "bfloat16",
            "gpu_memory_utilization": 0.82,
            "max_model_len": 8192,
            "max_num_seqs": 1,
            "max_num_batched_tokens": 8192,
            "enable_prefix_caching": True,
            "enforce_eager": True,
        },
        "agent": {
            "step_limit": 6,
            "job_timeout_s": 900,
            "max_completion_tokens": 2048,
            "model_retry_attempts": 1,
            "arrival_mode": "workers",
            "arrival_seed": 7,
            "jps": 0.01,
        },
        "integrity": {
            "expected_task_count": 1,
            "min_repo_count": 1,
            "min_reuse_events_per_program": 1,
            "min_reuse_events": 1,
            "min_valid_actions_per_program": 2,
            "max_truncated_no_action_fraction": 1.0,
            "max_invalid_action_fraction_per_program": 0.2,
            "max_malformed_no_action_responses": 0,
            "max_multiple_action_responses": 0,
            "max_unclassified_action_responses": 0,
            "allowed_exit_statuses": ["Submitted", "LimitsExceeded"],
            "max_context_failures": 0,
            "max_oom_failures": 0,
            "max_job_or_model_timeouts": 0,
            "max_unclassified_failures": 0,
            "require_exact_request_join": True,
            "require_zero_mismatch": True,
        },
    }


class E1cConfigTest(unittest.TestCase):
    def test_rejects_multiple_tasks_in_smoke(self):
        config = _config()
        config["selection"]["instance_ids"] = ["one", "two"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "smoke is limited"):
                load_collection_config(path)

    def test_canary_requires_exactly_five_tasks(self):
        config = _config()
        config["schema_version"] = "ml_ttl_e1c_collection_config_v2"
        config["stage"] = "canary"
        config["selection"]["instance_ids"] = ["one", "two", "three", "four"]
        config["integrity"]["expected_task_count"] = 4
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires exactly 5"):
                load_collection_config(path)

    def test_v2_requires_explicit_integrity_fields(self):
        config = _config()
        config["schema_version"] = "ml_ttl_e1c_collection_config_v2"
        del config["integrity"]["min_repo_count"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "min_repo_count"):
                load_collection_config(path)

    def test_rejects_multi_gpu_configuration(self):
        config = _config()
        config["runtime"]["gpu_count"] = 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one GPU"):
                load_collection_config(path)

    def test_rejects_nonpositive_timeouts(self):
        timeout_fields = (
            "docker_pull_timeout_s",
            "server_start_timeout_s",
            "workload_timeout_s",
            "server_shutdown_timeout_s",
        )
        for field in timeout_fields:
            with self.subTest(field=field):
                config = _config()
                config["runtime"][field] = 0
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.json"
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, field):
                        load_collection_config(path)

        config = _config()
        config["agent"]["job_timeout_s"] = -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "agent.job_timeout_s"):
                load_collection_config(path)

    def test_rejects_relaxed_integrity_configuration(self):
        for field in ("require_exact_request_join", "require_zero_mismatch"):
            with self.subTest(field=field):
                config = _config()
                config["integrity"][field] = False
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.json"
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "requires"):
                        load_collection_config(path)

    def test_rejects_negative_gpu_idle_limits(self):
        config = _config()
        config["runtime"]["max_preflight_gpu_memory_used_mib"] = -1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-negative"):
                load_collection_config(path)


class E1cSelectionTest(unittest.TestCase):
    def test_source_index_defines_stable_job_id(self):
        rows = [
            {"instance_id": "owner__repo-1", "repo": "owner/repo"},
            {"instance_id": "owner__repo-2", "repo": "owner/repo"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metadata.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            selected = select_instances(path, ["owner__repo-2"])

        self.assertEqual(selected[0].source_index, 1)
        self.assertEqual(selected[0].job_id, 2)
        self.assertEqual(selected[0].repo, "owner/repo")

    def test_docker_image_matches_mini_swe_agent_rule(self):
        self.assertEqual(
            docker_image_name("owner__repo-2"),
            "docker.io/swebench/sweb.eval.x86_64."
            "owner_1776_repo-2:latest",
        )

    def test_main_staging_persists_frozen_planned_split(self):
        selected = (
            SelectedInstance(
                instance_id="owner__repo-2",
                repo="owner/repo",
                source_index=1,
                job_id=2,
                source_sha256="source",
                record={"instance_id": "owner__repo-2", "repo": "owner/repo"},
            ),
        )
        planned = [
            {
                "instance_id": "owner__repo-2",
                "planned_split": "test",
                "within_repo_split_rank": 7,
                "acquisition_shard_index": 2,
                "analysis_block_index": 1,
                "execution_slot": 0,
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = CollectionPaths(root / "raw", root / "result")
            paths.dataset_dir.mkdir(parents=True)
            _stage_dataset(paths, selected, planned_tasks=planned)
            manifest = json.loads(
                (paths.dataset_dir / "selection_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            row = json.loads(
                (paths.dataset_dir / "train.jsonl").read_text(encoding="utf-8")
            )

        self.assertEqual(manifest["instances"][0]["planned_split"], "test")
        self.assertEqual(row["e1c_planned_split"], "test")


class E1cCommandTest(unittest.TestCase):
    def test_server_command_is_bounded_to_one_gpu(self):
        command = build_server_command(_config())
        self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "1")
        self.assertEqual(command[command.index("--max-num-seqs") + 1], "1")
        self.assertIn("--enforce-eager", command)

    def test_workload_command_freezes_agent_limits(self):
        paths = CollectionPaths(Path("/raw/run"), Path("/results/run"))
        command = build_workload_command(_config(), paths)
        self.assertEqual(command[command.index("--workers") + 1], "1")
        self.assertEqual(command[command.index("--step-limit") + 1], "6")
        self.assertEqual(command[command.index("--arrival-seed") + 1], "7")
        self.assertNotIn("--use-jps", command)

    def test_selected_gpu_state_parses_preflight_query(self):
        output = "0, NVIDIA GeForce RTX 4090, 24564, 232, 0\n"
        state = _selected_gpu_state(output, "0")

        self.assertIsNotNone(state)
        assert state is not None
        self.assertEqual(state["name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(state["memory_used_mib"], 232.0)
        self.assertEqual(state["utilization_pct"], 0.0)
        self.assertIsNone(_selected_gpu_state(output, "1"))


class E1cProcessLifecycleTest(unittest.TestCase):
    def test_bounded_cleanup_escalates_from_sigint_to_sigkill(self):
        process = mock.Mock()
        process.poll.return_value = None
        process.wait.side_effect = [
            subprocess.TimeoutExpired("worker", 5),
            0,
        ]
        with mock.patch.object(collection, "_signal_process_group") as send:
            escalated = _bounded_stop_process_group(
                process,
                label="worker",
                initial_signal=signal.SIGINT,
                graceful_timeout_s=5,
                kill_timeout_s=3,
            )

        self.assertTrue(escalated)
        self.assertEqual(
            send.call_args_list,
            [mock.call(process, signal.SIGINT), mock.call(process, signal.SIGKILL)],
        )

    def test_signal_process_group_tolerates_exit_race(self):
        process = mock.Mock(pid=1234)
        process.poll.return_value = None
        with mock.patch.object(
            collection.os, "killpg", side_effect=ProcessLookupError
        ):
            self.assertFalse(_signal_process_group(process, signal.SIGINT))

    def test_timeout_keeps_timeout_as_primary_when_cleanup_fails(self):
        process = mock.Mock()
        process.wait.side_effect = subprocess.TimeoutExpired("worker", 2)
        with mock.patch.object(
            collection,
            "_bounded_stop_process_group",
            side_effect=RuntimeError("cleanup broke"),
        ):
            with self.assertRaisesRegex(
                CollectionError, "worker exceeded hard timeout"
            ) as caught:
                _wait_with_hard_timeout(process, 2, "worker")

        self.assertTrue(
            any("cleanup broke" in note for note in caught.exception.__notes__)
        )

    def test_pull_is_tracked_and_post_pull_image_id_is_returned(self):
        config = _config()
        preflight = {
            "missing_images": ["example/image:latest"],
            "images": [
                {
                    "instance_id": "owner__repo-2",
                    "image": "example/image:latest",
                    "available": False,
                    "image_id": None,
                }
            ],
        }
        process = mock.Mock()
        tracked = []
        inspect = {
            "command": "docker image inspect example/image:latest",
            "returncode": 0,
            "stdout": "sha256:resolved\n",
            "stderr": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            preflight["docker_root"] = directory
            preflight["checks"] = {}
            with (
                mock.patch.object(
                    collection.subprocess, "Popen", return_value=process
                ),
                mock.patch.object(
                    collection, "_wait_with_hard_timeout", return_value=0
                ),
                mock.patch.object(collection, "_run_capture", return_value=inspect),
                mock.patch.object(collection, "_free_disk_gib", return_value=200),
            ):
                resolved = _pull_missing_images(
                    config, preflight, Path(directory), tracked
                )

        self.assertEqual(tracked, [process])
        self.assertEqual(resolved[0]["image_id"], "sha256:resolved")
        self.assertTrue(resolved[0]["available"])
        self.assertEqual(
            preflight["docker_pull_headroom_checks"],
            [
                {
                    "completed_missing_images": 1,
                    "total_missing_images": 1,
                    "image": "example/image:latest",
                    "docker_free_gib": 200,
                    "minimum_free_docker_gib": 100.0,
                    "passed": True,
                }
            ],
        )
        self.assertTrue(
            preflight["checks"]["docker_incremental_pull_headroom"]
        )

    def test_pull_fails_closed_at_first_incremental_disk_violation(self):
        config = _config()
        preflight = {
            "missing_images": ["example/one:latest", "example/two:latest"],
            "images": [],
            "checks": {},
        }
        process = mock.Mock()
        tracked = []
        with tempfile.TemporaryDirectory() as directory:
            preflight["docker_root"] = directory
            with (
                mock.patch.object(
                    collection.subprocess, "Popen", return_value=process
                ) as popen,
                mock.patch.object(
                    collection, "_wait_with_hard_timeout", return_value=0
                ),
                mock.patch.object(collection, "_free_disk_gib", return_value=79.5),
            ):
                with self.assertRaisesRegex(
                    CollectionError,
                    r"after 1/2 images: free=79\.500 GiB, "
                    r"minimum=100\.000 GiB",
                ):
                    _pull_missing_images(
                        config, preflight, Path(directory), tracked
                    )

        popen.assert_called_once()
        self.assertEqual(tracked, [process])
        self.assertFalse(
            preflight["checks"]["docker_incremental_pull_headroom"]
        )
        self.assertEqual(
            preflight["docker_pull_headroom_checks"][0][
                "completed_missing_images"
            ],
            1,
        )
        self.assertEqual(
            preflight["docker_pull_headroom_checks"][0]["docker_free_gib"],
            79.5,
        )

    def test_execute_persists_incremental_pull_audit_on_failure(self):
        config = _config()
        selected = (
            SelectedInstance(
                instance_id="owner__repo-2",
                repo="owner/repo",
                source_index=1,
                job_id=2,
                source_sha256="source",
                record={
                    "instance_id": "owner__repo-2",
                    "repo": "owner/repo",
                },
            ),
        )
        preflight = {
            "passed": True,
            "checks": {"ready": True},
            "missing_images": ["example/image:latest"],
            "images": [],
        }

        def fail_pull(*args):
            args[1]["docker_pull_headroom_checks"] = [
                {
                    "completed_missing_images": 1,
                    "total_missing_images": 1,
                    "docker_free_gib": 79.5,
                    "passed": False,
                }
            ]
            raise CollectionError("incremental disk gate failed")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with (
                mock.patch.object(
                    collection, "preflight_collection", return_value=preflight
                ),
                mock.patch.object(
                    collection, "select_instances", return_value=selected
                ),
                mock.patch.object(
                    collection, "_pull_missing_images", side_effect=fail_pull
                ),
                mock.patch.object(collection, "_persist_run_artifacts"),
            ):
                with self.assertRaisesRegex(
                    CollectionError, "incremental disk gate failed"
                ):
                    execute_collection(
                        config_path,
                        root / "raw",
                        root / "results",
                        "collect --execute",
                        (),
                    )

            persisted = json.loads(
                (
                    root
                    / "results"
                    / "fixture"
                    / "summary"
                    / "preflight.json"
                ).read_text(encoding="utf-8")
            )

        self.assertEqual(
            persisted["docker_pull_headroom_checks"][0]["docker_free_gib"],
            79.5,
        )

    def test_execute_preserves_primary_error_and_cleans_workload(self):
        config = _config()
        selected = (
            SelectedInstance(
                instance_id="owner__repo-2",
                repo="owner/repo",
                source_index=1,
                job_id=2,
                source_sha256="source",
                record={
                    "instance_id": "owner__repo-2",
                    "repo": "owner/repo",
                },
            ),
        )
        preflight = {
            "passed": True,
            "checks": {"ready": True},
            "missing_images": [],
            "images": [],
        }
        server_process = mock.Mock(name="server")
        workload_process = mock.Mock(name="workload")
        primary = CollectionError("primary workload failure")
        cleanup = CollectionError("workload cleanup failure")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            with (
                mock.patch.object(
                    collection, "preflight_collection", return_value=preflight
                ),
                mock.patch.object(
                    collection, "select_instances", return_value=selected
                ),
                mock.patch.object(
                    collection, "_pull_missing_images", return_value=[]
                ),
                mock.patch.object(
                    collection.subprocess,
                    "Popen",
                    side_effect=[server_process, workload_process],
                ),
                mock.patch.object(collection, "_wait_for_server"),
                mock.patch.object(
                    collection, "_wait_with_hard_timeout", side_effect=primary
                ),
                mock.patch.object(
                    collection,
                    "_bounded_stop_process_group",
                    side_effect=cleanup,
                ) as bounded_stop,
                mock.patch.object(collection, "_stop_server"),
                mock.patch.object(collection, "_persist_run_artifacts") as persist,
            ):
                with self.assertRaisesRegex(
                    CollectionError, "primary workload failure"
                ) as caught:
                    execute_collection(
                        config_path,
                        root / "raw",
                        root / "results",
                        "collect --execute",
                        (),
                    )

        bounded_stop.assert_called_once()
        self.assertIs(
            bounded_stop.call_args.args[0],
            workload_process,
        )
        self.assertTrue(
            any(
                "workload cleanup failure" in note
                for note in caught.exception.__notes__
            )
        )
        self.assertEqual(
            persist.call_args.args[1]["decision"], "COLLECTION_FAILED"
        )


class E1cAuditAndManifestTest(unittest.TestCase):
    def test_audit_uses_staged_metadata_and_dynamic_pass_decision(self):
        config = _config()
        config["stage"] = "pilot"
        selected = (
            SelectedInstance(
                instance_id="owner__repo-2",
                repo="owner/repo",
                source_index=1,
                job_id=2,
                source_sha256="source",
                record={},
            ),
        )
        extraction = ExtractionSummary(
            source_id="fixture",
            events=2,
            programs=1,
            repos=1,
            tools=1,
            observed_reuse_events=1,
            duration_origin="measured_server_inter_request",
            mismatched_programs=0,
            skipped_programs=0,
            exact_request_id_programs=1,
            positional_fallback_programs=0,
            unmatched_scheduler_requests=0,
            invalid_action_responses=0,
            warnings=(),
        )
        summary = {
            "events": 2,
            "programs": 1,
            "repos": 1,
            "reuse_events": 1,
            "all_durations_measured": True,
        }
        diagnostics = {
            "programs": [
                {
                    "call_chain_consistent": True,
                    "api_calls_within_step_limit": True,
                    "exit_status_allowed": True,
                    "api_calls": 2,
                    "valid_action_count": 2,
                    "invalid_action_count": 0,
                    "action_classification_counts": {"valid_action": 2},
                }
            ],
            "trajectory_program_ids": ["owner__repo-2"],
            "canonical_program_ids": ["owner__repo-2"],
            "scheduler_job_ids": ["2"],
            "canonical_repos": ["owner/repo"],
            "reuse_events_by_program": {"owner__repo-2": 1},
            "trajectory_parse_failures": [],
            "failure_counts": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = CollectionPaths(root / "raw", root / "results")
            diagnostics["trajectory_file_paths"] = [
                str(
                    paths.trajectory_dir
                    / "owner__repo-2"
                    / "owner__repo-2.traj.json"
                )
            ]
            for path in (
                paths.dataset_dir,
                paths.server_dir,
                paths.trajectory_dir / "owner__repo-2",
                paths.canonical_dir,
                paths.result_run / "summary",
            ):
                path.mkdir(parents=True, exist_ok=True)
            (paths.dataset_dir / "train.jsonl").write_text("{}\n")
            (paths.server_dir / "scheduler_timestamps").write_text("{}")
            (paths.server_dir / "scheduler_events.jsonl").write_text("{}\n")
            (
                paths.trajectory_dir
                / "owner__repo-2"
                / "owner__repo-2.traj.json"
            ).write_text("{}")
            with (
                mock.patch.object(
                    collection,
                    "extract_scheduler_bundle_events",
                    return_value=((), extraction),
                ) as extract,
                mock.patch.object(collection, "write_canonical_events"),
                mock.patch.object(
                    collection, "summarize_events", return_value=summary
                ),
                mock.patch.object(
                    collection,
                    "_collection_diagnostics",
                    return_value=diagnostics,
                ),
            ):
                result = _audit_collection(config, paths, selected)

        self.assertEqual(result["decision"], "TRACE_PILOT_PASS")
        self.assertEqual(
            extract.call_args.args[2], paths.dataset_dir / "train.jsonl"
        )

    def test_audit_rejects_aggregate_gap_concentration(self):
        config = _config()
        config["stage"] = "pilot"
        config["selection"]["instance_ids"] = ["one", "two"]
        config["integrity"]["expected_task_count"] = 2
        config["integrity"]["min_reuse_events_per_program"] = 2
        config["integrity"]["min_reuse_events"] = 4
        config["integrity"]["min_repo_count"] = 2
        selected = tuple(
            SelectedInstance(
                instance_id=instance_id,
                repo=f"repo/{instance_id}",
                source_index=index,
                job_id=index + 1,
                source_sha256="source",
                record={},
            )
            for index, instance_id in enumerate(("one", "two"))
        )
        extraction = ExtractionSummary(
            source_id="fixture",
            events=6,
            programs=2,
            repos=2,
            tools=1,
            observed_reuse_events=4,
            duration_origin="measured_server_inter_request",
            mismatched_programs=0,
            skipped_programs=0,
            exact_request_id_programs=2,
            positional_fallback_programs=0,
            unmatched_scheduler_requests=0,
            invalid_action_responses=0,
            warnings=(),
        )
        summary = {
            "events": 6,
            "programs": 2,
            "repos": 2,
            "reuse_events": 4,
            "all_durations_measured": True,
        }
        diagnostics = {
            "programs": [
                {
                    "call_chain_consistent": True,
                    "api_calls_within_step_limit": True,
                    "exit_status_allowed": True,
                    "api_calls": 3,
                    "valid_action_count": 3,
                    "invalid_action_count": 0,
                    "action_classification_counts": {"valid_action": 3},
                },
                {
                    "call_chain_consistent": True,
                    "api_calls_within_step_limit": True,
                    "exit_status_allowed": True,
                    "api_calls": 3,
                    "valid_action_count": 3,
                    "invalid_action_count": 0,
                    "action_classification_counts": {"valid_action": 3},
                },
            ],
            "trajectory_program_ids": ["one", "two"],
            "canonical_program_ids": ["one", "two"],
            "scheduler_job_ids": ["1", "2"],
            "canonical_repos": ["repo/one", "repo/two"],
            "reuse_events_by_program": {"one": 4, "two": 0},
            "trajectory_parse_failures": [],
            "failure_counts": {},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = CollectionPaths(root / "raw", root / "results")
            diagnostics["trajectory_file_paths"] = [
                str(paths.trajectory_dir / name / f"{name}.traj.json")
                for name in ("one", "two")
            ]
            for path in (
                paths.dataset_dir,
                paths.server_dir,
                paths.canonical_dir,
                paths.result_run / "summary",
            ):
                path.mkdir(parents=True, exist_ok=True)
            (paths.dataset_dir / "train.jsonl").write_text("{}\n")
            (paths.server_dir / "scheduler_timestamps").write_text("{}")
            (paths.server_dir / "scheduler_events.jsonl").write_text("{}\n")
            with (
                mock.patch.object(
                    collection,
                    "extract_scheduler_bundle_events",
                    return_value=((), extraction),
                ),
                mock.patch.object(collection, "write_canonical_events"),
                mock.patch.object(
                    collection, "summarize_events", return_value=summary
                ),
                mock.patch.object(
                    collection,
                    "_collection_diagnostics",
                    return_value=diagnostics,
                ),
            ):
                result = _audit_collection(config, paths, selected)

        self.assertEqual(result["decision"], "TRACE_INTEGRITY_FAIL")
        self.assertFalse(
            result["audit"]["checks"]["minimum_reuse_events_per_program"]
        )


class E1cFailureClassificationTest(unittest.TestCase):
    def test_hard_failures_and_tool_timeout_are_separate(self):
        allowed = {"Submitted", "LimitsExceeded"}
        self.assertEqual(
            _trajectory_failure_categories(
                status="JobTimeoutError",
                traceback_text="",
                messages=[],
                allowed_statuses=allowed,
            ),
            ["job_or_model_timeout"],
        )
        self.assertEqual(
            _trajectory_failure_categories(
                status="Submitted",
                traceback_text="",
                messages=[{"role": "user", "content": "Command timed out"}],
                allowed_statuses=allowed,
            ),
            ["tool_execution_timeout"],
        )

    def test_context_and_oom_are_hard_failures(self):
        allowed = {"Submitted", "LimitsExceeded"}
        self.assertEqual(
            _trajectory_failure_categories(
                status="ContextLengthExceeded",
                traceback_text="",
                messages=[],
                allowed_statuses=allowed,
            ),
            ["context_length"],
        )
        self.assertEqual(
            _trajectory_failure_categories(
                status="RuntimeError",
                traceback_text="CUDA out of memory",
                messages=[],
                allowed_statuses=allowed,
            ),
            ["cuda_oom"],
        )

    def test_manifest_hashes_environment_and_records_docker_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = CollectionPaths(root / "raw", root / "results")
            (paths.result_run / "env").mkdir(parents=True)
            paths.raw_run.mkdir(parents=True)
            (paths.raw_run / "trace.jsonl").write_text("{}\n")
            config_path = root / "config.json"
            metadata_path = root / "metadata.jsonl"
            config_path.write_text("{}")
            metadata_path.write_text("{}\n")
            docker_images = (
                {
                    "instance_id": "owner__repo-2",
                    "image": "example/image:latest",
                    "image_id": "sha256:resolved",
                    "available": True,
                },
            )

            manifest = _manifest(
                paths,
                config_path,
                (),
                metadata_path,
                docker_images,
            )

            output_paths = {item["path"] for item in manifest["outputs"]}
            environment_path = paths.result_run / "env" / "environment.json"
            self.assertIn(str(environment_path.resolve()), output_paths)
            self.assertEqual(
                manifest["docker_images"][0]["image_id"], "sha256:resolved"
            )


if __name__ == "__main__":
    unittest.main()
