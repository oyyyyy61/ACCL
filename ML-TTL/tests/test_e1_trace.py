import json
import tempfile
import unittest
from pathlib import Path

from ml_ttl.e1_trace import (
    GENERATED_DURATION_ORIGIN,
    MEASURED_DURATION_ORIGIN,
    TraceEvent,
    _trajectory_final_outcome,
    classify_bash_action,
    extract_continuum_replay_events,
    extract_scheduler_bundle_events,
    load_canonical_events,
    validate_event,
    write_canonical_events,
)


def _metadata_row(instance_id: str = "owner__repo-1") -> dict:
    return {
        "repo": "owner/repo",
        "instance_id": instance_id,
        "problem_statement": "Fix the parser.\nAdd a regression test.",
        "created_at": "2024-01-01T00:00:00Z",
        "patch": "hidden",
        "test_patch": "hidden",
    }


def _server_event(
    kind: str, request_id: str, wall_time_s: float, monotonic_ns: int
) -> dict:
    legacy_key = (
        "Request_arrival_time"
        if kind == "arrival"
        else "Request_departure_time"
    )
    return {
        legacy_key: wall_time_s,
        "event_type": f"request_{kind}",
        "request_id": request_id,
        "job_id": "7",
        "wall_time_s": wall_time_s,
        "monotonic_ns": monotonic_ns,
    }


def _assistant(request_id: str, content: str) -> dict:
    return {
        "role": "assistant",
        "content": content,
        "extra": {"response": {"id": request_id}},
    }


def _extract_exact_fixture(
    root: Path, scheduler_events: list[dict], messages: list[dict]
):
    metadata_path = root / "swebench.jsonl"
    metadata_path.write_text(
        json.dumps(_metadata_row()) + "\n", encoding="utf-8"
    )
    scheduler_path = root / "scheduler_timestamps"
    scheduler_path.write_text(
        json.dumps({"7": scheduler_events}), encoding="utf-8"
    )
    trajectory_root = root / "trajectories" / "owner__repo-1"
    trajectory_root.mkdir(parents=True)
    trajectory = {
        "instance_id": "owner__repo-1",
        "info": {
            "exit_status": "Submitted",
            "config": {"model": {"job_id": 7}},
        },
        "messages": messages,
    }
    (trajectory_root / "owner__repo-1.traj.json").write_text(
        json.dumps(trajectory), encoding="utf-8"
    )
    return extract_scheduler_bundle_events(
        scheduler_path,
        root / "trajectories",
        metadata_path,
        "fixture",
    )


class E1TraceValidationTest(unittest.TestCase):
    def test_action_classifier_distinguishes_zero_one_and_multiple(self):
        self.assertEqual(
            classify_bash_action("plain response")[0], "no_action"
        )
        self.assertEqual(
            classify_bash_action("```bash\nls\n```")[0], "valid_action"
        )
        self.assertEqual(
            classify_bash_action("```bash\nls\n```\n```bash\npwd\n```")[0],
            "multiple_actions",
        )

    def test_step_limit_exit_is_right_censored(self):
        trajectory = {"info": {"exit_status": "LimitsExceeded"}}

        self.assertEqual(_trajectory_final_outcome(trajectory), "censored")

    def test_rejects_post_outcome_feature(self):
        event = TraceEvent(
            event_id="event-1",
            dataset="swebench_verified",
            program_id="program-1",
            repo="owner/repo",
            tool_name="pytest",
            turn_index=0,
            decision_time_s=1.0,
            next_arrival_time_s=1.2,
            duration_ms=200.0,
            outcome="reuse",
            duration_origin=MEASURED_DURATION_ORIGIN,
            source_id="fixture",
            source_order=1.0,
            features={"duration_ms": 200.0},
        )
        with self.assertRaisesRegex(ValueError, "post-outcome"):
            validate_event(event)

    def test_canonical_round_trip_is_lossless(self):
        event = TraceEvent(
            event_id="event-1",
            dataset="swebench_verified",
            program_id="program-1",
            repo="owner/repo",
            tool_name="pytest",
            turn_index=0,
            decision_time_s=1.0,
            next_arrival_time_s=1.2,
            duration_ms=200.0,
            outcome="reuse",
            duration_origin=MEASURED_DURATION_ORIGIN,
            source_id="fixture",
            source_order=1.0,
            features={"problem_chars": 20, "prior_gap_last_ms": None},
            action_hash="abc",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            write_canonical_events(path, (event,))
            loaded = load_canonical_events(path)
        self.assertEqual(loaded, (event,))


class E1TraceExtractionTest(unittest.TestCase):
    def test_scheduler_bundle_pairs_departure_with_next_arrival(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_path = root / "swebench.jsonl"
            metadata_path.write_text(
                json.dumps(_metadata_row()) + "\n", encoding="utf-8"
            )
            scheduler_path = root / "scheduler_timestamps"
            scheduler_path.write_text(
                json.dumps(
                    {
                        "7": [
                            {"Request_arrival_time": 10.0},
                            {"Request_departure_time": 11.0},
                            {"Request_arrival_time": 11.25},
                            {"Request_departure_time": 12.0},
                            {"Request_arrival_time": 12.75},
                            {"Request_departure_time": 13.0},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            trajectory_root = root / "trajectories" / "owner__repo-1"
            trajectory_root.mkdir(parents=True)
            trajectory = {
                "instance_id": "owner__repo-1",
                "info": {
                    "exit_status": "Submitted",
                    "config": {"model": {"job_id": 7}},
                },
                "messages": [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "task"},
                    {
                        "role": "assistant",
                        "content": "I will inspect the repository first.",
                    },
                    {
                        "role": "assistant",
                        "content": "Inspect\n```bash\nrg parser src\n```",
                    },
                    {"role": "user", "content": "match"},
                    {
                        "role": "assistant",
                        "content": "Test\n```bash\npytest -q\n```",
                    },
                    {"role": "user", "content": "passed"},
                    {
                        "role": "assistant",
                        "content": "Done\n```bash\necho done\n```",
                    },
                ],
            }
            (trajectory_root / "owner__repo-1.traj.json").write_text(
                json.dumps(trajectory), encoding="utf-8"
            )
            events, summary = extract_scheduler_bundle_events(
                scheduler_path,
                root / "trajectories",
                metadata_path,
                "fixture",
            )

        self.assertEqual(len(events), 3)
        self.assertAlmostEqual(events[0].duration_ms, 250.0)
        self.assertAlmostEqual(events[1].duration_ms, 750.0)
        self.assertEqual(events[0].tool_name, "rg")
        self.assertEqual(events[1].tool_name, "pytest")
        self.assertEqual(events[1].features["prior_gap_last_ms"], 250.0)
        self.assertEqual(events[0].duration_origin, MEASURED_DURATION_ORIGIN)
        self.assertEqual(events[2].outcome, "terminal")
        self.assertIsNone(events[2].duration_ms)
        self.assertEqual(summary.mismatched_programs, 0)

    def test_turn_mismatch_excludes_the_complete_program(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_path = root / "swebench.jsonl"
            metadata_path.write_text(
                json.dumps(_metadata_row()) + "\n", encoding="utf-8"
            )
            scheduler_path = root / "scheduler_timestamps"
            scheduler_path.write_text(
                json.dumps(
                    {
                        "7": [
                            {"Request_arrival_time": 10.0},
                            {"Request_departure_time": 11.0},
                            {"Request_arrival_time": 12.0},
                            {"Request_departure_time": 13.0},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            trajectory_root = root / "trajectories" / "owner__repo-1"
            trajectory_root.mkdir(parents=True)
            trajectory = {
                "instance_id": "owner__repo-1",
                "info": {
                    "exit_status": "Submitted",
                    "config": {"model": {"job_id": 7}},
                },
                "messages": [
                    {
                        "role": "assistant",
                        "content": "```bash\nrg parser src\n```",
                    }
                ],
            }
            (trajectory_root / "owner__repo-1.traj.json").write_text(
                json.dumps(trajectory), encoding="utf-8"
            )
            events, summary = extract_scheduler_bundle_events(
                scheduler_path,
                root / "trajectories",
                metadata_path,
                "fixture",
            )

        self.assertEqual(events, ())
        self.assertEqual(summary.mismatched_programs, 1)
        self.assertIn("bash_actions=1", summary.warnings[0])

    def test_request_id_join_accounts_for_no_action_response(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_path = root / "swebench.jsonl"
            metadata_path.write_text(
                json.dumps(_metadata_row()) + "\n", encoding="utf-8"
            )
            scheduler_path = root / "scheduler_timestamps"
            scheduler_path.write_text(
                json.dumps(
                    {
                        "7": [
                            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
                            _server_event("departure", "req-a", 11.0, 11_000_000_000),
                            _server_event("arrival", "req-b", 11.2, 11_250_000_000),
                            _server_event("departure", "req-b", 11.4, 11_400_000_000),
                            _server_event("arrival", "req-c", 12.0, 12_000_000_000),
                            _server_event("departure", "req-c", 13.0, 13_000_000_000),
                        ]
                    }
                ),
                encoding="utf-8",
            )
            trajectory_root = root / "trajectories" / "owner__repo-1"
            trajectory_root.mkdir(parents=True)
            trajectory = {
                "instance_id": "owner__repo-1",
                "info": {
                    "exit_status": "Submitted",
                    "config": {"model": {"job_id": 7}},
                },
                "messages": [
                    {"role": "user", "content": "task"},
                    _assistant("req-a", "Inspect\n```bash\nrg parser src\n```"),
                    {"role": "user", "content": "match"},
                    _assistant("req-b", "I forgot the required bash block."),
                    {"role": "user", "content": "format error"},
                    _assistant("req-c", "Test\n```bash\npytest -q\n```"),
                ],
            }
            (trajectory_root / "owner__repo-1.traj.json").write_text(
                json.dumps(trajectory), encoding="utf-8"
            )
            events, summary = extract_scheduler_bundle_events(
                scheduler_path,
                root / "trajectories",
                metadata_path,
                "fixture",
            )

        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].outcome, "reuse")
        self.assertEqual(events[1].outcome, "terminal")
        self.assertEqual([event.turn_index for event in events], [0, 2])
        self.assertAlmostEqual(events[0].duration_ms, 250.0)
        self.assertEqual(summary.exact_request_id_programs, 1)
        self.assertEqual(summary.positional_fallback_programs, 0)
        self.assertEqual(summary.invalid_action_responses, 1)
        self.assertEqual(summary.mismatched_programs, 0)
        self.assertEqual(summary.warnings, ())

    def test_request_id_join_uses_monotonic_gap_for_clean_program(self):
        scheduler_events = [
            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
            _server_event("departure", "req-a", 11.0, 11_000_000_000),
            _server_event("arrival", "req-b", 11.2, 11_250_000_000),
            _server_event("departure", "req-b", 12.0, 12_000_000_000),
        ]
        messages = [
            _assistant("req-a", "Inspect\n```bash\nrg parser src\n```"),
            _assistant("req-b", "Test\n```bash\npytest -q\n```"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            events, summary = _extract_exact_fixture(
                Path(directory), scheduler_events, messages
            )

        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(events[0].duration_ms, 250.0)
        self.assertEqual(events[1].outcome, "terminal")
        self.assertEqual(summary.exact_request_id_programs, 1)
        self.assertEqual(summary.mismatched_programs, 0)

    def test_request_id_join_fails_closed_on_trajectory_id_errors(self):
        scheduler_events = [
            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
            _server_event("departure", "req-a", 11.0, 11_000_000_000),
            _server_event("arrival", "req-b", 12.0, 12_000_000_000),
            _server_event("departure", "req-b", 13.0, 13_000_000_000),
        ]
        valid_a = _assistant("req-a", "Inspect\n```bash\nrg parser src\n```")
        valid_b = _assistant("req-b", "Test\n```bash\npytest -q\n```")
        missing_id = {
            "role": "assistant",
            "content": "Test\n```bash\npytest -q\n```",
            "extra": {"response": {}},
        }
        cases = {
            "reordered": [valid_b, valid_a],
            "duplicate": [valid_a, valid_a],
            "missing": [valid_a, missing_id],
        }
        for label, messages in cases.items():
            with (
                self.subTest(label=label),
                tempfile.TemporaryDirectory() as directory,
            ):
                events, summary = _extract_exact_fixture(
                    Path(directory), scheduler_events, messages
                )
            self.assertEqual(events, ())
            self.assertEqual(summary.exact_request_id_programs, 0)
            self.assertEqual(summary.mismatched_programs, 1)

    def test_request_id_join_counts_unmatched_scheduler_request(self):
        scheduler_events = [
            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
            _server_event("departure", "req-a", 11.0, 11_000_000_000),
            _server_event("arrival", "req-b", 12.0, 12_000_000_000),
            _server_event("departure", "req-b", 13.0, 13_000_000_000),
        ]
        messages = [
            _assistant("req-a", "Inspect\n```bash\nrg parser src\n```")
        ]
        with tempfile.TemporaryDirectory() as directory:
            events, summary = _extract_exact_fixture(
                Path(directory), scheduler_events, messages
            )

        self.assertEqual(events, ())
        self.assertEqual(summary.unmatched_scheduler_requests, 1)
        self.assertEqual(summary.mismatched_programs, 1)

    def test_request_id_join_rejects_mixed_and_duplicate_server_events(self):
        base_arrival = _server_event(
            "arrival", "req-a", 10.0, 10_000_000_000
        )
        base_departure = _server_event(
            "departure", "req-a", 11.0, 11_000_000_000
        )
        mixed_arrival = dict(base_arrival)
        mixed_arrival.pop("request_id")
        cases = {
            "mixed_ids": [mixed_arrival, base_departure],
            "duplicate_arrival": [
                base_arrival,
                dict(base_arrival),
                base_departure,
            ],
        }
        messages = [
            _assistant("req-a", "Inspect\n```bash\nrg parser src\n```")
        ]
        for label, scheduler_events in cases.items():
            with (
                self.subTest(label=label),
                tempfile.TemporaryDirectory() as directory,
            ):
                events, summary = _extract_exact_fixture(
                    Path(directory), scheduler_events, messages
                )
            self.assertEqual(events, ())
            self.assertEqual(summary.exact_request_id_programs, 0)
            self.assertEqual(summary.mismatched_programs, 1)

    def test_request_id_join_rejects_event_job_mismatch(self):
        scheduler_events = [
            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
            _server_event("departure", "req-a", 11.0, 11_000_000_000),
        ]
        scheduler_events[1]["job_id"] = "other-job"
        messages = [
            _assistant("req-a", "Inspect\n```bash\nrg parser src\n```")
        ]
        with tempfile.TemporaryDirectory() as directory:
            events, summary = _extract_exact_fixture(
                Path(directory), scheduler_events, messages
            )

        self.assertEqual(events, ())
        self.assertEqual(summary.mismatched_programs, 1)
        self.assertIn("Scheduler event job mismatch", summary.warnings[0])

    def test_request_id_join_rejects_scheduler_job_without_trajectory(self):
        scheduler_events = [
            _server_event("arrival", "req-a", 10.0, 10_000_000_000),
            _server_event("departure", "req-a", 11.0, 11_000_000_000),
        ]
        messages = [
            _assistant("req-a", "Inspect\n```bash\nrg parser src\n```")
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _extract_exact_fixture(root, scheduler_events, messages)
            scheduler_path = root / "scheduler_timestamps"
            scheduler = json.loads(scheduler_path.read_text(encoding="utf-8"))
            scheduler["99"] = [
                _server_event(
                    "arrival", "req-extra", 12.0, 12_000_000_000
                ),
                _server_event(
                    "departure", "req-extra", 13.0, 13_000_000_000
                ),
            ]
            scheduler_path.write_text(json.dumps(scheduler), encoding="utf-8")
            events, summary = extract_scheduler_bundle_events(
                scheduler_path,
                root / "trajectories",
                root / "swebench.jsonl",
                "fixture",
            )

        self.assertEqual(len(events), 1)
        self.assertEqual(summary.mismatched_programs, 1)
        self.assertEqual(summary.unmatched_scheduler_requests, 1)

    def test_replay_is_explicitly_marked_generated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_path = root / "swebench.jsonl"
            metadata_path.write_text(
                json.dumps(_metadata_row()) + "\n", encoding="utf-8"
            )
            result_path = root / "seed0.json"
            requests = [
                {
                    "turn_index": 0,
                    "tool_name": "search",
                    "tool_duration_ms": 80.0,
                    "prompt_tokens": 100,
                },
                {
                    "turn_index": 1,
                    "tool_name": "test",
                    "tool_duration_ms": 120.0,
                    "prompt_tokens": 120,
                },
            ]
            result_path.write_text(
                json.dumps(
                    {
                        "workload": {"dataset_kind": "swebench"},
                        "methodology": {
                            "tool_latency_trace_source": "synthetic lognormal"
                        },
                        "phases": [
                            {
                                "name": "program_fcfs",
                                "program_results": [
                                    {
                                        "source_index": 0,
                                        "requests": requests,
                                    }
                                ],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            events, summary = extract_continuum_replay_events(
                (result_path,), metadata_path, "replay"
            )

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].duration_origin, GENERATED_DURATION_ORIGIN)
        self.assertEqual(summary.duration_origin, GENERATED_DURATION_ORIGIN)


if __name__ == "__main__":
    unittest.main()
