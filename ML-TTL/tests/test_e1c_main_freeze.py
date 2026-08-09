"""Tests for blinded, deterministic E1c main selection freezing."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from ml_ttl.e1c_collection import (
    CollectionError,
    _verify_main_freeze_binding,
    load_collection_config,
)
from ml_ttl.e1c_main_freeze import (
    DEFAULT_PREREGISTRATION_PATH,
    DEFAULT_SPEC_PATH,
    MainFreezeError,
    MetadataRecord,
    _contains_files,
    _development_exclusions,
    _nested_difference_paths,
    _read_json,
    _read_metadata,
    _resolve_source_paths,
    _systematic_midpoint_ranks,
    _validate_spec,
    _validate_promotion_contract,
    _verify_development_evidence,
    _verify_metadata_projection,
    _verify_preregistration,
    _verify_v4_retry_config_pair,
    build_main_artifacts,
    create_main_freeze,
    verify_main_freeze,
)
from ml_ttl.e1c_promotion import build_promotion_audit


def _spec() -> dict:
    return _read_json(DEFAULT_SPEC_PATH)


def _promotion(decision: str) -> dict:
    return {
        "schema_version": "ml_ttl_e1c_pilot_promotion_v1",
        "decision": decision,
        "hard_gate_passed": decision != "PILOT_STOP",
        "hard_gate_checks": {
            "exactly_three_blocks": decision != "PILOT_STOP",
            "all_blocks_hard_integrity_verified": decision != "PILOT_STOP",
        },
        "inputs": [],
        "blinding": {
            "latency_values_or_statistics_emitted": False,
            "gap_associations_by_tool_repo_or_feature_emitted": False,
        },
    }


def _synthetic_records() -> tuple[tuple[MetadataRecord, ...], frozenset[str]]:
    repo_sizes = [1, 2, *([26] * 7), *([25] * 3)]
    records = []
    by_repo = []
    source_index = 0
    for repo_index, size in enumerate(repo_sizes):
        repo_records = []
        for local_index in range(size):
            record = MetadataRecord(
                source_index=source_index,
                instance_id=f"owner{repo_index}__repo-{local_index:03d}",
                repo=f"owner{repo_index}/repo{repo_index}",
                problem_statement=("x" * (10 + local_index)),
                created_at=(
                    f"2020-{repo_index + 1:02d}-{local_index + 1:02d}T00:00:00Z"
                ),
            )
            records.append(record)
            repo_records.append(record)
            source_index += 1
        by_repo.append(repo_records)
    excluded = {
        record.instance_id for record in (*by_repo[0], *by_repo[1])
    }
    for repo_index in range(2, 12):
        count = 4 if repo_index < 4 else 3
        excluded.update(
            record.instance_id for record in by_repo[repo_index][:count]
        )
    assert len(records) == 260
    assert len(excluded) == 35
    assert len(records) - len(excluded) == 225
    return tuple(records), frozenset(excluded)


def _build(decision: str):
    spec = _spec()
    records, excluded = _synthetic_records()
    return build_main_artifacts(
        spec=spec,
        promotion=_promotion(decision),
        records=records,
        excluded=excluded,
        exclusion_sources={"synthetic": sorted(excluded)},
        metadata_projection={
            **spec["metadata_projection"],
            "observed_record_count": len(records),
            "verified_sha256": "projection",
        },
        output_dir=Path("/tmp/e1c-main-freeze-test"),
        input_provenance=[
            {"label": "promotion", "path": "/promotion", "sha256": "p"},
            {"label": "freeze_spec", "path": "/spec", "sha256": "s"},
        ],
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _make_pilot_fixture(
    root: Path,
    block_index: int,
    config: dict,
    repos: dict[str, str],
) -> tuple[Path, Path]:
    run_id = config["run_id"]
    raw_run = root / "raw" / run_id
    result_run = root / "results" / run_id
    config_path = raw_run / "config" / "resolved.json"
    selection_path = raw_run / "dataset" / "selection_manifest.json"
    events_path = raw_run / "canonical" / "events.jsonl"
    audit_path = result_run / "summary" / "bundle_audit.json"
    status_path = result_run / "summary" / "status.json"
    manifest_path = result_run / "hashes" / "MANIFEST.json"
    programs = [
        {
            "instance_id": instance_id,
            "repo": repos[instance_id],
            "source_index": index,
            "job_id": block_index * 100 + index,
        }
        for index, instance_id in enumerate(config["selection"]["instance_ids"])
    ]
    resolved = {
        **config,
        "executed_at_utc": f"2026-07-28T13:{block_index:02d}:00+00:00",
        "command": f"collect --block {block_index}",
        "raw_run": str(raw_run.resolve()),
        "result_run": str(result_run.resolve()),
    }
    _write_json(config_path, resolved)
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
            for turn in range(7):
                event = {
                    "schema_version": "ml_ttl_e1_event_v1",
                    "program_id": item["instance_id"],
                    "repo": item["repo"],
                    "tool_name": "shell",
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
    reuse = {item["instance_id"]: 7 for item in programs}
    program_diagnostics = [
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
            "events": 80,
            "programs": 10,
            "repos": len({item["repo"] for item in programs}),
            "reuse_events": 70,
            "tools": 2,
        },
        "diagnostics": {
            "canonical_program_ids": [item["instance_id"] for item in programs],
            "programs": program_diagnostics,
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
    agent_config = Path(config["paths"]["agent_config_path"]).resolve()
    outputs = [config_path, selection_path, events_path, audit_path, status_path]
    _write_json(
        manifest_path,
        {
            "schema_version": "ml_ttl_e1c_manifest_v1",
            "inputs_and_code": [
                {
                    "path": str(agent_config),
                    "sha256": _sha256(agent_config),
                }
            ],
            "outputs": [
                {"path": str(path.resolve()), "sha256": _sha256(path)}
                for path in outputs
            ],
        },
    )
    return raw_run, result_run


def _create_frozen_main_fixture(root: Path) -> tuple[Path, dict]:
    promotion_path = Path(
        "results/e1c/"
        "e1c_20260728_pilot_promotion_qwen3_8b_single_4090_v3.json"
    )
    output = root / "main-freeze"
    manifest = create_main_freeze(promotion_path, output)
    return output, manifest


def _rewrite_freeze_manifest(output: Path, manifest: dict) -> None:
    manifest_path = output / "selection_manifest.json"
    _write_json(manifest_path, manifest)
    (output / "selection_manifest.sha256").write_text(
        f"{_sha256(manifest_path)}  selection_manifest.json\n",
        encoding="ascii",
    )


class E1cMainFreezeSelectionTest(unittest.TestCase):
    def test_main_180_has_eighteen_ten_task_shards(self):
        manifest, configs = _build("MAIN_180")

        self.assertEqual(manifest["summary"]["selected_tasks"], 180)
        self.assertEqual(manifest["summary"]["selected_repositories"], 10)
        self.assertEqual(manifest["summary"]["acquisition_shards"], 18)
        self.assertEqual(manifest["summary"]["analysis_blocks"], 9)
        self.assertEqual(len(configs), 18)
        self.assertTrue(
            all(
                config["integrity"]["expected_task_count"] == 10
                for _, config in configs
            )
        )
        analysis = manifest["selection_payload"]["analysis_blocks"]
        self.assertEqual([item["task_count"] for item in analysis], [20] * 9)

    def test_main_225_has_twenty_three_bounded_shards(self):
        manifest, configs = _build("MAIN_225")

        shard_sizes = [
            item["task_count"]
            for item in manifest["selection_payload"]["acquisition_shards"]
        ]
        analysis_sizes = [
            item["task_count"]
            for item in manifest["selection_payload"]["analysis_blocks"]
        ]
        self.assertEqual(shard_sizes, [10] * 22 + [5])
        self.assertEqual(analysis_sizes, [20] * 11 + [5])
        self.assertEqual(len(configs), 23)
        self.assertEqual(
            configs[-1][1]["integrity"]["expected_task_count"], 5
        )

    def test_every_selected_repository_spans_all_planned_splits(self):
        manifest, _ = _build("MAIN_180")
        by_repo = {}
        tasks = [
            task
            for shard in manifest["selection_payload"]["acquisition_shards"]
            for task in shard["tasks"]
        ]
        for task in tasks:
            by_repo.setdefault(task["repo"], set()).add(task["planned_split"])

        self.assertEqual(len(by_repo), 10)
        self.assertTrue(
            all(
                values == {"train", "validation", "test"}
                for values in by_repo.values()
            )
        )

    def test_duration_diagnostics_do_not_change_selection(self):
        first, _ = _build("MAIN_180")
        spec = _spec()
        records, excluded = _synthetic_records()
        changed = _promotion("MAIN_180")
        changed["gap_count_statistics"] = {
            "mean": 999999.0,
            "duration_ms": [1.0, 2.0, 3.0],
        }
        second, _ = build_main_artifacts(
            spec=spec,
            promotion=changed,
            records=records,
            excluded=excluded,
            exclusion_sources={"synthetic": sorted(excluded)},
            metadata_projection={
                **spec["metadata_projection"],
                "observed_record_count": len(records),
                "verified_sha256": "projection",
            },
            output_dir=Path("/tmp/e1c-main-freeze-test"),
            input_provenance=[
                {
                    "label": "promotion",
                    "path": "/promotion",
                    "sha256": "p",
                },
                {"label": "freeze_spec", "path": "/spec", "sha256": "s"},
            ],
        )

        self.assertEqual(
            first["selection_payload"], second["selection_payload"]
        )
        self.assertEqual(
            first["selection_payload_sha256"],
            second["selection_payload_sha256"],
        )

    def test_generated_collection_configs_pass_schema_validation(self):
        _, configs = _build("MAIN_180")
        with tempfile.TemporaryDirectory() as directory:
            for filename, config in configs:
                path = Path(directory) / filename
                path.write_text(
                    json.dumps(config, ensure_ascii=True), encoding="utf-8"
                )
                loaded = load_collection_config(path)
                self.assertEqual(loaded["stage"], "main")
                self.assertLessEqual(
                    loaded["integrity"]["expected_task_count"], 10
                )

    def test_main_configs_carry_frozen_planned_split_per_task(self):
        _, configs = _build("MAIN_180")
        for _, config in configs:
            tasks = config["selection"]["tasks"]
            self.assertEqual(
                config["selection"]["instance_ids"],
                [task["instance_id"] for task in tasks],
            )
            self.assertTrue(
                all(
                    task["planned_split"] in {"train", "validation", "test"}
                    for task in tasks
                )
            )

    def test_main_dgp_and_agent_match_pilot_v3(self):
        spec = _spec()
        source_paths = _resolve_source_paths(spec)
        pilot = _read_json(source_paths["pilot_config_0"])
        _, configs = _build("MAIN_180")
        for _, config in configs:
            self.assertEqual(
                config["data_generating_process"],
                pilot["data_generating_process"],
            )
            self.assertEqual(
                config["paths"]["agent_config_path"],
                pilot["paths"]["agent_config_path"],
            )

    def test_pilot_stop_cannot_freeze_main(self):
        with self.assertRaisesRegex(MainFreezeError, "did not authorize"):
            _validate_promotion_contract(_promotion("PILOT_STOP"), _spec())

    def test_systematic_midpoint_ranks_are_exact(self):
        self.assertEqual(_systematic_midpoint_ranks(10, 4), (1, 3, 6, 8))
        self.assertEqual(_systematic_midpoint_ranks(5, 5), (0, 1, 2, 3, 4))


class E1cMainFreezeRealInputTest(unittest.TestCase):
    def test_real_metadata_projection_and_development_union(self):
        spec = _spec()
        source_paths = _resolve_source_paths(spec)
        records = _read_metadata(source_paths["metadata"])
        projection = _verify_metadata_projection(records, spec)
        configs = {
            label: _read_json(path)
            for label, path in source_paths.items()
            if label != "metadata"
        }
        excluded, _ = _development_exclusions(configs, spec)

        self.assertEqual(projection["observed_record_count"], 500)
        self.assertEqual(len(excluded), 35)
        source_repos = {record.repo for record in records}
        eligible_repos = {
            record.repo
            for record in records
            if record.instance_id not in excluded
        }
        self.assertEqual(len(source_repos), 12)
        self.assertEqual(len(eligible_repos), 10)
        self.assertEqual(source_repos - eligible_repos, {
            "mwaskom/seaborn",
            "pallets/flask",
        })

    def test_real_selection_payload_hashes_are_frozen_for_both_branches(self):
        spec = _spec()
        source_paths = _resolve_source_paths(spec)
        records = _read_metadata(source_paths["metadata"])
        projection = _verify_metadata_projection(records, spec)
        configs = {
            label: _read_json(path)
            for label, path in source_paths.items()
            if label != "metadata"
        }
        excluded, sources = _development_exclusions(configs, spec)
        observed = {}
        for decision in ("MAIN_180", "MAIN_225"):
            manifest, _ = build_main_artifacts(
                spec=spec,
                promotion=_promotion(decision),
                records=records,
                excluded=excluded,
                exclusion_sources=sources,
                metadata_projection=projection,
                output_dir=Path("/tmp/e1c-main-real-preview"),
                input_provenance=[
                    {
                        "label": "promotion",
                        "path": "/promotion",
                        "sha256": (
                            "4d73217133be0ff84f733ba65bebf09f54bcdfb018101ed45"
                            "f1c5dbcc780431e"
                        ),
                    },
                    {
                        "label": "freeze_spec",
                        "path": "/spec",
                        "sha256": "s",
                    },
                ],
            )
            observed[decision] = manifest["selection_payload_sha256"]

        self.assertEqual(
            observed,
            {
                "MAIN_180": (
                    "bbac315ec85049d83a27d7ae026c37536f773b7e369f187c554f7cbe4f9a5b0b"
                ),
                "MAIN_225": (
                    "e9d24cde5fa97acc8e93fcaea5e42888d42e446c4f8500688e242552515bafad"
                ),
            },
        )

    def test_v3_is_a_mechanical_amendment_of_immutable_v2(self):
        spec = _read_json(
            Path("experiments/e1c/configs/main_freeze_spec_v3.json")
        )
        _validate_spec(spec)
        self.assertEqual(
            spec["mechanical_amendment"]["revision"],
            (
                "promotion invariant excludes collector-generated execution "
                "metadata"
            ),
        )
        self.assertFalse(
            spec["mechanical_amendment"]["scientific_contract_changed"]
        )
        changed = deepcopy(spec)
        changed["selection_algorithm"]["minimum_tasks_per_repository"] = 6
        with self.assertRaisesRegex(
            MainFreezeError, "scientific contract differs"
        ):
            _validate_spec(changed)

    def test_v4_maps_only_b1_to_identity_only_retry2(self):
        spec = _read_json(
            Path("experiments/e1c/configs/main_freeze_spec_v4.json")
        )
        _validate_spec(spec)
        self.assertEqual(
            spec["inputs"]["pilot_configs"][1],
            "experiments/e1c/configs/pilot_b1_single_4090_v3_retry2.json",
        )

    def test_v5_is_bound_to_failed_s00_before_workload(self):
        spec = _spec()
        _validate_spec(spec)
        self.assertEqual(
            spec["phase"], "after_main_s00_failed_before_workload"
        )
        self.assertEqual(
            spec["collection_identity_override"],
            {
                "shard_index": 0,
                "base_config_path": (
                    "experiments/e1c/configs/main_20260729_v4/"
                    "main180_s00_single_4090_v3.json"
                ),
                "base_config_sha256": (
                    "cd13f46543dfcce962c04370cc5f4943364ef28ef6b66debb2ed8e4740050def"
                ),
                "replacement_filename": (
                    "main180_s00_single_4090_v3_retry1.json"
                ),
                "replacement_run_id": (
                    "e1c_20260728_main180_s00_qwen3_8b_single_4090_v3_retry1"
                ),
                "replacement_source_id": (
                    "e1c_swebench_main180_s00_qwen3_8b_single_4090_v3_retry1"
                ),
            },
        )

    def test_v5_rejects_retry_shard_change(self):
        spec = _spec()
        spec["collection_identity_override"]["shard_index"] = 1
        with self.assertRaisesRegex(MainFreezeError, "override changed"):
            _validate_spec(spec)

    def test_v5_rejects_failed_s00_evidence_change(self):
        spec = _spec()
        spec["main_s00_failed_evidence"]["status_sha256"] = "0" * 64
        with self.assertRaisesRegex(MainFreezeError, "declaration changed"):
            _validate_spec(spec)

    def test_v5_failed_s00_has_no_server_or_workload_files(self):
        raw = Path(
            "data/e1/swebench_real/runs/"
            "e1c_20260728_main180_s00_qwen3_8b_single_4090_v3"
        )
        for relative in ("server", "canonical", "trajectories"):
            self.assertFalse(_contains_files(raw / relative))
        self.assertFalse((raw / "logs/server.log").exists())
        self.assertFalse((raw / "logs/workload.log").exists())

    def test_v5_real_configs_match_v4_mechanical_whitelist(self):
        spec = _spec()
        source_paths = _resolve_source_paths(spec)
        records = _read_metadata(source_paths["metadata"])
        projection = _verify_metadata_projection(records, spec)
        configs_by_label = {
            label: _read_json(path)
            for label, path in source_paths.items()
            if label != "metadata"
        }
        excluded, sources = _development_exclusions(configs_by_label, spec)
        manifest, configs = build_main_artifacts(
            spec=spec,
            promotion=_promotion("MAIN_180"),
            records=records,
            excluded=excluded,
            exclusion_sources=sources,
            metadata_projection=projection,
            output_dir=Path("/tmp/e1c-main-v5-preview"),
            input_provenance=[
                {
                    "label": "promotion",
                    "path": "/promotion",
                    "sha256": (
                        "4d73217133be0ff84f733ba65bebf09f54bcdfb018101ed45"
                        "f1c5dbcc780431e"
                    ),
                },
                {
                    "label": "freeze_spec",
                    "path": "/spec",
                    "sha256": "0" * 64,
                },
            ],
        )
        base_root = Path("experiments/e1c/configs/main_20260729_v4")
        base_manifest = _read_json(base_root / "selection_manifest.json")
        self.assertEqual(
            manifest["selection_payload"], base_manifest["selection_payload"]
        )
        self.assertEqual(
            manifest["selection_payload_sha256"],
            base_manifest["selection_payload_sha256"],
        )
        candidates = {
            config["selection"]["acquisition_shard_index"]: (filename, config)
            for filename, config in configs
        }
        for index, entry in enumerate(base_manifest["outputs"]):
            base = _read_json(base_root / entry["path"])
            filename, candidate = candidates[index]
            differences = _nested_difference_paths(base, candidate)
            expected = {
                "selection.freeze_spec_sha256",
                "selection.selection_manifest",
            }
            if index == 0:
                expected.update({"run_id", "source_id"})
                self.assertEqual(
                    filename, "main180_s00_single_4090_v3_retry1.json"
                )
            else:
                self.assertEqual(filename, entry["path"])
                self.assertEqual(candidate["run_id"], base["run_id"])
                self.assertEqual(candidate["source_id"], base["source_id"])
            self.assertEqual(differences, expected)
        self.assertEqual(
            spec["expected_selection_payload_sha256"],
            {
                "MAIN_180": (
                    "bbac315ec85049d83a27d7ae026c37536f773b7e369f187c554f7cbe4f9a5b0b"
                ),
                "MAIN_225": (
                    "e9d24cde5fa97acc8e93fcaea5e42888d42e446c4f8500688e242552515bafad"
                ),
            },
        )

    def test_v4_rejects_retry_config_scientific_drift(self):
        original = _read_json(
            Path("experiments/e1c/configs/pilot_b1_single_4090_v3.json")
        )
        retry = _read_json(
            Path(
                "experiments/e1c/configs/"
                "pilot_b1_single_4090_v3_retry2.json"
            )
        )
        _verify_v4_retry_config_pair(original, retry)
        retry["server"]["max_model_len"] = 8192
        with self.assertRaisesRegex(MainFreezeError, "beyond run identity"):
            _verify_v4_retry_config_pair(original, retry)

    def test_v4_rejects_retry1_as_replacement(self):
        spec = _read_json(
            Path("experiments/e1c/configs/main_freeze_spec_v4.json")
        )
        spec["inputs"]["pilot_configs"][1] = (
            "experiments/e1c/configs/pilot_b1_single_4090_v3_retry1.json"
        )
        with self.assertRaisesRegex(MainFreezeError, "scientific contract"):
            _validate_spec(spec)

    def test_v4_rejects_changed_failed_attempt_evidence(self):
        spec = _read_json(
            Path("experiments/e1c/configs/main_freeze_spec_v4.json")
        )
        spec["failed_attempt_evidence"][0]["status_sha256"] = "0" * 64
        with self.assertRaisesRegex(MainFreezeError, "declaration changed"):
            _validate_spec(spec)

    def test_workload_artifact_probe_detects_nested_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "canonical"
            root.mkdir()
            self.assertFalse(_contains_files(root))
            nested = root / "events.jsonl"
            nested.write_text("{}\n", encoding="utf-8")
            self.assertTrue(_contains_files(root))

    def test_historical_v2_freeze_files_remain_byte_stable(self):
        expected = {
            "main_freeze_spec_v2.json": (
                "bc3bee2ccc0e4418122ebb2dca93a0b49d008112eb721e58e1ccf5d6eef2d0af"
            ),
            "main_freeze_preregistration_v2.json": (
                "1e7ba82e880717d6a3a532a1a97736d2a6a5eac3e114fc24bdd7e8015047bf54"
            ),
            "main_freeze_preregistration_v2.sha256": (
                "9a5132f885b4d4c053403357164326f41d96535203fc91cc775ca2d6e2611a5a"
            ),
        }
        config_dir = Path("experiments/e1c/configs")
        self.assertEqual(
            {name: _sha256(config_dir / name) for name in expected},
            expected,
        )

    def test_historical_v3_freeze_files_remain_byte_stable(self):
        expected = {
            "main_freeze_spec_v3.json": (
                "a9d8e46e8cf005d359273a3487a76549c9e9777482eadb08a60c075820576f20"
            ),
            "main_freeze_preregistration_v3.json": (
                "e619c4ff63be3e5c312ad45f9c9dbef3e3ba033dbe3c485e7d1a9bb46d1717bc"
            ),
            "main_freeze_preregistration_v3.sha256": (
                "143a7ea37f01a32e7dbc45f9479f134fe28cbe1dfb250e3a6180ee0d18cc44a9"
            ),
        }
        config_dir = Path("experiments/e1c/configs")
        self.assertEqual(
            {name: _sha256(config_dir / name) for name in expected},
            expected,
        )
        preregistration = _read_json(
            config_dir / "main_freeze_preregistration_v3.json"
        )
        generator = next(
            item
            for item in preregistration["frozen_files"]
            if item["role"] == "generator_module"
        )
        self.assertEqual(
            generator["sha256"],
            "cead22abdc245fe471679df78f2bf65c5d4ab5c6534657b2129777296f5224fa",
        )

    def test_historical_v4_freeze_chain_remains_byte_stable(self):
        expected = {
            "main_freeze_spec_v4.json": (
                "306c3aa3c5d9cffc42265c14adc6df6edbb43a5a73e94e2a73eb8cffaf7850f7"
            ),
            "main_freeze_preregistration_v4.json": (
                "c5ecc062bb5503a99c0265a88b2fbe1374aa98eee450473eae6d0bc44a5cceb6"
            ),
            "main_freeze_preregistration_v4.sha256": (
                "5adf6a4d56028b7bf3a5401a1b7e106a6806197623960d604de90aa2e2d4d806"
            ),
        }
        config_dir = Path("experiments/e1c/configs")
        self.assertEqual(
            {name: _sha256(config_dir / name) for name in expected},
            expected,
        )
        main_root = config_dir / "main_20260729_v4"
        manifest = _read_json(main_root / "selection_manifest.json")
        self.assertEqual(
            _sha256(main_root / "selection_manifest.json"),
            "216016e1f2e85fa6a0ce21708b09ccf6ad236304282bbcfb8c6eb04633a298f4",
        )
        self.assertEqual(
            _sha256(main_root / "selection_manifest.sha256"),
            "5acd9515c06b8ca52b2f7c764f8cb583ff5a4af2ee62144aaf0993278163987a",
        )
        for entry in manifest["outputs"]:
            self.assertEqual(_sha256(main_root / entry["path"]), entry["sha256"])

    def test_development_task_swap_is_rejected_by_immutable_evidence(self):
        spec = _spec()
        source_paths = _resolve_source_paths(spec)
        configs = {
            label: _read_json(path)
            for label, path in source_paths.items()
            if label != "metadata"
        }
        development = _verify_development_evidence(spec, configs)
        evidence = {
            item["config_label"]: item["instance_ids"] for item in development
        }
        for index in range(3):
            label = f"pilot_config_{index}"
            evidence[label] = configs[label]["selection"]["instance_ids"]
        changed = deepcopy(configs)
        changed["canary_config"]["selection"]["instance_ids"][0] = (
            "django__django-11728"
        )
        with self.assertRaisesRegex(
            MainFreezeError, "immutable development evidence"
        ):
            _development_exclusions(changed, spec, evidence)

    def test_v4_preregistration_rejects_replaced_role_path(self):
        value = _read_json(DEFAULT_PREREGISTRATION_PATH)
        changed = deepcopy(value)
        promotion_path = Path("src/ml_ttl/e1c_promotion.py").resolve()
        module = next(
            item
            for item in changed["frozen_files"]
            if item["role"] == "generator_module"
        )
        module["path"] = str(promotion_path)
        module["sha256"] = _sha256(promotion_path)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preregistration.json"
            _write_json(path, changed)
            path.with_suffix(".sha256").write_text(
                f"{_sha256(path)}  {path.name}\n", encoding="ascii"
            )
            with self.assertRaisesRegex(MainFreezeError, "role path mismatch"):
                _verify_preregistration(path, DEFAULT_SPEC_PATH)

    def test_v4_preregistration_rejects_dependency_hash_change(self):
        value = _read_json(DEFAULT_PREREGISTRATION_PATH)
        changed = deepcopy(value)
        dependency = next(
            item
            for item in changed["frozen_files"]
            if item["role"] == "promotion_module"
        )
        dependency["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preregistration.json"
            _write_json(path, changed)
            path.with_suffix(".sha256").write_text(
                f"{_sha256(path)}  {path.name}\n", encoding="ascii"
            )
            with self.assertRaisesRegex(
                MainFreezeError, "preregistered file hash mismatch"
            ):
                _verify_preregistration(path, DEFAULT_SPEC_PATH)

    def test_spec_copy_with_changed_branch_is_rejected(self):
        spec = deepcopy(_spec())
        spec["decision_task_counts"]["MAIN_180"] = 181
        with self.assertRaisesRegex(MainFreezeError, "180 and 225"):
            build_main_artifacts(
                spec=spec,
                promotion=_promotion("MAIN_180"),
                records=(),
                excluded=frozenset(),
                exclusion_sources={},
                metadata_projection={},
                output_dir=Path("/tmp/invalid"),
                input_provenance=[],
            )

    def test_create_and_verify_with_immutable_v5_promotion(self):
        promotion_path = Path(
            "results/e1c/"
            "e1c_20260728_pilot_promotion_qwen3_8b_single_4090_v3.json"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "main-freeze"

            created = create_main_freeze(promotion_path, output)
            verified = verify_main_freeze(output)

            self.assertEqual(created, verified)
            self.assertEqual(len(created["outputs"]), 18)
            self.assertTrue((output / "selection_manifest.sha256").is_file())
            with self.assertRaises(FileExistsError):
                create_main_freeze(promotion_path, output)


class E1cMainCollectorBindingTest(unittest.TestCase):
    def test_valid_frozen_config_exposes_planned_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = _create_frozen_main_fixture(Path(directory))
            config_path = output / manifest["outputs"][0]["path"]
            config = _read_json(config_path)

            binding = _verify_main_freeze_binding(config, config_path)

            self.assertTrue(binding["verified"])
            self.assertEqual(len(binding["planned_tasks"]), 10)
            self.assertEqual(
                config["selection"]["instance_ids"],
                [item["instance_id"] for item in binding["planned_tasks"]],
            )

    def test_stale_payload_hash_is_rejected_after_rehashing_config(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = _create_frozen_main_fixture(Path(directory))
            config_path = output / manifest["outputs"][0]["path"]
            config = _read_json(config_path)
            config["selection"]["selection_payload_sha256"] = "0" * 64
            _write_json(config_path, config)
            manifest["outputs"][0]["sha256"] = _sha256(config_path)
            _rewrite_freeze_manifest(output, manifest)

            with self.assertRaisesRegex(
                CollectionError, "main freeze verification failed"
            ):
                _verify_main_freeze_binding(config, config_path)

    def test_task_swap_is_rejected_after_rehashing_config(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = _create_frozen_main_fixture(Path(directory))
            config_path = output / manifest["outputs"][0]["path"]
            config = _read_json(config_path)
            config["selection"]["instance_ids"][0] = "django__django-11728"
            config["selection"]["tasks"][0]["instance_id"] = (
                "django__django-11728"
            )
            _write_json(config_path, config)
            manifest["outputs"][0]["sha256"] = _sha256(config_path)
            _rewrite_freeze_manifest(output, manifest)

            with self.assertRaisesRegex(
                CollectionError, "main freeze verification failed"
            ):
                _verify_main_freeze_binding(config, config_path)

    def test_sidecar_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = _create_frozen_main_fixture(Path(directory))
            config_path = output / manifest["outputs"][0]["path"]
            config = _read_json(config_path)
            (output / "selection_manifest.sha256").write_text(
                f"{'0' * 64}  selection_manifest.json\n", encoding="ascii"
            )

            with self.assertRaisesRegex(CollectionError, "sidecar hash mismatch"):
                _verify_main_freeze_binding(config, config_path)

    def test_dependency_tamper_is_rejected_with_fresh_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = _create_frozen_main_fixture(Path(directory))
            config_path = output / manifest["outputs"][0]["path"]
            config = _read_json(config_path)
            dependency = next(
                item
                for item in manifest["input_artifacts"]
                if item["label"] == "preregistered_trace_module"
            )
            dependency["sha256"] = "0" * 64
            _rewrite_freeze_manifest(output, manifest)

            with self.assertRaisesRegex(
                CollectionError, "main freeze verification failed"
            ):
                _verify_main_freeze_binding(config, config_path)


if __name__ == "__main__":
    unittest.main()
