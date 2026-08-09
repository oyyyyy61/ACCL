import builtins
import copy
import json
import os
from pathlib import Path

import pytest

import offload.benchmarks.measurement.control_abba as control_abba
from offload.benchmarks.dag_policy.config import NATIVE_CPU_DRAM_PHASE
from offload.benchmarks.dag_policy.workloads import load_agency_record
from offload.benchmarks.measurement.control_abba import (
    CONTROL_LABELS,
    DEFAULT_REQUIRED_ACTIONS,
    JOURNAL_SCHEMA,
    PROTOCOL_SCHEMA,
    RAW_SAMPLE_INDEX_SPACE,
    REPORT_SCHEMA,
    ROW_OUTPUT_PLACEHOLDER,
    ROW_SCHEMA,
    RUN_ID_PLACEHOLDER,
    SAMPLE_SELECTION_SCHEMA,
    DagPolicyControlBackend,
    build_control_schedule,
    build_protocol,
    build_sample_selection_snapshot,
    execute_protocol,
    freeze_protocol,
    preflight_frozen_samples,
    sample_identity_for_row,
    validate_protocol,
    workflow_id_for_row,
)


def _provenance() -> dict:
    record_names = (
        "runner_module",
        "offload_python_source",
        "vllm_runtime_source",
        "environment",
        "model",
        "tokenizer",
        "dataset",
    )
    return {
        "schema_version": "m1_control_provenance_v1",
        "records": {
            name: {
                "locator": f"fixture:{name}",
                "method": "fixture_v1",
                "status": "content_frozen"
                if name != "environment"
                else "identity_frozen",
                "sha256": f"sha256:{name}",
            }
            for name in record_names
        },
        "core_unfrozen_items": [],
        "core_payloads_frozen": True,
        "environment_limitations": [],
    }


def _protocol(tmp_path: Path, *, sample_indices=None) -> dict:
    protocol_path = tmp_path / "protocol.json"
    selected_indices = list(range(5) if sample_indices is None else sample_indices)
    dataset_path = tmp_path / "fixture.jsonl"
    dataset_path.write_text(
        "".join(
            json.dumps(
                {
                    "category": f"category-{index}",
                    "scenario_id": 1,
                    "source_path": f"fixture/{index}.json",
                    "subtask_count": 5,
                    "version": "v2",
                }
            )
            + "\n"
            for index in range(max(selected_indices) + 1)
        ),
        encoding="utf-8",
    )
    schedule = build_control_schedule(
        sample_indices=selected_indices,
        randomization_seed=2026072302,
    )
    sample_selection = build_sample_selection_snapshot(
        dataset=dataset_path,
        sample_indices=selected_indices,
    )
    return build_protocol(
        schedule=schedule,
        dag_policy_argv_template=[
            "--model",
            "fixture-model",
            "--dataset",
            str(dataset_path),
            "--output",
            ROW_OUTPUT_PLACEHOLDER,
            "--vllm-api-profile",
            "current",
            "--min-subtasks",
            "5",
            "--kv-offloading-size",
            "1.0",
            "--lifecycle-accounting",
            "--lifecycle-run-id",
            RUN_ID_PLACEHOLDER,
        ],
        results_dir=tmp_path / "results",
        provenance=_provenance(),
        sample_selection=sample_selection,
        protocol_path=protocol_path,
    )


def _block(byte_count: int) -> list[dict]:
    return [
        {
            "block_id": "cpu:0",
            "identity_kind": "physical_slot",
            "allocation_generation": 1,
            "byte_count": byte_count,
        }
    ]


def _event(
    row: dict,
    *,
    event_id: str,
    action: str,
    status: str,
    timestamp_ns: int,
    blocks: list[dict],
    source_tier: str,
    target_tier: str,
    parent_event_id: str | None = None,
    **metadata,
) -> dict:
    byte_count = sum(block["byte_count"] for block in blocks)
    return {
        "schema_version": "kv_lifecycle_event_v2",
        "event_id": event_id,
        "parent_event_id": parent_event_id,
        "run_id": row["run_id"],
        "phase": NATIVE_CPU_DRAM_PHASE,
        "source": "control-test",
        "workflow_id": workflow_id_for_row(row),
        "request_id": "request-1",
        "operation_id": f"operation:{event_id.split(':')[0]}",
        "action": action,
        "status": status,
        "reason": "unit-test",
        "timestamp_ns": timestamp_ns,
        "source_tier": source_tier,
        "target_tier": target_tier,
        "blocks": blocks,
        "block_count": len(blocks),
        "byte_count": byte_count,
        "observed_byte_count": None if status == "scheduled" else byte_count,
        **metadata,
    }


def _closed_trace(row: dict) -> list[dict]:
    capacity = _block(16)
    reference = _block(0)
    payload = _block(8)
    return [
        _event(
            row,
            event_id="allocate",
            action="allocate",
            status="completed",
            timestamp_ns=1,
            blocks=capacity,
            source_tier="free",
            target_tier="cpu",
        ),
        _event(
            row,
            event_id="map",
            action="map",
            status="completed",
            timestamp_ns=2,
            blocks=reference,
            source_tier="cpu",
            target_tier="cpu",
            parent_event_id="allocate",
            mapping_id="mapping-1",
            content_handle="content-1",
        ),
        _event(
            row,
            event_id="bind",
            action="bind",
            status="completed",
            timestamp_ns=3,
            blocks=reference,
            source_tier="cpu",
            target_tier="cpu",
            parent_event_id="allocate",
            binding_id="binding-1",
            binding_kind="request",
        ),
        _event(
            row,
            event_id="save:scheduled",
            action="save",
            status="scheduled",
            timestamp_ns=4,
            blocks=payload,
            source_tier="gpu",
            target_tier="cpu",
        ),
        _event(
            row,
            event_id="save:completed",
            action="save",
            status="completed",
            timestamp_ns=5,
            blocks=payload,
            source_tier="gpu",
            target_tier="cpu",
            parent_event_id="save:scheduled",
        ),
        _event(
            row,
            event_id="load:scheduled",
            action="load",
            status="scheduled",
            timestamp_ns=6,
            blocks=payload,
            source_tier="cpu",
            target_tier="gpu",
        ),
        _event(
            row,
            event_id="load:completed",
            action="load",
            status="completed",
            timestamp_ns=7,
            blocks=payload,
            source_tier="cpu",
            target_tier="gpu",
            parent_event_id="load:scheduled",
        ),
        _event(
            row,
            event_id="release",
            action="release",
            status="completed",
            timestamp_ns=8,
            blocks=reference,
            source_tier="cpu",
            target_tier="free",
            parent_event_id="bind",
            binding_id="binding-1",
            binding_kind="request",
        ),
        _event(
            row,
            event_id="unmap",
            action="unmap",
            status="completed",
            timestamp_ns=9,
            blocks=reference,
            source_tier="cpu",
            target_tier="cpu",
            parent_event_id="map",
            mapping_id="mapping-1",
            content_handle="content-1",
        ),
        _event(
            row,
            event_id="evict",
            action="evict",
            status="completed",
            timestamp_ns=10,
            blocks=capacity,
            source_tier="cpu",
            target_tier="free",
            parent_event_id="allocate",
        ),
    ]


class _FakeBackend:
    def __init__(
        self,
        owner,
        protocol,
        *,
        wrong_run_id: bool = False,
        control_b_multiplier: float = 1.0,
    ):
        self.owner = owner
        self.protocol = protocol
        self.wrong_run_id = wrong_run_id
        self.control_b_multiplier = control_b_multiplier
        self.runtime_metadata = {"backend": "fake"}

    def __enter__(self):
        self.owner.loads += 1
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.owner.exits += 1

    def run(self, row, *, row_output):
        self.owner.run_ids.append(row["run_id"])
        trace_dir = row_output.parent / "native_offload_traces"
        trace_dir.mkdir(parents=True)
        trace_path = trace_dir / "control.jsonl"
        trace_rows = _closed_trace(dict(row))
        if self.wrong_run_id:
            trace_rows[0]["run_id"] = "wrong-run-id"
        with trace_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps({"schema_version": "diagnostic_v1"}) + "\n")
            for event in trace_rows:
                handle.write(json.dumps(event) + "\n")
        metric = 100.0 + int(row["workload_seed"])
        if row["phase"] == "control_b":
            metric *= self.control_b_multiplier
        return {
            "name": NATIVE_CPU_DRAM_PHASE,
            "summary": {"workflow_wall_ms": metric},
            "requests": [],
            "native_trace_file": str(trace_path),
            "verified_sample": sample_identity_for_row(self.protocol, row),
        }


class _FakeFactory:
    def __init__(
        self,
        *,
        wrong_run_id: bool = False,
        control_b_multiplier: float = 1.0,
    ):
        self.loads = 0
        self.exits = 0
        self.run_ids = []
        self.wrong_run_id = wrong_run_id
        self.control_b_multiplier = control_b_multiplier

    def __call__(self, protocol, first_row):
        assert first_row in protocol["schedule"]["rows"]
        return _FakeBackend(
            self,
            protocol,
            wrong_run_id=self.wrong_run_id,
            control_b_multiplier=self.control_b_multiplier,
        )


def test_control_schedule_is_abba_with_five_independent_samples(tmp_path):
    protocol = _protocol(tmp_path)

    assert validate_protocol(protocol) == []
    assert protocol["schema_version"] == PROTOCOL_SCHEMA
    assert protocol["schema_version"].endswith("_v2")
    assert protocol["sample_selection"]["schema_version"] == SAMPLE_SELECTION_SCHEMA
    assert protocol["execution_contract"]["sample_index_space"] == (
        RAW_SAMPLE_INDEX_SPACE
    )
    assert ROW_SCHEMA.endswith("_v2")
    assert REPORT_SCHEMA.endswith("_v2")
    assert JOURNAL_SCHEMA.endswith("_v2")
    assert protocol["schedule"]["phases"] == list(CONTROL_LABELS)
    assert len(protocol["schedule"]["rows"]) == 20
    assert protocol["measurement_contract"]["required_actions"] == list(
        DEFAULT_REQUIRED_ACTIONS
    )
    for offset in range(0, 20, 4):
        order = [
            row["phase"] for row in protocol["schedule"]["rows"][offset : offset + 4]
        ]
        assert order in [
            ["control_a", "control_b", "control_b", "control_a"],
            ["control_b", "control_a", "control_a", "control_b"],
        ]


def test_protocol_rejects_phase_binding_drift(tmp_path):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    tampered["execution_contract"]["phase_bindings"]["control_b"]["reset_each_node"] = (
        False
    )

    errors = validate_protocol(tampered)

    assert "control labels must use the frozen CPU-DRAM phase config" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


def test_protocol_rejects_execution_index_space_drift(tmp_path):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    tampered["execution_contract"]["sample_index_space"] = "filtered_position"

    errors = validate_protocol(tampered)

    assert "execution sample index_space drifted" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


def test_protocol_rejects_min_subtasks_drift_before_execution(tmp_path):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    argv = tampered["execution_contract"]["dag_policy_argv_template"]
    argv[argv.index("--min-subtasks") + 1] = "6"

    errors = validate_protocol(tampered)

    assert "measurement control requires --min-subtasks 5" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


@pytest.mark.parametrize("mutation", ["missing", "duplicate"])
def test_protocol_requires_exactly_one_min_subtasks_option(tmp_path, mutation):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    argv = tampered["execution_contract"]["dag_policy_argv_template"]
    if mutation == "missing":
        position = argv.index("--min-subtasks")
        del argv[position : position + 2]
    else:
        argv.extend(("--min-subtasks", "5"))

    errors = validate_protocol(tampered)

    assert "argv template requires exactly one --min-subtasks" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


def test_protocol_rejects_legacy_v1_schema_names(tmp_path):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    tampered["schema_version"] = "m1_measurement_control_abba_protocol_v1"
    tampered["sample_selection"]["schema_version"] = "m1_control_sample_selection_v1"

    errors = validate_protocol(tampered)

    assert "unsupported schema_version" in errors
    assert "unsupported sample selection schema_version" in errors
    assert "sample selection snapshot hash mismatch" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


@pytest.mark.parametrize("remove", [False, True])
def test_protocol_rejects_missing_or_drifted_raw_index_space(tmp_path, remove):
    protocol = _protocol(tmp_path)
    tampered = copy.deepcopy(protocol)
    if remove:
        tampered["sample_selection"].pop("index_space")
    else:
        tampered["sample_selection"]["index_space"] = (
            "eligible_records_after_min_subtasks_filter"
        )

    errors = validate_protocol(tampered)

    assert "sample selection index_space drifted" in errors
    assert "sample selection snapshot hash mismatch" in errors
    assert "configuration_sha256 mismatch" in errors
    assert "protocol_sha256 mismatch" in errors


def test_raw_preflight_uses_physical_lines_when_filtered_indices_diverge(tmp_path):
    dataset_path = tmp_path / "filter-holes.jsonl"
    records = [
        {
            "category": f"category-{raw_index}",
            "scenario_id": f"raw-{raw_index}",
            "source_path": f"fixture/{raw_index}.json",
            "subtask_count": 1 if raw_index in {1, 3, 6} else 5,
            "subtask1": f"task-{raw_index}",
            "version": "v2",
        }
        for raw_index in range(8)
    ]
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    raw_indices = [0, 2, 4, 5, 7]
    snapshot = build_sample_selection_snapshot(
        dataset=dataset_path,
        sample_indices=raw_indices,
    )

    filtered_position_two = load_agency_record(dataset_path, 2, min_subtasks=5)
    verified = preflight_frozen_samples(
        {
            "sample_selection": snapshot,
            "schedule": {"workload_seeds": raw_indices},
        }
    )

    assert filtered_position_two["scenario_id"] == "raw-4"
    assert verified[2]["record"]["scenario_id"] == "raw-2"
    assert [verified[index]["record"]["scenario_id"] for index in raw_indices] == [
        f"raw-{index}" for index in raw_indices
    ]
    assert all(
        item["identity"]["index_space"] == RAW_SAMPLE_INDEX_SPACE
        for item in verified.values()
    )


def test_raw_preflight_rejects_record_hash_drift(tmp_path):
    protocol = _protocol(tmp_path)
    dataset_path = Path(protocol["sample_selection"]["dataset"])
    records = [json.loads(line) for line in dataset_path.read_text().splitlines()]
    records[2]["unfrozen_payload"] = "changed-after-freeze"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"raw index 2 record_sha256 drift"):
        preflight_frozen_samples(protocol)


def test_raw_preflight_rejects_metadata_drift(tmp_path):
    protocol = _protocol(tmp_path)
    dataset_path = Path(protocol["sample_selection"]["dataset"])
    records = [json.loads(line) for line in dataset_path.read_text().splitlines()]
    records[3]["category"] = "changed-after-freeze"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"raw index 3 metadata drift: category"):
        preflight_frozen_samples(protocol)


def test_raw_preflight_rejects_missing_physical_line(tmp_path):
    protocol = _protocol(tmp_path)
    dataset_path = Path(protocol["sample_selection"]["dataset"])
    lines = dataset_path.read_text(encoding="utf-8").splitlines()
    dataset_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(
        ValueError,
        match=r"dataset is missing frozen raw sample indices: \[4\]",
    ):
        preflight_frozen_samples(protocol)


def test_backend_preflight_failure_precedes_parser_and_runtime_imports(
    tmp_path, monkeypatch
):
    protocol = _protocol(tmp_path)
    expected_indices = protocol["schedule"]["workload_seeds"]
    order = []
    imported_runtime_modules = []
    original_import = builtins.__import__

    def fail_preflight(observed_protocol):
        assert observed_protocol["schedule"]["workload_seeds"] == expected_indices
        order.append(("preflight", tuple(expected_indices)))
        raise ValueError("preflight sentinel")

    def fail_parse(_argv):
        order.append(("parse", ()))
        raise AssertionError("argument parsing ran before preflight completed")

    def track_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {
            "offload.benchmarks.dag_policy.config",
            "offload.benchmarks.dag_policy.runtime_utils",
            "offload.integrations.token_mapping",
        }:
            imported_runtime_modules.append(name)
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(control_abba, "preflight_frozen_samples", fail_preflight)
    monkeypatch.setattr(control_abba, "_parse_dag_args", fail_parse)
    monkeypatch.setattr(builtins, "__import__", track_import)
    backend = DagPolicyControlBackend(protocol, protocol["schedule"]["rows"][0])

    with pytest.raises(ValueError, match="preflight sentinel"):
        backend.__enter__()

    assert order == [("preflight", tuple(expected_indices))]
    assert imported_runtime_modules == []
    assert backend.llm is None


def test_current_twelve_raw_indices_are_balanced_and_all_preflighted():
    repository_root = Path(__file__).resolve().parents[2]
    data_root = Path(
        os.environ.get("ACCL_DATA_ROOT", repository_root / "datasets")
    ).expanduser()
    dataset_path = data_root / "agencybench_v2.jsonl"
    if not dataset_path.is_file():
        pytest.skip(f"current AgencyBench dataset is unavailable: {dataset_path}")
    raw_indices = [0, 1, 3, 6, 12, 13, 15, 16, 25, 26, 27, 28]
    snapshot = build_sample_selection_snapshot(
        dataset=dataset_path,
        sample_indices=raw_indices,
    )
    verified = preflight_frozen_samples(
        {
            "sample_selection": snapshot,
            "schedule": {"workload_seeds": raw_indices},
        }
    )

    assert snapshot["index_space"] == RAW_SAMPLE_INDEX_SPACE
    assert snapshot["category_counts"] == {
        "Backend": 2,
        "Code": 2,
        "Frontend": 2,
        "Game": 2,
        "MCP": 2,
        "Research": 2,
    }
    assert snapshot["category_balanced"] is True
    assert list(verified) == raw_indices
    assert [verified[index]["identity"]["record_sha256"] for index in raw_indices] == [
        sample["record_sha256"] for sample in snapshot["samples"]
    ]


def test_execute_runs_one_backend_in_frozen_order_and_audits_every_trace(tmp_path):
    protocol = _protocol(tmp_path)
    factory = _FakeFactory()

    report = execute_protocol(
        protocol,
        backend_factory=factory,
        verify_frozen_provenance=False,
        actual_argv=protocol["frozen_run_argv"],
    )

    expected_order = [row["run_id"] for row in protocol["schedule"]["rows"]]
    assert factory.loads == 1
    assert factory.exits == 1
    assert factory.run_ids == expected_order
    assert report["actual_start_order"] == expected_order
    assert report["gates"]["passed"] is True
    assert report["gates"]["all_sample_identities_verified"] is True
    assert report["statistics"]["precision_gate_passed"] is True
    assert report["statistics"]["paired_equivalence_gate_passed"] is True
    assert report["statistics"]["paired_label_effect"]["independent_clusters"] == 5
    assert len(report["rows"]) == 20
    assert all(row["audit_gates"]["passed"] for row in report["rows"])
    assert all(
        row["underlying_phase"] == NATIVE_CPU_DRAM_PHASE for row in report["rows"]
    )
    assert all(Path(row["row_artifact"]).is_file() for row in report["rows"])
    assert all(Path(row["phase_output_file"]).is_file() for row in report["rows"])
    for index, row_summary in enumerate(report["rows"]):
        expected_sample = sample_identity_for_row(
            protocol,
            protocol["schedule"]["rows"][index],
        )
        row_artifact = json.loads(
            Path(row_summary["row_artifact"]).read_text(encoding="utf-8")
        )
        phase_output = json.loads(
            Path(row_summary["phase_output_file"]).read_text(encoding="utf-8")
        )
        assert row_summary["verified_sample"] == expected_sample
        assert row_artifact["verified_sample"] == expected_sample
        assert row_artifact["phase_result"]["verified_sample"] == expected_sample
        assert phase_output["verified_sample"] == expected_sample

    journal_path = Path(protocol["paths"]["results_dir"]) / "execution_journal.jsonl"
    journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
    for row_index, (started, completed) in enumerate(zip(journal[::2], journal[1::2])):
        expected_sample = sample_identity_for_row(
            protocol,
            protocol["schedule"]["rows"][row_index],
        )
        assert started["sample_index_space"] == RAW_SAMPLE_INDEX_SPACE
        assert started["sample_index"] == expected_sample["sample_index"]
        assert started["sample_record_sha256"] == expected_sample["record_sha256"]
        assert started["sample_identity_sha256"] == expected_sample["identity_sha256"]
        assert completed["sample_record_sha256"] == expected_sample["record_sha256"]
        assert completed["sample_identity_sha256"] == expected_sample["identity_sha256"]

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        execute_protocol(
            protocol,
            backend_factory=_FakeFactory(),
            verify_frozen_provenance=False,
        )

    unused_factory = _FakeFactory()
    resumed = execute_protocol(
        protocol,
        resume=True,
        backend_factory=unused_factory,
        verify_frozen_provenance=False,
    )
    assert resumed == report
    assert unused_factory.loads == 0


def test_resume_continues_only_a_complete_prefix(tmp_path):
    protocol = _protocol(tmp_path)
    factory = _FakeFactory()

    partial = execute_protocol(
        protocol,
        max_rows=3,
        backend_factory=factory,
        verify_frozen_provenance=False,
    )
    assert partial["status"] == "partial"
    assert partial["completed_rows"] == 3

    report = execute_protocol(
        protocol,
        resume=True,
        backend_factory=factory,
        verify_frozen_provenance=False,
        actual_argv=[*protocol["frozen_run_argv"], "--resume"],
    )
    assert report["gates"]["passed"] is True
    assert factory.loads == 2
    assert factory.exits == 2
    assert factory.run_ids == [row["run_id"] for row in protocol["schedule"]["rows"]]


def test_paired_equivalence_gate_rejects_stable_systematic_label_bias(tmp_path):
    protocol = _protocol(tmp_path)

    report = execute_protocol(
        protocol,
        backend_factory=_FakeFactory(control_b_multiplier=2.0),
        verify_frozen_provenance=False,
        actual_argv=protocol["frozen_run_argv"],
    )

    repeatability = report["statistics"]["control_repeatability"]
    assert all(result["gate_passed"] for result in repeatability.values())
    assert report["statistics"]["paired_equivalence_gate_passed"] is False
    assert report["gates"]["paired_label_equivalence"] is False
    assert report["gates"]["passed"] is False


def test_resume_refuses_a_tampered_completed_row(tmp_path):
    protocol = _protocol(tmp_path)
    execute_protocol(
        protocol,
        max_rows=1,
        backend_factory=_FakeFactory(),
        verify_frozen_provenance=False,
    )
    row_path = Path(protocol["paths"]["results_dir"]) / "rows" / "0000.json"
    row_path.write_text(row_path.read_text() + " ", encoding="utf-8")

    with pytest.raises(RuntimeError, match="hash mismatch"):
        execute_protocol(
            protocol,
            resume=True,
            backend_factory=_FakeFactory(),
            verify_frozen_provenance=False,
        )


def test_completed_report_resume_refuses_journal_tampering(tmp_path):
    protocol = _protocol(tmp_path)
    execute_protocol(
        protocol,
        backend_factory=_FakeFactory(),
        verify_frozen_provenance=False,
        actual_argv=protocol["frozen_run_argv"],
    )
    journal_path = Path(protocol["paths"]["results_dir"]) / "execution_journal.jsonl"
    journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
    journal[0]["timestamp_utc"] = "tampered"
    journal_path.write_text(
        "".join(json.dumps(event) + "\n" for event in journal),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="execution journal hash mismatch"):
        execute_protocol(
            protocol,
            resume=True,
            backend_factory=_FakeFactory(),
            verify_frozen_provenance=False,
        )


@pytest.mark.parametrize("artifact_name", ["phase_output", "trace"])
def test_completed_report_resume_rechecks_external_artifact_hashes(
    tmp_path, artifact_name
):
    protocol = _protocol(tmp_path)
    report = execute_protocol(
        protocol,
        backend_factory=_FakeFactory(),
        verify_frozen_provenance=False,
        actual_argv=protocol["frozen_run_argv"],
    )
    first_row = report["rows"][0]
    artifact_path = Path(first_row[f"{artifact_name}_file"])
    artifact_path.write_text(
        artifact_path.read_text(encoding="utf-8") + " \n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match=rf"{artifact_name.replace('_', ' ')} hash"):
        execute_protocol(
            protocol,
            resume=True,
            backend_factory=_FakeFactory(),
            verify_frozen_provenance=False,
        )


def test_identity_failure_is_fail_stop_and_cannot_resume(tmp_path):
    protocol = _protocol(tmp_path)

    with pytest.raises(RuntimeError, match="failed M1 control gates"):
        execute_protocol(
            protocol,
            backend_factory=_FakeFactory(wrong_run_id=True),
            verify_frozen_provenance=False,
        )

    journal_path = Path(protocol["paths"]["results_dir"]) / "execution_journal.jsonl"
    journal = [json.loads(line) for line in journal_path.read_text().splitlines()]
    assert [event["event"] for event in journal] == ["started", "failed"]
    assert all(event["schema_version"] == JOURNAL_SCHEMA for event in journal)

    with pytest.raises(RuntimeError, match="start a new result set"):
        execute_protocol(
            protocol,
            resume=True,
            backend_factory=_FakeFactory(),
            verify_frozen_provenance=False,
        )


def test_freeze_protocol_refuses_overwrite(tmp_path):
    protocol = _protocol(tmp_path)
    path = Path(protocol["paths"]["protocol"])

    freeze_protocol(path, protocol)
    with pytest.raises(FileExistsError):
        freeze_protocol(path, protocol)
