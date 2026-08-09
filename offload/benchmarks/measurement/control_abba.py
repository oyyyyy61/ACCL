"""Executable M1 ABBA measurement control for strict CPU-DRAM offload.

The two schedule labels intentionally resolve to the same executable phase.
This protocol measures order drift, repeatability, and lifecycle-ledger closure;
it does not estimate a policy benefit.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from offload.benchmarks.dag_policy.config import NATIVE_CPU_DRAM_PHASE
from offload.benchmarks.measurement.accounting import (
    CANONICAL_EVENT_SCHEMA,
    TRANSFER_ACTIONS,
    audit_events,
    read_jsonl,
)
from offload.benchmarks.measurement.design import build_schedule, validate_schedule
from offload.benchmarks.measurement.stats import (
    control_repeatability,
    paired_effect,
)

MODULE_NAME = "offload.benchmarks.measurement.control_abba"
PROTOCOL_SCHEMA = "m1_measurement_control_abba_protocol_v2"
ROW_SCHEMA = "m1_measurement_control_abba_row_v2"
REPORT_SCHEMA = "m1_measurement_control_abba_report_v2"
JOURNAL_SCHEMA = "m1_measurement_control_abba_journal_v2"
SAMPLE_SELECTION_SCHEMA = "m1_control_sample_selection_v2"
CONTROL_LABELS = ("control_a", "control_b")
MIN_INDEPENDENT_SEEDS = 5
PAIRED_EQUIVALENCE_RATIO_BOUNDS = (0.95, 1.05)
DEFAULT_EXCLUDED_TREE_DIRECTORIES = (
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
)
DEFAULT_REQUIRED_ACTIONS = (
    "allocate",
    "bind",
    "evict",
    "load",
    "map",
    "release",
    "save",
    "unmap",
)
RUN_ID_PLACEHOLDER = "{SCHEDULE_RUN_ID}"
ROW_OUTPUT_PLACEHOLDER = "{ROW_OUTPUT}"
RAW_SAMPLE_INDEX_SPACE = "raw_jsonl_physical_line_zero_based"
SAMPLE_IDENTITY_FIELDS = (
    "sample_index",
    "category",
    "scenario_id",
    "source_path",
    "subtask_count",
    "version",
    "record_sha256",
)
DEFAULT_SAMPLE_SELECTION_RULE = (
    "predeclared balanced cross-category structural sample: an equal number of "
    "records with subtask_count=5 from each selected AgencyBench category; use "
    "only dataset index, category, scenario, source-path, subtask-count, and "
    "version metadata"
)

CONTROL_PHASE_CONFIG: dict[str, Any] = {
    "underlying_phase": NATIVE_CPU_DRAM_PHASE,
    "reset_each_node": True,
    "use_sidecar": False,
    "native_min_offload_tokens": 0,
    "native_max_offload_tokens": None,
    "background_prefetch": False,
    "metadata_mode": "none",
}


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_object(value: Any) -> str:
    return _sha256_bytes(_canonical_json_bytes(value))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON value must be an object")
    return value


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            allow_nan=False,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _absolute_path_without_symlink_resolution(value: str | Path) -> str:
    return os.path.abspath(os.path.expanduser(str(value)))


def _source_suffixes() -> tuple[str, ...]:
    return (".json", ".lock", ".py", ".pyi", ".toml")


def fingerprint_path(
    locator: str | Path,
    *,
    suffixes: Sequence[str] | None = None,
    content_hash: bool = True,
    excluded_directories: Sequence[str] = DEFAULT_EXCLUDED_TREE_DIRECTORIES,
) -> dict[str, Any]:
    """Return a deterministic content fingerprint or an explicit gap record."""

    raw_locator = str(locator)
    path = Path(raw_locator).expanduser()
    if not path.exists():
        return {
            "locator": raw_locator,
            "method": "unfrozen_locator_v1",
            "status": "unfrozen",
            "reason": "locator is not a readable local path",
            "sha256": None,
        }
    path = path.resolve()
    if not content_hash:
        identity = {
            "locator": str(path),
            "kind": "directory" if path.is_dir() else "file",
        }
        return {
            **identity,
            "method": "locator_identity_v1",
            "status": "unfrozen",
            "reason": "content hashing was disabled",
            "sha256": _sha256_object(identity),
        }
    if path.is_file():
        return {
            "locator": str(path),
            "method": "sha256_file_v1",
            "status": "content_frozen",
            "sha256": _sha256_file(path),
            "file_count": 1,
            "total_bytes": path.stat().st_size,
        }
    if not path.is_dir():
        raise ValueError(f"unsupported artifact path: {path}")

    normalized_suffixes = tuple(sorted(set(suffixes or ())))
    normalized_exclusions = tuple(sorted(set(excluded_directories)))
    exclusion_set = set(normalized_exclusions)
    selected: list[Path] = []
    for current_root, directory_names, file_names in os.walk(path):
        directory_names[:] = sorted(
            name for name in directory_names if name not in exclusion_set
        )
        current_path = Path(current_root)
        for file_name in sorted(file_names):
            candidate = current_path / file_name
            if not candidate.is_file():
                continue
            if normalized_suffixes and candidate.suffix not in normalized_suffixes:
                continue
            selected.append(candidate)
    selected.sort(key=lambda item: item.relative_to(path).as_posix())
    if not selected:
        raise ValueError(f"no fingerprintable files under {path}")

    tree_digest = hashlib.sha256()
    total_bytes = 0
    for candidate in selected:
        relative = candidate.relative_to(path).as_posix()
        file_digest = _sha256_file(candidate)
        size = candidate.stat().st_size
        total_bytes += size
        tree_digest.update(relative.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(file_digest.encode("ascii"))
        tree_digest.update(b"\0")
        tree_digest.update(str(size).encode("ascii"))
        tree_digest.update(b"\n")
    return {
        "locator": str(path),
        "method": "sha256_content_tree_v1",
        "status": "content_frozen",
        "sha256": tree_digest.hexdigest(),
        "file_count": len(selected),
        "total_bytes": total_bytes,
        "suffixes": list(normalized_suffixes),
        "excluded_directories": list(normalized_exclusions),
    }


def fingerprint_environment() -> dict[str, Any]:
    distributions = sorted(
        {
            (
                str(distribution.metadata.get("Name") or "<unnamed>"),
                str(distribution.version),
            )
            for distribution in importlib.metadata.distributions()
        },
        key=lambda item: (item[0].lower(), item[1]),
    )
    executable = _absolute_path_without_symlink_resolution(sys.executable)
    inventory = {
        "python_executable": executable,
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "distributions": [
            {"name": name, "version": version} for name, version in distributions
        ],
    }
    return {
        "locator": executable,
        "method": "python_distribution_inventory_v1",
        "status": "identity_frozen",
        "sha256": _sha256_object(inventory),
        "inventory": inventory,
        "unfrozen_payloads": [
            "installed wheel archives",
            "native-library build inputs",
            "driver and firmware payloads",
        ],
    }


def build_provenance(
    *,
    model: str,
    tokenizer: str,
    dataset: str,
    vllm_source: str,
    hash_large_artifacts: bool,
) -> dict[str, Any]:
    package_root = Path(__file__).resolve().parents[2]
    model_fingerprint = fingerprint_path(
        model,
        content_hash=hash_large_artifacts,
    )
    tokenizer_fingerprint = (
        copy.deepcopy(model_fingerprint)
        if Path(tokenizer).expanduser() == Path(model).expanduser()
        else fingerprint_path(tokenizer, content_hash=hash_large_artifacts)
    )
    records = {
        "runner_module": fingerprint_path(Path(__file__).resolve()),
        "offload_python_source": fingerprint_path(
            package_root,
            suffixes=(".py",),
        ),
        "vllm_runtime_source": fingerprint_path(
            vllm_source,
            suffixes=_source_suffixes(),
        ),
        "environment": fingerprint_environment(),
        "model": model_fingerprint,
        "tokenizer": tokenizer_fingerprint,
        "dataset": fingerprint_path(dataset),
    }
    core_names = (
        "runner_module",
        "offload_python_source",
        "vllm_runtime_source",
        "model",
        "tokenizer",
        "dataset",
    )
    unfrozen = [
        name for name in core_names if records[name]["status"] != "content_frozen"
    ]
    return {
        "schema_version": "m1_control_provenance_v1",
        "records": records,
        "core_unfrozen_items": unfrozen,
        "core_payloads_frozen": not unfrozen,
        "environment_limitations": records["environment"]["unfrozen_payloads"],
    }


def _refingerprint(record: Mapping[str, Any]) -> dict[str, Any]:
    method = record.get("method")
    if method == "sha256_file_v1":
        return fingerprint_path(str(record["locator"]))
    if method == "sha256_content_tree_v1":
        return fingerprint_path(
            str(record["locator"]),
            suffixes=tuple(record.get("suffixes") or ()),
            excluded_directories=tuple(
                record.get("excluded_directories") or DEFAULT_EXCLUDED_TREE_DIRECTORIES
            ),
        )
    if method == "python_distribution_inventory_v1":
        return fingerprint_environment()
    return dict(record)


def verify_provenance(provenance: Mapping[str, Any]) -> dict[str, Any]:
    records = provenance.get("records")
    if not isinstance(records, Mapping):
        raise ValueError("protocol provenance.records must be an object")
    checks: dict[str, Any] = {}
    for name, expected in sorted(records.items()):
        if not isinstance(expected, Mapping):
            raise ValueError(f"invalid provenance record: {name}")
        observed = _refingerprint(expected)
        expected_digest = expected.get("sha256")
        observed_digest = observed.get("sha256")
        checks[str(name)] = {
            "expected_sha256": expected_digest,
            "observed_sha256": observed_digest,
            "matched": expected_digest == observed_digest,
            "status": expected.get("status"),
        }
    frozen_names = [
        name
        for name, record in records.items()
        if isinstance(record, Mapping)
        and record.get("status") in {"content_frozen", "identity_frozen"}
    ]
    return {
        "checks": checks,
        "verified_records": frozen_names,
        "passed": all(checks[name]["matched"] for name in frozen_names),
        "core_payloads_frozen": bool(provenance.get("core_payloads_frozen")),
        "core_unfrozen_items": list(provenance.get("core_unfrozen_items") or ()),
    }


def build_control_schedule(
    *,
    sample_indices: Sequence[int],
    randomization_seed: int,
) -> dict[str, Any]:
    if len(set(sample_indices)) < MIN_INDEPENDENT_SEEDS:
        raise ValueError(
            f"measurement control requires at least {MIN_INDEPENDENT_SEEDS} "
            "unique sample indices"
        )
    if any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0
        for index in sample_indices
    ):
        raise ValueError("sample indices must be non-negative integers")
    return build_schedule(
        phases=CONTROL_LABELS,
        regimes=[
            {
                "regime_id": "strict_cpu_dram_measurement_control",
                "purpose": "measurement_order_and_repeatability_control",
                "underlying_phase": NATIVE_CPU_DRAM_PHASE,
                "cluster_unit": "distinct_agencybench_sample_index",
            }
        ],
        seeds=list(sample_indices),
        repeats=1,
        design="abba",
        randomization_seed=randomization_seed,
    )


def build_sample_selection_snapshot(
    *,
    dataset: str | Path,
    sample_indices: Sequence[int],
    selection_rule: str = DEFAULT_SAMPLE_SELECTION_RULE,
    rationale: str | None = None,
) -> dict[str, Any]:
    """Freeze performance-blind structural metadata for selected dataset rows."""

    dataset_path = Path(dataset).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"dataset is missing: {dataset_path}")
    if len(set(sample_indices)) != len(sample_indices):
        raise ValueError("sample selection indices must be unique")
    requested = set(sample_indices)
    selected_records: dict[int, dict[str, Any]] = {}
    with dataset_path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index not in requested:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{dataset_path}:{index + 1}: invalid JSON") from exc
            if not isinstance(record, dict):
                location = f"{dataset_path}:{index + 1}"
                raise ValueError(f"{location}: record must be an object")
            category = record.get("category")
            subtask_count = record.get("subtask_count")
            if not isinstance(category, str) or not category:
                raise ValueError(f"dataset index {index} has no category")
            if (
                isinstance(subtask_count, bool)
                or not isinstance(subtask_count, int)
                or subtask_count <= 0
            ):
                raise ValueError(f"dataset index {index} has invalid subtask_count")
            selected_records[index] = {
                "sample_index": index,
                "category": category,
                "scenario_id": record.get("scenario_id"),
                "source_path": record.get("source_path"),
                "subtask_count": subtask_count,
                "version": record.get("version"),
                "record_sha256": _sha256_object(record),
            }
    missing = sorted(requested - set(selected_records))
    if missing:
        raise ValueError(f"dataset does not contain sample indices: {missing}")
    samples = [selected_records[index] for index in sample_indices]
    categories = [str(sample["category"]) for sample in samples]
    category_counts = {
        category: categories.count(category) for category in sorted(set(categories))
    }
    category_balanced = len(set(category_counts.values())) == 1
    selected_rationale = rationale or (
        "Use balanced cross-category coverage "
        f"({', '.join(f'{name}={count}' for name, count in category_counts.items())}) "
        f"and {len(samples)} independent workload clusters to improve statistical "
        "power and confidence-interval precision. Selection avoided latency, cache, "
        "throughput, and all other performance observations."
    )
    snapshot: dict[str, Any] = {
        "schema_version": SAMPLE_SELECTION_SCHEMA,
        "dataset": str(dataset_path),
        "index_space": RAW_SAMPLE_INDEX_SPACE,
        "selection_rule": selection_rule,
        "rationale": selected_rationale,
        "selection_basis_fields": [
            "zero_based_dataset_index",
            "category",
            "scenario_id",
            "source_path",
            "subtask_count",
            "version",
        ],
        "performance_fields_consulted": [],
        "performance_blind": True,
        "independent_cluster_count": len(samples),
        "category_counts": category_counts,
        "category_balanced": category_balanced,
        "samples": samples,
    }
    snapshot["snapshot_sha256"] = _sha256_object(snapshot)
    return snapshot


def _sample_identity(
    sample: Mapping[str, Any],
    *,
    index_space: str,
) -> dict[str, Any]:
    identity = {
        "index_space": index_space,
        **{field: sample.get(field) for field in SAMPLE_IDENTITY_FIELDS},
    }
    identity["identity_sha256"] = _sha256_object(identity)
    return identity


def sample_identity_for_row(
    protocol: Mapping[str, Any],
    row: Mapping[str, Any],
) -> dict[str, Any]:
    selection = protocol.get("sample_selection")
    if not isinstance(selection, Mapping):
        raise ValueError("protocol sample_selection must be an object")
    raw_index = row.get("workload_seed")
    samples = selection.get("samples")
    if not isinstance(samples, list):
        raise ValueError("protocol sample_selection.samples must be a list")
    matches = [
        sample
        for sample in samples
        if isinstance(sample, Mapping) and sample.get("sample_index") == raw_index
    ]
    if len(matches) != 1:
        raise ValueError(f"schedule row has no unique frozen sample: {raw_index!r}")
    return _sample_identity(
        matches[0],
        index_space=str(selection.get("index_space")),
    )


def preflight_frozen_samples(
    protocol: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
    """Resolve and verify every scheduled sample in the frozen raw index space."""

    selection = protocol.get("sample_selection")
    schedule = protocol.get("schedule")
    if not isinstance(selection, Mapping) or not isinstance(schedule, Mapping):
        raise ValueError("protocol requires sample_selection and schedule objects")
    if selection.get("index_space") != RAW_SAMPLE_INDEX_SPACE:
        raise ValueError("sample selection index_space drifted")
    samples = selection.get("samples")
    scheduled_indices = schedule.get("workload_seeds")
    if not isinstance(samples, list) or not isinstance(scheduled_indices, list):
        raise ValueError("protocol samples and workload seeds must be lists")
    expected_by_index = {
        int(sample["sample_index"]): sample
        for sample in samples
        if isinstance(sample, Mapping)
        and isinstance(sample.get("sample_index"), int)
        and not isinstance(sample.get("sample_index"), bool)
    }
    if list(expected_by_index) != scheduled_indices:
        raise ValueError("frozen sample order does not match scheduled raw indices")

    dataset_path = Path(str(selection.get("dataset"))).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"dataset is missing: {dataset_path}")
    records_by_index: dict[int, dict[str, Any]] = {}
    scheduled_set = set(scheduled_indices)
    with dataset_path.open(encoding="utf-8") as handle:
        for raw_index, line in enumerate(handle):
            if raw_index not in scheduled_set:
                continue
            if not line.strip():
                raise ValueError(f"frozen sample raw index {raw_index} is blank")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"frozen sample raw index {raw_index} is invalid JSON"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"frozen sample raw index {raw_index} must be an object"
                )
            expected = expected_by_index[raw_index]
            for field in (
                "category",
                "scenario_id",
                "source_path",
                "subtask_count",
                "version",
            ):
                if record.get(field) != expected.get(field):
                    raise ValueError(
                        f"frozen sample raw index {raw_index} metadata drift: "
                        f"{field} expected={expected.get(field)!r} "
                        f"observed={record.get(field)!r}"
                    )
            observed_record_sha256 = _sha256_object(record)
            if observed_record_sha256 != expected.get("record_sha256"):
                raise ValueError(
                    f"frozen sample raw index {raw_index} record_sha256 drift: "
                    f"expected={expected.get('record_sha256')} "
                    f"observed={observed_record_sha256}"
                )
            records_by_index[raw_index] = {
                "identity": _sample_identity(
                    expected,
                    index_space=RAW_SAMPLE_INDEX_SPACE,
                ),
                "record": record,
            }
    missing = sorted(scheduled_set - set(records_by_index))
    if missing:
        raise ValueError(f"dataset is missing frozen raw sample indices: {missing}")
    return records_by_index


def build_protocol(
    *,
    schedule: Mapping[str, Any],
    dag_policy_argv_template: Sequence[str],
    results_dir: str | Path,
    provenance: Mapping[str, Any],
    sample_selection: Mapping[str, Any],
    protocol_path: str | Path,
    python_executable: str | None = None,
    required_actions: Sequence[str] = DEFAULT_REQUIRED_ACTIONS,
) -> dict[str, Any]:
    phase_bindings = {
        label: copy.deepcopy(CONTROL_PHASE_CONFIG) for label in CONTROL_LABELS
    }
    execution_contract = {
        "runner_module": MODULE_NAME,
        "sample_index_space": RAW_SAMPLE_INDEX_SPACE,
        "phase_bindings": phase_bindings,
        "dag_policy_argv_template": list(dag_policy_argv_template),
        "allowed_row_varying_fields": [
            "args.lifecycle_run_id",
            "args.output",
            "SamplingParams.seed",
            "lifecycle_workflow_id",
        ],
        "model_load_scope": "one engine load per uninterrupted run invocation",
        "row_execution": "sequential_schedule_order",
        "resume_semantics": "completed_prefix_only",
    }
    measurement_contract = {
        "metric": "workflow_wall_ms",
        "lower_is_better": True,
        "required_actions": list(required_actions),
        "minimum_independent_seeds": MIN_INDEPENDENT_SEEDS,
        "relative_ci95_half_width_target": 0.05,
        "paired_equivalence_ratio_bounds": list(PAIRED_EQUIVALENCE_RATIO_BOUNDS),
        "paired_effect_ci_required_within_bounds": True,
        "claim_scope": (
            "measurement order, repeatability, and canonical ledger closure only"
        ),
        "policy_benefit_claim_allowed": False,
    }
    configuration_payload = {
        "schedule_sha256": schedule.get("schedule_sha256"),
        "execution_contract": execution_contract,
        "measurement_contract": measurement_contract,
        "sample_selection": sample_selection,
    }
    resolved_protocol = Path(protocol_path).expanduser().resolve()
    executable = _absolute_path_without_symlink_resolution(
        python_executable or sys.executable
    )
    protocol: dict[str, Any] = {
        "schema_version": PROTOCOL_SCHEMA,
        "created_at_utc": _utc_now(),
        "schedule": copy.deepcopy(dict(schedule)),
        "execution_contract": execution_contract,
        "measurement_contract": measurement_contract,
        "sample_selection": copy.deepcopy(dict(sample_selection)),
        "configuration_sha256": _sha256_object(configuration_payload),
        "provenance": copy.deepcopy(dict(provenance)),
        "paths": {
            "protocol": str(resolved_protocol),
            "results_dir": str(Path(results_dir).expanduser().resolve()),
        },
        "frozen_run_argv": [
            executable,
            "-m",
            MODULE_NAME,
            "run",
            "--protocol",
            str(resolved_protocol),
        ],
    }
    protocol["protocol_sha256"] = _sha256_object(protocol)
    errors = validate_protocol(protocol)
    if errors:
        raise ValueError("invalid control protocol: " + "; ".join(errors))
    return protocol


def validate_protocol(protocol: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if protocol.get("schema_version") != PROTOCOL_SCHEMA:
        errors.append("unsupported schema_version")

    schedule = protocol.get("schedule")
    if not isinstance(schedule, Mapping):
        errors.append("schedule must be an object")
    else:
        errors.extend(f"schedule: {error}" for error in validate_schedule(schedule))
        if schedule.get("design") != "abba":
            errors.append("schedule design must be abba")
        if schedule.get("phases") != list(CONTROL_LABELS):
            errors.append("schedule phases must be control_a,control_b")
        seeds = schedule.get("workload_seeds")
        valid_seeds = isinstance(seeds, list) and all(
            isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds
        )
        if not valid_seeds or len(set(seeds)) < MIN_INDEPENDENT_SEEDS:
            errors.append("schedule requires at least five independent seeds")

    execution = protocol.get("execution_contract")
    measurement = protocol.get("measurement_contract")
    sample_selection = protocol.get("sample_selection")
    if not isinstance(execution, Mapping):
        errors.append("execution_contract must be an object")
    else:
        if execution.get("runner_module") != MODULE_NAME:
            errors.append("execution runner module drifted")
        if execution.get("sample_index_space") != RAW_SAMPLE_INDEX_SPACE:
            errors.append("execution sample index_space drifted")
        bindings = execution.get("phase_bindings")
        if not isinstance(bindings, Mapping) or set(bindings) != set(CONTROL_LABELS):
            errors.append("phase_bindings must contain both control labels")
        elif any(bindings[label] != CONTROL_PHASE_CONFIG for label in CONTROL_LABELS):
            errors.append("control labels must use the frozen CPU-DRAM phase config")
        elif bindings[CONTROL_LABELS[0]] != bindings[CONTROL_LABELS[1]]:
            errors.append("control label phase configs differ")
        argv = execution.get("dag_policy_argv_template")
        if not isinstance(argv, list) or not all(
            isinstance(item, str) for item in argv
        ):
            errors.append("dag_policy_argv_template must be a string list")
        else:
            if argv.count(RUN_ID_PLACEHOLDER) != 1:
                errors.append("argv template requires one run-id placeholder")
            if argv.count(ROW_OUTPUT_PLACEHOLDER) != 1:
                errors.append("argv template requires one row-output placeholder")
            if "--lifecycle-accounting" not in argv:
                errors.append("strict lifecycle accounting is required")
            option_values: dict[str, str | None] = {}
            for option in (
                "--output",
                "--lifecycle-run-id",
                "--vllm-api-profile",
                "--kv-offloading-size",
                "--dataset",
                "--min-subtasks",
            ):
                positions = [index for index, item in enumerate(argv) if item == option]
                if len(positions) != 1 or positions[0] + 1 >= len(argv):
                    errors.append(f"argv template requires exactly one {option}")
                    option_values[option] = None
                else:
                    option_values[option] = argv[positions[0] + 1]
            if option_values.get("--output") != ROW_OUTPUT_PLACEHOLDER:
                errors.append("row output placeholder must be the --output value")
            if option_values.get("--lifecycle-run-id") != RUN_ID_PLACEHOLDER:
                errors.append("run-id placeholder must be the --lifecycle-run-id value")
            if option_values.get("--vllm-api-profile") != "current":
                errors.append("measurement control requires current vLLM profile")
            try:
                offload_size = float(option_values.get("--kv-offloading-size") or 0)
            except ValueError:
                offload_size = 0
            if offload_size <= 0:
                errors.append("measurement control requires positive CPU offload size")
            try:
                min_subtasks = int(option_values.get("--min-subtasks") or 0)
            except ValueError:
                min_subtasks = 0
            if min_subtasks != 5:
                errors.append("measurement control requires --min-subtasks 5")
            if "--disable-prefix-caching" in argv:
                errors.append("measurement control requires prefix caching")
            if isinstance(sample_selection, Mapping) and option_values.get(
                "--dataset"
            ) != sample_selection.get("dataset"):
                errors.append("argv dataset does not match sample selection snapshot")

    if not isinstance(measurement, Mapping):
        errors.append("measurement_contract must be an object")
    else:
        if measurement.get("minimum_independent_seeds") != MIN_INDEPENDENT_SEEDS:
            errors.append("minimum independent seed count drifted")
        if measurement.get("required_actions") != list(DEFAULT_REQUIRED_ACTIONS):
            errors.append("canonical required-action scope drifted")
        if measurement.get("relative_ci95_half_width_target") != 0.05:
            errors.append("precision target drifted")
        if measurement.get("paired_equivalence_ratio_bounds") != list(
            PAIRED_EQUIVALENCE_RATIO_BOUNDS
        ):
            errors.append("paired equivalence bounds drifted")
        if measurement.get("paired_effect_ci_required_within_bounds") is not True:
            errors.append("paired effect CI containment gate is required")
        if measurement.get("policy_benefit_claim_allowed") is not False:
            errors.append("measurement control cannot support a policy-benefit claim")

    if (
        isinstance(schedule, Mapping)
        and isinstance(execution, Mapping)
        and isinstance(measurement, Mapping)
        and isinstance(sample_selection, Mapping)
    ):
        payload = {
            "schedule_sha256": schedule.get("schedule_sha256"),
            "execution_contract": execution,
            "measurement_contract": measurement,
            "sample_selection": sample_selection,
        }
        if protocol.get("configuration_sha256") != _sha256_object(payload):
            errors.append("configuration_sha256 mismatch")

    if not isinstance(sample_selection, Mapping):
        errors.append("sample_selection must be an object")
    else:
        if sample_selection.get("schema_version") != SAMPLE_SELECTION_SCHEMA:
            errors.append("unsupported sample selection schema_version")
        if sample_selection.get("index_space") != RAW_SAMPLE_INDEX_SPACE:
            errors.append("sample selection index_space drifted")
        selection_payload = dict(sample_selection)
        selection_digest = selection_payload.pop("snapshot_sha256", None)
        if selection_digest != _sha256_object(selection_payload):
            errors.append("sample selection snapshot hash mismatch")
        samples = sample_selection.get("samples")
        if not isinstance(samples, list) or not all(
            isinstance(sample, Mapping) for sample in samples
        ):
            errors.append("sample selection rows are invalid")
        elif isinstance(schedule, Mapping):
            selected_indices = [sample.get("sample_index") for sample in samples]
            if selected_indices != schedule.get("workload_seeds"):
                errors.append("sample selection does not match workload seeds")
            if not all(
                all(field in sample for field in SAMPLE_IDENTITY_FIELDS)
                and isinstance(sample.get("sample_index"), int)
                and not isinstance(sample.get("sample_index"), bool)
                and isinstance(sample.get("category"), str)
                and sample.get("category")
                and isinstance(sample.get("subtask_count"), int)
                and not isinstance(sample.get("subtask_count"), bool)
                and sample.get("subtask_count") == 5
                and isinstance(sample.get("record_sha256"), str)
                and len(sample.get("record_sha256")) == 64
                for sample in samples
            ):
                errors.append("sample structural snapshot is incomplete")
        if sample_selection.get("performance_blind") is not True:
            errors.append("sample selection must be performance blind")
        if sample_selection.get("performance_fields_consulted") != []:
            errors.append("sample selection consulted performance fields")
        if sample_selection.get("independent_cluster_count") != len(
            sample_selection.get("samples") or ()
        ):
            errors.append("sample selection cluster count mismatch")
        category_counts = sample_selection.get("category_counts")
        if not isinstance(category_counts, Mapping) or not category_counts:
            errors.append("sample selection category counts are missing")
        elif isinstance(samples, list) and all(
            isinstance(sample, Mapping) for sample in samples
        ):
            observed_category_counts = {
                category: sum(
                    1 for sample in samples if sample.get("category") == category
                )
                for category in sorted(
                    {
                        str(sample.get("category"))
                        for sample in samples
                        if isinstance(sample, Mapping)
                    }
                )
            }
            if dict(category_counts) != observed_category_counts:
                errors.append("sample selection category counts mismatch")
            balanced = len(set(observed_category_counts.values())) == 1
            if sample_selection.get("category_balanced") is not balanced:
                errors.append("sample selection category balance flag mismatch")
            if not balanced:
                errors.append("sample selection must be category balanced")
        if (
            not isinstance(sample_selection.get("selection_rule"), str)
            or not str(sample_selection.get("selection_rule")).strip()
        ):
            errors.append("sample selection rule is required")
        if (
            not isinstance(sample_selection.get("rationale"), str)
            or not str(sample_selection.get("rationale")).strip()
        ):
            errors.append("sample selection rationale is required")

    paths = protocol.get("paths")
    if not isinstance(paths, Mapping):
        errors.append("paths must be an object")
    elif not all(
        isinstance(paths.get(name), str) and paths.get(name)
        for name in ("protocol", "results_dir")
    ):
        errors.append("protocol and results paths are required")

    provenance = protocol.get("provenance")
    if not isinstance(provenance, Mapping):
        errors.append("provenance must be an object")
    else:
        records = provenance.get("records")
        required_records = {
            "runner_module",
            "offload_python_source",
            "vllm_runtime_source",
            "environment",
            "model",
            "tokenizer",
            "dataset",
        }
        if not isinstance(records, Mapping) or not required_records.issubset(records):
            errors.append("provenance records are incomplete")
        elif bool(provenance.get("core_payloads_frozen")) != all(
            isinstance(records[name], Mapping)
            and records[name].get("status") == "content_frozen"
            for name in required_records - {"environment"}
        ):
            errors.append("core provenance freeze status mismatch")

    digest_payload = dict(protocol)
    expected_digest = digest_payload.pop("protocol_sha256", None)
    if expected_digest != _sha256_object(digest_payload):
        errors.append("protocol_sha256 mismatch")
    return errors


def freeze_protocol(path: Path, protocol: Mapping[str, Any]) -> None:
    errors = validate_protocol(protocol)
    if errors:
        raise ValueError("invalid control protocol: " + "; ".join(errors))
    expected = Path(str(protocol["paths"]["protocol"])).resolve()
    if path.resolve() != expected:
        raise ValueError(
            f"protocol path mismatch: expected {expected}, got {path.resolve()}"
        )
    _write_json_new(path, protocol)


def workflow_id_for_row(row: Mapping[str, Any]) -> str:
    return (
        f"m1-control:{row['regime_id']}:seed:{row['workload_seed']}:"
        f"repeat:{row['repeat']}"
    )


def _materialize_dag_argv(
    template: Sequence[str],
    *,
    run_id: str,
    row_output: Path,
) -> list[str]:
    return [
        item.replace(RUN_ID_PLACEHOLDER, run_id).replace(
            ROW_OUTPUT_PLACEHOLDER, str(row_output)
        )
        for item in template
    ]


def _parse_dag_args(argv: Sequence[str]) -> argparse.Namespace:
    from offload.benchmarks.dag_policy.config import parse_args

    previous = sys.argv
    sys.argv = ["offload.benchmarks.dag_policy.runner", *argv]
    try:
        return parse_args()
    finally:
        sys.argv = previous


class ControlBackend(Protocol):
    runtime_metadata: Mapping[str, Any]

    def __enter__(self) -> ControlBackend: ...

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None: ...

    def run(
        self,
        row: Mapping[str, Any],
        *,
        row_output: Path,
    ) -> Mapping[str, Any]: ...


class DagPolicyControlBackend:
    """Load one vLLM engine and execute frozen CPU-DRAM rows in order."""

    def __init__(self, protocol: Mapping[str, Any], first_row: Mapping[str, Any]):
        self.protocol = protocol
        self.first_row = first_row
        self.llm: Any = None
        self.LLM: Any = None
        self.SamplingParams: Any = None
        self.tokenizer: Any = None
        self.base_args: argparse.Namespace | None = None
        self.verified_samples: dict[int, dict[str, Any]] = {}
        self.runtime_metadata: dict[str, Any] = {}

    @property
    def _argv_template(self) -> list[str]:
        return list(self.protocol["execution_contract"]["dag_policy_argv_template"])

    def __enter__(self) -> DagPolicyControlBackend:
        self.verified_samples = preflight_frozen_samples(self.protocol)
        first_output = self._row_output_path(0)
        self.base_args = _parse_dag_args(
            _materialize_dag_argv(
                self._argv_template,
                run_id=str(self.first_row["run_id"]),
                row_output=first_output,
            )
        )

        from offload.benchmarks.dag_policy.config import build_llm_kwargs
        from offload.benchmarks.dag_policy.runtime_utils import (
            load_vllm_runtime,
            run_warmup,
        )
        from offload.integrations.token_mapping import load_tokenizer

        self.LLM, self.SamplingParams = load_vllm_runtime(
            source=self.base_args.vllm_source,
            api_profile=self.base_args.vllm_api_profile,
        )
        self.tokenizer = load_tokenizer(
            self.base_args.tokenizer or self.base_args.model
        )
        llm_kwargs = build_llm_kwargs(self.base_args)
        self.llm = self.LLM(**llm_kwargs)
        warmup_sampling = self.SamplingParams(
            max_tokens=self.base_args.output_tokens,
            temperature=0.0,
            seed=0,
        )
        run_warmup(self.llm, warmup_sampling, self.base_args.warmup_runs)
        self.runtime_metadata = {
            "llm_kwargs": llm_kwargs,
            "llm_kwargs_sha256": _sha256_object(llm_kwargs),
            "vllm_source": self.base_args.vllm_source,
            "vllm_api_profile": self.base_args.vllm_api_profile,
            "model": self.base_args.model,
            "tokenizer": self.base_args.tokenizer or self.base_args.model,
            "dataset": self.base_args.dataset,
            "sample_preflight": {
                "index_space": RAW_SAMPLE_INDEX_SPACE,
                "verified_samples": [
                    self.verified_samples[index]["identity"]
                    for index in self.protocol["schedule"]["workload_seeds"]
                ],
                "verified_sample_count": len(self.verified_samples),
                "verified_identity_set_sha256": _sha256_object(
                    [
                        self.verified_samples[index]["identity"]
                        for index in self.protocol["schedule"]["workload_seeds"]
                    ]
                ),
            },
        }
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if self.llm is not None:
            from offload.benchmarks.dag_policy.runtime_utils import shutdown_llm

            shutdown_llm(self.llm)
            self.llm = None

    def _row_output_path(self, index: int) -> Path:
        results_dir = Path(str(self.protocol["paths"]["results_dir"]))
        return results_dir / "traces" / f"{index:04d}" / "phase_result.json"

    def run(
        self,
        row: Mapping[str, Any],
        *,
        row_output: Path,
    ) -> Mapping[str, Any]:
        from offload.benchmarks.dag_policy.phase_runner import run_phase
        from offload.benchmarks.dag_policy.workloads import build_workflow

        if self.base_args is None or self.llm is None:
            raise RuntimeError("control backend is not active")
        row_args = _parse_dag_args(
            _materialize_dag_argv(
                self._argv_template,
                run_id=str(row["run_id"]),
                row_output=row_output,
            )
        )
        row_args.recompute_profile = {"enabled": False}
        row_args.profiled_recompute_ms_per_block = None
        sample_index = int(row["workload_seed"])
        verified_sample = self.verified_samples.get(sample_index)
        if verified_sample is None:
            raise RuntimeError(
                f"sample {sample_index} was not verified before LLM load"
            )
        record = copy.deepcopy(verified_sample["record"])
        workflow = build_workflow(
            record=record,
            tokenizer=self.tokenizer,
            target_shared_tokens=row_args.shared_tokens,
            branches=row_args.branches,
        )
        sampling = self.SamplingParams(
            max_tokens=row_args.output_tokens,
            temperature=0.0,
            seed=sample_index,
        )
        phase_config = self.protocol["execution_contract"]["phase_bindings"][
            str(row["phase"])
        ]
        phase_result = dict(
            run_phase(
                phase=str(phase_config["underlying_phase"]),
                llm=self.llm,
                sampling=sampling,
                tokenizer=self.tokenizer,
                workflow=workflow,
                reset_each_node=bool(phase_config["reset_each_node"]),
                use_sidecar=bool(phase_config["use_sidecar"]),
                native_min_offload_tokens=phase_config["native_min_offload_tokens"],
                native_max_offload_tokens=phase_config["native_max_offload_tokens"],
                background_prefetch=bool(phase_config["background_prefetch"]),
                metadata_mode=str(phase_config["metadata_mode"]),
                lifecycle_workflow_id=workflow_id_for_row(row),
                args=row_args,
            )
        )
        phase_result["verified_sample"] = copy.deepcopy(verified_sample["identity"])
        return phase_result


def _append_journal(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                event,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def _read_journal(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return read_jsonl(path)


def _row_result_path(results_dir: Path, index: int) -> Path:
    return results_dir / "rows" / f"{index:04d}.json"


def _row_output_path(results_dir: Path, index: int) -> Path:
    return results_dir / "traces" / f"{index:04d}" / "phase_result.json"


def _validate_completed_prefix(
    *,
    protocol: Mapping[str, Any],
    journal: Sequence[Mapping[str, Any]],
    results_dir: Path,
) -> tuple[int, list[dict[str, Any]]]:
    schedule_rows = list(protocol["schedule"]["rows"])
    protocol_sha256 = str(protocol["protocol_sha256"])
    completed: list[dict[str, Any]] = []
    if len(journal) % 2:
        raise RuntimeError(
            "journal ends with an incomplete row; start a new result set"
        )
    for offset in range(0, len(journal), 2):
        index = offset // 2
        if index >= len(schedule_rows):
            raise RuntimeError("journal has more rows than the frozen schedule")
        started, terminal = journal[offset : offset + 2]
        expected = schedule_rows[index]
        expected_sample = sample_identity_for_row(protocol, expected)
        common_valid = all(
            event.get("schema_version") == JOURNAL_SCHEMA
            and event.get("protocol_sha256") == protocol_sha256
            and event.get("row_index") == index
            and event.get("run_id") == expected.get("run_id")
            for event in (started, terminal)
        )
        if not common_valid or started.get("event") != "started":
            raise RuntimeError(f"journal order mismatch at row {index}")
        if (
            started.get("sample_index_space") != expected_sample["index_space"]
            or started.get("sample_index") != expected_sample["sample_index"]
            or started.get("sample_record_sha256") != expected_sample["record_sha256"]
            or started.get("sample_identity_sha256")
            != expected_sample["identity_sha256"]
        ):
            raise RuntimeError(f"journal sample identity mismatch at row {index}")
        if terminal.get("event") != "completed":
            raise RuntimeError(
                f"row {index} has terminal event {terminal.get('event')!r}; "
                "start a new result set after fixing the failure"
            )
        row_path = _row_result_path(results_dir, index)
        if not row_path.is_file():
            raise RuntimeError(f"missing completed row artifact: {row_path}")
        observed_hash = _sha256_file(row_path)
        if terminal.get("row_artifact_sha256") != observed_hash:
            raise RuntimeError(f"completed row artifact hash mismatch: {row_path}")
        artifact = _read_object(row_path)
        if (
            artifact.get("schema_version") != ROW_SCHEMA
            or artifact.get("protocol_sha256") != protocol_sha256
            or artifact.get("row_index") != index
            or artifact.get("schedule_row") != expected
            or artifact.get("verified_sample") != expected_sample
            or artifact.get("exit_status") != "completed"
        ):
            raise RuntimeError(f"invalid completed row artifact: {row_path}")
        phase_result = artifact.get("phase_result")
        trace_audit = artifact.get("trace_audit")
        if not isinstance(phase_result, Mapping) or artifact.get(
            "phase_result_sha256"
        ) != _sha256_object(phase_result):
            raise RuntimeError(f"phase result hash mismatch: {row_path}")
        if phase_result.get("verified_sample") != expected_sample:
            raise RuntimeError(f"phase sample identity mismatch: {row_path}")
        phase_output_path = Path(str(artifact.get("phase_output_file"))).resolve()
        expected_row_output = _row_output_path(results_dir, index).resolve()
        if phase_output_path != expected_row_output:
            raise RuntimeError(f"phase output path mismatch: {phase_output_path}")
        if (
            not phase_output_path.is_file()
            or artifact.get("phase_output_sha256") != _sha256_file(phase_output_path)
            or _read_object(phase_output_path) != phase_result
        ):
            raise RuntimeError(f"phase output hash mismatch: {phase_output_path}")
        if not isinstance(trace_audit, Mapping):
            raise RuntimeError(f"trace audit is missing: {row_path}")
        trace_path = Path(str(trace_audit.get("trace_file"))).resolve()
        try:
            trace_path.relative_to(expected_row_output.parent)
        except ValueError as exc:
            raise RuntimeError(
                f"trace escaped its row directory: {trace_path}"
            ) from exc
        if not trace_path.is_file() or trace_audit.get("trace_sha256") != _sha256_file(
            trace_path
        ):
            raise RuntimeError(f"trace hash mismatch: {trace_path}")
        if (
            terminal.get("phase_result_sha256") != artifact.get("phase_result_sha256")
            or terminal.get("phase_output_sha256")
            != artifact.get("phase_output_sha256")
            or terminal.get("trace_sha256") != trace_audit.get("trace_sha256")
            or terminal.get("sample_record_sha256") != expected_sample["record_sha256"]
            or terminal.get("sample_identity_sha256")
            != expected_sample["identity_sha256"]
        ):
            raise RuntimeError(f"journal output hash mismatch: {row_path}")
        completed.append(artifact)
    return len(completed), completed


def _transfer_terminals_succeeded(audit: Mapping[str, Any]) -> bool:
    balance = audit.get("transfer_balance")
    if not isinstance(balance, Mapping):
        return False
    for action in TRANSFER_ACTIONS:
        item = balance.get(action)
        if not isinstance(item, Mapping):
            return False
        if int(item.get("failed_operations", 0)) > 0:
            return False
        if int(item.get("cancelled_operations", 0)) > 0:
            return False
        if int(item.get("inflight_operations", 0)) > 0:
            return False
    return True


def _audit_phase_result(
    *,
    phase_result: Mapping[str, Any],
    schedule_row: Mapping[str, Any],
    required_actions: Sequence[str],
    expected_trace_root: Path,
) -> dict[str, Any]:
    expected_phase = NATIVE_CPU_DRAM_PHASE
    if phase_result.get("name") != expected_phase:
        observed_phase = phase_result.get("name")
        raise RuntimeError(
            f"underlying phase mismatch: {observed_phase!r} != {expected_phase!r}"
        )
    trace_value = phase_result.get("native_trace_file")
    if not isinstance(trace_value, str) or not trace_value:
        raise RuntimeError("phase result has no native trace file")
    trace_path = Path(trace_value).resolve()
    try:
        trace_path.relative_to(expected_trace_root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"trace escaped its row directory: {trace_path}") from exc
    if not trace_path.is_file():
        raise RuntimeError(f"native trace file is missing: {trace_path}")

    all_rows = read_jsonl(trace_path)
    canonical_rows = [
        row for row in all_rows if row.get("schema_version") == CANONICAL_EVENT_SCHEMA
    ]
    expected_run_id = str(schedule_row["run_id"])
    expected_workflow_id = workflow_id_for_row(schedule_row)
    identity_errors = []
    for index, row in enumerate(canonical_rows, start=1):
        if row.get("run_id") != expected_run_id:
            identity_errors.append(f"row {index}: run_id={row.get('run_id')!r}")
        if row.get("phase") != expected_phase:
            identity_errors.append(f"row {index}: phase={row.get('phase')!r}")
        if row.get("workflow_id") != expected_workflow_id:
            identity_errors.append(
                f"row {index}: workflow_id={row.get('workflow_id')!r}"
            )
    audit = audit_events(
        canonical_rows,
        required_actions=required_actions,
        source=str(trace_path),
    )
    gates = {
        "canonical_accounting": bool(audit["gates"]["passed"]),
        "expected_identity": bool(canonical_rows) and not identity_errors,
        "transfer_terminals_succeeded": _transfer_terminals_succeeded(audit),
    }
    gates["passed"] = all(gates.values())
    result = {
        "trace_file": str(trace_path),
        "trace_sha256": _sha256_file(trace_path),
        "trace_rows": len(all_rows),
        "canonical_rows": len(canonical_rows),
        "diagnostic_rows": len(all_rows) - len(canonical_rows),
        "identity_errors": identity_errors[:10],
        "accounting": audit,
        "gates": gates,
    }
    if not gates["passed"]:
        raise RuntimeError(
            "row trace failed M1 control gates: " + json.dumps(gates, sort_keys=True)
        )
    return result


def _metric_from_phase_result(phase_result: Mapping[str, Any]) -> float:
    summary = phase_result.get("summary")
    if not isinstance(summary, Mapping):
        raise RuntimeError("phase result summary is missing")
    value = summary.get("workflow_wall_ms")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise RuntimeError("workflow_wall_ms must be finite and positive")
    result = float(value)
    if not (result < float("inf")):
        raise RuntimeError("workflow_wall_ms must be finite and positive")
    return result


def _statistics(completed: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for artifact in completed:
        schedule_row = artifact["schedule_row"]
        rows.append(
            {
                "regime_id": schedule_row["regime_id"],
                "workload_seed": schedule_row["workload_seed"],
                "repeat": schedule_row["repeat"],
                "position": schedule_row["position"],
                "phase": schedule_row["phase"],
                "workflow_wall_ms": artifact["workflow_wall_ms"],
            }
        )
    effect = paired_effect(
        rows,
        control=CONTROL_LABELS[0],
        candidate=CONTROL_LABELS[1],
        metric="workflow_wall_ms",
        lower_is_better=True,
    )
    repeatability = {
        label: control_repeatability(
            rows,
            control=label,
            metric="workflow_wall_ms",
            relative_half_width_target=0.05,
        )
        for label in CONTROL_LABELS
    }
    precision_passed = all(
        item["gate_passed"] and item["independent_clusters"] >= MIN_INDEPENDENT_SEEDS
        for item in repeatability.values()
    )
    equivalence_low, equivalence_high = PAIRED_EQUIVALENCE_RATIO_BOUNDS
    effect_ci_low = effect["ci95_ratio_low"]
    effect_ci_high = effect["ci95_ratio_high"]
    equivalence_passed = (
        effect["independent_clusters"] >= MIN_INDEPENDENT_SEEDS
        and effect_ci_low is not None
        and effect_ci_high is not None
        and float(effect_ci_low) >= equivalence_low
        and float(effect_ci_high) <= equivalence_high
    )
    return {
        "paired_label_effect": effect,
        "paired_equivalence": {
            "ratio_bounds": [equivalence_low, equivalence_high],
            "ci95_required_within_bounds": True,
            "independent_clusters": effect["independent_clusters"],
            "gate_passed": equivalence_passed,
        },
        "control_repeatability": repeatability,
        "precision_gate_passed": precision_passed,
        "paired_equivalence_gate_passed": equivalence_passed,
    }


@contextlib.contextmanager
def _execution_lock(results_dir: Path):
    lock_path = results_dir / "execution.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another control runner holds {lock_path}") from exc
        yield


def _validate_report_digest(report: Mapping[str, Any]) -> None:
    payload = dict(report)
    expected = payload.pop("report_payload_sha256", None)
    if expected != _sha256_object(payload):
        raise RuntimeError("control report payload hash mismatch")


def _invocation_conforms(
    frozen_argv: Sequence[str], actual_argv: Sequence[str]
) -> bool:
    if list(actual_argv[: len(frozen_argv)]) != list(frozen_argv):
        return False
    tail = list(actual_argv[len(frozen_argv) :])
    seen_resume = False
    seen_max_rows = False
    while tail:
        option = tail.pop(0)
        if option == "--resume" and not seen_resume:
            seen_resume = True
            continue
        if option == "--max-rows" and not seen_max_rows and tail:
            seen_max_rows = True
            try:
                if int(tail.pop(0)) <= 0:
                    return False
            except ValueError:
                return False
            continue
        return False
    return True


def execute_protocol(
    protocol: Mapping[str, Any],
    *,
    resume: bool = False,
    max_rows: int | None = None,
    backend_factory: Callable[[Mapping[str, Any], Mapping[str, Any]], ControlBackend]
    | None = None,
    verify_frozen_provenance: bool = True,
    actual_argv: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute a frozen protocol, optionally resuming a complete row prefix."""

    errors = validate_protocol(protocol)
    if errors:
        raise ValueError("invalid control protocol: " + "; ".join(errors))
    if max_rows is not None and max_rows <= 0:
        raise ValueError("max_rows must be positive")
    results_dir = Path(str(protocol["paths"]["results_dir"])).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "control_abba_report.json"
    journal_path = results_dir / "execution_journal.jsonl"
    protocol_digest = str(protocol["protocol_sha256"])
    schedule_rows = list(protocol["schedule"]["rows"])

    with _execution_lock(results_dir):
        preexisting = [
            path for path in results_dir.iterdir() if path.name != "execution.lock"
        ]
        if preexisting and not resume:
            raise FileExistsError(
                f"refusing to overwrite non-empty result directory: {results_dir}"
            )
        journal = _read_journal(journal_path)
        prefix, completed = _validate_completed_prefix(
            protocol=protocol,
            journal=journal,
            results_dir=results_dir,
        )
        if report_path.exists():
            if prefix != len(schedule_rows):
                raise RuntimeError("final report exists before all schedule rows")
            report = _read_object(report_path)
            _validate_report_digest(report)
            if report.get("schema_version") != REPORT_SCHEMA:
                raise RuntimeError("final report schema_version mismatch")
            if report.get("protocol_sha256") != protocol_digest:
                raise RuntimeError("final report protocol digest mismatch")
            if report.get("execution_journal") != str(journal_path) or report.get(
                "execution_journal_sha256"
            ) != _sha256_file(journal_path):
                raise RuntimeError("final report execution journal hash mismatch")
            return report

        provenance_check = (
            verify_provenance(protocol["provenance"])
            if verify_frozen_provenance
            else {
                "passed": True,
                "core_payloads_frozen": bool(
                    protocol["provenance"].get("core_payloads_frozen")
                ),
                "verification_skipped": True,
            }
        )
        if not provenance_check["passed"]:
            raise RuntimeError("frozen provenance drifted; start a new protocol")

        remaining = schedule_rows[prefix:]
        selected = remaining if max_rows is None else remaining[:max_rows]
        runtime_metadata: Mapping[str, Any] = {}
        factory = backend_factory or DagPolicyControlBackend
        if selected:
            with factory(protocol, selected[0]) as backend:
                runtime_metadata = dict(backend.runtime_metadata)
                for row in selected:
                    index = len(completed)
                    if schedule_rows[index] != row:
                        raise RuntimeError(
                            f"internal schedule cursor mismatch at {index}"
                        )
                    row_output = _row_output_path(results_dir, index)
                    row_result_path = _row_result_path(results_dir, index)
                    if row_result_path.exists() or row_output.parent.exists():
                        raise FileExistsError(
                            f"refusing to overwrite row {index} output state"
                        )
                    expected_sample = sample_identity_for_row(protocol, row)
                    started_event = {
                        "schema_version": JOURNAL_SCHEMA,
                        "event": "started",
                        "timestamp_utc": _utc_now(),
                        "protocol_sha256": protocol_digest,
                        "row_index": index,
                        "run_id": row["run_id"],
                        "schedule_label": row["phase"],
                        "underlying_phase": NATIVE_CPU_DRAM_PHASE,
                        "sample_index_space": expected_sample["index_space"],
                        "sample_index": expected_sample["sample_index"],
                        "sample_record_sha256": expected_sample["record_sha256"],
                        "sample_identity_sha256": expected_sample["identity_sha256"],
                    }
                    _append_journal(journal_path, started_event)
                    started_ns = time.perf_counter_ns()
                    try:
                        phase_result = dict(backend.run(row, row_output=row_output))
                        if phase_result.get("verified_sample") != expected_sample:
                            raise RuntimeError(
                                f"backend sample identity mismatch at row {index}"
                            )
                        _write_json_new(row_output, phase_result)
                        phase_output_hash = _sha256_file(row_output)
                        trace_audit = _audit_phase_result(
                            phase_result=phase_result,
                            schedule_row=row,
                            required_actions=protocol["measurement_contract"][
                                "required_actions"
                            ],
                            expected_trace_root=row_output.parent,
                        )
                        workflow_wall_ms = _metric_from_phase_result(phase_result)
                        phase_result_digest = _sha256_object(phase_result)
                        row_artifact: dict[str, Any] = {
                            "schema_version": ROW_SCHEMA,
                            "protocol_sha256": protocol_digest,
                            "configuration_sha256": protocol["configuration_sha256"],
                            "row_index": index,
                            "schedule_row": copy.deepcopy(row),
                            "schedule_label": row["phase"],
                            "underlying_phase": NATIVE_CPU_DRAM_PHASE,
                            "workflow_id": workflow_id_for_row(row),
                            "sampling_seed": row["workload_seed"],
                            "verified_sample": copy.deepcopy(expected_sample),
                            "exit_status": "completed",
                            "elapsed_ms": (time.perf_counter_ns() - started_ns)
                            / 1_000_000,
                            "workflow_wall_ms": workflow_wall_ms,
                            "phase_result_sha256": phase_result_digest,
                            "phase_output_file": str(row_output),
                            "phase_output_sha256": phase_output_hash,
                            "phase_result": phase_result,
                            "trace_audit": trace_audit,
                        }
                        _write_json_new(row_result_path, row_artifact)
                        row_hash = _sha256_file(row_result_path)
                        completed_event = {
                            "schema_version": JOURNAL_SCHEMA,
                            "event": "completed",
                            "exit_status": "completed",
                            "timestamp_utc": _utc_now(),
                            "protocol_sha256": protocol_digest,
                            "row_index": index,
                            "run_id": row["run_id"],
                            "schedule_label": row["phase"],
                            "underlying_phase": NATIVE_CPU_DRAM_PHASE,
                            "phase_result_sha256": phase_result_digest,
                            "phase_output_sha256": phase_output_hash,
                            "trace_sha256": trace_audit["trace_sha256"],
                            "sample_record_sha256": expected_sample["record_sha256"],
                            "sample_identity_sha256": expected_sample[
                                "identity_sha256"
                            ],
                            "row_artifact_sha256": row_hash,
                        }
                        _append_journal(journal_path, completed_event)
                        completed.append(row_artifact)
                    except Exception as exc:
                        _append_journal(
                            journal_path,
                            {
                                "schema_version": JOURNAL_SCHEMA,
                                "event": "failed",
                                "exit_status": "failed",
                                "timestamp_utc": _utc_now(),
                                "protocol_sha256": protocol_digest,
                                "row_index": index,
                                "run_id": row["run_id"],
                                "schedule_label": row["phase"],
                                "underlying_phase": NATIVE_CPU_DRAM_PHASE,
                                "sample_index_space": expected_sample["index_space"],
                                "sample_index": expected_sample["sample_index"],
                                "sample_record_sha256": expected_sample[
                                    "record_sha256"
                                ],
                                "sample_identity_sha256": expected_sample[
                                    "identity_sha256"
                                ],
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                        raise

        if len(completed) < len(schedule_rows):
            return {
                "schema_version": REPORT_SCHEMA,
                "status": "partial",
                "protocol_sha256": protocol_digest,
                "completed_rows": len(completed),
                "total_rows": len(schedule_rows),
                "next_row_index": len(completed),
                "provenance_verification": provenance_check,
                "runtime_metadata": dict(runtime_metadata),
                "actual_argv": list(actual_argv or ()),
            }

        final_journal = _read_journal(journal_path)
        actual_start_order = [
            str(event["run_id"])
            for event in final_journal
            if event.get("event") == "started"
        ]
        expected_start_order = [str(row["run_id"]) for row in schedule_rows]
        stats = _statistics(completed)
        invocation_conforms = _invocation_conforms(
            protocol["frozen_run_argv"],
            list(actual_argv or ()),
        )
        row_summaries = [
            {
                "row_index": artifact["row_index"],
                "run_id": artifact["schedule_row"]["run_id"],
                "schedule_label": artifact["schedule_label"],
                "underlying_phase": artifact["underlying_phase"],
                "workflow_wall_ms": artifact["workflow_wall_ms"],
                "row_artifact": str(
                    _row_result_path(results_dir, int(artifact["row_index"]))
                ),
                "row_artifact_sha256": _sha256_file(
                    _row_result_path(results_dir, int(artifact["row_index"]))
                ),
                "phase_output_file": artifact["phase_output_file"],
                "phase_output_sha256": artifact["phase_output_sha256"],
                "trace_file": artifact["trace_audit"]["trace_file"],
                "trace_sha256": artifact["trace_audit"]["trace_sha256"],
                "audit_gates": artifact["trace_audit"]["gates"],
                "verified_sample": artifact["verified_sample"],
                "exit_status": artifact["exit_status"],
            }
            for artifact in completed
        ]
        gates = {
            "protocol_valid": True,
            "configuration_identity": (
                protocol["execution_contract"]["phase_bindings"][CONTROL_LABELS[0]]
                == protocol["execution_contract"]["phase_bindings"][CONTROL_LABELS[1]]
            ),
            "actual_start_order_matches_schedule": (
                actual_start_order == expected_start_order
            ),
            "all_rows_completed": len(completed) == len(schedule_rows),
            "all_trace_audits_passed": all(
                artifact["trace_audit"]["gates"]["passed"] for artifact in completed
            ),
            "all_sample_identities_verified": all(
                artifact["verified_sample"]
                == sample_identity_for_row(protocol, artifact["schedule_row"])
                and artifact["phase_result"].get("verified_sample")
                == artifact["verified_sample"]
                for artifact in completed
            ),
            "minimum_independent_seeds": (
                len(set(protocol["schedule"]["workload_seeds"]))
                >= MIN_INDEPENDENT_SEEDS
            ),
            "precision_ci95_half_width": stats["precision_gate_passed"],
            "paired_label_equivalence": stats["paired_equivalence_gate_passed"],
            "invocation_argv_conformance": invocation_conforms,
            "provenance_verified": bool(provenance_check["passed"]),
            "core_payloads_frozen": bool(provenance_check["core_payloads_frozen"]),
        }
        gates["passed"] = all(gates.values())
        report: dict[str, Any] = {
            "schema_version": REPORT_SCHEMA,
            "status": "completed",
            "protocol_sha256": protocol_digest,
            "configuration_sha256": protocol["configuration_sha256"],
            "frozen_run_argv": protocol["frozen_run_argv"],
            "actual_argv": list(actual_argv or ()),
            "expected_start_order": expected_start_order,
            "actual_start_order": actual_start_order,
            "provenance_verification": provenance_check,
            "runtime_metadata": dict(runtime_metadata),
            "execution_journal": str(journal_path),
            "execution_journal_sha256": _sha256_file(journal_path),
            "rows": row_summaries,
            "statistics": stats,
            "gates": gates,
        }
        report["report_payload_sha256"] = _sha256_object(report)
        _write_json_new(report_path, report)
        return report


def _parse_int_csv(raw: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return values


def _build_dag_argv_from_freeze_args(args: argparse.Namespace) -> list[str]:
    argv = [
        "--model",
        args.model,
        "--tokenizer",
        args.tokenizer or args.model,
        "--dataset",
        args.dataset,
        "--output",
        ROW_OUTPUT_PLACEHOLDER,
        "--vllm-api-profile",
        args.vllm_api_profile,
        "--vllm-source",
        args.vllm_source,
        "--min-subtasks",
        str(args.min_subtasks),
        "--branches",
        str(args.branches),
        "--shared-tokens",
        str(args.shared_tokens),
        "--block-size",
        str(args.block_size),
        "--output-tokens",
        str(args.output_tokens),
        "--prefetch-output-tokens",
        "1",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--num-gpu-blocks-override",
        str(args.num_gpu_blocks_override),
        "--dtype",
        args.dtype,
        "--kv-offloading-size",
        str(args.kv_offloading_size),
        "--native-allowed-offload-labels",
        args.native_allowed_offload_labels,
        "--warmup-runs",
        str(args.warmup_runs),
        "--lifecycle-accounting",
        "--lifecycle-run-id",
        RUN_ID_PLACEHOLDER,
    ]
    if args.load_format:
        argv.extend(("--load-format", args.load_format))
    if args.native_evict_after_store_complete:
        argv.append("--native-evict-after-store-complete")
    return argv


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    freeze = subparsers.add_parser("freeze", help="freeze an executable protocol")
    freeze.add_argument("--protocol", type=Path, required=True)
    freeze.add_argument("--results-dir", type=Path, required=True)
    freeze.add_argument("--model", required=True)
    freeze.add_argument("--tokenizer", default=None)
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--vllm-source", required=True)
    freeze.add_argument("--vllm-api-profile", default="current")
    freeze.add_argument("--sample-indices", type=_parse_int_csv, required=True)
    freeze.add_argument("--randomization-seed", type=int, required=True)
    freeze.add_argument(
        "--sample-selection-rule",
        default=DEFAULT_SAMPLE_SELECTION_RULE,
    )
    freeze.add_argument("--sample-selection-rationale", default=None)
    freeze.add_argument("--min-subtasks", type=int, default=5)
    freeze.add_argument("--branches", type=int, default=2)
    freeze.add_argument("--shared-tokens", type=int, default=256)
    freeze.add_argument("--block-size", type=int, default=16)
    freeze.add_argument("--output-tokens", type=int, default=1)
    freeze.add_argument("--max-model-len", type=int, default=1024)
    freeze.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    freeze.add_argument("--num-gpu-blocks-override", type=int, default=128)
    freeze.add_argument("--dtype", default="bfloat16")
    freeze.add_argument("--load-format", default=None)
    freeze.add_argument("--kv-offloading-size", type=float, default=1.0)
    freeze.add_argument("--native-allowed-offload-labels", default="l1")
    freeze.add_argument("--native-evict-after-store-complete", action="store_true")
    freeze.add_argument("--warmup-runs", type=int, default=0)
    freeze.add_argument(
        "--identity-only-large-artifacts",
        action="store_true",
        help="record model/tokenizer locators as an explicit unfrozen gap",
    )

    run = subparsers.add_parser("run", help="execute or resume a frozen protocol")
    run.add_argument("--protocol", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-rows", type=int, default=None)

    validate = subparsers.add_parser("validate", help="validate a frozen protocol")
    validate.add_argument("--protocol", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "freeze":
        schedule = build_control_schedule(
            sample_indices=args.sample_indices,
            randomization_seed=args.randomization_seed,
        )
        provenance = build_provenance(
            model=args.model,
            tokenizer=args.tokenizer or args.model,
            dataset=args.dataset,
            vllm_source=args.vllm_source,
            hash_large_artifacts=not args.identity_only_large_artifacts,
        )
        sample_selection = build_sample_selection_snapshot(
            dataset=args.dataset,
            sample_indices=args.sample_indices,
            selection_rule=args.sample_selection_rule,
            rationale=args.sample_selection_rationale,
        )
        protocol = build_protocol(
            schedule=schedule,
            dag_policy_argv_template=_build_dag_argv_from_freeze_args(args),
            results_dir=args.results_dir,
            provenance=provenance,
            sample_selection=sample_selection,
            protocol_path=args.protocol,
        )
        freeze_protocol(args.protocol, protocol)
        print(json.dumps({"protocol": str(args.protocol), "gates": {"valid": True}}))
        return 0
    protocol = _read_object(args.protocol)
    if args.command == "validate":
        errors = validate_protocol(protocol)
        print(json.dumps({"valid": not errors, "errors": errors}, indent=2))
        return 0 if not errors else 2
    semantic_args = list(argv) if argv is not None else sys.argv[1:]
    semantic_argv = [
        _absolute_path_without_symlink_resolution(sys.executable),
        "-m",
        MODULE_NAME,
        *semantic_args,
    ]
    report = execute_protocol(
        protocol,
        resume=args.resume,
        max_rows=args.max_rows,
        actual_argv=semantic_argv,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report.get("status") == "partial":
        return 0
    return 0 if report["gates"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
