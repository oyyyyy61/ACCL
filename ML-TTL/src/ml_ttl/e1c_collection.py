"""Single-GPU collection orchestration for measured SWE-Bench E1 traces."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, TextIO

from ml_ttl.e1_trace import (
    classify_bash_action,
    extract_scheduler_bundle_events,
    summarize_events,
    write_canonical_events,
)


COLLECTION_CONFIG_SCHEMA = "ml_ttl_e1c_collection_config_v1"
COLLECTION_CONFIG_SCHEMA_V2 = "ml_ttl_e1c_collection_config_v2"
COLLECTION_CONFIG_SCHEMA_V3 = "ml_ttl_e1c_collection_config_v3"
COLLECTION_RESULT_SCHEMA = "ml_ttl_e1c_collection_result_v1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class CollectionError(RuntimeError):
    """Raised when a collection invariant or external process fails."""


@dataclass(frozen=True)
class SelectedInstance:
    """One frozen task selection with a globally stable job ID."""

    instance_id: str
    repo: str
    source_index: int
    job_id: int
    source_sha256: str
    record: dict[str, Any]


@dataclass(frozen=True)
class CollectionPaths:
    """Raw-data and result paths for one immutable E1c run."""

    raw_run: Path
    result_run: Path

    @property
    def dataset_dir(self) -> Path:
        return self.raw_run / "dataset"

    @property
    def server_dir(self) -> Path:
        return self.raw_run / "server"

    @property
    def trajectory_dir(self) -> Path:
        return self.raw_run / "trajectories"

    @property
    def log_dir(self) -> Path:
        return self.raw_run / "logs"

    @property
    def canonical_dir(self) -> Path:
        return self.raw_run / "canonical"


def load_collection_config(path: Path) -> dict[str, Any]:
    """Load and validate a single-GPU E1c collection configuration.

    Args:
        path: JSON configuration path.

    Returns:
        Validated configuration dictionary.

    Raises:
        ValueError: If the schema or single-GPU safety limits are invalid.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    schema_version = config.get("schema_version")
    if schema_version not in {
        COLLECTION_CONFIG_SCHEMA,
        COLLECTION_CONFIG_SCHEMA_V2,
        COLLECTION_CONFIG_SCHEMA_V3,
    }:
        raise ValueError("unsupported E1c collection config schema")
    required = {
        "run_id",
        "stage",
        "source_id",
        "paths",
        "selection",
        "runtime",
        "server",
        "agent",
        "integrity",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1c config keys: {missing}")
    run_id = str(config["run_id"])
    if not run_id or not all(
        character.isalnum() or character in "_-" for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    stage = str(config["stage"])
    stage_limits = {"smoke": 1, "canary": 5, "pilot": 30, "main": 225}
    if stage not in stage_limits:
        raise ValueError(f"unsupported E1c stage: {stage}")
    instance_ids = list(config["selection"].get("instance_ids", []))
    if not instance_ids or len(instance_ids) != len(set(instance_ids)):
        raise ValueError("selection.instance_ids must be non-empty and unique")
    if len(instance_ids) > stage_limits[stage]:
        raise ValueError(f"{stage} is limited to {stage_limits[stage]} tasks")
    runtime = config["runtime"]
    if int(runtime.get("gpu_count", 0)) != 1:
        raise ValueError("E1c is restricted to one GPU")
    workers = int(runtime.get("workers", 0))
    worker_limits = {"smoke": 1, "canary": 1, "pilot": 4, "main": 12}
    if workers < 1 or workers > worker_limits[stage]:
        raise ValueError(
            f"{stage} workers must be in [1, {worker_limits[stage]}]"
        )
    server = config["server"]
    if int(server.get("tensor_parallel_size", 0)) != 1:
        raise ValueError("tensor_parallel_size must be one")
    if not 0.5 <= float(server["gpu_memory_utilization"]) <= 0.9:
        raise ValueError("gpu_memory_utilization must be within [0.5, 0.9]")
    if int(server["max_num_seqs"]) > 12:
        raise ValueError("single-GPU max_num_seqs cannot exceed 12")
    if int(config["agent"]["model_retry_attempts"]) != 1:
        raise ValueError("E1c requires exactly one model attempt")
    integrity = config["integrity"]
    if schema_version == COLLECTION_CONFIG_SCHEMA:
        integrity.setdefault("expected_task_count", len(instance_ids))
        integrity.setdefault("min_repo_count", 1)
        integrity.setdefault("min_reuse_events_per_program", 1)
        integrity.setdefault(
            "allowed_exit_statuses", ["Submitted", "LimitsExceeded"]
        )
        integrity.setdefault("max_context_failures", 0)
        integrity.setdefault("max_oom_failures", 0)
        integrity.setdefault("max_job_or_model_timeouts", 0)
        integrity.setdefault("max_unclassified_failures", 0)
        runtime.setdefault(
            "minimum_free_docker_gib", runtime["minimum_free_disk_gib"]
        )
    else:
        required_integrity = {
            "expected_task_count",
            "min_repo_count",
            "min_reuse_events_per_program",
            "allowed_exit_statuses",
            "max_context_failures",
            "max_oom_failures",
            "max_job_or_model_timeouts",
            "max_unclassified_failures",
        }
        missing_integrity = sorted(required_integrity - integrity.keys())
        if missing_integrity:
            raise ValueError(
                f"missing E1c v2 integrity keys: {missing_integrity}"
            )
        if "minimum_free_docker_gib" not in runtime:
            raise ValueError(
                "missing E1c v2 runtime key: minimum_free_docker_gib"
            )
    action_integrity_defaults = {
        "min_valid_actions_per_program": 3,
        "max_truncated_no_action_fraction": (
            0.10 if stage == "canary" else 1.0
        ),
        "max_invalid_action_fraction_per_program": 0.20,
        "max_malformed_no_action_responses": 0,
        "max_multiple_action_responses": 0,
        "max_unclassified_action_responses": 0,
    }
    if schema_version in {COLLECTION_CONFIG_SCHEMA, COLLECTION_CONFIG_SCHEMA_V2}:
        for field, value in action_integrity_defaults.items():
            integrity.setdefault(field, value)
    else:
        missing_action_integrity = sorted(
            action_integrity_defaults.keys() - integrity.keys()
        )
        if missing_action_integrity:
            raise ValueError(
                "missing E1c v3 action integrity keys: "
                f"{missing_action_integrity}"
            )
    expected_task_count = int(integrity.get("expected_task_count", 0))
    if expected_task_count != len(instance_ids):
        raise ValueError(
            "integrity.expected_task_count must equal the selected task count"
        )
    exact_stage_sizes = {"smoke": 1, "canary": 5}
    if stage in exact_stage_sizes and expected_task_count != exact_stage_sizes[stage]:
        raise ValueError(
            f"{stage} requires exactly {exact_stage_sizes[stage]} tasks"
        )
    min_repo_count = int(integrity.get("min_repo_count", 0))
    if min_repo_count < 1 or min_repo_count > expected_task_count:
        raise ValueError(
            "integrity.min_repo_count must be within the selected task count"
        )
    min_reuse_per_program = int(
        integrity.get("min_reuse_events_per_program", 0)
    )
    if min_reuse_per_program < 1:
        raise ValueError(
            "integrity.min_reuse_events_per_program must be positive"
        )
    min_reuse_events = int(integrity.get("min_reuse_events", 0))
    if min_reuse_events < expected_task_count * min_reuse_per_program:
        raise ValueError(
            "integrity.min_reuse_events is below the per-program minimum"
        )
    step_limit = int(config["agent"].get("step_limit", 0))
    if step_limit <= min_reuse_per_program:
        raise ValueError(
            "agent.step_limit must exceed min_reuse_events_per_program"
        )
    min_valid_actions = int(integrity["min_valid_actions_per_program"])
    if min_valid_actions < min_reuse_per_program + 1:
        raise ValueError(
            "min_valid_actions_per_program must cover the reuse minimum"
        )
    if min_valid_actions > step_limit:
        raise ValueError(
            "min_valid_actions_per_program cannot exceed agent.step_limit"
        )
    for field in (
        "max_truncated_no_action_fraction",
        "max_invalid_action_fraction_per_program",
    ):
        value = float(integrity[field])
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"integrity.{field} must be within [0, 1]")
    for field in (
        "max_malformed_no_action_responses",
        "max_multiple_action_responses",
        "max_unclassified_action_responses",
    ):
        if int(integrity[field]) != 0:
            raise ValueError(f"integrity.{field} must be zero")
    allowed_statuses = integrity.get("allowed_exit_statuses", [])
    if not isinstance(allowed_statuses, list) or not allowed_statuses:
        raise ValueError("integrity.allowed_exit_statuses must be non-empty")
    supported_statuses = {"Submitted", "LimitsExceeded"}
    if set(map(str, allowed_statuses)) - supported_statuses:
        raise ValueError(
            "integrity.allowed_exit_statuses contains unsupported statuses"
        )
    for field in (
        "max_context_failures",
        "max_oom_failures",
        "max_job_or_model_timeouts",
        "max_unclassified_failures",
    ):
        if int(integrity.get(field, -1)) != 0:
            raise ValueError(f"integrity.{field} must be zero")
    if not bool(integrity.get("require_exact_request_join", False)):
        raise ValueError("E1c requires exact request-ID joins")
    if not bool(integrity.get("require_zero_mismatch", False)):
        raise ValueError("E1c requires zero trace mismatches")
    timeout_fields = (
        "docker_pull_timeout_s",
        "server_start_timeout_s",
        "workload_timeout_s",
        "server_shutdown_timeout_s",
    )
    for field in timeout_fields:
        value = float(runtime[field])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"runtime.{field} must be positive and finite")
    job_timeout_s = float(config["agent"]["job_timeout_s"])
    if not math.isfinite(job_timeout_s) or job_timeout_s <= 0:
        raise ValueError("agent.job_timeout_s must be positive and finite")
    for field in (
        "max_preflight_gpu_memory_used_mib",
        "max_preflight_gpu_utilization_pct",
    ):
        value = float(runtime[field])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"runtime.{field} must be non-negative and finite")
    return config


def select_instances(
    metadata_path: Path, instance_ids: Iterable[str]
) -> tuple[SelectedInstance, ...]:
    """Select local SWE-Bench rows and freeze source-index job IDs.

    Args:
        metadata_path: Local SWE-Bench JSON Lines path.
        instance_ids: Ordered instance IDs requested by the config.

    Returns:
        Selected records in the requested order.

    Raises:
        ValueError: If metadata is duplicated or an instance is missing.
    """
    requested = list(instance_ids)
    requested_set = set(requested)
    found: dict[str, SelectedInstance] = {}
    with metadata_path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            record = json.loads(line)
            instance_id = str(record["instance_id"])
            if instance_id not in requested_set:
                continue
            if instance_id in found:
                raise ValueError(f"duplicate SWE-Bench instance: {instance_id}")
            found[instance_id] = SelectedInstance(
                instance_id=instance_id,
                repo=str(record["repo"]),
                source_index=source_index,
                job_id=source_index + 1,
                source_sha256=hashlib.sha256(
                    line.encode("utf-8")
                ).hexdigest(),
                record=record,
            )
    missing = [instance_id for instance_id in requested if instance_id not in found]
    if missing:
        raise ValueError(f"missing SWE-Bench instances: {missing}")
    return tuple(found[instance_id] for instance_id in requested)


def docker_image_name(instance_id: str) -> str:
    """Return mini-swe-agent's canonical SWE-Bench image name."""
    compatible = instance_id.replace("__", "_1776_")
    return (
        "docker.io/swebench/sweb.eval.x86_64."
        f"{compatible}:latest"
    ).lower()


def build_server_command(config: dict[str, Any]) -> list[str]:
    """Build the bounded one-GPU Continuum server command."""
    paths = config["paths"]
    server = config["server"]
    command = [
        str(_resolve_path(paths["vllm_executable"])),
        "serve",
        str(_resolve_path(paths["model_path"])),
        "--scheduling-policy",
        str(server["scheduling_policy"]),
        "--tensor-parallel-size",
        str(server["tensor_parallel_size"]),
        "--port",
        str(config["runtime"]["port"]),
        "--dtype",
        str(server["dtype"]),
        "--gpu-memory-utilization",
        str(server["gpu_memory_utilization"]),
        "--max-model-len",
        str(server["max_model_len"]),
        "--max-num-seqs",
        str(server["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(server["max_num_batched_tokens"]),
        "--generation-config",
        "vllm",
    ]
    if server.get("enable_prefix_caching", False):
        command.append("--enable-prefix-caching")
    if server.get("enforce_eager", False):
        command.append("--enforce-eager")
    return command


def build_workload_command(
    config: dict[str, Any], paths: CollectionPaths
) -> list[str]:
    """Build the mini-swe-agent command over the frozen local subset."""
    configured_paths = config["paths"]
    agent = config["agent"]
    command = [
        str(_resolve_path(configured_paths["mini_extra_executable"])),
        "swebench",
        "--config",
        str(_resolve_path(configured_paths["agent_config_path"])),
        "--subset",
        str(paths.dataset_dir),
        "--split",
        "train",
        "--output",
        str(paths.trajectory_dir),
        "--workers",
        str(config["runtime"]["workers"]),
        "--model-class",
        "vllm",
        "--model",
        str(_resolve_path(configured_paths["model_path"])),
        "--port",
        str(config["runtime"]["port"]),
        "--step-limit",
        str(agent["step_limit"]),
        "--job-timeout",
        str(agent["job_timeout_s"]),
        "--max-completion-tokens",
        str(agent["max_completion_tokens"]),
        "--arrival-seed",
        str(agent["arrival_seed"]),
    ]
    if agent.get("arrival_mode") == "poisson":
        command.extend(["--use-jps", "--jps", str(agent["jps"])])
    return command


def _verify_main_freeze_binding(
    config: dict[str, Any], config_path: Path
) -> dict[str, Any]:
    """Fail closed unless a main config exactly matches its v2 freeze."""
    from ml_ttl.e1c_main_freeze import (  # Local import avoids a module cycle.
        MainFreezeError,
        verify_main_freeze,
    )

    configured_path = Path(config_path).resolve()
    if not configured_path.is_file():
        raise CollectionError(f"main config is missing: {configured_path}")
    selection = config.get("selection")
    if not isinstance(selection, dict):
        raise CollectionError("main config selection is missing")
    manifest_value = selection.get("selection_manifest")
    if not manifest_value:
        raise CollectionError("main config does not name its freeze manifest")
    manifest_path = _resolve_path(manifest_value).resolve()
    sidecar_path = manifest_path.with_name("selection_manifest.sha256")
    if not manifest_path.is_file() or not sidecar_path.is_file():
        raise CollectionError("main freeze manifest or sidecar is missing")
    expected_sidecar = (
        f"{_sha256(manifest_path)}  selection_manifest.json\n"
    )
    if sidecar_path.read_text(encoding="ascii") != expected_sidecar:
        raise CollectionError("main freeze manifest sidecar hash mismatch")
    try:
        manifest = verify_main_freeze(manifest_path.parent)
    except (MainFreezeError, OSError, KeyError, TypeError, ValueError) as error:
        raise CollectionError(f"main freeze verification failed: {error}") from error

    outputs = manifest.get("outputs")
    if not isinstance(outputs, list):
        raise CollectionError("main freeze config outputs are missing")
    matching_outputs = [
        entry
        for entry in outputs
        if (manifest_path.parent / str(entry.get("path") or "")).resolve()
        == configured_path
    ]
    if len(matching_outputs) != 1:
        raise CollectionError("main config is not an exact freeze output")
    if matching_outputs[0].get("sha256") != _sha256(configured_path):
        raise CollectionError("main config hash differs from freeze manifest")

    payload = manifest.get("selection_payload")
    if not isinstance(payload, dict):
        raise CollectionError("main selection payload is missing")
    shard_index = selection.get("acquisition_shard_index")
    shard_id = selection.get("acquisition_shard_id")
    shards = payload.get("acquisition_shards")
    if not isinstance(shards, list):
        raise CollectionError("main acquisition shard records are missing")
    matching_shards = [
        shard
        for shard in shards
        if shard.get("acquisition_shard_index") == shard_index
        and shard.get("acquisition_shard_id") == shard_id
    ]
    if len(matching_shards) != 1:
        raise CollectionError("main config shard identity differs from freeze")
    shard = matching_shards[0]
    if shard.get("analysis_block_index") != selection.get(
        "analysis_block_index"
    ) or shard.get("analysis_block_id") != selection.get("analysis_block_id"):
        raise CollectionError("main config analysis block differs from freeze")
    payload_tasks = shard.get("tasks")
    configured_tasks = selection.get("tasks")
    if not isinstance(payload_tasks, list) or not isinstance(configured_tasks, list):
        raise CollectionError("main planned task records are missing")
    fields = (
        "instance_id",
        "repo",
        "created_at",
        "planned_split",
        "within_repo_split_rank",
        "acquisition_shard_index",
        "analysis_block_index",
        "execution_slot",
    )
    expected_tasks = [
        {field: task.get(field) for field in fields} for task in payload_tasks
    ]
    if configured_tasks != expected_tasks:
        raise CollectionError("main planned task records differ from freeze")
    instance_ids = list(map(str, selection.get("instance_ids", [])))
    if instance_ids != [str(task["instance_id"]) for task in expected_tasks]:
        raise CollectionError("main task order differs from frozen shard")
    if any(
        task["planned_split"] not in {"train", "validation", "test"}
        for task in expected_tasks
    ):
        raise CollectionError("main planned split value is invalid")

    hash_pairs = {
        "selection_payload_sha256": manifest.get("selection_payload_sha256"),
        "allowed_field_projection_sha256": payload.get(
            "metadata_projection_sha256"
        ),
        "promotion_decision": payload.get("promotion_decision"),
    }
    for field, expected in hash_pairs.items():
        if selection.get(field) != expected:
            raise CollectionError(f"main {field} differs from freeze")
    promotion = manifest.get("promotion", {})
    if selection.get("promotion_decision") != promotion.get("decision"):
        raise CollectionError("main promotion decision is inconsistent")
    inputs = manifest.get("input_artifacts")
    if not isinstance(inputs, list):
        raise CollectionError("main freeze input artifacts are missing")
    by_label = {str(entry.get("label")): entry for entry in inputs}
    if len(by_label) != len(inputs):
        raise CollectionError("main freeze input artifact labels are duplicated")
    declared_inputs = {
        "freeze_spec_sha256": "freeze_spec",
        "promotion_sha256": "promotion",
    }
    for field, label in declared_inputs.items():
        entry = by_label.get(label)
        if not isinstance(entry, dict) or selection.get(field) != entry.get("sha256"):
            raise CollectionError(f"main {field} differs from frozen input")
    required_roles = {
        "generator_module",
        "generator_cli",
        "promotion_module",
        "collector_module",
        "trace_module",
        "evaluator_module",
        "agent_config",
    }
    for role in required_roles:
        if f"preregistered_{role}" not in by_label:
            raise CollectionError(f"main freeze dependency is missing: {role}")
    agent_entry = by_label["preregistered_agent_config"]
    if Path(str(config["paths"]["agent_config_path"])).resolve() != Path(
        str(agent_entry["path"])
    ).resolve():
        raise CollectionError("main agent config path differs from preregistration")
    spec_path = Path(str(by_label["freeze_spec"]["path"]))
    freeze_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    template = freeze_spec.get("collection_template", {})
    if config.get("data_generating_process") != template.get(
        "data_generating_process"
    ):
        raise CollectionError("main data-generating process differs from freeze")
    return {
        "verified": True,
        "selection_manifest": str(manifest_path),
        "selection_manifest_sha256": _sha256(manifest_path),
        "selection_manifest_sidecar": str(sidecar_path),
        "config_path": str(configured_path),
        "config_sha256": _sha256(configured_path),
        "planned_tasks": expected_tasks,
        "provenance_paths": [str(manifest_path), str(sidecar_path)],
    }


def preflight_collection(
    config: dict[str, Any],
    raw_root: Path | None = None,
    results_root: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Inspect local prerequisites without creating a run directory."""
    main_binding = None
    if config["stage"] == "main":
        if config_path is None:
            raise CollectionError("main preflight requires the config path")
        main_binding = _verify_main_freeze_binding(config, config_path)
    configured_paths = config["paths"]
    metadata_path = _resolve_path(configured_paths["metadata_path"])
    selected = select_instances(
        metadata_path, config["selection"]["instance_ids"]
    )
    model_path = _resolve_path(configured_paths["model_path"])
    continuum_root = _resolve_path(configured_paths["continuum_root"])
    required_paths = {
        "metadata": metadata_path,
        "model_config": model_path / "config.json",
        "model_index": model_path / "model.safetensors.index.json",
        "continuum_root": continuum_root,
        "vllm_executable": _resolve_path(
            configured_paths["vllm_executable"]
        ),
        "mini_extra_executable": _resolve_path(
            configured_paths["mini_extra_executable"]
        ),
        "agent_config": _resolve_path(configured_paths["agent_config_path"]),
    }
    path_checks = {
        name: path.is_dir() if name == "continuum_root" else path.is_file()
        for name, path in required_paths.items()
    }
    raw_target = raw_root or PROJECT_ROOT / "data" / "e1" / "swebench_real"
    results_target = results_root or PROJECT_ROOT / "results" / "e1c"
    raw_free_gib = _free_disk_gib(raw_target)
    results_free_gib = _free_disk_gib(results_target)
    port = int(config["runtime"]["port"])
    port_available = _port_available(port)
    gpu = _run_capture(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    docker = _run_capture(
        ["docker", "info", "--format", "{{.ID}}|{{.DockerRootDir}}"]
    )
    docker_fields = docker["stdout"].strip().split("|", maxsplit=1)
    docker_root = (
        Path(docker_fields[1])
        if docker["returncode"] == 0 and len(docker_fields) == 2
        else None
    )
    docker_free_gib = (
        _free_disk_gib(docker_root) if docker_root is not None else None
    )
    images = []
    for instance in selected:
        image_name = docker_image_name(instance.instance_id)
        inspect = _run_capture(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image_name]
        )
        images.append(
            {
                "instance_id": instance.instance_id,
                "image": image_name,
                "available": inspect["returncode"] == 0,
                "image_id": inspect["stdout"].strip() or None,
            }
        )
    minimum_free_gib = float(config["runtime"]["minimum_free_disk_gib"])
    minimum_free_docker_gib = float(
        config["runtime"]["minimum_free_docker_gib"]
    )
    configured_gpu_index = str(config["runtime"]["gpu_index"])
    selected_gpu = _selected_gpu_state(gpu["stdout"], configured_gpu_index)
    gpu_idle = bool(
        selected_gpu
        and selected_gpu["memory_used_mib"]
        <= float(config["runtime"]["max_preflight_gpu_memory_used_mib"])
        and selected_gpu["utilization_pct"]
        <= float(config["runtime"]["max_preflight_gpu_utilization_pct"])
    )
    checks = {
        **{f"path_{name}": value for name, value in path_checks.items()},
        "single_gpu_config": int(config["runtime"]["gpu_count"]) == 1,
        "metadata_selection_complete": len(selected)
        == len(config["selection"]["instance_ids"]),
        "raw_disk_headroom": raw_free_gib >= minimum_free_gib,
        "results_disk_headroom": results_free_gib >= minimum_free_gib,
        "docker_root_resolved": docker_root is not None,
        "docker_disk_headroom": (
            docker_free_gib is not None
            and docker_free_gib >= minimum_free_docker_gib
        ),
        "metadata_repo_diversity": (
            len({item.repo for item in selected})
            >= int(config["integrity"]["min_repo_count"])
        ),
        "port_available": port_available,
        "nvidia_smi_available": gpu["returncode"] == 0,
        "configured_gpu_index_available": selected_gpu is not None,
        "gpu_idle_for_exclusive_run": gpu_idle,
        "docker_available": docker["returncode"] == 0,
    }
    hard_checks = all(checks.values())
    missing_images = [item["image"] for item in images if not item["available"]]
    image_ready = not missing_images or bool(
        config["runtime"].get("pull_missing_images", False)
    )
    return {
        "schema_version": "ml_ttl_e1c_preflight_v1",
        "run_id": config["run_id"],
        "stage": config["stage"],
        "checks": checks,
        "passed": hard_checks and image_ready,
        "missing_images": missing_images,
        "images": images,
        "free_disk_gib": {
            "raw_root": raw_free_gib,
            "results_root": results_free_gib,
            "docker_root": docker_free_gib,
        },
        "docker_root": None if docker_root is None else str(docker_root),
        "gpu_query": gpu,
        "selected_gpu": selected_gpu,
        "docker_query": docker,
        "selected_instances": [
            {
                "instance_id": item.instance_id,
                "repo": item.repo,
                "source_index": item.source_index,
                "job_id": item.job_id,
            }
            for item in selected
        ],
        "main_freeze_binding": main_binding,
        "commands": {
            "server": shlex.join(build_server_command(config)),
            "workload": shlex.join(
                build_workload_command(
                    config,
                    CollectionPaths(Path("<raw_run>"), Path("<result_run>")),
                )
            ),
        },
    }


def execute_collection(
    config_path: Path,
    raw_root: Path,
    results_root: Path,
    command: str,
    source_paths: Iterable[Path],
) -> tuple[CollectionPaths, dict[str, Any]]:
    """Run one immutable E1c collection with no automatic retry.

    Args:
        config_path: Validated collection configuration.
        raw_root: Root for raw trajectories and scheduler traces.
        results_root: Root for audit summaries and reports.
        command: Exact launcher command for provenance.
        source_paths: Code and protocol files to hash.

    Returns:
        Run paths and final result dictionary.

    Raises:
        CollectionError: If preflight or an external process fails.
        FileExistsError: If either immutable run directory already exists.
    """
    config = load_collection_config(config_path)
    source_paths_tuple = tuple(source_paths)
    metadata_path = _resolve_path(config["paths"]["metadata_path"])
    preflight = preflight_collection(
        config,
        raw_root,
        results_root,
        config_path=config_path,
    )
    binding = preflight.get("main_freeze_binding") or {}
    source_paths_tuple += tuple(
        Path(path) for path in binding.get("provenance_paths", [])
    )
    if not preflight["passed"]:
        failed = [name for name, passed in preflight["checks"].items() if not passed]
        if preflight["missing_images"]:
            failed.append("docker_images_available")
        raise CollectionError(f"E1c preflight failed: {failed}")
    paths = CollectionPaths(
        raw_run=raw_root.resolve() / str(config["run_id"]),
        result_run=results_root.resolve() / str(config["run_id"]),
    )
    if paths.raw_run.exists() or paths.result_run.exists():
        raise FileExistsError(
            "refusing to overwrite E1c run: "
            f"{paths.raw_run} or {paths.result_run}"
        )
    _create_run_directories(paths)
    status: dict[str, Any] = {
        "schema_version": COLLECTION_RESULT_SCHEMA,
        "run_id": config["run_id"],
        "stage": config["stage"],
        "decision": "RUNNING",
        "started_at_utc": datetime.now(UTC).isoformat(),
    }
    _write_json(paths.result_run / "summary" / "status.json", status)

    selected: tuple[SelectedInstance, ...] = ()
    server_process: subprocess.Popen[str] | None = None
    workload_process: subprocess.Popen[str] | None = None
    docker_pull_processes: list[subprocess.Popen[str]] = []
    server_log: TextIO | None = None
    workload_log: TextIO | None = None
    docker_images = tuple(dict(item) for item in preflight["images"])
    try:
        active_error: BaseException | None = None
        try:
            selected = select_instances(
                metadata_path,
                config["selection"]["instance_ids"],
            )
            _stage_dataset(
                paths,
                selected,
                planned_tasks=binding.get("planned_tasks"),
            )
            resolved = {
                **config,
                "executed_at_utc": datetime.now(UTC).isoformat(),
                "command": command,
                "raw_run": str(paths.raw_run),
                "result_run": str(paths.result_run),
            }
            _write_json(paths.raw_run / "config" / "resolved.json", resolved)
            _write_json(
                paths.result_run / "summary" / "preflight.json", preflight
            )
            docker_images = tuple(
                _pull_missing_images(
                    config,
                    preflight,
                    paths.log_dir,
                    docker_pull_processes,
                )
            )
            _write_json(
                paths.result_run / "summary" / "preflight.json", preflight
            )
            _write_json(
                paths.result_run / "env" / "docker_images.json",
                {
                    "schema_version": "ml_ttl_e1c_docker_images_v1",
                    "images": list(docker_images),
                },
            )
            server_log = (paths.log_dir / "server.log").open(
                "w", encoding="utf-8"
            )
            server_process = subprocess.Popen(
                build_server_command(config),
                cwd=_resolve_path(config["paths"]["continuum_root"]),
                env=_server_environment(config, paths),
                stdout=server_log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            _wait_for_server(config, server_process)
            workload_log = (paths.log_dir / "workload.log").open(
                "w", encoding="utf-8"
            )
            workload_process = subprocess.Popen(
                build_workload_command(config, paths),
                cwd=_resolve_path(config["paths"]["continuum_root"]),
                env=_workload_environment(config),
                stdout=workload_log,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            workload_code = _wait_with_hard_timeout(
                workload_process,
                float(config["runtime"]["workload_timeout_s"]),
                "mini-swe-agent workload",
            )
            if workload_code != 0:
                raise CollectionError(
                    f"mini-swe-agent exited with status {workload_code}"
                )
            _stop_server(server_process, config)
            server_process = None
            if server_log is not None:
                server_log.flush()
            scheduler_path = paths.server_dir / "scheduler_timestamps"
            if not scheduler_path.is_file():
                raise CollectionError(
                    "graceful shutdown did not write timestamps"
                )
            _verify_docker_images_unchanged(docker_images)
            result = _audit_collection(config, paths, selected)
            if config["stage"] == "main":
                final_binding = _verify_main_freeze_binding(config, config_path)
                for field in (
                    "selection_manifest_sha256",
                    "config_sha256",
                ):
                    if final_binding[field] != binding[field]:
                        raise CollectionError(
                            "main freeze binding changed during collection: "
                            f"{field}"
                        )
            status.update(result)
            status["finished_at_utc"] = datetime.now(UTC).isoformat()
        except BaseException as error:
            active_error = error
            raise
        finally:
            cleanup_errors: list[BaseException] = []
            if workload_process is not None:
                try:
                    _bounded_stop_process_group(
                        workload_process,
                        label="mini-swe-agent workload",
                        initial_signal=signal.SIGINT,
                        graceful_timeout_s=60,
                        kill_timeout_s=30,
                    )
                except BaseException as error:
                    cleanup_errors.append(error)
            for process in reversed(docker_pull_processes):
                try:
                    _bounded_stop_process_group(
                        process,
                        label="docker pull",
                        initial_signal=signal.SIGINT,
                        graceful_timeout_s=60,
                        kill_timeout_s=30,
                    )
                except BaseException as error:
                    cleanup_errors.append(error)
            if server_process is not None:
                try:
                    _stop_server(server_process, config)
                except BaseException as error:
                    cleanup_errors.append(error)
            for log in (workload_log, server_log):
                if log is not None:
                    try:
                        log.close()
                    except BaseException as error:
                        cleanup_errors.append(error)
            if cleanup_errors:
                if active_error is not None:
                    for cleanup_error in cleanup_errors:
                        active_error.add_note(
                            "cleanup failed: "
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                else:
                    first_cleanup_error = cleanup_errors[0]
                    for cleanup_error in cleanup_errors[1:]:
                        first_cleanup_error.add_note(
                            "additional cleanup failure: "
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                    raise first_cleanup_error

        _persist_run_artifacts(
            paths,
            status,
            config_path,
            source_paths_tuple,
            metadata_path,
            docker_images,
        )
    except BaseException as error:
        status.update(
            {
                "decision": "COLLECTION_FAILED",
                "error_type": type(error).__name__,
                "error": str(error),
                "finished_at_utc": datetime.now(UTC).isoformat(),
            }
        )
        try:
            _write_json(
                paths.result_run / "summary" / "preflight.json", preflight
            )
        except BaseException as preflight_error:
            error.add_note(
                "failure preflight persistence failed: "
                f"{type(preflight_error).__name__}: {preflight_error}"
            )
        try:
            _persist_run_artifacts(
                paths,
                status,
                config_path,
                source_paths_tuple,
                metadata_path,
                docker_images,
            )
        except BaseException as artifact_error:
            error.add_note(
                "failure artifact persistence failed: "
                f"{type(artifact_error).__name__}: {artifact_error}"
            )
        raise
    return paths, status


def _create_run_directories(paths: CollectionPaths) -> None:
    for directory in (
        paths.raw_run / "config",
        paths.dataset_dir,
        paths.server_dir,
        paths.trajectory_dir,
        paths.log_dir,
        paths.canonical_dir,
        paths.result_run / "summary",
        paths.result_run / "report",
        paths.result_run / "hashes",
        paths.result_run / "env",
    ):
        directory.mkdir(parents=True, exist_ok=False)


def _stage_dataset(
    paths: CollectionPaths,
    selected: tuple[SelectedInstance, ...],
    planned_tasks: list[dict[str, Any]] | None = None,
) -> None:
    planned_by_id = {
        str(item["instance_id"]): item for item in (planned_tasks or [])
    }
    if planned_tasks is not None and set(planned_by_id) != {
        item.instance_id for item in selected
    }:
        raise CollectionError("main planned task set differs from selected metadata")
    dataset_path = paths.dataset_dir / "train.jsonl"
    with dataset_path.open("w", encoding="utf-8") as handle:
        for item in selected:
            record = {
                **item.record,
                "e1c_job_id": item.job_id,
                "e1c_source_index": item.source_index,
            }
            if item.instance_id in planned_by_id:
                record["e1c_planned_split"] = planned_by_id[item.instance_id][
                    "planned_split"
                ]
            handle.write(json.dumps(record, ensure_ascii=True, sort_keys=True))
            handle.write("\n")
    _write_json(
        paths.dataset_dir / "selection_manifest.json",
        {
            "schema_version": "ml_ttl_e1c_selection_v1",
            "instances": [
                {
                    "instance_id": item.instance_id,
                    "repo": item.repo,
                    "source_index": item.source_index,
                    "job_id": item.job_id,
                    "source_sha256": item.source_sha256,
                    "docker_image": docker_image_name(item.instance_id),
                    **(
                        {
                            "planned_split": planned_by_id[item.instance_id][
                                "planned_split"
                            ],
                            "within_repo_split_rank": planned_by_id[
                                item.instance_id
                            ]["within_repo_split_rank"],
                            "acquisition_shard_index": planned_by_id[
                                item.instance_id
                            ]["acquisition_shard_index"],
                            "analysis_block_index": planned_by_id[
                                item.instance_id
                            ]["analysis_block_index"],
                            "execution_slot": planned_by_id[item.instance_id][
                                "execution_slot"
                            ],
                        }
                        if item.instance_id in planned_by_id
                        else {}
                    ),
                }
                for item in selected
            ],
        },
    )


def _pull_missing_images(
    config: dict[str, Any],
    preflight: dict[str, Any],
    log_dir: Path,
    tracked_processes: list[subprocess.Popen[str]],
) -> list[dict[str, Any]]:
    missing = list(preflight["missing_images"])
    if missing and not config["runtime"].get("pull_missing_images", False):
        raise CollectionError(f"missing Docker images: {missing}")
    timeout_s = float(config["runtime"]["docker_pull_timeout_s"])
    minimum_free_gib = float(config["runtime"]["minimum_free_docker_gib"])
    docker_root_value = preflight.get("docker_root")
    docker_root = (
        Path(str(docker_root_value))
        if docker_root_value is not None
        else None
    )
    pull_headroom_checks: list[dict[str, Any]] = []
    preflight["docker_pull_headroom_checks"] = pull_headroom_checks
    preflight["checks"]["docker_incremental_pull_headroom"] = True
    if missing:
        with (log_dir / "docker_pull.log").open(
            "w", encoding="utf-8"
        ) as log:
            for completed, image in enumerate(missing, start=1):
                process = subprocess.Popen(
                    ["docker", "pull", image],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                tracked_processes.append(process)
                code = _wait_with_hard_timeout(
                    process, timeout_s, f"docker pull {image}"
                )
                if code != 0:
                    raise CollectionError(
                        f"docker pull failed for {image} with status {code}"
                    )
                free_gib = (
                    _free_disk_gib(docker_root)
                    if docker_root is not None
                    else None
                )
                passed = bool(
                    free_gib is not None and free_gib >= minimum_free_gib
                )
                pull_headroom_checks.append(
                    {
                        "completed_missing_images": completed,
                        "total_missing_images": len(missing),
                        "image": image,
                        "docker_free_gib": free_gib,
                        "minimum_free_docker_gib": minimum_free_gib,
                        "passed": passed,
                    }
                )
                preflight["docker_free_gib_after_last_pull"] = free_gib
                if not passed:
                    preflight["checks"][
                        "docker_incremental_pull_headroom"
                    ] = False
                    raise CollectionError(
                        "Docker root disk headroom fell below the incremental "
                        f"pull minimum after {completed}/{len(missing)} images: "
                        f"free={_format_gib(free_gib)}, "
                        f"minimum={minimum_free_gib:.3f} GiB"
                    )

    resolved = []
    for item in preflight["images"]:
        inspect = _run_capture(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                str(item["image"]),
            ]
        )
        image_id = inspect["stdout"].strip() or None
        resolved.append(
            {
                "instance_id": item["instance_id"],
                "image": item["image"],
                "available": inspect["returncode"] == 0
                and image_id is not None,
                "image_id": image_id,
                "inspect_returncode": inspect["returncode"],
                "inspect_stderr": inspect["stderr"],
            }
        )
    unavailable = [item["image"] for item in resolved if not item["available"]]
    if unavailable:
        raise CollectionError(
            f"Docker images unavailable after pull: {unavailable}"
        )
    docker_free_gib = (
        _free_disk_gib(docker_root)
        if docker_root is not None
        else None
    )
    post_pull_ok = bool(
        docker_free_gib is not None and docker_free_gib >= minimum_free_gib
    )
    preflight["docker_free_gib_after_pull"] = docker_free_gib
    preflight["checks"]["docker_post_pull_headroom"] = post_pull_ok
    if not post_pull_ok:
        raise CollectionError(
            "Docker root disk headroom fell below the post-pull minimum after "
            f"{len(missing)}/{len(missing)} missing images: "
            f"free={_format_gib(docker_free_gib)}, "
            f"minimum={minimum_free_gib:.3f} GiB"
        )
    return resolved


def _format_gib(value: float | None) -> str:
    if value is None:
        return "unavailable GiB"
    return f"{value:.3f} GiB"


def _verify_docker_images_unchanged(
    expected_images: tuple[dict[str, Any], ...],
) -> None:
    """Require every task image to keep its post-pull immutable image ID."""
    changed = []
    for item in expected_images:
        inspect = _run_capture(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                str(item["image"]),
            ]
        )
        observed_id = inspect["stdout"].strip() or None
        if inspect["returncode"] != 0 or observed_id != item.get("image_id"):
            changed.append(
                {
                    "image": item["image"],
                    "expected_id": item.get("image_id"),
                    "observed_id": observed_id,
                }
            )
    if changed:
        raise CollectionError(f"Docker image IDs changed during collection: {changed}")


def _server_environment(
    config: dict[str, Any], paths: CollectionPaths
) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_VISIBLE_DEVICES": str(config["runtime"]["gpu_index"]),
            "RUN_OUTPUT_DIR": str(paths.server_dir),
            "CONTINUUM_TRACE_JOURNAL": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return environment


def _workload_environment(config: dict[str, Any]) -> dict[str, str]:
    environment = os.environ.copy()
    environment.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": str(
                config["agent"]["model_retry_attempts"]
            ),
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return environment


def _wait_for_server(
    config: dict[str, Any], process: subprocess.Popen[str]
) -> None:
    timeout_s = float(config["runtime"]["server_start_timeout_s"])
    deadline = time.monotonic() + timeout_s
    health_url = f"http://127.0.0.1:{config['runtime']['port']}/health"
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise CollectionError(f"vLLM exited during startup with status {code}")
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2)
    raise CollectionError(f"vLLM health check timed out after {timeout_s}s")


def _wait_with_hard_timeout(
    process: subprocess.Popen[str], timeout_s: float, label: str
) -> int:
    try:
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired as error:
        failure = CollectionError(
            f"{label} exceeded hard timeout of {timeout_s}s"
        )
        try:
            _bounded_stop_process_group(
                process,
                label=label,
                initial_signal=signal.SIGINT,
                graceful_timeout_s=60,
                kill_timeout_s=30,
            )
        except BaseException as cleanup_error:
            failure.add_note(
                f"timeout cleanup failed: {type(cleanup_error).__name__}: "
                f"{cleanup_error}"
            )
        raise failure from error


def _bounded_stop_process_group(
    process: subprocess.Popen[str],
    *,
    label: str,
    initial_signal: signal.Signals,
    graceful_timeout_s: float,
    kill_timeout_s: float,
) -> bool:
    """Stop a child process group within fixed grace and kill windows."""
    if process.poll() is not None:
        return False
    _signal_process_group(process, initial_signal)
    try:
        process.wait(timeout=graceful_timeout_s)
        return False
    except subprocess.TimeoutExpired:
        _signal_process_group(process, signal.SIGKILL)
    try:
        process.wait(timeout=kill_timeout_s)
    except subprocess.TimeoutExpired as error:
        raise CollectionError(
            f"{label} did not exit within {kill_timeout_s}s after SIGKILL"
        ) from error
    return True


def _stop_server(
    process: subprocess.Popen[str], config: dict[str, Any]
) -> None:
    timeout_s = float(config["runtime"]["server_shutdown_timeout_s"])
    escalated = _bounded_stop_process_group(
        process,
        label="vLLM server",
        initial_signal=signal.SIGTERM,
        graceful_timeout_s=timeout_s,
        kill_timeout_s=30,
    )
    if escalated:
        raise CollectionError(
            f"vLLM shutdown exceeded hard timeout of {timeout_s}s"
        )


def _signal_process_group(
    process: subprocess.Popen[str], requested_signal: signal.Signals
) -> bool:
    if process.poll() is None:
        try:
            os.killpg(process.pid, requested_signal)
        except ProcessLookupError:
            return False
        return True
    return False


def _audit_collection(
    config: dict[str, Any],
    paths: CollectionPaths,
    selected: tuple[SelectedInstance, ...],
    canonical_output_path: Path | None = None,
) -> dict[str, Any]:
    events, extraction = extract_scheduler_bundle_events(
        paths.server_dir / "scheduler_timestamps",
        paths.trajectory_dir,
        paths.dataset_dir / "train.jsonl",
        str(config["source_id"]),
    )
    write_canonical_events(
        canonical_output_path or paths.canonical_dir / "events.jsonl", events
    )
    data_summary = summarize_events(events)
    extraction_data = asdict(extraction)
    expected_programs = len(selected)
    diagnostics = _collection_diagnostics(config, paths, selected, events)
    integrity = config["integrity"]
    selected_ids = {item.instance_id for item in selected}
    selected_repos = {item.repo for item in selected}
    reuse_by_program = diagnostics["reuse_events_by_program"]
    minimum_reuse_per_program = int(
        integrity["min_reuse_events_per_program"]
    )
    failure_counts = diagnostics["failure_counts"]
    action_totals: Counter[str] = Counter()
    for record in diagnostics["programs"]:
        action_totals.update(record["action_classification_counts"])
    response_count = sum(action_totals.values())
    invalid_action_count = response_count - action_totals.get(
        "valid_action", 0
    )
    checks = {
        "scheduler_snapshot_present": (
            paths.server_dir / "scheduler_timestamps"
        ).is_file(),
        "scheduler_journal_present": (
            paths.server_dir / "scheduler_events.jsonl"
        ).is_file(),
        "expected_task_count": expected_programs
        == int(integrity["expected_task_count"]),
        "trajectory_task_set_exact": set(
            diagnostics["trajectory_program_ids"]
        )
        == selected_ids,
        "trajectory_file_layout_exact": set(
            diagnostics["trajectory_file_paths"]
        )
        == {
            str(
                paths.trajectory_dir
                / item.instance_id
                / f"{item.instance_id}.traj.json"
            )
            for item in selected
        },
        "canonical_task_set_exact": set(
            diagnostics["canonical_program_ids"]
        )
        == selected_ids,
        "scheduler_job_set_exact": set(diagnostics["scheduler_job_ids"])
        == {str(item.job_id) for item in selected},
        "repository_set_exact": set(diagnostics["canonical_repos"])
        == selected_repos,
        "minimum_repository_count": len(selected_repos)
        >= int(integrity["min_repo_count"]),
        "zero_trajectory_parse_failures": not diagnostics[
            "trajectory_parse_failures"
        ],
        "per_program_call_chain_consistent": all(
            record["call_chain_consistent"]
            for record in diagnostics["programs"]
        ),
        "api_calls_within_step_limit": all(
            record["api_calls_within_step_limit"]
            for record in diagnostics["programs"]
        ),
        "minimum_valid_actions_per_program": all(
            record["valid_action_count"]
            >= int(integrity["min_valid_actions_per_program"])
            for record in diagnostics["programs"]
        ),
        "response_action_classification_complete": all(
            record["api_calls"] is not None
            and sum(record["action_classification_counts"].values())
            == record["api_calls"]
            for record in diagnostics["programs"]
        ),
        "truncated_no_action_within_global_budget": (
            response_count > 0
            and action_totals.get("truncated_no_action", 0) / response_count
            <= float(integrity["max_truncated_no_action_fraction"])
        ),
        "invalid_action_within_per_program_budget": all(
            record["api_calls"] is not None
            and record["api_calls"] > 0
            and record["invalid_action_count"] / record["api_calls"]
            <= float(
                integrity["max_invalid_action_fraction_per_program"]
            )
            for record in diagnostics["programs"]
        ),
        "zero_malformed_no_action_responses": action_totals.get(
            "malformed_no_action", 0
        )
        <= int(integrity["max_malformed_no_action_responses"]),
        "zero_multiple_action_responses": action_totals.get(
            "multiple_actions", 0
        )
        <= int(integrity["max_multiple_action_responses"]),
        "zero_unclassified_action_responses": action_totals.get(
            "unclassified_action", 0
        )
        <= int(integrity["max_unclassified_action_responses"]),
        "allowed_trajectory_exit_statuses": all(
            record["exit_status_allowed"]
            for record in diagnostics["programs"]
        ),
        "minimum_reuse_events_per_program": all(
            reuse_by_program.get(item.instance_id, 0)
            >= minimum_reuse_per_program
            for item in selected
        ),
        "zero_context_failures": failure_counts.get("context_length", 0)
        <= int(integrity["max_context_failures"]),
        "zero_oom_failures": failure_counts.get("cuda_oom", 0)
        <= int(integrity["max_oom_failures"]),
        "zero_job_or_model_timeouts": failure_counts.get(
            "job_or_model_timeout", 0
        )
        <= int(integrity["max_job_or_model_timeouts"]),
        "zero_unclassified_failures": failure_counts.get(
            "unclassified_failure", 0
        )
        <= int(integrity["max_unclassified_failures"]),
        "zero_mismatched_programs": extraction.mismatched_programs == 0,
        "zero_skipped_programs": extraction.skipped_programs == 0,
        "zero_unmatched_scheduler_requests": (
            extraction.unmatched_scheduler_requests == 0
        ),
        "no_action_responses_accounted": (
            extraction.invalid_action_responses
            == invalid_action_count
        ),
        "exact_request_id_join": (
            extraction.exact_request_id_programs == expected_programs
            and extraction.positional_fallback_programs == 0
        ),
        "minimum_reuse_events": int(data_summary["reuse_events"])
        >= int(integrity["min_reuse_events"]),
        "measured_duration_origin": bool(
            data_summary["all_durations_measured"]
        ),
    }
    passed = all(checks.values())
    audit = {
        "schema_version": "ml_ttl_e1c_bundle_audit_v4",
        "checks": checks,
        "passed": passed,
        "data_summary": data_summary,
        "extraction": extraction_data,
        "diagnostics": diagnostics,
    }
    _write_json(paths.result_run / "summary" / "bundle_audit.json", audit)
    pass_decision = f"TRACE_{str(config['stage']).upper()}_PASS"
    return {
        "decision": pass_decision if passed else "TRACE_INTEGRITY_FAIL",
        "audit": audit,
    }


def _collection_diagnostics(
    config: dict[str, Any],
    paths: CollectionPaths,
    selected: tuple[SelectedInstance, ...],
    events: Iterable[Any],
) -> dict[str, Any]:
    """Build fail-closed per-program collection diagnostics."""
    event_rows = list(events)
    reuse_by_program = Counter(
        event.program_id for event in event_rows if event.outcome == "reuse"
    )
    events_by_program = Counter(event.program_id for event in event_rows)
    canonical_program_ids = sorted(events_by_program)
    canonical_repos = sorted({str(event.repo) for event in event_rows})
    scheduler = json.loads(
        (paths.server_dir / "scheduler_timestamps").read_text(encoding="utf-8")
    )
    scheduler_job_ids = sorted(map(str, scheduler))
    allowed_statuses = set(
        map(str, config["integrity"]["allowed_exit_statuses"])
    )
    step_limit = int(config["agent"]["step_limit"])
    actual_files = sorted(paths.trajectory_dir.rglob("*.traj.json"))
    trajectory_program_ids: list[str] = []
    parse_failures: list[dict[str, str]] = []
    parsed_by_instance: dict[str, dict[str, Any]] = {}
    for path in actual_files:
        try:
            trajectory = json.loads(path.read_text(encoding="utf-8"))
            instance_id = str(
                trajectory.get("instance_id")
                or trajectory.get("info", {}).get("instance_id")
                or path.parent.name
            )
            if instance_id in parsed_by_instance:
                raise ValueError(f"duplicate trajectory for {instance_id}")
            parsed_by_instance[instance_id] = trajectory
            trajectory_program_ids.append(instance_id)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            parse_failures.append(
                {"path": str(path), "error": f"{type(error).__name__}: {error}"}
            )

    failure_counts: Counter[str] = Counter()
    program_records = []
    for item in selected:
        trajectory = parsed_by_instance.get(item.instance_id)
        if trajectory is None:
            failure_counts["trajectory_missing"] += 1
            program_records.append(
                {
                    "instance_id": item.instance_id,
                    "repo": item.repo,
                    "job_id": str(item.job_id),
                    "exit_status": None,
                    "exit_status_allowed": False,
                    "api_calls": None,
                    "assistant_count": 0,
                    "valid_action_count": 0,
                    "invalid_action_count": 0,
                    "action_classification_counts": {},
                    "response_ledger": [],
                    "scheduler_arrival_count": 0,
                    "scheduler_departure_count": 0,
                    "canonical_event_count": 0,
                    "reuse_gap_count": 0,
                    "call_chain_consistent": False,
                    "api_calls_within_step_limit": False,
                    "has_traceback": False,
                    "failure_categories": ["trajectory_missing"],
                    "forced_censored": False,
                }
            )
            continue

        info = trajectory.get("info", {})
        status = str(info.get("exit_status") or "")
        api_calls_value = info.get("model_stats", {}).get("api_calls")
        try:
            api_calls = int(api_calls_value)
        except (TypeError, ValueError):
            api_calls = None
        assistants = [
            message
            for message in trajectory.get("messages", [])
            if message.get("role") == "assistant"
        ]
        response_ledger = []
        action_counts: Counter[str] = Counter()
        response_ids = []
        for request_index, message in enumerate(assistants):
            response_value = message.get("extra", {}).get("response", {})
            response = response_value if isinstance(response_value, dict) else {}
            request_id = str(response.get("id") or "")
            finish_reason = _response_finish_reason(response)
            base_classification, _, _ = classify_bash_action(
                str(message.get("content") or "")
            )
            classification = _action_response_classification(
                base_classification, finish_reason
            )
            action_counts[classification] += 1
            response_ids.append(request_id)
            response_ledger.append(
                {
                    "request_index": request_index,
                    "request_id": request_id or None,
                    "finish_reason": finish_reason,
                    "action_classification": classification,
                }
            )
        valid_action_count = action_counts.get("valid_action", 0)
        invalid_action_count = len(assistants) - valid_action_count
        history = scheduler.get(str(item.job_id), [])
        request_counts = _scheduler_request_diagnostics(history)
        try:
            trajectory_job_id = str(
                trajectory["info"]["config"]["model"]["job_id"]
            )
        except (KeyError, TypeError):
            trajectory_job_id = ""
        event_count = int(events_by_program.get(item.instance_id, 0))
        reuse_count = int(reuse_by_program.get(item.instance_id, 0))
        call_chain_consistent = bool(
            api_calls is not None
            and api_calls == len(assistants)
            and api_calls == request_counts["arrival_count"]
            and api_calls == request_counts["departure_count"]
            and valid_action_count == event_count
            and trajectory_job_id == str(item.job_id)
            and response_ids == request_counts["arrival_request_ids"]
            and request_counts["request_ids_complete_and_paired"]
        )
        categories = _trajectory_failure_categories(
            status=status,
            traceback_text=str(info.get("traceback") or ""),
            messages=list(trajectory.get("messages", [])),
            allowed_statuses=allowed_statuses,
        )
        failure_counts.update(categories)
        program_records.append(
            {
                "instance_id": item.instance_id,
                "repo": item.repo,
                "job_id": str(item.job_id),
                "trajectory_job_id": trajectory_job_id or None,
                "exit_status": status or None,
                "exit_status_allowed": status in allowed_statuses,
                "api_calls": api_calls,
                "assistant_count": len(assistants),
                "valid_action_count": valid_action_count,
                "invalid_action_count": invalid_action_count,
                "action_classification_counts": dict(
                    sorted(action_counts.items())
                ),
                "response_ledger": response_ledger,
                "scheduler_arrival_count": request_counts["arrival_count"],
                "scheduler_departure_count": request_counts[
                    "departure_count"
                ],
                "canonical_event_count": event_count,
                "reuse_gap_count": reuse_count,
                "call_chain_consistent": call_chain_consistent,
                "api_calls_within_step_limit": bool(
                    api_calls is not None and 0 < api_calls <= step_limit
                ),
                "has_traceback": bool(info.get("traceback")),
                "failure_categories": categories,
                "forced_censored": status == "LimitsExceeded",
            }
        )

    return {
        "programs": program_records,
        "trajectory_program_ids": sorted(trajectory_program_ids),
        "trajectory_file_paths": [str(path) for path in actual_files],
        "canonical_program_ids": canonical_program_ids,
        "scheduler_job_ids": scheduler_job_ids,
        "canonical_repos": canonical_repos,
        "reuse_events_by_program": dict(sorted(reuse_by_program.items())),
        "trajectory_parse_failures": parse_failures,
        "failure_counts": dict(sorted(failure_counts.items())),
    }


def _scheduler_request_diagnostics(history: Any) -> dict[str, Any]:
    """Count and pair request IDs in one scheduler job history."""
    arrivals: list[str] = []
    departures: list[str] = []
    if isinstance(history, list):
        for event in history:
            if not isinstance(event, dict):
                continue
            event_type = str(event.get("event_type") or "").lower()
            request_id = str(event.get("request_id") or "")
            if "arrival" in event_type or "Request_arrival_time" in event:
                arrivals.append(request_id)
            elif "departure" in event_type or "Request_departure_time" in event:
                departures.append(request_id)
    paired = bool(
        arrivals
        and all(arrivals)
        and all(departures)
        and len(arrivals) == len(set(arrivals))
        and len(departures) == len(set(departures))
        and set(arrivals) == set(departures)
    )
    return {
        "arrival_count": len(arrivals),
        "departure_count": len(departures),
        "arrival_request_ids": arrivals,
        "request_ids_complete_and_paired": paired,
    }


def _response_finish_reason(response: dict[str, Any]) -> str | None:
    """Return the first OpenAI-compatible choice finish reason."""
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict) or first.get("finish_reason") is None:
        return None
    return str(first["finish_reason"])


def _action_response_classification(
    base_classification: str, finish_reason: str | None
) -> str:
    """Refine no-action responses using only response-time metadata."""
    if base_classification == "valid_action":
        return "valid_action"
    if base_classification == "multiple_actions":
        return "multiple_actions"
    if finish_reason == "length":
        return "truncated_no_action"
    if finish_reason is None:
        return "unclassified_action"
    return "malformed_no_action"


def _trajectory_failure_categories(
    *,
    status: str,
    traceback_text: str,
    messages: list[dict[str, Any]],
    allowed_statuses: set[str],
) -> list[str]:
    """Classify task-level hard failures and tool-level timeouts."""
    status_lower = status.lower()
    failure_text = f"{status}\n{traceback_text}".lower()
    categories = []
    if "contextlength" in failure_text or "context length" in failure_text:
        categories.append("context_length")
    if any(
        token in failure_text
        for token in ("cuda out of memory", "outofmemory", "cuda oom")
    ):
        categories.append("cuda_oom")
    if (
        status_lower in {"jobtimeouterror", "apitimeouterror", "timeouterror"}
        or "model timeout" in failure_text
    ):
        categories.append("job_or_model_timeout")
    tool_timeout_count = sum(
        message.get("role") == "user"
        and "timed out" in str(message.get("content") or "").lower()
        for message in messages
    )
    if status == "ExecutionTimeoutError" or tool_timeout_count:
        categories.append("tool_execution_timeout")
    if status not in allowed_statuses and not categories:
        categories.append("unclassified_failure")
    if traceback_text and not categories:
        categories.append("unclassified_failure")
    return sorted(set(categories))


def _render_report(status: dict[str, Any], paths: CollectionPaths) -> str:
    audit = status.get("audit", {})
    summary = audit.get("data_summary", {})
    return "\n".join(
        [
            "# E1c SWE-Bench 实测 trace 采集",
            "",
            f"判定：`{status['decision']}`。",
            "",
            f"Raw 路径：`{paths.raw_run}`。",
            f"事件数：{summary.get('events', 0)}。",
            f"复用 gap：{summary.get('reuse_events', 0)}。",
            f"程序数：{summary.get('programs', 0)}。",
            "",
            "该阶段只验证真实采集、精确 request join 与字段完整性。",
            "预测收益仍由后续 E1 离线 gate 评估。",
            "",
        ]
    )


def _persist_run_artifacts(
    paths: CollectionPaths,
    status: dict[str, Any],
    config_path: Path,
    source_paths: tuple[Path, ...],
    metadata_path: Path,
    docker_images: tuple[dict[str, Any], ...],
) -> None:
    _write_json(paths.result_run / "summary" / "status.json", status)
    (paths.result_run / "report" / "E1C_COLLECTION.md").write_text(
        _render_report(status, paths), encoding="utf-8"
    )
    manifest = _manifest(
        paths,
        config_path,
        source_paths,
        metadata_path,
        docker_images,
    )
    _write_json(paths.result_run / "hashes" / "MANIFEST.json", manifest)


def _manifest(
    paths: CollectionPaths,
    config_path: Path,
    source_paths: tuple[Path, ...],
    metadata_path: Path,
    docker_images: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    files = []
    for path in (config_path, metadata_path, *source_paths):
        if path.is_file():
            files.append(
                {"path": str(path.resolve()), "sha256": _sha256(path)}
            )
    _write_json(
        paths.result_run / "env" / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "cwd": os.getcwd(),
        },
    )
    output_files = sorted(
        path
        for root in (paths.raw_run, paths.result_run)
        for path in root.rglob("*")
        if path.is_file() and path.name != "MANIFEST.json"
    )
    return {
        "schema_version": "ml_ttl_e1c_manifest_v1",
        "inputs_and_code": files,
        "docker_images": list(docker_images),
        "outputs": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in output_files
        ],
    }


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) != 0


def _free_disk_gib(target: Path) -> float:
    """Return free GiB for a target or its nearest existing parent."""
    candidate = target.resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return shutil.disk_usage(candidate).free / (1024**3)


def _selected_gpu_state(
    query_output: str, configured_index: str
) -> dict[str, Any] | None:
    for line in query_output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5 or fields[0] != configured_index:
            continue
        try:
            return {
                "index": fields[0],
                "name": fields[1],
                "memory_total_mib": float(fields[2]),
                "memory_used_mib": float(fields[3]),
                "utilization_pct": float(fields[4]),
            }
        except ValueError:
            return None
    return None


def _run_capture(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {
            "command": shlex.join(command),
            "returncode": -1,
            "stdout": "",
            "stderr": str(error),
        }
    return {
        "command": shlex.join(command),
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
