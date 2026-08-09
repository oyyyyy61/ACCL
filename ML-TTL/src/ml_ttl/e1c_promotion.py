"""Blinded, fail-closed promotion audit for E1c pilot blocks."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROMOTION_SCHEMA = "ml_ttl_e1c_pilot_promotion_v1"
AUDIT_SCHEMA = "ml_ttl_e1c_bundle_audit_v4"
MANIFEST_SCHEMA = "ml_ttl_e1c_manifest_v1"
SELECTION_SCHEMA = "ml_ttl_e1c_selection_v1"
PILOT_SELECTION_SCHEMA = "ml_ttl_e1c_pilot_selection_manifest_v2"
COLLECTION_CONFIG_SCHEMA = "ml_ttl_e1c_collection_config_v3"
PASS_DECISION = "TRACE_PILOT_PASS"
EXPECTED_PILOT_DGP = {
    "revision_id": "qwen3_soft_nothink_obs2k_v3",
    "reasoning_control": "system_prompt_soft_switch_/no_think",
    "normal_observation_output_char_cap": 2000,
    "timeout_observation_output_char_cap": 2000,
    "retained_output_head_chars": 1000,
    "retained_output_tail_chars": 1000,
    "max_completion_tokens": 2048,
    "max_model_len": 16384,
    "validation_status": "requires_passed_repair_canary",
}
STATIC_FEATURES = (
    "problem_chars",
    "problem_lines",
    "problem_code_fences",
)


class PromotionError(ValueError):
    """Raised when a pilot block violates a hard evidence invariant."""


@dataclass(frozen=True)
class _BlockEvidence:
    """Validated blinded counts from one immutable pilot block."""

    manifest_sha256: str
    programs: frozenset[str]
    repos: frozenset[str]
    gap_counts: tuple[int, ...]
    failure_counts: Counter[str]
    exit_status_counts: Counter[str]
    tool_counts: Counter[str]
    static_present: Counter[str]
    static_missing: Counter[str]
    event_count: int
    resolved_config_sha256: str
    invariant_config_sha256: str


@dataclass(frozen=True)
class _PilotBlockDefinition:
    """Frozen task and block-specific settings for one pilot block."""

    block_index: int
    block_id: str
    instance_ids: tuple[str, ...]
    arrival_seed: int
    min_repo_count: int


@dataclass(frozen=True)
class _PilotDefinition:
    """Validated non-outcome evidence that defines the pilot."""

    selection_manifest_path: Path
    selection_manifest_sha256: str
    selection_payload_sha256: str
    projection_sha256: str
    agent_config_path: Path
    agent_config_sha256: str
    blocks: tuple[_PilotBlockDefinition, ...]

    def descriptor(self) -> dict[str, Any]:
        """Return a task-blinded provenance descriptor."""
        return {
            "selection_manifest": {
                "path": str(self.selection_manifest_path),
                "sha256": self.selection_manifest_sha256,
                "selection_payload_sha256": self.selection_payload_sha256,
                "projection_sha256": self.projection_sha256,
            },
            "agent_config": {
                "path": str(self.agent_config_path),
                "sha256": self.agent_config_sha256,
            },
            "data_generating_process_revision": EXPECTED_PILOT_DGP[
                "revision_id"
            ],
        }


def build_promotion_audit(
    raw_runs: Iterable[Path],
    result_runs: Iterable[Path],
    *,
    selection_manifest: Path,
    agent_config: Path,
) -> dict[str, Any]:
    """Build a blinded pilot-to-main promotion audit.

    The audit uses only event counts and categorical diagnostics. It neither
    emits latency values nor computes latency-derived statistics.

    Args:
        raw_runs: Ordered raw pilot run directories.
        result_runs: Result directories paired by position with ``raw_runs``.
        selection_manifest: Frozen pilot selection manifest.
        agent_config: Frozen agent YAML used by every pilot block.

    Returns:
        JSON-compatible promotion audit with a fail-closed decision.

    Raises:
        ValueError: If the two input lists have different lengths.
    """
    raw_paths = tuple(Path(path).resolve() for path in raw_runs)
    result_paths = tuple(Path(path).resolve() for path in result_runs)
    if len(raw_paths) != len(result_paths):
        raise ValueError("raw_runs and result_runs must have equal lengths")

    inputs = []
    evidence = []
    errors = []
    try:
        pilot = _load_pilot_definition(selection_manifest, agent_config)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        errors.append(
            {
                "block_index": None,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        return _stopped_integrity_report(
            inputs=inputs,
            frozen_evidence=_unverified_evidence_descriptor(
                selection_manifest, agent_config
            ),
            errors=errors,
            block_count_ok=len(raw_paths) == 3,
            verified_blocks=0,
            disjoint=False,
            config_invariants_match=False,
            frozen_definition_verified=False,
            frozen_evidence_unchanged=False,
        )
    for index, (raw_run, result_run) in enumerate(
        zip(raw_paths, result_paths, strict=True)
    ):
        manifest_path = result_run / "hashes" / "MANIFEST.json"
        descriptor = {
            "block_index": index,
            "raw_run": str(raw_run),
            "result_run": str(result_run),
            "manifest_path": str(manifest_path),
            "manifest_sha256": (
                _sha256(manifest_path) if manifest_path.is_file() else None
            ),
        }
        inputs.append(descriptor)
        if index >= len(pilot.blocks):
            errors.append(
                {
                    "block_index": index,
                    "error_type": "PromotionError",
                    "error": "unexpected fourth pilot block",
                }
            )
            continue
        try:
            block = _load_block(
                raw_run,
                result_run,
                pilot.blocks[index],
                pilot,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            errors.append(
                {
                    "block_index": index,
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
        else:
            descriptor["manifest_sha256"] = block.manifest_sha256
            descriptor["resolved_config_sha256"] = (
                block.resolved_config_sha256
            )
            evidence.append(block)

    block_count_ok = len(raw_paths) == 3
    try:
        frozen_evidence_unchanged = (
            _sha256(pilot.selection_manifest_path)
            == pilot.selection_manifest_sha256
            and _sha256(pilot.agent_config_path) == pilot.agent_config_sha256
        )
    except OSError:
        frozen_evidence_unchanged = False
    if not frozen_evidence_unchanged:
        errors.append(
            {
                "block_index": None,
                "error_type": "PromotionError",
                "error": "frozen pilot evidence changed during promotion audit",
            }
        )
    blocks_loaded = len(evidence) == len(raw_paths) and not errors
    config_invariants_match = blocks_loaded and len(
        {block.invariant_config_sha256 for block in evidence}
    ) == 1
    if blocks_loaded and not config_invariants_match:
        errors.append(
            {
                "block_index": None,
                "error_type": "PromotionError",
                "error": (
                    "pilot resolved configs differ outside preregistered "
                    "block-specific fields"
                ),
            }
        )
    disjoint = blocks_loaded and _sets_are_pairwise_disjoint(
        block.programs for block in evidence
    )
    if blocks_loaded and not disjoint:
        errors.append(
            {
                "block_index": None,
                "error_type": "PromotionError",
                "error": "pilot block program sets overlap",
            }
        )

    all_blocks_verified = blocks_loaded and config_invariants_match
    if not block_count_ok or not all_blocks_verified or not disjoint:
        return _stopped_integrity_report(
            inputs=inputs,
            frozen_evidence=pilot.descriptor(),
            errors=errors,
            block_count_ok=block_count_ok,
            verified_blocks=len(evidence),
            disjoint=disjoint,
            config_invariants_match=config_invariants_match,
            frozen_definition_verified=True,
            frozen_evidence_unchanged=frozen_evidence_unchanged,
        )

    return _aggregate_verified_blocks(
        inputs=inputs,
        frozen_evidence=pilot.descriptor(),
        blocks=evidence,
        block_count_ok=block_count_ok,
        frozen_evidence_unchanged=frozen_evidence_unchanged,
    )


def write_promotion_audit(
    raw_runs: Iterable[Path],
    result_runs: Iterable[Path],
    output_path: Path,
    *,
    selection_manifest: Path,
    agent_config: Path,
) -> dict[str, Any]:
    """Build and exclusively write one immutable promotion audit.

    Args:
        raw_runs: Ordered raw pilot run directories.
        result_runs: Paired result directories.
        output_path: New JSON artifact path.
        selection_manifest: Frozen pilot selection manifest.
        agent_config: Frozen agent YAML used by every block.

    Returns:
        The promotion audit written to disk.

    Raises:
        FileExistsError: If ``output_path`` already exists.
        ValueError: If input list lengths differ.
    """
    report = build_promotion_audit(
        raw_runs,
        result_runs,
        selection_manifest=selection_manifest,
        agent_config=agent_config,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(
            report,
            handle,
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")
    return report


def _load_pilot_definition(
    selection_manifest: Path, agent_config: Path
) -> _PilotDefinition:
    selection_path = Path(selection_manifest).resolve(strict=True)
    agent_path = Path(agent_config).resolve(strict=True)
    if not selection_path.is_file():
        raise PromotionError("frozen pilot selection manifest is not a file")
    if not agent_path.is_file():
        raise PromotionError("frozen pilot agent config is not a file")

    manifest = _read_json(selection_path)
    if manifest.get("schema_version") != PILOT_SELECTION_SCHEMA:
        raise PromotionError("unsupported frozen pilot selection schema")
    projection = manifest.get("projection")
    if not isinstance(projection, dict):
        raise PromotionError("frozen pilot projection record is missing")
    projection_sha256 = str(projection.get("sha256") or "")
    if not _is_sha256(projection_sha256):
        raise PromotionError("frozen pilot projection SHA256 is invalid")

    payload = manifest.get("selection_payload")
    if not isinstance(payload, dict):
        raise PromotionError("frozen pilot selection payload is missing")
    declared_payload_sha256 = str(
        manifest.get("selection_payload_sha256") or ""
    )
    observed_payload_sha256 = _canonical_sha256(payload)
    if declared_payload_sha256 != observed_payload_sha256:
        raise PromotionError("frozen pilot selection payload SHA256 is stale")
    if payload.get("projection_sha256") != projection_sha256:
        raise PromotionError("pilot payload and projection SHA256 differ")

    payload_blocks = payload.get("blocks")
    block_configs = manifest.get("block_configs")
    if not isinstance(payload_blocks, list) or len(payload_blocks) != 3:
        raise PromotionError("frozen pilot payload must contain three blocks")
    if not isinstance(block_configs, list) or len(block_configs) != 3:
        raise PromotionError("frozen pilot block metadata must contain three blocks")
    config_by_index = {}
    for record in block_configs:
        if not isinstance(record, dict) or type(record.get("block")) is not int:
            raise PromotionError("frozen pilot block metadata is invalid")
        index = record["block"]
        if index in config_by_index:
            raise PromotionError("duplicate frozen pilot block metadata")
        config_by_index[index] = record
    if set(config_by_index) != {0, 1, 2}:
        raise PromotionError("frozen pilot block metadata indices are not exact")

    blocks = []
    all_ids = []
    for index, payload_block in enumerate(payload_blocks):
        if not isinstance(payload_block, dict):
            raise PromotionError("frozen pilot payload block is invalid")
        if payload_block.get("block") != index:
            raise PromotionError("frozen pilot payload block order is not exact")
        tasks = payload_block.get("tasks")
        if not isinstance(tasks, list) or len(tasks) != 10:
            raise PromotionError("each frozen pilot block must contain ten tasks")
        identifiers = []
        for slot, task in enumerate(tasks):
            if not isinstance(task, dict):
                raise PromotionError("frozen pilot task record is invalid")
            identifier = str(task.get("instance_id") or "")
            if not identifier or task.get("execution_slot") != slot:
                raise PromotionError("frozen pilot task order is invalid")
            identifiers.append(identifier)
        if len(identifiers) != len(set(identifiers)):
            raise PromotionError("duplicate task within frozen pilot block")
        metadata = config_by_index[index]
        block_id = str(metadata.get("block_id") or "")
        if block_id != f"pilot_b{index}":
            raise PromotionError("frozen pilot block ID is invalid")
        if metadata.get("expected_task_count") != len(identifiers):
            raise PromotionError("frozen pilot block task count is inconsistent")
        arrival_seed = metadata.get("arrival_seed")
        min_repo_count = metadata.get("min_repo_count")
        if type(arrival_seed) is not int or type(min_repo_count) is not int:
            raise PromotionError("frozen pilot block parameters are invalid")
        if min_repo_count < 1 or min_repo_count > len(identifiers):
            raise PromotionError("frozen pilot repository minimum is invalid")
        blocks.append(
            _PilotBlockDefinition(
                block_index=index,
                block_id=block_id,
                instance_ids=tuple(identifiers),
                arrival_seed=arrival_seed,
                min_repo_count=min_repo_count,
            )
        )
        all_ids.extend(identifiers)
    if len(all_ids) != 30 or len(set(all_ids)) != 30:
        raise PromotionError("frozen pilot task membership is not exact")

    gate = manifest.get("aggregate_promotion_gate")
    required_gate = {
        "required_block_count": 3,
        "require_all_blocks_integrity_pass": True,
        "expected_total_task_count": 30,
        "min_aggregate_reuse_events": 150,
        "benefit_labels_blinded": True,
        "exclude_all_pilot_tasks_from_confirmatory_main": True,
    }
    if _canonical_bytes(gate) != _canonical_bytes(required_gate):
        raise PromotionError("frozen pilot promotion gate differs from protocol")

    return _PilotDefinition(
        selection_manifest_path=selection_path,
        selection_manifest_sha256=_sha256(selection_path),
        selection_payload_sha256=declared_payload_sha256,
        projection_sha256=projection_sha256,
        agent_config_path=agent_path,
        agent_config_sha256=_sha256(agent_path),
        blocks=tuple(blocks),
    )


def _unverified_evidence_descriptor(
    selection_manifest: Path, agent_config: Path
) -> dict[str, Any]:
    def descriptor(path: Path) -> dict[str, Any]:
        resolved = Path(path).resolve()
        return {
            "path": str(resolved),
            "sha256": _sha256(resolved) if resolved.is_file() else None,
        }

    return {
        "selection_manifest": descriptor(selection_manifest),
        "agent_config": descriptor(agent_config),
        "data_generating_process_revision": EXPECTED_PILOT_DGP["revision_id"],
    }


def _verify_resolved_config(
    config: dict[str, Any],
    raw_run: Path,
    definition: _PilotBlockDefinition,
    pilot: _PilotDefinition,
) -> None:
    if config.get("schema_version") != COLLECTION_CONFIG_SCHEMA:
        raise PromotionError("pilot resolved config is not collection v3")
    if config.get("stage") != "pilot":
        raise PromotionError("pilot resolved config stage is invalid")
    if config.get("run_id") != raw_run.name:
        raise PromotionError("pilot resolved config run_id differs from directory")
    if not str(config.get("source_id") or ""):
        raise PromotionError("pilot resolved config source_id is missing")

    selection = config.get("selection")
    if not isinstance(selection, dict):
        raise PromotionError("pilot resolved selection is missing")
    identifiers = selection.get("instance_ids")
    if not isinstance(identifiers, list) or tuple(map(str, identifiers)) != (
        definition.instance_ids
    ):
        raise PromotionError(
            "pilot resolved task order differs from frozen pilot block"
        )
    if selection.get("block_id") != definition.block_id:
        raise PromotionError("pilot resolved block ID differs from frozen block")
    declared_manifest = _resolve_project_path(
        selection.get("selection_manifest")
    )
    if declared_manifest != pilot.selection_manifest_path:
        raise PromotionError("pilot resolved selection manifest path differs")
    if (
        selection.get("selection_payload_sha256")
        != pilot.selection_payload_sha256
    ):
        raise PromotionError("pilot resolved selection payload SHA256 is stale")
    if selection.get("allowed_field_projection_sha256") != (
        pilot.projection_sha256
    ):
        raise PromotionError("pilot resolved projection SHA256 is stale")
    for field in (
        "method_development_only",
        "benefit_labels_blinded",
        "exclude_from_confirmatory_main",
    ):
        if selection.get(field) is not True:
            raise PromotionError(f"pilot resolved selection flag failed: {field}")

    paths = config.get("paths")
    if not isinstance(paths, dict):
        raise PromotionError("pilot resolved paths are missing")
    if _resolve_project_path(paths.get("agent_config_path")) != (
        pilot.agent_config_path
    ):
        raise PromotionError("pilot resolved agent config path differs")

    agent = config.get("agent")
    server = config.get("server")
    integrity = config.get("integrity")
    if not all(isinstance(value, dict) for value in (agent, server, integrity)):
        raise PromotionError("pilot resolved runtime sections are missing")
    if agent.get("arrival_seed") != definition.arrival_seed:
        raise PromotionError("pilot resolved arrival seed differs from frozen block")
    if integrity.get("min_repo_count") != definition.min_repo_count:
        raise PromotionError(
            "pilot resolved repository minimum differs from frozen block"
        )
    if integrity.get("expected_task_count") != len(definition.instance_ids):
        raise PromotionError("pilot resolved expected task count is inconsistent")

    dgp = config.get("data_generating_process")
    if _canonical_bytes(dgp) != _canonical_bytes(EXPECTED_PILOT_DGP):
        raise PromotionError(
            "pilot data-generating process differs from frozen v3 definition"
        )
    if agent.get("max_completion_tokens") != EXPECTED_PILOT_DGP[
        "max_completion_tokens"
    ]:
        raise PromotionError("pilot DGP and agent completion limits differ")
    if server.get("max_model_len") != EXPECTED_PILOT_DGP["max_model_len"]:
        raise PromotionError("pilot DGP and server context limits differ")


def _invariant_config_sha256(config: dict[str, Any]) -> str:
    invariant = deepcopy(config)
    for field in (
        "run_id",
        "source_id",
        "executed_at_utc",
        "command",
        "raw_run",
        "result_run",
    ):
        invariant.pop(field, None)
    selection = invariant.get("selection", {})
    selection.pop("instance_ids", None)
    selection.pop("block_id", None)
    agent = invariant.get("agent", {})
    agent.pop("arrival_seed", None)
    integrity = invariant.get("integrity", {})
    integrity.pop("min_repo_count", None)
    return hashlib.sha256(_canonical_bytes(invariant)).hexdigest()


def _verify_manifest_input(
    manifest: dict[str, Any], expected_path: Path, expected_sha256: str
) -> None:
    entries = manifest.get("inputs_and_code")
    if not isinstance(entries, list) or not entries:
        raise PromotionError("manifest inputs_and_code must be non-empty")
    matches = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise PromotionError("manifest input entry is not an object")
        declared = Path(str(entry.get("path") or ""))
        if not declared.is_absolute():
            raise PromotionError("manifest input path is not absolute")
        if declared.resolve() == expected_path:
            matches.append(str(entry.get("sha256") or ""))
    if matches != [expected_sha256]:
        raise PromotionError("manifest agent config path or SHA256 differs")


def _resolve_project_path(value: Any) -> Path:
    declared = Path(str(value or ""))
    if not str(declared):
        raise PromotionError("frozen evidence path is missing")
    if not declared.is_absolute():
        declared = PROJECT_ROOT / declared
    return declared.resolve()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _load_block(
    raw_run: Path,
    result_run: Path,
    definition: _PilotBlockDefinition,
    pilot: _PilotDefinition,
) -> _BlockEvidence:
    if raw_run.name != result_run.name:
        raise PromotionError("paired raw and result run names differ")
    status_path = result_run / "summary" / "status.json"
    audit_path = result_run / "summary" / "bundle_audit.json"
    manifest_path = result_run / "hashes" / "MANIFEST.json"
    config_path = raw_run / "config" / "resolved.json"
    selection_path = raw_run / "dataset" / "selection_manifest.json"
    events_path = raw_run / "canonical" / "events.jsonl"
    required_outputs = {
        path.resolve()
        for path in (
            status_path,
            audit_path,
            config_path,
            selection_path,
            events_path,
        )
    }

    manifest_sha256 = _sha256(manifest_path)
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise PromotionError("unsupported E1c manifest schema")
    output_paths = _verify_manifest_outputs(
        manifest, raw_run, result_run
    )
    if not required_outputs <= output_paths:
        raise PromotionError("manifest omits a required promotion artifact")
    _verify_manifest_input(
        manifest,
        pilot.agent_config_path,
        pilot.agent_config_sha256,
    )

    config = _read_json(config_path)
    _verify_resolved_config(config, raw_run, definition, pilot)

    status = _read_json(status_path)
    if status.get("decision") != PASS_DECISION:
        raise PromotionError("block status is not TRACE_PILOT_PASS")
    if status.get("stage") != "pilot":
        raise PromotionError("block status stage is not pilot")
    if status.get("run_id") != raw_run.name:
        raise PromotionError("block status run_id does not match its directory")

    audit = _read_json(audit_path)
    _verify_audit(audit)
    if status.get("audit") != audit:
        raise PromotionError("status audit differs from bundle_audit.json")

    selection = _read_json(selection_path)
    selected_repos = _selection_repos(selection)
    if tuple(selected_repos) != definition.instance_ids:
        raise PromotionError(
            "raw selection task order differs from frozen pilot block"
        )
    selected_programs = frozenset(selected_repos)
    diagnostics = audit.get("diagnostics")
    if not isinstance(diagnostics, dict):
        raise PromotionError("bundle audit diagnostics are missing")
    canonical_ids = _unique_string_set(
        diagnostics.get("canonical_program_ids"),
        "canonical program IDs",
    )
    if canonical_ids != selected_programs:
        raise PromotionError(
            "canonical program set differs from selection_manifest"
        )
    diagnostic_ids = _diagnostic_program_ids(diagnostics)
    if diagnostic_ids != selected_programs:
        raise PromotionError(
            "diagnostic program set differs from selection_manifest"
        )

    event_data = _read_blinded_events(events_path, selected_repos)
    if event_data["programs"] != selected_programs:
        raise PromotionError("event program set differs from selection_manifest")
    gap_by_program = _gap_counts(diagnostics, selected_programs)
    if gap_by_program != event_data["reuse_by_program"]:
        raise PromotionError("diagnostic and canonical reuse counts differ")
    _verify_summary_counts(audit, event_data, selected_repos)

    failure_counts, exits = _diagnostic_counts(
        diagnostics, selected_programs
    )
    evidence = _BlockEvidence(
        manifest_sha256=manifest_sha256,
        programs=selected_programs,
        repos=frozenset(selected_repos.values()),
        gap_counts=tuple(gap_by_program[key] for key in sorted(gap_by_program)),
        failure_counts=failure_counts,
        exit_status_counts=exits,
        tool_counts=event_data["tool_counts"],
        static_present=event_data["static_present"],
        static_missing=event_data["static_missing"],
        event_count=event_data["event_count"],
        resolved_config_sha256=_sha256(config_path),
        invariant_config_sha256=_invariant_config_sha256(config),
    )
    if _sha256(manifest_path) != manifest_sha256:
        raise PromotionError("manifest changed while the block was audited")
    if _verify_manifest_outputs(manifest, raw_run, result_run) != output_paths:
        raise PromotionError("manifest outputs changed while the block was audited")
    _verify_manifest_input(
        manifest,
        pilot.agent_config_path,
        pilot.agent_config_sha256,
    )
    return evidence


def _verify_manifest_outputs(
    manifest: dict[str, Any], raw_run: Path, result_run: Path
) -> set[Path]:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise PromotionError("manifest outputs must be non-empty")
    roots = (raw_run.resolve(), result_run.resolve())
    verified = set()
    for entry in outputs:
        if not isinstance(entry, dict):
            raise PromotionError("manifest output entry is not an object")
        declared = Path(str(entry.get("path") or ""))
        if not declared.is_absolute():
            raise PromotionError("manifest output path is not absolute")
        try:
            actual = declared.resolve(strict=True)
        except FileNotFoundError as error:
            raise PromotionError(
                f"manifest output is missing: {declared}"
            ) from error
        if not any(actual.is_relative_to(root) for root in roots):
            raise PromotionError(
                f"manifest output is outside its run roots: {declared}"
            )
        if actual in verified:
            raise PromotionError(f"duplicate manifest output: {declared}")
        expected = str(entry.get("sha256") or "")
        observed = _sha256(actual)
        if expected != observed:
            raise PromotionError(f"manifest SHA256 mismatch: {declared}")
        verified.add(actual)
    return verified


def _verify_audit(audit: dict[str, Any]) -> None:
    if audit.get("schema_version") != AUDIT_SCHEMA:
        raise PromotionError("bundle audit is not v4")
    checks = audit.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise PromotionError("bundle audit checks are missing")
    if any(value is not True for value in checks.values()):
        raise PromotionError("one or more bundle audit v4 checks failed")
    if audit.get("passed") is not True:
        raise PromotionError("bundle audit did not pass")


def _selection_repos(selection: dict[str, Any]) -> dict[str, str]:
    if selection.get("schema_version") != SELECTION_SCHEMA:
        raise PromotionError("unsupported selection manifest schema")
    instances = selection.get("instances")
    if not isinstance(instances, list) or not instances:
        raise PromotionError("selection manifest instances are missing")
    repos = {}
    for item in instances:
        if not isinstance(item, dict):
            raise PromotionError("selection manifest instance is invalid")
        program = str(item.get("instance_id") or "")
        repo = str(item.get("repo") or "")
        if not program or not repo:
            raise PromotionError("selection instance ID and repo are required")
        if program in repos:
            raise PromotionError(f"duplicate selected program: {program}")
        repos[program] = repo
    return repos


def _diagnostic_program_ids(diagnostics: dict[str, Any]) -> frozenset[str]:
    programs = diagnostics.get("programs")
    if not isinstance(programs, list):
        raise PromotionError("diagnostic program records are missing")
    identifiers = [
        str(record.get("instance_id") or "")
        for record in programs
        if isinstance(record, dict)
    ]
    if len(identifiers) != len(programs) or any(not item for item in identifiers):
        raise PromotionError("diagnostic program record is invalid")
    if len(identifiers) != len(set(identifiers)):
        raise PromotionError("duplicate diagnostic program record")
    return frozenset(identifiers)


def _read_blinded_events(
    path: Path, selected_repos: dict[str, str]
) -> dict[str, Any]:
    programs = set()
    reuse_by_program: Counter[str] = Counter()
    tool_counts: Counter[str] = Counter()
    feature_values: dict[str, dict[str, set[Any]]] = defaultdict(
        lambda: {feature: set() for feature in STATIC_FEATURES}
    )
    event_count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise PromotionError(
                    f"invalid canonical event on line {line_number}"
                ) from error
            if not isinstance(event, dict):
                raise PromotionError("canonical event is not an object")
            program = str(event.get("program_id") or "")
            repo = str(event.get("repo") or "")
            tool = str(event.get("tool_name") or "")
            if program not in selected_repos or repo != selected_repos[program]:
                raise PromotionError("canonical event task metadata mismatch")
            if not tool:
                raise PromotionError("canonical event tool name is missing")
            outcome = str(event.get("outcome") or "")
            if outcome not in {"reuse", "terminal", "cancelled", "censored"}:
                raise PromotionError("canonical event outcome is invalid")
            features = event.get("features")
            if not isinstance(features, dict):
                raise PromotionError("canonical event features are missing")
            programs.add(program)
            tool_counts[tool] += 1
            if outcome == "reuse":
                reuse_by_program[program] += 1
            for feature in STATIC_FEATURES:
                value = features.get(feature)
                if not isinstance(value, (str, int, float, bool, type(None))):
                    raise PromotionError("static feature is not scalar")
                feature_values[program][feature].add(value)
            event_count += 1
    if not event_count:
        raise PromotionError("canonical event file is empty")

    static_present: Counter[str] = Counter()
    static_missing: Counter[str] = Counter()
    for program in selected_repos:
        for feature in STATIC_FEATURES:
            values = feature_values[program][feature]
            if len(values) != 1:
                raise PromotionError(
                    f"static feature {feature} varies within a task"
                )
            if next(iter(values)) is None:
                static_missing[feature] += 1
            else:
                static_present[feature] += 1
    return {
        "programs": frozenset(programs),
        "reuse_by_program": Counter(
            {program: reuse_by_program[program] for program in programs}
        ),
        "tool_counts": tool_counts,
        "static_present": static_present,
        "static_missing": static_missing,
        "event_count": event_count,
    }


def _gap_counts(
    diagnostics: dict[str, Any], programs: frozenset[str]
) -> dict[str, int]:
    values = diagnostics.get("reuse_events_by_program")
    if not isinstance(values, dict) or set(map(str, values)) != set(programs):
        raise PromotionError("reuse count task set is not exact")
    result = {}
    for program, value in values.items():
        if type(value) is not int:
            raise PromotionError("reuse count must be an integer")
        count = value
        if count < 0:
            raise PromotionError("reuse count must be a non-negative integer")
        result[str(program)] = count
    return result


def _diagnostic_counts(
    diagnostics: dict[str, Any], programs: frozenset[str]
) -> tuple[Counter[str], Counter[str]]:
    records = diagnostics["programs"]
    failures: Counter[str] = Counter()
    exits: Counter[str] = Counter()
    for record in records:
        program = str(record.get("instance_id") or "")
        if program not in programs:
            raise PromotionError("unexpected diagnostic program")
        status = str(record.get("exit_status") or "")
        if not status:
            raise PromotionError("diagnostic exit status is missing")
        exits[status] += 1
        categories = record.get("failure_categories")
        if not isinstance(categories, list):
            raise PromotionError("failure categories are missing")
        failures.update(map(str, categories))
    declared = diagnostics.get("failure_counts")
    if not isinstance(declared, dict):
        raise PromotionError("diagnostic failure counts are missing")
    declared_counts = Counter(
        {str(key): int(value) for key, value in declared.items()}
    )
    if any(value < 0 for value in declared_counts.values()):
        raise PromotionError("diagnostic failure count is negative")
    if failures != declared_counts:
        raise PromotionError("diagnostic failure counts are inconsistent")
    return failures, exits


def _verify_summary_counts(
    audit: dict[str, Any],
    event_data: dict[str, Any],
    selected_repos: dict[str, str],
) -> None:
    summary = audit.get("data_summary")
    if not isinstance(summary, dict):
        raise PromotionError("bundle audit data summary is missing")
    expected = {
        "events": event_data["event_count"],
        "programs": len(event_data["programs"]),
        "repos": len(set(selected_repos.values())),
        "reuse_events": sum(event_data["reuse_by_program"].values()),
        "tools": len(event_data["tool_counts"]),
    }
    for field, value in expected.items():
        if summary.get(field) != value:
            raise PromotionError(f"bundle audit summary {field} is inconsistent")


def _aggregate_verified_blocks(
    *,
    inputs: list[dict[str, Any]],
    frozen_evidence: dict[str, Any],
    blocks: list[_BlockEvidence],
    block_count_ok: bool,
    frozen_evidence_unchanged: bool,
) -> dict[str, Any]:
    programs = frozenset().union(*(block.programs for block in blocks))
    repos = frozenset().union(*(block.repos for block in blocks))
    gap_counts = [count for block in blocks for count in block.gap_counts]
    reuse_gaps = sum(gap_counts)
    scheduled_tasks = sum(len(block.programs) for block in blocks)
    aggregate = {
        "scheduled_tasks": scheduled_tasks,
        "observed_programs": len(programs),
        "unique_repositories": len(repos),
        "reuse_gaps": reuse_gaps,
        "canonical_events": sum(block.event_count for block in blocks),
    }
    gap_statistics = _gap_count_statistics(gap_counts)
    checks = {
        "exactly_three_blocks": block_count_ok,
        "frozen_pilot_definition_verified": True,
        "frozen_pilot_evidence_unchanged": frozen_evidence_unchanged,
        "resolved_config_invariants_match": True,
        "all_blocks_hard_integrity_verified": True,
        "program_sets_pairwise_disjoint": True,
        "exactly_thirty_scheduled_tasks": scheduled_tasks == 30,
        "exactly_thirty_observed_programs": len(programs) == 30,
        "at_least_ten_repositories": len(repos) >= 10,
        "at_least_one_hundred_fifty_reuse_gaps": reuse_gaps >= 150,
    }
    hard_gate_passed = all(checks.values())
    lower = gap_statistics["one_sided_90pct_mean_lower_bound"]
    mean = gap_statistics["mean"]
    if hard_gate_passed and lower >= 5.56 and mean >= 6.12:
        decision = "MAIN_180"
    elif (
        hard_gate_passed
        and lower >= 4.44
        and mean >= 4.89
        and reuse_gaps >= 150
    ):
        decision = "MAIN_225"
    else:
        decision = "PILOT_STOP"

    failures: Counter[str] = Counter()
    exits: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    static_present: Counter[str] = Counter()
    static_missing: Counter[str] = Counter()
    for block in blocks:
        failures.update(block.failure_counts)
        exits.update(block.exit_status_counts)
        tools.update(block.tool_counts)
        static_present.update(block.static_present)
        static_missing.update(block.static_missing)
    static_counts = {
        feature: {
            "scheduled_tasks": scheduled_tasks,
            "present": static_present[feature],
            "missing": static_missing[feature],
        }
        for feature in STATIC_FEATURES
    }
    return {
        "schema_version": PROMOTION_SCHEMA,
        "decision": decision,
        "hard_gate_passed": hard_gate_passed,
        "hard_gate_checks": checks,
        "inputs": inputs,
        "frozen_evidence": frozen_evidence,
        "validation_errors": [],
        "aggregate_counts": aggregate,
        "gap_count_statistics": gap_statistics,
        "diagnostic_counts": {
            "failure_categories": dict(sorted(failures.items())),
            "exit_statuses": dict(sorted(exits.items())),
            "tool_event_frequencies": dict(sorted(tools.items())),
            "static_feature_availability": static_counts,
        },
        "blinding": {
            "latency_values_or_statistics_emitted": False,
            "gap_associations_by_tool_repo_or_feature_emitted": False,
            "static_feature_unit": "scheduled_task",
        },
    }


def _stopped_integrity_report(
    *,
    inputs: list[dict[str, Any]],
    frozen_evidence: dict[str, Any],
    errors: list[dict[str, Any]],
    block_count_ok: bool,
    verified_blocks: int,
    disjoint: bool,
    config_invariants_match: bool,
    frozen_definition_verified: bool,
    frozen_evidence_unchanged: bool,
) -> dict[str, Any]:
    return {
        "schema_version": PROMOTION_SCHEMA,
        "decision": "PILOT_STOP",
        "hard_gate_passed": False,
        "hard_gate_checks": {
            "exactly_three_blocks": block_count_ok,
            "frozen_pilot_definition_verified": frozen_definition_verified,
            "frozen_pilot_evidence_unchanged": frozen_evidence_unchanged,
            "resolved_config_invariants_match": config_invariants_match,
            "all_blocks_hard_integrity_verified": False,
            "program_sets_pairwise_disjoint": disjoint,
            "exactly_thirty_scheduled_tasks": False,
            "exactly_thirty_observed_programs": False,
            "at_least_ten_repositories": False,
            "at_least_one_hundred_fifty_reuse_gaps": False,
        },
        "inputs": inputs,
        "frozen_evidence": frozen_evidence,
        "verified_blocks": verified_blocks,
        "validation_errors": errors,
        "aggregate_counts": None,
        "gap_count_statistics": None,
        "diagnostic_counts": None,
        "blinding": {
            "latency_values_or_statistics_emitted": False,
            "gap_associations_by_tool_repo_or_feature_emitted": False,
            "static_feature_unit": "scheduled_task",
        },
    }


def _gap_count_statistics(values: list[int]) -> dict[str, Any]:
    if len(values) < 2:
        raise PromotionError("at least two task gap counts are required")
    mean = statistics.fmean(values)
    variance = statistics.variance(values)
    standard_error = math.sqrt(variance / len(values))
    critical = _student_t_ppf(0.90, len(values) - 1)
    lower = mean - critical * standard_error
    return {
        "n_scheduled_tasks": len(values),
        "mean": mean,
        "sample_variance": variance,
        "quantiles": {
            "p00": _linear_quantile(values, 0.00),
            "p10": _linear_quantile(values, 0.10),
            "p25": _linear_quantile(values, 0.25),
            "p50": _linear_quantile(values, 0.50),
            "p75": _linear_quantile(values, 0.75),
            "p90": _linear_quantile(values, 0.90),
            "p100": _linear_quantile(values, 1.00),
        },
        "one_sided_90pct_mean_lower_bound": lower,
        "confidence_bound_method": {
            "name": "one_sample_student_t_lower_bound",
            "confidence_level": 0.90,
            "degrees_of_freedom": len(values) - 1,
            "critical_value": critical,
            "formula": "mean - t_ppf(0.90, n - 1) * s / sqrt(n)",
            "implementation": (
                "standard-library regularized incomplete beta and bisection"
            ),
        },
        "quantile_method": "linear interpolation at h=(n-1)*p",
    }


def _linear_quantile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _student_t_ppf(probability: float, degrees_of_freedom: int) -> float:
    if not 0.5 < probability < 1.0:
        raise ValueError("Student t probability must be within (0.5, 1)")
    if degrees_of_freedom < 1:
        raise ValueError("Student t degrees of freedom must be positive")
    low = 0.0
    high = 1.0
    while _student_t_cdf(high, degrees_of_freedom) < probability:
        high *= 2.0
    for _ in range(100):
        middle = (low + high) / 2.0
        if _student_t_cdf(middle, degrees_of_freedom) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _student_t_cdf(value: float, degrees_of_freedom: int) -> float:
    if value == 0.0:
        return 0.5
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    tail = 0.5 * _regularized_incomplete_beta(
        x, degrees_of_freedom / 2.0, 0.5
    )
    return 1.0 - tail if value > 0.0 else tail


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError("incomplete beta x must be within [0, 1]")
    if x in {0.0, 1.0}:
        return x
    log_factor = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    factor = math.exp(log_factor)
    if x < (a + 1.0) / (a + b + 2.0):
        return factor * _beta_continued_fraction(a, b, x) / a
    return 1.0 - factor * _beta_continued_fraction(b, a, 1.0 - x) / b


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    max_iterations = 200
    epsilon = 3.0e-14
    floor = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < floor:
        d = floor
    d = 1.0 / d
    result = d
    for iteration in range(1, max_iterations + 1):
        even = 2 * iteration
        coefficient = (
            iteration * (b - iteration) * x
            / ((qam + even) * (a + even))
        )
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        result *= d * c
        coefficient = -(
            (a + iteration)
            * (qab + iteration)
            * x
            / ((a + even) * (qap + even))
        )
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) <= epsilon:
            return result
    raise ArithmeticError("incomplete beta continued fraction did not converge")


def _sets_are_pairwise_disjoint(values: Iterable[frozenset[str]]) -> bool:
    observed = set()
    for value in values:
        if observed & value:
            return False
        observed.update(value)
    return True


def _unique_string_set(value: Any, label: str) -> frozenset[str]:
    if not isinstance(value, list):
        raise PromotionError(f"{label} are missing")
    converted = [str(item) for item in value]
    if any(not item for item in converted) or len(converted) != len(
        set(converted)
    ):
        raise PromotionError(f"{label} must be non-empty and unique")
    return frozenset(converted)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PromotionError(f"JSON root is not an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
