"""Deterministic, blinded freeze of E1c confirmatory main acquisition shards."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1c_promotion import build_promotion_audit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPEC_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_spec_v5.json"
)
DEFAULT_PREREGISTRATION_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_preregistration_v5.json"
)
SPEC_SCHEMA_V1 = "ml_ttl_e1c_main_freeze_spec_v1"
SPEC_SCHEMA_V2 = "ml_ttl_e1c_main_freeze_spec_v2"
SPEC_SCHEMA_V3 = "ml_ttl_e1c_main_freeze_spec_v3"
SPEC_SCHEMA_V4 = "ml_ttl_e1c_main_freeze_spec_v4"
SPEC_SCHEMA_V5 = "ml_ttl_e1c_main_freeze_spec_v5"
PREREGISTRATION_SCHEMA_V1 = "ml_ttl_e1c_main_preregistration_v1"
PREREGISTRATION_SCHEMA_V2 = "ml_ttl_e1c_main_preregistration_v2"
PREREGISTRATION_SCHEMA_V3 = "ml_ttl_e1c_main_preregistration_v3"
PREREGISTRATION_SCHEMA_V4 = "ml_ttl_e1c_main_preregistration_v4"
PREREGISTRATION_SCHEMA_V5 = "ml_ttl_e1c_main_preregistration_v5"
PROMOTION_SCHEMA = "ml_ttl_e1c_pilot_promotion_v1"
SELECTION_SCHEMA = "ml_ttl_e1c_main_selection_manifest_v1"
PAYLOAD_SCHEMA = "ml_ttl_e1c_main_selection_payload_v1"
COLLECTION_SCHEMA = "ml_ttl_e1c_collection_config_v3"
ALLOWED_DECISIONS = frozenset({"MAIN_180", "MAIN_225"})
MANIFEST_SCHEMA = "ml_ttl_e1c_manifest_v1"
RAW_SELECTION_SCHEMA = "ml_ttl_e1c_selection_v1"
PILOT_SELECTION_SCHEMA = "ml_ttl_e1c_pilot_selection_manifest_v2"
HISTORICAL_V2_SPEC_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_spec_v2.json"
)
HISTORICAL_V2_SPEC_SHA256 = (
    "bc3bee2ccc0e4418122ebb2dca93a0b49d008112eb721e58e1ccf5d6eef2d0af"
)
HISTORICAL_V2_PREREGISTRATION_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_preregistration_v2.json"
)
HISTORICAL_V2_PREREGISTRATION_SHA256 = (
    "1e7ba82e880717d6a3a532a1a97736d2a6a5eac3e114fc24bdd7e8015047bf54"
)
HISTORICAL_V3_SPEC_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_spec_v3.json"
)
HISTORICAL_V3_SPEC_SHA256 = (
    "a9d8e46e8cf005d359273a3487a76549c9e9777482eadb08a60c075820576f20"
)
HISTORICAL_V3_PREREGISTRATION_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_preregistration_v3.json"
)
HISTORICAL_V3_PREREGISTRATION_SHA256 = (
    "e619c4ff63be3e5c312ad45f9c9dbef3e3ba033dbe3c485e7d1a9bb46d1717bc"
)
V3_AMENDMENT_SUMMARY = (
    "promotion invariant excludes collector-generated execution metadata"
)
V3_EXCLUDED_EXECUTION_FIELDS = [
    "executed_at_utc",
    "command",
    "raw_run",
    "result_run",
]
V4_AMENDMENT_SUMMARY = "pilot b1 successful retry2 identity substitution"
V4_ALLOWED_IDENTITY_FIELDS = ["run_id", "source_id"]
V4_ORIGINAL_B1_CONFIG_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/pilot_b1_single_4090_v3.json"
)
V4_ORIGINAL_B1_CONFIG_SHA256 = (
    "ae79420e58a5804b14a0e2ade61e68c912103616986fb9fab57e78eb087df4c8"
)
V4_RETRY1_B1_CONFIG_PATH = (
    PROJECT_ROOT
    / "experiments/e1c/configs/pilot_b1_single_4090_v3_retry1.json"
)
V4_RETRY1_B1_CONFIG_SHA256 = (
    "4fab615e765b6e77002ffc449e51588d6159691193d1530bb5e305710ef93b85"
)
V4_RETRY2_B1_CONFIG_PATH = (
    PROJECT_ROOT
    / "experiments/e1c/configs/pilot_b1_single_4090_v3_retry2.json"
)
V4_RETRY2_B1_CONFIG_SHA256 = (
    "1870de947daeb32562fc8a1523f832c41a04da0fea22174a3b7aae449516a2f5"
)
V4_PROMOTION_PATH = (
    PROJECT_ROOT
    / "results/e1c/e1c_20260728_pilot_promotion_qwen3_8b_single_4090_v3.json"
)
V4_PROMOTION_SHA256 = (
    "4d73217133be0ff84f733ba65bebf09f54bcdfb018101ed45f1c5dbcc780431e"
)
V4_RETRY2_RESULT_MANIFEST_PATH = (
    PROJECT_ROOT
    / "results/e1c/e1c_20260728_pilot_b1_qwen3_8b_single_4090_v3_retry2"
    / "hashes/MANIFEST.json"
)
V4_RETRY2_RESULT_MANIFEST_SHA256 = (
    "d4443b2ed4e80c6748fbdad1555ebfac4b78d1cbf7f59bda6ac3bb99a39988a8"
)
V4_RETRY2_RAW_SELECTION_PATH = (
    PROJECT_ROOT
    / "data/e1/swebench_real/runs"
    / "e1c_20260728_pilot_b1_qwen3_8b_single_4090_v3_retry2"
    / "dataset/selection_manifest.json"
)
V4_RETRY2_RAW_SELECTION_SHA256 = (
    "4848bae89a2f92b0456d0638d645fe41ec0d2f351f1f84d7a53006ee1f2b0e95"
)
V4_FAILED_ATTEMPTS = (
    {
        "run_id": "e1c_20260728_pilot_b1_qwen3_8b_single_4090_v3",
        "config_path": V4_ORIGINAL_B1_CONFIG_PATH,
        "config_sha256": V4_ORIGINAL_B1_CONFIG_SHA256,
        "status_sha256": (
            "7d080f5de5f4c590ad0df4974f62682125d537d0b20ff4db998af75b50fae908"
        ),
        "preflight_sha256": (
            "649fb52e7e68ede260dd423a8941d12b85510a2462ac034926860a15b626b3ce"
        ),
        "manifest_sha256": (
            "8c41b56749cc7edba07d675fc7a08a0e4ab0916f9bc3e0058fdfa9fb6a775cea"
        ),
    },
    {
        "run_id": "e1c_20260728_pilot_b1_qwen3_8b_single_4090_v3_retry1",
        "config_path": V4_RETRY1_B1_CONFIG_PATH,
        "config_sha256": V4_RETRY1_B1_CONFIG_SHA256,
        "status_sha256": (
            "dd9d511f32ef3c533d839f05b7c07cecf85bac74f4af58c0c23c992c6c1870eb"
        ),
        "preflight_sha256": (
            "67d5ebbdf7b7161513ce088e425d351145afe5f27677e39c0e8c4a807ca63d7c"
        ),
        "manifest_sha256": (
            "ae2cc9a04cfbfc5b62f3685a0b6ae8677940202626c160ba7d63caeab96a6c85"
        ),
    },
)
HISTORICAL_V4_SPEC_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_spec_v4.json"
)
HISTORICAL_V4_SPEC_SHA256 = (
    "306c3aa3c5d9cffc42265c14adc6df6edbb43a5a73e94e2a73eb8cffaf7850f7"
)
HISTORICAL_V4_PREREGISTRATION_PATH = (
    PROJECT_ROOT / "experiments/e1c/configs/main_freeze_preregistration_v4.json"
)
HISTORICAL_V4_PREREGISTRATION_SHA256 = (
    "c5ecc062bb5503a99c0265a88b2fbe1374aa98eee450473eae6d0bc44a5cceb6"
)
HISTORICAL_V4_PREREGISTRATION_SIDECAR_PATH = (
    PROJECT_ROOT
    / "experiments/e1c/configs/main_freeze_preregistration_v4.sha256"
)
HISTORICAL_V4_PREREGISTRATION_SIDECAR_SHA256 = (
    "5adf6a4d56028b7bf3a5401a1b7e106a6806197623960d604de90aa2e2d4d806"
)
V4_MAIN_FREEZE_ROOT = (
    PROJECT_ROOT / "experiments/e1c/configs/main_20260729_v4"
)
V4_MAIN_SELECTION_MANIFEST_PATH = V4_MAIN_FREEZE_ROOT / "selection_manifest.json"
V4_MAIN_SELECTION_MANIFEST_SHA256 = (
    "216016e1f2e85fa6a0ce21708b09ccf6ad236304282bbcfb8c6eb04633a298f4"
)
V4_MAIN_SELECTION_SIDECAR_PATH = (
    V4_MAIN_FREEZE_ROOT / "selection_manifest.sha256"
)
V4_MAIN_SELECTION_SIDECAR_SHA256 = (
    "5acd9515c06b8ca52b2f7c764f8cb583ff5a4af2ee62144aaf0993278163987a"
)
V4_MAIN_S00_CONFIG_PATH = (
    V4_MAIN_FREEZE_ROOT / "main180_s00_single_4090_v3.json"
)
V4_MAIN_S00_CONFIG_SHA256 = (
    "cd13f46543dfcce962c04370cc5f4943364ef28ef6b66debb2ed8e4740050def"
)
V5_AMENDMENT_SUMMARY = "main s00 pre-workload retry1 identity substitution"
V5_RETRY_SHARD_INDEX = 0
V5_RETRY_RUN_ID = (
    "e1c_20260728_main180_s00_qwen3_8b_single_4090_v3_retry1"
)
V5_RETRY_SOURCE_ID = (
    "e1c_swebench_main180_s00_qwen3_8b_single_4090_v3_retry1"
)
V5_RETRY_FILENAME = "main180_s00_single_4090_v3_retry1.json"
V5_SHARED_CONFIG_DIFFERENCES = [
    "selection.freeze_spec_sha256",
    "selection.selection_manifest",
]
V5_S00_CONFIG_DIFFERENCES = [
    "run_id",
    "source_id",
    *V5_SHARED_CONFIG_DIFFERENCES,
]
V5_FAILED_S00_RUN_ID = "e1c_20260728_main180_s00_qwen3_8b_single_4090_v3"
V5_FAILED_S00_RAW_RUN = (
    PROJECT_ROOT / "data/e1/swebench_real/runs" / V5_FAILED_S00_RUN_ID
)
V5_FAILED_S00_RESULT_RUN = PROJECT_ROOT / "results/e1c" / V5_FAILED_S00_RUN_ID
V5_FAILED_S00_STATUS_PATH = V5_FAILED_S00_RESULT_RUN / "summary/status.json"
V5_FAILED_S00_STATUS_SHA256 = (
    "77c18b745432498ca703aa3e9557ebfa721023627749f8d34f0491462dc528ac"
)
V5_FAILED_S00_PREFLIGHT_PATH = (
    V5_FAILED_S00_RESULT_RUN / "summary/preflight.json"
)
V5_FAILED_S00_PREFLIGHT_SHA256 = (
    "e974083d31f20d0d48cde6f6f44870a6235bd3cabe80b32947c658ac290fe454"
)
V5_FAILED_S00_MANIFEST_PATH = (
    V5_FAILED_S00_RESULT_RUN / "hashes/MANIFEST.json"
)
V5_FAILED_S00_MANIFEST_SHA256 = (
    "40e33b5112df83a8c32a249d4439c494898477059fe63ac84628b7d5364f1ccc"
)
V2_FROZEN_ROLE_PATHS = {
    "generator_module": PROJECT_ROOT / "src/ml_ttl/e1c_main_freeze.py",
    "generator_cli": PROJECT_ROOT / "experiments/e1c/freeze_main.py",
    "promotion_module": PROJECT_ROOT / "src/ml_ttl/e1c_promotion.py",
    "collector_module": PROJECT_ROOT / "src/ml_ttl/e1c_collection.py",
    "trace_module": PROJECT_ROOT / "src/ml_ttl/e1_trace.py",
    "evaluator_module": PROJECT_ROOT / "src/ml_ttl/e1_predictability.py",
    "agent_config": (
        PROJECT_ROOT
        / "experiments/e1c/configs/agents/swebench_qwen3_nothink_obs2k_v3.yaml"
    ),
    "protocol_document": PROJECT_ROOT / "docs/e1/E1C_MAIN_FREEZE.md",
}


class MainFreezeError(ValueError):
    """Raised when main selection cannot be reproduced fail-closed."""


@dataclass(frozen=True)
class MetadataRecord:
    """Allowed metadata fields for one deterministic selection candidate."""

    source_index: int
    instance_id: str
    repo: str
    problem_statement: str
    created_at: str

    def projection(self, fields: Iterable[str]) -> dict[str, Any]:
        """Return the declared metadata projection for this record."""
        values = {
            "source_index": self.source_index,
            "instance_id": self.instance_id,
            "repo": self.repo,
            "problem_statement": self.problem_statement,
            "created_at": self.created_at,
        }
        return {field: values[field] for field in fields}


def create_main_freeze(
    promotion_path: Path,
    output_dir: Path,
    *,
    spec_path: Path = DEFAULT_SPEC_PATH,
    preregistration_path: Path = DEFAULT_PREREGISTRATION_PATH,
) -> dict[str, Any]:
    """Create an immutable main selection manifest and acquisition configs.

    Args:
        promotion_path: Frozen blinded pilot promotion report.
        output_dir: New directory for the main freeze artifacts.
        spec_path: Preregistered main freeze specification.
        preregistration_path: Hash manifest freezing the generator and spec.

    Returns:
        The selection manifest written to ``output_dir``.

    Raises:
        FileExistsError: If ``output_dir`` already exists.
        MainFreezeError: If any provenance or selection invariant fails.
    """
    output = Path(output_dir).resolve()
    manifest, configs = prepare_main_freeze(
        promotion_path,
        output,
        spec_path=spec_path,
        preregistration_path=preregistration_path,
    )
    output.mkdir(parents=True, exist_ok=False)
    output_entries = []
    for filename, config in configs:
        path = output / filename
        _write_json_exclusive(path, config)
        output_entries.append(
            {
                "artifact": "collection_config",
                "path": filename,
                "sha256": _sha256(path),
            }
        )
    manifest["outputs"] = output_entries
    manifest_path = output / "selection_manifest.json"
    _write_json_exclusive(manifest_path, manifest)
    manifest_sha256 = _sha256(manifest_path)
    sidecar = output / "selection_manifest.sha256"
    with sidecar.open("x", encoding="ascii") as handle:
        handle.write(f"{manifest_sha256}  selection_manifest.json\n")
    verify_main_freeze(output)
    return manifest


def prepare_main_freeze(
    promotion_path: Path,
    output_dir: Path,
    *,
    spec_path: Path = DEFAULT_SPEC_PATH,
    preregistration_path: Path = DEFAULT_PREREGISTRATION_PATH,
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Prepare main artifacts in memory after verifying all frozen inputs."""
    preregistration = _verify_preregistration(
        Path(preregistration_path), Path(spec_path)
    )
    spec = _read_json(Path(spec_path))
    _validate_spec(spec)
    resolved_promotion_path = Path(promotion_path).resolve()
    if _is_v5_spec(spec) and (
        resolved_promotion_path != V4_PROMOTION_PATH.resolve()
        or _sha256(resolved_promotion_path) != V4_PROMOTION_SHA256
    ):
        raise MainFreezeError("v5 requires the immutable blinded promotion")
    promotion = _read_json(resolved_promotion_path)
    _validate_promotion_contract(promotion, spec)

    source_paths = _resolve_source_paths(spec)
    configs = {
        label: _read_json(path)
        for label, path in source_paths.items()
        if label != "metadata"
    }
    records = _read_metadata(source_paths["metadata"])
    projection = _verify_metadata_projection(records, spec)
    if _uses_strong_freeze_contract(spec):
        _verify_v2_pilot_contract(spec, configs)
    pilot_inputs = _verify_promotion_evidence(
        promotion,
        tuple(configs[f"pilot_config_{index}"] for index in range(3)),
        selection_manifest_path=source_paths["pilot_manifest"],
        agent_config_path=_resolve_project_or_absolute(
            spec["collection_template"]["paths"]["agent_config_path"]
        ),
    )
    development_inputs = (
        _verify_development_evidence(spec, configs)
        if _uses_strong_freeze_contract(spec)
        else []
    )
    evidence_membership = {
        item["config_label"]: list(item["instance_ids"])
        for item in (*development_inputs, *pilot_inputs)
    }
    excluded, exclusion_sources = _development_exclusions(
        configs,
        spec,
        evidence_membership=(
            evidence_membership if _uses_strong_freeze_contract(spec) else None
        ),
    )
    expected_pilot_ids = _pilot_manifest_ids(configs["pilot_manifest"])
    observed_pilot_ids = frozenset(
        instance_id
        for item in pilot_inputs
        for instance_id in item["instance_ids"]
    )
    configured_pilot_ids = frozenset(
        instance_id
        for index in range(3)
        for instance_id in configs[f"pilot_config_{index}"]["selection"][
            "instance_ids"
        ]
    )
    if not (
        observed_pilot_ids == configured_pilot_ids == expected_pilot_ids
    ):
        raise MainFreezeError(
            "pilot raw, config, and selection-manifest task sets differ"
        )
    if not observed_pilot_ids <= excluded:
        raise MainFreezeError("one or more observed pilot tasks are not excluded")

    input_entries = _input_provenance(
        preregistration_path=Path(preregistration_path),
        spec_path=Path(spec_path),
        promotion_path=Path(promotion_path),
        source_paths=source_paths,
        development_inputs=development_inputs,
        pilot_inputs=pilot_inputs,
        preregistration=preregistration,
    )
    return build_main_artifacts(
        spec=spec,
        promotion=promotion,
        records=records,
        excluded=excluded,
        exclusion_sources=exclusion_sources,
        metadata_projection=projection,
        output_dir=Path(output_dir).resolve(),
        input_provenance=input_entries,
    )


def build_main_artifacts(
    *,
    spec: dict[str, Any],
    promotion: dict[str, Any],
    records: tuple[MetadataRecord, ...],
    excluded: frozenset[str],
    exclusion_sources: dict[str, list[str]],
    metadata_projection: dict[str, Any],
    output_dir: Path,
    input_provenance: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[tuple[str, dict[str, Any]]]]:
    """Build deterministic manifest and configs from already verified inputs."""
    _validate_spec(spec)
    _validate_promotion_contract(promotion, spec)
    task_count = int(spec["decision_task_counts"][promotion["decision"]])
    selected, repo_summary = _select_tasks(
        records,
        excluded,
        task_count,
        int(spec["selection_algorithm"]["minimum_tasks_per_repository"]),
    )
    source_repo_count = len(repo_summary)
    main_repo_count = sum(record["quota"] > 0 for record in repo_summary)
    algorithm = spec["selection_algorithm"]
    if source_repo_count != int(algorithm["expected_source_repository_count"]):
        raise MainFreezeError("source repository count differs from freeze spec")
    if main_repo_count != int(algorithm["expected_main_repository_count"]):
        raise MainFreezeError("main repository count differs from freeze spec")
    split_counts = _assign_planned_splits(selected)
    shard_size = int(spec["block_design"]["acquisition_shard_size"])
    analysis_size = int(spec["block_design"]["analysis_block_size"])
    shards = _assign_acquisition_shards(
        selected,
        shard_size=shard_size,
        analysis_block_size=analysis_size,
    )
    payload = _selection_payload(
        spec=spec,
        promotion=promotion,
        selected=selected,
        repo_summary=repo_summary,
        shards=shards,
        split_counts=split_counts,
        excluded=excluded,
        metadata_projection=metadata_projection,
    )
    payload_sha256 = _sha256_bytes(_canonical_json_bytes(payload))
    if _uses_strong_freeze_contract(spec) and metadata_projection.get(
        "verified_sha256"
    ) == spec["metadata_projection"]["sha256"]:
        expected_payload = spec["expected_selection_payload_sha256"].get(
            str(promotion["decision"])
        )
        if payload_sha256 != expected_payload:
            raise MainFreezeError(
                "main selection payload differs from preregistered branch hash"
            )
    manifest_path = output_dir / "selection_manifest.json"
    configs = _collection_configs(
        spec=spec,
        promotion=promotion,
        shards=shards,
        task_count=task_count,
        manifest_path=manifest_path,
        payload_sha256=payload_sha256,
        metadata_projection=metadata_projection,
        input_provenance=input_provenance,
    )
    if (
        _is_v5_spec(spec)
        and task_count == 180
        and metadata_projection.get("verified_sha256")
        == spec["metadata_projection"]["sha256"]
    ):
        _verify_v5_generated_configs(configs)
    exhausted_repos = sorted(
        record["repo"]
        for record in repo_summary
        if record["source_tasks"] > 0 and record["eligible_tasks"] == 0
    )
    manifest = {
        "schema_version": SELECTION_SCHEMA,
        "material_passport": {
            "origin_skill": "academic-research-suite/experiment-agent",
            "origin_mode": "experiment specification and reproducibility",
            "origin_date": "2026-07-28",
            "verification_status": "FROZEN_AFTER_BLINDED_PROMOTION",
        },
        "freeze_id": spec["freeze_id"],
        "promotion": {
            "decision": promotion["decision"],
            "task_count": task_count,
            "consumed_fields": [
                "schema_version",
                "decision",
                "hard_gate_passed",
                "hard_gate_checks",
                "inputs",
                "blinding",
            ],
            "latency_or_benefit_values_consumed": False,
        },
        "metadata_projection": metadata_projection,
        "development_exclusion": {
            "unique_task_count": len(excluded),
            "instance_ids": sorted(excluded),
            "source_membership": exclusion_sources,
        },
        "selection_algorithm": spec["selection_algorithm"],
        "block_design": spec["block_design"],
        "summary": {
            "selected_tasks": len(selected),
            "source_repositories": source_repo_count,
            "selected_repositories": main_repo_count,
            "repositories_exhausted_by_development": exhausted_repos,
            "acquisition_shards": len(shards),
            "analysis_blocks": len(
                {task["analysis_block_index"] for task in selected}
            ),
            "planned_split_tasks": split_counts,
        },
        "input_artifacts": input_provenance,
        "selection_payload_sha256": payload_sha256,
        "selection_payload_canonical_json": (
            "compact JSON with sorted keys and one trailing newline"
        ),
        "selection_payload": payload,
        "claim_boundary": spec["claim_boundary"],
    }
    return manifest, configs


def verify_main_freeze(output_dir: Path) -> dict[str, Any]:
    """Independently rebuild and verify one immutable main freeze directory."""
    output = Path(output_dir).resolve()
    manifest_path = output / "selection_manifest.json"
    sidecar_path = output / "selection_manifest.sha256"
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != SELECTION_SCHEMA:
        raise MainFreezeError("unsupported main selection manifest schema")
    expected_sidecar = f"{_sha256(manifest_path)}  selection_manifest.json\n"
    if sidecar_path.read_text(encoding="ascii") != expected_sidecar:
        raise MainFreezeError("main selection manifest sidecar hash mismatch")

    inputs = {
        str(entry["label"]): entry for entry in manifest["input_artifacts"]
    }
    for entry in inputs.values():
        path = Path(str(entry["path"]))
        if _sha256(path) != entry["sha256"]:
            raise MainFreezeError(f"input artifact hash mismatch: {path}")
    rebuilt, configs = prepare_main_freeze(
        Path(inputs["promotion"]["path"]),
        output,
        spec_path=Path(inputs["freeze_spec"]["path"]),
        preregistration_path=Path(inputs["preregistration"]["path"]),
    )
    declared_outputs = manifest.get("outputs")
    if not isinstance(declared_outputs, list):
        raise MainFreezeError("main selection outputs are missing")
    expected_outputs = []
    config_by_name = dict(configs)
    for entry in declared_outputs:
        filename = str(entry.get("path") or "")
        path = output / filename
        if filename not in config_by_name:
            raise MainFreezeError(f"unexpected main output: {filename}")
        if _sha256(path) != entry.get("sha256"):
            raise MainFreezeError(f"main output hash mismatch: {filename}")
        observed = _read_json(path)
        if observed != config_by_name[filename]:
            raise MainFreezeError(f"main config is not reproducible: {filename}")
        expected_outputs.append(entry)
    if set(config_by_name) != {
        str(entry["path"]) for entry in expected_outputs
    }:
        raise MainFreezeError("main output set is incomplete")
    rebuilt["outputs"] = expected_outputs
    if rebuilt != manifest:
        raise MainFreezeError("main selection manifest is not reproducible")
    return manifest


def _validate_spec(spec: dict[str, Any]) -> None:
    if spec.get("schema_version") not in {
        SPEC_SCHEMA_V1,
        SPEC_SCHEMA_V2,
        SPEC_SCHEMA_V3,
        SPEC_SCHEMA_V4,
        SPEC_SCHEMA_V5,
    }:
        raise MainFreezeError("unsupported main freeze spec schema")
    decisions = spec.get("decision_task_counts")
    if decisions != {"MAIN_180": 180, "MAIN_225": 225}:
        raise MainFreezeError("main decision branches must remain 180 and 225")
    projection = spec.get("metadata_projection")
    expected_fields = [
        "source_index",
        "instance_id",
        "repo",
        "problem_statement",
        "created_at",
    ]
    if not isinstance(projection, dict) or projection.get(
        "record_fields"
    ) != expected_fields:
        raise MainFreezeError("main metadata projection fields changed")
    design = spec.get("block_design", {})
    if int(design.get("acquisition_shard_size", 0)) != 10:
        raise MainFreezeError("main acquisition shards must contain ten tasks")
    if int(design.get("analysis_block_size", 0)) != 20:
        raise MainFreezeError("main analysis blocks must contain twenty tasks")
    if int(
        spec.get("development_exclusion", {}).get(
            "expected_unique_task_count", 0
        )
    ) != 35:
        raise MainFreezeError("main must exclude exactly 35 development tasks")
    if not _uses_strong_freeze_contract(spec):
        return
    expected_hashes = spec.get("expected_selection_payload_sha256")
    if not isinstance(expected_hashes, dict) or set(expected_hashes) != set(
        ALLOWED_DECISIONS
    ):
        raise MainFreezeError("strong freeze branch payload hashes are incomplete")
    if any(
        not _is_sha256(value) for value in expected_hashes.values()
    ):
        raise MainFreezeError("strong freeze branch payload hash is invalid")
    exclusion = spec["development_exclusion"]
    if exclusion.get("require_exact_source_agreement") is not True:
        raise MainFreezeError("strong freeze development evidence must agree exactly")
    evidence = spec.get("development_evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"smoke", "canary"}:
        raise MainFreezeError(
            "strong freeze development evidence declaration is incomplete"
        )
    smoke_required = {
        "raw_run",
        "result_run",
        "run_id",
        "required_decision",
        "result_manifest_sha256",
        "selection_manifest_sha256",
    }
    canary_required = {
        "raw_run",
        "source_result_run",
        "reaudit_result_run",
        "source_run_id",
        "reaudit_run_id",
        "required_decision",
        "source_result_manifest_sha256",
        "reaudit_result_manifest_sha256",
        "selection_manifest_sha256",
    }
    if not smoke_required <= set(evidence["smoke"]):
        raise MainFreezeError("strong freeze smoke evidence declaration is incomplete")
    if not canary_required <= set(evidence["canary"]):
        raise MainFreezeError("strong freeze canary evidence declaration is incomplete")
    declared_hashes = [
        evidence["smoke"]["result_manifest_sha256"],
        evidence["smoke"]["selection_manifest_sha256"],
        evidence["canary"]["source_result_manifest_sha256"],
        evidence["canary"]["reaudit_result_manifest_sha256"],
        evidence["canary"]["selection_manifest_sha256"],
    ]
    if any(not _is_sha256(value) for value in declared_hashes):
        raise MainFreezeError("strong freeze development evidence hash is invalid")
    template = spec.get("collection_template")
    if not isinstance(template, dict):
        raise MainFreezeError("strong freeze collection template is missing")
    expected_dgp = {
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
    if template.get("data_generating_process") != expected_dgp:
        raise MainFreezeError("strong freeze data-generating process changed")
    expected_agent = V2_FROZEN_ROLE_PATHS["agent_config"].resolve()
    configured_agent = Path(
        str(template.get("paths", {}).get("agent_config_path") or "")
    ).resolve()
    if configured_agent != expected_agent:
        raise MainFreezeError("strong freeze agent config path changed")
    if int(template.get("agent", {}).get("max_completion_tokens", 0)) != 2048:
        raise MainFreezeError("strong freeze completion-token limit changed")
    if int(template.get("server", {}).get("max_model_len", 0)) != 16384:
        raise MainFreezeError("strong freeze context limit changed")
    if _is_v3_spec(spec):
        _verify_v3_mechanical_amendment(spec)
    if _is_v4_spec(spec):
        _verify_v4_mechanical_amendment(spec)
    if _is_v5_spec(spec):
        _verify_v5_mechanical_amendment(spec)


def _uses_strong_freeze_contract(spec: dict[str, Any]) -> bool:
    """Return whether immutable evidence and branch hashes are required."""
    return spec.get("schema_version") in {
        SPEC_SCHEMA_V2,
        SPEC_SCHEMA_V3,
        SPEC_SCHEMA_V4,
        SPEC_SCHEMA_V5,
    }


def _is_v3_spec(spec: dict[str, Any]) -> bool:
    return spec.get("schema_version") == SPEC_SCHEMA_V3


def _is_v4_spec(spec: dict[str, Any]) -> bool:
    return spec.get("schema_version") == SPEC_SCHEMA_V4


def _is_v5_spec(spec: dict[str, Any]) -> bool:
    return spec.get("schema_version") == SPEC_SCHEMA_V5


def _verify_v3_mechanical_amendment(spec: dict[str, Any]) -> None:
    if _sha256(HISTORICAL_V2_SPEC_PATH) != HISTORICAL_V2_SPEC_SHA256:
        raise MainFreezeError("historical v2 freeze spec hash changed")
    amendment = spec.get("mechanical_amendment")
    expected_amendment = {
        "base_spec_path": _portable_path(HISTORICAL_V2_SPEC_PATH),
        "base_spec_sha256": HISTORICAL_V2_SPEC_SHA256,
        "revision": V3_AMENDMENT_SUMMARY,
        "excluded_collector_generated_top_level_fields": (
            V3_EXCLUDED_EXECUTION_FIELDS
        ),
        "scientific_contract_changed": False,
    }
    if amendment != expected_amendment:
        raise MainFreezeError("v3 mechanical amendment record changed")
    if spec.get("freeze_id") != "e1c_20260728_main_freeze_v3":
        raise MainFreezeError("v3 freeze ID changed")
    expected_naming = {
        "run_id_template": (
            "e1c_20260728_main{task_count}_s{shard_index:02d}_"
            "qwen3_8b_single_4090_v3"
        ),
        "source_id_template": (
            "e1c_swebench_main{task_count}_s{shard_index:02d}_"
            "qwen3_8b_single_4090_v3"
        ),
        "config_filename_template": (
            "main{task_count}_s{shard_index:02d}_single_4090_v3.json"
        ),
    }
    if spec.get("output_naming") != expected_naming:
        raise MainFreezeError("v3 output naming changed")

    base = _read_json(HISTORICAL_V2_SPEC_PATH)
    candidate = deepcopy(spec)
    for value in (base, candidate):
        value.pop("schema_version", None)
        value.pop("freeze_id", None)
        value.pop("expected_selection_payload_sha256", None)
        value.pop("output_naming", None)
        value.pop("mechanical_amendment", None)
    if _canonical_json_bytes(base) != _canonical_json_bytes(candidate):
        raise MainFreezeError(
            "v3 scientific contract differs from historical v2 freeze spec"
        )


def _verify_v4_mechanical_amendment(spec: dict[str, Any]) -> None:
    if _sha256(HISTORICAL_V3_SPEC_PATH) != HISTORICAL_V3_SPEC_SHA256:
        raise MainFreezeError("historical v3 freeze spec hash changed")
    amendment = spec.get("mechanical_amendment")
    expected_amendment = {
        "base_spec_path": _portable_path(HISTORICAL_V3_SPEC_PATH),
        "base_spec_sha256": HISTORICAL_V3_SPEC_SHA256,
        "revision": V4_AMENDMENT_SUMMARY,
        "pilot_config_index": 1,
        "original_config_path": _portable_path(V4_ORIGINAL_B1_CONFIG_PATH),
        "original_config_sha256": V4_ORIGINAL_B1_CONFIG_SHA256,
        "replacement_config_path": _portable_path(V4_RETRY2_B1_CONFIG_PATH),
        "replacement_config_sha256": V4_RETRY2_B1_CONFIG_SHA256,
        "allowed_config_field_differences": V4_ALLOWED_IDENTITY_FIELDS,
        "promotion_path": _portable_path(V4_PROMOTION_PATH),
        "promotion_sha256": V4_PROMOTION_SHA256,
        "retry2_result_manifest_path": _portable_path(
            V4_RETRY2_RESULT_MANIFEST_PATH
        ),
        "retry2_result_manifest_sha256": (
            V4_RETRY2_RESULT_MANIFEST_SHA256
        ),
        "retry2_raw_selection_path": _portable_path(
            V4_RETRY2_RAW_SELECTION_PATH
        ),
        "retry2_raw_selection_sha256": V4_RETRY2_RAW_SELECTION_SHA256,
        "scientific_design_changed": False,
        "artifact_admissibility_changed": True,
        "outcome_fields_used_for_amendment": False,
        "selection_payload_changed": False,
    }
    if amendment != expected_amendment:
        raise MainFreezeError("v4 mechanical amendment record changed")
    if spec.get("phase") != "after_pilot_promotion":
        raise MainFreezeError("v4 freeze phase changed")
    if spec.get("freeze_id") != "e1c_20260728_main_freeze_v3":
        raise MainFreezeError("v4 scientific freeze ID changed")

    evidence = {
        V4_ORIGINAL_B1_CONFIG_PATH: V4_ORIGINAL_B1_CONFIG_SHA256,
        V4_RETRY2_B1_CONFIG_PATH: V4_RETRY2_B1_CONFIG_SHA256,
        V4_PROMOTION_PATH: V4_PROMOTION_SHA256,
        V4_RETRY2_RESULT_MANIFEST_PATH: V4_RETRY2_RESULT_MANIFEST_SHA256,
        V4_RETRY2_RAW_SELECTION_PATH: V4_RETRY2_RAW_SELECTION_SHA256,
    }
    for path, expected_sha256 in evidence.items():
        if _sha256(path) != expected_sha256:
            raise MainFreezeError(f"v4 amendment evidence hash changed: {path}")
    _verify_v4_retry_identity()
    _verify_v4_failed_attempts(spec)

    base = _read_json(HISTORICAL_V3_SPEC_PATH)
    candidate = deepcopy(spec)
    base["inputs"]["pilot_configs"][1] = _portable_path(
        V4_RETRY2_B1_CONFIG_PATH
    )
    for value in (base, candidate):
        value.pop("schema_version", None)
        value.pop("phase", None)
        value.pop("mechanical_amendment", None)
        value.pop("failed_attempt_evidence", None)
    if _canonical_json_bytes(base) != _canonical_json_bytes(candidate):
        raise MainFreezeError(
            "v4 scientific contract differs from historical v3 freeze spec"
        )


def _verify_v4_retry_identity() -> None:
    configs = [
        _read_json(V4_ORIGINAL_B1_CONFIG_PATH),
        _read_json(V4_RETRY1_B1_CONFIG_PATH),
        _read_json(V4_RETRY2_B1_CONFIG_PATH),
    ]
    original = configs[0]
    for candidate in configs[1:]:
        _verify_v4_retry_config_pair(original, candidate)
    replacement = configs[2]
    if replacement.get("run_id") != (
        "e1c_20260728_pilot_b1_qwen3_8b_single_4090_v3_retry2"
    ):
        raise MainFreezeError("v4 replacement run identity changed")


def _verify_v4_retry_config_pair(
    original: dict[str, Any], candidate: dict[str, Any]
) -> None:
    changed_fields = sorted(
        key
        for key in set(original) | set(candidate)
        if original.get(key) != candidate.get(key)
    )
    if changed_fields != V4_ALLOWED_IDENTITY_FIELDS:
        raise MainFreezeError("v4 retry config differs beyond run identity")
    normalized = deepcopy(candidate)
    base = deepcopy(original)
    for value in (base, normalized):
        for field in V4_ALLOWED_IDENTITY_FIELDS:
            value.pop(field, None)
    if _canonical_json_bytes(base) != _canonical_json_bytes(normalized):
        raise MainFreezeError("v4 retry config normalization differs")


def _verify_v4_failed_attempts(spec: dict[str, Any]) -> None:
    expected = []
    for record in V4_FAILED_ATTEMPTS:
        run_id = str(record["run_id"])
        raw_run = PROJECT_ROOT / "data/e1/swebench_real/runs" / run_id
        result_run = PROJECT_ROOT / "results/e1c" / run_id
        expected.append(
            {
                "run_id": run_id,
                "config_path": _portable_path(Path(record["config_path"])),
                "config_sha256": record["config_sha256"],
                "raw_run": _portable_path(raw_run),
                "result_run": _portable_path(result_run),
                "status_path": _portable_path(
                    result_run / "summary/status.json"
                ),
                "status_sha256": record["status_sha256"],
                "preflight_path": _portable_path(
                    result_run / "summary/preflight.json"
                ),
                "preflight_sha256": record["preflight_sha256"],
                "manifest_path": _portable_path(
                    result_run / "hashes/MANIFEST.json"
                ),
                "manifest_sha256": record["manifest_sha256"],
                "required_decision": "COLLECTION_FAILED",
                "forbidden_workload_artifact_roots": [
                    "canonical",
                    "trajectories",
                ],
            }
        )
    if spec.get("failed_attempt_evidence") != expected:
        raise MainFreezeError("v4 failed-attempt evidence declaration changed")

    for declaration in expected:
        raw_run = _resolve_existing_dir(declaration["raw_run"])
        result_run = _resolve_existing_dir(declaration["result_run"])
        paths = {
            "config": _resolve_project_or_absolute(declaration["config_path"]),
            "status": _resolve_project_or_absolute(declaration["status_path"]),
            "preflight": _resolve_project_or_absolute(
                declaration["preflight_path"]
            ),
            "manifest": _resolve_project_or_absolute(
                declaration["manifest_path"]
            ),
        }
        hashes = {
            "config": declaration["config_sha256"],
            "status": declaration["status_sha256"],
            "preflight": declaration["preflight_sha256"],
            "manifest": declaration["manifest_sha256"],
        }
        if any(_sha256(paths[label]) != value for label, value in hashes.items()):
            raise MainFreezeError("v4 failed-attempt evidence hash changed")
        status = _read_json(paths["status"])
        if status.get("run_id") != declaration["run_id"]:
            raise MainFreezeError("v4 failed-attempt run identity changed")
        if status.get("stage") != "pilot" or status.get("decision") != (
            declaration["required_decision"]
        ):
            raise MainFreezeError("v4 failed-attempt status changed")
        manifest = _read_json(paths["manifest"])
        _verify_v4_failed_manifest(manifest, raw_run, result_run, paths)
        for relative in declaration["forbidden_workload_artifact_roots"]:
            root = raw_run / relative
            if _contains_files(root):
                raise MainFreezeError(
                    "v4 failed attempt contains workload artifacts"
                )


def _contains_files(root: Path) -> bool:
    return root.is_dir() and any(path.is_file() for path in root.rglob("*"))


def _verify_v4_failed_manifest(
    manifest: dict[str, Any],
    raw_run: Path,
    result_run: Path,
    required_paths: dict[str, Path],
) -> None:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise MainFreezeError("v4 failed-attempt manifest outputs are missing")
    declared_paths = set()
    roots = (raw_run.resolve(), result_run.resolve())
    for entry in outputs:
        path = Path(str(entry.get("path") or ""))
        resolved = path.resolve(strict=True)
        if not any(resolved.is_relative_to(root) for root in roots):
            raise MainFreezeError("v4 failed manifest output escaped run roots")
        if resolved in declared_paths or _sha256(resolved) != entry.get("sha256"):
            raise MainFreezeError("v4 failed manifest output hash changed")
        declared_paths.add(resolved)
    if not {required_paths["status"], required_paths["preflight"]} <= (
        declared_paths
    ):
        raise MainFreezeError("v4 failed manifest omits status or preflight")
    inputs = manifest.get("inputs_and_code")
    config_path = required_paths["config"].resolve()
    config_hashes = [
        entry.get("sha256")
        for entry in inputs
        if Path(str(entry.get("path") or "")).resolve() == config_path
    ] if isinstance(inputs, list) else []
    if config_hashes != [_sha256(config_path)] * len(config_hashes) or not (
        config_hashes
    ):
        raise MainFreezeError("v4 failed manifest config input changed")


def _verify_v5_mechanical_amendment(spec: dict[str, Any]) -> None:
    _verify_v4_mechanical_amendment(_read_json(HISTORICAL_V4_SPEC_PATH))
    historical = {
        HISTORICAL_V4_SPEC_PATH: HISTORICAL_V4_SPEC_SHA256,
        HISTORICAL_V4_PREREGISTRATION_PATH: (
            HISTORICAL_V4_PREREGISTRATION_SHA256
        ),
        HISTORICAL_V4_PREREGISTRATION_SIDECAR_PATH: (
            HISTORICAL_V4_PREREGISTRATION_SIDECAR_SHA256
        ),
        V4_MAIN_SELECTION_MANIFEST_PATH: V4_MAIN_SELECTION_MANIFEST_SHA256,
        V4_MAIN_SELECTION_SIDECAR_PATH: V4_MAIN_SELECTION_SIDECAR_SHA256,
        V4_MAIN_S00_CONFIG_PATH: V4_MAIN_S00_CONFIG_SHA256,
        V5_FAILED_S00_STATUS_PATH: V5_FAILED_S00_STATUS_SHA256,
        V5_FAILED_S00_PREFLIGHT_PATH: V5_FAILED_S00_PREFLIGHT_SHA256,
        V5_FAILED_S00_MANIFEST_PATH: V5_FAILED_S00_MANIFEST_SHA256,
    }
    for path, expected_sha256 in historical.items():
        if _sha256(path) != expected_sha256:
            raise MainFreezeError(f"v5 amendment evidence hash changed: {path}")
    if spec.get("phase") != "after_main_s00_failed_before_workload":
        raise MainFreezeError("v5 freeze phase changed")
    if spec.get("freeze_id") != "e1c_20260728_main_freeze_v3":
        raise MainFreezeError("v5 scientific freeze ID changed")

    expected_amendment = {
        "base_spec_path": _portable_path(HISTORICAL_V4_SPEC_PATH),
        "base_spec_sha256": HISTORICAL_V4_SPEC_SHA256,
        "base_preregistration_path": _portable_path(
            HISTORICAL_V4_PREREGISTRATION_PATH
        ),
        "base_preregistration_sha256": (
            HISTORICAL_V4_PREREGISTRATION_SHA256
        ),
        "base_preregistration_sidecar_path": _portable_path(
            HISTORICAL_V4_PREREGISTRATION_SIDECAR_PATH
        ),
        "base_preregistration_sidecar_sha256": (
            HISTORICAL_V4_PREREGISTRATION_SIDECAR_SHA256
        ),
        "revision": V5_AMENDMENT_SUMMARY,
        "retry_shard_index": V5_RETRY_SHARD_INDEX,
        "allowed_shared_config_differences": V5_SHARED_CONFIG_DIFFERENCES,
        "allowed_s00_config_differences": V5_S00_CONFIG_DIFFERENCES,
        "scientific_design_changed": False,
        "artifact_admissibility_changed": True,
        "outcome_fields_used_for_amendment": False,
        "selection_payload_changed": False,
    }
    if spec.get("mechanical_amendment") != expected_amendment:
        raise MainFreezeError("v5 mechanical amendment record changed")
    expected_override = {
        "shard_index": V5_RETRY_SHARD_INDEX,
        "base_config_path": _portable_path(V4_MAIN_S00_CONFIG_PATH),
        "base_config_sha256": V4_MAIN_S00_CONFIG_SHA256,
        "replacement_filename": V5_RETRY_FILENAME,
        "replacement_run_id": V5_RETRY_RUN_ID,
        "replacement_source_id": V5_RETRY_SOURCE_ID,
    }
    if spec.get("collection_identity_override") != expected_override:
        raise MainFreezeError("v5 collection identity override changed")
    _verify_v5_failed_s00(spec)
    _verify_v5_base_freeze()

    base = _read_json(HISTORICAL_V4_SPEC_PATH)
    candidate = deepcopy(spec)
    for value in (base, candidate):
        value.pop("schema_version", None)
        value.pop("phase", None)
        value.pop("mechanical_amendment", None)
        value.pop("main_s00_failed_evidence", None)
        value.pop("collection_identity_override", None)
    if _canonical_json_bytes(base) != _canonical_json_bytes(candidate):
        raise MainFreezeError(
            "v5 scientific contract differs from historical v4 freeze spec"
        )


def _verify_v5_base_freeze() -> None:
    manifest = _read_json(V4_MAIN_SELECTION_MANIFEST_PATH)
    sidecar = V4_MAIN_SELECTION_SIDECAR_PATH.read_text(encoding="ascii")
    expected_sidecar = (
        f"{V4_MAIN_SELECTION_MANIFEST_SHA256}  selection_manifest.json\n"
    )
    if sidecar != expected_sidecar:
        raise MainFreezeError("v5 base main selection sidecar changed")
    if manifest.get("schema_version") != SELECTION_SCHEMA:
        raise MainFreezeError("v5 base main selection schema changed")
    if manifest.get("selection_payload_sha256") != (
        "bbac315ec85049d83a27d7ae026c37536f773b7e369f187c554f7cbe4f9a5b0b"
    ):
        raise MainFreezeError("v5 base main selection payload changed")
    promotion = manifest.get("promotion")
    if not isinstance(promotion, dict) or promotion.get("decision") != "MAIN_180":
        raise MainFreezeError("v5 base main promotion changed")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 18:
        raise MainFreezeError("v5 base main output count changed")
    observed = set()
    for entry in outputs:
        filename = str(entry.get("path") or "")
        path = (V4_MAIN_FREEZE_ROOT / filename).resolve()
        if path.parent != V4_MAIN_FREEZE_ROOT.resolve() or path in observed:
            raise MainFreezeError("v5 base main output path changed")
        if _sha256(path) != entry.get("sha256"):
            raise MainFreezeError("v5 base main output hash changed")
        observed.add(path)
    if V4_MAIN_S00_CONFIG_PATH.resolve() not in observed:
        raise MainFreezeError("v5 base main s00 config is missing")


def _verify_v5_failed_s00(spec: dict[str, Any]) -> None:
    expected = {
        "run_id": V5_FAILED_S00_RUN_ID,
        "raw_run": _portable_path(V5_FAILED_S00_RAW_RUN),
        "result_run": _portable_path(V5_FAILED_S00_RESULT_RUN),
        "base_config_path": _portable_path(V4_MAIN_S00_CONFIG_PATH),
        "base_config_sha256": V4_MAIN_S00_CONFIG_SHA256,
        "status_path": _portable_path(V5_FAILED_S00_STATUS_PATH),
        "status_sha256": V5_FAILED_S00_STATUS_SHA256,
        "preflight_path": _portable_path(V5_FAILED_S00_PREFLIGHT_PATH),
        "preflight_sha256": V5_FAILED_S00_PREFLIGHT_SHA256,
        "manifest_path": _portable_path(V5_FAILED_S00_MANIFEST_PATH),
        "manifest_sha256": V5_FAILED_S00_MANIFEST_SHA256,
        "required_stage": "main",
        "required_decision": "COLLECTION_FAILED",
        "forbidden_artifact_roots": [
            "server",
            "canonical",
            "trajectories",
        ],
        "forbidden_artifact_files": [
            "logs/server.log",
            "logs/workload.log",
        ],
    }
    if spec.get("main_s00_failed_evidence") != expected:
        raise MainFreezeError("v5 failed s00 evidence declaration changed")
    status = _read_json(V5_FAILED_S00_STATUS_PATH)
    if status.get("run_id") != V5_FAILED_S00_RUN_ID:
        raise MainFreezeError("v5 failed s00 run identity changed")
    if status.get("stage") != expected["required_stage"] or status.get(
        "decision"
    ) != expected["required_decision"]:
        raise MainFreezeError("v5 failed s00 status changed")
    required_paths = {
        "config": V4_MAIN_S00_CONFIG_PATH.resolve(),
        "status": V5_FAILED_S00_STATUS_PATH.resolve(),
        "preflight": V5_FAILED_S00_PREFLIGHT_PATH.resolve(),
        "manifest": V5_FAILED_S00_MANIFEST_PATH.resolve(),
    }
    _verify_v4_failed_manifest(
        _read_json(V5_FAILED_S00_MANIFEST_PATH),
        V5_FAILED_S00_RAW_RUN,
        V5_FAILED_S00_RESULT_RUN,
        required_paths,
    )
    for relative in expected["forbidden_artifact_roots"]:
        if _contains_files(V5_FAILED_S00_RAW_RUN / relative):
            raise MainFreezeError("v5 failed s00 contains runtime artifacts")
    for relative in expected["forbidden_artifact_files"]:
        if (V5_FAILED_S00_RAW_RUN / relative).exists():
            raise MainFreezeError("v5 failed s00 contains runtime artifacts")

    resolved = _read_json(V5_FAILED_S00_RAW_RUN / "config/resolved.json")
    base_config = _read_json(V4_MAIN_S00_CONFIG_PATH)
    for field in V3_EXCLUDED_EXECUTION_FIELDS:
        resolved.pop(field, None)
    if _canonical_json_bytes(resolved) != _canonical_json_bytes(base_config):
        raise MainFreezeError("v5 failed s00 resolved config differs from freeze")


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(
        character in "0123456789abcdef" for character in text
    )


def _validate_promotion_contract(
    promotion: dict[str, Any], spec: dict[str, Any]
) -> None:
    if promotion.get("schema_version") != PROMOTION_SCHEMA:
        raise MainFreezeError("unsupported pilot promotion schema")
    decision = str(promotion.get("decision") or "")
    if decision not in ALLOWED_DECISIONS:
        raise MainFreezeError("pilot promotion did not authorize E1 main")
    if decision not in spec["decision_task_counts"]:
        raise MainFreezeError("promotion decision is absent from freeze spec")
    if promotion.get("hard_gate_passed") is not True:
        raise MainFreezeError("pilot promotion hard gate did not pass")
    checks = promotion.get("hard_gate_checks")
    if not isinstance(checks, dict) or not checks:
        raise MainFreezeError("pilot promotion checks are missing")
    if any(value is not True for value in checks.values()):
        raise MainFreezeError("one or more pilot promotion checks failed")
    blinding = promotion.get("blinding")
    if not isinstance(blinding, dict):
        raise MainFreezeError("pilot promotion blinding record is missing")
    if blinding.get("latency_values_or_statistics_emitted") is not False:
        raise MainFreezeError("pilot promotion exposed latency statistics")
    if (
        blinding.get("gap_associations_by_tool_repo_or_feature_emitted")
        is not False
    ):
        raise MainFreezeError("pilot promotion exposed gap associations")


def _read_metadata(path: Path) -> tuple[MetadataRecord, ...]:
    records = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for source_index, line in enumerate(handle):
            if not line.strip():
                continue
            value = json.loads(line)
            instance_id = str(value.get("instance_id") or "")
            repo = str(value.get("repo") or "")
            problem = str(value.get("problem_statement") or "")
            created_at = str(value.get("created_at") or "")
            if not all((instance_id, repo, problem, created_at)):
                raise MainFreezeError(
                    f"metadata row {source_index} lacks an allowed field"
                )
            if instance_id in seen:
                raise MainFreezeError(f"duplicate metadata task: {instance_id}")
            seen.add(instance_id)
            records.append(
                MetadataRecord(
                    source_index=source_index,
                    instance_id=instance_id,
                    repo=repo,
                    problem_statement=problem,
                    created_at=created_at,
                )
            )
    return tuple(records)


def _verify_metadata_projection(
    records: tuple[MetadataRecord, ...], spec: dict[str, Any]
) -> dict[str, Any]:
    declaration = spec["metadata_projection"]
    if len(records) != int(declaration["expected_record_count"]):
        raise MainFreezeError("metadata record count differs from freeze spec")
    fields = tuple(map(str, declaration["record_fields"]))
    projection = [record.projection(fields) for record in records]
    observed = _sha256_bytes(_canonical_json_bytes(projection))
    if observed != declaration["sha256"]:
        raise MainFreezeError("metadata allowed-field projection hash mismatch")
    return {
        **declaration,
        "observed_record_count": len(records),
        "verified_sha256": observed,
    }


def _select_tasks(
    records: tuple[MetadataRecord, ...],
    excluded: frozenset[str],
    task_count: int,
    minimum_per_repo: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_ids = {record.instance_id for record in records}
    missing = sorted(excluded - all_ids)
    if missing:
        raise MainFreezeError(f"excluded tasks missing from metadata: {missing}")
    source_counts = Counter(record.repo for record in records)
    excluded_counts = Counter(
        record.repo for record in records if record.instance_id in excluded
    )
    eligible_by_repo: dict[str, list[MetadataRecord]] = defaultdict(list)
    for record in records:
        if record.instance_id not in excluded:
            eligible_by_repo[record.repo].append(record)
    eligible_counts = {
        repo: len(eligible_by_repo.get(repo, [])) for repo in source_counts
    }
    quotas = _proportional_quotas(
        eligible_counts, task_count, minimum_per_repo
    )
    selected = []
    for repo in sorted(source_counts):
        candidates = sorted(
            eligible_by_repo.get(repo, []),
            key=lambda row: (
                row.created_at,
                row.source_index,
                row.instance_id,
            ),
        )
        quota = quotas[repo]
        for selected_rank, candidate_rank in enumerate(
            _systematic_midpoint_ranks(len(candidates), quota)
        ):
            row = candidates[candidate_rank]
            selected.append(
                {
                    "source_index": row.source_index,
                    "instance_id": row.instance_id,
                    "repo": row.repo,
                    "created_at": row.created_at,
                    "problem_chars": len(row.problem_statement),
                    "problem_lines": len(row.problem_statement.splitlines()),
                    "problem_code_fences": row.problem_statement.count("```"),
                    "within_repo_eligible_rank": candidate_rank,
                    "within_repo_selected_rank": selected_rank,
                    "within_repo_eligible_count": len(candidates),
                    "within_repo_quota": quota,
                }
            )
    if len(selected) != task_count:
        raise MainFreezeError("main selector produced the wrong task count")
    if len({task["instance_id"] for task in selected}) != task_count:
        raise MainFreezeError("main selector produced duplicate tasks")
    total_eligible = sum(eligible_counts.values())
    repo_summary = []
    for repo in sorted(source_counts):
        ideal = Fraction(task_count * eligible_counts[repo], total_eligible)
        repo_summary.append(
            {
                "repo": repo,
                "source_tasks": source_counts[repo],
                "development_tasks": excluded_counts[repo],
                "eligible_tasks": eligible_counts[repo],
                "ideal_quota_numerator": ideal.numerator,
                "ideal_quota_denominator": ideal.denominator,
                "quota": quotas[repo],
            }
        )
    return selected, repo_summary


def _proportional_quotas(
    eligible_counts: dict[str, int],
    task_count: int,
    minimum_per_repo: int,
) -> dict[str, int]:
    eligible_total = sum(eligible_counts.values())
    if task_count > eligible_total:
        raise MainFreezeError("main task count exceeds eligible metadata")
    repositories = [
        repo for repo in sorted(eligible_counts) if eligible_counts[repo] > 0
    ]
    lower = {
        repo: min(minimum_per_repo, eligible_counts[repo])
        for repo in repositories
    }
    if sum(lower.values()) > task_count:
        raise MainFreezeError("main size cannot cover repository lower bounds")
    ideal = {
        repo: Fraction(task_count * eligible_counts[repo], eligible_total)
        for repo in repositories
    }
    quota = {
        repo: min(
            eligible_counts[repo],
            max(lower[repo], math.floor(ideal[repo])),
        )
        for repo in repositories
    }
    while sum(quota.values()) > task_count:
        candidates = [repo for repo in repositories if quota[repo] > lower[repo]]
        if not candidates:
            raise MainFreezeError("repository quotas cannot be reduced")
        repo = min(
            candidates,
            key=lambda value: (
                -(Fraction(quota[value]) - ideal[value]),
                value,
            ),
        )
        quota[repo] -= 1
    while sum(quota.values()) < task_count:
        candidates = [
            repo
            for repo in repositories
            if quota[repo] < eligible_counts[repo]
        ]
        if not candidates:
            raise MainFreezeError("repository quotas cannot be increased")
        repo = min(
            candidates,
            key=lambda value: (
                -(ideal[value] - Fraction(quota[value])),
                value,
            ),
        )
        quota[repo] += 1
    return {repo: quota.get(repo, 0) for repo in sorted(eligible_counts)}


def _systematic_midpoint_ranks(population: int, sample: int) -> tuple[int, ...]:
    if sample < 0 or sample > population:
        raise MainFreezeError("systematic sample size is invalid")
    if sample == 0:
        return ()
    ranks = tuple(
        ((2 * index + 1) * population) // (2 * sample)
        for index in range(sample)
    )
    if len(set(ranks)) != sample or ranks[-1] >= population:
        raise MainFreezeError("systematic midpoint ranks are not unique")
    return ranks


def _assign_planned_splits(selected: list[dict[str, Any]]) -> dict[str, int]:
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in selected:
        by_repo[str(task["repo"])].append(task)
    counts = Counter()
    for repo in sorted(by_repo):
        tasks = sorted(
            by_repo[repo],
            key=lambda task: (
                task["created_at"],
                task["source_index"],
                task["instance_id"],
            ),
        )
        size = len(tasks)
        train = max(1, int(size * 0.6))
        validation = max(1, int(size * 0.2))
        if train + validation >= size:
            validation = 1
            train = size - 2
        if train < 1:
            raise MainFreezeError(f"repository cannot span three splits: {repo}")
        for index, task in enumerate(tasks):
            if index < train:
                split = "train"
            elif index < train + validation:
                split = "validation"
            else:
                split = "test"
            task["planned_split"] = split
            task["within_repo_split_rank"] = index
            counts[split] += 1
    if set(counts) != {"train", "validation", "test"}:
        raise MainFreezeError("planned split is incomplete")
    return {name: counts[name] for name in ("train", "validation", "test")}


def _assign_acquisition_shards(
    selected: list[dict[str, Any]],
    *,
    shard_size: int,
    analysis_block_size: int,
) -> list[list[dict[str, Any]]]:
    shard_capacities = [shard_size] * (len(selected) // shard_size)
    remainder = len(selected) % shard_size
    if remainder:
        shard_capacities.append(remainder)
    shards: list[list[dict[str, Any]]] = [
        [] for _ in range(len(shard_capacities))
    ]
    shards_per_analysis = analysis_block_size // shard_size
    if analysis_block_size % shard_size or shards_per_analysis < 1:
        raise MainFreezeError("analysis block and shard sizes are incompatible")
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in selected:
        by_repo[str(task["repo"])].append(task)
    ordered_repos = sorted(by_repo, key=lambda repo: (len(by_repo[repo]), repo))
    for repo_index, repo in enumerate(ordered_repos):
        tasks = sorted(
            by_repo[repo],
            key=lambda task: int(task["within_repo_selected_rank"]),
        )
        for task_index, task in enumerate(tasks):
            available = [
                index
                for index, capacity in enumerate(shard_capacities)
                if len(shards[index]) < capacity
            ]
            preferred = (repo_index + task_index) % len(shards)
            shard_index = min(
                available,
                key=lambda index: (
                    sum(item["repo"] == repo for item in shards[index]),
                    _repo_count_in_analysis(
                        shards,
                        index,
                        repo,
                        shards_per_analysis,
                    ),
                    Fraction(len(shards[index]), shard_capacities[index]),
                    (index - preferred) % len(shards),
                    index,
                ),
            )
            shards[shard_index].append(task)
    if [len(shard) for shard in shards] != shard_capacities:
        raise MainFreezeError("acquisition shard capacities are not exact")
    for shard_index, shard in enumerate(shards):
        shard.sort(
            key=lambda task: (
                task["within_repo_selected_rank"],
                task["repo"],
                task["created_at"],
                task["source_index"],
                task["instance_id"],
            )
        )
        analysis_index = shard_index // shards_per_analysis
        for execution_slot, task in enumerate(shard):
            task["acquisition_shard_index"] = shard_index
            task["analysis_block_index"] = analysis_index
            task["execution_slot"] = execution_slot
    return shards


def _repo_count_in_analysis(
    shards: list[list[dict[str, Any]]],
    shard_index: int,
    repo: str,
    shards_per_analysis: int,
) -> int:
    start = (shard_index // shards_per_analysis) * shards_per_analysis
    stop = min(start + shards_per_analysis, len(shards))
    return sum(
        task["repo"] == repo
        for index in range(start, stop)
        for task in shards[index]
    )


def _selection_payload(
    *,
    spec: dict[str, Any],
    promotion: dict[str, Any],
    selected: list[dict[str, Any]],
    repo_summary: list[dict[str, Any]],
    shards: list[list[dict[str, Any]]],
    split_counts: dict[str, int],
    excluded: frozenset[str],
    metadata_projection: dict[str, Any],
) -> dict[str, Any]:
    analysis_blocks: dict[int, list[int]] = defaultdict(list)
    shard_records = []
    for shard_index, tasks in enumerate(shards):
        analysis_index = int(tasks[0]["analysis_block_index"])
        analysis_blocks[analysis_index].append(shard_index)
        shard_records.append(
            {
                "acquisition_shard_index": shard_index,
                "acquisition_shard_id": f"main_s{shard_index:02d}",
                "analysis_block_index": analysis_index,
                "analysis_block_id": f"main_a{analysis_index:02d}",
                "task_count": len(tasks),
                "repository_count": len({task["repo"] for task in tasks}),
                "tasks": tasks,
            }
        )
    analysis_records = []
    for analysis_index in sorted(analysis_blocks):
        member_shards = analysis_blocks[analysis_index]
        tasks = [task for index in member_shards for task in shards[index]]
        analysis_records.append(
            {
                "analysis_block_index": analysis_index,
                "analysis_block_id": f"main_a{analysis_index:02d}",
                "acquisition_shard_indices": member_shards,
                "task_count": len(tasks),
                "repository_count": len({task["repo"] for task in tasks}),
            }
        )
    return {
        "schema_version": PAYLOAD_SCHEMA,
        "freeze_id": spec["freeze_id"],
        "promotion_decision": promotion["decision"],
        "promoted_task_count": len(selected),
        "metadata_projection_sha256": metadata_projection["verified_sha256"],
        "excluded_development_instance_ids": sorted(excluded),
        "repository_allocation": repo_summary,
        "planned_split_counts": split_counts,
        "analysis_blocks": analysis_records,
        "acquisition_shards": shard_records,
    }


def _collection_configs(
    *,
    spec: dict[str, Any],
    promotion: dict[str, Any],
    shards: list[list[dict[str, Any]]],
    task_count: int,
    manifest_path: Path,
    payload_sha256: str,
    metadata_projection: dict[str, Any],
    input_provenance: list[dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    template = spec["collection_template"]
    naming = spec["output_naming"]
    promotion_hash = next(
        entry["sha256"]
        for entry in input_provenance
        if entry["label"] == "promotion"
    )
    spec_hash = next(
        entry["sha256"]
        for entry in input_provenance
        if entry["label"] == "freeze_spec"
    )
    configs = []
    for shard_index, tasks in enumerate(shards):
        analysis_index = int(tasks[0]["analysis_block_index"])
        run_id = str(naming["run_id_template"]).format(
            task_count=task_count,
            shard_index=shard_index,
        )
        filename = str(naming["config_filename_template"]).format(
            task_count=task_count,
            shard_index=shard_index,
        )
        source_id = str(naming["source_id_template"]).format(
            task_count=task_count,
            shard_index=shard_index,
        )
        if (
            _is_v5_spec(spec)
            and task_count == 180
            and shard_index == V5_RETRY_SHARD_INDEX
        ):
            run_id = V5_RETRY_RUN_ID
            source_id = V5_RETRY_SOURCE_ID
            filename = V5_RETRY_FILENAME
        agent = deepcopy(template["agent"])
        seed_base = int(agent.pop("arrival_seed_base"))
        agent["arrival_seed"] = seed_base + shard_index
        integrity = deepcopy(template["integrity"])
        integrity.update(
            {
                "expected_task_count": len(tasks),
                "min_repo_count": len({task["repo"] for task in tasks}),
                "min_reuse_events": (
                    len(tasks)
                    * int(integrity["min_reuse_events_per_program"])
                ),
            }
        )
        config = {
            "schema_version": COLLECTION_SCHEMA,
            "run_id": run_id,
            "stage": "main",
            "source_id": source_id,
            "paths": deepcopy(template["paths"]),
            "selection": {
                "instance_ids": [task["instance_id"] for task in tasks],
                "tasks": [
                    {
                        "instance_id": task["instance_id"],
                        "repo": task["repo"],
                        "created_at": task["created_at"],
                        "planned_split": task["planned_split"],
                        "within_repo_split_rank": task[
                            "within_repo_split_rank"
                        ],
                        "acquisition_shard_index": task[
                            "acquisition_shard_index"
                        ],
                        "analysis_block_index": task["analysis_block_index"],
                        "execution_slot": task["execution_slot"],
                    }
                    for task in tasks
                ],
                "acquisition_shard_id": f"main_s{shard_index:02d}",
                "acquisition_shard_index": shard_index,
                "analysis_block_id": f"main_a{analysis_index:02d}",
                "analysis_block_index": analysis_index,
                "selection_manifest": _portable_path(manifest_path),
                "selection_payload_sha256": payload_sha256,
                "allowed_field_projection_sha256": metadata_projection[
                    "verified_sha256"
                ],
                "freeze_spec_sha256": spec_hash,
                "promotion_sha256": promotion_hash,
                "promotion_decision": promotion["decision"],
                "confirmatory_main": True,
                "benefit_labels_blinded_during_selection": True,
                "excluded_development_task_count": 35,
            },
            "runtime": deepcopy(template["runtime"]),
            "server": deepcopy(template["server"]),
            "agent": agent,
            "integrity": integrity,
            "data_generating_process": deepcopy(
                template.get("data_generating_process", {})
            ),
            "claim_boundary": deepcopy(spec["claim_boundary"]),
        }
        configs.append((filename, config))
    return configs


def _verify_v5_generated_configs(
    configs: list[tuple[str, dict[str, Any]]],
) -> None:
    base_manifest = _read_json(V4_MAIN_SELECTION_MANIFEST_PATH)
    base_outputs = base_manifest.get("outputs")
    if not isinstance(base_outputs, list) or len(base_outputs) != len(configs):
        raise MainFreezeError("v5 generated config count differs from v4")
    candidates = {
        int(config["selection"]["acquisition_shard_index"]): (filename, config)
        for filename, config in configs
    }
    if set(candidates) != set(range(18)):
        raise MainFreezeError("v5 generated shard indices differ from v4")
    for shard_index, entry in enumerate(base_outputs):
        base_filename = str(entry["path"])
        base_path = V4_MAIN_FREEZE_ROOT / base_filename
        base = _read_json(base_path)
        filename, candidate = candidates[shard_index]
        expected_filename = (
            V5_RETRY_FILENAME
            if shard_index == V5_RETRY_SHARD_INDEX
            else base_filename
        )
        if filename != expected_filename:
            raise MainFreezeError("v5 generated config filename changed")
        differences = _nested_difference_paths(base, candidate)
        expected_differences = set(V5_SHARED_CONFIG_DIFFERENCES)
        if shard_index == V5_RETRY_SHARD_INDEX:
            expected_differences.update({"run_id", "source_id"})
            if candidate.get("run_id") != V5_RETRY_RUN_ID or candidate.get(
                "source_id"
            ) != V5_RETRY_SOURCE_ID:
                raise MainFreezeError("v5 s00 retry identity changed")
        if differences != expected_differences:
            raise MainFreezeError(
                "v5 generated config differs outside mechanical whitelist: "
                f"shard={shard_index}, observed={sorted(differences)}, "
                f"expected={sorted(expected_differences)}"
            )


def _nested_difference_paths(
    first: Any, second: Any, prefix: str = ""
) -> set[str]:
    if isinstance(first, dict) and isinstance(second, dict):
        differences = set()
        for key in set(first) | set(second):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in first or key not in second:
                differences.add(path)
                continue
            differences.update(
                _nested_difference_paths(first[key], second[key], path)
            )
        return differences
    return set() if first == second else {prefix}


def _verify_development_evidence(
    spec: dict[str, Any], configs: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Verify immutable smoke and canary evidence against executed configs."""
    declaration = spec["development_evidence"]
    smoke = declaration["smoke"]
    smoke_raw = _resolve_existing_dir(smoke["raw_run"])
    smoke_result = _resolve_existing_dir(smoke["result_run"])
    smoke_run_id = str(smoke["run_id"])
    if smoke_raw.name != smoke_run_id or smoke_result.name != smoke_run_id:
        raise MainFreezeError("smoke evidence directory does not match run_id")
    smoke_manifest_path = smoke_result / "hashes" / "MANIFEST.json"
    smoke_manifest, smoke_outputs = _verify_run_manifest(
        smoke_manifest_path,
        str(smoke["result_manifest_sha256"]),
        (smoke_raw, smoke_result),
    )
    smoke_config_path = _resolve_project_or_absolute(
        spec["inputs"]["smoke_config"]
    )
    _verify_manifest_input(smoke_manifest, smoke_config_path)
    smoke_selection_path = smoke_raw / "dataset" / "selection_manifest.json"
    _require_manifest_output(smoke_outputs, smoke_selection_path)
    if _sha256(smoke_selection_path) != smoke["selection_manifest_sha256"]:
        raise MainFreezeError("smoke selection manifest hash mismatch")
    smoke_status_path = smoke_result / "summary" / "status.json"
    _require_manifest_output(smoke_outputs, smoke_status_path)
    smoke_status = _read_json(smoke_status_path)
    _verify_development_status(
        smoke_status,
        run_id=smoke_run_id,
        stage="smoke",
        decision=str(smoke["required_decision"]),
    )
    smoke_ids = _raw_selection_ids(smoke_selection_path)
    _require_config_selection(
        configs["smoke_config"], smoke_ids, "smoke_config"
    )

    canary = declaration["canary"]
    canary_raw = _resolve_existing_dir(canary["raw_run"])
    source_result = _resolve_existing_dir(canary["source_result_run"])
    reaudit_result = _resolve_existing_dir(canary["reaudit_result_run"])
    source_run_id = str(canary["source_run_id"])
    reaudit_run_id = str(canary["reaudit_run_id"])
    if canary_raw.name != source_run_id or source_result.name != source_run_id:
        raise MainFreezeError("canary source evidence does not match run_id")
    if reaudit_result.name != reaudit_run_id:
        raise MainFreezeError("canary re-audit evidence does not match run_id")
    source_manifest_path = source_result / "hashes" / "MANIFEST.json"
    source_manifest, source_outputs = _verify_run_manifest(
        source_manifest_path,
        str(canary["source_result_manifest_sha256"]),
        (canary_raw, source_result),
    )
    canary_config_path = _resolve_project_or_absolute(
        spec["inputs"]["canary_config"]
    )
    _verify_manifest_input(source_manifest, canary_config_path)
    canary_selection_path = (
        canary_raw / "dataset" / "selection_manifest.json"
    )
    _require_manifest_output(source_outputs, canary_selection_path)
    if _sha256(canary_selection_path) != canary["selection_manifest_sha256"]:
        raise MainFreezeError("canary selection manifest hash mismatch")

    reaudit_manifest_path = reaudit_result / "hashes" / "MANIFEST.json"
    reaudit_manifest, reaudit_outputs = _verify_run_manifest(
        reaudit_manifest_path,
        str(canary["reaudit_result_manifest_sha256"]),
        (canary_raw, reaudit_result),
    )
    _verify_manifest_input(reaudit_manifest, canary_config_path)
    _verify_manifest_input(
        reaudit_manifest,
        source_manifest_path,
        expected_sha256=str(canary["source_result_manifest_sha256"]),
    )
    _require_manifest_output(reaudit_outputs, canary_selection_path)
    reaudit_status_path = reaudit_result / "summary" / "status.json"
    _require_manifest_output(reaudit_outputs, reaudit_status_path)
    reaudit_status = _read_json(reaudit_status_path)
    _verify_development_status(
        reaudit_status,
        run_id=reaudit_run_id,
        stage="canary",
        decision=str(canary["required_decision"]),
    )
    if reaudit_status.get("derived_from_run_id") != source_run_id:
        raise MainFreezeError("canary re-audit source run_id mismatch")
    if reaudit_status.get("source_outputs_verified") is not True:
        raise MainFreezeError("canary re-audit did not verify source outputs")
    if (
        reaudit_status.get("source_manifest_sha256")
        != canary["source_result_manifest_sha256"]
    ):
        raise MainFreezeError("canary re-audit source manifest hash mismatch")
    canary_ids = _raw_selection_ids(canary_selection_path)
    _require_config_selection(
        configs["canary_config"], canary_ids, "canary_config"
    )
    return [
        {
            "config_label": "smoke_config",
            "instance_ids": smoke_ids,
            "artifacts": {
                "smoke_result_manifest": smoke_manifest_path,
                "smoke_raw_selection": smoke_selection_path,
                "smoke_status": smoke_status_path,
            },
        },
        {
            "config_label": "canary_config",
            "instance_ids": canary_ids,
            "artifacts": {
                "canary_source_result_manifest": source_manifest_path,
                "canary_reaudit_result_manifest": reaudit_manifest_path,
                "canary_raw_selection": canary_selection_path,
                "canary_reaudit_status": reaudit_status_path,
            },
        },
    ]


def _verify_run_manifest(
    manifest_path: Path,
    expected_sha256: str,
    allowed_roots: tuple[Path, ...],
) -> tuple[dict[str, Any], frozenset[Path]]:
    """Verify an immutable collection manifest and every declared output."""
    if _sha256(manifest_path) != expected_sha256:
        raise MainFreezeError(f"run manifest hash mismatch: {manifest_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise MainFreezeError("unsupported development run manifest schema")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise MainFreezeError("development run manifest outputs are missing")
    roots = tuple(path.resolve() for path in allowed_roots)
    verified = set()
    for entry in outputs:
        if not isinstance(entry, dict):
            raise MainFreezeError("development manifest output is invalid")
        declared = Path(str(entry.get("path") or ""))
        if not declared.is_absolute():
            raise MainFreezeError("development manifest output is not absolute")
        try:
            actual = declared.resolve(strict=True)
        except FileNotFoundError as error:
            raise MainFreezeError(
                f"development manifest output is missing: {declared}"
            ) from error
        if not any(actual.is_relative_to(root) for root in roots):
            raise MainFreezeError(
                f"development output is outside its run roots: {actual}"
            )
        if actual in verified:
            raise MainFreezeError(f"duplicate development output: {actual}")
        if _sha256(actual) != entry.get("sha256"):
            raise MainFreezeError(f"development output hash mismatch: {actual}")
        verified.add(actual)
    if _sha256(manifest_path) != expected_sha256:
        raise MainFreezeError("development manifest changed during verification")
    return manifest, frozenset(verified)


def _verify_manifest_input(
    manifest: dict[str, Any],
    path: Path,
    *,
    expected_sha256: str | None = None,
) -> None:
    """Require one exact historical input hash in a run manifest."""
    resolved = path.resolve()
    matches = [
        entry
        for entry in manifest.get("inputs_and_code", [])
        if Path(str(entry.get("path") or "")).resolve() == resolved
    ]
    if not matches:
        raise MainFreezeError(f"run manifest omits required input: {resolved}")
    observed = expected_sha256 or _sha256(resolved)
    if any(entry.get("sha256") != observed for entry in matches):
        raise MainFreezeError(f"run manifest input hash mismatch: {resolved}")


def _require_manifest_output(outputs: frozenset[Path], path: Path) -> None:
    if path.resolve() not in outputs:
        raise MainFreezeError(f"run manifest omits required output: {path}")


def _verify_development_status(
    status: dict[str, Any], *, run_id: str, stage: str, decision: str
) -> None:
    if status.get("run_id") != run_id:
        raise MainFreezeError(f"{stage} evidence status run_id mismatch")
    if status.get("stage") != stage:
        raise MainFreezeError(f"{stage} evidence status stage mismatch")
    if status.get("decision") != decision:
        raise MainFreezeError(f"{stage} evidence did not pass its frozen gate")


def _raw_selection_ids(path: Path) -> list[str]:
    selection = _read_json(path)
    if selection.get("schema_version") != RAW_SELECTION_SCHEMA:
        raise MainFreezeError("unsupported development raw selection schema")
    instances = selection.get("instances")
    if not isinstance(instances, list) or not instances:
        raise MainFreezeError("development raw selection is empty")
    identifiers = [
        str(item.get("instance_id") or "")
        for item in instances
        if isinstance(item, dict)
    ]
    if len(identifiers) != len(instances) or any(not item for item in identifiers):
        raise MainFreezeError("development raw selection task is invalid")
    if len(identifiers) != len(set(identifiers)):
        raise MainFreezeError("development raw selection contains duplicates")
    return identifiers


def _require_config_selection(
    config: dict[str, Any], observed: list[str], label: str
) -> None:
    configured = list(map(str, config.get("selection", {}).get("instance_ids", [])))
    if configured != observed:
        raise MainFreezeError(f"immutable evidence differs from {label}")


def _development_exclusions(
    configs: dict[str, dict[str, Any]],
    spec: dict[str, Any],
    evidence_membership: dict[str, list[str]] | None = None,
) -> tuple[frozenset[str], dict[str, list[str]]]:
    source_membership: dict[str, list[str]] = {}
    labels = ["smoke_config", "canary_config"] + [
        f"pilot_config_{index}" for index in range(3)
    ]
    for label in labels:
        config = configs[label]
        values = list(map(str, config.get("selection", {}).get("instance_ids", [])))
        if not values or len(values) != len(set(values)):
            raise MainFreezeError(f"invalid development selection: {label}")
        if label != "smoke_config" and config["selection"].get(
            "exclude_from_confirmatory_main"
        ) is not True:
            raise MainFreezeError(f"development config lacks exclusion flag: {label}")
        if evidence_membership is not None:
            observed = evidence_membership.get(label)
            if observed is None or values != observed:
                raise MainFreezeError(
                    f"immutable development evidence differs from {label}"
                )
        source_membership[label] = values
    excluded = frozenset(
        instance_id
        for values in source_membership.values()
        for instance_id in values
    )
    expected = int(
        spec["development_exclusion"]["expected_unique_task_count"]
    )
    if len(excluded) != expected:
        raise MainFreezeError(
            f"development exclusion has {len(excluded)} tasks, expected {expected}"
        )
    return excluded, source_membership


def _pilot_manifest_ids(manifest: dict[str, Any]) -> frozenset[str]:
    if manifest.get("schema_version") != PILOT_SELECTION_SCHEMA:
        raise MainFreezeError("unsupported pilot selection manifest schema")
    payload = manifest.get("selection_payload")
    if not isinstance(payload, dict):
        raise MainFreezeError("pilot selection payload is missing")
    observed_payload_hash = _sha256_bytes(_canonical_json_bytes(payload))
    if observed_payload_hash != manifest.get("selection_payload_sha256"):
        raise MainFreezeError("pilot selection payload hash mismatch")
    blocks = payload.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 3:
        raise MainFreezeError("pilot selection must contain three blocks")
    identifiers = []
    for block in blocks:
        tasks = block.get("tasks") if isinstance(block, dict) else None
        if not isinstance(tasks, list):
            raise MainFreezeError("pilot selection block is invalid")
        identifiers.extend(str(task.get("instance_id") or "") for task in tasks)
    if any(not value for value in identifiers) or len(identifiers) != len(
        set(identifiers)
    ):
        raise MainFreezeError("pilot selection task IDs are invalid")
    return frozenset(identifiers)


def _verify_v2_pilot_contract(
    spec: dict[str, Any], configs: dict[str, dict[str, Any]]
) -> None:
    """Bind all pilot configs to the frozen v3 data-generating process."""
    manifest = configs["pilot_manifest"]
    expected_ids = _pilot_manifest_ids(manifest)
    blocks = manifest["selection_payload"]["blocks"]
    expected_dgp = spec["collection_template"]["data_generating_process"]
    expected_agent = str(spec["collection_template"]["paths"]["agent_config_path"])
    observed_ids = []
    for index, block in enumerate(blocks):
        config = configs[f"pilot_config_{index}"]
        if config.get("schema_version") != COLLECTION_SCHEMA:
            raise MainFreezeError("pilot config schema differs from main v2")
        if config.get("stage") != "pilot":
            raise MainFreezeError("v2 pilot config stage mismatch")
        if config.get("data_generating_process") != expected_dgp:
            raise MainFreezeError("pilot v3 data-generating process mismatch")
        if config.get("paths", {}).get("agent_config_path") != expected_agent:
            raise MainFreezeError("pilot v3 agent config path mismatch")
        if config.get("selection", {}).get(
            "selection_payload_sha256"
        ) != manifest.get("selection_payload_sha256"):
            raise MainFreezeError("pilot config selection payload hash mismatch")
        block_ids = [
            str(task.get("instance_id") or "") for task in block["tasks"]
        ]
        configured = list(
            map(str, config.get("selection", {}).get("instance_ids", []))
        )
        if configured != block_ids:
            raise MainFreezeError(f"pilot config block {index} differs from manifest")
        observed_ids.extend(configured)
    if frozenset(observed_ids) != expected_ids:
        raise MainFreezeError("pilot config task union differs from manifest")


def _verify_promotion_evidence(
    promotion: dict[str, Any],
    pilot_configs: tuple[dict[str, Any], ...],
    *,
    selection_manifest_path: Path,
    agent_config_path: Path,
) -> list[dict[str, Any]]:
    inputs = promotion.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 3:
        raise MainFreezeError("promotion must contain three pilot inputs")
    raw_paths = [Path(str(item["raw_run"])) for item in inputs]
    result_paths = [Path(str(item["result_run"])) for item in inputs]
    frozen_evidence = promotion.get("frozen_evidence")
    if not isinstance(frozen_evidence, dict):
        raise MainFreezeError("promotion frozen evidence is missing")
    expected_evidence = {
        "selection_manifest": selection_manifest_path.resolve(),
        "agent_config": agent_config_path.resolve(),
    }
    for label, expected_path in expected_evidence.items():
        record = frozen_evidence.get(label)
        if not isinstance(record, dict):
            raise MainFreezeError(f"promotion {label} evidence is missing")
        observed_path = Path(str(record.get("path") or "")).resolve()
        if observed_path != expected_path:
            raise MainFreezeError(f"promotion {label} path differs from freeze")
        if record.get("sha256") != _sha256(expected_path):
            raise MainFreezeError(f"promotion {label} hash differs from freeze")
    rebuilt = build_promotion_audit(
        raw_paths,
        result_paths,
        selection_manifest=selection_manifest_path,
        agent_config=agent_config_path,
    )
    if rebuilt != promotion:
        raise MainFreezeError("pilot promotion report is not reproducible")
    evidence = []
    for index, (raw_path, result_path, config) in enumerate(
        zip(raw_paths, result_paths, pilot_configs, strict=True)
    ):
        run_id = str(config.get("run_id") or "")
        if raw_path.name != run_id or result_path.name != run_id:
            raise MainFreezeError(
                f"promotion block {index} does not match pilot config run_id"
            )
        selection_path = raw_path / "dataset" / "selection_manifest.json"
        selection = _read_json(selection_path)
        if selection.get("schema_version") != "ml_ttl_e1c_selection_v1":
            raise MainFreezeError("unsupported pilot raw selection schema")
        instances = selection.get("instances")
        if not isinstance(instances, list):
            raise MainFreezeError("pilot raw selection instances are missing")
        observed = [str(item.get("instance_id") or "") for item in instances]
        expected = list(map(str, config["selection"]["instance_ids"]))
        if observed != expected:
            raise MainFreezeError(
                f"pilot raw selection differs from config block {index}"
            )
        evidence.append(
            {
                "config_label": f"pilot_config_{index}",
                "block_index": index,
                "raw_selection_path": selection_path.resolve(),
                "instance_ids": observed,
                "artifacts": {
                    f"pilot_raw_selection_{index}": selection_path.resolve(),
                    f"pilot_result_manifest_{index}": (
                        result_path / "hashes" / "MANIFEST.json"
                    ).resolve(),
                },
            }
        )
    return evidence


def _resolve_source_paths(spec: dict[str, Any]) -> dict[str, Path]:
    inputs = spec["inputs"]
    paths = {
        "metadata": _resolve_project_or_absolute(inputs["metadata_path"]),
        "smoke_config": _resolve_project_or_absolute(inputs["smoke_config"]),
        "canary_config": _resolve_project_or_absolute(inputs["canary_config"]),
        "pilot_manifest": _resolve_project_or_absolute(
            inputs["pilot_selection_manifest"]
        ),
    }
    pilot_paths = inputs.get("pilot_configs")
    if not isinstance(pilot_paths, list) or len(pilot_paths) != 3:
        raise MainFreezeError("freeze spec must name three pilot configs")
    for index, value in enumerate(pilot_paths):
        paths[f"pilot_config_{index}"] = _resolve_project_or_absolute(value)
    return paths


def _input_provenance(
    *,
    preregistration_path: Path,
    spec_path: Path,
    promotion_path: Path,
    source_paths: dict[str, Path],
    development_inputs: list[dict[str, Any]],
    pilot_inputs: list[dict[str, Any]],
    preregistration: dict[str, Any],
) -> list[dict[str, Any]]:
    labelled_paths = {
        "preregistration": preregistration_path.resolve(),
        "preregistration_sidecar": preregistration_path.resolve().with_suffix(
            ".sha256"
        ),
        "freeze_spec": spec_path.resolve(),
        "promotion": promotion_path.resolve(),
        **source_paths,
    }
    for item in (*development_inputs, *pilot_inputs):
        for label, artifact_path in item["artifacts"].items():
            labelled_paths[str(label)] = Path(artifact_path).resolve()
    for item in preregistration["frozen_files"]:
        labelled_paths[f"preregistered_{item['role']}"] = (
            _resolve_project_or_absolute(item["path"])
        )
    return [
        {
            "label": label,
            "path": str(path),
            "sha256": _sha256(path),
        }
        for label, path in sorted(labelled_paths.items())
    ]


def _verify_preregistration(
    preregistration_path: Path, spec_path: Path
) -> dict[str, Any]:
    path = preregistration_path.resolve()
    sidecar = path.with_suffix(".sha256")
    expected = f"{_sha256(path)}  {path.name}\n"
    if sidecar.read_text(encoding="ascii") != expected:
        raise MainFreezeError("main preregistration sidecar hash mismatch")
    value = _read_json(path)
    schema = value.get("schema_version")
    if schema not in {
        PREREGISTRATION_SCHEMA_V1,
        PREREGISTRATION_SCHEMA_V2,
        PREREGISTRATION_SCHEMA_V3,
        PREREGISTRATION_SCHEMA_V4,
        PREREGISTRATION_SCHEMA_V5,
    }:
        raise MainFreezeError("unsupported main preregistration schema")
    is_strong = schema in {
        PREREGISTRATION_SCHEMA_V2,
        PREREGISTRATION_SCHEMA_V3,
        PREREGISTRATION_SCHEMA_V4,
        PREREGISTRATION_SCHEMA_V5,
    }
    is_v3 = schema == PREREGISTRATION_SCHEMA_V3
    is_v4 = schema == PREREGISTRATION_SCHEMA_V4
    is_v5 = schema == PREREGISTRATION_SCHEMA_V5
    if is_strong:
        if value.get("allowed_promotion_branches") != ["MAIN_180", "MAIN_225"]:
            raise MainFreezeError("strong preregistration branches changed")
        if is_v4 or is_v5:
            expected_phase = (
                "after_main_s00_failed_before_workload"
                if is_v5
                else "after_pilot_promotion"
            )
            if value.get("registered_phase") != expected_phase:
                raise MainFreezeError("amended preregistration phase is invalid")
            if value.get("seen_decision") != "MAIN_180":
                raise MainFreezeError("amended seen decision changed")
            if value.get("latency_or_benefit_values_seen") is not False:
                raise MainFreezeError("amended blinding disclosure is invalid")
            if value.get("scientific_design_changed") is not False:
                raise MainFreezeError(
                    "amended scientific-design disclosure changed"
                )
            if value.get("artifact_admissibility_changed") is not True:
                raise MainFreezeError("amended admissibility disclosure changed")
            if value.get("outcome_fields_used_for_amendment") is not False:
                raise MainFreezeError("amended outcome-field disclosure changed")
        else:
            if value.get("registered_phase") != "before_pilot_promotion":
                raise MainFreezeError("strong preregistration phase is invalid")
            if value.get("pilot_promotion_decision_seen") is not False:
                raise MainFreezeError("strong preregistration observed promotion")
    if is_v3:
        if value.get("registered_context") != (
            "after_pilot_b1_before_pilot_b2_and_pilot_promotion"
        ):
            raise MainFreezeError("v3 preregistration context changed")
        base_record = {
            "path": _portable_path(HISTORICAL_V2_PREREGISTRATION_PATH),
            "sha256": HISTORICAL_V2_PREREGISTRATION_SHA256,
        }
        if value.get("amends_preregistration") != base_record:
            raise MainFreezeError("v3 base preregistration record changed")
        if _sha256(HISTORICAL_V2_PREREGISTRATION_PATH) != (
            HISTORICAL_V2_PREREGISTRATION_SHA256
        ):
            raise MainFreezeError("historical v2 preregistration hash changed")
        amendment = value.get("mechanical_amendment")
        if amendment != {
            "revision": V3_AMENDMENT_SUMMARY,
            "excluded_collector_generated_top_level_fields": (
                V3_EXCLUDED_EXECUTION_FIELDS
            ),
            "scientific_contract_changed": False,
        }:
            raise MainFreezeError("v3 preregistration amendment changed")
    if is_v4:
        if value.get("registered_context") != (
            "after_retry2_promotion_before_main_selection_materialization"
        ):
            raise MainFreezeError("v4 preregistration context changed")
        base_record = {
            "path": _portable_path(HISTORICAL_V3_PREREGISTRATION_PATH),
            "sha256": HISTORICAL_V3_PREREGISTRATION_SHA256,
        }
        if value.get("amends_preregistration") != base_record:
            raise MainFreezeError("v4 base preregistration record changed")
        if _sha256(HISTORICAL_V3_PREREGISTRATION_PATH) != (
            HISTORICAL_V3_PREREGISTRATION_SHA256
        ):
            raise MainFreezeError("historical v3 preregistration hash changed")
        amendment = value.get("mechanical_amendment")
        if amendment != {
            "revision": V4_AMENDMENT_SUMMARY,
            "pilot_config_index": 1,
            "allowed_config_field_differences": V4_ALLOWED_IDENTITY_FIELDS,
            "scientific_design_changed": False,
            "artifact_admissibility_changed": True,
            "outcome_fields_used_for_amendment": False,
            "selection_payload_changed": False,
        }:
            raise MainFreezeError("v4 preregistration amendment changed")
        observed_promotion = value.get("observed_promotion")
        if observed_promotion != {
            "path": _portable_path(V4_PROMOTION_PATH),
            "sha256": V4_PROMOTION_SHA256,
            "decision": "MAIN_180",
            "latency_or_benefit_values_consumed": False,
        }:
            raise MainFreezeError("v4 observed promotion record changed")
    if is_v5:
        if value.get("registered_context") != (
            "after_main_s00_failed_before_workload_and_before_retry1"
        ):
            raise MainFreezeError("v5 preregistration context changed")
        base_record = {
            "path": _portable_path(HISTORICAL_V4_PREREGISTRATION_PATH),
            "sha256": HISTORICAL_V4_PREREGISTRATION_SHA256,
        }
        if value.get("amends_preregistration") != base_record:
            raise MainFreezeError("v5 base preregistration record changed")
        if _sha256(HISTORICAL_V4_PREREGISTRATION_PATH) != (
            HISTORICAL_V4_PREREGISTRATION_SHA256
        ):
            raise MainFreezeError("historical v4 preregistration hash changed")
        amendment = value.get("mechanical_amendment")
        if amendment != {
            "revision": V5_AMENDMENT_SUMMARY,
            "retry_shard_index": V5_RETRY_SHARD_INDEX,
            "allowed_shared_config_differences": (
                V5_SHARED_CONFIG_DIFFERENCES
            ),
            "allowed_s00_config_differences": V5_S00_CONFIG_DIFFERENCES,
            "scientific_design_changed": False,
            "artifact_admissibility_changed": True,
            "outcome_fields_used_for_amendment": False,
            "selection_payload_changed": False,
        }:
            raise MainFreezeError("v5 preregistration amendment changed")
        observed_failure = value.get("observed_main_s00_failure")
        if observed_failure != {
            "run_id": V5_FAILED_S00_RUN_ID,
            "status_path": _portable_path(V5_FAILED_S00_STATUS_PATH),
            "status_sha256": V5_FAILED_S00_STATUS_SHA256,
            "preflight_path": _portable_path(V5_FAILED_S00_PREFLIGHT_PATH),
            "preflight_sha256": V5_FAILED_S00_PREFLIGHT_SHA256,
            "manifest_path": _portable_path(V5_FAILED_S00_MANIFEST_PATH),
            "manifest_sha256": V5_FAILED_S00_MANIFEST_SHA256,
            "workload_started": False,
        }:
            raise MainFreezeError("v5 observed s00 failure record changed")
        base_freeze = value.get("base_main_freeze")
        if base_freeze != {
            "selection_manifest_path": _portable_path(
                V4_MAIN_SELECTION_MANIFEST_PATH
            ),
            "selection_manifest_sha256": V4_MAIN_SELECTION_MANIFEST_SHA256,
            "selection_sidecar_path": _portable_path(
                V4_MAIN_SELECTION_SIDECAR_PATH
            ),
            "selection_sidecar_sha256": V4_MAIN_SELECTION_SIDECAR_SHA256,
        }:
            raise MainFreezeError("v5 base main freeze record changed")
    frozen_files = value.get("frozen_files")
    if not isinstance(frozen_files, list) or not frozen_files:
        raise MainFreezeError("main preregistration frozen files are missing")
    roles = set()
    for item in frozen_files:
        role = str(item.get("role") or "")
        frozen_path = _resolve_project_or_absolute(item.get("path"))
        if not role or role in roles:
            raise MainFreezeError("main preregistration roles are invalid")
        roles.add(role)
        if _sha256(frozen_path) != item.get("sha256"):
            raise MainFreezeError(
                f"preregistered file hash mismatch: {frozen_path}"
            )
        if is_strong:
            expected_paths = {
                "freeze_spec": spec_path.resolve(),
                **{
                    label: frozen.resolve()
                    for label, frozen in V2_FROZEN_ROLE_PATHS.items()
                },
            }
            if role not in expected_paths or frozen_path != expected_paths[role]:
                raise MainFreezeError(
                    f"strong preregistration role path mismatch: {role}"
                )
        elif role == "freeze_spec" and frozen_path != spec_path.resolve():
            raise MainFreezeError("requested freeze spec is not preregistered")
    if is_strong:
        required = {"freeze_spec", *V2_FROZEN_ROLE_PATHS}
        if roles != required:
            raise MainFreezeError(
                "strong preregistration file roles are not exact"
            )
    else:
        required = {"freeze_spec", "generator_module", "generator_cli"}
        if not required <= roles:
            raise MainFreezeError("main preregistration file roles are incomplete")
    return value


def _resolve_project_or_absolute(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    if not resolved.is_file():
        raise MainFreezeError(f"required input is missing: {resolved}")
    return resolved


def _resolve_existing_dir(value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    resolved = path.resolve()
    if not resolved.is_dir():
        raise MainFreezeError(f"required evidence directory is missing: {resolved}")
    return resolved


def _portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise MainFreezeError(f"JSON root is not an object: {path}")
    return value


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=True, indent=2, sort_keys=True)
        handle.write("\n")


def _canonical_json_bytes(value: Any) -> bytes:
    text = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"{text}\n".encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
