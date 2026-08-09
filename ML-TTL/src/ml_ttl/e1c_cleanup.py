"""Fail-closed cleanup of Docker images from completed E1c result runs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO


MANIFEST_SCHEMA = "ml_ttl_e1c_manifest_v1"
CLEANUP_RESULT_SCHEMA = "ml_ttl_e1c_collection_result_v1"
CLEANUP_LEDGER_SCHEMA = "ml_ttl_e1c_image_cleanup_ledger_v1"
SWE_IMAGE_PREFIX = "docker.io/swebench/sweb.eval.x86_64."
IMAGE_ID_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")
IMAGE_TAG_PATTERN = re.compile(r"[a-z0-9][a-z0-9_.-]*:latest\Z")


class CleanupError(RuntimeError):
    """Raised when cleanup evidence or a Docker safety check fails."""


def audit_image_cleanup(result_run: Path) -> dict[str, Any]:
    """Validate one completed result run and its live Docker images.

    Args:
        result_run: Completed E1c result-run directory.

    Returns:
        An audit dictionary containing the verified cleanup candidates.

    Raises:
        CleanupError: If provenance or any Docker safety check fails.
    """
    run = result_run.resolve()
    if not run.is_dir():
        raise CleanupError(f"result run is not a directory: {run}")
    status_path = run / "summary" / "status.json"
    manifest_path = run / "hashes" / "MANIFEST.json"
    status = _read_json(status_path)
    if status.get("schema_version") != CLEANUP_RESULT_SCHEMA:
        raise CleanupError("unsupported E1c collection result schema")
    stage = status.get("stage")
    if stage not in {"smoke", "canary", "pilot", "main"}:
        raise CleanupError(f"unsupported completed E1c stage: {stage}")
    decision = status.get("decision")
    if decision != f"TRACE_{str(stage).upper()}_PASS":
        raise CleanupError("result run decision is not a PASS decision")
    if not status.get("finished_at_utc"):
        raise CleanupError("result run has no completion timestamp")
    if status.get("run_id") != run.name:
        raise CleanupError("result run ID differs from its directory name")

    manifest_sha256 = _sha256(manifest_path)
    manifest = _read_json(manifest_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA:
        raise CleanupError("unsupported E1c manifest schema")
    verified_outputs = _verify_manifest_outputs(manifest)
    if status_path.resolve() not in verified_outputs:
        raise CleanupError("manifest does not hash the completed status file")
    candidates = _validated_candidates(manifest)

    audited_images = []
    for candidate in candidates:
        live = _inspect_live_image(candidate["image"])
        if live["image_id"] != candidate["image_id"]:
            raise CleanupError(
                "live Docker image ID differs from manifest for "
                f"{candidate['image']}: expected={candidate['image_id']}, "
                f"observed={live['image_id']}"
            )
        containers = _container_ancestor_references(
            candidate["image"], candidate["image_id"]
        )
        if containers:
            raise CleanupError(
                f"Docker image has container ancestor references: "
                f"image={candidate['image']}, containers={containers}"
            )
        audited_images.append({**candidate, **live, "container_ids": []})

    return {
        "schema_version": CLEANUP_LEDGER_SCHEMA,
        "passed": True,
        "run_id": run.name,
        "result_run": str(run),
        "decision": decision,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "verified_output_count": len(verified_outputs),
        "image_count": len(audited_images),
        "images": audited_images,
        "audited_at_utc": _timestamp(),
    }


def run_image_cleanup(
    result_run: Path,
    ledger_path: Path,
    *,
    execute: bool = False,
    command: str | None = None,
) -> dict[str, Any]:
    """Audit or execute exact-tag image cleanup with an immutable ledger.

    Args:
        result_run: Completed E1c result-run directory.
        ledger_path: New JSONL ledger path outside the immutable result run.
        execute: Remove exact tags when true; audit only when false.
        command: Optional launcher command to record.

    Returns:
        Cleanup summary with the ledger path and removal count.

    Raises:
        CleanupError: If a safety or provenance invariant fails.
        FileExistsError: If the ledger path already exists.
    """
    run = result_run.resolve()
    ledger = ledger_path.resolve()
    if ledger.exists():
        raise FileExistsError(f"cleanup ledger already exists: {ledger}")
    if ledger == run or run in ledger.parents:
        raise CleanupError("cleanup ledger must be outside the result run")

    audit = audit_image_cleanup(run)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    removed = 0
    mode = "execute" if execute else "audit_only"
    with ledger.open("x", encoding="utf-8") as handle:
        _append_ledger(
            handle,
            {
                "event": "audit_passed",
                "mode": mode,
                "command": command,
                "audit": audit,
            },
        )
        try:
            if execute:
                _verify_source_unchanged(audit)
                for candidate in audit["images"]:
                    _revalidate_candidate(candidate)
                    removal = _run_command(
                        ["docker", "image", "rm", candidate["image"]]
                    )
                    removal_record = {
                        "event": "image_remove_result",
                        "image": candidate["image"],
                        "image_id": candidate["image_id"],
                        "returncode": removal.returncode,
                        "stdout": removal.stdout,
                        "stderr": removal.stderr,
                    }
                    _append_ledger(handle, removal_record)
                    if removal.returncode != 0:
                        raise CleanupError(
                            "exact Docker tag removal failed after "
                            f"{removed}/{audit['image_count']} images: "
                            f"image={candidate['image']}, "
                            f"status={removal.returncode}"
                        )
                    removed += 1
            summary = {
                "schema_version": CLEANUP_LEDGER_SCHEMA,
                "event": "complete",
                "passed": True,
                "mode": mode,
                "run_id": audit["run_id"],
                "candidate_count": audit["image_count"],
                "removed_count": removed,
                "ledger_path": str(ledger),
            }
            _append_ledger(handle, summary)
        except BaseException as error:
            _append_ledger(
                handle,
                {
                    "event": "failed",
                    "passed": False,
                    "mode": mode,
                    "run_id": audit["run_id"],
                    "removed_count": removed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
            raise
    return summary


def default_cleanup_ledger_path(result_run: Path, *, execute: bool) -> Path:
    """Return a unique default ops-ledger path for one cleanup invocation."""
    run = result_run.resolve()
    mode = "execute" if execute else "audit_only"
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    return (
        run.parent
        / "ops"
        / "image_cleanup"
        / f"{run.name}_{mode}_{timestamp}.jsonl"
    )


def _validated_candidates(manifest: dict[str, Any]) -> list[dict[str, str]]:
    images = manifest.get("docker_images")
    if not isinstance(images, list) or not images:
        raise CleanupError("manifest has no Docker image evidence")
    candidates = []
    seen = set()
    for item in images:
        if not isinstance(item, dict):
            raise CleanupError("manifest Docker image entry is not an object")
        image = item.get("image")
        image_id = item.get("image_id")
        instance_id = item.get("instance_id")
        if not isinstance(image, str) or not _is_exact_swe_image_tag(image):
            raise CleanupError(f"refusing non-canonical SWE-Bench tag: {image}")
        if not isinstance(image_id, str) or not IMAGE_ID_PATTERN.fullmatch(image_id):
            raise CleanupError(f"invalid manifest Docker image ID: {image_id}")
        if not isinstance(instance_id, str) or not instance_id:
            raise CleanupError("manifest Docker image has no instance ID")
        expected_image = (
            SWE_IMAGE_PREFIX
            + instance_id.replace("__", "_1776_").lower()
            + ":latest"
        )
        if instance_id.count("__") != 1 or image != expected_image:
            raise CleanupError(
                "manifest instance ID does not match its Docker image tag: "
                f"instance_id={instance_id}, image={image}"
            )
        if item.get("available") is not True:
            raise CleanupError(f"manifest Docker image was unavailable: {image}")
        if image in seen:
            raise CleanupError(f"duplicate Docker image tag in manifest: {image}")
        seen.add(image)
        candidates.append(
            {
                "instance_id": instance_id,
                "image": image,
                "image_id": image_id,
            }
        )
    return candidates


def _is_exact_swe_image_tag(image: str) -> bool:
    if not image.startswith(SWE_IMAGE_PREFIX):
        return False
    suffix = image.removeprefix(SWE_IMAGE_PREFIX)
    return bool(IMAGE_TAG_PATTERN.fullmatch(suffix))


def _verify_manifest_outputs(manifest: dict[str, Any]) -> set[Path]:
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise CleanupError("manifest outputs must be a non-empty list")
    verified = set()
    for item in outputs:
        if not isinstance(item, dict):
            raise CleanupError("manifest output entry is not an object")
        declared = Path(str(item.get("path") or ""))
        expected = item.get("sha256")
        if not declared.is_absolute():
            raise CleanupError(f"manifest output path is not absolute: {declared}")
        if not isinstance(expected, str) or not re.fullmatch(
            r"[0-9a-f]{64}", expected
        ):
            raise CleanupError(f"invalid output hash for {declared}")
        try:
            actual = declared.resolve(strict=True)
        except FileNotFoundError as error:
            raise CleanupError(f"manifest output is missing: {declared}") from error
        if actual in verified:
            raise CleanupError(f"duplicate manifest output path: {actual}")
        observed = _sha256(actual)
        if observed != expected:
            raise CleanupError(
                f"manifest output hash mismatch: path={actual}, "
                f"expected={expected}, observed={observed}"
            )
        verified.add(actual)
    return verified


def _inspect_live_image(image: str) -> dict[str, Any]:
    result = _run_command(
        ["docker", "image", "inspect", "--format", "{{json .}}", image]
    )
    if result.returncode != 0:
        raise CleanupError(
            f"Docker image inspect failed for {image}: {result.stderr.strip()}"
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise CleanupError(
            f"Docker image inspect returned invalid JSON: {image}"
        ) from error
    image_id = payload.get("Id")
    if not isinstance(image_id, str):
        raise CleanupError(f"Docker image inspect omitted Id: {image}")
    repo_digests = payload.get("RepoDigests")
    if not isinstance(repo_digests, list):
        repo_digests = []
    size = payload.get("Size")
    return {
        "observed_image_id": image_id,
        "image_id": image_id,
        "repo_digests": [str(value) for value in repo_digests],
        "size_bytes": size if isinstance(size, int) else None,
    }


def _container_ancestor_references(image: str, image_id: str) -> list[str]:
    references = set()
    for ancestor in (image, image_id):
        result = _run_command(
            [
                "docker",
                "ps",
                "--all",
                "--quiet",
                "--no-trunc",
                "--filter",
                f"ancestor={ancestor}",
            ]
        )
        if result.returncode != 0:
            raise CleanupError(
                "Docker container ancestor query failed for "
                f"{ancestor}: {result.stderr.strip()}"
            )
        references.update(line for line in result.stdout.splitlines() if line)
    return sorted(references)


def _revalidate_candidate(candidate: dict[str, Any]) -> None:
    live = _inspect_live_image(str(candidate["image"]))
    if live["image_id"] != candidate["image_id"]:
        raise CleanupError(
            f"Docker image ID changed before removal: {candidate['image']}"
        )
    references = _container_ancestor_references(
        str(candidate["image"]), str(candidate["image_id"])
    )
    if references:
        raise CleanupError(
            "Docker image acquired container references before removal: "
            f"image={candidate['image']}, containers={references}"
        )


def _verify_source_unchanged(audit: dict[str, Any]) -> None:
    manifest_path = Path(str(audit["manifest_path"]))
    if _sha256(manifest_path) != audit["manifest_sha256"]:
        raise CleanupError("manifest changed after cleanup audit")
    manifest = _read_json(manifest_path)
    if len(_verify_manifest_outputs(manifest)) != audit["verified_output_count"]:
        raise CleanupError("manifest outputs changed after cleanup audit")


def _append_ledger(handle: TextIO, value: dict[str, Any]) -> None:
    event = {
        "schema_version": CLEANUP_LEDGER_SCHEMA,
        "timestamp_utc": _timestamp(),
        **value,
    }
    handle.write(json.dumps(event, ensure_ascii=True, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CleanupError(f"cannot read JSON evidence: {path}") from error
    if not isinstance(value, dict):
        raise CleanupError(f"JSON evidence is not an object: {path}")
    return value


def _run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, check=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _timestamp() -> str:
    return datetime.now(UTC).isoformat()
