"""Re-audit one immutable E1c raw bundle with a newer trace adapter."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from datetime import UTC, datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl.e1c_collection import (  # noqa: E402
    COLLECTION_RESULT_SCHEMA,
    CollectionError,
    CollectionPaths,
    _audit_collection,
    _persist_run_artifacts,
    _sha256,
    _write_json,
    load_collection_config,
    select_instances,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-raw-run", type=Path, required=True)
    parser.add_argument("--source-result-run", type=Path, required=True)
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "results" / "e1c",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--reason", required=True)
    return parser.parse_args()


def _verify_source_outputs(manifest_path: Path) -> dict:
    """Verify every immutable output recorded by the source run."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures = []
    for item in manifest.get("outputs", []):
        path = Path(str(item["path"]))
        observed = _sha256(path) if path.is_file() else None
        if observed != item.get("sha256"):
            failures.append(
                {
                    "path": str(path),
                    "expected": item.get("sha256"),
                    "observed": observed,
                }
            )
    if failures:
        raise CollectionError(f"source output hash verification failed: {failures}")
    return manifest


def main() -> None:
    args = _parse_args()
    config = load_collection_config(args.config)
    source_raw_run = args.source_raw_run.resolve()
    source_result_run = args.source_result_run.resolve()
    source_manifest_path = source_result_run / "hashes" / "MANIFEST.json"
    source_manifest = _verify_source_outputs(source_manifest_path)
    result_run = args.results_root.resolve() / args.run_id
    if result_run.exists():
        raise FileExistsError(f"refusing to overwrite re-audit run: {result_run}")
    for directory in (
        result_run / "summary",
        result_run / "report",
        result_run / "hashes",
        result_run / "env",
        result_run / "canonical",
    ):
        directory.mkdir(parents=True, exist_ok=False)

    reaudited_config = {
        **config,
        "run_id": args.run_id,
        "reaudit": {
            "source_run_id": config["run_id"],
            "source_raw_run": str(source_raw_run),
            "source_result_run": str(source_result_run),
            "source_manifest_sha256": _sha256(source_manifest_path),
            "reason": args.reason,
            "raw_bundle_copied": False,
        },
    }
    _write_json(result_run / "summary" / "reaudit_config.json", reaudited_config)
    metadata_path = Path(str(config["paths"]["metadata_path"]))
    selected = select_instances(
        metadata_path, config["selection"]["instance_ids"]
    )
    paths = CollectionPaths(source_raw_run, result_run)
    result = _audit_collection(
        reaudited_config,
        paths,
        selected,
        canonical_output_path=result_run / "canonical" / "events.jsonl",
    )
    status = {
        "schema_version": COLLECTION_RESULT_SCHEMA,
        "run_id": args.run_id,
        "stage": config["stage"],
        "decision": result["decision"],
        "audit": result["audit"],
        "derived_from_run_id": config["run_id"],
        "source_manifest_sha256": _sha256(source_manifest_path),
        "source_outputs_verified": True,
        "raw_bundle_copied": False,
        "reaudited_at_utc": datetime.now(UTC).isoformat(),
    }
    command = shlex.join([sys.executable, *sys.argv])
    status["command"] = command
    _persist_run_artifacts(
        paths,
        status,
        args.config,
        (
            Path(__file__),
            PROJECT_ROOT / "src" / "ml_ttl" / "e1c_collection.py",
            PROJECT_ROOT / "src" / "ml_ttl" / "e1_trace.py",
            PROJECT_ROOT / "tests" / "test_e1c_collection.py",
            PROJECT_ROOT / "tests" / "test_e1_trace.py",
            PROJECT_ROOT / "docs" / "e1" / "E1C_COLLECTION.md",
            source_manifest_path,
        ),
        metadata_path,
        tuple(source_manifest.get("docker_images", [])),
    )
    print(f"source_raw_run={source_raw_run}")
    print(f"result_run={result_run}")
    print(f"decision={result['decision']}")
    if not str(result["decision"]).endswith("_PASS"):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
