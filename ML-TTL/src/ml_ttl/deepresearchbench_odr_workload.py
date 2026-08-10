"""Frozen DeepResearch Bench-derived task selection for ODR experiments."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SELECTION_MANIFEST_PATH = (
    PROJECT_ROOT / "data/e1u/deepresearchbench_odr_selection_v1.json"
)
SOURCE_JSONL_PATH = Path(
    os.environ.get(
        "ACCL_DEEPRESEARCHBENCH_QUERY_PATH",
        PROJECT_ROOT.parent / "datasets/deepresearchbench/query.jsonl",
    )
).expanduser()
SELECTION_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_selection_v1"
DATASET_COMMIT = "469cce54ea7f6a63c163d3d9fec879cf289ec484"
DATASET_SOURCE_SHA256 = (
    "62b197a264a027fd4e2e795ff322a82dd6d566f5e350596ccc7572539ec987d1"
)
CANARY_SPLIT = "canary"
FORMAL_SPLIT = "formal"
SPLITS = (CANARY_SPLIT, FORMAL_SPLIT)
LENGTH_BANDS = ("short", "medium_short", "medium_long", "long")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_word_count(prompt: str) -> int:
    """Count Unicode whitespace-delimited prompt tokens."""

    return len(prompt.split())


def prompt_length_band(word_count: int) -> str:
    if word_count < 0:
        raise ValueError("word_count must be non-negative")
    if word_count <= 27:
        return "short"
    if word_count <= 41:
        return "medium_short"
    if word_count <= 56:
        return "medium_long"
    return "long"


def load_selection_manifest(
    manifest_path: Path = SELECTION_MANIFEST_PATH,
) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SELECTION_SCHEMA_VERSION:
        raise ValueError("unsupported DeepResearch Bench selection schema")
    dataset = payload.get("dataset")
    if not isinstance(dataset, Mapping):
        raise TypeError("selection manifest is missing dataset metadata")
    if dataset.get("official_commit") != DATASET_COMMIT:
        raise ValueError("DeepResearch Bench commit does not match the frozen contract")
    if dataset.get("source_sha256") != DATASET_SOURCE_SHA256:
        raise ValueError(
            "DeepResearch Bench source hash does not match the frozen contract"
        )
    return payload


def _load_source_rows(source_path: Path) -> tuple[dict[str, Any], ...]:
    if not source_path.is_file():
        raise FileNotFoundError(
            f"DeepResearch Bench query file is missing: {source_path}"
        )

    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        source_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        if not isinstance(row, dict):
            raise TypeError(f"source row {line_number} must be a JSON object")
        missing = {"id", "topic", "language", "prompt"} - set(row)
        if missing:
            raise ValueError(
                f"source row {line_number} is missing required fields: "
                f"{sorted(missing)}"
            )
        if not isinstance(row["id"], int):
            raise TypeError(f"source row {line_number} has a non-integer id")
        if not all(
            isinstance(row[field], str)
            for field in ("topic", "language", "prompt")
        ):
            raise ValueError(f"source row {line_number} has a non-string text field")
        rows.append(row)

    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("DeepResearch Bench source contains duplicate ids")
    return tuple(rows)


def source_audit(
    source_path: Path = SOURCE_JSONL_PATH,
    manifest_path: Path = SELECTION_MANIFEST_PATH,
) -> dict[str, Any]:
    manifest = load_selection_manifest(manifest_path)
    dataset = manifest["dataset"]
    observed_sha256 = _sha256(source_path)
    if observed_sha256 != dataset["source_sha256"]:
        raise ValueError(
            "DeepResearch Bench source SHA-256 does not match the manifest"
        )

    rows = _load_source_rows(source_path)
    language_counts = Counter(str(row["language"]) for row in rows)
    english_topics = {
        str(row["topic"]) for row in rows if str(row["language"]) == "en"
    }
    if len(rows) != int(dataset["source_row_count"]):
        raise ValueError(
            "DeepResearch Bench source row count does not match the manifest"
        )
    if dict(sorted(language_counts.items())) != dict(dataset["language_counts"]):
        raise ValueError("DeepResearch Bench language counts do not match the manifest")
    if len(english_topics) != int(dataset["english_topic_count"]):
        raise ValueError(
            "DeepResearch Bench English topic count does not match the manifest"
        )

    return {
        "source_path": str(source_path.resolve()),
        "source_sha256": observed_sha256,
        "row_count": len(rows),
        "language_counts": dict(sorted(language_counts.items())),
        "english_topic_count": len(english_topics),
    }


def _manifest_split(
    manifest: Mapping[str, Any], split: str
) -> tuple[Mapping[str, Any], ...]:
    if split not in SPLITS:
        raise ValueError(f"unsupported DeepResearch Bench selection split: {split}")
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping) or not isinstance(splits.get(split), list):
        raise TypeError(f"selection manifest is missing the {split} split")
    records = tuple(splits[split])
    if not all(isinstance(record, Mapping) for record in records):
        raise ValueError(f"selection manifest {split} records must be JSON objects")
    return records


def load_split(
    split: str,
    source_path: Path = SOURCE_JSONL_PATH,
    manifest_path: Path = SELECTION_MANIFEST_PATH,
) -> tuple[dict[str, Any], ...]:
    """Load one frozen split in manifest order and verify metadata against source."""

    source_audit(source_path, manifest_path)
    manifest = load_selection_manifest(manifest_path)
    source_by_id = {row["id"]: row for row in _load_source_rows(source_path)}
    selected: list[dict[str, Any]] = []

    for selection_order, frozen in enumerate(_manifest_split(manifest, split)):
        dataset_id = int(frozen["id"])
        source = source_by_id.get(dataset_id)
        if source is None:
            raise ValueError(
                f"selected dataset id {dataset_id} is absent from the source"
            )
        word_count = prompt_word_count(source["prompt"])
        observed = {
            "topic": source["topic"],
            "language": source["language"],
            "word_count": word_count,
            "char_count": len(source["prompt"]),
            "length_band": prompt_length_band(word_count),
        }
        for field, value in observed.items():
            if frozen.get(field) != value:
                raise ValueError(
                    f"selected dataset id {dataset_id} has drifted field {field}"
                )
        selected.append(
            {
                **source,
                "selection_split": split,
                "selection_order": selection_order,
                "prompt_word_count": word_count,
                "prompt_char_count": len(source["prompt"]),
                "prompt_length_band": observed["length_band"],
            }
        )
    return tuple(selected)


def load_task_specs(
    split: str,
    source_path: Path = SOURCE_JSONL_PATH,
    manifest_path: Path = SELECTION_MANIFEST_PATH,
) -> tuple[dict[str, Any], ...]:
    """Project selected rows onto the task_id/task API used by P4ae workloads."""

    specs = []
    for row in load_split(split, source_path, manifest_path):
        specs.append(
            {
                "task_id": f"deepresearchbench-en-{row['id']:03d}",
                "task": row["prompt"],
                "dataset_id": row["id"],
                "dataset_commit": DATASET_COMMIT,
                "topic": row["topic"],
                "language": row["language"],
                "prompt_word_count": row["prompt_word_count"],
                "prompt_char_count": row["prompt_char_count"],
                "prompt_length_band": row["prompt_length_band"],
                "selection_split": row["selection_split"],
                "selection_order": row["selection_order"],
            }
        )
    return tuple(specs)


def selection_audit(
    source_path: Path = SOURCE_JSONL_PATH,
    manifest_path: Path = SELECTION_MANIFEST_PATH,
) -> dict[str, Any]:
    manifest = load_selection_manifest(manifest_path)
    loaded = {
        split: load_split(split, source_path, manifest_path) for split in SPLITS
    }
    split_ids = {
        split: {int(row["id"]) for row in rows} for split, rows in loaded.items()
    }
    if split_ids[CANARY_SPLIT] & split_ids[FORMAL_SPLIT]:
        raise ValueError("DeepResearch Bench canary and formal selections overlap")

    audit: dict[str, Any] = {}
    for split, rows in loaded.items():
        audit[split] = {
            "task_count": len(rows),
            "unique_topic_count": len({str(row["topic"]) for row in rows}),
            "length_band_counts": dict(
                sorted(Counter(row["prompt_length_band"] for row in rows).items())
            ),
        }
    audit["combined_unique_topic_count"] = len(
        {
            str(row["topic"])
            for rows in loaded.values()
            for row in rows
        }
    )
    audit["split_disjoint"] = True

    expected = manifest["audit"]
    observed_contract = {
        "canary_task_count": audit[CANARY_SPLIT]["task_count"],
        "formal_task_count": audit[FORMAL_SPLIT]["task_count"],
        "canary_unique_topics": audit[CANARY_SPLIT]["unique_topic_count"],
        "formal_unique_topics": audit[FORMAL_SPLIT]["unique_topic_count"],
        "combined_unique_topics": audit["combined_unique_topic_count"],
        "canary_length_band_counts": audit[CANARY_SPLIT]["length_band_counts"],
        "formal_length_band_counts": audit[FORMAL_SPLIT]["length_band_counts"],
    }
    if observed_contract != expected:
        raise ValueError(
            "DeepResearch Bench selection audit does not match the manifest"
        )
    return audit
