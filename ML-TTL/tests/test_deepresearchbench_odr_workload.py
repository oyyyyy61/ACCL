from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_ttl import deepresearchbench_odr_workload as drb


def test_source_and_manifest_freeze_the_official_query_artifact():
    manifest = drb.load_selection_manifest()
    audit = drb.source_audit()

    assert manifest["dataset"]["official_commit"] == drb.DATASET_COMMIT
    assert manifest["dataset"]["source_sha256"] == drb.DATASET_SOURCE_SHA256
    assert audit == {
        "source_path": str(drb.SOURCE_JSONL_PATH.resolve()),
        "source_sha256": drb.DATASET_SOURCE_SHA256,
        "row_count": 100,
        "language_counts": {"en": 50, "zh": 50},
        "english_topic_count": 22,
    }


def test_selection_is_disjoint_topic_diverse_and_length_balanced():
    audit = drb.selection_audit()

    assert audit["split_disjoint"] is True
    assert audit["canary"] == {
        "task_count": 8,
        "unique_topic_count": 8,
        "length_band_counts": {
            "long": 2,
            "medium_long": 2,
            "medium_short": 2,
            "short": 2,
        },
    }
    assert audit["formal"] == {
        "task_count": 24,
        "unique_topic_count": 17,
        "length_band_counts": {
            "long": 6,
            "medium_long": 6,
            "medium_short": 6,
            "short": 6,
        },
    }
    assert audit["combined_unique_topic_count"] == 22


def test_split_ids_and_round_robin_order_are_frozen():
    canary = drb.load_split(drb.CANARY_SPLIT)
    formal = drb.load_split(drb.FORMAL_SPLIT)

    assert [row["id"] for row in canary] == [94, 89, 82, 90, 100, 97, 86, 78]
    assert [row["id"] for row in formal] == [
        53,
        66,
        57,
        92,
        63,
        84,
        65,
        91,
        98,
        99,
        95,
        68,
        87,
        79,
        72,
        83,
        56,
        93,
        85,
        76,
        74,
        96,
        81,
        54,
    ]
    expected_cycle = ["short", "medium_short", "medium_long", "long"]
    assert [row["prompt_length_band"] for row in canary] == expected_cycle * 2
    assert [row["prompt_length_band"] for row in formal] == expected_cycle * 6


def test_task_projection_reuses_the_p4ae_task_id_and_task_surface():
    specs = drb.load_task_specs(drb.CANARY_SPLIT)
    source_rows = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in drb.SOURCE_JSONL_PATH.read_text(encoding="utf-8").splitlines()
        )
    }

    assert len(specs) == 8
    assert specs[0]["task_id"] == "deepresearchbench-en-094"
    assert specs[0]["task"] == source_rows[94]["prompt"]
    assert specs[0]["dataset_commit"] == drb.DATASET_COMMIT
    assert [spec["selection_order"] for spec in specs] == list(range(8))
    assert all(spec["selection_split"] == drb.CANARY_SPLIT for spec in specs)
    assert all(spec["language"] == "en" for spec in specs)


def test_source_hash_drift_is_rejected_before_selection(tmp_path: Path):
    drifted = tmp_path / "query.jsonl"
    drifted.write_bytes(drb.SOURCE_JSONL_PATH.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="source SHA-256"):
        drb.load_split(drb.CANARY_SPLIT, source_path=drifted)


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="unsupported DeepResearch Bench"):
        drb.load_split("development")
