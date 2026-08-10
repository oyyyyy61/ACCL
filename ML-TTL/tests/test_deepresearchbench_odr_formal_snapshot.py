from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from ml_ttl import deepresearchbench_odr_formal_snapshot as snapshot


def test_formal_snapshot_freezes_24_tasks_and_96_equal_length_cards() -> None:
    audit = snapshot.evidence_audit()

    assert audit["task_count"] == 24
    assert audit["document_count"] == 96
    assert audit["branches_per_task"] == 4
    assert audit["card_char_count"] == 768
    assert audit["winner_planner_rank_counts"] == {
        "0": 6,
        "1": 6,
        "2": 6,
        "3": 6,
    }
    assert audit["all_candidate_queries_retrieve_expected_top1"] is True
    assert audit["all_post_fetch_winners_untied"] is True
    assert audit["minimum_search_top1_margin"] > 0
    assert audit["minimum_post_fetch_winner_gap"] > 0
    assert audit["live_network_during_run"] is False


def test_formal_task_specs_follow_selection_and_expose_four_related_angles() -> None:
    specs = snapshot.load_formal_task_specs()

    assert [spec["dataset_id"] for spec in specs] == [
        53, 66, 57, 92, 63, 84, 65, 91,
        98, 99, 95, 68, 87, 79, 72, 83,
        56, 93, 85, 76, 74, 96, 81, 54,
    ]
    assert [spec["selection_order"] for spec in specs] == list(range(24))
    assert all(spec["selection_split"] == "formal" for spec in specs)
    assert all(len(spec["candidate_phrases"]) == 4 for spec in specs)
    assert all(len(set(spec["candidate_phrases"])) == 4 for spec in specs)
    assert all(len(spec["candidate_doc_ids"]) == 4 for spec in specs)
    assert all(spec["rank_terms"] for spec in specs)


def test_formal_search_and_fetch_preserve_card_hash_and_fixture_boundary() -> None:
    spec = snapshot.load_formal_task_specs()[9]
    for phrase, doc_id in zip(
        spec["candidate_phrases"], spec["candidate_doc_ids"], strict=True
    ):
        ranking = snapshot.rank_documents(phrase, 3)
        fetched = snapshot.fetch_document(doc_id)

        assert ranking[0]["doc_id"] == doc_id
        assert fetched["candidate_phrase"] == phrase
        assert fetched["source_type"] == "authored_local_systems_fixture"
        assert fetched["content_origin"] == "authored_local_systems_fixture_v1"
        assert len(fetched["content"]) == snapshot.CARD_CHAR_COUNT
        assert fetched["content_sha256"] == hashlib.sha256(
            fetched["content"].encode("utf-8")
        ).hexdigest()
        assert fetched["canonical_url"].startswith("https://fixture.invalid/accl/")


def test_formal_snapshot_hash_drift_is_rejected(tmp_path: Path) -> None:
    drifted = tmp_path / "formal-evidence.json"
    payload = json.loads(snapshot.EVIDENCE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    payload["tasks"][0]["branches"][0]["content"] += " drift"
    drifted.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot SHA-256 drifted"):
        snapshot.load_evidence_snapshot(drifted)


def test_formal_query_source_is_repo_owned_and_hash_frozen() -> None:
    assert snapshot.QUERY_SOURCE_PATH.is_file()
    assert hashlib.sha256(snapshot.QUERY_SOURCE_PATH.read_bytes()).hexdigest() == (
        snapshot.drb.DATASET_SOURCE_SHA256
    )
