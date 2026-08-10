from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from ml_ttl import deepresearchbench_odr_snapshot as snapshot


def test_evidence_audit_freezes_the_eight_task_replay_contract():
    audit = snapshot.evidence_audit()

    assert audit["snapshot_sha256"] == snapshot.EVIDENCE_SNAPSHOT_SHA256
    assert audit["snapshot_id"] == snapshot.FROZEN_MCP_SNAPSHOT_ID
    assert audit["search_scorer_version"] == (
        snapshot.FROZEN_MCP_SEARCH_SCORER_VERSION
    )
    assert audit["dataset_ids"] == [94, 89, 82, 90, 100, 97, 86, 78]
    assert audit["task_count"] == 8
    assert audit["document_count"] == 32
    assert audit["branches_per_task"] == 4
    assert audit["all_candidate_queries_retrieve_expected_top1"] is True
    assert audit["minimum_search_top1_margin"] > 0.0
    assert audit["all_post_fetch_winners_untied"] is True
    assert audit["minimum_post_fetch_winner_gap"] > 0.0
    assert audit["same_snapshot_for_all_arms"] is True
    assert audit["live_network_during_run"] is False


def test_runner_task_contract_preserves_dataset_metadata_and_four_way_exposure():
    specs = snapshot.load_canary_task_specs()

    assert len(specs) == 8
    assert [spec["dataset_id"] for spec in specs] == [
        94,
        89,
        82,
        90,
        100,
        97,
        86,
        78,
    ]
    for selection_order, spec in enumerate(specs):
        assert spec["task_id"] == f"deepresearchbench-en-{spec['dataset_id']:03d}"
        assert spec["selection_split"] == "canary"
        assert spec["selection_order"] == selection_order
        assert spec["dataset_commit"] == snapshot.drb.DATASET_COMMIT
        assert spec["language"] == "en"
        assert spec["original_task"] in spec["task"]
        assert "exactly four research angles" in spec["task"]
        assert len(spec["candidate_phrases"]) == 4
        assert len(spec["candidate_doc_ids"]) == 4
        assert len(set(spec["candidate_phrases"])) == 4
        assert len(set(spec["candidate_doc_ids"])) == 4
        assert spec["rank_terms"]
        assert spec["frozen_mcp_snapshot_id"] == snapshot.FROZEN_MCP_SNAPSHOT_ID
        assert spec["evidence_snapshot_sha256"] == (
            snapshot.EVIDENCE_SNAPSHOT_SHA256
        )


def test_all_candidate_queries_retrieve_and_fetch_the_frozen_document():
    for spec in snapshot.load_canary_task_specs():
        for phrase, expected_doc_id in zip(
            spec["candidate_phrases"], spec["candidate_doc_ids"], strict=True
        ):
            first = snapshot.rank_documents(phrase, 3)
            replay = snapshot.rank_documents(phrase, 3)
            assert first == replay
            assert len(first) == 3
            assert first[0]["doc_id"] == expected_doc_id
            assert first[0]["score"] > first[1]["score"]
            assert first[0]["snapshot_id"] == snapshot.FROZEN_MCP_SNAPSHOT_ID

            fetched = snapshot.fetch_document(expected_doc_id)
            replayed_fetch = snapshot.fetch_document(expected_doc_id)
            assert fetched == replayed_fetch
            assert fetched["task_id"] == spec["task_id"]
            assert fetched["dataset_id"] == spec["dataset_id"]
            assert fetched["candidate_phrase"] == phrase
            assert fetched["canonical_url"].startswith("https://")
            assert "frozen.example" not in fetched["canonical_url"]
            assert fetched["content_origin"] == "authored_paraphrase_v1"
            assert fetched["content_sha256"] == hashlib.sha256(
                fetched["content"].encode("utf-8")
            ).hexdigest()


def test_three_arm_replay_reads_identical_search_and_page_payloads():
    phrase = snapshot.load_canary_task_specs()[0]["candidate_phrases"][0]
    arm_payloads = {
        arm: {
            "search": snapshot.rank_documents(phrase),
            "fetch": snapshot.fetch_document(
                snapshot.rank_documents(phrase)[0]["doc_id"]
            ),
        }
        for arm in ("accl", "capacity_matched_blind", "adaptive_continuum")
    }

    assert arm_payloads["accl"] == arm_payloads["capacity_matched_blind"]
    assert arm_payloads["accl"] == arm_payloads["adaptive_continuum"]


def test_snapshot_records_query_license_and_external_page_rights_boundary():
    payload = snapshot.load_evidence_snapshot()
    frozen = payload["snapshot"]

    assert frozen["dataset"]["license"] == "Apache-2.0"
    assert frozen["dataset"]["official_commit"] == snapshot.drb.DATASET_COMMIT
    assert frozen["dataset"]["query_artifact_sha256"] == (
        snapshot.drb.DATASET_SOURCE_SHA256
    )
    assert "original short paraphrase" in frozen["rights_boundary"][
        "evidence_cards"
    ]
    assert "does not import official reference reports" in frozen[
        "rights_boundary"
    ]["claim_boundary"]


def test_snapshot_hash_drift_is_rejected(tmp_path: Path):
    drifted = tmp_path / "evidence.json"
    payload = json.loads(snapshot.EVIDENCE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    payload["tasks"][0]["branches"][0]["content"] += " drift"
    drifted.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="snapshot SHA-256 drifted"):
        snapshot.load_evidence_snapshot(drifted)


def test_unknown_document_and_empty_search_are_rejected():
    with pytest.raises(ValueError, match="unknown doc_id"):
        snapshot.fetch_document("missing")
    with pytest.raises(ValueError, match="at least one token"):
        snapshot.rank_documents("---")
