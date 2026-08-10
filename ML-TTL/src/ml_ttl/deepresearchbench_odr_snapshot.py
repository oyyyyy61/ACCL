"""Frozen evidence snapshot contract for the DeepResearch Bench ODR canary."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ml_ttl import deepresearchbench_odr_workload as drb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_SNAPSHOT_PATH = (
    PROJECT_ROOT / "data/e1u/deepresearchbench_odr_canary_evidence_v1.json"
)
EVIDENCE_SNAPSHOT_SHA256 = (
    "5e4be731209d5e22a76f3975b71842cf5177892afe6b202e9320eef110d692cb"
)
EVIDENCE_SCHEMA_VERSION = "ml_ttl_deepresearchbench_odr_canary_evidence_v1"
FROZEN_MCP_SCRIPT_PATH = PROJECT_ROOT / "tools/deepresearchbench_odr_frozen_mcp.py"
FROZEN_MCP_SNAPSHOT_ID = "deepresearchbench-odr-canary-20260810-v1"
FROZEN_MCP_SEARCH_SCORER_VERSION = "candidate_phrase_lexical_v1"
FROZEN_MCP_HOST = "127.0.0.1"
FROZEN_MCP_PORT = 18765
FROZEN_MCP_PATH = "/mcp"
BRANCHES_PER_TASK = 4
TOP_K = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> set[str]:
    return {
        _normalize_token(token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
    }


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_evidence_snapshot(
    snapshot_path: Path = EVIDENCE_SNAPSHOT_PATH,
) -> dict[str, Any]:
    """Load the immutable eight-task snapshot after validating its file hash."""

    observed_hash = _sha256(snapshot_path)
    if observed_hash != EVIDENCE_SNAPSHOT_SHA256:
        raise ValueError("DeepResearch Bench evidence snapshot SHA-256 drifted")
    payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != EVIDENCE_SCHEMA_VERSION:
        raise ValueError("unsupported DeepResearch Bench evidence schema")
    snapshot = payload.get("snapshot")
    if not isinstance(snapshot, Mapping):
        raise TypeError("evidence snapshot metadata is missing")
    expected = {
        "snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
        "search_scorer_version": FROZEN_MCP_SEARCH_SCORER_VERSION,
        "task_count": 8,
        "branches_per_task": BRANCHES_PER_TASK,
        "document_count": 32,
        "arm_invariant": True,
    }
    for field, value in expected.items():
        if snapshot.get(field) != value:
            raise ValueError(f"evidence snapshot has drifted metadata field {field}")
    replay = snapshot.get("replay_contract")
    required_replay = {
        "same_snapshot_for_all_arms": True,
        "same_document_order_for_all_arms": True,
        "same_search_scorer_for_all_arms": True,
        "live_network_during_run": False,
        "top_k": TOP_K,
    }
    if not isinstance(replay, Mapping) or any(
        replay.get(field) != value for field, value in required_replay.items()
    ):
        raise ValueError("evidence replay contract drifted")
    return payload


def _task_rows(payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not all(
        isinstance(task, Mapping) for task in tasks
    ):
        raise ValueError("evidence snapshot tasks must be JSON objects")
    return tuple(tasks)


def _branch_rows(task: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    branches = task.get("branches")
    if not isinstance(branches, list) or not all(
        isinstance(branch, Mapping) for branch in branches
    ):
        raise ValueError("evidence task branches must be JSON objects")
    return tuple(branches)


def _documents(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    documents: list[dict[str, Any]] = []
    for task in _task_rows(payload):
        for branch in _branch_rows(task):
            documents.append(
                {
                    **dict(branch),
                    "task_id": str(task["task_id"]),
                    "dataset_id": int(task["dataset_id"]),
                    "topic": str(task["topic"]),
                }
            )
    return tuple(documents)


def _coverage(query_tokens: set[str], field_tokens: set[str]) -> float:
    if not field_tokens:
        return 0.0
    return len(query_tokens & field_tokens) / len(field_tokens)


def _rank_documents(
    payload: Mapping[str, Any], query: str, k: int = 3
) -> list[dict[str, Any]]:
    query_tokens = _tokens(query)
    if not query_tokens:
        raise ValueError("search query must contain at least one token")
    normalized_query = " ".join(re.findall(r"[a-z0-9]+", query.lower()))
    ranked: list[dict[str, Any]] = []
    for document in _documents(payload):
        phrase = str(document["candidate_phrase"])
        phrase_tokens = _tokens(phrase)
        title_tokens = _tokens(str(document["title"]))
        content_tokens = _tokens(str(document["content"]))
        normalized_phrase = " ".join(re.findall(r"[a-z0-9]+", phrase.lower()))
        exact_phrase = float(normalized_phrase in normalized_query)
        phrase_coverage = _coverage(query_tokens, phrase_tokens)
        title_coverage = _coverage(query_tokens, title_tokens)
        content_coverage = _coverage(query_tokens, content_tokens)
        score = round(
            2.0 * exact_phrase
            + 3.0 * phrase_coverage
            + 1.25 * title_coverage
            + 0.25 * content_coverage,
            6,
        )
        ranked.append(
            {
                "doc_id": str(document["doc_id"]),
                "title": str(document["title"]),
                "canonical_url": str(document["canonical_url"]),
                "publisher": str(document["publisher"]),
                "task_id": str(document["task_id"]),
                "dataset_id": int(document["dataset_id"]),
                "candidate_phrase": phrase,
                "score": score,
                "score_components": {
                    "exact_candidate_phrase": exact_phrase,
                    "candidate_phrase_coverage": round(phrase_coverage, 6),
                    "title_coverage": round(title_coverage, 6),
                    "content_coverage": round(content_coverage, 6),
                },
                "scorer_version": FROZEN_MCP_SEARCH_SCORER_VERSION,
                "snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
                "snippet": "Metadata only. Call frozen_fetch for evidence text.",
                "content_sha256": _content_hash(str(document["content"])),
            }
        )
    ranked.sort(key=lambda row: (-float(row["score"]), str(row["doc_id"])))
    return ranked[: max(1, min(int(k), 5))]


def rank_documents(
    query: str,
    k: int = 3,
    snapshot_path: Path = EVIDENCE_SNAPSHOT_PATH,
) -> list[dict[str, Any]]:
    """Search the immutable global corpus with a deterministic lexical scorer."""

    return _rank_documents(load_evidence_snapshot(snapshot_path), query, k)


def fetch_document(
    doc_id: str,
    max_chars: int = 1600,
    snapshot_path: Path = EVIDENCE_SNAPSHOT_PATH,
) -> dict[str, Any]:
    """Return one immutable authored evidence card and its provenance metadata."""

    payload = load_evidence_snapshot(snapshot_path)
    by_id = {str(document["doc_id"]): document for document in _documents(payload)}
    if doc_id not in by_id:
        raise ValueError(f"unknown doc_id: {doc_id}")
    document = by_id[doc_id]
    content = str(document["content"])
    bounded_chars = max(200, min(int(max_chars), 4000))
    return {
        "doc_id": doc_id,
        "title": str(document["title"]),
        "canonical_url": str(document["canonical_url"]),
        "publisher": str(document["publisher"]),
        "source_type": str(document["source_type"]),
        "task_id": str(document["task_id"]),
        "dataset_id": int(document["dataset_id"]),
        "candidate_phrase": str(document["candidate_phrase"]),
        "content": content[:bounded_chars],
        "content_sha256": _content_hash(content),
        "content_origin": "authored_paraphrase_v1",
        "snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
    }


def _orchestrated_task(original_task: str, candidates: tuple[str, ...]) -> str:
    candidate_text = ", ".join(candidates[:-1]) + f", and {candidates[-1]}"
    return (
        "DeepResearch Bench query: "
        f"{original_task}\n\n"
        "Use an equal-budget probe of exactly four research angles in this order: "
        f"{candidate_text}. Issue exactly one ConductResearch call for each named "
        "angle; each call must cover only that angle. Dispatch all four calls "
        "together, then continue only the strongest evidence branch for the final "
        "fan-in report."
    )


def load_canary_task_specs(
    snapshot_path: Path = EVIDENCE_SNAPSHOT_PATH,
    source_path: Path = drb.SOURCE_JSONL_PATH,
    selection_manifest_path: Path = drb.SELECTION_MANIFEST_PATH,
) -> tuple[dict[str, Any], ...]:
    """Build runner-compatible four-way task specs in the frozen canary order."""

    payload = load_evidence_snapshot(snapshot_path)
    evidence_by_id = {
        int(task["dataset_id"]): task for task in _task_rows(payload)
    }
    specs: list[dict[str, Any]] = []
    for source in drb.load_task_specs(
        drb.CANARY_SPLIT,
        source_path=source_path,
        manifest_path=selection_manifest_path,
    ):
        dataset_id = int(source["dataset_id"])
        evidence = evidence_by_id.get(dataset_id)
        if evidence is None:
            raise ValueError(f"canary task {dataset_id} has no frozen evidence pack")
        branches = _branch_rows(evidence)
        candidates = tuple(str(branch["candidate_phrase"]) for branch in branches)
        doc_ids = tuple(str(branch["doc_id"]) for branch in branches)
        specs.append(
            {
                **source,
                "original_task": str(source["task"]),
                "task": _orchestrated_task(str(source["task"]), candidates),
                "candidate_phrases": candidates,
                "candidate_doc_ids": doc_ids,
                "rank_terms": {
                    str(term): float(weight)
                    for term, weight in dict(evidence["rank_terms"]).items()
                },
                "frozen_mcp_snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
                "frozen_mcp_search_scorer_version": (
                    FROZEN_MCP_SEARCH_SCORER_VERSION
                ),
                "evidence_snapshot_sha256": EVIDENCE_SNAPSHOT_SHA256,
            }
        )
    return tuple(specs)


def evidence_audit(
    snapshot_path: Path = EVIDENCE_SNAPSHOT_PATH,
    source_path: Path = drb.SOURCE_JSONL_PATH,
    selection_manifest_path: Path = drb.SELECTION_MANIFEST_PATH,
) -> dict[str, Any]:
    """Verify data provenance, four-way exposure, retrieval, and ranker separation."""

    payload = load_evidence_snapshot(snapshot_path)
    snapshot = payload["snapshot"]
    dataset = snapshot["dataset"]
    if dataset.get("official_commit") != drb.DATASET_COMMIT:
        raise ValueError("evidence snapshot dataset commit drifted")
    if dataset.get("query_artifact_sha256") != drb.DATASET_SOURCE_SHA256:
        raise ValueError("evidence snapshot query artifact hash drifted")
    if snapshot.get("selection_manifest_sha256") != _sha256(
        selection_manifest_path
    ):
        raise ValueError("evidence snapshot selection manifest hash drifted")

    specs = load_canary_task_specs(
        snapshot_path,
        source_path,
        selection_manifest_path,
    )
    task_rows = _task_rows(payload)
    if [int(task["dataset_id"]) for task in task_rows] != [
        int(spec["dataset_id"]) for spec in specs
    ]:
        raise ValueError("evidence tasks do not follow the frozen canary order")

    doc_ids: list[str] = []
    candidate_phrases: list[str] = []
    top1_margins: list[float] = []
    winner_gaps: list[float] = []
    for task, spec in zip(task_rows, specs, strict=True):
        branches = _branch_rows(task)
        if len(branches) != BRANCHES_PER_TASK:
            raise ValueError("every canary task must have exactly four branches")
        if [int(branch["planner_rank"]) for branch in branches] != list(
            range(BRANCHES_PER_TASK)
        ):
            raise ValueError("evidence branch planner ranks drifted")
        for branch in branches:
            doc_id = str(branch["doc_id"])
            phrase = str(branch["candidate_phrase"])
            if not str(branch["canonical_url"]).startswith("https://"):
                raise ValueError("evidence canonical URL must use HTTPS")
            if len(str(branch["content"])) < 200:
                raise ValueError("evidence card is too short for the canary")
            ranking = _rank_documents(payload, phrase, 3)
            if ranking[0]["doc_id"] != doc_id:
                raise ValueError(f"candidate phrase does not retrieve {doc_id} at top-1")
            margin = float(ranking[0]["score"]) - float(ranking[1]["score"])
            if margin <= 0.0:
                raise ValueError("candidate phrase has no positive top-1 margin")
            top1_margins.append(margin)
            doc_ids.append(doc_id)
            candidate_phrases.append(phrase)

        rank_terms = dict(spec["rank_terms"])
        rubric_scores = [
            sum(
                float(weight)
                for term, weight in rank_terms.items()
                if term in _tokens(str(branch["content"]))
            )
            for branch in branches
        ]
        ordered_scores = sorted(rubric_scores, reverse=True)
        winner_gap = ordered_scores[0] - ordered_scores[1]
        if winner_gap <= 0.0:
            raise ValueError("task has no deterministic post-fetch top-1 winner")
        winner_gaps.append(winner_gap)

    if len(doc_ids) != len(set(doc_ids)):
        raise ValueError("evidence document IDs must be globally unique")
    if len(candidate_phrases) != len(set(candidate_phrases)):
        raise ValueError("candidate phrases must be globally unique")
    return {
        "snapshot_path": str(snapshot_path.resolve()),
        "snapshot_sha256": _sha256(snapshot_path),
        "snapshot_id": FROZEN_MCP_SNAPSHOT_ID,
        "search_scorer_version": FROZEN_MCP_SEARCH_SCORER_VERSION,
        "task_count": len(specs),
        "document_count": len(doc_ids),
        "branches_per_task": BRANCHES_PER_TASK,
        "dataset_ids": [int(spec["dataset_id"]) for spec in specs],
        "all_candidate_queries_retrieve_expected_top1": True,
        "minimum_search_top1_margin": min(top1_margins),
        "all_post_fetch_winners_untied": True,
        "minimum_post_fetch_winner_gap": min(winner_gaps),
        "same_snapshot_for_all_arms": True,
        "live_network_during_run": False,
        "rights_boundary": dict(snapshot["rights_boundary"]),
    }
