"""Immutable local evidence service for the held-out P4ad workflows."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time

from mcp.server.fastmcp import FastMCP

CORPUS_SNAPSHOT_ID = "p4ad-heldout-odr-20260809-v1"
SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
TITLE_COVERAGE_WEIGHT = 0.8
CONTENT_COVERAGE_WEIGHT = 0.2

DOCS = {
    "water-reuse-2025": {
        "title": "Potable water reuse planning evidence snapshot",
        "url": "https://frozen.example/water-reuse-2025",
        "content": (
            "Potable water reuse supplies a drought-reliable local volume that is "
            "largely independent of rainfall. Advanced treatment has material energy "
            "demand, while mature plants provide predictable lifecycle cost and "
            "phased implementation. The main implementation risks are public "
            "acceptance, concentrate management, and operator readiness."
        ),
    },
    "seawater-desal-2025": {
        "title": "Seawater desalination planning evidence snapshot",
        "url": "https://frozen.example/seawater-desal-2025",
        "content": (
            "Seawater desalination can add a large rainfall-independent supply. "
            "Electricity demand and intake or brine permitting raise operating cost "
            "and implementation risk, and construction requires a long lead time."
        ),
    },
    "leak-reduction-2025": {
        "title": "Distribution leak reduction evidence snapshot",
        "url": "https://frozen.example/leak-reduction-2025",
        "content": (
            "Leak detection and pressure management recover existing treated water "
            "with low energy use. Deployable volume depends on network condition, and "
            "savings alone may not provide drought reliability during a long outage."
        ),
    },
    "aquifer-storage-2025": {
        "title": "Aquifer storage and recovery planning evidence snapshot",
        "url": "https://frozen.example/aquifer-storage-2025",
        "content": (
            "Aquifer storage and recovery banks seasonal water underground for "
            "drought reliability and deployable emergency volume with comparatively "
            "low energy demand. Lifecycle cost can be favorable where recharge wells "
            "already exist. Hydrogeology, water quality, permitting, and recovery "
            "rates remain the main implementation risks."
        ),
    },
    "heat-pump-2025": {
        "title": "Industrial heat pump evidence snapshot",
        "url": "https://frozen.example/heat-pump-2025",
        "content": (
            "Industrial heat pumps provide high efficiency for medium-temperature "
            "process heat and reduce direct emissions. Commercial readiness is strong "
            "where a suitable waste-heat source exists. Electrical infrastructure, "
            "operating cost, refrigerant choice, and process integration remain the "
            "main project risks."
        ),
    },
    "electric-boiler-2025": {
        "title": "Electric boiler process-heat evidence snapshot",
        "url": "https://frozen.example/electric-boiler-2025",
        "content": (
            "Electric boilers are technically ready and easy to integrate, but unit "
            "efficiency does not offset high electricity operating cost. Grid capacity "
            "and upstream emissions determine project performance."
        ),
    },
    "green-hydrogen-2025": {
        "title": "Green hydrogen process-heat evidence snapshot",
        "url": "https://frozen.example/green-hydrogen-2025",
        "content": (
            "Green hydrogen can address very high temperatures, yet medium-temperature "
            "use faces low chain efficiency, limited infrastructure and readiness, and "
            "high operating cost. Storage and burner conversion add integration risk."
        ),
    },
    "thermal-storage-2025": {
        "title": "Thermal energy storage process-heat evidence snapshot",
        "url": "https://frozen.example/thermal-storage-2025",
        "content": (
            "Thermal energy storage shifts electric or recovered heat into plant "
            "process demand with high cycle efficiency and established technical "
            "readiness. Storage vessels require physical infrastructure, while "
            "off-peak charging can reduce operating cost and emissions. Temperature "
            "matching and controls determine integration risk."
        ),
    },
    "seawall-2025": {
        "title": "Seawall flood-adaptation evidence snapshot",
        "url": "https://frozen.example/seawall-2025",
        "content": (
            "Seawalls provide strong near-term protection for dense assets. High "
            "lifecycle cost, maintenance, reflected erosion, and unequal residual risk "
            "create ecological and equity concerns."
        ),
    },
    "living-shoreline-2025": {
        "title": "Living shoreline flood-adaptation evidence snapshot",
        "url": "https://frozen.example/living-shoreline-2025",
        "content": (
            "Living shorelines combine near-term wave protection with ecological "
            "benefit and public access. Phased implementation can improve equity and "
            "lower lifecycle cost, although establishment, available space, storm "
            "limits, and adaptive maintenance remain implementation risks."
        ),
    },
    "managed-retreat-2025": {
        "title": "Managed retreat flood-adaptation evidence snapshot",
        "url": "https://frozen.example/managed-retreat-2025",
        "content": (
            "Managed retreat removes long-term exposure and can restore ecological "
            "space. Property acquisition, near-term protection gaps, political "
            "implementation, and distributional equity make delivery difficult."
        ),
    },
    "floodable-park-2025": {
        "title": "Floodable park adaptation evidence snapshot",
        "url": "https://frozen.example/floodable-park-2025",
        "content": (
            "Floodable parks provide near-term protection by storing surge and runoff "
            "while adding ecological benefit and public access. Phased construction "
            "can support equity and moderate lifecycle cost. Land availability, "
            "implementation coordination, sediment cleanup, and maintenance remain "
            "important risks."
        ),
    },
}


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text: str) -> set[str]:
    return {_normalize_token(token) for token in re.findall(r"[a-z0-9]+", text.lower())}


def _content_hash(doc: dict[str, str]) -> str:
    return hashlib.sha256(doc["content"].encode()).hexdigest()


def _delay_for(value: str) -> float:
    return 0.10 + (int(hashlib.sha256(value.encode()).hexdigest()[:2], 16) % 5) * 0.12


def _rank_documents(query: str, k: int = 3) -> list[dict[str, object]]:
    query_tokens = _tokens(query)
    if not query_tokens:
        raise ValueError("search query must contain at least one token")
    ranked = []
    for doc_id, doc in DOCS.items():
        title_tokens = _tokens(doc["title"])
        content_tokens = _tokens(doc["content"])
        title_coverage = len(query_tokens & title_tokens) / len(title_tokens)
        content_coverage = len(query_tokens & content_tokens) / len(content_tokens)
        score = round(
            TITLE_COVERAGE_WEIGHT * title_coverage
            + CONTENT_COVERAGE_WEIGHT * content_coverage,
            6,
        )
        ranked.append(
            {
                "doc_id": doc_id,
                "title": doc["title"],
                "canonical_url": doc["url"],
                "score": score,
                "score_components": {
                    "title_coverage": round(title_coverage, 6),
                    "content_coverage": round(content_coverage, 6),
                },
                "scorer_version": SEARCH_SCORER_VERSION,
                "snapshot_id": CORPUS_SNAPSHOT_ID,
                "snippet": "Metadata only. Call frozen_fetch for evidence text.",
                "content_sha256": _content_hash(doc),
            }
        )
    ranked.sort(key=lambda item: (-float(item["score"]), str(item["doc_id"])))
    return ranked[: max(1, min(k, 5))]


mcp = FastMCP(
    "p4ad-frozen-research-corpus",
    host="127.0.0.1",
    port=18765,
    streamable_http_path="/mcp",
    json_response=True,
    stateless_http=True,
)


@mcp.tool(description="Search the immutable held-out P4ad evidence snapshot.")
async def frozen_search(query: str, k: int = 3) -> str:
    started = time.time()
    await asyncio.sleep(_delay_for(query))
    payload = _rank_documents(query, k)
    print(
        json.dumps(
            {
                "event": "frozen_search",
                "query": query,
                "results": [item["doc_id"] for item in payload],
                "scorer_version": SEARCH_SCORER_VERSION,
                "snapshot_id": CORPUS_SNAPSHOT_ID,
                "started": started,
                "ended": time.time(),
            }
        ),
        flush=True,
    )
    return json.dumps(payload)


@mcp.tool(description="Fetch immutable text for one document returned by frozen_search.")
async def frozen_fetch(doc_id: str, max_chars: int = 1600) -> str:
    started = time.time()
    await asyncio.sleep(_delay_for(doc_id))
    if doc_id not in DOCS:
        raise ValueError(f"unknown doc_id: {doc_id}")
    doc = DOCS[doc_id]
    payload = {
        "doc_id": doc_id,
        "title": doc["title"],
        "canonical_url": doc["url"],
        "content": doc["content"][: max(200, min(max_chars, 4000))],
        "content_sha256": _content_hash(doc),
        "snapshot_id": CORPUS_SNAPSHOT_ID,
    }
    print(
        json.dumps(
            {
                "event": "frozen_fetch",
                "doc_id": doc_id,
                "started": started,
                "ended": time.time(),
            }
        ),
        flush=True,
    )
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
