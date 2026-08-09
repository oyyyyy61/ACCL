import asyncio
import hashlib
import json
import re
import time

from mcp.server.fastmcp import FastMCP


CORPUS_SNAPSHOT_ID = "odr-canary-20260803-v2"
SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
TITLE_COVERAGE_WEIGHT = 0.8
CONTENT_COVERAGE_WEIGHT = 0.2


DOCS = {
    "li-ion-2024": {
        "title": "Lithium-ion grid storage evidence snapshot",
        "url": "https://frozen.example/li-ion-2024",
        "content": "Lithium-ion systems have high round-trip efficiency and mature supply chains. The snapshot reports short-duration deployment strengths, fire-safety controls, and sensitivity to lithium and graphite prices. It identifies cycle life and augmentation costs as important project variables.",
    },
    "sodium-2024": {
        "title": "Sodium-ion grid storage evidence snapshot",
        "url": "https://frozen.example/sodium-2024",
        "content": "Sodium-ion systems use abundant feedstocks and can reduce exposure to lithium prices. The snapshot reports lower energy density, improving cold-temperature behavior, and limited commercial field history. Cost estimates remain sensitive to manufacturing scale.",
    },
    "flow-2024": {
        "title": "Flow battery grid storage evidence snapshot",
        "url": "https://frozen.example/flow-2024",
        "content": "Flow batteries decouple energy capacity from power hardware and can support long discharge durations. The snapshot reports long cycle life and low fire risk alongside larger footprints, pumps, and balance-of-plant costs. Project economics improve for longer duration use cases.",
    },
    "policy-us-2025": {
        "title": "United States semiconductor policy snapshot",
        "url": "https://frozen.example/policy-us-2025",
        "content": "The United States policy snapshot describes fabrication incentives, research funding, workforce programs, and guardrails. It notes implementation delays and the importance of upstream equipment and materials capacity.",
    },
    "policy-eu-2025": {
        "title": "European Union semiconductor policy snapshot",
        "url": "https://frozen.example/policy-eu-2025",
        "content": "The European Union snapshot emphasizes coordinated investment, pilot lines, resilient supply chains, and state-aid flexibility. It notes member-state variation and a focus on automotive and industrial strengths.",
    },
    "policy-cn-2025": {
        "title": "China semiconductor policy snapshot",
        "url": "https://frozen.example/policy-cn-2025",
        "content": "The China snapshot describes national funds, local incentives, domestic equipment substitution, and mature-node capacity. It reports duplication risks and continued constraints in leading-edge tools.",
    },
    "cool-roof-2024": {
        "title": "Cool roof field evidence snapshot",
        "url": "https://frozen.example/cool-roof-2024",
        "content": "Cool roofs increase solar reflectance and reduce roof surface temperature. Field evidence in this snapshot shows building-level cooling benefits with climate-dependent winter penalties and maintenance effects.",
    },
    "urban-tree-2024": {
        "title": "Urban tree field evidence snapshot",
        "url": "https://frozen.example/urban-tree-2024",
        "content": "Urban trees provide shade and evapotranspiration. The snapshot reports localized pedestrian cooling, distributional benefits, multi-year establishment time, water demand, and survival constraints.",
    },
    "reflective-pavement-2024": {
        "title": "Reflective pavement field evidence snapshot",
        "url": "https://frozen.example/reflective-pavement-2024",
        "content": "Reflective pavements can lower surface temperature while changing radiant exposure for pedestrians. The snapshot reports mixed air-temperature effects and highlights material durability and glare considerations.",
    },
}


def normalize_token(token):
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens(text):
    return {
        normalize_token(token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
    }


def content_hash(doc):
    return hashlib.sha256(doc["content"].encode()).hexdigest()


def delay_for(value):
    return 0.10 + (int(hashlib.sha256(value.encode()).hexdigest()[:2], 16) % 5) * 0.12


def rank_documents(query, k=3):
    query_tokens = tokens(query)
    if not query_tokens:
        raise ValueError("search query must contain at least one token")
    ranked = []
    for doc_id, doc in DOCS.items():
        title_tokens = tokens(doc["title"])
        content_tokens = tokens(doc["content"])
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
                "snippet": (
                    "Metadata only. Call frozen_fetch for evidence text."
                ),
                "content_sha256": content_hash(doc),
            }
        )
    ranked.sort(key=lambda item: (-item["score"], item["doc_id"]))
    return ranked[: max(1, min(k, 5))]


mcp = FastMCP(
    "frozen-research-corpus",
    host="127.0.0.1",
    port=18765,
    streamable_http_path="/mcp",
    json_response=True,
    stateless_http=True,
)


@mcp.tool(description="Search the fixed local evidence snapshot. Results contain metadata only; call frozen_fetch on relevant document ids before drawing conclusions.")
async def frozen_search(query: str, k: int = 3) -> str:
    started = time.time()
    await asyncio.sleep(delay_for(query))
    payload = rank_documents(query, k)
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


@mcp.tool(description="Fetch immutable text from one frozen document id returned by frozen_search.")
async def frozen_fetch(doc_id: str, max_chars: int = 1600) -> str:
    started = time.time()
    await asyncio.sleep(delay_for(doc_id))
    if doc_id not in DOCS:
        raise ValueError(f"unknown doc_id: {doc_id}")
    doc = DOCS[doc_id]
    payload = {
        "doc_id": doc_id,
        "title": doc["title"],
        "canonical_url": doc["url"],
        "content": doc["content"][: max(200, min(max_chars, 4000))],
        "content_sha256": content_hash(doc),
        "snapshot_id": CORPUS_SNAPSHOT_ID,
    }
    print(json.dumps({"event": "frozen_fetch", "doc_id": doc_id, "started": started, "ended": time.time()}), flush=True)
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
