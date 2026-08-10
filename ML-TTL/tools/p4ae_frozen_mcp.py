"""Immutable local evidence service for the held-out P4ae workflows."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time

from mcp.server.fastmcp import FastMCP

CORPUS_SNAPSHOT_ID = "p4ae-heldout-odr-20260809-v1"
SEARCH_SCORER_VERSION = "field_coverage_lexical_v1"
TITLE_COVERAGE_WEIGHT = 0.8
CONTENT_COVERAGE_WEIGHT = 0.2


def _document(doc_id: str, title: str, content: str) -> dict[str, str]:
    return {
        "title": title,
        "url": f"https://frozen.example/{doc_id}",
        "content": content,
    }


DOCS = {
    "island-solar-battery-2026": _document(
        "island-solar-battery-2026",
        "Solar battery microgrids evidence snapshot",
        (
            "Solar battery microgrids offer rapid deployability and modular outage "
            "reliability without imported fuel. Sized reserves can cover multi-day "
            "outages, while mature equipment supports predictable lifecycle cost, "
            "low emissions, and routine maintenance. Prolonged cloudy weather still "
            "requires conservative storage sizing and demand management."
        ),
    ),
    "island-wind-battery-2026": _document(
        "island-wind-battery-2026",
        "Wind battery microgrids evidence snapshot",
        (
            "Wind battery microgrids reduce fuel use and emissions when the local "
            "resource is strong. Turbine maintenance and storm shutdowns complicate "
            "outage reliability, and island crane access can increase lifecycle cost."
        ),
    ),
    "island-diesel-hybrid-2026": _document(
        "island-diesel-hybrid-2026",
        "Diesel hybrid microgrids evidence snapshot",
        (
            "Diesel hybrid microgrids are readily deployable and dispatchable during "
            "an outage. Imported fuel exposure, volatile operating cost, emissions, "
            "and engine maintenance weaken long-duration resilience."
        ),
    ),
    "island-geothermal-2026": _document(
        "island-geothermal-2026",
        "Geothermal microgrids evidence snapshot",
        (
            "Geothermal microgrids can provide firm low-emissions power and strong "
            "reliability with little fuel exposure. Exploration risk, long deployment "
            "lead time, specialized maintenance, and high initial cost limit feasible "
            "sites."
        ),
    ),
    "hospital-ice-storage-2026": _document(
        "hospital-ice-storage-2026",
        "Ice thermal storage evidence snapshot",
        (
            "Ice thermal storage shifts efficient cooling production into off-peak "
            "hours and supplies dependable cooling through a defined outage duration. "
            "Mature tanks integrate with existing hospital infrastructure, supporting "
            "rapid deployability, predictable lifecycle cost, high reliability, and "
            "straightforward maintenance. Backup power is still needed for pumps."
        ),
    ),
    "hospital-phase-change-2026": _document(
        "hospital-phase-change-2026",
        "Phase change storage evidence snapshot",
        (
            "Phase change storage offers compact cooling duration and good efficiency. "
            "Specialized materials and controls raise lifecycle cost, infrastructure "
            "integration effort, and maintenance uncertainty."
        ),
    ),
    "hospital-battery-chiller-2026": _document(
        "hospital-battery-chiller-2026",
        "Battery backed chillers evidence snapshot",
        (
            "Battery backed chillers preserve normal cooling controls during a short "
            "outage and are modular to deploy. Long outage duration requires costly "
            "battery infrastructure, and conversion losses reduce system efficiency."
        ),
    ),
    "hospital-absorption-chiller-2026": _document(
        "hospital-absorption-chiller-2026",
        "Absorption chillers evidence snapshot",
        (
            "Absorption chillers can use waste heat for cooling and reduce electric "
            "demand. Cooling reliability depends on a continuous heat source; complex "
            "infrastructure, water treatment, and maintenance add implementation cost."
        ),
    ),
    "port-battery-truck-2026": _document(
        "port-battery-truck-2026",
        "Battery electric trucks evidence snapshot",
        (
            "Battery electric trucks have commercial readiness for predictable port "
            "routes and can cut lifecycle emissions. Depot charging infrastructure, "
            "managed dwell time, and mature service networks support deployability, "
            "cargo throughput, and lower operating cost. Grid upgrades and charger "
            "implementation remain material risks."
        ),
    ),
    "port-hydrogen-truck-2026": _document(
        "port-hydrogen-truck-2026",
        "Hydrogen fuel cell trucks evidence snapshot",
        (
            "Hydrogen fuel cell trucks refuel quickly and preserve cargo throughput. "
            "Limited vehicle readiness, costly fueling infrastructure, uncertain "
            "hydrogen emissions, and high operating cost slow deployment."
        ),
    ),
    "port-catenary-truck-2026": _document(
        "port-catenary-truck-2026",
        "Overhead catenary trucks evidence snapshot",
        (
            "Overhead catenary trucks can reduce corridor emissions and battery size. "
            "Roadside electrical infrastructure is capital intensive, route-specific, "
            "and exposed to implementation and interoperability risk."
        ),
    ),
    "port-rail-shift-2026": _document(
        "port-rail-shift-2026",
        "Rail modal shift evidence snapshot",
        (
            "Rail modal shift lowers lifecycle emissions for long inland hauls. Yard "
            "capacity, scheduling infrastructure, and transfer handling can constrain "
            "port throughput and near-term deployability."
        ),
    ),
    "wildfire-prescribed-burn-2026": _document(
        "wildfire-prescribed-burn-2026",
        "Prescribed burning evidence snapshot",
        (
            "Prescribed burning delivers landscape-scale near-term risk reduction by "
            "removing surface fuel. Repeated treatment can maintain ecological effects "
            "at moderate lifecycle cost, while smoke planning, equitable protection, "
            "weather windows, deployable crew scale, maintenance, and implementation "
            "risk require active governance."
        ),
    ),
    "wildfire-mechanical-thin-2026": _document(
        "wildfire-mechanical-thin-2026",
        "Mechanical thinning evidence snapshot",
        (
            "Mechanical thinning gives immediate risk reduction around accessible "
            "assets. High lifecycle cost, limited crew capacity, habitat disturbance, "
            "slash disposal, and repeated maintenance constrain implementation."
        ),
    ),
    "wildfire-targeted-grazing-2026": _document(
        "wildfire-targeted-grazing-2026",
        "Targeted grazing evidence snapshot",
        (
            "Targeted grazing reduces fine fuels with modest equipment cost and can "
            "support local equity goals. Seasonal ecological constraints and limited "
            "scale require recurring maintenance."
        ),
    ),
    "wildfire-home-hardening-2026": _document(
        "wildfire-home-hardening-2026",
        "Home hardening evidence snapshot",
        (
            "Home hardening reduces structure ignition risk through roofs, vents, and "
            "defensible space. It is deployable parcel by parcel, though household "
            "cost, equity, inspection, and maintenance complicate broad implementation."
        ),
    ),
    "aviation-hefa-2026": _document(
        "aviation-hefa-2026",
        "HEFA sustainable aviation fuel evidence snapshot",
        (
            "HEFA sustainable aviation fuel has strong technical readiness and uses "
            "existing airport infrastructure. Certified supply can reduce lifecycle "
            "emissions, while feedstock scale, operating cost, traceability, and plant "
            "implementation risk determine achievable deployment."
        ),
    ),
    "aviation-alcohol-jet-2026": _document(
        "aviation-alcohol-jet-2026",
        "Alcohol to jet fuel evidence snapshot",
        (
            "Alcohol to jet fuel broadens feedstock options and can lower lifecycle "
            "emissions. Technical readiness is advancing, though conversion cost, "
            "commercial scale, and new plant implementation remain uncertain."
        ),
    ),
    "aviation-power-liquid-2026": _document(
        "aviation-power-liquid-2026",
        "Power to liquid fuel evidence snapshot",
        (
            "Power to liquid fuel can achieve very low lifecycle emissions with clean "
            "electricity. Low readiness, large electricity infrastructure, poor energy "
            "efficiency, and high operating cost constrain scale."
        ),
    ),
    "aviation-gasification-ft-2026": _document(
        "aviation-gasification-ft-2026",
        "Gasification Fischer Tropsch fuel evidence snapshot",
        (
            "Gasification Fischer Tropsch fuel can process waste feedstock and use "
            "existing airport infrastructure. Complex plants face readiness, scale, "
            "capital cost, emissions accounting, and implementation risk."
        ),
    ),
    "food-anaerobic-digestion-2026": _document(
        "food-anaerobic-digestion-2026",
        "Anaerobic digestion evidence snapshot",
        (
            "Anaerobic digestion provides high landfill diversion, captures lifecycle "
            "emissions, and enables energy and nutrient recovery. Enclosed receiving "
            "improves contamination control, while established equipment supports "
            "deployability and predictable operating cost. Feedstock preprocessing "
            "and digestate markets remain implementation risks."
        ),
    ),
    "food-aerated-composting-2026": _document(
        "food-aerated-composting-2026",
        "Aerated composting evidence snapshot",
        (
            "Aerated composting diverts landfill material and recovers nutrients at "
            "moderate operating cost. Contamination, odors, land needs, and methane "
            "emissions from poor process control affect implementation."
        ),
    ),
    "food-soldier-fly-2026": _document(
        "food-soldier-fly-2026",
        "Black soldier fly processing evidence snapshot",
        (
            "Black soldier fly processing recovers feed nutrients from selected food "
            "streams. Tight contamination controls, uncertain regulatory scale, and "
            "specialized operating requirements limit deployability."
        ),
    ),
    "food-source-reduction-2026": _document(
        "food-source-reduction-2026",
        "Source reduction programs evidence snapshot",
        (
            "Source reduction programs prevent landfill demand and lifecycle emissions "
            "at low operating cost. Measurement, behavior change, equitable incentives, "
            "and fragmented implementation constrain diversion at scale."
        ),
    ),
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
    "p4ae-frozen-research-corpus",
    host="127.0.0.1",
    port=18765,
    streamable_http_path="/mcp",
    json_response=True,
    stateless_http=True,
)


@mcp.tool(description="Search the immutable held-out P4ae evidence snapshot.")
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
