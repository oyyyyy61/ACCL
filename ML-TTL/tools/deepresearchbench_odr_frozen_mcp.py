"""Immutable local evidence service for the DeepResearch Bench ODR canary."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
import sys
import time

from mcp.server.fastmcp import FastMCP

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ml_ttl import deepresearchbench_odr_snapshot as snapshot  # noqa: E402


def _delay_for(value: str) -> float:
    return 0.10 + (int(hashlib.sha256(value.encode()).hexdigest()[:2], 16) % 5) * 0.12


mcp = FastMCP(
    "deepresearchbench-odr-frozen-research-corpus",
    host=snapshot.FROZEN_MCP_HOST,
    port=snapshot.FROZEN_MCP_PORT,
    streamable_http_path=snapshot.FROZEN_MCP_PATH,
    json_response=True,
    stateless_http=True,
)


@mcp.tool(description="Search the immutable DeepResearch Bench ODR evidence snapshot.")
async def frozen_search(query: str, k: int = 3) -> str:
    started = time.time()
    await asyncio.sleep(_delay_for(query))
    payload = snapshot.rank_documents(query, k)
    print(
        json.dumps(
            {
                "event": "frozen_search",
                "query": query,
                "results": [item["doc_id"] for item in payload],
                "scorer_version": snapshot.FROZEN_MCP_SEARCH_SCORER_VERSION,
                "snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
                "started": started,
                "ended": time.time(),
            }
        ),
        flush=True,
    )
    return json.dumps(payload)


@mcp.tool(description="Fetch one authored card from the immutable evidence snapshot.")
async def frozen_fetch(doc_id: str, max_chars: int = 1600) -> str:
    started = time.time()
    await asyncio.sleep(_delay_for(doc_id))
    payload = snapshot.fetch_document(doc_id, max_chars)
    print(
        json.dumps(
            {
                "event": "frozen_fetch",
                "doc_id": doc_id,
                "snapshot_id": snapshot.FROZEN_MCP_SNAPSHOT_ID,
                "started": started,
                "ended": time.time(),
            }
        ),
        flush=True,
    )
    return json.dumps(payload)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
