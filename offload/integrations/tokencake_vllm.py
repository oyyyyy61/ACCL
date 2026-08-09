"""vLLM adapter for Tokencake's real CPU-to-GPU predictive uploads."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokencakePrefetchResult:
    target_blocks: int
    prompt_tokens: int
    started: bool
    completed: bool
    loaded_tokens: int
    local_gpu_hit_tokens: int
    external_hit_tokens: int
    wall_ms: float
    reason: str
    raw: dict[str, Any]


@dataclass(frozen=True)
class TokencakeKVSnapshot:
    total_blocks: int
    used_blocks: int
    free_blocks: int
    usage_ratio: float
    interval_peak_used_blocks: int
    interval_peak_usage_ratio: float
    prefix_cache_evicted_blocks: int
    engine_core_module_file: str
    ttl_retention: dict[str, int] = field(default_factory=dict)


class TokencakeVLLMAdapter:
    """Issues scheduler-owned prefix loads without generating model tokens."""

    def __init__(self, llm: Any, *, block_size: int, timeout_s: float) -> None:
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        method = getattr(llm, "prefetch_kv_cache", None)
        if not callable(method):
            raise RuntimeError("loaded vLLM has no prefetch_kv_cache API")
        snapshot_method = getattr(llm, "get_kv_cache_snapshot", None)
        if not callable(snapshot_method):
            raise RuntimeError("loaded vLLM has no get_kv_cache_snapshot API")
        self.llm = llm
        self.block_size = block_size
        self.timeout_s = timeout_s

    def kv_cache_snapshot(self) -> TokencakeKVSnapshot:
        raw = self.llm.get_kv_cache_snapshot()
        return TokencakeKVSnapshot(
            total_blocks=int(raw["total_blocks"]),
            used_blocks=int(raw["used_blocks"]),
            free_blocks=int(raw["free_blocks"]),
            usage_ratio=float(raw["usage_ratio"]),
            interval_peak_used_blocks=int(raw["interval_peak_used_blocks"]),
            interval_peak_usage_ratio=float(raw["interval_peak_usage_ratio"]),
            prefix_cache_evicted_blocks=int(
                raw.get("prefix_cache_evicted_blocks", 0)
            ),
            engine_core_module_file=str(raw.get("engine_core_module_file", "")),
            ttl_retention={
                str(key): int(value)
                for key, value in (raw.get("ttl_retention") or {}).items()
            },
        )

    def prefetch_to_blocks(
        self,
        *,
        prompt_token_ids: list[int],
        target_blocks: int,
        kv_transfer_params: dict[str, Any],
        request_namespace: str,
    ) -> TokencakePrefetchResult:
        if target_blocks <= 0:
            raise ValueError("target_blocks must be positive")
        target_tokens = min(len(prompt_token_ids), target_blocks * self.block_size)
        if target_tokens <= 0:
            raise ValueError("prompt_token_ids must be non-empty")
        request_id = (
            f"__tokencake_prefetch:{request_namespace}:{target_blocks}:{time.time_ns()}"
        )
        result = self.llm.prefetch_kv_cache(
            prompt_token_ids=prompt_token_ids[:target_tokens],
            kv_transfer_params=dict(kv_transfer_params),
            request_id=request_id,
            timeout_s=self.timeout_s,
        )
        return TokencakePrefetchResult(
            target_blocks=target_blocks,
            prompt_tokens=target_tokens,
            started=bool(result.get("started", False)),
            completed=bool(result.get("completed", False)),
            loaded_tokens=int(result.get("loaded_tokens", 0) or 0),
            local_gpu_hit_tokens=int(result.get("local_gpu_hit_tokens", 0) or 0),
            external_hit_tokens=int(result.get("external_hit_tokens", 0) or 0),
            wall_ms=float(result.get("wall_ms", 0.0) or 0.0),
            reason=str(result.get("reason", "unknown")),
            raw=dict(result),
        )
