# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared metric helpers for FlashAgents Phase 0/1 microbenchmarks."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


def now_s() -> float:
    return time.perf_counter()


def ms(seconds: float) -> float:
    return seconds * 1000.0


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return statistics.mean(items) if items else float("nan")


def median(values: Iterable[float]) -> float:
    items = list(values)
    return statistics.median(items) if items else float("nan")


@dataclass
class ChunkRecord:
    chunk_index: int
    token_ids: list[int]
    cumulative_tokens: int
    enqueue_ms: float | None = None
    schedule_ms: float | None = None
    end_ms: float | None = None
    arrival_ms: float | None = None
    final: bool = False


@dataclass
class IasipMetrics:
    mode: str
    request_id: str
    chunk_size: int
    experiment_fingerprint: str | None = None
    config_id: str | None = None
    sample_kind: str = "formal"
    repeat: int | None = None
    warmup: bool = False
    concurrency: int = 1
    downstream_prefix_tokens: int | None = None
    upstream_output_tokens: int | None = None
    upstream_tps: float | None = None
    a_timeline_source: str = "captured_or_synthetic_replay"
    benchmark_start_time_s: float | None = None
    t_A_first_ms: float | None = None
    t_A_done_ms: float | None = None
    t_B_session_created_ms: float | None = None
    t_B_final_received_ms: float | None = None
    t_B_decode_start_ms: float | None = None
    t_B_first_ms: float | None = None
    t_B_done_ms: float | None = None
    b_prefill_tokens: int = 0
    chunk_count: int = 0
    gpu_steps: int | None = None
    scheduler_queue_ms: float | None = None
    target_a_tpot_ms: float | None = None
    a_tpot_ms: float | None = None
    synthetic_a_overlap_window_ms: float | None = None
    actual_overlap_ms: float | None = None
    exposed_prefill_after_A_done_ms: float | None = None
    transition_ms: float | None = None
    e2e_latency_ms: float | None = None
    pre_final_output_seen: bool | None = None
    b_prompt_token_ids: list[int] | None = None
    b_output_token_ids: list[int] | None = None
    chunks: list[ChunkRecord] | None = None


def append_jsonl(path: Path, records: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            payload = (
                asdict(record) if hasattr(record, "__dataclass_fields__") else record
            )
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
