# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequential A -> B baseline for FlashAgents-style measurements.

This benchmark intentionally does not implement streaming prefill overlap. It
records the timing contract that Phase 1 should preserve and improve:

    downstream_response_latency = t_B_first_token - t_A_first_token

Agent B is submitted only after Agent A finishes. Agent A token chunk boundary
timestamps are still recorded so a future overlap implementation can use the
same output schema for apples-to-apples comparisons.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM


DEFAULT_AGENT_A_PROMPT = (
    "You are Agent A. Produce a detailed technical analysis of streaming "
    "handoffs in multi-agent LLM systems. Use numbered points and concrete "
    "engineering details. "
)

DEFAULT_AGENT_B_PREFIX = (
    "You are Agent B. Read the upstream agent's message and produce a concise "
    "implementation checklist for a vLLM engineer.\n\nUpstream message:\n"
)


@dataclass
class ChunkEvent:
    chunk_index: int
    elapsed_ms: float
    cumulative_tokens: int


@dataclass
class GenerationTrace:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    submit_to_first_ms: float | None
    submit_to_done_ms: float
    first_token_elapsed_ms: float | None
    done_elapsed_ms: float
    text: str
    token_ids: list[int]
    chunk_events: list[ChunkEvent]


@dataclass
class PairTrace:
    mode: str
    concurrency: int
    repeat: int
    pair_index: int
    pair_id: str
    chunk_size: int
    a: GenerationTrace
    b: GenerationTrace
    a_first_to_done_ms: float | None
    b_submit_after_a_done_ms: float
    downstream_response_latency_ms: float | None
    end_to_end_first_a_to_first_b_ms: float | None
    end_to_end_pair_ms: float


def _now() -> float:
    return time.perf_counter()


def _ms(seconds: float) -> float:
    return seconds * 1000.0


def _expand_prompt(base: str, repeat: int) -> str:
    return base * max(1, repeat)


def _make_sampling_params(
    max_tokens: int,
    seed: int,
    ignore_eos: bool,
) -> SamplingParams:
    return SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        seed=seed,
        ignore_eos=ignore_eos,
        output_kind=RequestOutputKind.CUMULATIVE,
    )


async def _collect_generation(
    engine: AsyncLLM,
    request_id: str,
    prompt: str,
    params: SamplingParams,
    benchmark_start: float,
    chunk_size: int,
) -> GenerationTrace:
    submit_time = _now()
    first_token_time: float | None = None
    final_time = submit_time
    final_text = ""
    final_token_ids: list[int] = []
    prompt_tokens = 0
    next_chunk_tokens = chunk_size
    chunk_events: list[ChunkEvent] = []

    async for output in engine.generate(
        prompt=prompt,
        sampling_params=params,
        request_id=request_id,
    ):
        final_time = _now()
        if not output.outputs:
            continue

        completion = output.outputs[0]
        token_ids = list(completion.token_ids)
        if token_ids and first_token_time is None:
            first_token_time = final_time

        if chunk_size > 0:
            while len(token_ids) >= next_chunk_tokens:
                chunk_events.append(
                    ChunkEvent(
                        chunk_index=len(chunk_events),
                        elapsed_ms=_ms(final_time - benchmark_start),
                        cumulative_tokens=next_chunk_tokens,
                    )
                )
                next_chunk_tokens += chunk_size

        prompt_tokens = len(output.prompt_token_ids or [])
        final_text = completion.text
        final_token_ids = token_ids

    return GenerationTrace(
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        output_tokens=len(final_token_ids),
        submit_to_first_ms=(
            _ms(first_token_time - submit_time) if first_token_time else None
        ),
        submit_to_done_ms=_ms(final_time - submit_time),
        first_token_elapsed_ms=(
            _ms(first_token_time - benchmark_start) if first_token_time else None
        ),
        done_elapsed_ms=_ms(final_time - benchmark_start),
        text=final_text,
        token_ids=final_token_ids,
        chunk_events=chunk_events,
    )


async def _run_pair(
    engine: AsyncLLM,
    concurrency: int,
    repeat: int,
    pair_index: int,
    args: argparse.Namespace,
) -> PairTrace:
    pair_id = f"c{concurrency}-r{repeat}-p{pair_index}-{uuid.uuid4().hex[:8]}"
    benchmark_start = _now()

    a_prompt = _expand_prompt(args.agent_a_prompt, args.upstream_prompt_repeat)
    b_prefix = _expand_prompt(args.agent_b_prefix, args.downstream_prefix_repeat)

    a_params = _make_sampling_params(
        max_tokens=args.a_max_tokens,
        seed=args.seed + repeat * 100000 + pair_index * 2,
        ignore_eos=args.ignore_eos,
    )
    b_params = _make_sampling_params(
        max_tokens=args.b_max_tokens,
        seed=args.seed + repeat * 100000 + pair_index * 2 + 1,
        ignore_eos=args.ignore_eos,
    )

    a_trace = await _collect_generation(
        engine=engine,
        request_id=f"{pair_id}-agent-a",
        prompt=a_prompt,
        params=a_params,
        benchmark_start=benchmark_start,
        chunk_size=args.chunk_size,
    )

    b_submit_started = _now()
    b_prompt = f"{b_prefix}{a_trace.text}"
    b_trace = await _collect_generation(
        engine=engine,
        request_id=f"{pair_id}-agent-b",
        prompt=b_prompt,
        params=b_params,
        benchmark_start=benchmark_start,
        chunk_size=0,
    )

    pair_done = _now()
    downstream_latency_ms: float | None = None
    if (
        a_trace.first_token_elapsed_ms is not None
        and b_trace.first_token_elapsed_ms is not None
    ):
        downstream_latency_ms = (
            b_trace.first_token_elapsed_ms - a_trace.first_token_elapsed_ms
        )

    return PairTrace(
        mode="sequential_baseline",
        concurrency=concurrency,
        repeat=repeat,
        pair_index=pair_index,
        pair_id=pair_id,
        chunk_size=args.chunk_size,
        a=a_trace,
        b=b_trace,
        a_first_to_done_ms=(
            a_trace.done_elapsed_ms - a_trace.first_token_elapsed_ms
            if a_trace.first_token_elapsed_ms is not None
            else None
        ),
        b_submit_after_a_done_ms=_ms(b_submit_started - benchmark_start)
        - a_trace.done_elapsed_ms,
        downstream_response_latency_ms=downstream_latency_ms,
        end_to_end_first_a_to_first_b_ms=downstream_latency_ms,
        end_to_end_pair_ms=_ms(pair_done - benchmark_start),
    )


def _write_jsonl(path: Path, traces: Iterable[PairTrace]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for trace in traces:
            f.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")


def _mean(values: list[float]) -> float:
    return statistics.mean(values) if values else float("nan")


def _median(values: list[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _summary_rows(traces: list[PairTrace]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    concurrencies = sorted({trace.concurrency for trace in traces})
    for concurrency in concurrencies:
        group = [trace for trace in traces if trace.concurrency == concurrency]
        downstream = [
            trace.downstream_response_latency_ms
            for trace in group
            if trace.downstream_response_latency_ms is not None
        ]
        e2e = [trace.end_to_end_pair_ms for trace in group]
        b_ttft = [
            trace.b.submit_to_first_ms
            for trace in group
            if trace.b.submit_to_first_ms is not None
        ]
        a_tokens = [trace.a.output_tokens for trace in group]
        b_prompt_tokens = [trace.b.prompt_tokens for trace in group]
        rows.append(
            {
                "mode": "sequential_baseline",
                "concurrency": concurrency,
                "runs": len(group),
                "chunk_size": group[0].chunk_size if group else 0,
                "downstream_response_latency_ms_mean": _mean(downstream),
                "downstream_response_latency_ms_median": _median(downstream),
                "b_submit_to_first_ms_mean": _mean(b_ttft),
                "b_submit_to_first_ms_median": _median(b_ttft),
                "end_to_end_pair_ms_mean": _mean(e2e),
                "end_to_end_pair_ms_median": _median(e2e),
                "a_output_tokens_mean": _mean([float(v) for v in a_tokens]),
                "b_prompt_tokens_mean": _mean([float(v) for v in b_prompt_tokens]),
            }
        )
    return rows


def _write_summary(path: Path, traces: list[PairTrace]) -> None:
    rows = _summary_rows(traces)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_config(path: Path, args: argparse.Namespace) -> None:
    config = {
        key: value
        for key, value in vars(args).items()
        if key not in {"agent_a_prompt", "agent_b_prefix"}
    }
    config["agent_a_prompt_chars"] = len(args.agent_a_prompt)
    config["agent_b_prefix_chars"] = len(args.agent_b_prefix)
    path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")


def _build_engine_args(args: argparse.Namespace) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=args.model,
        tokenizer=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        seed=args.seed,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        long_prefill_token_threshold=args.long_prefill_token_threshold,
        enable_prefix_caching=args.enable_prefix_caching,
        enforce_eager=args.enforce_eager,
        disable_log_stats=args.disable_log_stats,
        enable_log_requests=args.enable_log_requests,
    )


async def _run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = output_dir / "runs.jsonl"
    summary_path = output_dir / "summary.csv"
    config_path = output_dir / "config.json"
    if runs_path.exists() and not args.append:
        runs_path.unlink()

    _write_config(config_path, args)

    engine = AsyncLLM.from_engine_args(_build_engine_args(args))
    all_traces: list[PairTrace] = []
    try:
        for concurrency in args.concurrency:
            for repeat in range(args.warmup_repeats + args.repeats):
                traces = await asyncio.gather(
                    *(
                        _run_pair(engine, concurrency, repeat, pair_index, args)
                        for pair_index in range(concurrency)
                    )
                )
                if repeat < args.warmup_repeats:
                    continue
                all_traces.extend(traces)
                _write_jsonl(runs_path, traces)
                _write_summary(summary_path, all_traces)
                print(
                    f"completed concurrency={concurrency} repeat={repeat} "
                    f"runs={len(traces)}"
                )
    finally:
        engine.shutdown()

    print(f"wrote {runs_path}")
    print(f"wrote {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlashAgents Phase 0 sequential A -> B baseline"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--long-prefill-token-threshold", type=int, default=0)
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-log-stats", action="store_true")
    parser.add_argument("--enable-log-requests", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")

    parser.add_argument("--concurrency", type=int, nargs="+", default=[1])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup-repeats", type=int, default=0)
    parser.add_argument("--a-max-tokens", type=int, default=1024)
    parser.add_argument("--b-max-tokens", type=int, default=128)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument(
        "--upstream-prompt-repeat",
        type=int,
        default=1,
        help="Repeat the Agent A prompt template to increase input length.",
    )
    parser.add_argument(
        "--downstream-prefix-repeat",
        type=int,
        default=1,
        help="Repeat the Agent B static prefix to increase prefill length.",
    )
    parser.add_argument("--agent-a-prompt", default=DEFAULT_AGENT_A_PROMPT)
    parser.add_argument("--agent-b-prefix", default=DEFAULT_AGENT_B_PREFIX)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
