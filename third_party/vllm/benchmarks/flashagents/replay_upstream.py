# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay a captured upstream token trace into Agent B."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.flashagents.metrics import IasipMetrics, append_jsonl, ms, now_s
from benchmarks.flashagents.two_agent_baseline import DEFAULT_AGENT_B_PREFIX
from vllm import TextPrompt, TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.outputs import RequestOutput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM


@dataclass
class LiveATrace:
    token_ids: list[int]
    first_ms: float | None
    done_ms: float
    tpot_ms: float | None


def _live_a_tpot_ms(
    first_ms: float | None, done_ms: float, output_tokens: int
) -> float | None:
    if first_ms is None or output_tokens <= 1:
        return None
    return (done_ms - first_ms) / (output_tokens - 1)


async def _collect_live_a(
    engine: AsyncLLM,
    args: argparse.Namespace,
    capture: dict,
    request_id: str,
    start_s: float,
    on_chunk: Callable[[list[int], bool], Awaitable[None]] | None = None,
) -> LiveATrace:
    if int(capture["chunk_size"]) <= 0:
        raise ValueError("live Agent A requires a positive chunk size")
    params = SamplingParams(
        temperature=0.0,
        max_tokens=len(capture["output_token_ids"]),
        seed=args.seed,
        ignore_eos=True,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    first_s: float | None = None
    done_s = start_s
    final_token_ids: list[int] = []
    sent_tokens = 0
    async for output in engine.generate(
        prompt=TextPrompt(prompt=capture["prompt"], cache_salt=request_id),
        sampling_params=params,
        request_id=request_id,
    ):
        done_s = now_s()
        if not output.outputs:
            continue
        token_ids = list(output.outputs[0].token_ids)
        if token_ids and first_s is None:
            first_s = done_s
        final_token_ids = token_ids
        if on_chunk is not None:
            while len(token_ids) - sent_tokens >= capture["chunk_size"]:
                end = sent_tokens + capture["chunk_size"]
                await on_chunk(token_ids[sent_tokens:end], False)
                sent_tokens = end

    if on_chunk is not None:
        await on_chunk(final_token_ids[sent_tokens:], True)
    first_ms = ms(first_s - start_s) if first_s is not None else None
    done_ms = ms(done_s - start_s)
    return LiveATrace(
        token_ids=final_token_ids,
        first_ms=first_ms,
        done_ms=done_ms,
        tpot_ms=_live_a_tpot_ms(first_ms, done_ms, len(final_token_ids)),
    )


def _engine_args(args: argparse.Namespace) -> AsyncEngineArgs:
    return AsyncEngineArgs(
        model=args.model,
        tokenizer=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
        seed=args.seed,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        disable_log_stats=args.disable_log_stats,
        enable_log_requests=args.enable_log_requests,
    )


def _encode_prefix(engine: AsyncLLM, text: str) -> list[int]:
    tokenizer = engine.get_tokenizer()
    return tokenizer.encode(text, add_special_tokens=False)


def _make_prefix_token_ids(engine: AsyncLLM, args: argparse.Namespace) -> list[int]:
    if args.downstream_prefix_tokens is None:
        return _encode_prefix(engine, args.downstream_prefix)
    target = args.downstream_prefix_tokens
    if target <= 0:
        return []
    repeated = args.downstream_prefix
    token_ids = _encode_prefix(engine, repeated)
    while len(token_ids) < target:
        repeated += args.downstream_prefix
        token_ids = _encode_prefix(engine, repeated)
    return token_ids[:target]


def _apply_synthetic_tps(capture: dict, upstream_tps: float | None) -> dict:
    if upstream_tps is None:
        return copy.deepcopy(capture)
    adjusted = copy.deepcopy(capture)
    chunks = adjusted["chunks"]
    total_tokens = len(adjusted["output_token_ids"])
    adjusted["t_A_first_ms"] = 1000.0 / upstream_tps
    adjusted["t_A_done_ms"] = 1000.0 * total_tokens / upstream_tps
    for chunk in chunks:
        chunk["arrival_ms"] = 1000.0 * chunk["cumulative_tokens"] / upstream_tps
    if chunks:
        chunks[-1]["arrival_ms"] = adjusted["t_A_done_ms"]
        chunks[-1]["final"] = True
    return adjusted


async def _collect_b_queue(
    queue,
    start_s: float,
    final_event: asyncio.Event | None = None,
) -> tuple[float | None, float, list[int], bool]:
    first_s: float | None = None
    done_s = now_s()
    final_token_ids: list[int] = []
    pre_final_output_seen = False
    while True:
        output = await queue.get()
        done_s = now_s()
        if not isinstance(output, RequestOutput):
            continue
        if output.outputs:
            token_ids = list(output.outputs[0].token_ids)
            if token_ids and first_s is None:
                first_s = done_s
                if final_event is not None and not final_event.is_set():
                    pre_final_output_seen = True
            final_token_ids = token_ids
        if output.finished:
            break
    return (ms(first_s - start_s) if first_s is not None else None), ms(
        done_s - start_s
    ), final_token_ids, pre_final_output_seen


async def _run_baseline(
    engine: AsyncLLM,
    args: argparse.Namespace,
    prefix_token_ids: list[int],
    upstream_token_ids: list[int],
    capture: dict,
    request_id: str,
) -> IasipMetrics:
    start_wall_s = time.time()
    start_s = now_s()
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.b_max_tokens,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    prompt_token_ids = prefix_token_ids + upstream_token_ids
    first_s: float | None = None
    done_s = start_s
    final_token_ids: list[int] = []
    async for output in engine.generate(
        prompt=TokensPrompt(
            prompt_token_ids=prompt_token_ids,
            cache_salt=request_id,
        ),
        sampling_params=params,
        request_id=request_id,
    ):
        done_s = now_s()
        if output.outputs:
            final_token_ids = list(output.outputs[0].token_ids)
            if final_token_ids and first_s is None:
                first_s = done_s

    t_a_first = capture.get("t_A_first_ms")
    t_a_done = capture.get("t_A_done_ms") or 0.0
    b_submit_to_first = ms(first_s - start_s) if first_s is not None else None
    t_b_first = t_a_done + b_submit_to_first if b_submit_to_first is not None else None
    t_b_done = t_a_done + ms(done_s - start_s)
    transition = None
    if t_a_first is not None and t_b_first is not None:
        transition = t_b_first - t_a_first
    target_a_tpot_ms = 1000.0 / args.upstream_tps if args.upstream_tps else None
    return IasipMetrics(
        mode="baseline_replay",
        request_id=request_id,
        chunk_size=capture["chunk_size"],
        concurrency=args.concurrency,
        downstream_prefix_tokens=len(prefix_token_ids),
        upstream_output_tokens=len(upstream_token_ids),
        upstream_tps=args.upstream_tps,
        benchmark_start_time_s=start_wall_s,
        t_A_first_ms=t_a_first,
        t_A_done_ms=t_a_done,
        t_B_session_created_ms=t_a_done,
        t_B_final_received_ms=t_a_done,
        t_B_decode_start_ms=t_b_first,
        t_B_first_ms=t_b_first,
        t_B_done_ms=t_b_done,
        b_prefill_tokens=len(prompt_token_ids),
        chunk_count=len(capture["chunks"]),
        target_a_tpot_ms=target_a_tpot_ms,
        transition_ms=transition,
        e2e_latency_ms=t_b_done - t_a_first if t_a_first is not None else None,
        pre_final_output_seen=False,
        b_prompt_token_ids=prompt_token_ids if args.record_prompt_token_ids else None,
        b_output_token_ids=final_token_ids,
    )


async def _run_live_baseline(
    engine: AsyncLLM,
    args: argparse.Namespace,
    prefix_token_ids: list[int],
    capture: dict,
    request_id: str,
) -> IasipMetrics:
    start_wall_s = time.time()
    start_s = now_s()
    a_trace = await _collect_live_a(
        engine,
        args,
        capture,
        f"{request_id}-agent-a",
        start_s,
    )
    live_capture = {
        **capture,
        "t_A_first_ms": a_trace.first_ms,
        "t_A_done_ms": a_trace.done_ms,
        "output_token_ids": a_trace.token_ids,
    }
    metric = await _run_baseline(
        engine,
        args,
        prefix_token_ids,
        a_trace.token_ids,
        live_capture,
        request_id,
    )
    metric.benchmark_start_time_s = start_wall_s
    metric.mode = "baseline_live"
    metric.a_timeline_source = "live_shared_engine"
    metric.a_tpot_ms = a_trace.tpot_ms
    metric.upstream_tps = None
    metric.upstream_output_tokens = len(a_trace.token_ids)
    return metric


async def _run_iasip(
    engine: AsyncLLM,
    args: argparse.Namespace,
    prefix_token_ids: list[int],
    capture: dict,
    request_id: str,
) -> IasipMetrics:
    start_wall_s = time.time()
    start_s = now_s()
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.b_max_tokens,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    chunks = list(capture["chunks"])
    upstream_prompt_token_ids = [
        token_id for chunk in chunks for token_id in list(chunk["token_ids"])
    ]
    final_received_ms: float | None = None
    session_created_ms = 0.0
    final_event = asyncio.Event()
    if prefix_token_ids:
        queue = await engine.start_stream_prefill(
            request_id=request_id,
            static_prefix_token_ids=prefix_token_ids,
            sampling_params=params,
            cache_salt=request_id,
        )
        chunks_to_append = chunks
    else:
        first_chunk = chunks[0]
        arrival_ms = first_chunk.get("arrival_ms")
        if arrival_ms is not None:
            wait_s = start_s + arrival_ms / 1000.0 - now_s()
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        queue = await engine.start_stream_prefill(
            request_id=request_id,
            static_prefix_token_ids=list(first_chunk["token_ids"]),
            sampling_params=params,
            cache_salt=request_id,
        )
        session_created_ms = ms(now_s() - start_s)
        chunks_to_append = chunks[1:]
        if first_chunk.get("final", False):
            await engine.finish_stream_prefill(request_id)
            final_received_ms = ms(now_s() - start_s)
            final_event.set()

    b_task = asyncio.create_task(_collect_b_queue(queue, start_s, final_event))

    next_chunk_seqno = 1
    for chunk in chunks_to_append:
        arrival_ms = chunk.get("arrival_ms")
        if arrival_ms is not None:
            wait_s = start_s + arrival_ms / 1000.0 - now_s()
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        final = bool(chunk.get("final", False))
        await engine.append_stream_prefill(
            request_id,
            list(chunk["token_ids"]),
            final=final,
            chunk_seqno=next_chunk_seqno,
        )
        next_chunk_seqno += 1
        if final:
            final_received_ms = ms(now_s() - start_s)
            final_event.set()

    if final_received_ms is None:
        await engine.finish_stream_prefill(request_id)
        final_received_ms = ms(now_s() - start_s)
        final_event.set()

    t_b_first, t_b_done, b_output_token_ids, pre_final_output_seen = await b_task
    t_a_first = capture.get("t_A_first_ms")
    t_a_done = capture.get("t_A_done_ms")
    transition = None
    if t_a_first is not None and t_b_first is not None:
        transition = t_b_first - t_a_first

    synthetic_a_overlap_window = None
    exposed_after_a = None
    if t_a_done is not None and t_b_first is not None:
        synthetic_a_overlap_window = max(0.0, min(t_a_done, t_b_first))
        exposed_after_a = max(0.0, t_b_first - t_a_done)
    target_a_tpot_ms = 1000.0 / args.upstream_tps if args.upstream_tps else None

    return IasipMetrics(
        mode="iasip_replay",
        request_id=request_id,
        chunk_size=capture["chunk_size"],
        concurrency=args.concurrency,
        downstream_prefix_tokens=len(prefix_token_ids),
        upstream_output_tokens=sum(
            len(chunk["token_ids"]) for chunk in capture["chunks"]
        ),
        upstream_tps=args.upstream_tps,
        benchmark_start_time_s=start_wall_s,
        t_A_first_ms=t_a_first,
        t_A_done_ms=t_a_done,
        t_B_session_created_ms=session_created_ms,
        t_B_final_received_ms=final_received_ms,
        t_B_decode_start_ms=t_b_first,
        t_B_first_ms=t_b_first,
        t_B_done_ms=t_b_done,
        b_prefill_tokens=len(prefix_token_ids)
        + sum(len(chunk["token_ids"]) for chunk in capture["chunks"]),
        chunk_count=len(capture["chunks"]),
        target_a_tpot_ms=target_a_tpot_ms,
        synthetic_a_overlap_window_ms=synthetic_a_overlap_window,
        exposed_prefill_after_A_done_ms=exposed_after_a,
        transition_ms=transition,
        e2e_latency_ms=t_b_done - t_a_first if t_a_first is not None else None,
        pre_final_output_seen=pre_final_output_seen,
        b_prompt_token_ids=(
            prefix_token_ids + upstream_prompt_token_ids
            if args.record_prompt_token_ids
            else None
        ),
        b_output_token_ids=b_output_token_ids,
    )


async def _run_live_iasip(
    engine: AsyncLLM,
    args: argparse.Namespace,
    prefix_token_ids: list[int],
    capture: dict,
    request_id: str,
) -> IasipMetrics:
    start_wall_s = time.time()
    start_s = now_s()
    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.b_max_tokens,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    final_event = asyncio.Event()
    queue = None
    b_task = None
    session_created_ms: float | None = None
    final_received_ms: float | None = None

    async def start_b(static_tokens: list[int]) -> None:
        nonlocal queue, b_task, session_created_ms
        queue = await engine.start_stream_prefill(
            request_id=request_id,
            static_prefix_token_ids=static_tokens,
            sampling_params=params,
            cache_salt=request_id,
        )
        session_created_ms = ms(now_s() - start_s)
        b_task = asyncio.create_task(_collect_b_queue(queue, start_s, final_event))

    if prefix_token_ids:
        await start_b(prefix_token_ids)

    async def feed_b(token_ids: list[int], final: bool) -> None:
        nonlocal final_received_ms
        if queue is None:
            if not token_ids:
                raise RuntimeError("live Agent A completed without output tokens")
            await start_b(token_ids)
            if final:
                await engine.finish_stream_prefill(request_id)
        else:
            await engine.append_stream_prefill(
                request_id,
                token_ids,
                final=final,
            )
        if final:
            final_received_ms = ms(now_s() - start_s)
            final_event.set()

    a_trace = await _collect_live_a(
        engine,
        args,
        capture,
        f"{request_id}-agent-a",
        start_s,
        feed_b,
    )
    assert b_task is not None
    t_b_first, t_b_done, b_output_token_ids, pre_final_output_seen = await b_task
    transition = (
        t_b_first - a_trace.first_ms
        if t_b_first is not None and a_trace.first_ms is not None
        else None
    )
    exposed_after_a = (
        max(0.0, t_b_first - a_trace.done_ms)
        if t_b_first is not None
        else None
    )
    chunk_count = (
        len(a_trace.token_ids) + int(capture["chunk_size"]) - 1
    ) // int(capture["chunk_size"])
    return IasipMetrics(
        mode="iasip_live",
        request_id=request_id,
        chunk_size=capture["chunk_size"],
        concurrency=args.concurrency,
        downstream_prefix_tokens=len(prefix_token_ids),
        upstream_output_tokens=len(a_trace.token_ids),
        upstream_tps=None,
        a_timeline_source="live_shared_engine",
        benchmark_start_time_s=start_wall_s,
        t_A_first_ms=a_trace.first_ms,
        t_A_done_ms=a_trace.done_ms,
        t_B_session_created_ms=session_created_ms,
        t_B_final_received_ms=final_received_ms,
        t_B_decode_start_ms=t_b_first,
        t_B_first_ms=t_b_first,
        t_B_done_ms=t_b_done,
        b_prefill_tokens=len(prefix_token_ids) + len(a_trace.token_ids),
        chunk_count=chunk_count,
        a_tpot_ms=a_trace.tpot_ms,
        exposed_prefill_after_A_done_ms=exposed_after_a,
        transition_ms=transition,
        e2e_latency_ms=(
            t_b_done - a_trace.first_ms
            if a_trace.first_ms is not None
            else None
        ),
        pre_final_output_seen=pre_final_output_seen,
        b_prompt_token_ids=(
            prefix_token_ids + a_trace.token_ids
            if args.record_prompt_token_ids
            else None
        ),
        b_output_token_ids=b_output_token_ids,
    )


async def _run(args: argparse.Namespace) -> None:
    capture = _apply_synthetic_tps(
        json.loads(Path(args.capture).read_text(encoding="utf-8")),
        args.upstream_tps,
    )
    upstream_token_ids = list(capture["output_token_ids"])
    engine = AsyncLLM.from_engine_args(_engine_args(args))
    try:
        prefix_token_ids = _make_prefix_token_ids(engine, args)
        if args.schedule_json:
            schedule = json.loads(Path(args.schedule_json).read_text(encoding="utf-8"))
        else:
            schedule = [
                {"mode": args.mode, "warmup": True, "repeat": repeat}
                for repeat in range(args.warmup_repeats)
            ]
            schedule.extend(
                {"mode": args.mode, "warmup": False, "repeat": repeat}
                for repeat in range(args.repeats)
            )
        for plan_index, item in enumerate(schedule):
            mode = str(item["mode"])
            if mode not in {"baseline", "iasip"}:
                raise ValueError(f"unsupported replay mode in schedule: {mode}")
            warmup = bool(item.get("warmup", False))
            repeat = int(item["repeat"])
            request_base = (
                f"{args.request_id}-{mode}-"
                f"{'warmup' if warmup else 'run'}{repeat}-"
                f"p{plan_index}-{args.attempt_id}"
            )
            if mode == "baseline":
                if args.live_agent_a:
                    metrics = await asyncio.gather(
                        *(
                            _run_live_baseline(
                                engine,
                                args,
                                prefix_token_ids,
                                capture,
                                f"{request_base}-i{idx}",
                            )
                            for idx in range(args.concurrency)
                        )
                    )
                else:
                    metrics = await asyncio.gather(
                        *(
                            _run_baseline(
                                engine,
                                args,
                                prefix_token_ids,
                                upstream_token_ids,
                                capture,
                                f"{request_base}-i{idx}",
                            )
                            for idx in range(args.concurrency)
                        )
                    )
            else:
                iasip_runner = _run_live_iasip if args.live_agent_a else _run_iasip
                metrics = await asyncio.gather(
                    *(
                        iasip_runner(
                            engine,
                            args,
                            prefix_token_ids,
                            capture,
                            f"{request_base}-i{idx}",
                        )
                        for idx in range(args.concurrency)
                    )
                )
            for idx, metric in enumerate(metrics):
                metric.experiment_fingerprint = args.experiment_fingerprint
                metric.repeat = repeat
                metric.warmup = warmup
                metric.sample_kind = "warmup" if warmup else "formal"
                config_id = (
                    args.baseline_config_id
                    if mode == "baseline"
                    else args.iasip_config_id
                ) or args.config_id
                if config_id:
                    run_label = f"warmup{repeat}" if warmup else f"run{repeat}"
                    metric.config_id = f"{config_id}_{run_label}_i{idx}"
            mode_output = (
                args.baseline_output if mode == "baseline" else args.iasip_output
            )
            mode_warmup_output = (
                args.baseline_warmup_output
                if mode == "baseline"
                else args.iasip_warmup_output
            )
            output_path = Path(
                mode_warmup_output
                if warmup and mode_warmup_output
                else (
                    args.warmup_output
                    if warmup and args.warmup_output
                    else (
                        str(Path(mode_output or args.output).with_name("warmup.jsonl"))
                        if warmup
                        else mode_output or args.output
                    )
                )
            )
            append_jsonl(output_path, metrics)
    finally:
        engine.shutdown()

    print("replay schedule completed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay captured Agent A trace")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-log-stats", action="store_true")
    parser.add_argument("--enable-log-requests", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--mode", choices=("baseline", "iasip"), default="baseline")
    parser.add_argument("--schedule-json", default=None)
    parser.add_argument("--attempt-id", default="single")
    parser.add_argument("--experiment-fingerprint", default=None)
    parser.add_argument("--live-agent-a", action="store_true")
    parser.add_argument("--capture", required=True)
    parser.add_argument("--downstream-prefix", default=DEFAULT_AGENT_B_PREFIX)
    parser.add_argument("--downstream-prefix-tokens", type=int, default=None)
    parser.add_argument("--upstream-tps", type=float, default=None)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--warmup-repeats", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--record-prompt-token-ids", action="store_true")
    parser.add_argument("--request-id", default="flashagents-replay-b")
    parser.add_argument("--config-id", default=None)
    parser.add_argument("--baseline-config-id", default=None)
    parser.add_argument("--iasip-config-id", default=None)
    parser.add_argument("--b-max-tokens", type=int, default=128)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup-output", default=None)
    parser.add_argument("--baseline-output", default=None)
    parser.add_argument("--iasip-output", default=None)
    parser.add_argument("--baseline-warmup-output", default=None)
    parser.add_argument("--iasip-warmup-output", default=None)
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
