# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abort an IASIP stream-prefill request and rely on runtime trace for checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.flashagents.two_agent_baseline import DEFAULT_AGENT_B_PREFIX
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM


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
    )


def _make_prefix_token_ids(engine: AsyncLLM, target: int) -> list[int]:
    tokenizer = engine.get_tokenizer()
    repeated = DEFAULT_AGENT_B_PREFIX
    token_ids = tokenizer.encode(repeated, add_special_tokens=False)
    while len(token_ids) < target:
        repeated += DEFAULT_AGENT_B_PREFIX
        token_ids = tokenizer.encode(repeated, add_special_tokens=False)
    return token_ids[:target]


def _trace_has_event(path: Path, event: str, request_id: str) -> bool:
    if not path.exists():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        traced_request_id = str(row.get("request_id", ""))
        if row.get("event") == event and traced_request_id == request_id:
            return True
    return False


async def _wait_for_trace(
    path: Path, event: str, request_id: str, timeout_s: float
) -> None:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if _trace_has_event(path, event, request_id):
            return
        await asyncio.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {event} in {path}")


async def _run(args: argparse.Namespace) -> None:
    trace_path = Path(args.trace)
    os.environ["VLLM_FLASHAGENTS_TRACE_PATH"] = str(trace_path)
    if trace_path.exists():
        trace_path.unlink()

    engine = AsyncLLM.from_engine_args(_engine_args(args))
    try:
        prefix = _make_prefix_token_ids(engine, args.prefix_tokens)
        params = SamplingParams(
            temperature=0.0,
            max_tokens=args.b_max_tokens,
            seed=args.seed,
            output_kind=RequestOutputKind.CUMULATIVE,
        )
        await engine.start_stream_prefill(
            request_id=args.request_id,
            static_prefix_token_ids=prefix,
            sampling_params=params,
        )
        internal_request_id = engine._stream_prefill_request_ids.get(  # type: ignore[attr-defined]
            args.request_id, args.request_id
        )
        await _wait_for_trace(
            trace_path,
            "flashagents_waiting_input_enter",
            internal_request_id,
            args.timeout_s,
        )
        await engine.abort(internal_request_id, internal=True)
        await _wait_for_trace(
            trace_path,
            "flashagents_request_free",
            internal_request_id,
            args.timeout_s,
        )
    finally:
        engine.shutdown()

    print(f"abort trace: {trace_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Abort an IASIP stream-prefill request"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-log-stats", action="store_true")
    parser.add_argument("--prefix-tokens", type=int, default=256)
    parser.add_argument("--b-max-tokens", type=int, default=8)
    parser.add_argument("--request-id", default="flashagents-abort-b")
    parser.add_argument("--trace", required=True)
    parser.add_argument("--timeout-s", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
