# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture Agent A streaming token chunks for deterministic replay."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from benchmarks.flashagents.metrics import ChunkRecord, ms, now_s
from benchmarks.flashagents.two_agent_baseline import DEFAULT_AGENT_A_PROMPT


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


async def _run(args: argparse.Namespace) -> None:
    engine = AsyncLLM.from_engine_args(_engine_args(args))
    start = now_s()
    first_s: float | None = None
    done_s = start
    chunks: list[ChunkRecord] = []
    final_token_ids: list[int] = []
    final_text = ""
    next_chunk = args.chunk_size

    params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    try:
        async for output in engine.generate(
            prompt=args.prompt,
            sampling_params=params,
            request_id=args.request_id,
        ):
            done_s = now_s()
            if not output.outputs:
                continue
            completion = output.outputs[0]
            token_ids = list(completion.token_ids)
            if token_ids and first_s is None:
                first_s = done_s
            while args.chunk_size > 0 and len(token_ids) >= next_chunk:
                token_slice = token_ids[next_chunk - args.chunk_size : next_chunk]
                chunks.append(
                    ChunkRecord(
                        chunk_index=len(chunks),
                        token_ids=token_slice,
                        cumulative_tokens=next_chunk,
                        arrival_ms=ms(done_s - start),
                    )
                )
                next_chunk += args.chunk_size
            final_token_ids = token_ids
            final_text = completion.text
    finally:
        engine.shutdown()

    captured = sum(len(chunk.token_ids) for chunk in chunks)
    if captured < len(final_token_ids):
        chunks.append(
            ChunkRecord(
                chunk_index=len(chunks),
                token_ids=final_token_ids[captured:],
                cumulative_tokens=len(final_token_ids),
                arrival_ms=ms(done_s - start),
                final=True,
            )
        )
    elif chunks:
        chunks[-1].final = True

    payload = {
        "request_id": args.request_id,
        "chunk_size": args.chunk_size,
        "t_A_first_ms": ms(first_s - start) if first_s is not None else None,
        "t_A_done_ms": ms(done_s - start),
        "prompt": args.prompt,
        "prompt_tokens": None,
        "output_text": final_text,
        "output_token_ids": final_token_ids,
        "chunks": [chunk.__dict__ for chunk in chunks],
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture Agent A chunk trace")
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
    parser.add_argument("--request-id", default="flashagents-capture-a")
    parser.add_argument("--prompt", default=DEFAULT_AGENT_A_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    main()
