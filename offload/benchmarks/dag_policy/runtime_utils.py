"""Runtime loading, warmup, profiling, and shutdown helpers."""

from __future__ import annotations

import argparse
import gc
import math
import statistics
import time
from typing import TYPE_CHECKING, Any

from offload.benchmarks.dag_policy.request_utils import trim_prompt_to_token_budget

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams


def load_vllm_runtime(
    *,
    source: str | None = None,
    api_profile: str = "current",
):
    """Import vLLM only for benchmark paths that instantiate an engine."""

    from offload.integrations.vllm_compat import (
        patch_torch_library_infer_schema,
        prefer_built_vllm_source,
        validate_vllm_api_profile,
    )

    prefer_built_vllm_source(source)
    patch_torch_library_infer_schema()
    try:
        import vllm
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM runtime import failed. Check that the active environment has "
            "compatible vLLM and torch versions."
        ) from exc
    validate_vllm_api_profile(api_profile, str(vllm.__version__))
    return LLM, SamplingParams


def run_warmup(
    llm: LLM,
    sampling: SamplingParams,
    warmup_runs: int,
) -> None:
    from offload.integrations.vllm_compat import reset_prefix_cache

    for index in range(max(0, warmup_runs)):
        reset_prefix_cache(llm)
        llm.generate(
            [f"Warmup request {index}: initialize kernels and runtime state."],
            sampling,
            use_tqdm=False,
        )
    reset_prefix_cache(llm)


def profile_recompute_ms_per_block(
    *,
    llm: LLM,
    tokenizer: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from offload.integrations.vllm_compat import reset_prefix_cache

    target_tokens = max(args.block_size, int(args.profile_recompute_tokens))
    prompt = " ".join(f"profile_token_{index}" for index in range(target_tokens))
    prompt = trim_prompt_to_token_budget(
        prompt,
        tokenizer,
        max_prompt_tokens=max(1, args.max_model_len - 1),
    )
    prompt_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
    prompt_blocks = max(1, math.ceil(prompt_tokens / args.block_size))
    sampling = load_vllm_runtime(
        source=getattr(args, "vllm_source", None),
        api_profile=getattr(args, "vllm_api_profile", "current"),
    )[1](max_tokens=1, temperature=0.0, seed=0)
    latencies: list[float] = []
    for _ in range(max(1, int(args.profile_recompute_runs))):
        reset_prefix_cache(llm)
        started = time.perf_counter()
        llm.generate([prompt], sampling, use_tqdm=False)
        latencies.append((time.perf_counter() - started) * 1000)
    reset_prefix_cache(llm)
    mean_latency_ms = statistics.mean(latencies)
    return {
        "enabled": True,
        "prompt_tokens": prompt_tokens,
        "prompt_blocks": prompt_blocks,
        "runs": len(latencies),
        "mean_latency_ms": round(mean_latency_ms, 3),
        "ms_per_block": round(mean_latency_ms / prompt_blocks, 6),
    }


def shutdown_llm(llm: LLM) -> None:
    shutdown = getattr(llm, "shutdown", None)
    if callable(shutdown):
        shutdown()
    else:
        engine = getattr(llm, "llm_engine", None)
        engine_shutdown = getattr(engine, "shutdown", None)
        if callable(engine_shutdown):
            engine_shutdown()
        else:
            core_client = getattr(engine, "engine_core", None)
            core_shutdown = getattr(core_client, "shutdown", None)
            if callable(core_shutdown):
                core_shutdown()
    del llm
    gc.collect()
    time.sleep(3.0)
