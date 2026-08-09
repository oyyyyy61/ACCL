"""Paired continuation-cache benefit calibration for a single vLLM engine."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


CONFIG_SCHEMA = "ml_ttl_e1d_benefit_calibration_config_v1"
RESULT_SCHEMA = "ml_ttl_e1d_benefit_calibration_result_v1"


def load_config(path: Path) -> dict[str, Any]:
    """Load and fail-closed validate an E1d calibration config."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1d config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "model",
        "engine",
        "measurement",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1d config keys: {missing}")
    if config["mode"] not in {"smoke", "development", "frozen_main"}:
        raise ValueError("mode must be smoke, development, or frozen_main")

    token_sizes = [int(value) for value in config["measurement"]["prefix_tokens"]]
    if not token_sizes or token_sizes != sorted(set(token_sizes)):
        raise ValueError("prefix_tokens must be nonempty, unique, and sorted")
    if token_sizes[0] < int(config["engine"]["block_size"]):
        raise ValueError("prefix_tokens must contain at least one full KV block")
    if token_sizes[-1] >= int(config["engine"]["max_model_len"]):
        raise ValueError("prefix_tokens must be smaller than max_model_len")
    if int(config["measurement"]["repeats"]) < 2:
        raise ValueError("at least two repeats are required for order rotation")
    if int(config["measurement"]["parent_output_tokens"]) < 1:
        raise ValueError("parent_output_tokens must be positive")
    if int(config["measurement"]["continuation_output_tokens"]) != 1:
        raise ValueError("continuation_output_tokens must equal one for TTFT isolation")
    if not 0.0 < float(config["engine"]["gpu_memory_utilization"]) < 1.0:
        raise ValueError("gpu_memory_utilization must lie between zero and one")
    return config


def kv_geometry(model_config: dict[str, Any], *, block_size: int) -> dict[str, Any]:
    """Compute theoretical BF16 KV capacity from the model architecture."""
    layers = int(model_config["num_hidden_layers"])
    kv_heads = int(model_config["num_key_value_heads"])
    head_dim = int(model_config["head_dim"])
    dtype = str(model_config.get("torch_dtype", "bfloat16"))
    dtype_bytes = {
        "bfloat16": 2,
        "float16": 2,
        "float32": 4,
    }.get(dtype)
    if dtype_bytes is None:
        raise ValueError(f"unsupported model torch_dtype: {dtype}")
    bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
    return {
        "layers": layers,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "dtype": dtype,
        "dtype_bytes": dtype_bytes,
        "block_size_tokens": int(block_size),
        "bytes_per_token": bytes_per_token,
        "bytes_per_block": bytes_per_token * int(block_size),
        "mib_per_1k_tokens": round(bytes_per_token * 1000 / (1024**2), 6),
    }


def order_for_repeat(repeat_index: int) -> tuple[str, str]:
    """ABBA rotation across adjacent repeat pairs."""
    return ("cold", "hit") if repeat_index % 4 in {0, 3} else ("hit", "cold")


def summarize_samples(
    samples: Iterable[dict[str, Any]],
    geometry: dict[str, Any],
    *,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 20260729,
) -> dict[str, Any]:
    """Aggregate paired cold-hit measurements by configured prefix length."""
    rows = list(samples)
    token_sizes = sorted({int(row["target_prefix_tokens"]) for row in rows})
    summaries = []
    all_deltas = []
    for target in token_sizes:
        group = [row for row in rows if int(row["target_prefix_tokens"]) == target]
        by_pair: dict[int, dict[str, dict[str, Any]]] = {}
        for row in group:
            by_pair.setdefault(int(row["repeat_index"]), {})[str(row["condition"])] = row
        paired = []
        for repeat_index, conditions in sorted(by_pair.items()):
            if set(conditions) != {"cold", "hit"}:
                raise ValueError(f"incomplete pair for prefix={target}, repeat={repeat_index}")
            cold = conditions["cold"]
            hit = conditions["hit"]
            paired.append(
                {
                    "repeat_index": repeat_index,
                    "order": cold["pair_order"],
                    "ttft_saved_ms": float(cold["ttft_ms"]) - float(hit["ttft_ms"]),
                    "wall_saved_ms": float(cold["wall_ms"]) - float(hit["wall_ms"]),
                    "cached_tokens_delta": int(hit["cached_tokens"])
                    - int(cold["cached_tokens"]),
                }
            )
        ttft_saved = [row["ttft_saved_ms"] for row in paired]
        wall_saved = [row["wall_saved_ms"] for row in paired]
        hit_cached = [
            int(row["cached_tokens"]) for row in group if row["condition"] == "hit"
        ]
        cold_cached = [
            int(row["cached_tokens"]) for row in group if row["condition"] == "cold"
        ]
        prefix_bytes = target * int(geometry["bytes_per_token"])
        median_ttft = statistics.median(ttft_saved)
        ci_low, ci_high = _paired_bootstrap_median_ci(
            ttft_saved,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + target,
        )
        all_deltas.extend(ttft_saved)
        summaries.append(
            {
                "target_prefix_tokens": target,
                "pairs": len(paired),
                "cold_ttft_ms_median": round(
                    statistics.median(float(row["ttft_ms"]) for row in group if row["condition"] == "cold"),
                    6,
                ),
                "hit_ttft_ms_median": round(
                    statistics.median(float(row["ttft_ms"]) for row in group if row["condition"] == "hit"),
                    6,
                ),
                "ttft_saved_ms_median": round(median_ttft, 6),
                "ttft_saved_ms_ci95": [round(ci_low, 6), round(ci_high, 6)],
                "ttft_saved_ms_samples": [round(value, 6) for value in ttft_saved],
                "wall_saved_ms_median": round(statistics.median(wall_saved), 6),
                "hit_cached_tokens_median": statistics.median(hit_cached),
                "cold_cached_tokens_max": max(cold_cached),
                "theoretical_prefix_bytes": prefix_bytes,
                "ttft_saved_ms_per_gib_median": round(
                    median_ttft / (prefix_bytes / (1024**3)), 6
                ),
                "positive_pair_fraction": round(
                    sum(value > 0 for value in ttft_saved) / len(ttft_saved), 6
                ),
            }
        )
    return {
        "prefixes": summaries,
        "overall": {
            "pairs": len(all_deltas),
            "positive_pair_fraction": round(
                sum(value > 0 for value in all_deltas) / max(1, len(all_deltas)), 6
            ),
            "ttft_saved_ms_median": round(statistics.median(all_deltas), 6),
        },
    }


def evaluate_smoke_gates(summary: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Evaluate mechanism checks without making a performance claim."""
    gates = config["gates"]
    prefixes = summary["prefixes"]
    min_hit_fraction = float(gates.get("min_hit_fraction_of_prefix", 0.0))
    checks = {
        "cold_cache_reset": all(
            item["cold_cached_tokens_max"] <= int(gates["max_cold_cached_tokens"])
            for item in prefixes
        ),
        "hit_observed": all(
            item["hit_cached_tokens_median"]
            >= max(
                int(gates.get("min_hit_cached_tokens", 0)),
                min_hit_fraction * item["target_prefix_tokens"],
            )
            for item in prefixes
        ),
        "positive_ttft_direction": (
            summary["overall"]["positive_pair_fraction"]
            >= float(gates["min_positive_pair_fraction"])
        ),
    }
    if "min_monotonic_steps_fraction" in gates:
        steps = [
            right["ttft_saved_ms_median"] > left["ttft_saved_ms_median"]
            for left, right in zip(prefixes, prefixes[1:])
        ]
        monotonic_fraction = sum(steps) / max(1, len(steps))
        checks["benefit_curve_direction"] = monotonic_fraction >= float(
            gates["min_monotonic_steps_fraction"]
        )
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "scope": "mechanism_smoke_only",
    }


def _paired_bootstrap_median_ci(
    values: list[float], *, resamples: int, seed: int
) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap values cannot be empty")
    if resamples < 1:
        raise ValueError("bootstrap_resamples must be positive")
    rng = random.Random(seed)
    medians = sorted(
        statistics.median(rng.choice(values) for _ in values)
        for _ in range(resamples)
    )
    return _percentile(medians, 0.025), _percentile(medians, 0.975)


def _percentile(values: list[float], quantile: float) -> float:
    index = (len(values) - 1) * quantile
    lower = int(index)
    upper = min(len(values) - 1, lower + 1)
    weight = index - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


async def _final_timed_output(generator: Any) -> tuple[Any, float, float]:
    started = time.perf_counter()
    first = None
    final = None
    async for output in generator:
        if first is None:
            first = time.perf_counter()
        final = output
    finished = time.perf_counter()
    if first is None or final is None:
        raise RuntimeError("vLLM request produced no output")
    return final, (first - started) * 1000.0, (finished - started) * 1000.0


def _make_exact_tokens(tokenizer: Any, target: int, marker: str) -> list[int]:
    marker_ids = tokenizer.encode(marker, add_special_tokens=False)
    filler_ids = tokenizer.encode(
        " Repository context function class search result tool observation.",
        add_special_tokens=False,
    )
    if not filler_ids:
        raise RuntimeError("tokenizer returned no filler tokens")
    token_ids = list(marker_ids)
    while len(token_ids) < target:
        token_ids.extend(filler_ids)
    return token_ids[:target]


async def _generate(
    engine: Any,
    sampling: Any,
    token_ids: list[int],
    request_id: str,
) -> tuple[Any, float, float]:
    return await _final_timed_output(
        engine.generate(
            {"prompt_token_ids": token_ids}, sampling, request_id=request_id
        )
    )


async def collect_gpu_samples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load one engine and collect paired cold/hit continuation requests."""
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the selected Python environment")
    model = config["model"]
    engine_config = config["engine"]
    measure = config["measurement"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["tokenizer_path"], trust_remote_code=True
    )
    kwargs: dict[str, Any] = {
        "model": model["path"],
        "tokenizer": model["tokenizer_path"],
        "trust_remote_code": True,
        "dtype": engine_config["dtype"],
        "max_model_len": int(engine_config["max_model_len"]),
        "max_num_seqs": int(engine_config["max_num_seqs"]),
        "max_num_batched_tokens": int(engine_config["max_num_batched_tokens"]),
        "gpu_memory_utilization": float(engine_config["gpu_memory_utilization"]),
        "enforce_eager": bool(engine_config["enforce_eager"]),
        "enable_prefix_caching": True,
        "disable_hybrid_kv_cache_manager": True,
        "disable_log_stats": True,
        "enable_log_requests": False,
        "generation_config": "vllm",
        "seed": int(measure["seed"]),
    }
    if engine_config.get("num_gpu_blocks_override") is not None:
        kwargs["num_gpu_blocks_override"] = int(
            engine_config["num_gpu_blocks_override"]
        )
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
    parent_sampling = SamplingParams(
        max_tokens=int(measure["parent_output_tokens"]),
        temperature=0.0,
        seed=int(measure["seed"]),
    )
    continuation_sampling = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        seed=int(measure["seed"]),
    )
    samples: list[dict[str, Any]] = []
    request_counter = 0

    async def next_request(
        token_ids: list[int], sampling: Any, label: str
    ) -> tuple[Any, float, float]:
        nonlocal request_counter
        request_counter += 1
        return await _generate(
            engine,
            sampling,
            token_ids,
            f"e1d-{label}-{request_counter:04d}",
        )

    try:
        # One unmeasured request removes model/kernel first-use cost.
        warmup_ids = _make_exact_tokens(tokenizer, 64, "E1d engine warmup.")
        await engine.reset_prefix_cache()
        await next_request(warmup_ids, continuation_sampling, "warmup")
        await engine.reset_prefix_cache()

        tool_ids = _make_exact_tokens(
            tokenizer,
            int(measure["tool_result_tokens"]),
            " Tool result: local operation completed.",
        )
        for target in (int(value) for value in measure["prefix_tokens"]):
            parent_ids = _make_exact_tokens(
                tokenizer, target, f"E1d continuation prefix length {target}."
            )
            await engine.reset_prefix_cache()
            prepared, _, _ = await next_request(
                parent_ids, parent_sampling, f"prepare-{target}"
            )
            generated_ids = list(prepared.outputs[0].token_ids)
            continuation_ids = parent_ids + generated_ids + tool_ids
            await engine.reset_prefix_cache()

            for repeat_index in range(int(measure["repeats"])):
                pair_order = "_then_".join(order_for_repeat(repeat_index))
                for condition in order_for_repeat(repeat_index):
                    await engine.reset_prefix_cache()
                    parent_output = None
                    if condition == "hit":
                        parent_output, _, _ = await next_request(
                            parent_ids,
                            parent_sampling,
                            f"parent-{target}-{repeat_index}",
                        )
                        if list(parent_output.outputs[0].token_ids) != generated_ids:
                            raise RuntimeError("deterministic parent generation changed")
                    output, ttft_ms, wall_ms = await next_request(
                        continuation_ids,
                        continuation_sampling,
                        f"continuation-{condition}-{target}-{repeat_index}",
                    )
                    samples.append(
                        {
                            "target_prefix_tokens": target,
                            "continuation_prompt_tokens": len(continuation_ids),
                            "repeat_index": repeat_index,
                            "pair_order": pair_order,
                            "condition": condition,
                            "ttft_ms": round(ttft_ms, 6),
                            "wall_ms": round(wall_ms, 6),
                            "cached_tokens": int(output.num_cached_tokens or 0),
                            "computed_tokens": max(
                                0,
                                len(continuation_ids)
                                - int(output.num_cached_tokens or 0),
                            ),
                        }
                    )
        await engine.reset_prefix_cache()
    finally:
        engine.shutdown()
        del engine
        gc.collect()

    properties = torch.cuda.get_device_properties(0)
    environment = {
        "python_version": platform.python_version(),
        "vllm_version": vllm.__version__,
        "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
    }
    return samples, environment


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    """Validate local inputs and compute architecture-level KV geometry."""
    model_path = Path(config["model"]["path"])
    tokenizer_path = Path(config["model"]["tokenizer_path"])
    model_config_path = model_path / "config.json"
    checks = {
        "model_path_exists": model_path.is_dir(),
        "tokenizer_path_exists": tokenizer_path.is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not (
            project_root / "results" / "e1d" / str(config["run_id"])
        ).exists(),
    }
    geometry = None
    if model_config_path.is_file():
        geometry = kv_geometry(
            json.loads(model_config_path.read_text(encoding="utf-8")),
            block_size=int(config["engine"]["block_size"]),
        )
    return {"passed": all(checks.values()), "checks": checks, "kv_geometry": geometry}


def execute(config_path: Path, output_root: Path, command: str) -> tuple[Path, dict[str, Any]]:
    """Execute E1d once and write an immutable, hashed result bundle."""
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    model_config = json.loads(
        (Path(config["model"]["path"]) / "config.json").read_text(encoding="utf-8")
    )
    geometry = kv_geometry(model_config, block_size=int(config["engine"]["block_size"]))
    started = datetime.now(UTC)
    samples, environment = asyncio.run(collect_gpu_samples(config))
    summary = summarize_samples(
        samples,
        geometry,
        bootstrap_resamples=int(config["measurement"].get("bootstrap_resamples", 2000)),
        bootstrap_seed=int(config["measurement"].get("bootstrap_seed", 20260729)),
    )
    decision = evaluate_smoke_gates(summary, config)
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": config["mode"],
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "kv_geometry": geometry,
        "summary": summary,
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "samples.jsonl").open("w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    manifest = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.parent.name != "hashes":
            manifest[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def environment_probe() -> dict[str, Any]:
    """Report interpreter identity without importing the GPU runtime."""
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "hostname": platform.node(),
        "nvidia_smi": _command_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
        ),
    }


def _command_output(command: list[str]) -> str | None:
    try:
        return subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
