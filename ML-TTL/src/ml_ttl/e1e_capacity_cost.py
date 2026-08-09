"""Measure the opportunity cost of continuation-cache residency at an LRU boundary."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry


CONFIG_SCHEMA = "ml_ttl_e1e_capacity_cost_config_v1"
RESULT_SCHEMA = "ml_ttl_e1e_capacity_cost_result_v1"
POLICIES = ("protect_target", "protect_victim")
PROBES = ("target", "victim")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1e config schema")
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
        raise ValueError(f"missing E1e config keys: {missing}")
    if config["mode"] not in {"smoke", "development", "frozen_main"}:
        raise ValueError("mode must be smoke, development, or frozen_main")
    engine = config["engine"]
    measure = config["measurement"]
    block_size = int(engine["block_size"])
    object_tokens = int(measure["object_tokens"])
    if object_tokens <= 0 or object_tokens % block_size:
        raise ValueError("object_tokens must be a positive multiple of block_size")
    if int(engine["num_gpu_blocks_override"]) <= 0:
        raise ValueError("num_gpu_blocks_override must be positive")
    levels = measure["pressure_levels"]
    if [item["id"] for item in levels] != ["low", "boundary", "overload"]:
        raise ValueError("pressure levels must be low, boundary, and overload")
    counts = [int(item["prefix_count"]) for item in levels]
    if counts != sorted(set(counts)) or counts[0] < 0:
        raise ValueError("pressure prefix counts must be unique and increasing")
    if int(measure["repeats"]) < 2:
        raise ValueError("at least two repeats are required for order rotation")
    if int(measure["probe_suffix_tokens"]) < block_size:
        raise ValueError("probe_suffix_tokens must contain at least one block")
    if object_tokens + int(measure["probe_suffix_tokens"]) >= int(
        engine["max_model_len"]
    ):
        raise ValueError("probe prompt must be smaller than max_model_len")
    return config


def policy_order_for_repeat(repeat_index: int) -> tuple[str, str]:
    return POLICIES if repeat_index % 4 in {0, 3} else tuple(reversed(POLICIES))


def summarize_samples(samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(samples)
    levels = []
    for level_id in ("low", "boundary", "overload"):
        group = [row for row in rows if row["pressure_level"] == level_id]
        if not group:
            raise ValueError(f"missing pressure level: {level_id}")
        effects: dict[str, list[float]] = {"target": [], "victim": []}
        cached: dict[str, dict[str, list[int]]] = {
            probe: {policy: [] for policy in POLICIES} for probe in PROBES
        }
        ttft: dict[str, dict[str, list[float]]] = {
            probe: {policy: [] for policy in POLICIES} for probe in PROBES
        }
        repeats = sorted({int(row["repeat_index"]) for row in group})
        for probe in PROBES:
            for repeat in repeats:
                pair = {
                    row["policy"]: row
                    for row in group
                    if row["probe"] == probe and int(row["repeat_index"]) == repeat
                }
                if set(pair) != set(POLICIES):
                    raise ValueError(
                        f"incomplete policy pair: {level_id}/{probe}/{repeat}"
                    )
                if probe == "target":
                    delta = (
                        float(pair["protect_victim"]["ttft_ms"])
                        - float(pair["protect_target"]["ttft_ms"])
                    )
                else:
                    delta = (
                        float(pair["protect_target"]["ttft_ms"])
                        - float(pair["protect_victim"]["ttft_ms"])
                    )
                effects[probe].append(delta)
            for policy in POLICIES:
                selected = [
                    row
                    for row in group
                    if row["probe"] == probe and row["policy"] == policy
                ]
                cached[probe][policy] = [int(row["cached_tokens"]) for row in selected]
                ttft[probe][policy] = [float(row["ttft_ms"]) for row in selected]
        target_saved = statistics.median(effects["target"])
        victim_cost = statistics.median(effects["victim"])
        levels.append(
            {
                "pressure_level": level_id,
                "pressure_prefix_count": int(group[0]["pressure_prefix_count"]),
                "pairs_per_probe": len(repeats),
                "target_saved_ms_median": round(target_saved, 6),
                "target_saved_ms_samples": [
                    round(value, 6) for value in effects["target"]
                ],
                "victim_cost_ms_median": round(victim_cost, 6),
                "victim_cost_ms_samples": [
                    round(value, 6) for value in effects["victim"]
                ],
                "net_value_ms_median": round(target_saved - victim_cost, 6),
                "target_cached_tokens": {
                    policy: statistics.median(cached["target"][policy])
                    for policy in POLICIES
                },
                "victim_cached_tokens": {
                    policy: statistics.median(cached["victim"][policy])
                    for policy in POLICIES
                },
                "target_ttft_ms": {
                    policy: round(statistics.median(ttft["target"][policy]), 6)
                    for policy in POLICIES
                },
                "victim_ttft_ms": {
                    policy: round(statistics.median(ttft["victim"][policy]), 6)
                    for policy in POLICIES
                },
            }
        )
    return {"levels": levels, "trials": len(rows)}


def evaluate_gates(
    summary: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    gates = config["gates"]
    object_tokens = int(config["measurement"]["object_tokens"])
    min_hit = object_tokens * float(gates["min_hit_fraction"])
    max_miss = int(gates["max_miss_cached_tokens"])
    levels = {item["pressure_level"]: item for item in summary["levels"]}
    low = levels["low"]
    boundary = levels["boundary"]
    overload = levels["overload"]
    checks = {
        "low_pressure_preserves_both": all(
            value >= min_hit
            for probe_key in ("target_cached_tokens", "victim_cached_tokens")
            for value in low[probe_key].values()
        ),
        "boundary_selects_target": (
            boundary["target_cached_tokens"]["protect_target"] >= min_hit
            and boundary["target_cached_tokens"]["protect_victim"] <= max_miss
        ),
        "boundary_selects_victim": (
            boundary["victim_cached_tokens"]["protect_victim"] >= min_hit
            and boundary["victim_cached_tokens"]["protect_target"] <= max_miss
        ),
        "boundary_target_benefit_positive": (
            boundary["target_saved_ms_median"]
            >= float(gates["min_boundary_effect_ms"])
        ),
        "boundary_victim_cost_positive": (
            boundary["victim_cost_ms_median"]
            >= float(gates["min_boundary_effect_ms"])
        ),
        "overload_evicts_both": all(
            value <= max_miss
            for probe_key in ("target_cached_tokens", "victim_cached_tokens")
            for value in overload[probe_key].values()
        ),
        "symmetric_tradeoff": (
            abs(boundary["net_value_ms_median"])
            <= float(gates["max_symmetric_net_abs_ms"])
        ),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "scope": f"{config['mode']}_lru_capacity_mechanism_only",
    }


async def _timed_generate(
    engine: Any, sampling: Any, token_ids: list[int], request_id: str
) -> tuple[Any, float, float]:
    started = time.perf_counter()
    first = None
    final = None
    async for output in engine.generate(
        {"prompt_token_ids": token_ids}, sampling, request_id=request_id
    ):
        if first is None:
            first = time.perf_counter()
        final = output
    finished = time.perf_counter()
    if first is None or final is None:
        raise RuntimeError("vLLM request produced no output")
    return final, (first - started) * 1000.0, (finished - started) * 1000.0


def _make_exact_tokens(tokenizer: Any, target: int, marker: str) -> list[int]:
    ids = tokenizer.encode(marker, add_special_tokens=False)
    filler = tokenizer.encode(
        " Repository context function class search result tool observation.",
        add_special_tokens=False,
    )
    if not filler:
        raise RuntimeError("tokenizer returned no filler tokens")
    while len(ids) < target:
        ids.extend(filler)
    return ids[:target]


async def collect_gpu_samples(
    config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model["path"],
            tokenizer=model["tokenizer_path"],
            trust_remote_code=True,
            dtype=engine_config["dtype"],
            max_model_len=int(engine_config["max_model_len"]),
            max_num_seqs=1,
            max_num_batched_tokens=int(engine_config["max_num_batched_tokens"]),
            gpu_memory_utilization=float(engine_config["gpu_memory_utilization"]),
            num_gpu_blocks_override=int(engine_config["num_gpu_blocks_override"]),
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_hybrid_kv_cache_manager=True,
            disable_log_stats=True,
            enable_log_requests=False,
            generation_config="vllm",
            seed=int(measure["seed"]),
        )
    )
    sampling = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measure["seed"]))
    object_tokens = int(measure["object_tokens"])
    target = _make_exact_tokens(tokenizer, object_tokens, "E1e target cache object.")
    victim = _make_exact_tokens(tokenizer, object_tokens, "E1e victim cache object.")
    suffix = _make_exact_tokens(
        tokenizer,
        int(measure["probe_suffix_tokens"]),
        " Tool result continuation probe.",
    )
    probes = {"target": target + suffix, "victim": victim + suffix}
    pressure_prompts = [
        _make_exact_tokens(tokenizer, object_tokens, f"E1e pressure object {index}.")
        for index in range(
            max(int(item["prefix_count"]) for item in measure["pressure_levels"])
        )
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str) -> tuple[Any, float, float]:
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1e-{label}-{counter:05d}"
        )

    try:
        await engine.reset_prefix_cache()
        await generate(_make_exact_tokens(tokenizer, 64, "E1e warmup."), "warmup")
        await engine.reset_prefix_cache()
        for level in measure["pressure_levels"]:
            level_id = str(level["id"])
            pressure_count = int(level["prefix_count"])
            for probe in PROBES:
                for repeat in range(int(measure["repeats"])):
                    order = policy_order_for_repeat(repeat)
                    for policy in order:
                        await engine.reset_prefix_cache()
                        await generate(target, f"load-target-{level_id}")
                        await generate(victim, f"load-victim-{level_id}")
                        refresh = target if policy == "protect_target" else victim
                        await generate(refresh, f"refresh-{policy}-{level_id}")
                        for index in range(pressure_count):
                            await generate(
                                pressure_prompts[index],
                                f"pressure-{level_id}-{index}",
                            )
                        output, ttft_ms, wall_ms = await generate(
                            probes[probe], f"probe-{probe}-{policy}-{level_id}"
                        )
                        cached_tokens = int(output.num_cached_tokens or 0)
                        samples.append(
                            {
                                "pressure_level": level_id,
                                "pressure_prefix_count": pressure_count,
                                "probe": probe,
                                "policy": policy,
                                "repeat_index": repeat,
                                "policy_order": "_then_".join(order),
                                "prompt_tokens": len(probes[probe]),
                                "cached_tokens": cached_tokens,
                                "computed_tokens": len(probes[probe]) - cached_tokens,
                                "ttft_ms": round(ttft_ms, 6),
                                "wall_ms": round(wall_ms, 6),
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
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    run_dir = project_root / "results" / "e1e" / str(config["run_id"])
    engine = config["engine"]
    measure = config["measurement"]
    blocks_per_object = int(measure["object_tokens"]) // int(engine["block_size"])
    capacity_blocks = int(engine["num_gpu_blocks_override"])
    footprints = {
        item["id"]: (2 + int(item["prefix_count"])) * blocks_per_object
        for item in measure["pressure_levels"]
    }
    checks = {
        "model_path_exists": model_path.is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "low_below_capacity": footprints["low"] < capacity_blocks,
        "boundary_exceeds_by_one_object": (
            footprints["boundary"] - capacity_blocks == blocks_per_object
        ),
        "overload_exceeds_by_multiple_objects": (
            footprints["overload"] - capacity_blocks >= 2 * blocks_per_object
        ),
    }
    geometry = None
    if model_config_path.is_file():
        geometry = kv_geometry(
            json.loads(model_config_path.read_text(encoding="utf-8")),
            block_size=int(engine["block_size"]),
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "capacity": {
            "blocks": capacity_blocks,
            "tokens": capacity_blocks * int(engine["block_size"]),
            "blocks_per_object": blocks_per_object,
            "footprint_blocks": footprints,
        },
        "kv_geometry": geometry,
        "environment": environment_probe(),
    }


def execute(
    config_path: Path,
    output_root: Path,
    command: str,
    *,
    source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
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
    summary = summarize_samples(samples)
    decision = evaluate_gates(summary, config)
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
    _write_json(
        run_dir / "hashes" / "source_manifest.json",
        {str(path): _sha256(path) for path in source_paths},
    )
    manifest = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

