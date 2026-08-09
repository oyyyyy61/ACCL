"""Validate value-aware continuation residency with physical TTL protection."""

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


CONFIG_SCHEMA = "ml_ttl_e1f_physical_ttl_value_config_v1"
RESULT_SCHEMA = "ml_ttl_e1f_physical_ttl_value_result_v1"
POLICIES = ("lru", "protect_high", "protect_low")
PROBES = ("high", "low")
TTL_COUNTERS = (
    "registered_blocks",
    "refreshed_blocks",
    "skipped_evict_blocks",
    "forced_evict_blocks",
    "expired_blocks",
    "expired_protections",
)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1f config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "model",
        "engine",
        "measurement",
        "scenarios",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1f config keys: {missing}")
    if config["mode"] not in {"smoke", "development", "frozen_main"}:
        raise ValueError("mode must be smoke, development, or frozen_main")
    engine = config["engine"]
    measure = config["measurement"]
    block_size = int(engine["block_size"])
    if block_size <= 0 or int(engine["num_gpu_blocks_override"]) <= 1:
        raise ValueError("block size and GPU block capacity must be positive")
    if int(measure["repeats"]) < 2:
        raise ValueError("at least two repeats are required for order reversal")
    if float(measure["protected_ttl_ms"]) <= 0:
        raise ValueError("protected_ttl_ms must be positive")
    if int(measure["probe_suffix_tokens"]) < block_size:
        raise ValueError("probe suffix must contain at least one block")
    scenario_ids = [scenario["id"] for scenario in config["scenarios"]]
    if scenario_ids != ["probability_signal", "benefit_probability_conflict"]:
        raise ValueError("E1f requires the two frozen value-signal scenarios")
    for scenario in config["scenarios"]:
        if scenario.get("expected_best_policy") != "protect_high":
            raise ValueError("frozen E1f scenarios must expect protect_high")
        for object_name in PROBES:
            item = scenario[object_name]
            tokens = int(item["tokens"])
            probability = float(item["continuation_probability"])
            benefit = float(item["benefit_ms"])
            if tokens <= 0 or tokens % block_size:
                raise ValueError("object tokens must be positive block multiples")
            if not 0.0 <= probability <= 1.0 or benefit <= 0:
                raise ValueError("probability and benefit anchors are invalid")
            if tokens + int(measure["probe_suffix_tokens"]) >= int(
                engine["max_model_len"]
            ):
                raise ValueError("probe prompt must be smaller than max_model_len")
        if abs(
            sum(
                float(scenario[name]["continuation_probability"])
                for name in PROBES
            )
            - 1.0
        ) > 1e-9:
            raise ValueError("continuation probabilities must sum to one")
        pressure_tokens = [int(value) for value in scenario["pressure_tokens"]]
        if not pressure_tokens or any(
            value <= 0 or value % block_size for value in pressure_tokens
        ):
            raise ValueError("pressure tokens must be positive block multiples")
    return config


def policy_order_for_repeat(repeat_index: int) -> tuple[str, ...]:
    return POLICIES if repeat_index % 2 == 0 else tuple(reversed(POLICIES))


def _median(rows: list[dict[str, Any]], key: str) -> float:
    return float(statistics.median(float(row[key]) for row in rows))


def summarize_samples(
    samples: Iterable[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    rows = list(samples)
    summaries = []
    for scenario in config["scenarios"]:
        scenario_id = str(scenario["id"])
        group = [row for row in rows if row["scenario"] == scenario_id]
        expected = {}
        policy_metrics = {}
        for policy in POLICIES:
            probe_metrics = {}
            expected_ttft = 0.0
            expected_computed = 0.0
            for probe in PROBES:
                selected = [
                    row
                    for row in group
                    if row["policy"] == policy and row["probe"] == probe
                ]
                if len(selected) != int(config["measurement"]["repeats"]):
                    raise ValueError(
                        f"incomplete E1f cells: {scenario_id}/{policy}/{probe}"
                    )
                probability = float(scenario[probe]["continuation_probability"])
                ttft = _median(selected, "ttft_ms")
                computed = _median(selected, "computed_tokens")
                expected_ttft += probability * ttft
                expected_computed += probability * computed
                probe_metrics[probe] = {
                    "cached_tokens_median": _median(selected, "cached_tokens"),
                    "computed_tokens_median": computed,
                    "ttft_ms_median": round(ttft, 6),
                    "wall_ms_median": round(_median(selected, "wall_ms"), 6),
                    "continuation_was_pinned_all": all(
                        bool(row["continuation_was_pinned"]) for row in selected
                    ),
                    "prior_outcomes": sorted(
                        {str(row["prior_kv_outcome"]) for row in selected}
                    ),
                }
            expected[policy] = expected_ttft
            policy_rows = [row for row in group if row["policy"] == policy]
            policy_metrics[policy] = {
                "probes": probe_metrics,
                "expected_ttft_ms": round(expected_ttft, 6),
                "expected_computed_tokens": round(expected_computed, 6),
                "registered_blocks_delta_min": min(
                    int(row["ttl_delta_after_load"]["registered_blocks"])
                    for row in policy_rows
                ),
                "skipped_evict_blocks_delta_max": max(
                    int(row["ttl_delta_after_pressure"]["skipped_evict_blocks"])
                    for row in policy_rows
                ),
                "forced_evict_blocks_delta_max": max(
                    int(row["ttl_delta_after_pressure"]["forced_evict_blocks"])
                    for row in policy_rows
                ),
                "expired_blocks_delta_max": max(
                    int(row["ttl_delta_after_pressure"]["expired_blocks"])
                    for row in policy_rows
                ),
            }
        lru_expected = expected["lru"]
        for policy in POLICIES:
            policy_metrics[policy]["gain_vs_lru_ms"] = round(
                lru_expected - expected[policy], 6
            )
        observed_best = min(POLICIES, key=lambda policy: (expected[policy], policy))
        summaries.append(
            {
                "scenario": scenario_id,
                "objects": {name: dict(scenario[name]) for name in PROBES},
                "pressure_tokens": list(scenario["pressure_tokens"]),
                "expected_best_policy": scenario["expected_best_policy"],
                "observed_best_policy": observed_best,
                "policy_metrics": policy_metrics,
            }
        )
    return {"scenarios": summaries, "trials": len(rows)}


def evaluate_gates(
    summary: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    gates = config["gates"]
    scenarios = {item["scenario"]: item for item in summary["scenarios"]}
    checks: dict[str, bool] = {}
    for scenario_config in config["scenarios"]:
        scenario_id = str(scenario_config["id"])
        item = scenarios[scenario_id]
        metrics = item["policy_metrics"]
        high_tokens = int(scenario_config["high"]["tokens"])
        low_tokens = int(scenario_config["low"]["tokens"])
        min_hit_fraction = float(gates["min_selected_hit_fraction"])
        max_miss = int(gates["max_miss_cached_tokens"])
        min_gain = float(gates["min_expected_gain_ms"][scenario_id])
        checks[f"{scenario_id}_physical_registration"] = (
            metrics["protect_high"]["registered_blocks_delta_min"] > 0
            and metrics["protect_low"]["registered_blocks_delta_min"] > 0
        )
        checks[f"{scenario_id}_physical_skip"] = (
            metrics["protect_high"]["skipped_evict_blocks_delta_max"]
            >= int(gates["min_protected_skip_blocks"])
        )
        checks[f"{scenario_id}_no_forced_or_expired_protection"] = all(
            metrics[policy]["forced_evict_blocks_delta_max"]
            <= int(gates["max_forced_evict_blocks"])
            and metrics[policy]["expired_blocks_delta_max"]
            <= int(gates["max_expired_blocks"])
            for policy in ("protect_high", "protect_low")
        )
        checks[f"{scenario_id}_selected_objects_hit"] = (
            metrics["protect_high"]["probes"]["high"]["cached_tokens_median"]
            >= min_hit_fraction * high_tokens
            and metrics["protect_low"]["probes"]["low"]["cached_tokens_median"]
            >= min_hit_fraction * low_tokens
        )
        checks[f"{scenario_id}_lru_follows_recency"] = (
            metrics["lru"]["probes"]["high"]["cached_tokens_median"]
            <= max_miss
            and metrics["lru"]["probes"]["low"]["cached_tokens_median"]
            >= min_hit_fraction * low_tokens
        )
        checks[f"{scenario_id}_selected_continuations_reused"] = (
            metrics["protect_high"]["probes"]["high"][
                "continuation_was_pinned_all"
            ]
            and metrics["protect_low"]["probes"]["low"][
                "continuation_was_pinned_all"
            ]
            and metrics["protect_high"]["probes"]["high"]["prior_outcomes"]
            == ["reused"]
            and metrics["protect_low"]["probes"]["low"]["prior_outcomes"]
            == ["reused"]
        )
        checks[f"{scenario_id}_protect_high_is_best"] = (
            item["observed_best_policy"] == item["expected_best_policy"]
            and metrics["protect_high"]["gain_vs_lru_ms"] >= min_gain
            and (
                metrics["protect_low"]["expected_ttft_ms"]
                - metrics["protect_high"]["expected_ttft_ms"]
            )
            >= min_gain
        )
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "scope": f"{config['mode']}_physical_ttl_value_mechanism",
    }


async def _timed_generate(
    engine: Any,
    sampling: Any,
    token_ids: list[int],
    request_id: str,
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


def _kv_params(output: Any) -> dict[str, Any]:
    value = getattr(output, "kv_transfer_params", None)
    return dict(value) if isinstance(value, dict) else {}


def _ttl_delta(
    baseline: dict[str, Any], current: dict[str, Any]
) -> dict[str, int]:
    before = baseline.get("ttl_retention") or {}
    after = current.get("ttl_retention") or {}
    return {
        key: int(after.get(key, 0)) - int(before.get(key, 0))
        for key in TTL_COUNTERS
    }


async def collect_gpu_samples(
    config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )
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
            scheduling_policy="priority",
            scheduler_cls=(
                "offload.integrations.vllm_current_continuum."
                "CurrentVLLMContinuumScheduler"
            ),
            seed=int(measure["seed"]),
        )
    )
    adapter = CurrentVLLMContinuumAdapter(
        block_size=int(engine_config["block_size"])
    )
    plain_sampling = SamplingParams(
        max_tokens=1, temperature=0.0, seed=int(measure["seed"])
    )
    suffix = _make_exact_tokens(
        tokenizer,
        int(measure["probe_suffix_tokens"]),
        "E1f continuation tool result.",
    )
    prompts: dict[str, dict[str, Any]] = {}
    for scenario in config["scenarios"]:
        scenario_id = str(scenario["id"])
        high = _make_exact_tokens(
            tokenizer, int(scenario["high"]["tokens"]), f"E1f {scenario_id} high."
        )
        low = _make_exact_tokens(
            tokenizer, int(scenario["low"]["tokens"]), f"E1f {scenario_id} low."
        )
        pressure = [
            _make_exact_tokens(
                tokenizer,
                int(tokens),
                f"E1f {scenario_id} pressure {index}.",
            )
            for index, tokens in enumerate(scenario["pressure_tokens"])
        ]
        prompts[scenario_id] = {
            "high": high,
            "low": low,
            "probe_high": high + suffix,
            "probe_low": low + suffix,
            "pressure": pressure,
        }
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(
        token_ids: list[int], label: str, sampling: Any = plain_sampling
    ) -> tuple[Any, float, float]:
        nonlocal counter
        counter += 1
        return await _timed_generate(
            engine, sampling, token_ids, f"e1f-{label}-{counter:05d}"
        )

    def continuum_sampling(
        *,
        program_id: str,
        turn_index: int,
        prompt_tokens: int,
        ttl_ms: float,
        policy: str,
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id,
            program_order=0,
            turn_index=turn_index,
            total_turns=2,
            tool_name="search",
            ttl_ms=ttl_ms,
            mode=policy,
            prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0,
            ttl_decision={"source": "e1f_frozen_policy", "policy": policy},
        )
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            seed=int(measure["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1f warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for scenario in config["scenarios"]:
            scenario_id = str(scenario["id"])
            scenario_prompts = prompts[scenario_id]
            for probe in PROBES:
                for repeat in range(int(measure["repeats"])):
                    order = policy_order_for_repeat(repeat)
                    for policy in order:
                        if not await engine.reset_prefix_cache():
                            raise RuntimeError("per-trial prefix-cache reset failed")
                        baseline = await engine.get_kv_cache_snapshot()
                        trial_id = f"{scenario_id}-r{repeat}-{probe}-{policy}"
                        programs = {
                            name: f"e1f-{trial_id}-{name}" for name in PROBES
                        }
                        load_outputs = {}
                        for object_name in PROBES:
                            ttl_ms = (
                                float(measure["protected_ttl_ms"])
                                if policy == f"protect_{object_name}"
                                else 0.0
                            )
                            load_sampling = continuum_sampling(
                                program_id=programs[object_name],
                                turn_index=0,
                                prompt_tokens=len(scenario_prompts[object_name]),
                                ttl_ms=ttl_ms,
                                policy=policy,
                            )
                            output, _, _ = await generate(
                                scenario_prompts[object_name],
                                f"load-{trial_id}-{object_name}",
                                load_sampling,
                            )
                            load_outputs[object_name] = _kv_params(output)
                        after_load = await engine.get_kv_cache_snapshot()
                        for pressure_index, pressure_prompt in enumerate(
                            scenario_prompts["pressure"]
                        ):
                            await generate(
                                pressure_prompt,
                                f"pressure-{trial_id}-{pressure_index}",
                            )
                        after_pressure = await engine.get_kv_cache_snapshot()
                        probe_sampling = continuum_sampling(
                            program_id=programs[probe],
                            turn_index=1,
                            prompt_tokens=len(scenario_prompts[f"probe_{probe}"]),
                            ttl_ms=0.0,
                            policy=policy,
                        )
                        output, ttft_ms, wall_ms = await generate(
                            scenario_prompts[f"probe_{probe}"],
                            f"probe-{trial_id}",
                            probe_sampling,
                        )
                        telemetry = _kv_params(output)
                        cached_tokens = int(output.num_cached_tokens or 0)
                        samples.append(
                            {
                                "scenario": scenario_id,
                                "probe": probe,
                                "policy": policy,
                                "repeat_index": repeat,
                                "policy_order": "_then_".join(order),
                                "prompt_tokens": len(
                                    scenario_prompts[f"probe_{probe}"]
                                ),
                                "cached_tokens": cached_tokens,
                                "computed_tokens": len(
                                    scenario_prompts[f"probe_{probe}"]
                                )
                                - cached_tokens,
                                "ttft_ms": round(ttft_ms, 6),
                                "wall_ms": round(wall_ms, 6),
                                "continuation_was_pinned": bool(
                                    telemetry.get(
                                        "continuum_continuation_was_pinned", False
                                    )
                                ),
                                "prior_kv_outcome": telemetry.get(
                                    "continuum_prior_kv_outcome"
                                ),
                                "prior_release": telemetry.get(
                                    "continuum_prior_release"
                                ),
                                "load_retention": {
                                    name: load_outputs[name].get(
                                        "continuum_retention_snapshot"
                                    )
                                    for name in PROBES
                                },
                                "ttl_delta_after_load": _ttl_delta(
                                    baseline, after_load
                                ),
                                "ttl_delta_after_pressure": _ttl_delta(
                                    baseline, after_pressure
                                ),
                                "snapshot_after_load": after_load,
                                "snapshot_after_pressure": after_pressure,
                            }
                        )
        if not await engine.reset_prefix_cache():
            raise RuntimeError("final prefix-cache reset failed")
        final_snapshot = await engine.get_kv_cache_snapshot()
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
        "final_kv_cache_snapshot": final_snapshot,
    }
    return samples, environment


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    run_dir = project_root / "results" / "e1f" / str(config["run_id"])
    engine = config["engine"]
    block_size = int(engine["block_size"])
    usable_blocks = int(engine["num_gpu_blocks_override"]) - 1
    scenario_geometry = {}
    geometry_checks = {}
    for scenario in config["scenarios"]:
        scenario_id = str(scenario["id"])
        high_blocks = int(scenario["high"]["tokens"]) // block_size
        low_blocks = int(scenario["low"]["tokens"]) // block_size
        pressure_blocks = sum(int(value) // block_size for value in scenario["pressure_tokens"])
        footprint = high_blocks + low_blocks + pressure_blocks
        overage = footprint - usable_blocks
        scenario_geometry[scenario_id] = {
            "high_blocks": high_blocks,
            "low_blocks": low_blocks,
            "pressure_blocks": pressure_blocks,
            "footprint_blocks": footprint,
            "over_capacity_blocks": overage,
        }
        geometry_checks[f"{scenario_id}_over_capacity"] = overage > 0
        geometry_checks[f"{scenario_id}_high_protectable"] = high_blocks < usable_blocks
    probability = next(
        item for item in config["scenarios"] if item["id"] == "probability_signal"
    )
    conflict = next(
        item
        for item in config["scenarios"]
        if item["id"] == "benefit_probability_conflict"
    )
    signal_checks = {
        "probability_signal_equal_benefit": (
            float(probability["high"]["benefit_ms"])
            == float(probability["low"]["benefit_ms"])
            and int(probability["high"]["tokens"])
            == int(probability["low"]["tokens"])
        ),
        "probability_signal_favors_high": (
            float(probability["high"]["continuation_probability"])
            > float(probability["low"]["continuation_probability"])
        ),
        "conflict_probability_favors_low": (
            float(conflict["high"]["continuation_probability"])
            < float(conflict["low"]["continuation_probability"])
        ),
        "conflict_expected_value_favors_high": (
            float(conflict["high"]["continuation_probability"])
            * float(conflict["high"]["benefit_ms"])
            > float(conflict["low"]["continuation_probability"])
            * float(conflict["low"]["benefit_ms"])
        ),
        "conflict_lru_overage_equals_high_object": (
            scenario_geometry["benefit_probability_conflict"][
                "over_capacity_blocks"
            ]
            == scenario_geometry["benefit_probability_conflict"]["high_blocks"]
        ),
    }
    checks = {
        "model_path_exists": model_path.is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        **geometry_checks,
        **signal_checks,
    }
    geometry = None
    if model_config_path.is_file():
        geometry = kv_geometry(
            json.loads(model_config_path.read_text(encoding="utf-8")),
            block_size=block_size,
        )
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "capacity": {
            "configured_blocks": int(engine["num_gpu_blocks_override"]),
            "usable_blocks_excluding_null": usable_blocks,
            "usable_tokens": usable_blocks * block_size,
            "scenarios": scenario_geometry,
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
    summary = summarize_samples(samples, config)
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
