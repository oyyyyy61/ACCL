"""Run a bounded multi-agent physical-TTL workflow canary on current vLLM."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import os
import platform
import shutil
import statistics
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1d_benefit_calibration import environment_probe, kv_geometry
from ml_ttl.e1f_physical_ttl_value import (
    TTL_COUNTERS,
    _kv_params,
    _make_exact_tokens,
    _timed_generate,
    _ttl_delta,
)
from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    _run_search,
    _targets_for,
    load_config as load_e1h_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1i_physical_workflow_canary_config_v1"
RESULT_SCHEMA = "ml_ttl_e1i_physical_workflow_canary_result_v1"
POLICIES = ("lru", "per_tool_value", "conditional_value")


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1i config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "model",
        "engine",
        "inputs",
        "measurement",
        "workflows",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1i config keys: {missing}")
    if config["mode"] != "physical_mechanism_canary":
        raise ValueError("E1i-0 requires physical_mechanism_canary mode")
    engine = config["engine"]
    measurement = config["measurement"]
    if int(engine["max_num_seqs"]) != 3:
        raise ValueError("E1i-0 requires three concurrent agent sequences")
    if int(engine["block_size"]) != 16:
        raise ValueError("E1i-0 is frozen to 16-token blocks")
    if int(engine["num_gpu_blocks_override"]) != 256:
        raise ValueError("E1i-0 is frozen to 256 configured blocks")
    if float(measurement["physical_ttl_ms"]) < 1000.0:
        raise ValueError("canary physical TTL must survive pressure injection")
    if int(measurement["probe_suffix_tokens"]) < int(engine["block_size"]):
        raise ValueError("probe suffix must contain one full block")
    if tuple(measurement["policies"]) != POLICIES:
        raise ValueError("E1i-0 policy order changed")
    workflows = config["workflows"]
    if len(workflows) != 6 or len({row["workflow_id"] for row in workflows}) != 6:
        raise ValueError("E1i-0 requires six unique workflow templates")
    if {row["workflow_type"] for row in workflows} != {"join", "screen", "race"}:
        raise ValueError("E1i-0 must cover all workflow topologies")
    divergence = 0
    for row in workflows:
        for key in ("prefix_tokens", "query_patterns", "raw_match_counts", "raw_outcomes"):
            if len(row[key]) != 3:
                raise ValueError(f"workflow {row['workflow_id']} has invalid {key}")
        for policy in ("per_tool_value", "conditional_value"):
            ttls = row[f"{policy}_ttls_ms"]
            if len(ttls) != 3 or any(float(value) < 0 for value in ttls):
                raise ValueError("invalid frozen policy TTLs")
            selected_blocks = sum(
                int(tokens) // int(engine["block_size"])
                for tokens, ttl in zip(row["prefix_tokens"], ttls, strict=True)
                if float(ttl) > 0
            )
            if selected_blocks > int(measurement["policy_capacity_blocks"]):
                raise ValueError("frozen selection exceeds policy capacity")
        per_tool = {
            index
            for index, ttl in enumerate(row["per_tool_value_ttls_ms"])
            if float(ttl) > 0
        }
        conditional = {
            index
            for index, ttl in enumerate(row["conditional_value_ttls_ms"])
            if float(ttl) > 0
        }
        divergence += per_tool != conditional
    if divergence != 3:
        raise ValueError("E1i-0 requires three selection-divergent workflows")
    if int(measurement["expected_trials"]) != len(workflows) * len(POLICIES):
        raise ValueError("expected trial count differs from frozen schedule")
    return config


def policy_order_for_workflow(index: int) -> tuple[str, ...]:
    rotations = (
        POLICIES,
        ("conditional_value", "per_tool_value", "lru"),
        ("per_tool_value", "lru", "conditional_value"),
    )
    return rotations[index % len(rotations)]


def load_e1h_events(config: dict[str, Any]) -> dict[str, tuple[HoldoutEvent, ...]]:
    path = Path(config["inputs"]["e1h_events_path"])
    grouped: dict[str, list[HoldoutEvent]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        event = HoldoutEvent(**row)
        grouped[event.workflow_id].append(event)
    return {
        workflow_id: tuple(sorted(rows, key=lambda event: event.agent_index))
        for workflow_id, rows in grouped.items()
    }


def validate_frozen_workflows(
    config: dict[str, Any], grouped: dict[str, tuple[HoldoutEvent, ...]]
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for spec in config["workflows"]:
        workflow_id = str(spec["workflow_id"])
        events = grouped.get(workflow_id, ())
        checks[f"{workflow_id}_exists"] = len(events) == 3
        if len(events) != 3:
            continue
        checks[f"{workflow_id}_metadata"] = (
            all(event.workflow_type == spec["workflow_type"] for event in events)
            and all(event.context_profile == spec["value_profile"] for event in events)
            and [event.prefix_tokens for event in events] == spec["prefix_tokens"]
            and [event.query_pattern for event in events] == spec["query_patterns"]
            and [event.match_count for event in events] == spec["raw_match_counts"]
            and [event.outcome for event in events] == spec["raw_outcomes"]
        )
    return checks


def _trial_policy_ttls(spec: dict[str, Any], policy: str) -> list[float]:
    if policy == "lru":
        return [0.0, 0.0, 0.0]
    return [float(value) for value in spec[f"{policy}_ttls_ms"]]


def _derive_continuations(workflow_type: str, outputs: list[dict[str, Any]], quorum: int) -> set[int]:
    eligible = {index for index, output in enumerate(outputs) if output["match_count"] > 0}
    if workflow_type == "join":
        return set(range(3)) if len(eligible) >= quorum else set()
    if workflow_type == "screen":
        return eligible
    if workflow_type == "race" and eligible:
        return {min(eligible, key=lambda index: outputs[index]["ready_ns"])}
    return set()


async def collect_gpu_trials(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from offload.integrations.vllm_current_continuum import CurrentVLLMContinuumAdapter
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable to the selected Python environment")
    model = config["model"]
    engine_config = config["engine"]
    measurement = config["measurement"]
    e1h_config = load_e1h_config(Path(config["inputs"]["e1h_config_path"]))
    corpus_root = Path(e1h_config["corpus"]["root"])
    corpus_manifest = json.loads(
        (corpus_root / "CORPUS_MANIFEST.json").read_text(encoding="utf-8")
    )
    corpus_files = tuple(corpus_root / row["path"] for row in corpus_manifest["files"])
    executable = shutil.which(str(e1h_config["collection"]["executable"]))
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    grouped = load_e1h_events(config)
    tokenizer = AutoTokenizer.from_pretrained(model["tokenizer_path"], trust_remote_code=True)
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=model["path"],
            tokenizer=model["tokenizer_path"],
            trust_remote_code=True,
            dtype=engine_config["dtype"],
            max_model_len=int(engine_config["max_model_len"]),
            max_num_seqs=int(engine_config["max_num_seqs"]),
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
            seed=int(measurement["seed"]),
        )
    )
    adapter = CurrentVLLMContinuumAdapter(block_size=int(engine_config["block_size"]))
    plain_sampling = SamplingParams(max_tokens=1, temperature=0.0, seed=int(measurement["seed"]))
    suffix = _make_exact_tokens(
        tokenizer,
        int(measurement["probe_suffix_tokens"]),
        "E1i physical continuation tool result.",
    )
    pressure_prompts = [
        _make_exact_tokens(tokenizer, int(tokens), f"E1i pressure {index}.")
        for index, tokens in enumerate(measurement["pressure_tokens"])
    ]
    samples: list[dict[str, Any]] = []
    counter = 0

    async def generate(token_ids: list[int], label: str, sampling: Any = plain_sampling):
        nonlocal counter
        counter += 1
        return await _timed_generate(engine, sampling, token_ids, f"e1i-{label}-{counter:05d}")

    def continuum_sampling(
        *, program_id: str, agent: int, turn: int, prompt_tokens: int, ttl_ms: float,
        policy: str, model_ttl_ms: float,
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id,
            program_order=agent,
            turn_index=turn,
            total_turns=2,
            tool_name="search",
            ttl_ms=ttl_ms,
            mode=policy,
            prompt_tokens=prompt_tokens,
            pin_headroom_fraction=0.0,
            ttl_decision={
                "source": "e1h_frozen_policy",
                "policy": policy,
                "model_ttl_ms": model_ttl_ms,
                "physical_canary_ttl_ms": ttl_ms,
            },
        )
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            seed=int(measurement["seed"]),
            extra_args={"kv_transfer_params": params},
        )

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await generate(_make_exact_tokens(tokenizer, 64, "E1i warmup."), "warmup")
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        for workflow_index, spec in enumerate(config["workflows"]):
            events = grouped[spec["workflow_id"]]
            prompts = [
                _make_exact_tokens(
                    tokenizer,
                    int(event.prefix_tokens),
                    f"E1i {spec['workflow_id']} agent {agent} {event.query_class}.",
                )
                for agent, event in enumerate(events)
            ]
            for policy in policy_order_for_workflow(workflow_index):
                if not await engine.reset_prefix_cache():
                    raise RuntimeError("per-trial prefix-cache reset failed")
                baseline = await engine.get_kv_cache_snapshot()
                trial_started = time.perf_counter()
                model_ttls = _trial_policy_ttls(spec, policy)
                physical_ttls = [
                    float(measurement["physical_ttl_ms"]) if ttl > 0 else 0.0
                    for ttl in model_ttls
                ]
                trial_id = f"{spec['workflow_id']}-{policy}"
                programs = [f"e1i-{trial_id}-agent-{agent}" for agent in range(3)]
                load_results = await asyncio.gather(
                    *(
                        generate(
                            prompts[agent],
                            f"load-{trial_id}-a{agent}",
                            continuum_sampling(
                                program_id=programs[agent],
                                agent=agent,
                                turn=0,
                                prompt_tokens=len(prompts[agent]),
                                ttl_ms=physical_ttls[agent],
                                policy=policy,
                                model_ttl_ms=model_ttls[agent],
                            ),
                        )
                        for agent in range(3)
                    )
                )
                after_load = await engine.get_kv_cache_snapshot()
                tool_jobs = []
                for agent, event in enumerate(events):
                    targets = _targets_for(
                        corpus_files,
                        event.scope_profile,
                        event.workflow_index,
                        agent,
                        e1h_config,
                    )
                    tool_jobs.append(
                        asyncio.to_thread(
                            _run_search,
                            executable,
                            targets,
                            event.query_pattern,
                            int(e1h_config["collection"]["rg_threads"]),
                            float(e1h_config["collection"]["timeout_seconds"]),
                        )
                    )
                tool_outputs = list(await asyncio.gather(*tool_jobs))
                continuations = _derive_continuations(
                    str(spec["workflow_type"]),
                    tool_outputs,
                    int(e1h_config["collection"]["join_quorum"]),
                )
                for pressure_index, pressure_prompt in enumerate(pressure_prompts):
                    await generate(
                        pressure_prompt,
                        f"pressure-{trial_id}-{pressure_index}",
                    )
                after_pressure = await engine.get_kv_cache_snapshot()
                continuation_results: dict[int, tuple[Any, float, float]] = {}
                if continuations:
                    gathered = await asyncio.gather(
                        *(
                            generate(
                                prompts[agent] + suffix,
                                f"continue-{trial_id}-a{agent}",
                                continuum_sampling(
                                    program_id=programs[agent],
                                    agent=agent,
                                    turn=1,
                                    prompt_tokens=len(prompts[agent]) + len(suffix),
                                    ttl_ms=0.0,
                                    policy=policy,
                                    model_ttl_ms=0.0,
                                ),
                            )
                            for agent in sorted(continuations)
                        )
                    )
                    continuation_results = dict(zip(sorted(continuations), gathered, strict=True))
                after_continuations = await engine.get_kv_cache_snapshot()
                agents = []
                for agent, event in enumerate(events):
                    selected = model_ttls[agent] > 0
                    continuation = continuation_results.get(agent)
                    output = continuation[0] if continuation else None
                    telemetry = _kv_params(output) if output is not None else {}
                    cached_tokens = int(output.num_cached_tokens or 0) if output is not None else None
                    prompt_tokens = len(prompts[agent]) + len(suffix)
                    agents.append(
                        {
                            "agent_index": agent,
                            "query_class": event.query_class,
                            "scope_profile": event.scope_profile,
                            "prefix_tokens": len(prompts[agent]),
                            "benefit_ms": event.benefit_ms,
                            "model_ttl_ms": model_ttls[agent],
                            "physical_ttl_ms": physical_ttls[agent],
                            "selected": selected,
                            "tool_match_count": int(tool_outputs[agent]["match_count"]),
                            "raw_match_count": int(event.match_count),
                            "tool_wall_ms": round(float(tool_outputs[agent]["tool_wall_ms"]), 6),
                            "continuation_requested": agent in continuations,
                            "cached_tokens": cached_tokens,
                            "computed_tokens": (prompt_tokens - cached_tokens) if cached_tokens is not None else None,
                            "ttft_ms": round(continuation[1], 6) if continuation else None,
                            "wall_ms": round(continuation[2], 6) if continuation else None,
                            "continuation_was_pinned": bool(telemetry.get("continuum_continuation_was_pinned", False)),
                            "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                            "prior_release": telemetry.get("continuum_prior_release"),
                            "load_retention": _kv_params(load_results[agent][0]).get("continuum_retention_snapshot"),
                        }
                    )
                samples.append(
                    {
                        "trial_id": trial_id,
                        "workflow_id": spec["workflow_id"],
                        "workflow_index": int(events[0].workflow_index),
                        "workflow_type": spec["workflow_type"],
                        "value_profile": spec["value_profile"],
                        "policy": policy,
                        "policy_order": list(policy_order_for_workflow(workflow_index)),
                        "selection_divergent": bool(spec["selection_divergent"]),
                        "continuation_agents": sorted(continuations),
                        "agents": agents,
                        "ttl_delta_after_load": _ttl_delta(baseline, after_load),
                        "ttl_delta_after_pressure": _ttl_delta(baseline, after_pressure),
                        "snapshot_after_load": after_load,
                        "snapshot_after_pressure": after_pressure,
                        "snapshot_after_continuations": after_continuations,
                        "workflow_wall_ms": round((time.perf_counter() - trial_started) * 1000.0, 6),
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


def summarize_trials(samples: Iterable[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    rows = list(samples)
    policy_summary = {}
    for policy in POLICIES:
        trials = [row for row in rows if row["policy"] == policy]
        agents = [agent for row in trials for agent in row["agents"]]
        selected_reuse = [a for a in agents if a["selected"] and a["continuation_requested"]]
        unselected_reuse = [a for a in agents if not a["selected"] and a["continuation_requested"]]
        selected_hits = [
            a for a in selected_reuse
            if int(a["cached_tokens"] or 0) >= float(config["gates"]["min_selected_hit_fraction"]) * int(a["prefix_tokens"])
        ]
        unselected_misses = [
            a for a in unselected_reuse
            if int(a["cached_tokens"] or 0) <= int(config["gates"]["max_unselected_cached_tokens"])
        ]
        policy_summary[policy] = {
            "trials": len(trials),
            "selected_objects": sum(a["selected"] for a in agents),
            "selected_reuse_objects": len(selected_reuse),
            "selected_hit_fraction": len(selected_hits) / len(selected_reuse) if selected_reuse else 1.0,
            "selected_pinned_reused_fraction": (
                sum(a["continuation_was_pinned"] and a["prior_kv_outcome"] == "reused" for a in selected_reuse)
                / len(selected_reuse)
                if selected_reuse else 1.0
            ),
            "unselected_reuse_objects": len(unselected_reuse),
            "unselected_miss_fraction": len(unselected_misses) / len(unselected_reuse) if unselected_reuse else 1.0,
            "registered_blocks": sum(int(row["ttl_delta_after_load"]["registered_blocks"]) for row in trials),
            "skipped_evict_blocks": sum(int(row["ttl_delta_after_pressure"]["skipped_evict_blocks"]) for row in trials),
            "forced_evict_blocks": sum(int(row["ttl_delta_after_pressure"]["forced_evict_blocks"]) for row in trials),
            "expired_blocks": sum(int(row["ttl_delta_after_pressure"]["expired_blocks"]) for row in trials),
            "workflow_wall_ms_median": statistics.median(float(row["workflow_wall_ms"]) for row in trials),
            "continuation_ttft_ms_median": (
                statistics.median(float(a["ttft_ms"]) for a in agents if a["ttft_ms"] is not None)
                if any(a["ttft_ms"] is not None for a in agents) else None
            ),
            "computed_continuation_tokens": sum(int(a["computed_tokens"] or 0) for a in agents),
        }
    return {
        "trials": len(rows),
        "workflow_templates": len({row["workflow_id"] for row in rows}),
        "selection_divergent_templates": len({row["workflow_id"] for row in rows if row["selection_divergent"]}),
        "tool_match_counts_reproduced": all(
            agent["tool_match_count"] == agent["raw_match_count"]
            for row in rows for agent in row["agents"]
        ),
        "policies": policy_summary,
    }


def evaluate_gates(
    summary: dict[str, Any], samples: Iterable[dict[str, Any]], environment: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    rows = list(samples)
    gates = config["gates"]
    expected_registered = {}
    for policy in ("per_tool_value", "conditional_value"):
        expected_registered[policy] = sum(
            int(tokens) // int(config["engine"]["block_size"])
            for spec in config["workflows"]
            for tokens, ttl in zip(spec["prefix_tokens"], spec[f"{policy}_ttls_ms"], strict=True)
            if float(ttl) > 0
        )
    checks = {
        "trial_count": summary["trials"] == int(config["measurement"]["expected_trials"]),
        "workflow_coverage": summary["workflow_templates"] == 6,
        "selection_divergence_coverage": summary["selection_divergent_templates"] == 3,
        "tool_results_reproduced": bool(summary["tool_match_counts_reproduced"]),
        "lru_registers_zero": summary["policies"]["lru"]["registered_blocks"] == 0,
        "per_tool_registration_exact": summary["policies"]["per_tool_value"]["registered_blocks"] == expected_registered["per_tool_value"],
        "conditional_registration_exact": summary["policies"]["conditional_value"]["registered_blocks"] == expected_registered["conditional_value"],
        "value_policies_skip_protected": all(
            summary["policies"][policy]["skipped_evict_blocks"] >= int(gates["min_protected_skip_blocks"])
            for policy in ("per_tool_value", "conditional_value")
        ),
        "selected_objects_hit": all(
            summary["policies"][policy]["selected_hit_fraction"] >= float(gates["min_selected_hit_fraction"])
            for policy in ("per_tool_value", "conditional_value")
        ),
        "selected_objects_report_reuse": all(
            summary["policies"][policy]["selected_pinned_reused_fraction"] >= float(gates["min_selected_hit_fraction"])
            for policy in ("per_tool_value", "conditional_value")
        ),
        "unselected_objects_evicted": all(
            summary["policies"][policy]["unselected_miss_fraction"] >= float(gates["min_unselected_miss_fraction"])
            for policy in POLICIES
        ),
        "zero_forced_or_expired": all(
            summary["policies"][policy]["forced_evict_blocks"] <= int(gates["max_forced_evict_blocks"])
            and summary["policies"][policy]["expired_blocks"] <= int(gates["max_expired_blocks"])
            for policy in ("per_tool_value", "conditional_value")
        ),
        "final_protections_cleared": int((environment["final_kv_cache_snapshot"].get("ttl_retention") or {}).get("active_protections", -1)) == 0,
        "no_cpu_offload": all(
            not bool((agent.get("load_retention") or {}).get("cpu_connector_enabled", False))
            for row in rows for agent in row["agents"]
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "status": "ADVANCE_TO_E1I_LOW_COST_PILOT" if all(checks.values()) else "HOLD_AND_DIAGNOSE",
        "scope": "physical_multi_agent_ttl_mechanism_canary",
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    inputs = config["inputs"]
    run_dir = project_root / "results" / "e1i" / str(config["run_id"])
    grouped = load_e1h_events(config) if Path(inputs["e1h_events_path"]).is_file() else {}
    frozen_checks = validate_frozen_workflows(config, grouped) if grouped else {}
    hash_checks = {}
    for name, item in inputs["frozen_files"].items():
        path = Path(item["path"])
        hash_checks[f"{name}_exists"] = path.is_file()
        hash_checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    model_path = Path(config["model"]["path"])
    model_config_path = model_path / "config.json"
    pressure_blocks = sum(int(value) // int(config["engine"]["block_size"]) for value in config["measurement"]["pressure_tokens"])
    usable_blocks = int(config["engine"]["num_gpu_blocks_override"]) - 1
    checks = {
        "model_path_exists": model_path.is_dir(),
        "model_config_exists": model_config_path.is_file(),
        "run_dir_absent": not run_dir.exists(),
        "rg_available": shutil.which("rg") is not None,
        "pressure_exceeds_policy_headroom": pressure_blocks > usable_blocks - int(config["measurement"]["policy_capacity_blocks"]),
        "physical_trials_bounded": int(config["measurement"]["expected_trials"]) == 18,
        "cpu_offload_disabled": not bool(config["measurement"]["cpu_offload_enabled"]),
        **hash_checks,
        **frozen_checks,
    }
    geometry = None
    if model_config_path.is_file():
        geometry = kv_geometry(json.loads(model_config_path.read_text()), block_size=int(config["engine"]["block_size"]))
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "kv_geometry": geometry,
        "capacity": {
            "configured_blocks": int(config["engine"]["num_gpu_blocks_override"]),
            "usable_blocks": usable_blocks,
            "policy_capacity_blocks": int(config["measurement"]["policy_capacity_blocks"]),
            "pressure_blocks": pressure_blocks,
        },
        "environment": environment_probe(),
    }


def execute(
    config_path: Path, output_root: Path, command: str, *, source_paths: Iterable[Path] = ()
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    model_config = json.loads((Path(config["model"]["path"]) / "config.json").read_text())
    geometry = kv_geometry(model_config, block_size=int(config["engine"]["block_size"]))
    started = datetime.now(UTC)
    samples, environment = asyncio.run(collect_gpu_trials(config))
    summary = summarize_trials(samples, config)
    decision = evaluate_gates(summary, samples, environment, config)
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
    with (run_dir / "raw" / "trials.jsonl").open("w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "env" / "environment.json", environment)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen_paths = tuple(Path(item["path"]) for item in config["inputs"]["frozen_files"].values())
    inputs = tuple(dict.fromkeys((config_path, *source_paths, *frozen_paths)))
    _write_json(run_dir / "hashes" / "source_manifest.json", {str(path): _sha256(path) for path in inputs})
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
