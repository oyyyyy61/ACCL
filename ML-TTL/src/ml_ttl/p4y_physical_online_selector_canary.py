"""Validate the online expected-loss selector on physical KV block geometry."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import os
import platform
import shlex
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl import p4x_online_value_selector as p4x
from ml_ttl.e1f_physical_ttl_value import (
    _kv_params,
    _make_exact_tokens,
    _timed_generate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = Path(
    os.environ.get("ACCL_VLLM_ROOT", WORKSPACE_ROOT / "third_party/vllm")
).expanduser()
MODEL_PATH = Path(
    os.environ.get("ACCL_MODEL_PATH", WORKSPACE_ROOT / "models/Qwen3-8B")
).expanduser()
RUN_ID = "p4y_20260803_qwen3_8b_single_4090_physical_online_selector_v1"
PHASE = "p4y_physical_online_selector"
PAIR_WORKFLOW_IDS = ("e1h-workflow-0063", "e1h-workflow-0085")
P4X_CAPACITY_BLOCKS = 256
EXPECTED_TOTAL_LEASE_BLOCKS = 416
EXPECTED_RECLAIM_BLOCKS = 160
PRESSURE_PROMPT_TOKENS = 3568
PHYSICAL_TTL_MS = 60_000.0
SUBSET_LIMIT = 6
ACTION_FENCE_ATTEMPTS = 1_000_000
POLL_TIMEOUT_S = 5.0
RANDOM_SEED = 2026080391

ENGINE_GEOMETRY = {
    "block_size": 16,
    "dtype": "bfloat16",
    "gpu_memory_utilization": 0.82,
    "max_model_len": 4096,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 1,
    "num_gpu_blocks_override": 480,
}

P4X_RESULT = (
    PROJECT_ROOT
    / "results/e1u/p4x_20260803_online_value_selector_holdout_v1"
    / "summary/result.json"
)
FROZEN_SHA256 = {
    P4X_RESULT: "f97fe7225ddee05561b940ee1da7e1eeb15e27bfbb76520b5c81305241260f3a",
    PROJECT_ROOT
    / "src/ml_ttl/p4x_online_value_selector.py": (
        "116ecd72085c88165069b278849ad913e6f0d52afcd5131101aa62e852d0ef53"
    ),
    WORKSPACE_ROOT
    / "offload/integrations/vllm_current_continuum.py": (
        "cef8d71a70b705fb0f4c0af826dba381c28b26d70c787c3c2d0e047a4b60150a"
    ),
}

EXPECTED_SELECTIONS = {
    "v4_cardinality_first": (
        "e1h-workflow-0063:agent-0",
        "e1h-workflow-0063:agent-2",
    ),
    "online_expected_loss": (
        "e1h-workflow-0063:agent-1",
        "e1h-workflow-0063:agent-2",
        "e1h-workflow-0085:agent-2",
    ),
}

CLAIM_BOUNDARY = (
    "P4y is one physical six-lease selector conformance canary, not an "
    "end-to-end latency or throughput estimate.",
    "The runtime receives only frozen online continuation probability, measured "
    "prefix benefit, and their expected-loss product; posterior winner labels "
    "are used after collection for evaluation only.",
    "A one-million-attempt fence prevents scheduler-driven eviction. Explicit "
    "terminal updates release all leases after the blocked probe is captured.",
    "The paired workflows and 256-block retained capacity come from the frozen "
    "P4x primary analysis. Both shadow policies release exactly 160 blocks.",
    "A GO supports integrating v5 into a real branching workflow canary; it does "
    "not establish a paper-level performance result.",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def selected_pair() -> tuple[p4x.BranchLease, ...]:
    workflows = p4x.load_race_workflows()
    canonical_pairs = p4x._pair_workflows(workflows, p4x.PAIRING_SEED_START)
    pair = next(
        branches
        for branches in canonical_pairs
        if tuple(sorted({branch.workflow_id for branch in branches}))
        == PAIR_WORKFLOW_IDS
    )
    return tuple(pair)


def online_signal(branch: p4x.BranchLease) -> dict[str, float | str]:
    return {
        "source": "p4x_frozen_online_expected_loss",
        "critical_probability": branch.critical_probability,
        "prefix_benefit_ms": branch.benefit_ms,
        "expected_critical_loss_ms": branch.expected_loss_ms,
    }


def _arrival_safe(
    subsets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    minimum = min(int(subset["arrived_lease_count"]) for subset in subsets)
    return [
        subset
        for subset in subsets
        if int(subset["arrived_lease_count"]) == minimum
    ]


def select_v4_shadow(subsets: list[dict[str, Any]]) -> dict[str, Any]:
    arrival_safe = _arrival_safe(subsets)
    minimum_class = min(
        (
            int(subset["confirmed_pending_lease_count"]),
            int(subset["critical_pending_lease_count"]),
            float(subset["critical_path_weight"]),
        )
        for subset in arrival_safe
    )
    critical_safe = [
        subset
        for subset in arrival_safe
        if (
            int(subset["confirmed_pending_lease_count"]),
            int(subset["critical_pending_lease_count"]),
            float(subset["critical_path_weight"]),
        )
        == minimum_class
    ]
    minimum_reclaim = min(
        int(subset["counterfactual"]["marginal_reclaimable_blocks"])
        for subset in critical_safe
    )
    near_minimal = [
        subset
        for subset in critical_safe
        if int(subset["counterfactual"]["marginal_reclaimable_blocks"])
        <= minimum_reclaim + 1
    ]
    return min(
        near_minimal,
        key=lambda subset: (
            int(subset["confirmed_pending_lease_count"]),
            int(subset["critical_pending_lease_count"]),
            float(subset["critical_path_weight"]),
            float(subset["remaining_horizon_token_ms"]),
            float(subset["logical_ttl_token_ms"]),
            int(subset["retained_tokens"]),
            int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
            len(subset["lease_ids"]),
            tuple(str(value) for value in subset["lease_ids"]),
        ),
    )


def select_v5_shadow(subsets: list[dict[str, Any]]) -> dict[str, Any]:
    return min(
        _arrival_safe(subsets),
        key=lambda subset: (
            int(subset["confirmed_pending_lease_count"]),
            float(subset["critical_path_weight"]),
            int(subset["critical_pending_lease_count"]),
            int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
            float(subset["remaining_horizon_token_ms"]),
            float(subset["logical_ttl_token_ms"]),
            int(subset["retained_tokens"]),
            len(subset["lease_ids"]),
            tuple(str(value) for value in subset["lease_ids"]),
        ),
    )


def _hard_capture(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "free_blocks": int(snapshot.get("free_blocks", 0)),
        "total_blocks": int(snapshot.get("total_blocks", 0)),
        "used_blocks": int(snapshot.get("used_blocks", 0)),
        "lease_events": list(snapshot.get("continuum_hard_lease_events", [])),
        "admission_observations": list(
            snapshot.get("continuum_hard_admission_observations", [])
        ),
        "admission_snapshot": dict(
            snapshot.get("continuum_hard_admission_snapshot", {})
        ),
        "retention_snapshot": dict(
            snapshot.get("continuum_hard_retention_snapshot", {})
        ),
        "scientific_status": dict(
            snapshot.get("continuum_hard_scientific_status", {})
        ),
    }


def _counter_delta(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, int]:
    left = before.get("admission_snapshot", {}).get("counters", {})
    right = after.get("admission_snapshot", {}).get("counters", {})
    return {
        key: int(right.get(key, 0)) - int(left.get(key, 0))
        for key in sorted(set(left) | set(right))
    }


def _mapped_ids(
    lease_ids: Iterable[str], lease_to_branch: dict[str, str]
) -> tuple[str, ...]:
    return tuple(sorted(lease_to_branch[str(lease_id)] for lease_id in lease_ids))


def _selected_subset(
    subsets: list[dict[str, Any]], lease_ids: Iterable[str]
) -> dict[str, Any]:
    target = tuple(str(value) for value in lease_ids)
    return next(
        subset
        for subset in subsets
        if tuple(str(value) for value in subset["lease_ids"]) == target
    )


def _request_matches(logical_id: str, observed_id: str) -> bool:
    return observed_id == logical_id or observed_id.startswith(f"{logical_id}-")


def analyze_session(
    session: dict[str, Any], branches: tuple[p4x.BranchLease, ...]
) -> dict[str, Any]:
    pressure_id = str(session["pressure_request_id"])
    observations = [
        row
        for capture in session["captures"]
        for row in capture["admission_observations"]
        if _request_matches(pressure_id, str(row["probe"]["request_id"]))
    ]
    targets = [
        row
        for row in observations
        if row["actual_outcome"] == "kv_blocked"
        and bool(row["probe"]["counterfactual"]["kv_admission_flip"])
        and bool(row["probe"]["subset_enumeration_complete"])
        and bool(row["probe"]["subset_counterfactuals"])
    ]
    lease_to_branch = dict(session["lease_to_branch"])
    branch_by_id = {branch.lease_id: branch for branch in branches}
    base_checks = {
        "pressure_probe_observed": bool(observations),
        "physical_flip_observed": bool(targets),
        "pressure_completed": bool(session["pressure_completed"]),
        "terminal_updates_all_released": all(
            result.get("status") == "released"
            for result in session["terminal_updates"]
        )
        and len(session["terminal_updates"]) == len(branches),
        "per_arm_reset_succeeded": bool(session["reset_succeeded"]),
        "post_reset_retention_clean": all(
            int(session["post_reset"]["retention_snapshot"].get(key, -1)) == 0
            for key in (
                "active_leases",
                "active_recovery_pointers",
                "active_retention_pointers",
                "terminal_event_reservations",
            )
        ),
        "scientific_status_valid": all(
            bool(capture["scientific_status"].get("valid", False))
            for capture in session["captures"]
        ),
        "zero_scheduler_revocation": all(
            not bool(row["probe"]["revocation_applied"])
            for row in observations
        ),
        "runtime_input_excludes_posterior_labels": all(
            "actual_critical" not in source["online_signal"]
            and "race_winner" not in source["online_signal"]
            for source in session["sources"]
        ),
    }
    acquired = [
        event
        for capture in session["captures"]
        for event in capture["lease_events"]
        if event.get("event_type") == "acquired"
        and str(event.get("lease_id")) in lease_to_branch
    ]
    slots_by_branch: dict[str, set[int]] = {
        branch.lease_id: set() for branch in branches
    }
    for event in acquired:
        branch_id = lease_to_branch[str(event["lease_id"])]
        slots_by_branch[branch_id].add(int(event["physical_slot"]))
    all_slots = set().union(*slots_by_branch.values())
    base_checks.update(
        {
            "six_physical_leases_registered": (
                len(lease_to_branch) == len(branches) == 6
            ),
            "per_lease_block_counts_exact": all(
                len(slots_by_branch[branch.lease_id]) == branch.blocks
                for branch in branches
            ),
            "physical_lease_slots_disjoint": len(all_slots)
            == EXPECTED_TOTAL_LEASE_BLOCKS,
            "active_source_retention_exact": int(
                session["after_sources"]["retention_snapshot"].get(
                    "active_leases", -1
                )
            )
            == 6,
            "physical_source_geometry_exact": (
                int(session["after_sources"]["total_blocks"]) == 479
                and int(session["after_sources"]["used_blocks"])
                == EXPECTED_TOTAL_LEASE_BLOCKS
                and int(session["after_sources"]["free_blocks"]) == 63
            ),
            "post_reset_cache_empty": (
                int(session["post_reset"]["used_blocks"]) == 0
                and int(session["post_reset"]["free_blocks"])
                == int(session["post_reset"]["total_blocks"])
            ),
        }
    )
    if not targets:
        return {
            "checks": base_checks,
            "passed": False,
            "pressure_observations": len(observations),
            "target_probe": None,
        }

    target = targets[0]
    probe = target["probe"]
    feasible = [
        subset
        for subset in probe["subset_counterfactuals"]
        if bool(subset["counterfactual"]["kv_admission_flip"])
    ]
    replay_v4 = select_v4_shadow(feasible)
    replay_v5 = select_v5_shadow(feasible)
    runtime_v4_ids = tuple(probe["critical_path_selected_subset_lease_ids"])
    runtime_v5_ids = tuple(probe["expected_loss_selected_subset_lease_ids"])
    selected_ids = tuple(probe["selected_subset_lease_ids"])
    mapped_v4 = _mapped_ids(runtime_v4_ids, lease_to_branch)
    mapped_v5 = _mapped_ids(runtime_v5_ids, lease_to_branch)
    expected_v4 = tuple(sorted(EXPECTED_SELECTIONS["v4_cardinality_first"]))
    expected_v5 = tuple(sorted(EXPECTED_SELECTIONS["online_expected_loss"]))
    runtime_v4 = _selected_subset(feasible, runtime_v4_ids)
    runtime_v5 = _selected_subset(feasible, runtime_v5_ids)
    subset_id_sets = {
        frozenset(str(value) for value in subset["lease_ids"])
        for subset in probe["subset_counterfactuals"]
    }
    singleton_weights = {
        lease_to_branch[str(subset["lease_ids"][0])]: float(
            subset["critical_path_weight"]
        )
        for subset in probe["subset_counterfactuals"]
        if len(subset["lease_ids"]) == 1
    }
    action_counters = session["counter_delta"]

    def posterior_loss(mapped: tuple[str, ...]) -> float:
        return sum(
            branch_by_id[branch_id].realized_loss_ms for branch_id in mapped
        )

    checks = {
        **base_checks,
        "one_target_probe_is_sufficient": bool(targets),
        "six_lease_enumeration_complete": len(probe["lease_ids"]) == 6
        and bool(probe["subset_enumeration_complete"]),
        "complete_nonempty_power_set": (
            len(probe["subset_counterfactuals"]) == 63
            and len(subset_id_sets) == 63
        ),
        "required_reclaim_exact": int(probe["required_reclaim_blocks"])
        == EXPECTED_RECLAIM_BLOCKS,
        "physical_capacity_matches_p4x": (
            int(session["after_sources"]["total_blocks"])
            - int(probe["counterfactual"]["full_required_blocks_now"])
            == P4X_CAPACITY_BLOCKS
        ),
        "pressure_geometry_exact": (
            int(probe["counterfactual"]["free_blocks_now"]) == 63
            and int(probe["counterfactual"]["full_required_blocks_now"]) == 223
            and int(probe["counterfactual"]["candidate_overlap_blocks"]) == 0
            and int(probe["counterfactual"]["prefix_hit_blocks"]) == 0
            and not bool(probe["counterfactual"]["feasible_now"])
            and bool(probe["counterfactual"]["feasible_after"])
        ),
        "all_subsets_have_zero_candidate_overlap": all(
            int(subset["counterfactual"]["candidate_overlap_blocks"]) == 0
            and int(subset["counterfactual"]["effective_capacity_gain"])
            == int(subset["counterfactual"]["marginal_reclaimable_blocks"])
            for subset in probe["subset_counterfactuals"]
        ),
        "singleton_online_weights_exact": set(singleton_weights) == set(branch_by_id)
        and all(
            abs(singleton_weights[branch.lease_id] - branch.expected_loss_ms)
            <= 1e-9
            for branch in branches
        ),
        "v4_runtime_matches_independent_replay": runtime_v4_ids
        == tuple(replay_v4["lease_ids"]),
        "v5_runtime_matches_independent_replay": runtime_v5_ids
        == tuple(replay_v5["lease_ids"]),
        "v5_policy_selects_expected_loss_shadow": selected_ids == runtime_v5_ids,
        "v4_frozen_choice_exact": mapped_v4 == expected_v4,
        "v5_frozen_choice_exact": mapped_v5 == expected_v5,
        "selector_choices_diverge": mapped_v4 != mapped_v5,
        "equal_physical_reclaim": int(
            runtime_v4["counterfactual"]["marginal_reclaimable_blocks"]
        )
        == int(runtime_v5["counterfactual"]["marginal_reclaimable_blocks"])
        == EXPECTED_RECLAIM_BLOCKS,
        "v5_expected_loss_lower": float(runtime_v5["critical_path_weight"])
        < float(runtime_v4["critical_path_weight"]),
        "v5_posterior_loss_lower": posterior_loss(mapped_v5)
        < posterior_loss(mapped_v4),
        "blocked_prediction_consistent": bool(target["prediction_consistent"]),
        "v5_policy_and_action_fence_observed": (
            probe["revocation_policy"] == "selective_episode_v5"
            and int(probe["episode_attempt_index"]) < ACTION_FENCE_ATTEMPTS
            and not bool(probe["progress_fallback_applied"])
            and not probe["revoked_lease_ids"]
            and int(probe["revoked_marginal_reclaimable_blocks"]) == 0
        ),
        "zero_action_counter_delta": all(
            int(action_counters.get(key, 0)) == 0
            for key in (
                "hard_admission_action_events",
                "hard_admission_action_leases",
                "hard_admission_action_reclaimed_blocks",
                "hard_admission_progress_fallback_events",
                "hard_admission_flip_admitted_after_revocation",
                "hard_admission_prediction_mismatches",
            )
        ),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "pressure_observations": len(observations),
        "qualifying_pressure_observations": len(targets),
        "target_probe": {
            "request_id": pressure_id,
            "attempt_id": probe["attempt_id"],
            "free_blocks_now": probe["counterfactual"]["free_blocks_now"],
            "full_required_blocks_now": probe["counterfactual"][
                "full_required_blocks_now"
            ],
            "required_reclaim_blocks": probe["required_reclaim_blocks"],
            "feasible_subsets": len(feasible),
            "v4_branch_ids": mapped_v4,
            "v5_branch_ids": mapped_v5,
            "v4_expected_loss_ms": float(runtime_v4["critical_path_weight"]),
            "v5_expected_loss_ms": float(runtime_v5["critical_path_weight"]),
            "v4_posterior_loss_ms": posterior_loss(mapped_v4),
            "v5_posterior_loss_ms": posterior_loss(mapped_v5),
            "v4_reclaimed_blocks": runtime_v4["counterfactual"][
                "marginal_reclaimable_blocks"
            ],
            "v5_reclaimed_blocks": runtime_v5["counterfactual"][
                "marginal_reclaimable_blocks"
            ],
            "revocation_applied": probe["revocation_applied"],
        },
    }


def preflight(output_root: Path) -> dict[str, Any]:
    import torch
    import vllm

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    branches = selected_pair()
    p4x_v4 = p4x.select_release(
        branches, P4X_CAPACITY_BLOCKS, "v4_cardinality_first"
    )
    p4x_v5 = p4x.select_release(
        branches, P4X_CAPACITY_BLOCKS, "online_expected_loss"
    )
    hashes = {
        str(path): _sha256(path) if path.is_file() else None
        for path in FROZEN_SHA256
    }
    adapter_params = CurrentVLLMContinuumAdapter().build_kv_params(
        program_id="p4y-preflight",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=PHYSICAL_TTL_MS,
        mode="p4y_preflight",
        prompt_tokens=512,
        trace_file="/tmp/p4y-preflight.jsonl",
        hard_lease_enabled=True,
        hard_lease_logical_ttl_ms=PHYSICAL_TTL_MS,
        hard_lease_event_time_enabled=True,
        hard_lease_initial_continuation_state="critical_pending",
        hard_lease_initial_continuation_latched=True,
        hard_lease_critical_path_weight=1.0,
        hard_admission_policy="selective_episode_v5",
        hard_admission_episode_min_attempts=ACTION_FENCE_ATTEMPTS,
        hard_admission_subset_limit=SUBSET_LIMIT,
        run_id="p4y-preflight",
        phase="p4y",
    )
    canonical_pair_ids = tuple(sorted({branch.workflow_id for branch in branches}))
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "runtime_vllm_exact": Path(vllm.__file__).resolve()
        == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        "model_available": MODEL_PATH.is_dir(),
        "frozen_inputs_present": all(path.is_file() for path in FROZEN_SHA256),
        "frozen_hashes_exact": all(
            hashes[str(path)] == expected
            for path, expected in FROZEN_SHA256.items()
        ),
        "canonical_pair_exact": canonical_pair_ids == PAIR_WORKFLOW_IDS,
        "six_lease_geometry_exact": len(branches) == 6
        and sum(branch.blocks for branch in branches)
        == EXPECTED_TOTAL_LEASE_BLOCKS,
        "p4x_v4_choice_exact": tuple(sorted(p4x_v4.lease_ids))
        == tuple(sorted(EXPECTED_SELECTIONS["v4_cardinality_first"])),
        "p4x_v5_choice_exact": tuple(sorted(p4x_v5.lease_ids))
        == tuple(sorted(EXPECTED_SELECTIONS["online_expected_loss"])),
        "equal_analytical_reclaim": p4x_v4.released_blocks
        == p4x_v5.released_blocks
        == EXPECTED_RECLAIM_BLOCKS,
        "v5_adapter_available": adapter_params["continuum_hard_admission_policy"]
        == "selective_episode_v5",
        "action_fence_exact": adapter_params[
            "continuum_hard_admission_episode_min_attempts"
        ]
        == ACTION_FENCE_ATTEMPTS,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "run_id": RUN_ID,
        "input_sha256": hashes,
        "claim_boundary": list(CLAIM_BOUNDARY),
    }


async def collect_gpu_session(
    trace_file: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch
    import vllm
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    branches = selected_pair()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, trust_remote_code=True, local_files_only=True
    )
    markers = ("Alpha", "Bravo", "Cobalt", "Delta", "Ember", "Fjord")
    prompts = {
        branch.lease_id: _make_exact_tokens(
            tokenizer,
            branch.blocks * ENGINE_GEOMETRY["block_size"],
            f"{marker} P4y independent branch context.",
        )
        for branch, marker in zip(branches, markers, strict=True)
    }
    pressure_prompt = _make_exact_tokens(
        tokenizer, PRESSURE_PROMPT_TOKENS, "Quartz P4y pressure request."
    )
    first_blocks = {
        tuple(prompt[: ENGINE_GEOMETRY["block_size"]])
        for prompt in (*prompts.values(), pressure_prompt)
    }
    if len(first_blocks) != len(prompts) + 1:
        raise RuntimeError("P4y prompts share a first physical KV block")

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=str(MODEL_PATH),
            tokenizer=str(MODEL_PATH),
            trust_remote_code=True,
            dtype=str(ENGINE_GEOMETRY["dtype"]),
            max_model_len=int(ENGINE_GEOMETRY["max_model_len"]),
            max_num_seqs=int(ENGINE_GEOMETRY["max_num_seqs"]),
            max_num_batched_tokens=int(
                ENGINE_GEOMETRY["max_num_batched_tokens"]
            ),
            gpu_memory_utilization=float(
                ENGINE_GEOMETRY["gpu_memory_utilization"]
            ),
            num_gpu_blocks_override=int(
                ENGINE_GEOMETRY["num_gpu_blocks_override"]
            ),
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
            seed=RANDOM_SEED,
        )
    )
    adapter = CurrentVLLMContinuumAdapter(
        block_size=int(ENGINE_GEOMETRY["block_size"])
    )
    plain = SamplingParams(max_tokens=1, temperature=0.0, seed=RANDOM_SEED)
    captures: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    terminal_updates: list[dict[str, Any]] = []
    pressure_completed = False
    reset_succeeded = False
    pressure_id = "p4y-pressure-0001"

    def sampling(
        *,
        program_id: str,
        program_order: int,
        prompt_tokens: int,
        ttl_ms: float,
        hard_lease: bool,
        weight: float,
        decision: dict[str, Any],
        total_turns: int,
    ) -> Any:
        params = adapter.build_kv_params(
            program_id=program_id,
            program_order=program_order,
            turn_index=0,
            total_turns=total_turns,
            tool_name="search",
            ttl_ms=ttl_ms,
            mode="p4y_online_expected_loss",
            prompt_tokens=prompt_tokens,
            trace_file=str(trace_file),
            ttl_decision=decision,
            hard_lease_enabled=hard_lease,
            hard_lease_arrival_max_ms=PHYSICAL_TTL_MS,
            hard_lease_logical_ttl_ms=(PHYSICAL_TTL_MS if hard_lease else None),
            hard_lease_event_time_enabled=hard_lease,
            hard_lease_initial_continuation_state=(
                "critical_pending" if hard_lease else "unresolved"
            ),
            hard_lease_initial_continuation_latched=hard_lease,
            hard_lease_critical_path_weight=weight,
            hard_admission_enabled=True,
            hard_admission_policy="selective_episode_v5",
            hard_admission_episode_min_attempts=ACTION_FENCE_ATTEMPTS,
            hard_admission_episode_min_blocked_ms=0.0,
            hard_admission_subset_limit=SUBSET_LIMIT,
            run_id=RUN_ID,
            phase=PHASE,
        )
        return SamplingParams(
            max_tokens=1,
            temperature=0.0,
            seed=RANDOM_SEED,
            extra_args={"kv_transfer_params": params},
        )

    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await _timed_generate(
            engine,
            plain,
            _make_exact_tokens(tokenizer, 64, "Warmup P4y."),
            "p4y-warmup",
        )
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        baseline = _hard_capture(await engine.get_kv_cache_snapshot())
        captures.append({"stage": "baseline", **baseline})

        for index, branch in enumerate(branches):
            program_id = f"p4y-{branch.lease_id}"
            signal = online_signal(branch)
            source_sampling = sampling(
                program_id=program_id,
                program_order=index,
                prompt_tokens=len(prompts[branch.lease_id]),
                ttl_ms=PHYSICAL_TTL_MS,
                hard_lease=True,
                weight=branch.expected_loss_ms,
                decision=signal,
                total_turns=2,
            )
            output, ttft_ms, wall_ms = await _timed_generate(
                engine,
                source_sampling,
                prompts[branch.lease_id],
                f"p4y-source-{index:02d}",
            )
            telemetry = _kv_params(output)
            lease_id = telemetry.get("continuum_hard_lease_id")
            if not isinstance(lease_id, str) or not lease_id:
                raise RuntimeError(f"source {branch.lease_id} returned no hard lease")
            source_rows.append(
                {
                    "branch_id": branch.lease_id,
                    "program_id": program_id,
                    "runtime_lease_id": lease_id,
                    "prompt_tokens": len(prompts[branch.lease_id]),
                    "online_signal": signal,
                    "ttft_ms": round(ttft_ms, 6),
                    "wall_ms": round(wall_ms, 6),
                }
            )

        after_sources = _hard_capture(await engine.get_kv_cache_snapshot())
        captures.append({"stage": "after_sources", **after_sources})
        pressure_sampling = sampling(
            program_id="p4y-pressure",
            program_order=len(branches),
            prompt_tokens=len(pressure_prompt),
            ttl_ms=0.0,
            hard_lease=False,
            weight=0.0,
            decision={"source": "p4y_fixed_physical_pressure"},
            total_turns=1,
        )
        pressure_task = asyncio.create_task(
            _timed_generate(
                engine,
                pressure_sampling,
                pressure_prompt,
                pressure_id,
            )
        )
        deadline = time.monotonic() + POLL_TIMEOUT_S
        target_seen = False
        while time.monotonic() < deadline and not target_seen:
            await asyncio.sleep(0.005)
            capture = _hard_capture(await engine.get_kv_cache_snapshot())
            captures.append({"stage": "pressure_poll", **capture})
            target_seen = any(
                _request_matches(pressure_id, str(row["probe"]["request_id"]))
                and row["actual_outcome"] == "kv_blocked"
                and bool(row["probe"]["counterfactual"]["kv_admission_flip"])
                and bool(row["probe"]["subset_enumeration_complete"])
                for row in capture["admission_observations"]
            )

        for source in source_rows:
            terminal_updates.append(
                dict(
                    await engine.update_continuation_lease_state(
                        RUN_ID,
                        PHASE,
                        str(source["program_id"]),
                        1,
                        "terminal_confirmed",
                        time.monotonic(),
                        0.0,
                    )
                )
            )
        await asyncio.wait_for(pressure_task, timeout=15.0)
        pressure_completed = True
        after_pressure = _hard_capture(await engine.get_kv_cache_snapshot())
        captures.append({"stage": "after_pressure", **after_pressure})
        reset_succeeded = bool(await engine.reset_prefix_cache())
        post_reset = _hard_capture(await engine.get_kv_cache_snapshot())
        captures.append({"stage": "post_reset", **post_reset})
    finally:
        engine.shutdown()
        gc.collect()

    lease_to_branch = {
        str(source["runtime_lease_id"]): str(source["branch_id"])
        for source in source_rows
    }
    session = {
        "pressure_request_id": pressure_id,
        "pressure_prompt_tokens": len(pressure_prompt),
        "sources": source_rows,
        "lease_to_branch": lease_to_branch,
        "terminal_updates": terminal_updates,
        "pressure_completed": pressure_completed,
        "reset_succeeded": reset_succeeded,
        "baseline": baseline,
        "after_sources": after_sources,
        "post_reset": post_reset,
        "captures": captures,
        "counter_delta": _counter_delta(baseline, post_reset),
    }
    properties = torch.cuda.get_device_properties(0)
    environment = {
        "python_version": platform.python_version(),
        "python_executable": os.path.realpath(sys.executable),
        "vllm_version": vllm.__version__,
        "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
        "engine_geometry": dict(ENGINE_GEOMETRY),
    }
    return session, environment


def execute(output_root: Path, command: str) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    run_dir.mkdir(parents=True)
    trace_file = run_dir / "raw/hard_runtime_trace.jsonl"
    started = datetime.now(UTC)
    branches = selected_pair()
    session, environment = asyncio.run(collect_gpu_session(trace_file))
    analysis = analyze_session(session, branches)
    status = (
        "GO_P4Y_INTEGRATE_V5_REAL_BRANCHING_WORKFLOW"
        if analysis["passed"]
        else "HOLD_P4Y_PHYSICAL_ONLINE_SELECTOR"
    )
    result = {
        "schema_version": "ml_ttl_p4y_physical_online_selector_result_v1",
        "experiment_id": "p4y_physical_online_selector",
        "run_id": RUN_ID,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "claim_boundary": list(CLAIM_BOUNDARY),
        "branches": [asdict(branch) for branch in branches],
        "analysis": analysis,
        "decision": {
            "status": status,
            "passed": bool(analysis["passed"]),
            "next_step": (
                "Integrate v5 into a real branching workflow with online branch "
                "state and run paired performance experiments."
                if analysis["passed"]
                else "Inspect the captured physical geometry before changing "
                "the selector or workload."
            ),
        },
        "environment": environment,
    }
    resolved = {
        "schema_version": "ml_ttl_p4y_physical_online_selector_config_v1",
        "run_id": RUN_ID,
        "phase": PHASE,
        "pair_workflow_ids": list(PAIR_WORKFLOW_IDS),
        "p4x_capacity_blocks": P4X_CAPACITY_BLOCKS,
        "expected_total_lease_blocks": EXPECTED_TOTAL_LEASE_BLOCKS,
        "expected_reclaim_blocks": EXPECTED_RECLAIM_BLOCKS,
        "pressure_prompt_tokens": PRESSURE_PROMPT_TOKENS,
        "physical_ttl_ms": PHYSICAL_TTL_MS,
        "subset_limit": SUBSET_LIMIT,
        "action_fence_attempts": ACTION_FENCE_ATTEMPTS,
        "engine_geometry": dict(ENGINE_GEOMETRY),
        "model_path": str(MODEL_PATH),
        "frozen_sha256": {str(path): value for path, value in FROZEN_SHA256.items()},
        "claim_boundary": list(CLAIM_BOUNDARY),
    }
    _write_json(run_dir / "config/resolved.json", resolved)
    _write_jsonl(run_dir / "raw/session.jsonl", (session,))
    _write_json(run_dir / "summary/result.json", result)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    manifest = {
        str(path.relative_to(run_dir)): _sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    _write_json(run_dir / "hashes/manifest.json", manifest)
    return run_dir, result


def reanalyze_existing(
    output_root: Path, command: str
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    result_path = run_dir / "summary/result.json"
    session_path = run_dir / "raw/session.jsonl"
    if not result_path.is_file() or not session_path.is_file():
        raise FileNotFoundError(
            "P4y reanalysis requires the existing result and session"
        )
    session_lines = [
        line for line in session_path.read_text(encoding="utf-8").splitlines() if line
    ]
    if len(session_lines) != 1:
        raise ValueError("P4y reanalysis requires exactly one physical session")
    session = json.loads(session_lines[0])
    result = json.loads(result_path.read_text(encoding="utf-8"))
    previous_decision = dict(result["decision"])
    analysis = analyze_session(session, selected_pair())
    status = (
        "GO_P4Y_INTEGRATE_V5_REAL_BRANCHING_WORKFLOW"
        if analysis["passed"]
        else "HOLD_P4Y_PHYSICAL_ONLINE_SELECTOR"
    )
    result.update(
        {
            "analysis": analysis,
            "decision": {
                "status": status,
                "passed": bool(analysis["passed"]),
                "next_step": (
                    "Integrate v5 into a real branching workflow with online "
                    "branch state and run paired performance experiments."
                    if analysis["passed"]
                    else "Inspect the captured physical geometry before "
                    "changing the selector or workload."
                ),
            },
            "offline_reanalysis": {
                "reanalyzed_at": datetime.now(UTC).isoformat(),
                "reason": (
                    "Associate the engine-appended request suffix with the "
                    "frozen logical pressure request ID."
                ),
                "gpu_rerun": False,
                "previous_decision": previous_decision,
            },
        }
    )
    _write_json(result_path, result)
    command_path = run_dir / "logs/command.txt"
    with command_path.open("a", encoding="utf-8") as handle:
        handle.write(f"offline_reanalysis: {command}\n")
    manifest = {
        str(path.relative_to(run_dir)): _sha256(path)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    _write_json(run_dir / "hashes/manifest.json", manifest)
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reanalyze-existing", action="store_true")
    args = parser.parse_args()
    if args.execute and args.reanalyze_existing:
        parser.error("--execute and --reanalyze-existing are mutually exclusive")
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    if args.reanalyze_existing:
        run_dir, result = reanalyze_existing(args.output_root, command)
        print(f"run_dir={run_dir}")
        print(f"status={result['decision']['status']}")
        return
    check = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    run_dir, result = execute(args.output_root, command)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
