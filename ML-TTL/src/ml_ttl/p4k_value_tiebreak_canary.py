"""Run the P4k overload canary for a logical-TTL victim tie-break."""

from __future__ import annotations

import argparse
import asyncio
import copy
import inspect
import json
import shlex
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = WORKSPACE_ROOT / "third_party/vllm"
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl import p4e_event_time_selective_canary as p4e  # noqa: E402
from ml_ttl import p4h_fresh_three_load_continuum as p4h  # noqa: E402
from ml_ttl import p4j_subset_limit4_canary as p4j  # noqa: E402

RUN_ID = "p4k_20260802_qwen3_8b_single_4090_value_tiebreak_canary_v1"
P4J_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u/p4j_20260802_qwen3_8b_single_4090_subset_limit4_canary_v1"
)
P4J_RESULT = P4J_RUN_DIR / "summary/result.json"
P4J_MANIFEST = P4J_RUN_DIR / "hashes/manifest.json"
P4J_SOURCE_MANIFEST = P4J_RUN_DIR / "hashes/source_manifest.after.json"
P4J_RESULT_SHA256 = (
    "6fbc1546134daea7a5cd9fb1b1c26de01de06d6f32ae6ca062086aa4f8598de7"
)
P4J_MANIFEST_SHA256 = (
    "376559bc4b57f7a483c89876a374242e00207b711c61a1435cdf44c8d176726a"
)
P4J_SOURCE_MANIFEST_SHA256 = (
    "8c8f595b649257719241f2b5efa44ea4013a7a69ae9335d8d5901528a87909e4"
)
ALLOWED_PARENT_SOURCE_DRIFT = (
    WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py",
    WORKSPACE_ROOT / "offload/tests/test_current_continuum_adapter.py",
)

LEGACY_ARM = "event_grace_selective_v2_legacy_limit4"
VALUE_ARM = "event_grace_selective_v3_ttl_value_limit4"
ARMS = (LEGACY_ARM, VALUE_ARM)
ARM_POLICIES = {
    LEGACY_ARM: "selective_episode_v2",
    VALUE_ARM: "selective_episode_v3",
}
ARM_SUBSET_LIMITS = {arm: 4 for arm in ARMS}
LOAD_LEVELS = (
    {"name": "overload_3p8", "interarrival_ms": 1000.0 / 3.8},
)
REPEATS = 6
EXPECTED_SESSIONS = len(ARMS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15
EXPECTED_HARD_SOURCES_PER_SESSION = 24
COLLECTION_SEED = 2026080281
WORKFLOW_SHIFT = 13

CLAIM_BOUNDARY = (
    (
        "P4k is a targeted same-M-P-workflow development canary after P4j; "
        "its primary independent units are six paired session blocks."
    ),
    (
        "Both arms enumerate exact subsets through four leases and compute "
        "both legacy and logical-TTL-value shadow decisions."
    ),
    (
        "The configured intervention changes only the executed equal-capacity "
        "tie-break from selective_episode_v2 to selective_episode_v3."
    ),
    (
        "The value proxy is assigned logical TTL multiplied by retained tokens; "
        "it contains no fitted child probability or critical-path weight."
    ),
    (
        "All repeats use the pressure-targeted workflow rotation 13 with paired "
        "and balanced AB/BA arm order."
    ),
    (
        "The current v2 baseline includes value-shadow computation, so absolute "
        "latency is compared only within P4k."
    ),
    (
        "A successful canary freezes the value tie-break for a later disjoint-"
        "workflow replication and does not establish a paper performance claim."
    ),
)


def _base_config_paths() -> tuple[Path, ...]:
    overlay_path = Path(p4e.BASE_CONFIG)
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    paths = [overlay_path]
    parent_path_raw = overlay.get("parent_config_path")
    if parent_path_raw:
        parent_path = Path(parent_path_raw)
        paths.append(parent_path)
        parent = json.loads(parent_path.read_text(encoding="utf-8"))
        base_path_raw = parent.get("base_config_path")
    else:
        base_path_raw = overlay.get("base_config_path")
    if not base_path_raw:
        raise ValueError("P4k base configuration chain is incomplete")
    paths.append(Path(base_path_raw))
    return tuple(paths)


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4k_value_tiebreak_canary.py",
                P4J_RESULT,
                P4J_MANIFEST,
                P4J_SOURCE_MANIFEST,
                *p4j._source_paths(),
            )
        )
    )


def _manifest_valid(run_dir: Path, manifest_path: Path) -> bool:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return len(manifest) == 11 and all(
        (run_dir / relative_path).is_file()
        and p4b._sha256(run_dir / relative_path) == digest
        for relative_path, digest in manifest.items()
    )


def _parent_source_drift() -> dict[str, dict[str, str | None]]:
    manifest = json.loads(P4J_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    drift: dict[str, dict[str, str | None]] = {}
    for raw_path, expected in manifest.items():
        path = Path(raw_path)
        current = p4b._sha256(path) if path.is_file() else None
        if current != expected:
            drift[str(path)] = {"parent_sha256": expected, "current_sha256": current}
    return drift


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _lease_hindsight_context(
    run_dir: Path,
    arm: str,
) -> dict[str, Any]:
    sessions = _read_jsonl(run_dir / "raw/sessions.jsonl")
    lease_rows = _read_jsonl(run_dir / "raw/hard_lease_trace.jsonl")
    lease_program: dict[str, str] = {}
    lease_slots: dict[str, set[int]] = {}
    for row in lease_rows:
        if row.get("capture_arm") != arm or row.get("event_type") != "acquired":
            continue
        lease_id = str(row["lease_id"])
        lease_program.setdefault(lease_id, str(row["workflow_id"]))
        lease_slots.setdefault(lease_id, set()).add(int(row["physical_slot"]))

    needed_programs: set[str] = set()
    lease_ttl_ms: dict[str, float] = {}
    for session in sessions:
        if session["arm"] != arm:
            continue
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                program_id = (
                    f"e1t-{session['session_id']}-{workflow['workflow_id']}"
                    f"-agent-{int(agent['agent_index'])}"
                )
                lease_id = agent.get("load_hard_lease_id")
                if lease_id:
                    lease_ttl_ms[str(lease_id)] = float(agent["model_ttl_ms"])
                if bool(agent["continuation_requested"]):
                    needed_programs.add(program_id)
    return {
        "lease_program": lease_program,
        "lease_tokens": {
            lease_id: 16 * len(slots) for lease_id, slots in lease_slots.items()
        },
        "lease_ttl_ms": lease_ttl_ms,
        "needed_programs": needed_programs,
    }


def _legacy_subset_key(subset: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(subset["arrived_lease_count"]),
        int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
        int(subset["retained_tokens"]),
        len(subset["lease_ids"]),
        tuple(str(value) for value in subset["lease_ids"]),
    )


def _ttl_subset_key(subset: dict[str, Any]) -> tuple[Any, ...]:
    value = subset.get("logical_ttl_token_ms")
    if value is None:
        raise ValueError("subset has no logical TTL value")
    return (
        int(subset["arrived_lease_count"]),
        int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
        float(value),
        int(subset["retained_tokens"]),
        len(subset["lease_ids"]),
        tuple(str(item) for item in subset["lease_ids"]),
    )


def _parent_conformance() -> dict[str, Any]:
    arm = p4j.LIMIT4_ARM
    context = _lease_hindsight_context(P4J_RUN_DIR, arm)
    lease_program = context["lease_program"]
    lease_tokens = context["lease_tokens"]
    lease_ttl_ms = context["lease_ttl_ms"]
    needed_programs = context["needed_programs"]

    def reuse_loss(lease_ids: tuple[str, ...]) -> int:
        return sum(
            int(lease_tokens.get(lease_id, 0))
            for lease_id in lease_ids
            if lease_program.get(lease_id) in needed_programs
        )

    def ttl_value(lease_ids: tuple[str, ...]) -> float:
        return sum(
            float(lease_ttl_ms.get(lease_id, 0.0))
            * int(lease_tokens.get(lease_id, 0))
            for lease_id in lease_ids
        )

    actions = [
        row
        for row in _read_jsonl(P4J_RUN_DIR / "raw/hard_admission_trace.jsonl")
        if row.get("capture_arm") == arm
        and bool(row["probe"]["revocation_applied"])
        and bool(row["probe"]["subset_enumeration_complete"])
    ]
    totals = {
        "runtime_reuse_loss_tokens": 0,
        "value_reuse_loss_tokens": 0,
        "oracle_reuse_loss_tokens": 0,
        "runtime_reclaimed_blocks": 0,
        "value_reclaimed_blocks": 0,
        "runtime_released_leases": 0,
        "value_released_leases": 0,
    }
    legacy_replay_matches = 0
    value_changed_actions = 0
    value_strictly_better_actions = 0
    same_cost_changed_actions = 0
    involved_lease_ids: set[str] = set()
    for row in actions:
        probe = row["probe"]
        feasible = [
            subset
            for subset in probe["subset_counterfactuals"]
            if bool(subset["counterfactual"]["kv_admission_flip"])
        ]
        for subset in feasible:
            ids = tuple(str(value) for value in subset["lease_ids"])
            subset["logical_ttl_token_ms"] = ttl_value(ids)
        runtime_ids = tuple(str(value) for value in probe["revoked_lease_ids"])
        runtime = next(
            subset
            for subset in feasible
            if tuple(str(value) for value in subset["lease_ids"]) == runtime_ids
        )
        legacy = min(feasible, key=_legacy_subset_key)
        value = min(feasible, key=_ttl_subset_key)
        oracle = min(
            feasible,
            key=lambda subset: (
                reuse_loss(tuple(str(item) for item in subset["lease_ids"])),
                int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
                len(subset["lease_ids"]),
                tuple(str(item) for item in subset["lease_ids"]),
            ),
        )
        legacy_ids = tuple(str(item) for item in legacy["lease_ids"])
        value_ids = tuple(str(item) for item in value["lease_ids"])
        oracle_ids = tuple(str(item) for item in oracle["lease_ids"])
        involved_lease_ids.update(str(value) for value in probe["lease_ids"])
        legacy_replay_matches += legacy_ids == runtime_ids
        if value_ids != runtime_ids:
            value_changed_actions += 1
            runtime_loss = reuse_loss(runtime_ids)
            value_loss = reuse_loss(value_ids)
            value_strictly_better_actions += value_loss < runtime_loss
            same_cost_changed_actions += (
                int(runtime["arrived_lease_count"])
                == int(value["arrived_lease_count"])
                and int(runtime["counterfactual"]["marginal_reclaimable_blocks"])
                == int(value["counterfactual"]["marginal_reclaimable_blocks"])
                and int(runtime["retained_tokens"])
                == int(value["retained_tokens"])
            )
        totals["runtime_reuse_loss_tokens"] += reuse_loss(runtime_ids)
        totals["value_reuse_loss_tokens"] += reuse_loss(value_ids)
        totals["oracle_reuse_loss_tokens"] += reuse_loss(oracle_ids)
        totals["runtime_reclaimed_blocks"] += int(
            runtime["counterfactual"]["marginal_reclaimable_blocks"]
        )
        totals["value_reclaimed_blocks"] += int(
            value["counterfactual"]["marginal_reclaimable_blocks"]
        )
        totals["runtime_released_leases"] += len(runtime_ids)
        totals["value_released_leases"] += len(value_ids)

    ttl_mapped = {
        lease_id
        for lease_id in involved_lease_ids
        if lease_id in lease_ttl_ms and lease_id in lease_tokens
    }
    metrics = {
        "exact_action_count": len(actions),
        "legacy_replay_match_count": legacy_replay_matches,
        "value_changed_action_count": value_changed_actions,
        "value_strictly_better_action_count": value_strictly_better_actions,
        "same_cost_changed_action_count": same_cost_changed_actions,
        "involved_lease_count": len(involved_lease_ids),
        "ttl_mapped_lease_count": len(ttl_mapped),
        **totals,
    }
    checks = {
        "exact_actions_27": metrics["exact_action_count"] == 27,
        "legacy_replay_exact": metrics["legacy_replay_match_count"] == 27,
        "value_changes_two_actions": metrics["value_changed_action_count"] == 2,
        "both_changes_same_cost": metrics["same_cost_changed_action_count"] == 2,
        "both_changes_reduce_hindsight_loss": (
            metrics["value_strictly_better_action_count"] == 2
        ),
        "ttl_mapping_complete": (
            metrics["involved_lease_count"]
            == metrics["ttl_mapped_lease_count"]
            == 46
        ),
        "runtime_reuse_loss_frozen": (
            metrics["runtime_reuse_loss_tokens"] == 27648
        ),
        "value_reuse_loss_matches_oracle": (
            metrics["value_reuse_loss_tokens"]
            == metrics["oracle_reuse_loss_tokens"]
            == 25600
        ),
        "reclaim_unchanged": (
            metrics["runtime_reclaimed_blocks"]
            == metrics["value_reclaimed_blocks"]
            == 2034
        ),
        "released_leases_unchanged": (
            metrics["runtime_released_leases"]
            == metrics["value_released_leases"]
            == 28
        ),
    }
    return {"passed": all(checks.values()), "checks": checks, "metrics": metrics}


def _adapter_accepts_v3() -> bool:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    params = CurrentVLLMContinuumAdapter().build_kv_params(
        program_id="p4k-preflight",
        program_order=0,
        turn_index=0,
        total_turns=2,
        tool_name="search",
        ttl_ms=250.0,
        mode="p4k_preflight",
        prompt_tokens=1024,
        trace_file="/tmp/p4k-preflight.jsonl",
        hard_lease_enabled=True,
        hard_lease_logical_ttl_ms=20.0,
        hard_admission_policy="selective_episode_v3",
        hard_admission_subset_limit=4,
        run_id="p4k-preflight",
        phase="p4k",
    )
    return params["continuum_hard_admission_policy"] == "selective_episode_v3"


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    import vllm

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = p4h.prospective_config()
    predictions, event_denominator = p4h.frozen_gate_population()
    workflows = p4h.select_workflows(config, predictions)
    parent = json.loads(P4J_RESULT.read_text(encoding="utf-8"))
    source_paths = _source_paths()
    parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    parent_drift = _parent_source_drift()
    allowed_drift = {str(path) for path in ALLOWED_PARENT_SOURCE_DRIFT}
    conformance = _parent_conformance()
    parent_signals = parent["decision"]["signal_checks"]
    parent_mechanism_keys = (
        "limit4_fallback_eliminated",
        "limit4_actions_exercised",
        "limit4_all_actions_exact",
        "limit4_same_step_admission",
        "limit4_four_lease_flip_exposed",
        "limit4_four_lease_enumeration_exact",
        "limit4_four_lease_actions_exercised",
        "limit4_four_lease_actions_exact",
        "limit4_four_lease_actions_strict_subset",
        "limit4_four_lease_avoids_full_release_blocks",
        "limit4_four_lease_same_step_admission",
    )
    selected_ids = tuple(str(row["workflow_id"]) for row in workflows)
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "runtime_vllm_matches": Path(vllm.__file__).resolve() == expected_vllm,
        "p4j_result_frozen": p4b._sha256(P4J_RESULT) == P4J_RESULT_SHA256,
        "p4j_manifest_frozen": (
            p4b._sha256(P4J_MANIFEST) == P4J_MANIFEST_SHA256
        ),
        "p4j_source_manifest_frozen": (
            p4b._sha256(P4J_SOURCE_MANIFEST) == P4J_SOURCE_MANIFEST_SHA256
        ),
        "p4j_manifest_exact": _manifest_valid(P4J_RUN_DIR, P4J_MANIFEST),
        "p4j_source_drift_scoped": set(parent_drift) == allowed_drift,
        "p4j_parent_integrity_and_local_mechanism": (
            parent["decision"]["status"] == "HOLD_P4J_PERFORMANCE_GUARDRAIL"
            and bool(parent["decision"]["integrity_passed"])
            and all(bool(value) for value in parent["artifact_checks"].values())
            and all(bool(parent_signals[key]) for key in parent_mechanism_keys)
        ),
        "p4j_parent_conformance_signal": bool(conformance["passed"]),
        "population_reproduced": (
            event_denominator == 1944 and len(predictions) == 208
        ),
        "selected_workflows_match_parent": (
            selected_ids == p4h.EXPECTED_WORKFLOW_IDS
            and selected_ids
            == tuple(parent["summary"]["selection"]["workflow_ids"])
        ),
        "shared_mechanism_constants_frozen": (
            p4e.INGRESS_GRACE_MS == 250.0
            and p4e.POST_ARRIVAL_CAP_MS == 1000.0
            and p4e.EPISODE_MIN_ATTEMPTS == 2
            and p4e.EPISODE_MIN_BLOCKED_MS == 0.0
        ),
        "adapter_surface_complete": _adapter_accepts_v3()
        and all(
            name in parameters
            for name in (
                "continuum_program_priority_enabled",
                "hard_admission_policy",
                "hard_admission_subset_limit",
                "hard_lease_event_time_enabled",
            )
        ),
        "source_manifest_hashable": bool(source_paths)
        and all(
            path.is_file() and len(p4b._sha256(path)) == 64
            for path in source_paths
        ),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "parent_run_id": parent["run_id"],
            "arms": list(ARMS),
            "arm_policies": ARM_POLICIES,
            "arm_subset_limits": ARM_SUBSET_LIMITS,
            "load_levels": [dict(row) for row in LOAD_LEVELS],
            "repeats": REPEATS,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selected_workflow_ids": list(selected_ids),
            "parent_source_drift": parent_drift,
            "parent_conformance": conformance,
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
        predictions,
    )


def arm_order(_load_index: int, repeat_index: int) -> tuple[str, ...]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4k matrix")
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def workflow_order(
    workflows: list[dict[str, Any]],
    _load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4k matrix")
    return workflows[WORKFLOW_SHIFT:] + workflows[:WORKFLOW_SHIFT]


def workflow_shift(repeat_index: int) -> int:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4k matrix")
    return WORKFLOW_SHIFT


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm not in ARMS:
        raise ValueError(f"unsupported P4k arm: {arm}")
    return [float(value) for value in spec["gated_conditional_ttls_ms"]]


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = copy.deepcopy(base_config)
    config["measurement"] = {
        **config["measurement"],
        "arms": list(ARMS),
        "load_levels": [dict(row) for row in LOAD_LEVELS],
        "repeats": REPEATS,
        "expected_sessions": EXPECTED_SESSIONS,
        "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
        "session_timeout_s": 180,
        "seed": COLLECTION_SEED,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_workflow_order = e1t.workflow_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}
    program_orders: dict[str, int] = {}

    def runtime_ttls(spec: dict[str, Any], arm: str) -> list[float]:
        return ttl_values(spec, arm)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter,
        **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        subset_limit = ARM_SUBSET_LIMITS.get(arm)
        if subset_limit is None:
            raise ValueError(f"unsupported P4k arm: {arm}")
        admission_policy = ARM_POLICIES[arm]
        if program_id not in program_orders:
            program_orders[program_id] = len(program_orders)
        program_order_value = program_orders[program_id]
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4k_value_tiebreak_canary",
                "controller_arm": arm,
                "program_order": program_order_value,
                "hindsight_reuse_filter": False,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "admission_scope": "all_requests",
                "arrival_process": "prospective_open_loop",
                "continuum_v6_mode_enabled": False,
                "physical_ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "hard_admission_policy": admission_policy,
                "hard_admission_subset_limit": subset_limit,
                "overflow_progress_fallback": True,
                "event_time_enabled": True,
            }
        )
        kwargs.update(
            {
                "program_order": program_order_value,
                "continuum_program_priority_enabled": True,
                "arrival_claim_enabled": False,
                "continuum_v6_mode_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": admission_policy,
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": (
                    p4e.EPISODE_MIN_BLOCKED_MS
                ),
                "hard_admission_subset_limit": subset_limit,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4k_value_tiebreak_canary",
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_logical_ttl = protected_program_ttls.get(program_id)
        if retained_logical_ttl is not None:
            decision.update(
                {
                    "source_model_ttl_ms": retained_logical_ttl,
                    "physical_source_ttl_ms": p4e.INGRESS_GRACE_MS,
                }
            )
            kwargs.update(
                {
                    "ttl_ms": p4e.INGRESS_GRACE_MS,
                    "ttl_decision": decision,
                    "hard_lease_enabled": True,
                    "hard_lease_arrival_max_ms": p4e.POST_ARRIVAL_CAP_MS,
                    "hard_lease_logical_ttl_ms": retained_logical_ttl,
                    "hard_lease_event_time_enabled": True,
                }
            )
        return original_build(self, **kwargs)

    e1t.ARMS = ARMS
    e1t.ttl_values = runtime_ttls
    e1t.arm_order = arm_order
    e1t.workflow_order = workflow_order
    CurrentVLLMContinuumAdapter.build_kv_params = build_kv_params
    try:
        sessions, environment = await e1t.collect_gpu_sessions(config, workflows)
    finally:
        CurrentVLLMContinuumAdapter.build_kv_params = original_build
        e1t.workflow_order = original_workflow_order
        e1t.arm_order = original_arm_order
        e1t.ttl_values = original_ttl_values
        e1t.ARMS = original_arms

    for session in sessions:
        repeat_index = int(session["repeat_index"])
        session.update(
            {
                "p4k_arm_order_id": ">".join(arm_order(0, repeat_index)),
                "p4k_workflow_shift": workflow_shift(repeat_index),
                "p4k_subset_limit": ARM_SUBSET_LIMITS[str(session["arm"])],
                "p4k_admission_policy": ARM_POLICIES[str(session["arm"])],
            }
        )
    environment.update(
        {
            "p4k_arms": list(ARMS),
            "p4k_arm_policies": ARM_POLICIES,
            "p4k_arm_subset_limits": ARM_SUBSET_LIMITS,
            "p4k_load_levels": [dict(row) for row in LOAD_LEVELS],
            "p4k_repeats": REPEATS,
            "p4k_collection_seed": COLLECTION_SEED,
            "p4k_program_count": len(program_orders),
            "p4k_program_order_unique": len(program_orders)
            == len(set(program_orders.values())),
        }
    )
    return sessions, environment


def _comparison_rows(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {
        (int(session["repeat_index"]), str(session["arm"])): session
        for session in sessions
    }
    rows: list[dict[str, Any]] = []
    for repeat_index in range(REPEATS):
        candidate = lookup[(repeat_index, VALUE_ARM)]
        baseline = lookup[(repeat_index, LEGACY_ARM)]
        rows.append(
            {
                "repeat_index": repeat_index,
                "candidate": VALUE_ARM,
                "baseline": LEGACY_ARM,
                "workflow_order_matched": (
                    candidate["workflow_order"] == baseline["workflow_order"]
                ),
                **p4b._comparison(
                    p4e._cell([candidate]),
                    p4e._cell([baseline]),
                ),
            }
        )
    return rows


def _order_integrity(
    sessions: list[dict[str, Any]], workflows: list[dict[str, Any]]
) -> dict[str, bool]:
    expected_ids = {str(row["workflow_id"]) for row in workflows}
    keys = {
        (int(session["repeat_index"]), str(session["arm"]))
        for session in sessions
    }
    expected_keys = {
        (repeat_index, arm)
        for repeat_index in range(REPEATS)
        for arm in ARMS
    }
    positions = {arm: Counter() for arm in ARMS}
    paired = True
    shifts = True
    actual_arm_orders = True
    actual_arm_positions = True
    exact_workflow_orders = True
    for repeat_index in range(REPEATS):
        selected = [
            session
            for session in sessions
            if int(session["repeat_index"]) == repeat_index
        ]
        expected_arm_order = arm_order(0, repeat_index)
        expected_workflow_order = tuple(
            str(row["workflow_id"])
            for row in workflow_order(workflows, 0, repeat_index)
        )
        paired = paired and len(
            {tuple(session["workflow_order"]) for session in selected}
        ) == 1
        actual_arm_orders = actual_arm_orders and all(
            tuple(session["arm_order"]) == expected_arm_order
            for session in selected
        )
        actual_arm_positions = actual_arm_positions and all(
            int(session["arm_order_index"])
            == expected_arm_order.index(str(session["arm"]))
            for session in selected
        )
        exact_workflow_orders = exact_workflow_orders and all(
            tuple(str(value) for value in session["workflow_order"])
            == expected_workflow_order
            for session in selected
        )
        expected_shift = workflow_shift(repeat_index)
        shifts = shifts and all(
            int(session["p4k_workflow_shift"]) == expected_shift
            for session in selected
        )
        for session in selected:
            positions[str(session["arm"])][
                int(session["arm_order_index"])
            ] += 1
    return {
        "matrix_complete_and_unique": len(keys) == EXPECTED_SESSIONS
        and keys == expected_keys,
        "workflow_population_complete": all(
            len(session["workflow_rows"]) == 15
            and {
                str(row["workflow_id"]) for row in session["workflow_rows"]
            }
            == expected_ids
            for session in sessions
        ),
        "paired_workflow_order_matched": paired,
        "actual_arm_orders_match_frozen": actual_arm_orders,
        "actual_arm_positions_match_frozen": actual_arm_positions,
        "actual_workflow_orders_match_frozen": exact_workflow_orders,
        "arm_position_balanced": all(
            positions[arm] == Counter({0: 3, 1: 3}) for arm in ARMS
        ),
        "targeted_shift13_reproduced": shifts,
    }


def _action_efficiency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    actions = [row for row in rows if bool(row["probe"]["revocation_applied"])]
    fallbacks = [
        row
        for row in actions
        if bool(row["probe"].get("progress_fallback_applied"))
    ]
    four_lease_flip_probes = [
        row
        for row in rows
        if len(row["probe"]["lease_ids"]) == 4
        and bool(row["probe"]["counterfactual"]["kv_admission_flip"])
    ]
    four_lease_actions = [
        row
        for row in four_lease_flip_probes
        if bool(row["probe"]["revocation_applied"])
    ]

    def deficit(row: dict[str, Any]) -> int:
        counterfactual = row["probe"]["counterfactual"]
        return max(
            0,
            int(counterfactual["full_required_blocks_now"])
            - int(counterfactual["full_available_blocks_now"]),
            int(counterfactual["step_required_blocks_now"])
            - int(counterfactual["step_available_blocks_now"]),
        )

    reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in actions
    )
    required = sum(deficit(row) for row in actions)
    fallback_reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in fallbacks
    )
    fallback_required = sum(deficit(row) for row in fallbacks)
    four_reclaimed = sum(
        int(row["probe"]["revoked_marginal_reclaimable_blocks"])
        for row in four_lease_actions
    )
    four_required = sum(deficit(row) for row in four_lease_actions)
    four_full_release_blocks = sum(
        int(row["probe"]["counterfactual"]["marginal_reclaimable_blocks"])
        for row in four_lease_actions
    )
    four_exact_actions = [
        row
        for row in four_lease_actions
        if bool(row["probe"]["subset_enumeration_complete"])
        and len(row["probe"]["subset_counterfactuals"]) == 15
        and tuple(row["probe"]["selected_subset_lease_ids"])
        == tuple(row["probe"]["revoked_lease_ids"])
        and not bool(row["probe"].get("progress_fallback_applied"))
    ]
    four_strict_subset_actions = [
        row
        for row in four_exact_actions
        if 0 < len(row["probe"]["revoked_lease_ids"]) < 4
    ]
    return {
        "action_count": len(actions),
        "action_lease_count": sum(
            len(row["probe"]["revoked_lease_ids"]) for row in actions
        ),
        "reclaimed_blocks": reclaimed,
        "required_deficit_blocks": required,
        "reclaimed_blocks_per_action": (
            round(reclaimed / len(actions), 6) if actions else None
        ),
        "fallback_action_count": len(fallbacks),
        "fallback_reclaimed_blocks": fallback_reclaimed,
        "fallback_required_deficit_blocks": fallback_required,
        "fallback_repeat_indices": sorted(
            {int(row["capture_repeat_index"]) for row in fallbacks}
        ),
        "four_lease_flip_probe_count": len(four_lease_flip_probes),
        "four_lease_flip_repeat_indices": sorted(
            {
                int(row["capture_repeat_index"])
                for row in four_lease_flip_probes
            }
        ),
        "four_lease_flip_all_enumerated_15": bool(four_lease_flip_probes)
        and all(
            bool(row["probe"]["subset_enumeration_complete"])
            and len(row["probe"]["subset_counterfactuals"]) == 15
            and row["probe"]["selection_scope"]
            == (
                "exact_subsets_up_to_4_with_value_tiebreak_and_"
                "full_release_progress_fallback"
                if row["probe"]["revocation_policy"] == "selective_episode_v3"
                else "exact_subsets_up_to_4_with_full_release_progress_fallback"
            )
            for row in four_lease_flip_probes
        ),
        "four_lease_action_count": len(four_lease_actions),
        "four_lease_action_repeat_indices": sorted(
            {
                int(row["capture_repeat_index"])
                for row in four_lease_actions
            }
        ),
        "four_lease_exact_action_count": len(four_exact_actions),
        "four_lease_strict_subset_action_count": len(
            four_strict_subset_actions
        ),
        "four_lease_full_release_action_count": sum(
            len(row["probe"]["revoked_lease_ids"]) == 4
            for row in four_lease_actions
        ),
        "four_lease_reclaimed_blocks": four_reclaimed,
        "four_lease_required_deficit_blocks": four_required,
        "four_lease_release_excess_blocks": max(
            0, four_reclaimed - four_required
        ),
        "four_lease_full_release_blocks": four_full_release_blocks,
        "four_lease_full_release_blocks_avoided": (
            four_full_release_blocks - four_reclaimed
        ),
        "four_lease_all_actions_admit_same_step": bool(four_lease_actions)
        and all(
            row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
            for row in four_lease_actions
        ),
        "all_actions_admit_same_step": all(
            row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
            for row in actions
        ),
    }


def _runtime_hindsight_maps(
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    arm: str,
) -> dict[str, Any]:
    lease_program: dict[str, str] = {}
    lease_slots: dict[str, set[int]] = {}
    for row in lease_rows:
        if row.get("capture_arm") != arm or row.get("event_type") != "acquired":
            continue
        lease_id = str(row["lease_id"])
        lease_program.setdefault(lease_id, str(row["workflow_id"]))
        lease_slots.setdefault(lease_id, set()).add(int(row["physical_slot"]))
    needed_programs: set[str] = set()
    lease_ttl_ms: dict[str, float] = {}
    for session in sessions:
        if session["arm"] != arm:
            continue
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                program_id = (
                    f"e1t-{session['session_id']}-{workflow['workflow_id']}"
                    f"-agent-{int(agent['agent_index'])}"
                )
                lease_id = agent.get("load_hard_lease_id")
                if lease_id:
                    lease_ttl_ms[str(lease_id)] = float(agent["model_ttl_ms"])
                if bool(agent["continuation_requested"]):
                    needed_programs.add(program_id)
    return {
        "lease_program": lease_program,
        "lease_tokens": {
            lease_id: 16 * len(slots) for lease_id, slots in lease_slots.items()
        },
        "lease_ttl_ms": lease_ttl_ms,
        "needed_programs": needed_programs,
    }


def _shadow_trace(
    rows: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    arm: str,
) -> dict[str, Any]:
    expected_policy = ARM_POLICIES[arm]
    context = _runtime_hindsight_maps(sessions, lease_rows, arm)
    lease_program = context["lease_program"]
    lease_tokens = context["lease_tokens"]
    lease_ttl_ms = context["lease_ttl_ms"]
    needed_programs = context["needed_programs"]

    def reuse_loss(lease_ids: tuple[str, ...]) -> int:
        return sum(
            int(lease_tokens.get(lease_id, 0))
            for lease_id in lease_ids
            if lease_program.get(lease_id) in needed_programs
        )

    shadow_probes = [
        row
        for row in rows
        if bool(row["probe"]["counterfactual"]["kv_admission_flip"])
        and bool(row["probe"]["subset_enumeration_complete"])
    ]
    actions = [row for row in rows if bool(row["probe"]["revocation_applied"])]
    legacy_replay_matches = 0
    value_replay_matches = 0
    executed_shadow_matches = 0
    action_selected_matches_revoked = 0
    subset_values_complete = True
    changed_actions: list[dict[str, Any]] = []
    post_action_slack_blocks: list[int] = []
    action_lease_ids: set[str] = set()
    for row in shadow_probes:
        probe = row["probe"]
        feasible = [
            subset
            for subset in probe["subset_counterfactuals"]
            if bool(subset["counterfactual"]["kv_admission_flip"])
        ]
        subset_values_complete = subset_values_complete and bool(feasible) and all(
            subset.get("logical_ttl_token_ms") is not None for subset in feasible
        )
        if not feasible or not subset_values_complete:
            continue
        legacy = min(feasible, key=_legacy_subset_key)
        value = min(feasible, key=_ttl_subset_key)
        legacy_ids = tuple(str(item) for item in legacy["lease_ids"])
        value_ids = tuple(str(item) for item in value["lease_ids"])
        selected_ids = tuple(
            str(item) for item in probe["selected_subset_lease_ids"]
        )
        legacy_replay_matches += legacy_ids == tuple(
            str(item) for item in probe["legacy_selected_subset_lease_ids"]
        )
        value_replay_matches += value_ids == tuple(
            str(item)
            for item in probe["ttl_value_selected_subset_lease_ids"]
        )
        expected_ids = value_ids if arm == VALUE_ARM else legacy_ids
        executed_shadow_matches += selected_ids == expected_ids
        if not bool(probe["revocation_applied"]):
            continue
        revoked_ids = tuple(str(item) for item in probe["revoked_lease_ids"])
        action_selected_matches_revoked += selected_ids == revoked_ids
        action_lease_ids.update(str(item) for item in probe["lease_ids"])
        selected = next(
            subset
            for subset in feasible
            if tuple(str(item) for item in subset["lease_ids"]) == revoked_ids
        )
        counterfactual = selected["counterfactual"]
        post_action_slack_blocks.append(
            min(
                int(counterfactual["full_available_blocks_after"])
                - int(counterfactual["full_required_blocks_after"]),
                int(counterfactual["step_available_blocks_after"])
                - int(counterfactual["step_required_blocks_after"]),
            )
        )
        if legacy_ids == value_ids:
            continue
        changed_actions.append(
            {
                "repeat_index": int(row["capture_repeat_index"]),
                "attempt_id": str(probe["attempt_id"]),
                "active_lease_count": len(probe["lease_ids"]),
                "legacy_lease_ids": list(legacy_ids),
                "value_lease_ids": list(value_ids),
                "same_arrival_reclaim_and_tokens": (
                    int(legacy["arrived_lease_count"])
                    == int(value["arrived_lease_count"])
                    and int(
                        legacy["counterfactual"]["marginal_reclaimable_blocks"]
                    )
                    == int(
                        value["counterfactual"]["marginal_reclaimable_blocks"]
                    )
                    and int(legacy["retained_tokens"])
                    == int(value["retained_tokens"])
                ),
                "legacy_logical_ttl_token_ms": float(
                    legacy["logical_ttl_token_ms"]
                ),
                "value_logical_ttl_token_ms": float(
                    value["logical_ttl_token_ms"]
                ),
                "legacy_reuse_loss_tokens": reuse_loss(legacy_ids),
                "value_reuse_loss_tokens": reuse_loss(value_ids),
            }
        )

    mapped_action_leases = {
        lease_id
        for lease_id in action_lease_ids
        if lease_id in lease_program
        and lease_id in lease_tokens
        and lease_id in lease_ttl_ms
    }
    changed_legacy_loss = sum(
        int(row["legacy_reuse_loss_tokens"]) for row in changed_actions
    )
    changed_value_loss = sum(
        int(row["value_reuse_loss_tokens"]) for row in changed_actions
    )
    return {
        "probe_count": len(rows),
        "probe_duration_ns": sum(
            int(row["probe"]["probe_duration_ns"]) for row in rows
        ),
        "action_count": len(actions),
        "policy_exact": all(
            row["probe"]["revocation_policy"] == expected_policy for row in rows
        ),
        "shadow_probe_count": len(shadow_probes),
        "subset_values_complete": subset_values_complete,
        "legacy_shadow_replay_match_count": legacy_replay_matches,
        "value_shadow_replay_match_count": value_replay_matches,
        "executed_shadow_match_count": executed_shadow_matches,
        "action_selected_matches_revoked_count": action_selected_matches_revoked,
        "shadow_replay_exact": bool(shadow_probes)
        and legacy_replay_matches == len(shadow_probes)
        and value_replay_matches == len(shadow_probes),
        "executed_policy_exact": bool(shadow_probes)
        and executed_shadow_matches == len(shadow_probes),
        "action_selection_exact": action_selected_matches_revoked == len(actions),
        "changed_action_count": len(changed_actions),
        "changed_action_repeat_indices": sorted(
            {int(row["repeat_index"]) for row in changed_actions}
        ),
        "changed_actions": changed_actions,
        "changed_actions_same_cost": bool(changed_actions)
        and all(
            bool(row["same_arrival_reclaim_and_tokens"])
            for row in changed_actions
        ),
        "changed_actions_value_strictly_lower": bool(changed_actions)
        and all(
            float(row["value_logical_ttl_token_ms"])
            < float(row["legacy_logical_ttl_token_ms"])
            for row in changed_actions
        ),
        "changed_action_legacy_reuse_loss_tokens": changed_legacy_loss,
        "changed_action_value_reuse_loss_tokens": changed_value_loss,
        "changed_actions_hindsight_nonworse": bool(changed_actions)
        and all(
            int(row["value_reuse_loss_tokens"])
            <= int(row["legacy_reuse_loss_tokens"])
            for row in changed_actions
        ),
        "changed_actions_hindsight_strict_total_gain": (
            changed_value_loss < changed_legacy_loss
        ),
        "action_hindsight_mapping_complete": (
            len(mapped_action_leases) == len(action_lease_ids)
        ),
        "action_lease_count": sum(
            len(row["probe"]["revoked_lease_ids"]) for row in actions
        ),
        "action_reclaimed_blocks": sum(
            int(row["probe"]["revoked_marginal_reclaimable_blocks"])
            for row in actions
        ),
        "post_action_slack_blocks": post_action_slack_blocks,
        "min_post_action_slack_blocks": (
            min(post_action_slack_blocks) if post_action_slack_blocks else None
        ),
    }


def _hindsight_for_arm(
    arm: str,
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    original = p4h.ACCL_ARM
    p4h.ACCL_ARM = arm
    try:
        return p4h._hindsight_reuse_loss_oracle(
            sessions, lease_rows, admission_rows
        )
    finally:
        p4h.ACCL_ARM = original


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped = {
        arm: [session for session in sessions if session["arm"] == arm]
        for arm in ARMS
    }
    cells = {arm: p4e._cell(grouped[arm]) for arm in ARMS}
    telemetry_checks = p4b._telemetry_integrity(
        lease_rows, admission_rows, environment
    )
    final_counters = (
        environment.get("final_kv_cache_snapshot", {})
        .get("continuum_hard_admission_snapshot", {})
        .get("counters", {})
    )
    derived = p4e.extended_admission_counters(admission_rows)
    telemetry_checks["extended_counter_conservation"] = all(
        int(final_counters.get(key, -1)) == int(derived[key])
        for key in (
            "hard_admission_subset_counterfactuals",
            "hard_admission_probe_duration_ns",
            "hard_admission_episodes",
        )
    )
    admission_by_arm = {
        arm: [row for row in admission_rows if row.get("capture_arm") == arm]
        for arm in ARMS
    }
    efficiency = {
        arm: _action_efficiency(admission_by_arm[arm]) for arm in ARMS
    }
    traces = {
        arm: _shadow_trace(
            admission_by_arm[arm], sessions, lease_rows, arm
        )
        for arm in ARMS
    }
    telemetry_checks["progress_fallback_counter_conservation"] = int(
        final_counters.get("hard_admission_progress_fallback_events", -1)
    ) == sum(
        int(efficiency[arm]["fallback_action_count"]) for arm in ARMS
    )
    return {
        "selection": {
            "workflow_ids": [str(row["workflow_id"]) for row in workflows],
            "selection_seed": p4h.SELECTION_SEED,
            "event_denominator": 1944,
            "selection_conflict_count": 208,
            "funnel": p4b._selection_funnel(workflows),
            "scenario_counts": dict(
                sorted(
                    Counter(
                        str(row["scenario_id"]) for row in workflows
                    ).items()
                )
            ),
        },
        "cells": cells,
        "comparison": p4b._comparison(cells[VALUE_ARM], cells[LEGACY_ARM]),
        "repeat_comparisons": _comparison_rows(sessions),
        "order_integrity": _order_integrity(sessions, workflows),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
            "shadow_trace_by_arm": traces,
            "action_efficiency_by_arm": efficiency,
        },
        "parent_conformance": _parent_conformance(),
        "hindsight_reuse_loss_oracle_by_arm": {
            arm: _hindsight_for_arm(
                arm, sessions, lease_rows, admission_rows
            )
            for arm in ARMS
        },
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
            "vllm_module_matches": Path(
                str(environment.get("vllm_module_file", ""))
            ).resolve()
            == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        },
    }


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    cells = summary["cells"]
    comparison = summary["comparison"]
    traces = summary["telemetry"]["shadow_trace_by_arm"]
    efficiency = summary["telemetry"]["action_efficiency_by_arm"]
    telemetry_checks = summary["telemetry"]["integrity_checks"]
    order_checks = summary["order_integrity"]
    workflows = [
        workflow
        for session in sessions
        for workflow in session["workflow_rows"]
    ]
    agents = [
        agent for workflow in workflows for agent in workflow["agents"]
    ]
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    expected_hard_sources = REPEATS * EXPECTED_HARD_SOURCES_PER_SESSION
    integrity = {
        "balanced_overload_matrix": all(
            int(cells[arm]["sessions"]) == REPEATS
            and int(cells[arm]["workflow_runs"]) == REPEATS * 15
            for arm in ARMS
        ),
        "parent_selection_exact": (
            tuple(summary["selection"]["workflow_ids"])
            == p4h.EXPECTED_WORKFLOW_IDS
            and int(summary["selection"]["event_denominator"]) == 1944
        ),
        "matched_hard_source_counts": all(
            int(cells[arm]["hard_lease_sources"]) == expected_hard_sources
            for arm in ARMS
        ),
        "hard_scientific_status_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "hard_telemetry_exact": all(
            bool(value) for value in telemetry_checks.values()
        ),
        "arm_policies_exact": all(
            bool(traces[arm]["policy_exact"]) for arm in ARMS
        ),
        "shadow_replay_exact": all(
            bool(traces[arm]["shadow_replay_exact"]) for arm in ARMS
        ),
        "executed_policy_exact": all(
            bool(traces[arm]["executed_policy_exact"]) for arm in ARMS
        ),
        "action_selection_exact": all(
            bool(traces[arm]["action_selection_exact"]) for arm in ARMS
        ),
        "logical_ttl_values_complete": all(
            bool(traces[arm]["subset_values_complete"]) for arm in ARMS
        ),
        "action_hindsight_mapping_complete": all(
            bool(traces[arm]["action_hindsight_mapping_complete"])
            for arm in ARMS
        ),
        "order_matrix_exact": all(
            bool(value) for value in order_checks.values()
        ),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in agents
        ),
        "open_loop_arrival_lag": e1t._percentile(
            [float(workflow["arrival_lag_ms"]) for workflow in workflows],
            0.95,
        )
        <= 25.0,
        "immediate_tool_start": e1t._percentile(
            [float(agent["load_to_tool_start_ms"]) for agent in agents],
            0.95,
        )
        <= 5.0,
        "no_synthetic_pressure": all(
            int(session["synthetic_pressure_requests"]) == 0
            for session in sessions
        ),
        "final_soft_protections_cleared": int(
            (final_snapshot.get("ttl_retention") or {}).get(
                "active_protections", -1
            )
        )
        == 0,
        "runtime_vllm_matches": bool(
            summary["runtime_provenance"]["vllm_module_matches"]
        ),
        "program_order_unique": bool(environment.get("p4k_program_order_unique")),
        "parent_conformance_frozen": bool(summary["parent_conformance"]["passed"]),
    }
    repeats = summary["repeat_comparisons"]
    signal = {
        "both_arms_actions_exercised": all(
            int(traces[arm]["action_count"]) > 0 for arm in ARMS
        ),
        "both_arms_fallback_free": all(
            int(efficiency[arm]["fallback_action_count"]) == 0 for arm in ARMS
        ),
        "both_arms_actions_exact": all(
            bool(traces[arm]["action_selection_exact"]) for arm in ARMS
        ),
        "both_arms_same_step_admission": all(
            bool(efficiency[arm]["all_actions_admit_same_step"])
            for arm in ARMS
        ),
        "four_lease_enumeration_exact_when_exposed": all(
            int(efficiency[arm]["four_lease_flip_probe_count"]) == 0
            or bool(efficiency[arm]["four_lease_flip_all_enumerated_15"])
            for arm in ARMS
        ),
        "candidate_tiebreak_exposed": int(
            traces[VALUE_ARM]["changed_action_count"]
        )
        >= 1
        and len(traces[VALUE_ARM]["changed_action_repeat_indices"]) >= 2,
        "candidate_changed_actions_same_cost": bool(
            traces[VALUE_ARM]["changed_actions_same_cost"]
        ),
        "candidate_value_strictly_lower": bool(
            traces[VALUE_ARM]["changed_actions_value_strictly_lower"]
        ),
        "candidate_hindsight_nonworse": bool(
            traces[VALUE_ARM]["changed_actions_hindsight_nonworse"]
        ),
        "candidate_hindsight_strict_total_gain": bool(
            traces[VALUE_ARM]["changed_actions_hindsight_strict_total_gain"]
        ),
        "computed_tokens_nonincreasing": float(
            comparison["computed_token_change_pct"]
        )
        <= 0.0,
        "mean_jct_noninferior_3pct": float(
            comparison["mean_jct_improvement_pct"]
        )
        >= -3.0,
        "throughput_noninferior_3pct": float(
            comparison["throughput_change_pct"]
        )
        >= -3.0,
        "p95_noninferior_5pct": float(comparison["p95_jct_change_pct"])
        <= 5.0,
        "four_of_six_repeats_avoid_5pct_jct_harm": sum(
            float(row["mean_jct_improvement_pct"]) >= -5.0 for row in repeats
        )
        >= 4,
        "computed_token_change_pct_reported": float(
            comparison["computed_token_change_pct"]
        ),
        "action_count_delta": int(traces[VALUE_ARM]["action_count"])
        - int(traces[LEGACY_ARM]["action_count"]),
        "reclaimed_block_delta": int(
            traces[VALUE_ARM]["action_reclaimed_blocks"]
        )
        - int(traces[LEGACY_ARM]["action_reclaimed_blocks"]),
        "probe_count_delta": int(traces[VALUE_ARM]["probe_count"])
        - int(traces[LEGACY_ARM]["probe_count"]),
        "probe_duration_ns_delta": int(traces[VALUE_ARM]["probe_duration_ns"])
        - int(traces[LEGACY_ARM]["probe_duration_ns"]),
    }
    integrity_passed = all(bool(value) for value in integrity.values())
    mechanism_keys = (
        "both_arms_actions_exercised",
        "both_arms_fallback_free",
        "both_arms_actions_exact",
        "both_arms_same_step_admission",
        "four_lease_enumeration_exact_when_exposed",
        "candidate_tiebreak_exposed",
        "candidate_changed_actions_same_cost",
        "candidate_value_strictly_lower",
        "candidate_hindsight_nonworse",
        "candidate_hindsight_strict_total_gain",
        "computed_tokens_nonincreasing",
    )
    performance_keys = (
        "mean_jct_noninferior_3pct",
        "throughput_noninferior_3pct",
        "p95_noninferior_5pct",
        "four_of_six_repeats_avoid_5pct_jct_harm",
    )
    mechanism_signal = all(bool(signal[key]) for key in mechanism_keys)
    performance_signal = all(bool(signal[key]) for key in performance_keys)
    if not integrity_passed:
        status = "HOLD_P4K_RUNTIME_INTEGRITY"
    elif not bool(signal["candidate_tiebreak_exposed"]):
        status = "INCONCLUSIVE_P4K_NO_TIEBREAK_EXPOSURE"
    elif not all(
        bool(signal[key])
        for key in mechanism_keys
        if key != "computed_tokens_nonincreasing"
    ):
        status = "HOLD_P4K_VALUE_PROXY"
    elif not bool(signal["computed_tokens_nonincreasing"]):
        status = "HOLD_P4K_COMPUTE_GUARDRAIL"
    elif not performance_signal:
        status = "HOLD_P4K_PERFORMANCE_GUARDRAIL"
    elif mechanism_signal:
        status = "GO_FREEZE_SELECTIVE_V3_VALUE_TIEBREAK"
    else:
        status = "HOLD_P4K_NO_MECHANISM_GAIN"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mechanism_signal_passed": mechanism_signal,
        "performance_signal_passed": performance_signal,
        "worth_continuing": status
        == "GO_FREEZE_SELECTIVE_V3_VALUE_TIEBREAK",
        "paper_performance_claim_allowed": False,
        "primary_unit": "paired_session_block",
        "primary_unit_count": REPEATS,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "overload_3p8::ttl_value_v3_vs_legacy_v2_limit4",
        "next_gate": (
            "DISJOINT_WORKFLOW_REPLICATION"
            if status == "GO_FREEZE_SELECTIVE_V3_VALUE_TIEBREAK"
            else "P4K_TRACE_DIAGNOSIS"
        ),
    }


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(exist_ok=False)
    p4h._write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "parent_run_id": p4j.RUN_ID,
            "parent_result_sha256": P4J_RESULT_SHA256,
            "parent_manifest_sha256": P4J_MANIFEST_SHA256,
            "parent_source_manifest_sha256": P4J_SOURCE_MANIFEST_SHA256,
            "parent_source_drift": _parent_source_drift(),
            "parent_conformance": _parent_conformance(),
            "selected_workflows": workflows,
            "selection": config["selection"],
            "mechanism": {
                "arms": list(ARMS),
                "arm_policies": ARM_POLICIES,
                "arm_subset_limits": ARM_SUBSET_LIMITS,
                "value_proxy": "assigned_logical_ttl_ms_x_retained_tokens",
                "shadow_computation_common_to_both_arms": True,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "program_priority_common_to_both_arms": True,
            },
            "matrix": {
                "load_levels": [dict(row) for row in LOAD_LEVELS],
                "repeats": REPEATS,
                "expected_sessions": EXPECTED_SESSIONS,
                "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
                "collection_seed": COLLECTION_SEED,
                "arm_orders": {
                    f"overload_3p8::r{repeat_index}": list(
                        arm_order(0, repeat_index)
                    )
                    for repeat_index in range(REPEATS)
                },
                "workflow_shifts": {
                    f"overload_3p8::r{repeat_index}": workflow_shift(
                        repeat_index
                    )
                    for repeat_index in range(REPEATS)
                },
            },
            "frozen_decision_gates": {
                "both_arm_fallback_count_max": 0,
                "candidate_tiebreak_action_count_min": 1,
                "candidate_tiebreak_repeat_coverage_min": 2,
                "changed_action_value_must_be_strictly_lower": True,
                "changed_action_hindsight_total_must_improve": True,
                "computed_token_change_pct_max": 0.0,
                "mean_jct_improvement_pct_min": -3.0,
                "throughput_change_pct_min": -3.0,
                "p95_jct_change_pct_max": 5.0,
                "repeat_mean_jct_improvement_pct_min": -5.0,
                "repeat_mean_jct_min_passing": 4,
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    p4h._write_jsonl(run_dir / "raw/frozen_predictions.jsonl", predictions)
    (run_dir / "logs/command.txt").write_text(
        command + "\n", encoding="utf-8"
    )
    source_paths = _source_paths()
    source_hashes_before = {
        str(path): p4b._sha256(path) for path in source_paths
    }
    p4h._write_json(
        run_dir / "hashes/source_manifest.before.json", source_hashes_before
    )
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_hashes_after = {
            str(path): p4b._sha256(path) for path in source_paths
        }
        p4h._write_json(
            run_dir / "hashes/source_manifest.after.json", source_hashes_after
        )
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4k")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary, sessions, environment)
        p4h._write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        p4h._write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        p4h._write_jsonl(
            run_dir / "raw/hard_admission_trace.jsonl", admission_rows
        )
        p4h._write_json(run_dir / "env/environment.json", environment)
        artifact_checks = {
            "session_count": len(sessions) == EXPECTED_SESSIONS,
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            )
            == EXPECTED_WORKFLOW_RUNS,
            "lease_trace_nonempty": bool(lease_rows),
            "admission_trace_nonempty": bool(admission_rows),
            "frozen_prediction_count": len(predictions) == 208,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4k raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4k_value_tiebreak_canary_result_v1",
            "experiment_id": "p4k_value_tiebreak_canary",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
        p4h._write_json(run_dir / "summary/result.json", result)
        p4h._write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(
                    artifact
                )
        p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        p4h._write_json(
            run_dir / "logs/failure.json",
            {
                "failed_at": datetime.now(UTC).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=PROJECT_ROOT / "results/e1u"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check, config, workflows, predictions = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(
        args.output_root, command, config, workflows, predictions
    )
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
