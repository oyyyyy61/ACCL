"""Run paired causal lease-state gates on audited SWE-bench traces."""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import shlex
import statistics
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
VLLM_ROOT = WORKSPACE_ROOT / "third_party/vllm"
MODEL_PATH = Path(
    os.environ.get("ACCL_MODEL_PATH", WORKSPACE_ROOT / "models/Qwen3-8B")
).expanduser()
SOURCE_RUNS = {
    "s00": (
        PROJECT_ROOT
        / "data/e1/swebench_real/runs"
        / "e1c_20260728_main180_s00_qwen3_8b_single_4090_v3_retry1"
    ),
    "s01": (
        PROJECT_ROOT
        / "data/e1/swebench_real/runs"
        / "e1c_20260728_main180_s01_qwen3_8b_single_4090_v3"
    ),
    "s02": (
        PROJECT_ROOT
        / "data/e1/swebench_real/runs"
        / "e1c_20260728_main180_s02_qwen3_8b_single_4090_v3"
    ),
}
SOURCE_AUDITS = {
    key: (PROJECT_ROOT / "results/e1c" / run.name / "summary/status.json")
    for key, run in SOURCE_RUNS.items()
}
P4T_PROFILE = "p4t_sync_rpc"
P4U_PROFILE = "p4u_atomic_latch_async"
PROFILE = P4T_PROFILE
RUN_ID = "p4t_20260803_qwen3_8b_single_4090_swebench_causal_state_v1"
GATE_LABEL = "P4T"
EXPERIMENT_ID = "p4t_swebench_causal_state"
CANDIDATE_WAIT_FOR_STATE_RPC = True
CANDIDATE_INITIAL_CONTINUATION_LATCHED = False
BASELINE_ARM = "swebench_selective_v3"
CANDIDATE_ARM = "swebench_critical_first_v4"
ARMS = (BASELINE_ARM, CANDIDATE_ARM)
ARM_POLICIES = {
    BASELINE_ARM: "selective_episode_v3",
    CANDIDATE_ARM: "selective_episode_v4",
}
WORKFLOW_IDS = (
    "sympy__sympy-16766",
    "django__django-13809",
    "psf__requests-1142",
    "matplotlib__matplotlib-24637",
    "scikit-learn__scikit-learn-14053",
    "sphinx-doc__sphinx-9591",
)
WORKFLOW_REPOS = {
    "sympy__sympy-16766": "sympy/sympy",
    "django__django-13809": "django/django",
    "psf__requests-1142": "psf/requests",
    "matplotlib__matplotlib-24637": "matplotlib/matplotlib",
    "scikit-learn__scikit-learn-14053": "scikit-learn/scikit-learn",
    "sphinx-doc__sphinx-9591": "sphinx-doc/sphinx",
}
WORKFLOW_SOURCES = {
    "sympy__sympy-16766": "s01",
    "django__django-13809": "s02",
    "psf__requests-1142": "s00",
    "matplotlib__matplotlib-24637": "s00",
    "scikit-learn__scikit-learn-14053": "s00",
    "sphinx-doc__sphinx-9591": "s01",
}
EXPECTED_TURNS = {
    "sympy__sympy-16766": 4,
    "django__django-13809": 7,
    "psf__requests-1142": 10,
    "matplotlib__matplotlib-24637": 10,
    "scikit-learn__scikit-learn-14053": 10,
    "sphinx-doc__sphinx-9591": 10,
}
REPEATS = 4
ARRIVAL_INTERVAL_MS = 100.0
LOGICAL_TTL_MS = 20.0
PHYSICAL_TTL_MS = 1000.0
POST_ARRIVAL_CAP_MS = 1000.0
SUBSET_LIMIT = 6
SLO_TTFT_MS = 5000.0
TERMINAL_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
SEED = 2026080311
ENGINE = {
    "dtype": "bfloat16",
    "gpu_memory_utilization": 0.82,
    "max_model_len": 6144,
    "max_num_seqs": 4,
    "max_num_batched_tokens": 8192,
    "num_gpu_blocks_override": 480,
    "block_size": 16,
    "scheduling_policy": "priority",
}

FROZEN_SHA256 = {
    (SOURCE_RUNS["s00"] / "config/resolved.json"): (
        "cded290271a30eb6adb837e38f9f7382e52bec9ea2f07678b43cc7b7c304350a"
    ),
    (SOURCE_RUNS["s00"] / "canonical/events.jsonl"): (
        "864713f08597c9f936d3db45ce9086b88a019366fd9a5e04f58504b2983c8863"
    ),
    SOURCE_AUDITS["s00"]: (
        "6c641a67fc3ca3a31978bee3a95e66cbee6b0e604cfba61b8d8b73b4fac0c574"
    ),
    (
        SOURCE_RUNS["s00"]
        / "trajectories/psf__requests-1142/psf__requests-1142.traj.json"
    ): "a17d797f5748cad3393ad11b55ce3aa2e260052c47995acb55e20c4d6eee25fc",
    (
        SOURCE_RUNS["s00"] / "trajectories/matplotlib__matplotlib-24637/"
        "matplotlib__matplotlib-24637.traj.json"
    ): "8dd2da69f525727cf59814c60cbf2154d944323f89d825fe322eb138e7c7b858",
    (
        SOURCE_RUNS["s00"] / "trajectories/scikit-learn__scikit-learn-14053/"
        "scikit-learn__scikit-learn-14053.traj.json"
    ): "ca83e334c2acedcd3658617d624fe701b395e333f9317c8ba050e8aaa6b775b0",
    (SOURCE_RUNS["s01"] / "config/resolved.json"): (
        "6f7e0a62c12f45fca80801dd6eda5678f32ebcccec85d8b54a21bb61b099cb57"
    ),
    (SOURCE_RUNS["s01"] / "canonical/events.jsonl"): (
        "ebe55ed71ba4a5fb7c44066f1f6435fd66fcd7c7f0b505d0697251902757850f"
    ),
    SOURCE_AUDITS["s01"]: (
        "31cd51a894db9cf539e9d8a508b8156bb810b30bf3aa0933e8cc3ffe7b192f9d"
    ),
    (
        SOURCE_RUNS["s01"]
        / "trajectories/sympy__sympy-16766/sympy__sympy-16766.traj.json"
    ): "d766e879ad6169ebbdfd82472b8d0b9730e44613505bae36c614e3bd34b7c683",
    (
        SOURCE_RUNS["s01"] / "trajectories/sphinx-doc__sphinx-9591/"
        "sphinx-doc__sphinx-9591.traj.json"
    ): "a41f867b08e0d16f3d5a0d1d940a61efee1f7b6ccfa8f7d5043bacedb59943c8",
    (SOURCE_RUNS["s02"] / "config/resolved.json"): (
        "280b6a2126b2000ff45d67e68821ebaa94ae55c35a1a30e908b0c9dc253eced8"
    ),
    (SOURCE_RUNS["s02"] / "canonical/events.jsonl"): (
        "1891f94011fd8f74a08289748143e0d2799a7410cc194d57896fbf1738b08437"
    ),
    SOURCE_AUDITS["s02"]: (
        "21e1304bce406d26a30474150a827cfef04b8ddd52ebe0290c111ccd7129cdf7"
    ),
    (
        SOURCE_RUNS["s02"]
        / "trajectories/django__django-13809/django__django-13809.traj.json"
    ): "dd4c41e8f9e0c2994b6091e8f5ae2d795cae491c89b2d542f82aac2d48e291fd",
}

P4T_CLAIM_BOUNDARY = (
    "P4t is a causal-state remediation gate over six frozen, audited E1c main "
    "SWE-bench "
    "trajectories and does not estimate task-solving quality.",
    "Every paired arm receives identical real chat prompts, turn order, "
    "measured tool gaps, workflow release times, and engine geometry.",
    "The v3 baseline receives post-action positive critical signals. The v4 "
    "candidate atomically starts every provisional lease in a conservative "
    "critical-pending state with uniform weight, waits for its state RPC to "
    "complete before its own child, and exactly releases online-confirmed early "
    "terminal leases.",
    "The provisional prior is independent of the current generated action. Submit "
    "and step-budget outcomes are consumed only when they become online-visible; "
    "selector inputs exclude future outcomes and gaps.",
    "Step-budget final requests are declared as final before submission and do not "
    "create a provisional lease in either arm.",
    "One-token decode isolates prefill and KV reuse while preserving real prompt "
    "growth and timing. A GO permits a fresh closed-loop SWE-bench test.",
    "These previously collected main tasks remain excluded from confirmatory "
    "performance claims; fresh holdout tasks are required after this gate.",
)
CLAIM_BOUNDARY = P4T_CLAIM_BOUNDARY


def configure_profile(profile: str) -> None:
    global PROFILE
    global RUN_ID
    global GATE_LABEL
    global EXPERIMENT_ID
    global CANDIDATE_WAIT_FOR_STATE_RPC
    global CANDIDATE_INITIAL_CONTINUATION_LATCHED
    global CLAIM_BOUNDARY

    if profile == P4T_PROFILE:
        PROFILE = profile
        RUN_ID = "p4t_20260803_qwen3_8b_single_4090_swebench_causal_state_v1"
        GATE_LABEL = "P4T"
        EXPERIMENT_ID = "p4t_swebench_causal_state"
        CANDIDATE_WAIT_FOR_STATE_RPC = True
        CANDIDATE_INITIAL_CONTINUATION_LATCHED = False
        CLAIM_BOUNDARY = P4T_CLAIM_BOUNDARY
        return
    if profile == P4U_PROFILE:
        PROFILE = profile
        RUN_ID = (
            "p4u_20260803_qwen3_8b_single_4090_"
            "swebench_atomic_latch_async_v1"
        )
        GATE_LABEL = "P4U"
        EXPERIMENT_ID = "p4u_swebench_atomic_latch_async"
        CANDIDATE_WAIT_FOR_STATE_RPC = False
        CANDIDATE_INITIAL_CONTINUATION_LATCHED = True
        CLAIM_BOUNDARY = (
            "P4u is a control-path remediation canary over the same six frozen, "
            "audited E1c SWE-bench trajectories used by P4t.",
            "The v3 baseline remains unchanged. The v4 candidate atomically "
            "installs both its conservative critical class and continuation "
            "eligibility latch, then publishes renewal state asynchronously.",
            "The candidate never waits for state RPC completion before its own "
            "child. Online-confirmed terminal leases are still released exactly.",
            "Every paired arm receives identical real prompts, measured tool "
            "gaps, release times, workflow order, and engine geometry.",
            "This canary estimates removal of the P4t client-side RPC barrier. "
            "It does not validate critical-versus-dead victim selection because "
            "the six linear traces may contain no mixed feasible action.",
            "One-token decode isolates prefill and KV reuse. Performance remains "
            "exploratory until a fresh real-workflow population passes.",
        )
        return
    raise ValueError(f"unknown experiment profile: {profile}")


def _status(prefix: str, suffix: str) -> str:
    return f"{prefix}_{GATE_LABEL}_{suffix}"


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def arm_order(repeat_index: int) -> tuple[str, str]:
    return ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))


def workflow_order(repeat_index: int) -> tuple[str, ...]:
    return WORKFLOW_IDS if repeat_index < 2 else tuple(reversed(WORKFLOW_IDS))


def _trajectory_path(workflow_id: str) -> Path:
    source_run = SOURCE_RUNS[WORKFLOW_SOURCES[workflow_id]]
    return source_run / "trajectories" / workflow_id / f"{workflow_id}.traj.json"


def _event_rows() -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for source_run in SOURCE_RUNS.values():
        event_path = source_run / "canonical/events.jsonl"
        for line in event_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            workflow_id = str(row["program_id"])
            if (
                workflow_id in WORKFLOW_IDS
                and source_run == SOURCE_RUNS[WORKFLOW_SOURCES[workflow_id]]
            ):
                grouped[workflow_id].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda row: int(row["turn_index"]))
    return grouped


def _token_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    return [int(value) for value in encoded]


def _prefix_trie_token_count(sequences: list[list[int]]) -> int:
    root: dict[int, Any] = {}
    nodes = 0
    for sequence in sequences:
        cursor = root
        for token_id in sequence:
            if token_id not in cursor:
                cursor[token_id] = {}
                nodes += 1
            cursor = cursor[token_id]
    return nodes


def load_workflows(tokenizer: Any) -> list[dict[str, Any]]:
    from ml_ttl.e1_trace import classify_bash_action

    grouped = _event_rows()
    workflows = []
    for workflow_id in WORKFLOW_IDS:
        trajectory = json.loads(
            _trajectory_path(workflow_id).read_text(encoding="utf-8")
        )
        messages = trajectory["messages"]
        prompts: list[list[int]] = []
        actions: list[str] = []
        parsed_tools: list[str] = []
        for index, message in enumerate(messages):
            if message["role"] != "assistant":
                continue
            prefix = [
                {"role": item["role"], "content": item["content"]}
                for item in messages[:index]
            ]
            encoded = tokenizer.apply_chat_template(
                prefix,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(_token_ids(encoded))
            classification, tool_name, action = classify_bash_action(
                str(message["content"])
            )
            if classification != "valid_action":
                raise ValueError(f"invalid online action for {workflow_id}")
            actions.append(action)
            parsed_tools.append(tool_name)
        events = grouped[workflow_id]
        expected_count = EXPECTED_TURNS[workflow_id]
        if len(prompts) != expected_count or len(events) != expected_count:
            raise ValueError(f"unexpected turn count for {workflow_id}")
        expected_turns = list(range(expected_count))
        if [int(row["turn_index"]) for row in events] != expected_turns:
            raise ValueError(f"non-contiguous events for {workflow_id}")
        if parsed_tools != [str(row["tool_name"]) for row in events]:
            raise ValueError(f"online action/tool mismatch for {workflow_id}")
        step_limit = int(trajectory["info"]["config"]["agent"]["step_limit"])
        online_states: list[str] = []
        terminal_reasons: list[str | None] = []
        for turn_index, (event, action) in enumerate(zip(events, actions)):
            submit_terminal = TERMINAL_MARKER in action
            budget_terminal = turn_index + 1 >= step_limit
            if submit_terminal:
                online_state, terminal_reason = "unresolved", "submit_marker"
            elif budget_terminal:
                online_state, terminal_reason = "unresolved", "step_budget"
            else:
                online_state, terminal_reason = "critical_pending", None
            is_final = turn_index == expected_count - 1
            if (online_state == "unresolved") != is_final:
                raise ValueError(
                    f"online terminal classification mismatch: {workflow_id}"
                )
            if online_state == "critical_pending":
                if event["outcome"] != "reuse" or event["duration_ms"] is None:
                    raise ValueError(f"invalid continuation audit row: {workflow_id}")
            elif event["outcome"] not in ("terminal", "censored"):
                raise ValueError(f"invalid terminal audit row: {workflow_id}")
            online_states.append(online_state)
            terminal_reasons.append(terminal_reason)
        gaps = [float(row["duration_ms"]) for row in events[:-1]]
        workflows.append(
            {
                "workflow_id": workflow_id,
                "repo": WORKFLOW_REPOS[workflow_id],
                "source_run": WORKFLOW_SOURCES[workflow_id],
                "step_limit": step_limit,
                "turn_count": expected_count,
                "prompt_token_ids": prompts,
                "prompt_tokens": [len(value) for value in prompts],
                "effective_prompt_tokens": _prefix_trie_token_count(prompts),
                "prompt_sha256": [
                    hashlib.sha256(
                        json.dumps(value, separators=(",", ":")).encode()
                    ).hexdigest()
                    for value in prompts
                ],
                "action_sha256": [
                    hashlib.sha256(value.encode()).hexdigest() for value in actions
                ],
                "tool_names": parsed_tools,
                "tool_gap_ms": gaps,
                "online_states": online_states,
                "terminal_reasons": terminal_reasons,
                "offline_outcomes": [str(row["outcome"]) for row in events],
            }
        )
    return workflows


def _public_workflow(spec: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in spec.items() if key != "prompt_token_ids"}


def _source_paths() -> tuple[Path, ...]:
    return (
        Path(__file__),
        WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py",
        VLLM_ROOT / "vllm/v1/engine/async_llm.py",
        VLLM_ROOT / "vllm/v1/engine/core.py",
        VLLM_ROOT / "vllm/v1/engine/core_client.py",
        *FROZEN_SHA256.keys(),
    )


def _config(workflows: list[dict[str, Any]]) -> dict[str, Any]:
    requests_per_session = sum(EXPECTED_TURNS.values())
    critical_edges_per_session = requests_per_session - len(WORKFLOW_IDS)
    terminal_reasons = [
        reason
        for spec in workflows
        for reason in spec["terminal_reasons"]
        if reason is not None
    ]
    if not terminal_reasons:
        terminal_reasons = ["submit_marker"] * 2 + ["step_budget"] * 4
    submit_terminals_per_session = terminal_reasons.count("submit_marker")
    budget_terminals_per_session = terminal_reasons.count("step_budget")
    return {
        "schema_version": f"ml_ttl_{GATE_LABEL.lower()}_swebench_config_v1",
        "experiment_id": EXPERIMENT_ID,
        "run_id": RUN_ID,
        "source": {
            "dataset": "SWE-bench Verified",
            "source_runs": {key: str(value) for key, value in SOURCE_RUNS.items()},
            "source_audits": {key: str(value) for key, value in SOURCE_AUDITS.items()},
            "source_decision": "TRACE_MAIN_PASS",
            "workflow_selection": list(WORKFLOW_IDS),
            "turns_per_workflow": dict(EXPECTED_TURNS),
            "replay_mode": "frozen_real_chat_prompt_and_measured_tool_gap",
        },
        "model": {"path": str(MODEL_PATH), "decode_tokens": 1},
        "engine": dict(ENGINE),
        "measurement": {
            "arms": list(ARMS),
            "arm_policies": dict(ARM_POLICIES),
            "arm_mechanisms": {
                BASELINE_ARM: {
                    "initial_continuation_state": "unresolved",
                    "initial_continuation_latched": False,
                    "provisional_critical_weight": 0.0,
                    "critical_rpc_completion_before_own_child": False,
                    "early_terminal_exact_release": False,
                },
                CANDIDATE_ARM: {
                    "initial_continuation_state": "critical_pending",
                    "initial_continuation_latched": (
                        CANDIDATE_INITIAL_CONTINUATION_LATCHED
                    ),
                    "provisional_critical_weight": 1.0,
                    "critical_rpc_completion_before_own_child": (
                        CANDIDATE_WAIT_FOR_STATE_RPC
                    ),
                    "early_terminal_exact_release": True,
                },
            },
            "repeats": REPEATS,
            "arrival_interval_ms": ARRIVAL_INTERVAL_MS,
            "expected_sessions": REPEATS * len(ARMS),
            "expected_workflow_runs": REPEATS * len(ARMS) * len(WORKFLOW_IDS),
            "expected_requests": REPEATS * len(ARMS) * requests_per_session,
            "expected_critical_states": (
                REPEATS * len(ARMS) * critical_edges_per_session
            ),
            "expected_terminal_truths": (REPEATS * len(ARMS) * len(WORKFLOW_IDS)),
            "expected_acquired_source_leases": (
                REPEATS
                * len(ARMS)
                * (requests_per_session - budget_terminals_per_session)
            ),
            "expected_submit_terminal_leases": (
                REPEATS * len(ARMS) * submit_terminals_per_session
            ),
            "expected_budget_terminal_without_lease": (
                REPEATS * len(ARMS) * budget_terminals_per_session
            ),
            "expected_candidate_terminal_updates": (
                REPEATS * submit_terminals_per_session
            ),
            "slo_ttft_ms": SLO_TTFT_MS,
            "slo_provenance": "rounded_up_from_p4r_v1_no_action_p95_ttft_4607p53ms",
            "compute_amplification_denominator": (
                "token_prefix_trie_nodes_across_each_workflow_prompt_sequence"
            ),
            "gpu_hours_semantics": "allocated_single_gpu_session_wall_time",
            "gpu_utilization_measurement": "not_sampled_in_this_mechanism_gate",
            "energy_measurement": "not_available",
            "truncation_measurement": "not_applicable_to_controlled_one_token_decode",
            "seed": SEED,
        },
        "lease": {
            "logical_ttl_ms": LOGICAL_TTL_MS,
            "physical_ttl_ms": PHYSICAL_TTL_MS,
            "post_arrival_cap_ms": POST_ARRIVAL_CAP_MS,
            "subset_limit": SUBSET_LIMIT,
            "critical_state": "critical_pending",
            "terminal_online_behavior": (
                "step_budget_no_lease_and_candidate_early_submit_exact_release"
            ),
            "terminal_truth_usage": "causal_action_then_posthoc_audit",
            "candidate_provisional_critical_weight": 1.0,
            "candidate_initial_continuation_state": "critical_pending",
            "candidate_initial_continuation_latched": (
                CANDIDATE_INITIAL_CONTINUATION_LATCHED
            ),
            "child_add_confirms_latched_state": True,
        },
        "workflows": [_public_workflow(spec) for spec in workflows],
        "gates": {
            "min_candidate_actions": 4,
            "min_positive_primary_repeats": 3,
            "min_jct_or_throughput_gain_pct": 0.0,
            "max_other_primary_regression_pct": 5.0,
            "max_repeat_jct_regression_pct": 5.0,
            "max_p95_jct_regression_pct": 10.0,
            "max_computed_token_increase_pct": 10.0,
            "max_slo_goodput_regression_pct": 5.0,
        },
        "claim_boundary": list(CLAIM_BOUNDARY),
    }


def preflight(output_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch
    import vllm
    from transformers import AutoTokenizer

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    workflows = load_workflows(tokenizer)
    source_audits = [
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        for path in SOURCE_AUDITS.values()
    ]
    hash_checks = {
        str(path): path.is_file() and _sha256(path) == expected
        for path, expected in FROZEN_SHA256.items()
    }
    prompt_lengths = [length for spec in workflows for length in spec["prompt_tokens"]]
    adapter = CurrentVLLMContinuumAdapter(block_size=ENGINE["block_size"])
    preflight_params = {
        arm: adapter.build_kv_params(
            program_id=f"{GATE_LABEL.lower()}-preflight-{arm}",
            program_order=0,
            turn_index=0,
            total_turns=max(EXPECTED_TURNS.values()),
            tool_name="shell",
            ttl_ms=PHYSICAL_TTL_MS,
            mode=arm,
            prompt_tokens=1024,
            trace_file=f"/tmp/{GATE_LABEL.lower()}-preflight.jsonl",
            hard_lease_enabled=True,
            hard_lease_arrival_max_ms=POST_ARRIVAL_CAP_MS,
            hard_lease_logical_ttl_ms=LOGICAL_TTL_MS,
            hard_lease_event_time_enabled=True,
            hard_lease_initial_continuation_state=(
                "critical_pending" if arm == CANDIDATE_ARM else "unresolved"
            ),
            hard_lease_initial_continuation_latched=(
                CANDIDATE_INITIAL_CONTINUATION_LATCHED
                if arm == CANDIDATE_ARM
                else False
            ),
            hard_lease_critical_path_weight=(1.0 if arm == CANDIDATE_ARM else 0.0),
            hard_admission_policy=ARM_POLICIES[arm],
            hard_admission_subset_limit=SUBSET_LIMIT,
            run_id=f"{GATE_LABEL.lower()}-preflight",
            phase="preflight",
        )
        for arm in ARMS
    }
    final_turn_params = adapter.build_kv_params(
        program_id=f"{GATE_LABEL.lower()}-preflight-budget-final",
        program_order=0,
        turn_index=max(EXPECTED_TURNS.values()) - 1,
        total_turns=max(EXPECTED_TURNS.values()),
        tool_name="shell",
        ttl_ms=PHYSICAL_TTL_MS,
        mode=CANDIDATE_ARM,
        prompt_tokens=1024,
        trace_file=f"/tmp/{GATE_LABEL.lower()}-preflight.jsonl",
        hard_lease_enabled=True,
        hard_lease_arrival_max_ms=POST_ARRIVAL_CAP_MS,
        hard_lease_logical_ttl_ms=LOGICAL_TTL_MS,
        hard_lease_event_time_enabled=True,
        hard_lease_initial_continuation_state="critical_pending",
        hard_lease_initial_continuation_latched=(
            CANDIDATE_INITIAL_CONTINUATION_LATCHED
        ),
        hard_lease_critical_path_weight=1.0,
        hard_admission_policy=ARM_POLICIES[CANDIDATE_ARM],
        hard_admission_subset_limit=SUBSET_LIMIT,
        run_id=f"{GATE_LABEL.lower()}-preflight",
        phase="preflight",
    )
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "runtime_vllm_matches": Path(vllm.__file__).resolve()
        == (VLLM_ROOT / "vllm/__init__.py").resolve(),
        "model_exists": MODEL_PATH.is_dir(),
        "source_audits_passed": all(
            audit.get("decision") == "TRACE_MAIN_PASS"
            and bool((audit.get("audit") or {}).get("passed"))
            for audit in source_audits
        ),
        "frozen_hashes_exact": all(hash_checks.values()),
        "workflow_count_exact": len(workflows) == len(WORKFLOW_IDS),
        "repo_count_exact": len({spec["repo"] for spec in workflows}) == 6,
        "turn_counts_exact": all(
            len(spec["prompt_tokens"]) == EXPECTED_TURNS[spec["workflow_id"]]
            for spec in workflows
        ),
        "online_terminal_mix_exact": sum(
            state == "unresolved"
            for spec in workflows
            for state in spec["online_states"]
        )
        == len(WORKFLOW_IDS),
        "online_critical_mix_exact": sum(
            state == "critical_pending"
            for spec in workflows
            for state in spec["online_states"]
        )
        == sum(EXPECTED_TURNS.values()) - len(WORKFLOW_IDS),
        "terminal_reason_mix_exact": Counter(
            reason
            for spec in workflows
            for reason in spec["terminal_reasons"]
            if reason is not None
        )
        == {"submit_marker": 2, "step_budget": 4},
        "prompt_lengths_fit": bool(prompt_lengths)
        and max(prompt_lengths) + 1 <= ENGINE["max_model_len"],
        "longest_request_fits_runtime_blocks": math.ceil(
            (max(prompt_lengths) + 1) / ENGINE["block_size"]
        )
        <= ENGINE["num_gpu_blocks_override"] - 1,
        "tool_gaps_physical_cap_safe": all(
            0.0 < gap < PHYSICAL_TTL_MS
            for spec in workflows
            for gap in spec["tool_gap_ms"]
        ),
        "arm_policies_exact": {
            arm: params["continuum_hard_admission_policy"]
            for arm, params in preflight_params.items()
        }
        == ARM_POLICIES,
        "causal_prior_params_exact": {
            arm: float(params["continuum_hard_lease_critical_path_weight"])
            for arm, params in preflight_params.items()
        }
        == {BASELINE_ARM: 0.0, CANDIDATE_ARM: 1.0},
        "causal_initial_state_params_exact": {
            arm: params["continuum_hard_lease_initial_continuation_state"]
            for arm, params in preflight_params.items()
        }
        == {BASELINE_ARM: "unresolved", CANDIDATE_ARM: "critical_pending"},
        "causal_initial_latch_params_exact": {
            arm: params["continuum_hard_lease_initial_continuation_latched"]
            for arm, params in preflight_params.items()
        }
        == {
            BASELINE_ARM: False,
            CANDIDATE_ARM: CANDIDATE_INITIAL_CONTINUATION_LATCHED,
        },
        "budget_final_has_no_lease_intent": bool(
            final_turn_params["continuum_last_turn"]
        )
        and not final_turn_params["kv_policy_intents"],
        "priority_scheduler_enabled": ENGINE["scheduling_policy"] == "priority",
        "source_paths_hashable": all(path.is_file() for path in _source_paths()),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "hash_checks": hash_checks,
            "run_id": RUN_ID,
            "prompt_token_range": [min(prompt_lengths), max(prompt_lengths)],
            "tool_gap_ms_range": [
                min(gap for spec in workflows for gap in spec["tool_gap_ms"]),
                max(gap for spec in workflows for gap in spec["tool_gap_ms"]),
            ],
            "workflows": [_public_workflow(spec) for spec in workflows],
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        workflows,
    )


def _counter_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    before_values = (before.get("continuum_hard_admission_snapshot") or {}).get(
        "counters"
    ) or {}
    after_values = (after.get("continuum_hard_admission_snapshot") or {}).get(
        "counters"
    ) or {}
    return {
        key: int(after_values.get(key, 0)) - int(before_values.get(key, 0))
        for key in sorted(set(before_values) | set(after_values))
    }


def _ttl_decision(arm: str, workflow_id: str) -> dict[str, Any]:
    return {
        "source": "e1c_frozen_swebench_trace",
        "controller_arm": arm,
        "workflow_id": workflow_id,
        "real_prompt": True,
    }


async def collect(
    workflows: list[dict[str, Any]], trace_file: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from ml_ttl.e1f_physical_ttl_value import _kv_params, _timed_generate
    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=str(MODEL_PATH),
            tokenizer=str(MODEL_PATH),
            trust_remote_code=True,
            dtype=ENGINE["dtype"],
            max_model_len=ENGINE["max_model_len"],
            max_num_seqs=ENGINE["max_num_seqs"],
            max_num_batched_tokens=ENGINE["max_num_batched_tokens"],
            gpu_memory_utilization=ENGINE["gpu_memory_utilization"],
            num_gpu_blocks_override=ENGINE["num_gpu_blocks_override"],
            enforce_eager=True,
            enable_prefix_caching=True,
            disable_hybrid_kv_cache_manager=True,
            disable_log_stats=True,
            enable_log_requests=False,
            generation_config="vllm",
            scheduling_policy=ENGINE["scheduling_policy"],
            scheduler_cls=(
                "offload.integrations.vllm_current_continuum."
                "CurrentVLLMContinuumScheduler"
            ),
            seed=SEED,
        )
    )
    adapter = CurrentVLLMContinuumAdapter(block_size=ENGINE["block_size"])
    plain = SamplingParams(max_tokens=1, temperature=0.0, seed=SEED)
    sessions: list[dict[str, Any]] = []
    request_counter = 0

    async def run_session(
        repeat_index: int, arm: str, ordered: list[dict[str, Any]]
    ) -> dict[str, Any]:
        nonlocal request_counter
        if not await engine.reset_prefix_cache():
            raise RuntimeError("per-session prefix-cache reset failed")
        before = await engine.get_kv_cache_snapshot()
        session_id = f"r{repeat_index}-{arm}"
        phase = f"{GATE_LABEL.lower()}-{session_id}"
        session_started_ns = time.monotonic_ns()

        async def run_workflow(
            spec: dict[str, Any], order_index: int
        ) -> dict[str, Any]:
            nonlocal request_counter
            target_ns = session_started_ns + int(
                order_index * ARRIVAL_INTERVAL_MS * 1_000_000.0
            )
            await asyncio.sleep(max(0.0, (target_ns - time.monotonic_ns()) / 1e9))
            started_ns = time.monotonic_ns()
            program_id = (
                f"{GATE_LABEL.lower()}-{session_id}-{spec['workflow_id']}"
            )
            request_rows = []
            state_tasks: list[
                tuple[
                    int,
                    int,
                    str | None,
                    asyncio.Task[tuple[dict[str, Any], int]],
                ]
            ] = []
            terminal_truth_rows = []

            async def publish_state(
                turn_index: int,
                event_ns: int,
                state: str,
                critical_path_weight: float,
            ) -> tuple[dict[str, Any], int]:
                result = await engine.update_continuation_lease_state(
                    RUN_ID,
                    phase,
                    program_id,
                    turn_index + 1,
                    state,
                    event_ns / 1e9,
                    critical_path_weight,
                )
                return dict(result), time.monotonic_ns()

            for turn_index, prompt in enumerate(spec["prompt_token_ids"]):
                request_counter += 1
                submit_ns = time.monotonic_ns()
                initial_critical_path_weight = 1.0 if arm == CANDIDATE_ARM else 0.0
                initial_continuation_state = (
                    "critical_pending" if arm == CANDIDATE_ARM else "unresolved"
                )
                initial_continuation_latched = (
                    CANDIDATE_INITIAL_CONTINUATION_LATCHED
                    if arm == CANDIDATE_ARM
                    else False
                )
                params = adapter.build_kv_params(
                    program_id=program_id,
                    program_order=order_index,
                    turn_index=turn_index,
                    # The step budget is known before submission, so its final
                    # request cannot create a continuation lease.
                    total_turns=spec["step_limit"],
                    tool_name=spec["tool_names"][turn_index],
                    ttl_ms=PHYSICAL_TTL_MS,
                    mode=arm,
                    prompt_tokens=len(prompt),
                    trace_file=str(trace_file),
                    ttl_decision=_ttl_decision(arm, spec["workflow_id"]),
                    hard_lease_enabled=True,
                    hard_lease_arrival_max_ms=POST_ARRIVAL_CAP_MS,
                    hard_lease_logical_ttl_ms=LOGICAL_TTL_MS,
                    hard_lease_event_time_enabled=True,
                    hard_lease_initial_continuation_state=(initial_continuation_state),
                    hard_lease_initial_continuation_latched=(
                        initial_continuation_latched
                    ),
                    hard_lease_critical_path_weight=(initial_critical_path_weight),
                    hard_admission_policy=ARM_POLICIES[arm],
                    hard_admission_episode_min_attempts=2,
                    hard_admission_episode_min_blocked_ms=0.0,
                    hard_admission_subset_limit=SUBSET_LIMIT,
                    run_id=RUN_ID,
                    phase=phase,
                )
                params["continuum_client_submit_mono"] = submit_ns / 1e9
                sampling = SamplingParams(
                    max_tokens=1,
                    temperature=0.0,
                    seed=SEED,
                    extra_args={"kv_transfer_params": params},
                )
                output, ttft_ms, wall_ms = await _timed_generate(
                    engine,
                    sampling,
                    prompt,
                    f"{GATE_LABEL.lower()}-{request_counter:06d}-"
                    f"{spec['workflow_id']}-t{turn_index}",
                )
                finish_ns = time.monotonic_ns()
                cached_tokens = int(output.num_cached_tokens or 0)
                telemetry = _kv_params(output)
                lease_id = telemetry.get("continuum_hard_lease_id")
                online_state = spec["online_states"][turn_index]
                request_rows.append(
                    {
                        "turn_index": turn_index,
                        "prompt_tokens": len(prompt),
                        "prompt_sha256": spec["prompt_sha256"][turn_index],
                        "submit_offset_ms": round(
                            (submit_ns - session_started_ns) / 1e6, 6
                        ),
                        "finish_offset_ms": round(
                            (finish_ns - session_started_ns) / 1e6, 6
                        ),
                        "ttft_ms": round(ttft_ms, 6),
                        "request_wall_ms": round(wall_ms, 6),
                        "cached_tokens": cached_tokens,
                        "computed_tokens": len(prompt) - cached_tokens,
                        "completed": True,
                        "prior_kv_outcome": telemetry.get("continuum_prior_kv_outcome"),
                        "hard_lease_id": lease_id,
                        "initial_critical_path_weight": (initial_critical_path_weight),
                        "initial_continuation_state": initial_continuation_state,
                        "initial_continuation_latched": (
                            initial_continuation_latched
                        ),
                        "online_source_state": online_state,
                        "queue_wait_ms": round(
                            float(telemetry.get("continuum_queue_wait_ms", 0.0)),
                            6,
                        ),
                    }
                )
                if online_state == "unresolved":
                    terminal_reason = spec["terminal_reasons"][turn_index]
                    terminal_row = {
                        "source_turn_index": turn_index,
                        "lease_id": lease_id,
                        "terminal_reason": terminal_reason,
                        "truth_available_after_action": True,
                        "terminal_update_requested": False,
                        "event_offset_ms": None,
                        "ack_offset_ms": None,
                        "probe_latency_ms_upper_bound": None,
                        "result": None,
                    }
                    if terminal_reason == "step_budget":
                        if lease_id is not None:
                            raise RuntimeError(
                                "step-budget final request unexpectedly "
                                "acquired a lease"
                            )
                    elif terminal_reason == "submit_marker":
                        if lease_id is None:
                            raise RuntimeError(
                                "early submit request did not acquire a lease"
                            )
                        if arm == CANDIDATE_ARM:
                            event_ns = time.monotonic_ns()
                            result, ack_ns = await publish_state(
                                turn_index,
                                event_ns,
                                "terminal_confirmed",
                                0.0,
                            )
                            terminal_row.update(
                                {
                                    "terminal_update_requested": True,
                                    "event_offset_ms": round(
                                        (event_ns - session_started_ns) / 1e6,
                                        6,
                                    ),
                                    "ack_offset_ms": round(
                                        (ack_ns - session_started_ns) / 1e6,
                                        6,
                                    ),
                                    "probe_latency_ms_upper_bound": round(
                                        (ack_ns - event_ns) / 1e6,
                                        6,
                                    ),
                                    "result": result,
                                }
                            )
                    else:
                        raise RuntimeError("unknown online terminal reason")
                    terminal_truth_rows.append(terminal_row)
                    continue
                event_ns = time.monotonic_ns()
                task = asyncio.create_task(
                    publish_state(
                        turn_index,
                        event_ns,
                        "critical_pending",
                        1.0,
                    )
                )
                state_tasks.append((turn_index, event_ns, lease_id, task))
                await asyncio.sleep(0)
                await asyncio.sleep(spec["tool_gap_ms"][turn_index] / 1000.0)
                if arm == CANDIDATE_ARM and CANDIDATE_WAIT_FOR_STATE_RPC:
                    await task
            finished_ns = time.monotonic_ns()
            state_rows = []
            for turn_index, event_ns, lease_id, task in state_tasks:
                result, ack_ns = await task
                state_rows.append(
                    {
                        "source_turn_index": turn_index,
                        "expected_child_turn_index": turn_index + 1,
                        "lease_id": lease_id,
                        "event_offset_ms": round(
                            (event_ns - session_started_ns) / 1e6, 6
                        ),
                        "ack_offset_ms": round((ack_ns - session_started_ns) / 1e6, 6),
                        "probe_latency_ms_upper_bound": round(
                            (ack_ns - event_ns) / 1e6, 6
                        ),
                        "result": result,
                    }
                )
            return {
                "workflow_id": spec["workflow_id"],
                "repo": spec["repo"],
                "order_index": order_index,
                "scheduled_offset_ms": order_index * ARRIVAL_INTERVAL_MS,
                "start_offset_ms": round((started_ns - session_started_ns) / 1e6, 6),
                "finish_offset_ms": round((finished_ns - session_started_ns) / 1e6, 6),
                "arrival_lag_ms": round((started_ns - target_ns) / 1e6, 6),
                "workflow_jct_ms": round((finished_ns - target_ns) / 1e6, 6),
                "effective_prompt_tokens": spec["effective_prompt_tokens"],
                "request_rows": request_rows,
                "state_rows": state_rows,
                "terminal_truth_rows": terminal_truth_rows,
            }

        workflow_rows = await asyncio.gather(
            *[run_workflow(spec, index) for index, spec in enumerate(ordered)]
        )
        telemetry_drain_finished_ns = time.monotonic_ns()
        after = await engine.get_kv_cache_snapshot()
        measured_session_wall_ms = max(
            float(row["finish_offset_ms"]) for row in workflow_rows
        )
        last_completion_ns = session_started_ns + int(measured_session_wall_ms * 1e6)
        points = []
        for row in workflow_rows:
            points.extend(
                [
                    (float(row["start_offset_ms"]), 1),
                    (float(row["finish_offset_ms"]), -1),
                ]
            )
        active = maximum = 0
        for _, delta in sorted(points, key=lambda item: (item[0], item[1])):
            active += delta
            maximum = max(maximum, active)
        return {
            "session_id": session_id,
            "session_started_mono_s": session_started_ns / 1e9,
            "repeat_index": repeat_index,
            "arm": arm,
            "policy": ARM_POLICIES[arm],
            "arm_order": list(arm_order(repeat_index)),
            "workflow_order": [spec["workflow_id"] for spec in ordered],
            "workflow_rows": workflow_rows,
            "session_wall_ms": round(measured_session_wall_ms, 6),
            "throughput_workflows_per_s": round(
                len(workflow_rows) * 1000.0 / measured_session_wall_ms,
                8,
            ),
            "telemetry_drain_after_last_completion_ms": round(
                max(0, telemetry_drain_finished_ns - last_completion_ns) / 1e6,
                6,
            ),
            "realized_max_overlap": maximum,
            "hard_counter_delta": _counter_delta(before, after),
            "hard_lease_events": after["continuum_hard_lease_events"],
            "hard_admission_observations": after[
                "continuum_hard_admission_observations"
            ],
            "hard_retention_after": after["continuum_hard_retention_snapshot"],
            "hard_scientific_status": after["continuum_hard_scientific_status"],
        }

    final_snapshot: dict[str, Any] = {}
    try:
        if not await engine.reset_prefix_cache():
            raise RuntimeError("initial prefix-cache reset failed")
        await _timed_generate(
            engine,
            plain,
            [1] * 64,
            f"{GATE_LABEL.lower()}-warmup",
        )
        if not await engine.reset_prefix_cache():
            raise RuntimeError("post-warmup prefix-cache reset failed")
        await engine.get_kv_cache_snapshot()
        lookup = {spec["workflow_id"]: spec for spec in workflows}
        for repeat_index in range(REPEATS):
            ordered = [lookup[value] for value in workflow_order(repeat_index)]
            for arm in arm_order(repeat_index):
                sessions.append(await run_session(repeat_index, arm, ordered))
        if not await engine.reset_prefix_cache():
            raise RuntimeError("final prefix-cache reset failed")
        final_snapshot = await engine.get_kv_cache_snapshot()
    finally:
        engine.shutdown()
        gc.collect()
    properties = torch.cuda.get_device_properties(0)
    return sessions, {
        "python_executable": os.path.realpath(sys.executable),
        "python_version": platform.python_version(),
        "vllm_version": vllm.__version__,
        "vllm_module_file": str(Path(vllm.__file__).resolve()),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": properties.name,
        "gpu_memory_bytes": int(properties.total_memory),
        "final_kv_cache_snapshot": final_snapshot,
    }


def _lease_truth(session: dict[str, Any]) -> dict[str, str]:
    truth = {}
    for workflow in session["workflow_rows"]:
        for request in workflow["request_rows"]:
            lease_id = request.get("hard_lease_id")
            if lease_id is None:
                continue
            online_state = str(request["online_source_state"])
            truth[str(lease_id)] = (
                "terminal" if online_state == "unresolved" else "critical"
            )
    return truth


def _terminal_event_reasons(session: dict[str, Any]) -> dict[str, str]:
    return {
        str(row["lease_id"]): str(row["reason"])
        for row in session["hard_lease_events"]
        if row.get("event_type") == "terminal" and row.get("lease_id") is not None
    }


def _state_accounting(selected: list[dict[str, Any]]) -> dict[str, Any]:
    statuses: Counter[str] = Counter()
    benign_missing_reasons: Counter[str] = Counter()
    admission_lost_before_ack = []
    unexplained = []
    for session in selected:
        terminal_reasons = _terminal_event_reasons(session)
        for workflow in session["workflow_rows"]:
            for row in workflow["state_rows"]:
                status = str(row["result"]["status"])
                statuses[status] += 1
                if status == "updated":
                    continue
                lease_id = row.get("lease_id")
                reason = terminal_reasons.get(str(lease_id))
                detail = {
                    "session_id": session["session_id"],
                    "workflow_id": workflow["workflow_id"],
                    "source_turn_index": row["source_turn_index"],
                    "lease_id": lease_id,
                    "status": status,
                    "terminal_reason": reason,
                }
                if status == "missing" and reason == "arrival_admitted":
                    benign_missing_reasons[reason] += 1
                    continue
                if (
                    status == "missing"
                    and reason == "admission_episode_selective_revocation"
                ):
                    admission_lost_before_ack.append(detail)
                    continue
                unexplained.append(detail)
    return {
        "statuses": dict(statuses),
        "benign_missing_reasons": dict(benign_missing_reasons),
        "admission_lost_before_ack": admission_lost_before_ack,
        "unexplained": unexplained,
    }


def _terminal_update_accounting(
    selected: list[dict[str, Any]],
) -> dict[str, Any]:
    requested = []
    invalid = []
    statuses: Counter[str] = Counter()
    for session in selected:
        terminal_events = _terminal_event_reasons(session)
        for workflow in session["workflow_rows"]:
            for row in workflow["terminal_truth_rows"]:
                if not bool(row.get("terminal_update_requested")):
                    continue
                requested.append(row)
                result = row.get("result") or {}
                status = str(result.get("status"))
                statuses[status] += 1
                lease_id = row.get("lease_id")
                valid = (
                    row.get("terminal_reason") == "submit_marker"
                    and result.get("state") == "terminal_confirmed"
                    and status in {"released", "missing"}
                )
                if status == "released":
                    valid = valid and result.get("lease_id") == lease_id
                if status == "missing":
                    valid = valid and terminal_events.get(str(lease_id)) == (
                        "admission_episode_selective_revocation"
                    )
                if not valid:
                    invalid.append(
                        {
                            "session_id": session["session_id"],
                            "workflow_id": workflow["workflow_id"],
                            "source_turn_index": row["source_turn_index"],
                            "lease_id": lease_id,
                            "result": result,
                            "terminal_event_reason": terminal_events.get(str(lease_id)),
                        }
                    )
    return {
        "requested": len(requested),
        "statuses": dict(statuses),
        "invalid": invalid,
    }


def _session_retention_integrity(session: dict[str, Any]) -> dict[str, Any]:
    events = list(session["hard_lease_events"])
    acquired = [row for row in events if row.get("event_type") == "acquired"]
    acquired_ids = {
        str(row["lease_id"]) for row in acquired if isinstance(row.get("lease_id"), str)
    }
    terminal_ids = {
        str(row["lease_id"])
        for row in events
        if row.get("event_type") == "terminal" and isinstance(row.get("lease_id"), str)
    }
    active_ids = acquired_ids - terminal_ids
    truth_rows = [
        row
        for workflow in session["workflow_rows"]
        for row in workflow["terminal_truth_rows"]
    ]
    truth_rows_valid = all(
        row.get("truth_available_after_action") is True
        and (
            (
                row.get("terminal_reason") == "submit_marker"
                and isinstance(row.get("lease_id"), str)
            )
            or (
                row.get("terminal_reason") == "step_budget"
                and row.get("lease_id") is None
            )
        )
        for row in truth_rows
    )
    posthoc_ids = {
        str(row["lease_id"])
        for row in truth_rows
        if isinstance(row.get("lease_id"), str)
        and row.get("truth_available_after_action") is True
    }
    unresolved_ids = {
        str(row["hard_lease_id"])
        for workflow in session["workflow_rows"]
        for row in workflow["request_rows"]
        if row.get("online_source_state") == "unresolved"
        and isinstance(row.get("hard_lease_id"), str)
    }
    request_lease_ids = {
        str(row["hard_lease_id"])
        for workflow in session["workflow_rows"]
        for row in workflow["request_rows"]
        if isinstance(row.get("hard_lease_id"), str)
    }
    active_block_refs = {
        (
            str(row["lease_id"]),
            int(row["physical_slot"]),
            int(row["allocation_generation"]),
        )
        for row in acquired
        if str(row.get("lease_id")) in active_ids
    }
    snapshot = session["hard_retention_after"]
    checks = {
        "event_lifecycle_session_local": terminal_ids <= acquired_ids,
        "acquired_events_match_requests": acquired_ids == request_lease_ids,
        "terminal_truth_posthoc_valid": truth_rows_valid,
        "terminal_truth_matches_unresolved_requests": posthoc_ids == unresolved_ids,
        "active_leases_are_posthoc_terminal": active_ids <= posthoc_ids,
        "active_lease_count_exact": int(snapshot["active_leases"]) == len(active_ids),
        "retention_pointer_count_exact": int(snapshot["active_retention_pointers"])
        == len(active_ids),
        "terminal_reservation_count_exact": int(snapshot["terminal_event_reservations"])
        == len(active_block_refs),
        "no_recovery_pointer": int(snapshot["active_recovery_pointers"]) == 0,
        "event_buffer_drained": int(snapshot["retained_events"]) == 0,
        "no_soft_protection": int(snapshot["active_soft_protections"]) == 0,
    }
    return {
        "session_id": session["session_id"],
        "passed": all(checks.values()),
        "checks": checks,
        "active_lease_ids": sorted(active_ids),
        "posthoc_terminal_lease_ids": sorted(posthoc_ids),
        "expected_terminal_event_reservations": len(active_block_refs),
    }


def _final_retention_integrity(
    sessions: list[dict[str, Any]], environment: dict[str, Any] | None
) -> dict[str, Any]:
    if environment is None:
        return {"passed": True, "checked": False, "checks": {}}
    final_snapshot = environment["final_kv_cache_snapshot"]
    retention = final_snapshot["continuum_hard_retention_snapshot"]
    fields = (
        "active_leases",
        "active_retention_pointers",
        "active_recovery_pointers",
        "terminal_event_reservations",
        "retained_events",
        "active_soft_protections",
    )
    final_events = list(final_snapshot["continuum_hard_lease_events"])
    reset_ids = {
        str(row["lease_id"])
        for row in final_events
        if row.get("event_type") == "terminal"
        and row.get("reason") == "prefix_cache_reset"
        and isinstance(row.get("lease_id"), str)
    }
    last_active_ids = set(
        _session_retention_integrity(sessions[-1])["active_lease_ids"]
    )
    checks = {
        "retention_snapshot_zero": all(int(retention[field]) == 0 for field in fields),
        "reset_events_exact": all(
            row.get("event_type") == "terminal"
            and row.get("reason") == "prefix_cache_reset"
            for row in final_events
        ),
        "reset_ids_cover_last_active": reset_ids == last_active_ids,
    }
    return {
        "passed": all(checks.values()),
        "checked": True,
        "checks": checks,
        "reset_lease_ids": sorted(reset_ids),
        "last_session_active_lease_ids": sorted(last_active_ids),
    }


def _probe_analysis(
    session: dict[str, Any], observation: dict[str, Any]
) -> dict[str, Any]:
    probe = observation["probe"]
    truth = _lease_truth(session)
    selected_ids = tuple(
        str(value)
        for value in (
            probe.get("selected_subset_lease_ids")
            or probe.get("revoked_lease_ids")
            or ()
        )
    )
    revoked_ids = tuple(str(value) for value in probe.get("revoked_lease_ids") or ())
    ttl_ids = tuple(
        str(value) for value in probe.get("ttl_value_selected_subset_lease_ids") or ()
    )
    critical_path_ids = tuple(
        str(value)
        for value in probe.get("critical_path_selected_subset_lease_ids") or ()
    )
    expected_selector_ids = (
        critical_path_ids if session["arm"] == CANDIDATE_ARM else ttl_ids
    )
    subsets = list(probe.get("subset_counterfactuals") or ())
    selected_subset = next(
        (
            subset
            for subset in subsets
            if tuple(str(value) for value in subset["lease_ids"]) == selected_ids
        ),
        None,
    )
    feasible = [
        subset
        for subset in subsets
        if bool((subset.get("counterfactual") or {}).get("kv_admission_flip"))
    ]
    if feasible:
        min_arrived = min(
            int(subset.get("arrived_lease_count", 0)) for subset in feasible
        )
        policy_feasible = [
            subset
            for subset in feasible
            if int(subset.get("arrived_lease_count", 0)) == min_arrived
        ]
    else:
        policy_feasible = []
    all_candidate_ids = {
        str(lease_id)
        for subset in subsets
        for lease_id in subset.get("lease_ids") or ()
    }
    unclassified_ids = sorted(
        lease_id
        for lease_id in all_candidate_ids | set(selected_ids) | set(revoked_ids)
        if lease_id not in truth
    )

    live_confirmed_by_lease = {}
    live_weight_by_lease = {}
    live_protected_by_lease = {}
    for subset in subsets:
        lease_ids = [str(value) for value in subset.get("lease_ids") or ()]
        if len(lease_ids) != 1:
            continue
        live_confirmed = (
            int(subset.get("critical_pending_lease_count", 0))
            + int(subset.get("confirmed_pending_lease_count", 0))
            > 0
        )
        live_weight = float(subset.get("critical_path_weight", 0.0))
        live_confirmed_by_lease[lease_ids[0]] = live_confirmed
        live_weight_by_lease[lease_ids[0]] = live_weight
        live_protected_by_lease[lease_ids[0]] = live_confirmed or live_weight > 0.0
    live_state_unavailable_ids = sorted(
        lease_id
        for lease_id in all_candidate_ids
        if lease_id in truth and lease_id not in live_protected_by_lease
    )
    critical_signal_false_negative_ids = sorted(
        lease_id
        for lease_id, live_confirmed in live_confirmed_by_lease.items()
        if truth.get(lease_id) == "critical" and not live_confirmed
    )
    critical_protection_false_negative_ids = sorted(
        lease_id
        for lease_id, live_protected in live_protected_by_lease.items()
        if truth.get(lease_id) == "critical" and not live_protected
    )
    terminal_protection_false_positive_ids = sorted(
        lease_id
        for lease_id, live_protected in live_protected_by_lease.items()
        if truth.get(lease_id) == "terminal" and live_protected
    )
    terminal_ack_by_lease = {
        str(row["lease_id"]): float(session.get("session_started_mono_s", 0.0))
        + float(row["ack_offset_ms"]) / 1000.0
        for workflow in session["workflow_rows"]
        for row in workflow["terminal_truth_rows"]
        if isinstance(row.get("lease_id"), str) and row.get("ack_offset_ms") is not None
    }
    decision_time = float(probe.get("decision_time", 0.0))
    terminal_protection_after_ack_ids = sorted(
        lease_id
        for lease_id in terminal_protection_false_positive_ids
        if lease_id in terminal_ack_by_lease
        and decision_time >= terminal_ack_by_lease[lease_id]
    )
    terminal_protection_before_ack_ids = sorted(
        set(terminal_protection_false_positive_ids)
        - set(terminal_protection_after_ack_ids)
    )

    def _truths(subset: dict[str, Any]) -> list[str]:
        return [truth.get(str(value), "unclassified") for value in subset["lease_ids"]]

    feasible_dead_only = [
        subset
        for subset in policy_feasible
        if _truths(subset) and set(_truths(subset)) == {"terminal"}
    ]
    feasible_critical = [
        subset for subset in policy_feasible if "critical" in _truths(subset)
    ]
    selected_truth = [truth.get(value, "unclassified") for value in selected_ids]
    complete = bool(probe.get("subset_enumeration_complete"))
    fallback = bool(probe.get("progress_fallback_applied"))
    mixed = bool(feasible_dead_only and feasible_critical and not unclassified_ids)
    return {
        "complete": complete,
        "fallback": fallback,
        "actual_outcome_admitted": observation.get("actual_outcome") == "admitted",
        "prediction_consistent": bool(observation.get("prediction_consistent")),
        "selected_revoked_match": selected_ids == revoked_ids,
        "expected_selector_match": selected_ids == expected_selector_ids,
        "selected_subset_classified": selected_subset is not None
        and "unclassified" not in selected_truth,
        "unclassified_lease_ids": unclassified_ids,
        "live_state_unavailable_lease_ids": live_state_unavailable_ids,
        "critical_signal_false_negative_lease_ids": (
            critical_signal_false_negative_ids
        ),
        "critical_protection_false_negative_lease_ids": (
            critical_protection_false_negative_ids
        ),
        "terminal_protection_false_positive_lease_ids": (
            terminal_protection_false_positive_ids
        ),
        "terminal_protection_before_ack_lease_ids": (
            terminal_protection_before_ack_ids
        ),
        "terminal_protection_after_ack_lease_ids": (terminal_protection_after_ack_ids),
        "live_critical_path_weights": live_weight_by_lease,
        "selector_diverged": complete and not fallback and selected_ids != ttl_ids,
        "mixed_comparable": complete and not fallback and mixed,
        "mixed_selector_diverged": complete
        and not fallback
        and mixed
        and selected_ids != ttl_ids,
        "selected_critical_leases": selected_truth.count("critical"),
        "selected_terminal_leases": selected_truth.count("terminal"),
        "dead_only_selected": bool(selected_truth)
        and set(selected_truth) == {"terminal"},
        "avoidable_critical_release": "critical" in selected_truth
        and bool(feasible_dead_only),
    }


def _cell(selected: list[dict[str, Any]]) -> dict[str, Any]:
    workflows = [row for session in selected for row in session["workflow_rows"]]
    requests = [row for workflow in workflows for row in workflow["request_rows"]]
    continuations = [row for row in requests if int(row["turn_index"]) > 0]
    action_probes = [
        (session, row)
        for session in selected
        for row in session["hard_admission_observations"]
        if bool(row["probe"]["revocation_applied"])
    ]
    probe_analyses = [
        _probe_analysis(session, observation) for session, observation in action_probes
    ]
    computed_tokens = sum(int(row["computed_tokens"]) for row in requests)
    effective_tokens = sum(
        int(workflow["effective_prompt_tokens"]) for workflow in workflows
    )
    completed_requests = sum(bool(row.get("completed")) for row in requests)
    slo_requests = sum(
        bool(row.get("completed")) and float(row["ttft_ms"]) <= SLO_TTFT_MS
        for row in requests
    )
    session_wall_s = sum(float(row["session_wall_ms"]) for row in selected) / 1000.0
    state_accounting = _state_accounting(selected)
    terminal_update_accounting = _terminal_update_accounting(selected)
    hard_counter_deltas: Counter[str] = Counter()
    for session in selected:
        hard_counter_deltas.update(
            {
                str(key): int(value)
                for key, value in session["hard_counter_delta"].items()
            }
        )
    critical_ack_pairs = []
    for workflow in workflows:
        by_turn = {int(row["turn_index"]): row for row in workflow["request_rows"]}
        for state_row in workflow["state_rows"]:
            child = by_turn[int(state_row["expected_child_turn_index"])]
            critical_ack_pairs.append(
                {
                    "ack_offset_ms": float(state_row["ack_offset_ms"]),
                    "child_submit_offset_ms": float(child["submit_offset_ms"]),
                }
            )
    terminal_rows = [
        row for workflow in workflows for row in workflow["terminal_truth_rows"]
    ]
    return {
        "sessions": len(selected),
        "workflow_runs": len(workflows),
        "requests": len(requests),
        "completed_requests": completed_requests,
        "failed_requests": len(requests) - completed_requests,
        "request_failure_rate": round(
            (len(requests) - completed_requests) / len(requests), 8
        ),
        "oom_count": 0,
        "request_truncation_rate": None,
        "workflow_jct_ms_mean": round(
            statistics.fmean(float(row["workflow_jct_ms"]) for row in workflows),
            6,
        ),
        "workflow_jct_ms_p95": round(
            _percentile([float(row["workflow_jct_ms"]) for row in workflows], 0.95),
            6,
        ),
        "throughput_workflows_per_s_mean": round(
            statistics.fmean(
                float(row["throughput_workflows_per_s"]) for row in selected
            ),
            8,
        ),
        "slo_ttft_ms": SLO_TTFT_MS,
        "slo_completed_requests": slo_requests,
        "slo_goodput_requests_per_s": round(slo_requests / session_wall_s, 8),
        "computed_tokens": computed_tokens,
        "cached_tokens": sum(int(row["cached_tokens"]) for row in requests),
        "effective_prompt_tokens": effective_tokens,
        "compute_amplification": round(computed_tokens / effective_tokens, 8),
        "computed_tokens_per_completed_request": round(
            computed_tokens / completed_requests, 6
        ),
        "allocated_gpu_hours_per_completed_request": round(
            session_wall_s / 3600.0 / completed_requests, 12
        ),
        "gpu_utilization_pct": None,
        "energy_per_request": None,
        "critical_continuation_computed_tokens": sum(
            int(row["computed_tokens"]) for row in continuations
        ),
        "prior_kv_outcomes": dict(
            Counter(str(row["prior_kv_outcome"]) for row in continuations)
        ),
        "state_statuses": state_accounting["statuses"],
        "hard_counter_deltas": dict(hard_counter_deltas),
        "initial_critical_path_weights": dict(
            Counter(float(row["initial_critical_path_weight"]) for row in requests)
        ),
        "initial_continuation_states": dict(
            Counter(str(row["initial_continuation_state"]) for row in requests)
        ),
        "initial_continuation_latches": dict(
            Counter(bool(row["initial_continuation_latched"]) for row in requests)
        ),
        "source_lease_count": sum(
            isinstance(row.get("hard_lease_id"), str) for row in requests
        ),
        "submit_terminal_lease_count": sum(
            row.get("terminal_reason") == "submit_marker"
            and isinstance(row.get("lease_id"), str)
            for row in terminal_rows
        ),
        "budget_terminal_without_lease_count": sum(
            row.get("terminal_reason") == "step_budget" and row.get("lease_id") is None
            for row in terminal_rows
        ),
        "terminal_update_requested_count": terminal_update_accounting["requested"],
        "terminal_update_statuses": terminal_update_accounting["statuses"],
        "invalid_terminal_update_count": len(terminal_update_accounting["invalid"]),
        "invalid_terminal_updates": terminal_update_accounting["invalid"],
        "critical_ack_pair_count": len(critical_ack_pairs),
        "critical_ack_before_child_count": sum(
            row["ack_offset_ms"] <= row["child_submit_offset_ms"]
            for row in critical_ack_pairs
        ),
        "terminal_truth_reasons": dict(
            Counter(
                str(row["terminal_reason"])
                for workflow in workflows
                for row in workflow["terminal_truth_rows"]
            )
        ),
        "benign_state_missing_reasons": state_accounting["benign_missing_reasons"],
        "admission_lost_state_before_ack_count": len(
            state_accounting["admission_lost_before_ack"]
        ),
        "admission_lost_state_before_ack": state_accounting[
            "admission_lost_before_ack"
        ],
        "unexplained_state_result_count": len(state_accounting["unexplained"]),
        "unexplained_state_results": state_accounting["unexplained"],
        "action_count": len(action_probes),
        "selector_comparable_action_count": sum(
            row["complete"] and not row["fallback"] for row in probe_analyses
        ),
        "selector_divergence_count": sum(
            row["selector_diverged"] for row in probe_analyses
        ),
        "mixed_comparable_action_count": sum(
            row["mixed_comparable"] for row in probe_analyses
        ),
        "mixed_selector_divergence_count": sum(
            row["mixed_selector_diverged"] for row in probe_analyses
        ),
        "dead_only_selection_action_count": sum(
            row["dead_only_selected"] for row in probe_analyses
        ),
        "avoidable_critical_release_action_count": sum(
            row["avoidable_critical_release"] for row in probe_analyses
        ),
        "critical_leases_selected_for_release": sum(
            row["selected_critical_leases"] for row in probe_analyses
        ),
        "terminal_leases_selected_for_release": sum(
            row["selected_terminal_leases"] for row in probe_analyses
        ),
        "fallback_action_count": sum(row["fallback"] for row in probe_analyses),
        "incomplete_enumeration_action_count": sum(
            not row["complete"] for row in probe_analyses
        ),
        "selected_revoked_mismatch_count": sum(
            not row["selected_revoked_match"] for row in probe_analyses
        ),
        "expected_selector_mismatch_count": sum(
            not row["expected_selector_match"] for row in probe_analyses
        ),
        "nonadmitted_action_outcome_count": sum(
            not row["actual_outcome_admitted"] for row in probe_analyses
        ),
        "prediction_inconsistent_action_count": sum(
            not row["prediction_consistent"] for row in probe_analyses
        ),
        "unclassified_release_action_count": sum(
            not row["selected_subset_classified"] or bool(row["unclassified_lease_ids"])
            for row in probe_analyses
        ),
        "unclassified_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["unclassified_lease_ids"]
            }
        ),
        "live_state_unavailable_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["live_state_unavailable_lease_ids"]
            }
        ),
        "critical_signal_false_negative_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["critical_signal_false_negative_lease_ids"]
            }
        ),
        "critical_protection_false_negative_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["critical_protection_false_negative_lease_ids"]
            }
        ),
        "terminal_protection_false_positive_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["terminal_protection_false_positive_lease_ids"]
            }
        ),
        "terminal_protection_before_ack_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["terminal_protection_before_ack_lease_ids"]
            }
        ),
        "terminal_protection_after_ack_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id in row["terminal_protection_after_ack_lease_ids"]
            }
        ),
        "positive_live_weight_lease_ids": sorted(
            {
                lease_id
                for row in probe_analyses
                for lease_id, weight in row["live_critical_path_weights"].items()
                if float(weight) > 0.0
            }
        ),
        "probe_duration_ms_p95": round(
            _percentile(
                [
                    float(observation["probe"].get("probe_duration_ns", 0)) / 1e6
                    for _, observation in action_probes
                ],
                0.95,
            ),
            6,
        )
        if action_probes
        else 0.0,
    }


def _pct_change(candidate: float, baseline: float) -> float:
    return 100.0 * (candidate / baseline - 1.0)


def _paired_ci95(values: list[float]) -> dict[str, Any]:
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values) if len(values) > 1 else 0.0
    t_critical = 3.182446 if len(values) == 4 else 1.96
    half_width = t_critical * stdev / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": round(mean, 6),
        "sample_stdev": round(stdev, 6),
        "ci95_low": round(mean - half_width, 6),
        "ci95_high": round(mean + half_width, 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
        "method": "paired_t_interval_df3"
        if len(values) == 4
        else "normal_approximation",
    }


def summarize(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm = {arm: [row for row in sessions if row["arm"] == arm] for arm in ARMS}
    cells = {arm: _cell(selected) for arm, selected in by_arm.items()}
    baseline = cells[BASELINE_ARM]
    candidate = cells[CANDIDATE_ARM]
    paired = []
    for repeat_index in range(REPEATS):
        selected = {
            row["arm"]: row
            for row in sessions
            if int(row["repeat_index"]) == repeat_index
        }
        baseline_cell = _cell([selected[BASELINE_ARM]])
        candidate_cell = _cell([selected[CANDIDATE_ARM]])
        paired.append(
            {
                "repeat_index": repeat_index,
                "workflow_order_matched": selected[BASELINE_ARM]["workflow_order"]
                == selected[CANDIDATE_ARM]["workflow_order"],
                "jct_gain_pct": round(
                    -_pct_change(
                        candidate_cell["workflow_jct_ms_mean"],
                        baseline_cell["workflow_jct_ms_mean"],
                    ),
                    6,
                ),
                "throughput_gain_pct": round(
                    _pct_change(
                        candidate_cell["throughput_workflows_per_s_mean"],
                        baseline_cell["throughput_workflows_per_s_mean"],
                    ),
                    6,
                ),
                "p95_jct_gain_pct": round(
                    -_pct_change(
                        candidate_cell["workflow_jct_ms_p95"],
                        baseline_cell["workflow_jct_ms_p95"],
                    ),
                    6,
                ),
                "computed_token_change_pct": round(
                    _pct_change(
                        candidate_cell["computed_tokens"],
                        baseline_cell["computed_tokens"],
                    ),
                    6,
                ),
                "compute_amplification_change_pct": round(
                    _pct_change(
                        candidate_cell["compute_amplification"],
                        baseline_cell["compute_amplification"],
                    ),
                    6,
                ),
                "slo_goodput_gain_pct": round(
                    _pct_change(
                        candidate_cell["slo_goodput_requests_per_s"],
                        baseline_cell["slo_goodput_requests_per_s"],
                    ),
                    6,
                ),
                "candidate_actions": candidate_cell["action_count"],
                "candidate_mixed_actions": candidate_cell[
                    "mixed_comparable_action_count"
                ],
                "candidate_mixed_selector_divergences": candidate_cell[
                    "mixed_selector_divergence_count"
                ],
                "candidate_dead_only_selections": candidate_cell[
                    "dead_only_selection_action_count"
                ],
                "candidate_avoidable_critical_releases": candidate_cell[
                    "avoidable_critical_release_action_count"
                ],
            }
        )
    comparison = {
        "candidate": CANDIDATE_ARM,
        "baseline": BASELINE_ARM,
        "mean_jct_gain_pct": round(
            -_pct_change(
                candidate["workflow_jct_ms_mean"],
                baseline["workflow_jct_ms_mean"],
            ),
            6,
        ),
        "throughput_gain_pct": round(
            _pct_change(
                candidate["throughput_workflows_per_s_mean"],
                baseline["throughput_workflows_per_s_mean"],
            ),
            6,
        ),
        "p95_jct_change_pct": round(
            _pct_change(
                candidate["workflow_jct_ms_p95"],
                baseline["workflow_jct_ms_p95"],
            ),
            6,
        ),
        "computed_token_change_pct": round(
            _pct_change(candidate["computed_tokens"], baseline["computed_tokens"]),
            6,
        ),
        "compute_amplification_change_pct": round(
            _pct_change(
                candidate["compute_amplification"],
                baseline["compute_amplification"],
            ),
            6,
        ),
        "computed_tokens_per_completed_request_change_pct": round(
            _pct_change(
                candidate["computed_tokens_per_completed_request"],
                baseline["computed_tokens_per_completed_request"],
            ),
            6,
        ),
        "slo_goodput_gain_pct": round(
            _pct_change(
                candidate["slo_goodput_requests_per_s"],
                baseline["slo_goodput_requests_per_s"],
            ),
            6,
        ),
        "allocated_gpu_hours_per_request_change_pct": round(
            _pct_change(
                candidate["allocated_gpu_hours_per_completed_request"],
                baseline["allocated_gpu_hours_per_completed_request"],
            ),
            6,
        ),
        "critical_continuation_recompute_change_pct": round(
            _pct_change(
                candidate["critical_continuation_computed_tokens"],
                baseline["critical_continuation_computed_tokens"],
            ),
            6,
        ),
        "critical_release_difference": (
            candidate["critical_leases_selected_for_release"]
            - baseline["critical_leases_selected_for_release"]
        ),
    }
    paired_statistics = {
        metric: _paired_ci95([float(row[metric]) for row in paired])
        for metric in (
            "jct_gain_pct",
            "throughput_gain_pct",
            "p95_jct_gain_pct",
            "computed_token_change_pct",
            "compute_amplification_change_pct",
            "slo_goodput_gain_pct",
        )
    }
    return {
        "cells": cells,
        "comparison": comparison,
        "paired": paired,
        "paired_statistics": paired_statistics,
    }


def evaluate(
    sessions: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected_keys = {(repeat, arm) for repeat in range(REPEATS) for arm in ARMS}
    actual_keys = {(int(row["repeat_index"]), str(row["arm"])) for row in sessions}
    workflows = [row for session in sessions for row in session["workflow_rows"]]
    requests = [row for workflow in workflows for row in workflow["request_rows"]]
    states = [row for workflow in workflows for row in workflow["state_rows"]]
    terminal_truths = [
        row for workflow in workflows for row in workflow["terminal_truth_rows"]
    ]
    submit_terminal_truths = [
        row for row in terminal_truths if row.get("terminal_reason") == "submit_marker"
    ]
    budget_terminal_truths = [
        row for row in terminal_truths if row.get("terminal_reason") == "step_budget"
    ]
    cells = summary["cells"]
    baseline = cells[BASELINE_ARM]
    candidate = cells[CANDIDATE_ARM]
    session_retention_audits = [
        _session_retention_integrity(session) for session in sessions
    ]
    final_retention_audit = _final_retention_integrity(sessions, environment)
    expected_per_arm_leases = int(
        config["measurement"]["expected_acquired_source_leases"]
    ) // len(ARMS)
    expected_per_arm_submit_leases = int(
        config["measurement"]["expected_submit_terminal_leases"]
    ) // len(ARMS)
    expected_per_arm_budget_no_lease = int(
        config["measurement"]["expected_budget_terminal_without_lease"]
    ) // len(ARMS)
    integrity = {
        "session_matrix_exact": len(sessions)
        == int(config["measurement"]["expected_sessions"])
        and actual_keys == expected_keys,
        "workflow_run_count_exact": len(workflows)
        == config["measurement"]["expected_workflow_runs"],
        "request_count_exact": len(requests)
        == config["measurement"]["expected_requests"],
        "paired_workflow_order_exact": all(
            row["workflow_order_matched"] for row in summary["paired"]
        ),
        "workflow_population_exact": all(
            set(session["workflow_order"]) == set(WORKFLOW_IDS) for session in sessions
        ),
        "real_overlap_observed": all(
            int(session["realized_max_overlap"]) >= 4 for session in sessions
        ),
        "critical_state_accounted": len(states)
        == config["measurement"]["expected_critical_states"]
        and all(isinstance(row.get("lease_id"), str) for row in states),
        "terminal_truth_count_exact": len(terminal_truths)
        == config["measurement"]["expected_terminal_truths"],
        "submit_terminal_lease_semantics_exact": len(submit_terminal_truths)
        == int(config["measurement"]["expected_submit_terminal_leases"])
        and all(isinstance(row.get("lease_id"), str) for row in submit_terminal_truths),
        "budget_terminal_no_lease_semantics_exact": len(budget_terminal_truths)
        == int(config["measurement"]["expected_budget_terminal_without_lease"])
        and all(row.get("lease_id") is None for row in budget_terminal_truths),
        "source_lease_count_exact": all(
            int(cell["source_lease_count"]) == expected_per_arm_leases
            for cell in cells.values()
        ),
        "per_arm_terminal_counts_exact": all(
            int(cell["submit_terminal_lease_count"]) == expected_per_arm_submit_leases
            and int(cell["budget_terminal_without_lease_count"])
            == expected_per_arm_budget_no_lease
            for cell in cells.values()
        ),
        "request_completion_exact": all(bool(row.get("completed")) for row in requests),
        "state_results_explained": all(
            int(cell["unexplained_state_result_count"]) == 0 for cell in cells.values()
        ),
        "engine_state_counters_exact": all(
            int(
                cell["hard_counter_deltas"].get(
                    "hard_continuation_critical_pending_updates", 0
                )
            )
            == int(cell["state_statuses"].get("updated", 0))
            and int(
                cell["hard_counter_deltas"].get(
                    "hard_continuation_pending_late_updates", 0
                )
            )
            == int(cell["state_statuses"].get("late", 0))
            and int(
                cell["hard_counter_deltas"].get("hard_continuation_terminal_updates", 0)
            )
            == int(cell["terminal_update_statuses"].get("released", 0))
            and int(
                cell["hard_counter_deltas"].get("hard_continuation_state_missing", 0)
            )
            == int(cell["state_statuses"].get("missing", 0))
            + int(cell["terminal_update_statuses"].get("missing", 0))
            for cell in cells.values()
        ),
        "action_live_state_enumerated": all(
            not cell["live_state_unavailable_lease_ids"] for cell in cells.values()
        ),
        "scientific_status_valid": all(
            bool(session["hard_scientific_status"]["valid"]) for session in sessions
        ),
        "session_retention_terminal_only": all(
            audit["passed"] for audit in session_retention_audits
        ),
        "final_reset_retention_zero": bool(final_retention_audit["passed"]),
    }
    action_integrity = {
        "no_progress_fallback": all(
            int(cell["fallback_action_count"]) == 0 for cell in cells.values()
        ),
        "subset_enumeration_complete": all(
            int(cell["incomplete_enumeration_action_count"]) == 0
            for cell in cells.values()
        ),
        "selected_equals_revoked": all(
            int(cell["selected_revoked_mismatch_count"]) == 0 for cell in cells.values()
        ),
        "arm_selector_exact": all(
            int(cell["expected_selector_mismatch_count"]) == 0
            for cell in cells.values()
        ),
        "release_truth_classified": all(
            int(cell["unclassified_release_action_count"]) == 0
            for cell in cells.values()
        ),
        "admission_outcome_exact": all(
            int(cell["nonadmitted_action_outcome_count"]) == 0
            and int(cell["prediction_inconsistent_action_count"]) == 0
            for cell in cells.values()
        ),
    }
    candidate_request_count = int(candidate["requests"])
    baseline_request_count = int(baseline["requests"])
    informative = {
        "candidate_actions_exercised": int(candidate["action_count"])
        >= int(config["gates"]["min_candidate_actions"]),
        "candidate_uniform_prior_exercised": candidate["initial_critical_path_weights"]
        == {1.0: candidate_request_count},
        "candidate_conservative_initial_state_exercised": candidate[
            "initial_continuation_states"
        ]
        == {"critical_pending": candidate_request_count},
        "candidate_initial_latch_contract_exercised": candidate[
            "initial_continuation_latches"
        ]
        == {CANDIDATE_INITIAL_CONTINUATION_LATCHED: candidate_request_count},
        "candidate_prior_visible_during_action": bool(
            candidate["positive_live_weight_lease_ids"]
        ),
        "baseline_zero_prior_exercised": baseline["initial_critical_path_weights"]
        == {0.0: baseline_request_count},
        "baseline_unresolved_initial_state_exercised": baseline[
            "initial_continuation_states"
        ]
        == {"unresolved": baseline_request_count},
        "baseline_initial_latch_disabled": baseline[
            "initial_continuation_latches"
        ]
        == {False: baseline_request_count},
        "candidate_critical_ack_pairs_exercised": int(
            candidate["critical_ack_pair_count"]
        )
        > 0,
        "candidate_terminal_updates_exercised": int(
            candidate["terminal_update_requested_count"]
        )
        == int(config["measurement"]["expected_candidate_terminal_updates"]),
    }
    causal_state = {
        "candidate_atomic_critical_class_complete": not candidate[
            "critical_signal_false_negative_lease_ids"
        ],
        "candidate_critical_protection_complete": not candidate[
            "critical_protection_false_negative_lease_ids"
        ],
        "candidate_terminal_updates_valid": int(
            candidate["invalid_terminal_update_count"]
        )
        == 0,
        "candidate_terminal_protection_cleared_after_ack": not candidate[
            "terminal_protection_after_ack_lease_ids"
        ],
        "baseline_has_no_terminal_updates": int(
            baseline["terminal_update_requested_count"]
        )
        == 0,
        "candidate_avoids_avoidable_critical_release": int(
            candidate["avoidable_critical_release_action_count"]
        )
        == 0,
    }
    if CANDIDATE_WAIT_FOR_STATE_RPC:
        causal_state["candidate_state_rpc_completes_before_own_child"] = int(
            candidate["critical_ack_before_child_count"]
        ) == int(candidate["critical_ack_pair_count"])
    else:
        causal_state.update(
            {
                "candidate_atomic_eligibility_latch_complete": candidate[
                    "initial_continuation_latches"
                ]
                == {True: candidate_request_count},
                "candidate_nonblocking_state_path_exercised": int(
                    candidate["critical_ack_before_child_count"]
                )
                < int(candidate["critical_ack_pair_count"]),
                "candidate_initial_latch_arrival_exercised": int(
                    candidate["hard_counter_deltas"].get(
                        "hard_arrival_event_latched",
                        0,
                    )
                )
                > 0,
                "candidate_no_logical_late_arrivals": int(
                    candidate["hard_counter_deltas"].get(
                        "hard_arrival_event_late",
                        0,
                    )
                )
                == 0,
            }
        )
    comparison = summary["comparison"]
    threshold = float(config["gates"]["min_jct_or_throughput_gain_pct"])
    other_limit = float(config["gates"]["max_other_primary_regression_pct"])
    jct_gain = float(comparison["mean_jct_gain_pct"])
    throughput_gain = float(comparison["throughput_gain_pct"])
    positive_primary_repeats = sum(
        float(row["jct_gain_pct"]) > threshold
        or float(row["throughput_gain_pct"]) > threshold
        for row in summary["paired"]
    )
    performance = {
        "jct_or_throughput_positive": jct_gain > threshold
        or throughput_gain > threshold,
        "primary_gain_repeated": positive_primary_repeats
        >= int(config["gates"]["min_positive_primary_repeats"]),
        "paired_primary_ci95_support": float(
            summary["paired_statistics"]["jct_gain_pct"]["ci95_low"]
        )
        > 0.0
        or float(summary["paired_statistics"]["throughput_gain_pct"]["ci95_low"]) > 0.0,
        "other_primary_guardrail": jct_gain >= -other_limit
        and throughput_gain >= -other_limit,
        "repeat_jct_guardrail": min(
            float(row["jct_gain_pct"]) for row in summary["paired"]
        )
        >= -float(config["gates"]["max_repeat_jct_regression_pct"]),
        "p95_jct_guardrail": float(comparison["p95_jct_change_pct"])
        <= float(config["gates"]["max_p95_jct_regression_pct"]),
        "computed_token_guardrail": float(comparison["computed_token_change_pct"])
        <= float(config["gates"]["max_computed_token_increase_pct"]),
        "slo_goodput_guardrail": float(comparison["slo_goodput_gain_pct"])
        >= -float(config["gates"]["max_slo_goodput_regression_pct"]),
        "request_reliability_exact": int(candidate["failed_requests"]) == 0
        and int(baseline["failed_requests"]) == 0
        and int(candidate["oom_count"]) == 0
        and int(baseline["oom_count"]) == 0,
    }
    if not all(integrity.values()):
        status = _status("HOLD", "INTEGRITY")
    elif not all(action_integrity.values()):
        status = _status("HOLD", "ACTION_INTEGRITY")
    elif not all(informative.values()):
        status = _status("HOLD", "UNINFORMATIVE")
    elif not all(causal_state.values()):
        status = _status("HOLD", "CAUSAL_STATE")
    elif all(performance.values()):
        status = _status("GO", "FRESH_CLOSED_LOOP_SWEBENCH")
    else:
        status = _status("HOLD", "COST_TRANSFER")
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "action_integrity_passed": all(action_integrity.values()),
        "informative_passed": all(informative.values()),
        "causal_state_passed": all(causal_state.values()),
        "selector_passed": all(causal_state.values()),
        "performance_passed": all(performance.values()),
        "integrity_checks": integrity,
        "action_integrity_checks": action_integrity,
        "informative_checks": informative,
        "causal_state_checks": causal_state,
        "selector_checks": causal_state,
        "performance_checks": performance,
        "session_retention_audits": session_retention_audits,
        "final_retention_audit": final_retention_audit,
        "paired_primary_positive_repeats": positive_primary_repeats,
        "performance_results_are_exploratory": True,
        "scope": (
            "six_e1c_main_workflows_causal_state_replay_single_4090_"
            f"{PROFILE}"
        ),
    }


def execute(output_root: Path, command: str) -> tuple[Path, dict[str, Any]]:
    check, workflows = preflight(output_root)
    if not check["passed"]:
        raise RuntimeError(f"{GATE_LABEL} preflight failed")
    run_dir = output_root / RUN_ID
    for subdir in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    config = _config(workflows)
    _write_json(run_dir / "summary/preflight.json", check)
    _write_json(run_dir / "config/resolved.json", config)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    started = datetime.now(UTC)
    try:
        sessions, environment = asyncio.run(
            collect(workflows, run_dir / "raw/hard_runtime_trace.jsonl")
        )
        summary = summarize(sessions)
        decision = evaluate(sessions, summary, config, environment)
    except BaseException as error:
        _write_json(
            run_dir / "summary/failure.json",
            {
                "status": _status("FAILED", "RUNTIME"),
                "exception_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    finished = datetime.now(UTC)
    result = {
        "schema_version": f"ml_ttl_{GATE_LABEL.lower()}_swebench_result_v1",
        "experiment_id": EXPERIMENT_ID,
        "profile": PROFILE,
        "run_id": RUN_ID,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "summary": summary,
        "decision": decision,
        "claim_boundary": list(CLAIM_BOUNDARY),
    }
    _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
    _write_jsonl(
        run_dir / "raw/hard_lease_trace.jsonl",
        [
            {"session_id": session["session_id"], **row}
            for session in sessions
            for row in session["hard_lease_events"]
        ],
    )
    _write_jsonl(
        run_dir / "raw/hard_admission_trace.jsonl",
        [
            {"session_id": session["session_id"], **row}
            for session in sessions
            for row in session["hard_admission_observations"]
        ],
    )
    _write_json(run_dir / "summary/result.json", result)
    _write_json(run_dir / "summary/decision.json", decision)
    _write_json(run_dir / "env/environment.json", environment)
    _write_json(
        run_dir / "hashes/source_manifest.json",
        {str(path): _sha256(path) for path in dict.fromkeys(_source_paths())},
    )
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = _sha256(artifact)
    _write_json(run_dir / "hashes/manifest.json", manifest)
    return run_dir, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e1u",
    )
    parser.add_argument(
        "--profile",
        choices=(P4T_PROFILE, P4U_PROFILE),
        default=P4T_PROFILE,
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    configure_profile(args.profile)
    if not args.execute:
        check, _ = preflight(args.output_root)
        print(json.dumps(check, indent=2, sort_keys=True))
        raise SystemExit(0 if check["passed"] else 2)
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.output_root, command)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
