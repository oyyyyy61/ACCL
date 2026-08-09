"""Run the P4g fresh-workflow deployable-source prospective canary."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import shlex
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import e1t_online_load_canary as e1t  # noqa: E402
from ml_ttl import p4b_factorized_headroom as p4b  # noqa: E402
from ml_ttl import p4e_event_time_selective_canary as p4e  # noqa: E402
from ml_ttl import p4f_order_robustness_canary as p4f  # noqa: E402
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4g_20260801_qwen3_8b_single_4090_fresh_prospective_v1"
P4F_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u"
    / "p4f_20260801_qwen3_8b_single_4090_order_robustness_v1"
)
P4F_RESULT = P4F_RUN_DIR / "summary/result.json"
P4F_CONFIG = P4F_RUN_DIR / "config/resolved.json"
P4F_SOURCE_MANIFEST = P4F_RUN_DIR / "hashes/source_manifest.after.json"
P4F_RESULT_SHA256 = "f48b827f378618177a81d5dc2f22094ad7aa4b504b7c2db02d7974bbc66b452f"
P4F_RUNNER_SHA256 = "a79db24c38993cecbf989bbfaac1cd4c438fa172f554744211d144d7a6a50be5"
E1U_V1_CONFIG = (
    PROJECT_ROOT
    / "experiments/e1u/configs/open_loop_load_calibration_single_4090_v1.json"
)
E1O_SELECTED = (
    PROJECT_ROOT
    / "results/e1o"
    / "e1o_20260730_qwen3_8b_single_4090_frozen_gate_canary_v1"
    / "config/selected_workflows.json"
)

FRESH_SELECTION_SEED = 2026080107
COLLECTION_SEED = 2026080108
EXPECTED_PRIOR_PHYSICAL_WORKFLOWS = 55
EXPECTED_SOURCE_LEASES_PER_SESSION = 25
EXPECTED_WORKFLOW_IDS = (
    "scenario_l::e1h-workflow-0038",
    "scenario_g::e1h-workflow-0008",
    "scenario_f::e1h-workflow-0052",
    "scenario_i::e1h-workflow-0065",
    "scenario_h::e1h-workflow-0117",
    "scenario_h::e1h-workflow-0112",
    "scenario_f::e1h-workflow-0042",
    "scenario_g::e1h-workflow-0096",
    "scenario_h::e1h-workflow-0101",
    "scenario_k::e1h-workflow-0079",
    "scenario_f::e1h-workflow-0120",
    "scenario_f::e1h-workflow-0001",
    "scenario_j::e1h-workflow-0158",
    "scenario_j::e1h-workflow-0043",
    "scenario_i::e1h-workflow-0160",
)
REPEATS = len(p4f.ORDER_DESIGN)
EXPECTED_SESSIONS = REPEATS * len(p4e.ARMS)
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * len(EXPECTED_WORKFLOW_IDS)

CLAIM_BOUNDARY = (
    (
        "P4g freezes the P4e ACCL mechanism, thresholds, load, and P4f crossed "
        "order design."
    ),
    (
        "It replaces the hindsight reuse source filter with the deployable "
        "frozen gated-conditional TTL source policy."
    ),
    (
        "The fifteen workflows are selected from frozen predictions after "
        "excluding all fifty-five prior physical workflow IDs; labels and reuse "
        "outcomes do not participate in selection."
    ),
    (
        "These workflows are fresh for physical ACCL execution, while their E1n "
        "corpus outcomes already exist locally; this remains a transfer canary "
        "rather than an independent newly collected population."
    ),
    (
        "A positive result can advance a fresh-corpus, three-load comparison but "
        "cannot authorize a paper-level performance claim."
    ),
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def prior_physical_workflow_ids() -> frozenset[str]:
    e1u = json.loads(E1U_V1_CONFIG.read_text(encoding="utf-8"))
    p4f_config = json.loads(P4F_CONFIG.read_text(encoding="utf-8"))
    e1o = json.loads(E1O_SELECTED.read_text(encoding="utf-8"))
    ids = {str(value) for value in e1u["selection"]["excluded_workflow_ids"]}
    ids.update(str(row["workflow_id"]) for row in p4f_config["selected_workflows"])
    ids.update(str(row["workflow_id"]) for row in e1o)
    return frozenset(ids)


def prospective_config() -> dict[str, Any]:
    config = copy.deepcopy(load_config(p4e.BASE_CONFIG))
    selection = config["selection"]
    selection.update(
        {
            "source_population": (
                "E1n frozen prediction population excluding every prior physical "
                "workflow through P4f"
            ),
            "selection_seed": FRESH_SELECTION_SEED,
            "selection_rule": (
                "three minimum sha256(selection_seed:workflow_id) per frozen "
                "topology and gate-action stratum"
            ),
            "label_blind_to_physical_outcomes": True,
            "excluded_workflow_ids": sorted(prior_physical_workflow_ids()),
            "resolved_workflow_ids": list(EXPECTED_WORKFLOW_IDS),
        }
    )
    return config


def deployable_ttls(spec: dict[str, Any]) -> list[float]:
    return p4b._base_ttls(spec)


def _source_paths(config: dict[str, Any]) -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                P4F_RESULT,
                P4F_CONFIG,
                P4F_SOURCE_MANIFEST,
                E1U_V1_CONFIG,
                E1O_SELECTED,
                *p4e._source_paths(config),
            )
        )
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    config = prospective_config()
    workflows = e1t.select_workflows(config)
    selected_ids = tuple(str(row["workflow_id"]) for row in workflows)
    prior_ids = prior_physical_workflow_ids()
    funnel = p4b._selection_funnel(workflows)
    parent = json.loads(P4F_RESULT.read_text(encoding="utf-8"))
    parent_sources = json.loads(P4F_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    p4f_runner = str(Path(p4f.__file__).resolve())
    strata = Counter(
        (str(row["workflow_type"]), str(row["gate_action"])) for row in workflows
    )
    source_paths = _source_paths(config)
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "p4f_result_frozen": p4b._sha256(P4F_RESULT) == P4F_RESULT_SHA256,
        "p4f_runner_frozen": (
            p4b._sha256(Path(p4f.__file__)) == P4F_RUNNER_SHA256
            and parent_sources.get(p4f_runner) == P4F_RUNNER_SHA256
        ),
        "p4f_gate_passed": (
            parent["decision"]["status"] == "GO_ORDER_ROBUST"
            and bool(parent["decision"]["integrity_passed"])
        ),
        "mechanism_parameters_frozen": (
            p4e.INGRESS_GRACE_MS == 250.0
            and p4e.POST_ARRIVAL_CAP_MS == 1000.0
            and p4e.EPISODE_MIN_ATTEMPTS == 2
            and p4e.EPISODE_MIN_BLOCKED_MS == 0.0
            and p4e.SUBSET_LIMIT == 3
            and p4e.OFFERED_WORKFLOWS_PER_S == 3.8
        ),
        "prior_physical_inventory_exact": (
            len(prior_ids) == EXPECTED_PRIOR_PHYSICAL_WORKFLOWS
        ),
        "prospective_ids_frozen": selected_ids == EXPECTED_WORKFLOW_IDS,
        "prior_physical_ids_excluded": set(selected_ids).isdisjoint(prior_ids),
        "selection_strata_exact": strata
        == {
            ("join", "fallback"): 3,
            ("join", "retain"): 3,
            ("race", "fallback"): 3,
            ("race", "retain"): 3,
            ("screen", "retain"): 3,
        },
        "deployable_selection_funnel_frozen": funnel
        == {
            "workflow_count": 15,
            "continuation_count": 24,
            "base_selected_sources": 25,
            "oracle_selected_sources": 18,
            "filtered_false_positive_sources": 7,
        },
        "source_manifest_hashable": bool(source_paths)
        and all(
            path.is_file() and len(p4b._sha256(path)) == 64 for path in source_paths
        ),
    }
    return (
        {
            "passed": all(checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "arms": list(p4e.ARMS),
            "order_design": list(p4f.ORDER_DESIGN),
            "fresh_selection_seed": FRESH_SELECTION_SEED,
            "prior_physical_workflow_count": len(prior_ids),
            "selected_workflow_ids": list(selected_ids),
            "selection_funnel": funnel,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
    )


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
        "arms": list(p4e.ARMS),
        "load_levels": [
            {
                "name": "overload",
                "interarrival_ms": 1000.0 / p4e.OFFERED_WORKFLOWS_PER_S,
            }
        ],
        "repeats": REPEATS,
        "expected_sessions": EXPECTED_SESSIONS,
        "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
        "session_timeout_s": 120,
        "seed": COLLECTION_SEED,
    }
    original_arms = e1t.ARMS
    original_ttl_values = e1t.ttl_values
    original_arm_order = e1t.arm_order
    original_workflow_order = e1t.workflow_order
    original_build = CurrentVLLMContinuumAdapter.build_kv_params
    protected_program_ttls: dict[str, float] = {}

    def ttl_values(spec: dict[str, Any], _arm: str) -> list[float]:
        return deployable_ttls(spec)

    def build_kv_params(
        self: CurrentVLLMContinuumAdapter,
        **kwargs: Any,
    ) -> dict[str, Any]:
        program_id = str(kwargs["program_id"])
        turn_index = int(kwargs["turn_index"])
        arm = str(kwargs["mode"]).removeprefix("e1t_")
        policy = p4e.ARM_POLICIES.get(arm)
        if policy is None:
            raise ValueError(f"unsupported P4g arm: {arm}")
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4g_event_time_selective_prospective",
                "hindsight_reuse_filter": False,
                "logical_ttl_source": "frozen_gated_conditional_deployable",
                "physical_ingress_grace_ms": (
                    None if arm == p4e.SHORT_ARM else p4e.INGRESS_GRACE_MS
                ),
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "admission_scope": "all_requests",
                "hard_admission_policy": policy,
            }
        )
        kwargs.update(
            {
                "arrival_claim_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": policy,
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": (p4e.EPISODE_MIN_BLOCKED_MS),
                "hard_admission_subset_limit": p4e.SUBSET_LIMIT,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4g_fresh_workflow_prospective",
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_logical_ttl = protected_program_ttls.get(program_id)
        if retained_logical_ttl is not None:
            physical_ttl = p4e.physical_ttl_ms(retained_logical_ttl, arm)
            decision.update(
                {
                    "source_model_ttl_ms": retained_logical_ttl,
                    "physical_source_ttl_ms": physical_ttl,
                    "event_time_enabled": True,
                }
            )
            kwargs.update(
                {
                    "ttl_ms": physical_ttl,
                    "ttl_decision": decision,
                    "hard_lease_enabled": True,
                    "hard_lease_arrival_max_ms": p4e.POST_ARRIVAL_CAP_MS,
                    "hard_lease_logical_ttl_ms": retained_logical_ttl,
                    "hard_lease_event_time_enabled": True,
                }
            )
        return original_build(self, **kwargs)

    e1t.ARMS = p4e.ARMS
    e1t.ttl_values = ttl_values
    e1t.arm_order = p4f.factorial_arm_order
    e1t.workflow_order = p4f.factorial_workflow_order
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
        design = p4f.order_cell(int(session["repeat_index"]))
        session.update(
            {
                "order_cell_id": (
                    f"{design['arm_order_id']}::{design['workflow_order_id']}"
                ),
                "factorial_arm_order": design["arm_order_id"],
                "factorial_workflow_order": design["workflow_order_id"],
                "factorial_workflow_shift": design["workflow_shift"],
            }
        )
    environment.update(
        {
            "p4g_order_design": list(p4f.ORDER_DESIGN),
            "p4g_source_policy": "frozen_gated_conditional_deployable",
            "p4g_fresh_selection_seed": FRESH_SELECTION_SEED,
        }
    )
    return sessions, environment


@contextmanager
def _summary_runtime() -> Iterator[None]:
    saved = (
        p4e.REPEATS,
        p4e.EXPECTED_SESSIONS,
        p4e.EXPECTED_WORKFLOW_RUNS,
    )
    p4e.REPEATS = REPEATS
    p4e.EXPECTED_SESSIONS = EXPECTED_SESSIONS
    p4e.EXPECTED_WORKFLOW_RUNS = EXPECTED_WORKFLOW_RUNS
    try:
        yield
    finally:
        (
            p4e.REPEATS,
            p4e.EXPECTED_SESSIONS,
            p4e.EXPECTED_WORKFLOW_RUNS,
        ) = saved


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    with _summary_runtime():
        mechanism = p4e.summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
    return {
        "mechanism": mechanism,
        "order_cells": p4f._order_cells(sessions, mechanism),
        "factor_levels": p4f._factor_levels(sessions),
        "order_integrity": p4f._order_integrity(sessions, workflows),
        "prospective_selection": {
            "selection_seed": FRESH_SELECTION_SEED,
            "workflow_ids": [str(row["workflow_id"]) for row in workflows],
            "prior_physical_workflow_count": len(prior_physical_workflow_ids()),
            "prior_physical_ids_excluded": set(EXPECTED_WORKFLOW_IDS).isdisjoint(
                prior_physical_workflow_ids()
            ),
            "source_policy": "frozen_gated_conditional_deployable",
            "hindsight_reuse_filter": False,
            "selection_funnel": p4b._selection_funnel(workflows),
        },
    }


def evaluate(summary: dict[str, Any]) -> dict[str, Any]:
    mechanism = summary["mechanism"]
    cells = mechanism["cells"]
    primary = mechanism["comparisons"]["selective_vs_grace"]
    vs_short = mechanism["comparisons"]["selective_vs_short"]
    vs_coarse = mechanism["comparisons"]["selective_vs_coarse"]
    order_rows = summary["order_cells"]
    primary_rows = [row["comparisons"]["selective_vs_grace"] for row in order_rows]
    selective = cells[p4e.SELECTIVE_ARM]
    coarse = cells[p4e.COARSE_ARM]
    selective_counters = selective["hard_admission_counters"]
    telemetry = mechanism["telemetry"]["integrity_checks"]
    matrix = mechanism["session_matrix"]
    selection = summary["prospective_selection"]
    integrity = {
        "balanced_cells": all(
            int(cells[arm]["sessions"]) == REPEATS
            and int(cells[arm]["workflow_runs"]) == REPEATS * 15
            for arm in p4e.ARMS
        ),
        "fresh_selection_exact": (
            tuple(selection["workflow_ids"]) == EXPECTED_WORKFLOW_IDS
            and int(selection["prior_physical_workflow_count"])
            == EXPECTED_PRIOR_PHYSICAL_WORKFLOWS
            and bool(selection["prior_physical_ids_excluded"])
            and not bool(selection["hindsight_reuse_filter"])
        ),
        "deployable_selection_funnel": selection["selection_funnel"]
        == {
            "workflow_count": 15,
            "continuation_count": 24,
            "base_selected_sources": 25,
            "oracle_selected_sources": 18,
            "filtered_false_positive_sources": 7,
        },
        "hard_lease_sources": all(
            int(cells[arm]["hard_lease_sources"])
            == REPEATS * EXPECTED_SOURCE_LEASES_PER_SESSION
            for arm in p4e.ARMS
        ),
        "hard_scientific_valid": all(
            bool(cells[arm]["hard_scientific_valid"]) for arm in p4e.ARMS
        ),
        "exact_telemetry": all(bool(value) for value in telemetry.values()),
        "runtime_vllm_matches": bool(
            mechanism["runtime_provenance"]["vllm_module_matches"]
        ),
        "session_matrix": (
            int(matrix["session_count"]) == EXPECTED_SESSIONS
            and int(matrix["workflow_run_count"]) == EXPECTED_WORKFLOW_RUNS
            and int(matrix["unique_cells"]) == EXPECTED_SESSIONS
            and bool(matrix["workflow_population_matched"])
            and bool(matrix["paired_workflow_order_matched"])
        ),
        "prediction_consistent": int(
            selective_counters.get("hard_admission_prediction_mismatches", -1)
        )
        == 0,
        "order_matrix_integrity": all(summary["order_integrity"].values()),
    }
    positive_jct_cells = sum(
        float(row["mean_jct_improvement_pct"]) > 0.0 for row in primary_rows
    )
    positive_throughput_cells = sum(
        float(row["throughput_change_pct"]) > 0.0 for row in primary_rows
    )
    selective_average = p4e._average_action_leases(selective)
    coarse_average = p4e._average_action_leases(coarse)
    signal = {
        "selective_actions_in_every_cell": all(
            int(row["selective_action"]["events"]) > 0 for row in order_rows
        ),
        "pooled_jct_materiality_ge_2pct": float(primary["mean_jct_improvement_pct"])
        >= 2.0,
        "pooled_throughput_positive": float(primary["throughput_change_pct"]) > 0.0,
        "pooled_p95_noninferior": float(primary["p95_jct_change_pct"]) <= 1.0,
        "pooled_net_jct_vs_short": float(vs_short["mean_jct_improvement_pct"]) > 0.0,
        "release_precision_vs_coarse": (
            selective_average is not None
            and coarse_average is not None
            and selective_average <= coarse_average
        ),
        "jct_noninferior_to_coarse": float(vs_coarse["mean_jct_improvement_pct"])
        >= -5.0,
        "recompute_noninferior_to_coarse": float(vs_coarse["computed_token_change_pct"])
        <= 5.0,
        "positive_jct_order_cells": positive_jct_cells,
        "positive_throughput_order_cells": positive_throughput_cells,
        "at_least_three_jct_cells_positive": positive_jct_cells >= 3,
        "at_least_three_throughput_cells_positive": (positive_throughput_cells >= 3),
        "computed_token_change_vs_grace_pct": float(
            primary["computed_token_change_pct"]
        ),
    }
    core_keys = (
        "selective_actions_in_every_cell",
        "pooled_jct_materiality_ge_2pct",
        "pooled_throughput_positive",
        "pooled_p95_noninferior",
        "pooled_net_jct_vs_short",
        "release_precision_vs_coarse",
        "jct_noninferior_to_coarse",
        "recompute_noninferior_to_coarse",
        "at_least_three_jct_cells_positive",
        "at_least_three_throughput_cells_positive",
    )
    core_signal = all(bool(signal[key]) for key in core_keys)
    partial_signal = (
        float(primary["mean_jct_improvement_pct"]) > 0.0 and positive_jct_cells >= 2
    )
    if not all(integrity.values()):
        status = "HOLD_PROSPECTIVE_RUNTIME_INTEGRITY"
    elif core_signal:
        status = "GO_PROSPECTIVE_TRANSFER_CANARY"
    elif partial_signal:
        status = "CONTINUE_PROSPECTIVE_REPLICATION"
    else:
        status = "HOLD_NO_PROSPECTIVE_TRANSFER"
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "prospective_signal_passed": core_signal,
        "worth_continuing": status
        in (
            "GO_PROSPECTIVE_TRANSFER_CANARY",
            "CONTINUE_PROSPECTIVE_REPLICATION",
        ),
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "selective_vs_grace",
        "computed_tokens_are_a_reported_tradeoff_not_a_primary_gate": True,
        "paper_performance_claim_allowed": False,
        "next_gate": (
            "FRESH_CORPUS_THREE_LOAD_CONTINUUM"
            if status == "GO_PROSPECTIVE_TRANSFER_CANARY"
            else "PROSPECTIVE_TRANSFER_DIAGNOSIS"
        ),
    }


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(exist_ok=False)
    _write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "parent_run_id": p4f.RUN_ID,
            "base_config": str(p4e.BASE_CONFIG),
            "selected_workflows": workflows,
            "selection": {
                "selection_seed": FRESH_SELECTION_SEED,
                "prior_physical_workflow_count": len(prior_physical_workflow_ids()),
                "prior_physical_workflow_ids": sorted(prior_physical_workflow_ids()),
                "source_policy": "frozen_gated_conditional_deployable",
                "hindsight_reuse_filter": False,
                "selection_funnel": p4b._selection_funnel(workflows),
            },
            "order_design": list(p4f.ORDER_DESIGN),
            "frozen_mechanism": {
                "arms": list(p4e.ARMS),
                "arm_policies": p4e.ARM_POLICIES,
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "subset_limit": p4e.SUBSET_LIMIT,
                "offered_workflows_per_s": p4e.OFFERED_WORKFLOWS_PER_S,
                "collection_seed": COLLECTION_SEED,
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    source_paths = _source_paths(config)
    source_hashes_before = {str(path): p4b._sha256(path) for path in source_paths}
    _write_json(run_dir / "hashes/source_manifest.before.json", source_hashes_before)
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_hashes_after = {str(path): p4b._sha256(path) for path in source_paths}
        _write_json(run_dir / "hashes/source_manifest.after.json", source_hashes_after)
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4g")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary)
        _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        _write_jsonl(run_dir / "raw/hard_admission_trace.jsonl", admission_rows)
        _write_json(run_dir / "env/environment.json", environment)
        artifact_checks = {
            "session_count": len(sessions) == EXPECTED_SESSIONS,
            "workflow_run_count": sum(
                len(session["workflow_rows"]) for session in sessions
            )
            == EXPECTED_WORKFLOW_RUNS,
            "lease_event_count": len(lease_rows) > 0,
            "admission_observation_count": len(admission_rows) > 0,
            "runtime_source_hash_stable": True,
        }
        if not all(artifact_checks.values()):
            raise RuntimeError("P4g raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4g_fresh_prospective_result_v1",
            "experiment_id": "p4g_fresh_workflow_prospective_canary",
            "run_id": RUN_ID,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "elapsed_s": round((finished - started).total_seconds(), 6),
            "summary": summary,
            "decision": decision,
            "artifact_checks": artifact_checks,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
        _write_json(run_dir / "summary/result.json", result)
        _write_json(run_dir / "summary/decision.json", decision)
        manifest = {}
        for artifact in sorted(run_dir.rglob("*")):
            if artifact.is_file() and artifact.name != "manifest.json":
                manifest[str(artifact.relative_to(run_dir))] = p4b._sha256(artifact)
        _write_json(run_dir / "hashes/manifest.json", manifest)
    except BaseException as error:
        _write_json(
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
    check, config, workflows = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.output_root, command, config, workflows)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
