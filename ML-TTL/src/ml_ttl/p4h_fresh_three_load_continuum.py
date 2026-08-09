"""Run the P4h fresh-corpus three-load ACCL and Continuum comparison."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import json
import shlex
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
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
from ml_ttl import p4g_fresh_workflow_prospective as p4g  # noqa: E402
from ml_ttl.e1l_action_reliability import (  # noqa: E402
    load_examples,
    predict_probability,
)
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4h_20260802_qwen3_8b_single_4090_fresh_three_load_v1"
COLLECTION_RUN_DIR = (
    PROJECT_ROOT / "results/e1u/p4h_20260802_fresh_scenarios_m_to_p_v1"
)
COLLECTION_CONFIG = PROJECT_ROOT / "experiments/e1u/p4h_fresh_collection_v1.json"
COLLECTION_EVENTS = COLLECTION_RUN_DIR / "raw/events.jsonl"
COLLECTION_DECISIONS = COLLECTION_RUN_DIR / "raw/workflow_decisions.jsonl"
COLLECTION_RESULT = COLLECTION_RUN_DIR / "summary/result.json"
COLLECTION_SOURCE_MANIFEST = COLLECTION_RUN_DIR / "hashes/source_manifest.json"
FEATURE_CONFIG = (
    PROJECT_ROOT / "experiments/e1n/configs/confirmatory_feature_view_v1.json"
)
FROZEN_GATE = (
    PROJECT_ROOT
    / "results/e1n/e1n_20260730_confirmatory_reliability_gate_freeze_v1"
    / "model/frozen_gate.json"
)
LOAD_CALIBRATION_RESULT = (
    PROJECT_ROOT
    / "results/e1u/e1u0_20260731_qwen3_8b_single_4090_load_calibration_v2"
    / "summary/result.json"
)
P4G_RESULT = (
    PROJECT_ROOT
    / "results/e1u/p4g_20260801_qwen3_8b_single_4090_fresh_prospective_v1"
    / "summary/result.json"
)
HANDOFF = PROJECT_ROOT / "docs/e1/ACCL_RESEARCH_HANDOFF_20260731.md"
ADAPTER_SOURCE = WORKSPACE_ROOT / "offload/integrations/vllm_current_continuum.py"
ADAPTER_TEST = WORKSPACE_ROOT / "offload/tests/test_current_continuum_adapter.py"
BLOCK_POOL_SOURCE = (
    VLLM_ROOT / "vllm/v1/core/block_pool.py"
)
KV_MANAGER_SOURCE = (
    VLLM_ROOT / "vllm/v1/core/kv_cache_manager.py"
)

COLLECTION_EVENTS_SHA256 = (
    "f64bd89ceea042b68932372b34c598386f403181936732179491d422772e4e1a"
)
COLLECTION_DECISIONS_SHA256 = (
    "776a52dc167b3cdeeb14140824502e370708158cb070fd753319015765271468"
)
COLLECTION_RESULT_SHA256 = (
    "fc4f810634d3d4b1305c1c5f21d13bcdf5fda76d097dd1e8426b003dffc61311"
)
FROZEN_GATE_SHA256 = (
    "1f8b4949d98ae7b73405b38875914646a34f856663b0cd8ab1433de99a21536e"
)
LOAD_CALIBRATION_RESULT_SHA256 = (
    "136f32d4c8f183d2dc2e6e8536fe7a484e7a94073ef86b6f8517f5110b3bd316"
)
P4G_RESULT_SHA256 = (
    "a9401d27456e737a4c3d47b4e46e9077598241d34ff3cb30612ac4f5e33d80ec"
)
HANDOFF_SHA256 = (
    "a335aabbdf2591f6f41410433f9eb9e14fc2384337761920589c0dda3fabdd91"
)

UNPROTECTED_ARM = "unprotected_lru"
CONTINUUM_ARM = "continuum_v6"
FIXED_ARM = "event_short_observe"
ACCL_ARM = "event_grace_selective_v2"
ARMS = (UNPROTECTED_ARM, CONTINUUM_ARM, FIXED_ARM, ACCL_ARM)
LOAD_LEVELS = (
    {"name": "sub_saturation_1p0", "interarrival_ms": 1000.0},
    {"name": "knee_2p5", "interarrival_ms": 400.0},
    {"name": "overload_3p8", "interarrival_ms": 1000.0 / 3.8},
)
REPEATS = 4
EXPECTED_SESSIONS = len(ARMS) * len(LOAD_LEVELS) * REPEATS
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15
SELECTION_SEED = 2026080251
COLLECTION_SEED = 2026080252
CONTINUUM_QUEUE_CLAIM_MS = 600000.0
THRESHOLD = 0.65
SCENARIOS = ("scenario_m", "scenario_n", "scenario_o", "scenario_p")
STRATA = (
    ("join", "fallback"),
    ("join", "retain"),
    ("race", "fallback"),
    ("race", "retain"),
    ("screen", "retain"),
)
EXPECTED_WORKFLOW_IDS = (
    "scenario_m::e1h-workflow-0148",
    "scenario_o::e1h-workflow-0155",
    "scenario_m::e1h-workflow-0146",
    "scenario_o::e1h-workflow-0011",
    "scenario_m::e1h-workflow-0032",
    "scenario_p::e1h-workflow-0103",
    "scenario_o::e1h-workflow-0003",
    "scenario_n::e1h-workflow-0116",
    "scenario_p::e1h-workflow-0137",
    "scenario_m::e1h-workflow-0127",
    "scenario_n::e1h-workflow-0059",
    "scenario_n::e1h-workflow-0138",
    "scenario_p::e1h-workflow-0115",
    "scenario_o::e1h-workflow-0057",
    "scenario_n::e1h-workflow-0072",
)

CLAIM_BOUNDARY = (
    (
        "P4h uses four newly generated scenario clusters M-P and a frozen A-D "
        "gate; workflow selection uses no M-P utility or physical outcome label."
    ),
    (
        "The 1.0, 2.5, and 3.8 workflows/s regimes were frozen by E1u-0 v2 "
        "before scenarios M-P were generated."
    ),
    (
        "The four runtime arms are unprotected LRU, Continuum v6 scheduling "
        "and retention semantics, the strongest P4g fixed-cap comparator, and "
        "ACCL selective_episode_v2."
    ),
    (
        "Every arm uses unique first-submit program order; cache-bearing returns "
        "in Continuum, fixed-cap, and ACCL inherit the Continuum priority group."
    ),
    (
        "Continuum uses frozen per-tool ECDF TTLs. Fixed-cap and ACCL use the "
        "frozen gated-conditional deployable TTL source."
    ),
    (
        "Four repeats balance every arm across every within-load arm position; "
        "the same fifteen workflows are technical repeated measures."
    ),
    (
        "A positive result supports a scope-limited single-GPU mechanism "
        "argument; natural workload prevalence and cross-model generalization "
        "remain outside this run."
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _manifest_digest_for(
    manifest: dict[str, str],
    path: Path,
) -> str | None:
    target = path.resolve()
    for raw_path, digest in manifest.items():
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = WORKSPACE_ROOT / candidate
        if candidate.resolve() == target:
            return str(digest)
    return None


def frozen_gate_population() -> tuple[list[dict[str, Any]], int]:
    feature_config = json.loads(FEATURE_CONFIG.read_text(encoding="utf-8"))
    feature_config["inputs"]["events_path"] = str(COLLECTION_EVENTS)
    feature_config["inputs"]["workflow_decisions_path"] = str(
        COLLECTION_DECISIONS
    )
    examples, event_denominator = load_examples(feature_config)
    model = json.loads(FROZEN_GATE.read_text(encoding="utf-8"))
    rows = [
        {
            "workflow_id": str(example["workflow_id"]),
            "scenario_id": str(example["scenario_id"]),
            "workflow_type": str(example["workflow_type"]),
            "harm_probability": float(predict_probability(model, example)),
        }
        for example in examples
    ]
    for row in rows:
        row["fallback_to_per_tool"] = row["harm_probability"] >= THRESHOLD
    return sorted(rows, key=lambda row: row["workflow_id"]), event_denominator


def prospective_config() -> dict[str, Any]:
    config = copy.deepcopy(p4b.runtime_config(load_config(p4e.BASE_CONFIG)))
    config["inputs"] = dict(config["inputs"])
    config["inputs"].update(
        {
            "events_path": str(COLLECTION_EVENTS),
            "decisions_path": str(COLLECTION_DECISIONS),
            "collection_config_path": str(COLLECTION_CONFIG),
            "predictions_path": "in_memory:frozen_gate_population",
        }
    )
    config["selection"] = {
        "source_population": "fresh scenario clusters M-P",
        "selection_seed": SELECTION_SEED,
        "threshold": THRESHOLD,
        "label_blind_to_m_p_outcomes": True,
        "selection_rule": (
            "for each topology/gate stratum omit one rotating scenario, then "
            "take one minimum deterministic hash from each remaining scenario"
        ),
        "excluded_workflow_ids": [],
        "strata_targets": [
            {"workflow_type": workflow_type, "gate_action": action, "count": 3}
            for workflow_type, action in STRATA
        ],
        "resolved_workflow_ids": list(EXPECTED_WORKFLOW_IDS),
    }
    return config


def select_workflows(
    config: dict[str, Any],
    predictions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    events = e1t.load_events(config)
    decisions = {
        str(row["workflow_id"]): row for row in _read_jsonl(COLLECTION_DECISIONS)
    }
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        fallback = float(prediction["harm_probability"]) >= THRESHOLD
        if bool(prediction["fallback_to_per_tool"]) != fallback:
            raise ValueError("frozen prediction threshold mismatch")
        workflow_id = str(prediction["workflow_id"])
        decision = decisions[workflow_id]
        per_tool = [float(value) for value in decision["per_tool_action_ms"]]
        conditional = [
            float(value) for value in decision["conditional_action_ms"]
        ]
        action = "fallback" if fallback else "retain"
        row = {
            "workflow_id": workflow_id,
            "scenario_id": str(prediction["scenario_id"]),
            "workflow_type": str(prediction["workflow_type"]),
            "gate_action": action,
            "harm_probability": float(prediction["harm_probability"]),
            "per_tool_value_ttls_ms": per_tool,
            "raw_conditional_ttls_ms": conditional,
            "gated_conditional_ttls_ms": (
                per_tool if fallback else conditional
            ),
        }
        groups[(row["workflow_type"], action, row["scenario_id"])].append(row)

    selected: list[dict[str, Any]] = []
    for stratum_index, (workflow_type, action) in enumerate(STRATA):
        omitted = SCENARIOS[(SELECTION_SEED + stratum_index) % len(SCENARIOS)]
        for scenario_id in SCENARIOS:
            if scenario_id == omitted:
                continue
            candidates = groups[(workflow_type, action, scenario_id)]
            if not candidates:
                raise ValueError(
                    f"empty prospective stratum: {(workflow_type, action, scenario_id)}"
                )
            selected.append(
                min(
                    candidates,
                    key=lambda row: hashlib.sha256(
                        (
                            f"{SELECTION_SEED}:{workflow_type}:{action}:"
                            f"{scenario_id}:{row['workflow_id']}"
                        ).encode("utf-8")
                    ).hexdigest(),
                )
            )
    selected.sort(
        key=lambda row: hashlib.sha256(
            f"order:{SELECTION_SEED}:{row['workflow_id']}".encode("utf-8")
        ).hexdigest()
    )
    for spec in selected:
        workflow_events = events[spec["workflow_id"]]
        if len(workflow_events) != 3:
            raise ValueError("prospective workflow must contain three agents")
        spec.update(
            {
                "workflow_index": int(workflow_events[0].workflow_index),
                "value_profile": str(workflow_events[0].context_profile),
                "team_profile": str(workflow_events[0].team_profile),
                "prefix_tokens": [event.prefix_tokens for event in workflow_events],
                "query_patterns": [event.query_pattern for event in workflow_events],
                "scope_profiles": [event.scope_profile for event in workflow_events],
                "raw_match_counts": [event.match_count for event in workflow_events],
                "raw_outcomes": [event.outcome for event in workflow_events],
            }
        )
    return selected


def _source_paths() -> tuple[Path, ...]:
    collection = json.loads(COLLECTION_CONFIG.read_text(encoding="utf-8"))
    manifests = tuple(
        Path(row["corpus_root"]) / "CORPUS_MANIFEST.json"
        for row in collection["scenarios"]
    )
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4h_fresh_three_load_continuum.py",
                COLLECTION_CONFIG,
                COLLECTION_EVENTS,
                COLLECTION_DECISIONS,
                COLLECTION_RESULT,
                COLLECTION_SOURCE_MANIFEST,
                FEATURE_CONFIG,
                FROZEN_GATE,
                LOAD_CALIBRATION_RESULT,
                P4G_RESULT,
                HANDOFF,
                ADAPTER_SOURCE,
                ADAPTER_TEST,
                BLOCK_POOL_SOURCE,
                KV_MANAGER_SOURCE,
                Path(e1t.__file__),
                Path(p4b.__file__),
                Path(p4e.__file__),
                *manifests,
            )
        )
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import torch
    import vllm
    from vllm.v1.core.block_pool import BlockPool

    from offload.integrations.vllm_current_continuum import (
        CurrentVLLMContinuumAdapter,
    )

    config = prospective_config()
    predictions, event_denominator = frozen_gate_population()
    workflows = select_workflows(config, predictions)
    selected_ids = tuple(str(row["workflow_id"]) for row in workflows)
    selected_strata = Counter(
        (str(row["workflow_type"]), str(row["gate_action"]))
        for row in workflows
    )
    selected_scenarios = Counter(str(row["scenario_id"]) for row in workflows)
    population_strata = Counter(
        (
            str(row["workflow_type"]),
            "fallback" if bool(row["fallback_to_per_tool"]) else "retain",
        )
        for row in predictions
    )
    collection_result = json.loads(COLLECTION_RESULT.read_text(encoding="utf-8"))
    collection_sources = json.loads(
        COLLECTION_SOURCE_MANIFEST.read_text(encoding="utf-8")
    )
    load_result = json.loads(LOAD_CALIBRATION_RESULT.read_text(encoding="utf-8"))
    p4g_result = json.loads(P4G_RESULT.read_text(encoding="utf-8"))
    model = json.loads(FROZEN_GATE.read_text(encoding="utf-8"))
    parameters = inspect.signature(
        CurrentVLLMContinuumAdapter.build_kv_params
    ).parameters
    source_paths = _source_paths()
    expected_vllm = (VLLM_ROOT / "vllm/__init__.py").resolve()
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "cuda_available": bool(torch.cuda.is_available()),
        "model_path_exists": Path(config["model"]["path"]).is_dir(),
        "runtime_vllm_matches": Path(vllm.__file__).resolve() == expected_vllm,
        "collection_events_frozen": (
            p4b._sha256(COLLECTION_EVENTS) == COLLECTION_EVENTS_SHA256
        ),
        "collection_decisions_frozen": (
            p4b._sha256(COLLECTION_DECISIONS) == COLLECTION_DECISIONS_SHA256
        ),
        "collection_result_frozen": (
            p4b._sha256(COLLECTION_RESULT) == COLLECTION_RESULT_SHA256
        ),
        "collection_config_recorded_before_execution": (
            _manifest_digest_for(collection_sources, COLLECTION_CONFIG)
            == p4b._sha256(COLLECTION_CONFIG)
        ),
        "collection_integrity_passed": (
            bool(collection_result["decision"]["passed"])
            and int(collection_result["dataset"]["events"]) == 1944
            and int(collection_result["dataset"]["workflows"]) == 648
        ),
        "frozen_gate_unchanged": p4b._sha256(FROZEN_GATE) == FROZEN_GATE_SHA256,
        "frozen_gate_training_scope": (
            model.get("training_scenarios")
            == ["scenario_a", "scenario_b", "scenario_c", "scenario_d"]
            and float(model.get("threshold", -1.0)) == THRESHOLD
        ),
        "load_calibration_frozen": (
            p4b._sha256(LOAD_CALIBRATION_RESULT)
            == LOAD_CALIBRATION_RESULT_SHA256
            and load_result["decision"]["status"] == "LOAD_CALIBRATION_COMPLETE"
        ),
        "p4g_parent_frozen": p4b._sha256(P4G_RESULT) == P4G_RESULT_SHA256,
        "p4g_parent_passed": (
            p4g_result["decision"]["status"] == "GO_PROSPECTIVE_TRANSFER_CANARY"
            and bool(p4g_result["decision"]["integrity_passed"])
        ),
        "handoff_evidence_boundary_frozen": p4b._sha256(HANDOFF) == HANDOFF_SHA256,
        "fresh_event_denominator": event_denominator == 1944,
        "fresh_selection_conflicts": len(predictions) == 208,
        "population_strata_exact": population_strata
        == {
            ("join", "fallback"): 32,
            ("join", "retain"): 24,
            ("race", "fallback"): 8,
            ("race", "retain"): 96,
            ("screen", "retain"): 48,
        },
        "selected_ids_frozen": selected_ids == EXPECTED_WORKFLOW_IDS,
        "selected_strata_balanced": selected_strata
        == {stratum: 3 for stratum in STRATA},
        "selected_scenarios_balanced": selected_scenarios
        == {"scenario_m": 4, "scenario_n": 4, "scenario_o": 4, "scenario_p": 3},
        "prior_physical_population_disjoint": set(selected_ids).isdisjoint(
            p4g.prior_physical_workflow_ids()
        ),
        "adapter_surface_complete": all(
            name in parameters
            for name in (
                "continuum_v6_mode_enabled",
                "continuum_program_priority_enabled",
                "hard_admission_policy",
                "hard_admission_subset_limit",
            )
        ),
        "continuum_pressure_release_available": hasattr(
            BlockPool, "release_ttl_protections_for_owner"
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
            "arms": list(ARMS),
            "load_levels": list(LOAD_LEVELS),
            "repeats": REPEATS,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selection_seed": SELECTION_SEED,
            "selected_workflow_ids": list(selected_ids),
            "selected_scenario_counts": dict(sorted(selected_scenarios.items())),
            "population_strata": {
                "|".join(key): value for key, value in sorted(population_strata.items())
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
        predictions,
    )


def _rotate(values: tuple[str, ...], shift: int) -> tuple[str, ...]:
    offset = shift % len(values)
    return values[offset:] + values[:offset]


def arm_order(load_index: int, repeat_index: int) -> tuple[str, ...]:
    """Balance every arm over all four within-load execution positions."""

    if not 0 <= load_index < len(LOAD_LEVELS):
        raise ValueError("load index is outside the frozen P4h matrix")
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4h matrix")
    base = ARMS if repeat_index % 2 == 0 else tuple(reversed(ARMS))
    return _rotate(base, load_index + (2 if repeat_index >= 2 else 0))


def workflow_order(
    workflows: list[dict[str, Any]],
    load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    """Hold workflow order fixed within a paired load/repeat arm block."""

    shift = (5 * load_index + (3 if repeat_index >= 2 else 0)) % len(workflows)
    return workflows[shift:] + workflows[:shift]


def workflow_shift(load_index: int, repeat_index: int) -> int:
    return (5 * load_index + (3 if repeat_index >= 2 else 0)) % 15


def ttl_values(spec: dict[str, Any], arm: str) -> list[float]:
    if arm == UNPROTECTED_ARM:
        return [0.0, 0.0, 0.0]
    if arm == CONTINUUM_ARM:
        return [float(value) for value in spec["per_tool_value_ttls_ms"]]
    if arm in (FIXED_ARM, ACCL_ARM):
        return [float(value) for value in spec["gated_conditional_ttls_ms"]]
    raise ValueError(f"unsupported P4h arm: {arm}")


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
        "arrival_claim_max_ms": CONTINUUM_QUEUE_CLAIM_MS,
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
        if arm not in ARMS:
            raise ValueError(f"unsupported P4h arm: {arm}")
        if program_id not in program_orders:
            program_orders[program_id] = len(program_orders)
        program_order_value = program_orders[program_id]
        decision = dict(kwargs.get("ttl_decision") or {})
        decision.update(
            {
                "physical_policy": "p4h_fresh_three_load_continuum",
                "program_order": program_order_value,
                "hindsight_reuse_filter": False,
                "logical_ttl_source": (
                    "frozen_per_tool_ecdf"
                    if arm == CONTINUUM_ARM
                    else "none"
                    if arm == UNPROTECTED_ARM
                    else "frozen_gated_conditional_deployable"
                ),
                "admission_scope": "all_requests",
                "arrival_process": "prospective_open_loop",
            }
        )
        kwargs.update(
            {
                "program_order": program_order_value,
                "continuum_program_priority_enabled": True,
                "ttl_decision": decision,
                "trace_file": str(trace_file),
                "run_id": RUN_ID,
                "phase": "p4h_fresh_three_load_continuum",
            }
        )
        if arm == UNPROTECTED_ARM:
            decision.update(
                {
                    "continuum_v6_mode_enabled": False,
                    "hard_admission_policy": "disabled",
                }
            )
            kwargs.update(
                {
                    "arrival_claim_enabled": False,
                    "continuum_v6_mode_enabled": False,
                    "hard_admission_enabled": False,
                }
            )
            return original_build(self, **kwargs)
        if arm == CONTINUUM_ARM:
            decision.update(
                {
                    "continuum_v6_mode_enabled": True,
                    "queue_claim_max_ms": CONTINUUM_QUEUE_CLAIM_MS,
                    "hard_admission_policy": "disabled",
                }
            )
            kwargs.update(
                {
                    "arrival_claim_enabled": True,
                    "arrival_claim_max_ms": CONTINUUM_QUEUE_CLAIM_MS,
                    "continuum_v6_mode_enabled": True,
                    "hard_admission_enabled": False,
                }
            )
            return original_build(self, **kwargs)

        policy = "observe_only" if arm == FIXED_ARM else "selective_episode_v2"
        physical_ingress_ms = None if arm == FIXED_ARM else p4e.INGRESS_GRACE_MS
        decision.update(
            {
                "continuum_v6_mode_enabled": False,
                "physical_ingress_grace_ms": physical_ingress_ms,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "hard_admission_policy": policy,
                "overflow_progress_fallback": arm == ACCL_ARM,
                "event_time_enabled": True,
            }
        )
        kwargs.update(
            {
                "arrival_claim_enabled": False,
                "continuum_v6_mode_enabled": False,
                "hard_admission_enabled": True,
                "hard_admission_policy": policy,
                "hard_admission_episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "hard_admission_episode_min_blocked_ms": (
                    p4e.EPISODE_MIN_BLOCKED_MS
                ),
                "hard_admission_subset_limit": p4e.SUBSET_LIMIT,
            }
        )
        logical_ttl = float(kwargs["ttl_ms"])
        if turn_index == 0 and logical_ttl > 0.0:
            protected_program_ttls[program_id] = logical_ttl
        retained_logical_ttl = protected_program_ttls.get(program_id)
        if retained_logical_ttl is not None:
            physical_ttl = (
                retained_logical_ttl
                if arm == FIXED_ARM
                else p4e.INGRESS_GRACE_MS
            )
            decision.update(
                {
                    "source_model_ttl_ms": retained_logical_ttl,
                    "physical_source_ttl_ms": physical_ttl,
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
        load_index = next(
            index
            for index, row in enumerate(LOAD_LEVELS)
            if row["name"] == session["load_level"]
        )
        repeat_index = int(session["repeat_index"])
        session.update(
            {
                "p4h_arm_order_id": ">".join(arm_order(load_index, repeat_index)),
                "p4h_workflow_shift": workflow_shift(load_index, repeat_index),
                "p4h_load_index": load_index,
            }
        )
    environment.update(
        {
            "p4h_arms": list(ARMS),
            "p4h_load_levels": [dict(row) for row in LOAD_LEVELS],
            "p4h_repeats": REPEATS,
            "p4h_collection_seed": COLLECTION_SEED,
            "p4h_selection_seed": SELECTION_SEED,
            "p4h_program_count": len(program_orders),
            "p4h_program_order_unique": len(program_orders)
            == len(set(program_orders.values())),
        }
    )
    return sessions, environment


def _comparison_rows(
    sessions: list[dict[str, Any]],
    candidate_arm: str,
    baseline_arm: str,
) -> list[dict[str, Any]]:
    lookup = {
        (
            str(session["load_level"]),
            int(session["repeat_index"]),
            str(session["arm"]),
        ): session
        for session in sessions
    }
    rows: list[dict[str, Any]] = []
    for level in LOAD_LEVELS:
        load = str(level["name"])
        for repeat_index in range(REPEATS):
            candidate = lookup[(load, repeat_index, candidate_arm)]
            baseline = lookup[(load, repeat_index, baseline_arm)]
            rows.append(
                {
                    "load_level": load,
                    "repeat_index": repeat_index,
                    "candidate": candidate_arm,
                    "baseline": baseline_arm,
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


def _equal_load_mean(rows: list[dict[str, Any]]) -> dict[str, float]:
    metrics = (
        "mean_jct_improvement_pct",
        "mean_jct_delta_ms",
        "p95_jct_change_pct",
        "throughput_change_pct",
        "computed_token_delta",
        "computed_token_change_pct",
        "cached_token_delta",
    )
    return {
        metric: round(statistics.fmean(float(row[metric]) for row in rows), 6)
        for metric in metrics
    }


def _order_integrity(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
) -> dict[str, bool]:
    expected_ids = {str(row["workflow_id"]) for row in workflows}
    keys = [
        (
            str(session["load_level"]),
            int(session["repeat_index"]),
            str(session["arm"]),
        )
        for session in sessions
    ]
    expected_keys = {
        (str(level["name"]), repeat_index, arm)
        for level in LOAD_LEVELS
        for repeat_index in range(REPEATS)
        for arm in ARMS
    }
    position_balanced = True
    paired_orders = True
    frozen_shifts = True
    for load_index, level in enumerate(LOAD_LEVELS):
        load = str(level["name"])
        positions: dict[str, list[int]] = defaultdict(list)
        for repeat_index in range(REPEATS):
            selected = [
                session
                for session in sessions
                if session["load_level"] == load
                and int(session["repeat_index"]) == repeat_index
            ]
            orders = {tuple(session["workflow_order"]) for session in selected}
            paired_orders = paired_orders and len(orders) == 1
            expected_shift = workflow_shift(load_index, repeat_index)
            frozen_shifts = frozen_shifts and all(
                int(session["p4h_workflow_shift"]) == expected_shift
                for session in selected
            )
            order = arm_order(load_index, repeat_index)
            for position, arm in enumerate(order):
                positions[arm].append(position)
        position_balanced = position_balanced and all(
            sorted(positions[arm]) == list(range(len(ARMS))) for arm in ARMS
        )
    return {
        "matrix_complete_and_unique": len(keys) == len(set(keys))
        and set(keys) == expected_keys,
        "workflow_population_complete": all(
            len(session["workflow_rows"]) == 15
            and {str(row["workflow_id"]) for row in session["workflow_rows"]}
            == expected_ids
            for session in sessions
        ),
        "paired_workflow_order_matched": paired_orders,
        "arm_position_balanced_within_load": position_balanced,
        "workflow_shifts_frozen": frozen_shifts,
    }


def _selective_v2_trace(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    probes = [row["probe"] for row in rows]
    actions = [
        (row, row["probe"])
        for row in rows
        if bool(row["probe"]["revocation_applied"])
    ]
    exact_actions = [
        (row, probe)
        for row, probe in actions
        if not bool(probe.get("progress_fallback_applied"))
    ]
    fallback_actions = [
        (row, probe)
        for row, probe in actions
        if bool(probe.get("progress_fallback_applied"))
    ]

    def exact_action_valid(row: dict[str, Any], probe: dict[str, Any]) -> bool:
        selected = tuple(str(value) for value in probe["selected_subset_lease_ids"])
        revoked = tuple(str(value) for value in probe["revoked_lease_ids"])
        subset = next(
            (
                item
                for item in probe.get("subset_counterfactuals", [])
                if tuple(str(value) for value in item["lease_ids"]) == selected
            ),
            None,
        )
        return (
            bool(probe["subset_enumeration_complete"])
            and bool(selected)
            and selected == revoked
            and subset is not None
            and bool(subset["counterfactual"]["kv_admission_flip"])
            and row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
        )

    def fallback_action_valid(row: dict[str, Any], probe: dict[str, Any]) -> bool:
        return (
            not bool(probe["subset_enumeration_complete"])
            and not probe["selected_subset_lease_ids"]
            and tuple(probe["revoked_lease_ids"]) == tuple(probe["lease_ids"])
            and bool(probe["counterfactual"]["kv_admission_flip"])
            and row["actual_outcome"] == "admitted"
            and bool(row["prediction_consistent"])
        )

    return {
        "probe_count": len(probes),
        "action_count": len(actions),
        "exact_subset_action_count": len(exact_actions),
        "progress_fallback_action_count": len(fallback_actions),
        "max_active_lease_count": max(
            (len(probe["lease_ids"]) for probe in probes), default=0
        ),
        "checks": {
            "policy_is_v2": bool(probes)
            and all(
                probe["revocation_policy"] == "selective_episode_v2"
                for probe in probes
            ),
            "action_exercised": bool(actions),
            "exact_subset_actions_valid": all(
                exact_action_valid(row, probe) for row, probe in exact_actions
            ),
            "progress_fallback_actions_valid": all(
                fallback_action_valid(row, probe)
                for row, probe in fallback_actions
            ),
            "actions_respect_episode_threshold": all(
                int(probe["episode_attempt_index"])
                >= p4e.EPISODE_MIN_ATTEMPTS
                and float(probe["episode_blocked_ms"])
                >= p4e.EPISODE_MIN_BLOCKED_MS
                for _, probe in actions
            ),
            "all_actions_admit_same_step": all(
                row["actual_outcome"] == "admitted"
                and bool(row["prediction_consistent"])
                for row, _ in actions
            ),
        },
    }


def _hindsight_reuse_loss_oracle(
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    needed_programs: set[str] = set()
    for session in sessions:
        if session["arm"] != ACCL_ARM:
            continue
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                if bool(agent["continuation_requested"]):
                    needed_programs.add(
                        f"e1t-{session['session_id']}-{workflow['workflow_id']}"
                        f"-agent-{int(agent['agent_index'])}"
                    )
    lease_programs: dict[str, str] = {}
    lease_slots: dict[str, set[int]] = defaultdict(set)
    for row in lease_rows:
        if (
            row.get("capture_arm") != ACCL_ARM
            or row.get("event_type") != "acquired"
        ):
            continue
        lease_id = str(row["lease_id"])
        program_id = str(row["workflow_id"])
        prior = lease_programs.setdefault(lease_id, program_id)
        if prior != program_id:
            raise ValueError("one hard lease maps to multiple P4h programs")
        lease_slots[lease_id].add(int(row["physical_slot"]))

    def reuse_loss_tokens(lease_ids: Iterable[str]) -> int:
        return sum(
            16 * len(lease_slots.get(str(lease_id), set()))
            for lease_id in lease_ids
            if lease_programs.get(str(lease_id)) in needed_programs
        )

    action_rows = [
        row
        for row in admission_rows
        if row.get("capture_arm") == ACCL_ARM
        and bool(row["probe"]["revocation_applied"])
    ]
    evaluated: list[dict[str, Any]] = []
    excluded_fallback_actions = 0
    for row in action_rows:
        probe = row["probe"]
        if bool(probe.get("progress_fallback_applied")):
            excluded_fallback_actions += 1
            continue
        if not bool(probe["subset_enumeration_complete"]):
            continue
        feasible = [
            subset
            for subset in probe.get("subset_counterfactuals", [])
            if bool(subset["counterfactual"]["kv_admission_flip"])
        ]
        if not feasible:
            raise ValueError("exact P4h action has no feasible hindsight subset")
        selected_ids = tuple(str(value) for value in probe["revoked_lease_ids"])
        selected_loss = reuse_loss_tokens(selected_ids)
        oracle = min(
            feasible,
            key=lambda subset: (
                reuse_loss_tokens(subset["lease_ids"]),
                int(subset["counterfactual"]["marginal_reclaimable_blocks"]),
                len(subset["lease_ids"]),
                tuple(str(value) for value in subset["lease_ids"]),
            ),
        )
        oracle_ids = tuple(str(value) for value in oracle["lease_ids"])
        oracle_loss = reuse_loss_tokens(oracle_ids)
        evaluated.append(
            {
                "attempt_id": str(probe["attempt_id"]),
                "load_level": str(row["capture_session_id"]).split("-r", 1)[0],
                "repeat_index": int(row["capture_repeat_index"]),
                "selected_lease_ids": list(selected_ids),
                "oracle_lease_ids": list(oracle_ids),
                "selected_reuse_loss_tokens": selected_loss,
                "oracle_reuse_loss_tokens": oracle_loss,
                "hindsight_gain_tokens": selected_loss - oracle_loss,
                "oracle_strictly_better": oracle_loss < selected_loss,
            }
        )
    selected_loss_total = sum(
        int(row["selected_reuse_loss_tokens"]) for row in evaluated
    )
    oracle_loss_total = sum(
        int(row["oracle_reuse_loss_tokens"]) for row in evaluated
    )
    gain = selected_loss_total - oracle_loss_total
    return {
        "scope": (
            "offline hindsight continuation-reuse loss over complete exact "
            "subset actions; progress fallbacks excluded"
        ),
        "evaluated_exact_actions": len(evaluated),
        "excluded_progress_fallback_actions": excluded_fallback_actions,
        "oracle_strictly_better_actions": sum(
            bool(row["oracle_strictly_better"]) for row in evaluated
        ),
        "selected_reuse_loss_tokens": selected_loss_total,
        "oracle_reuse_loss_tokens": oracle_loss_total,
        "hindsight_gain_tokens": gain,
        "hindsight_gain_pct": (
            round(100.0 * gain / selected_loss_total, 6)
            if selected_loss_total
            else 0.0
        ),
        "rows": evaluated,
    }


def _continuum_v6_summary(
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    continuum_sessions = [
        session for session in sessions if session["arm"] == CONTINUUM_ARM
    ]
    expected_requests = sum(
        3 * len(session["workflow_rows"])
        + sum(
            bool(agent["continuation_requested"])
            for workflow in session["workflow_rows"]
            for agent in workflow["agents"]
        )
        for session in continuum_sessions
    )
    expected_priority_arrivals = sum(
        int(agent["arrival_claimed_blocks"]) > 0
        for session in continuum_sessions
        for workflow in session["workflow_rows"]
        for agent in workflow["agents"]
    )
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    counters = dict(final_snapshot.get("continuum_v6_snapshot") or {})
    ttl_retention = dict(final_snapshot.get("ttl_retention") or {})
    checks = {
        "request_count_conserved": int(counters.get("continuum_v6_requests", -1))
        == expected_requests,
        "priority_arrival_count_conserved": int(
            counters.get("continuum_v6_priority_arrivals", -1)
        )
        == expected_priority_arrivals,
        "pressure_controller_exercised": int(
            counters.get("continuum_v6_pressure_events", 0)
        )
        > 0,
        "pressure_resolution_complete": int(
            counters.get("continuum_v6_pressure_unresolved_events", -1)
        )
        == 0,
        "owner_release_counter_conserved": int(
            counters.get("continuum_v6_pressure_released_protections", -1)
        )
        == int(ttl_retention.get("owner_released_protections", -2)),
    }
    return {
        "expected_requests": expected_requests,
        "expected_priority_arrivals": expected_priority_arrivals,
        "counters": counters,
        "ttl_owner_released_protections": int(
            ttl_retention.get("owner_released_protections", 0)
        ),
        "checks": checks,
    }


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    overall_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for session in sessions:
        load = str(session["load_level"])
        arm = str(session["arm"])
        grouped[(load, arm)].append(session)
        overall_grouped[arm].append(session)
    cells_by_load = {
        str(level["name"]): {
            arm: p4e._cell(grouped[(str(level["name"]), arm)]) for arm in ARMS
        }
        for level in LOAD_LEVELS
    }
    overall_cells = {
        arm: p4e._cell(overall_grouped[arm]) for arm in ARMS
    }
    comparison_specs = {
        "accl_vs_fixed": (ACCL_ARM, FIXED_ARM),
        "accl_vs_continuum": (ACCL_ARM, CONTINUUM_ARM),
        "accl_vs_unprotected": (ACCL_ARM, UNPROTECTED_ARM),
        "continuum_vs_unprotected": (CONTINUUM_ARM, UNPROTECTED_ARM),
    }
    comparisons_by_load: dict[str, dict[str, Any]] = {}
    overall_comparisons: dict[str, dict[str, Any]] = {}
    equal_load_comparisons: dict[str, dict[str, float]] = {}
    repeat_comparisons: dict[str, list[dict[str, Any]]] = {}
    for name, (candidate, baseline) in comparison_specs.items():
        per_load = {
            str(level["name"]): p4b._comparison(
                cells_by_load[str(level["name"])][candidate],
                cells_by_load[str(level["name"])][baseline],
            )
            for level in LOAD_LEVELS
        }
        comparisons_by_load[name] = per_load
        overall_comparisons[name] = p4b._comparison(
            overall_cells[candidate], overall_cells[baseline]
        )
        equal_load_comparisons[name] = _equal_load_mean(list(per_load.values()))
        repeat_comparisons[name] = _comparison_rows(
            sessions, candidate, baseline
        )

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
    selective_rows = [
        row for row in admission_rows if row.get("capture_arm") == ACCL_ARM
    ]
    selective_v2 = _selective_v2_trace(selective_rows)
    telemetry_checks["progress_fallback_counter_conservation"] = int(
        final_counters.get("hard_admission_progress_fallback_events", -1)
    ) == int(selective_v2["progress_fallback_action_count"])
    return {
        "selection": {
            "workflow_ids": [str(row["workflow_id"]) for row in workflows],
            "selection_seed": SELECTION_SEED,
            "event_denominator": 1944,
            "selection_conflict_count": 208,
            "funnel": p4b._selection_funnel(workflows),
            "scenario_counts": dict(
                sorted(Counter(str(row["scenario_id"]) for row in workflows).items())
            ),
            "strata_counts": {
                "|".join(key): value
                for key, value in sorted(
                    Counter(
                        (str(row["workflow_type"]), str(row["gate_action"]))
                        for row in workflows
                    ).items()
                )
            },
            "prior_physical_ids_excluded": set(
                str(row["workflow_id"]) for row in workflows
            ).isdisjoint(p4g.prior_physical_workflow_ids()),
        },
        "cells_by_load": cells_by_load,
        "overall_cells": overall_cells,
        "comparisons_by_load": comparisons_by_load,
        "overall_comparisons": overall_comparisons,
        "equal_load_comparisons": equal_load_comparisons,
        "repeat_comparisons": repeat_comparisons,
        "order_integrity": _order_integrity(sessions, workflows),
        "telemetry": {
            "lease_event_rows": len(lease_rows),
            "admission_observation_rows": len(admission_rows),
            "integrity_checks": telemetry_checks,
            "selective_v2": selective_v2,
            "continuum_v6": _continuum_v6_summary(sessions, environment),
        },
        "hindsight_reuse_loss_oracle": _hindsight_reuse_loss_oracle(
            sessions, lease_rows, admission_rows
        ),
        "runtime_provenance": {
            "vllm_module_file": environment.get("vllm_module_file"),
            "expected_vllm_module_file": str(
                (VLLM_ROOT / "vllm/__init__.py").resolve()
            ),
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
    cells = summary["cells_by_load"]
    overall = summary["overall_cells"]
    selection = summary["selection"]
    order_checks = summary["order_integrity"]
    telemetry_checks = summary["telemetry"]["integrity_checks"]
    v2 = summary["telemetry"]["selective_v2"]
    v6 = summary["telemetry"]["continuum_v6"]
    workflows = [
        workflow for session in sessions for workflow in session["workflow_rows"]
    ]
    agents = [agent for workflow in workflows for agent in workflow["agents"]]
    final_snapshot = environment.get("final_kv_cache_snapshot", {})
    hard_sources_per_load = 4 * 24
    expected_cell_runs = REPEATS * 15
    integrity = {
        "balanced_three_load_matrix": all(
            int(cells[str(level["name"])][arm]["sessions"]) == REPEATS
            and int(cells[str(level["name"])][arm]["workflow_runs"])
            == expected_cell_runs
            for level in LOAD_LEVELS
            for arm in ARMS
        ),
        "fresh_selection_exact": (
            tuple(selection["workflow_ids"]) == EXPECTED_WORKFLOW_IDS
            and int(selection["event_denominator"]) == 1944
            and int(selection["selection_conflict_count"]) == 208
            and bool(selection["prior_physical_ids_excluded"])
        ),
        "deployable_selection_funnel_frozen": selection["funnel"]
        == {
            "workflow_count": 15,
            "continuation_count": 29,
            "base_selected_sources": 24,
            "oracle_selected_sources": 22,
            "filtered_false_positive_sources": 2,
        },
        "hard_source_counts": all(
            int(cells[str(level["name"])][FIXED_ARM]["hard_lease_sources"])
            == hard_sources_per_load
            and int(cells[str(level["name"])][ACCL_ARM]["hard_lease_sources"])
            == hard_sources_per_load
            and int(cells[str(level["name"])][UNPROTECTED_ARM]["hard_lease_sources"])
            == 0
            and int(cells[str(level["name"])][CONTINUUM_ARM]["hard_lease_sources"])
            == 0
            for level in LOAD_LEVELS
        ),
        "hard_scientific_status_valid": all(
            bool(overall[arm]["hard_scientific_valid"]) for arm in ARMS
        ),
        "hard_telemetry_exact": all(
            bool(value) for value in telemetry_checks.values()
        ),
        "selective_v2_exact": all(
            bool(value) for value in v2["checks"].values()
        ),
        "continuum_v6_exact": all(
            bool(value) for value in v6["checks"].values()
        ),
        "order_matrix_exact": all(bool(value) for value in order_checks.values()),
        "tool_results_reproduced": all(
            int(agent["tool_match_count"]) == int(agent["raw_match_count"])
            for agent in agents
        ),
        "open_loop_arrival_lag": e1t._percentile(
            [float(workflow["arrival_lag_ms"]) for workflow in workflows], 0.95
        )
        <= 25.0,
        "immediate_tool_start": e1t._percentile(
            [float(agent["load_to_tool_start_ms"]) for agent in agents], 0.95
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
        "program_order_unique": bool(
            environment.get("p4h_program_order_unique")
        ),
    }
    overload = "overload_3p8"
    primary = summary["comparisons_by_load"]["accl_vs_fixed"][overload]
    vs_continuum = summary["comparisons_by_load"]["accl_vs_continuum"][overload]
    continuum_vs_unprotected = summary["comparisons_by_load"][
        "continuum_vs_unprotected"
    ][overload]
    equal_load = summary["equal_load_comparisons"]["accl_vs_fixed"]
    per_load_primary = summary["comparisons_by_load"]["accl_vs_fixed"]
    overload_repeats = [
        row
        for row in summary["repeat_comparisons"]["accl_vs_fixed"]
        if row["load_level"] == overload
    ]
    overload_accl_actions = sum(
        int(session["hard_telemetry_after_session"]["admission_snapshot"]
            .get("counters", {})
            .get("hard_admission_action_events", 0))
        - int(session["hard_telemetry_before_session"]["admission_snapshot"]
            .get("counters", {})
            .get("hard_admission_action_events", 0))
        for session in sessions
        if session["arm"] == ACCL_ARM and session["load_level"] == overload
    )
    exact_continuum_removes_reversal = (
        float(continuum_vs_unprotected["mean_jct_improvement_pct"]) >= 0.0
        and float(continuum_vs_unprotected["throughput_change_pct"]) >= 0.0
    )
    signal = {
        "overload_accl_action_exercised": overload_accl_actions > 0,
        "overload_jct_improvement_vs_fixed_ge_2pct": float(
            primary["mean_jct_improvement_pct"]
        )
        >= 2.0,
        "overload_throughput_positive_vs_fixed": float(
            primary["throughput_change_pct"]
        )
        > 0.0,
        "overload_p95_noninferior_vs_fixed": float(primary["p95_jct_change_pct"])
        <= 1.0,
        "equal_load_mean_jct_positive_vs_fixed": float(
            equal_load["mean_jct_improvement_pct"]
        )
        > 0.0,
        "no_load_mean_jct_harm_gt_5pct_vs_fixed": min(
            float(row["mean_jct_improvement_pct"])
            for row in per_load_primary.values()
        )
        >= -5.0,
        "three_of_four_overload_repeats_positive_vs_fixed": sum(
            float(row["mean_jct_improvement_pct"]) > 0.0
            for row in overload_repeats
        )
        >= 3,
        "overload_jct_positive_vs_exact_continuum": float(
            vs_continuum["mean_jct_improvement_pct"]
        )
        > 0.0,
        "exact_continuum_overload_reversal_present": (
            not exact_continuum_removes_reversal
        ),
        "computed_token_change_vs_fixed_pct_reported": float(
            primary["computed_token_change_pct"]
        ),
        "overload_positive_repeat_count": sum(
            float(row["mean_jct_improvement_pct"]) > 0.0
            for row in overload_repeats
        ),
        "overload_accl_action_count": overload_accl_actions,
    }
    core_keys = (
        "overload_accl_action_exercised",
        "overload_jct_improvement_vs_fixed_ge_2pct",
        "overload_throughput_positive_vs_fixed",
        "overload_p95_noninferior_vs_fixed",
        "equal_load_mean_jct_positive_vs_fixed",
        "no_load_mean_jct_harm_gt_5pct_vs_fixed",
        "three_of_four_overload_repeats_positive_vs_fixed",
        "overload_jct_positive_vs_exact_continuum",
        "exact_continuum_overload_reversal_present",
    )
    core_signal = all(bool(signal[key]) for key in core_keys)
    partial_signal = (
        float(primary["mean_jct_improvement_pct"]) > 0.0
        and float(vs_continuum["mean_jct_improvement_pct"]) > 0.0
        and int(signal["overload_positive_repeat_count"]) >= 2
    )
    integrity_passed = all(bool(value) for value in integrity.values())
    if not integrity_passed:
        status = "HOLD_P4H_RUNTIME_INTEGRITY"
    elif exact_continuum_removes_reversal and not bool(
        signal["overload_jct_positive_vs_exact_continuum"]
    ):
        status = "HOLD_EXACT_CONTINUUM_REMOVES_REVERSAL"
    elif core_signal:
        status = "GO_FRESH_THREE_LOAD_MAINLINE"
    elif partial_signal:
        status = "CONTINUE_FRESH_THREE_LOAD_REPLICATION"
    else:
        status = "HOLD_P4H_NO_INCREMENTAL_HEADROOM"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mainline_signal_passed": core_signal,
        "worth_continuing": status
        in (
            "GO_FRESH_THREE_LOAD_MAINLINE",
            "CONTINUE_FRESH_THREE_LOAD_REPLICATION",
        ),
        "scope_limited_performance_argument_allowed": (
            status == "GO_FRESH_THREE_LOAD_MAINLINE"
        ),
        "paper_performance_claim_allowed": False,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "overload_3p8::accl_vs_fixed",
        "exact_continuum_stop_rule_evaluated": True,
        "computed_tokens_are_a_reported_tradeoff_not_a_primary_gate": True,
        "next_gate": (
            "MULTI_WORKFLOW_REPLICATION_AND_MECHANISM_ABLATION"
            if status == "GO_FRESH_THREE_LOAD_MAINLINE"
            else "P4H_BOUNDARY_DIAGNOSIS"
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
    _write_json(
        run_dir / "config/resolved.json",
        {
            "run_id": RUN_ID,
            "parent_run_id": p4g.RUN_ID,
            "base_config": str(p4e.BASE_CONFIG),
            "fresh_collection_run_dir": str(COLLECTION_RUN_DIR),
            "selected_workflows": workflows,
            "selection": config["selection"],
            "mechanism": {
                "arms": list(ARMS),
                "continuum_queue_claim_ms": CONTINUUM_QUEUE_CLAIM_MS,
                "fixed_arm": FIXED_ARM,
                "accl_arm": ACCL_ARM,
                "accl_policy": "selective_episode_v2",
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "subset_limit": p4e.SUBSET_LIMIT,
                "program_priority_common_to_all_arms": True,
            },
            "matrix": {
                "load_levels": [dict(row) for row in LOAD_LEVELS],
                "repeats": REPEATS,
                "expected_sessions": EXPECTED_SESSIONS,
                "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
                "selection_seed": SELECTION_SEED,
                "collection_seed": COLLECTION_SEED,
                "arm_orders": {
                    f"{level['name']}::r{repeat_index}": list(
                        arm_order(load_index, repeat_index)
                    )
                    for load_index, level in enumerate(LOAD_LEVELS)
                    for repeat_index in range(REPEATS)
                },
                "workflow_shifts": {
                    f"{level['name']}::r{repeat_index}": workflow_shift(
                        load_index, repeat_index
                    )
                    for load_index, level in enumerate(LOAD_LEVELS)
                    for repeat_index in range(REPEATS)
                },
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
    )
    _write_jsonl(run_dir / "raw/frozen_predictions.jsonl", predictions)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
    source_paths = _source_paths()
    source_hashes_before = {
        str(path): p4b._sha256(path) for path in source_paths
    }
    _write_json(
        run_dir / "hashes/source_manifest.before.json", source_hashes_before
    )
    try:
        sessions, environment = asyncio.run(
            collect(config, workflows, run_dir / "raw/hard_lease_trace.jsonl")
        )
        source_hashes_after = {
            str(path): p4b._sha256(path) for path in source_paths
        }
        _write_json(
            run_dir / "hashes/source_manifest.after.json", source_hashes_after
        )
        if source_hashes_after != source_hashes_before:
            raise RuntimeError("runtime source files changed during P4h")
        lease_rows, admission_rows = p4b._telemetry_rows(sessions, environment)
        summary = summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        decision = evaluate(summary, sessions, environment)
        _write_jsonl(run_dir / "raw/sessions.jsonl", sessions)
        _write_jsonl(run_dir / "raw/hard_lease_trace.jsonl", lease_rows)
        _write_jsonl(
            run_dir / "raw/hard_admission_trace.jsonl", admission_rows
        )
        _write_json(run_dir / "env/environment.json", environment)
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
            raise RuntimeError("P4h raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4h_fresh_three_load_continuum_result_v1",
            "experiment_id": "p4h_fresh_three_load_continuum",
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
