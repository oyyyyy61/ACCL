"""Run the disjoint multi-workflow bridge for the P4o value tie-break."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(WORKSPACE_ROOT))

from ml_ttl import p4k_value_tiebreak_canary as p4k  # noqa: E402
from ml_ttl import p4o_deadline_aligned_collision_canary as p4o  # noqa: E402

RUN_ID = "p4p_20260802_qwen3_8b_single_4090_disjoint_multiworkflow_bridge_v1"
P4K_RUN_ID = p4k.RUN_ID
P4K_RUN_DIR = PROJECT_ROOT / "results/e1u" / P4K_RUN_ID
P4K_CONFIG = P4K_RUN_DIR / "config/resolved.json"
P4K_RESULT = P4K_RUN_DIR / "summary/result.json"
P4K_DECISION = P4K_RUN_DIR / "summary/decision.json"
P4K_MANIFEST = P4K_RUN_DIR / "hashes/manifest.json"
P4K_SOURCE_MANIFEST = P4K_RUN_DIR / "hashes/source_manifest.after.json"
P4K_CONFIG_SHA256 = "18aedd842fb4ac8f7f1d0ef7199c3c5a12a7e2826b23ac87ec9921b631bf1f7e"
P4K_RESULT_SHA256 = "a206ba3f50fc924147536bb1adf613de511ad13d0c26c8f57377ca27e2e65221"
P4K_DECISION_SHA256 = "19f2caa9e6ec2ac99c1e142a3bed9659e22486d8b96b3361e744496a296a3b3a"
P4K_MANIFEST_SHA256 = "1b251405a04a3810e8f202981af9ccb5a5455dd66a95975c0e29b5181811bece"
P4K_SOURCE_MANIFEST_SHA256 = (
    "d1c48424ce6cea66d44e81efe8d4ba6c23b55da859d51cd5309fa229b18b0c17"
)

P4O_RUN_ID = p4o.RUN_ID
P4O_RUN_DIR = PROJECT_ROOT / "results/e1u" / P4O_RUN_ID
P4O_CONFIG = P4O_RUN_DIR / "config/resolved.json"
P4O_RESULT = P4O_RUN_DIR / "summary/result.json"
P4O_DECISION = P4O_RUN_DIR / "summary/decision.json"
P4O_MANIFEST = P4O_RUN_DIR / "hashes/manifest.json"
P4O_SOURCE_MANIFEST = P4O_RUN_DIR / "hashes/source_manifest.after.json"
P4O_CONFIG_SHA256 = "a0bb25c4769d5505eb77c5e502077ce2b42755849d0fab3067f1c421dcc0da50"
P4O_RESULT_SHA256 = "9967fedf2160e8374260e6c6d8ccd77f6200c08280d5f26b201bac833e630383"
P4O_DECISION_SHA256 = "b0efa2304811c7ecb13d2b08a85618947ed84b555aadc45515ec889e85efd6c1"
P4O_MANIFEST_SHA256 = "ec5f989d5e8a0df2c26e6c8acb03388fc804f589905673ff37b57811a3e6ef1f"
P4O_SOURCE_MANIFEST_SHA256 = (
    "0fb82c33c5efb69b21cd9df1882f0e0703f0da811a1f07c85f61a93c44c1b2be"
)

SELECTION_SEED = 2026080261
COLLECTION_SEED = 2026080262
REPEATS = 4
EXPECTED_SESSIONS = 8
EXPECTED_WORKFLOW_RUNS = 120
WORKFLOWS_PER_BLOCK = 15
PHYSICAL_INGRESS_GRACE_MS = 1000.0
EXPECTED_SELECTION_SHA256 = (
    "29920b172f0fa569291d8d7043370d9c14f54af750c86e4b9c0d690f4634e1c1"
)
EXPECTED_HARD_SOURCES_BY_BLOCK = (25, 27, 28, 27)
EXPECTED_VALUE_PAIR_COUNTS = (113, 114, 92, 120)
STRATUM_COUNTS = {
    ("join", "fallback"): 3,
    ("join", "retain"): 3,
    ("race", "fallback"): 1,
    ("race", "retain"): 4,
    ("screen", "retain"): 4,
}

MIN_CHANGED_ACTIONS = 4
MIN_CHANGED_BLOCKS = 3
MIN_CHANGED_WORKFLOWS = 2

CLAIM_BOUNDARY = (
    (
        "P4p is a workflow-level bridge from P4o's controlled mechanism result "
        "to open-loop multi-workflow pressure. It removes the engine fence, "
        "held-tool release, and synthetic collision geometry."
    ),
    (
        "Four mutually disjoint blocks contain sixty M-P workflows that had "
        "not appeared in any earlier GPU run. Selection excludes the prior "
        "fifteen and uses only frozen strata plus a deterministic hash."
    ),
    (
        "Each block is a paired v2-legacy-limit4 versus v3-TTL-value-limit4 "
        "comparison at 3.8 workflows/s. AB/BA arm position is balanced."
    ),
    (
        "Both arms use the same 1000 ms physical ingress grace while retaining "
        "the frozen 10/20/40 ms event-time logical TTLs."
    ),
    (
        "The primary units are four workflow-disjoint paired blocks. A GO "
        "requires action-time equal-cost selector disagreements in at least "
        "three blocks, lower hindsight reuse loss, nonincreasing computation, "
        "and performance guardrails."
    ),
    (
        "A positive result supports a multi-workflow mechanism bridge on one "
        "GPU. It does not establish scenario-level prevalence, cross-model "
        "generalization, or a paper-level performance estimate."
    ),
)

_BASE_PREFLIGHT = p4k.preflight
_BASE_COLLECT = p4k.collect
_BASE_SUMMARIZE = p4k.summarize
_BASE_EVALUATE = p4k.evaluate
_BASE_EXECUTE = p4k.execute
_BASE_SOURCE_PATHS = p4k._source_paths()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(*parts: object) -> str:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest_drift(path: Path) -> dict[str, dict[str, str | None]]:
    manifest = _read_json(path)
    drift = {}
    for raw_path, expected in manifest.items():
        source = Path(raw_path)
        current = p4k.p4b._sha256(source) if source.is_file() else None
        if current != expected:
            drift[str(source)] = {
                "frozen_sha256": expected,
                "current_sha256": current,
            }
    return drift


def _source_paths() -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                *_BASE_SOURCE_PATHS,
                Path(__file__),
                PROJECT_ROOT / "tests/test_p4p_disjoint_multiworkflow_bridge.py",
                P4K_CONFIG,
                P4K_RESULT,
                P4K_DECISION,
                P4K_MANIFEST,
                P4K_SOURCE_MANIFEST,
                P4O_CONFIG,
                P4O_RESULT,
                P4O_DECISION,
                P4O_MANIFEST,
                P4O_SOURCE_MANIFEST,
            )
        )
    )


def _candidate_groups(
    config: dict[str, Any], predictions: list[dict[str, Any]]
) -> tuple[
    dict[tuple[str, str, str], list[dict[str, Any]]],
    dict[str, tuple[Any, ...]],
]:
    events = p4k.p4h.e1t.load_events(config)
    decisions = {
        str(row["workflow_id"]): row
        for row in p4k.p4h._read_jsonl(p4k.p4h.COLLECTION_DECISIONS)
    }
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for prediction in predictions:
        fallback = float(prediction["harm_probability"]) >= p4k.p4h.THRESHOLD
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
            "gated_conditional_ttls_ms": per_tool if fallback else conditional,
        }
        groups[(row["workflow_type"], action, row["scenario_id"])].append(row)
    return groups, events


def select_workflow_blocks(
    config: dict[str, Any], predictions: list[dict[str, Any]]
) -> list[list[dict[str, Any]]]:
    groups, events = _candidate_groups(config, predictions)
    used = set(p4k.p4h.EXPECTED_WORKFLOW_IDS)
    blocks: list[list[dict[str, Any]]] = []
    for block_index in range(REPEATS):
        block: list[dict[str, Any]] = []
        for workflow_type, action in p4k.p4h.STRATA:
            count = STRATUM_COUNTS[(workflow_type, action)]
            candidates = [
                dict(row)
                for scenario_id in p4k.p4h.SCENARIOS
                for row in groups[(workflow_type, action, scenario_id)]
                if row["workflow_id"] not in used
            ]
            if len(candidates) < count:
                raise ValueError(
                    f"insufficient disjoint candidates for {(workflow_type, action)}"
                )
            chosen_rows: list[dict[str, Any]] = []
            while len(chosen_rows) < count:
                selected_scenarios = {
                    str(row["scenario_id"]) for row in chosen_rows
                }
                fresh_scenario = [
                    row
                    for row in candidates
                    if str(row["scenario_id"]) not in selected_scenarios
                ]
                pool = fresh_scenario or candidates
                chosen = min(
                    pool,
                    key=lambda row: _digest(
                        SELECTION_SEED,
                        "background",
                        block_index,
                        workflow_type,
                        action,
                        len(chosen_rows),
                        row["workflow_id"],
                    ),
                )
                chosen_rows.append(chosen)
                candidates.remove(chosen)
            for chosen in chosen_rows:
                used.add(str(chosen["workflow_id"]))
                block.append(chosen)
        block.sort(
            key=lambda row: _digest(
                SELECTION_SEED, "order", block_index, row["workflow_id"]
            )
        )
        if len(block) != WORKFLOWS_PER_BLOCK:
            raise ValueError("P4p block does not contain fifteen workflows")
        for block_position, spec in enumerate(block):
            workflow_events = events[str(spec["workflow_id"])]
            if len(workflow_events) != 3:
                raise ValueError("P4p workflow does not contain three agents")
            spec.update(
                {
                    "workflow_index": int(workflow_events[0].workflow_index),
                    "value_profile": str(workflow_events[0].context_profile),
                    "team_profile": str(workflow_events[0].team_profile),
                    "prefix_tokens": [
                        event.prefix_tokens for event in workflow_events
                    ],
                    "query_patterns": [
                        event.query_pattern for event in workflow_events
                    ],
                    "scope_profiles": [
                        event.scope_profile for event in workflow_events
                    ],
                    "raw_match_counts": [
                        event.match_count for event in workflow_events
                    ],
                    "raw_outcomes": [event.outcome for event in workflow_events],
                    "p4p_block_index": block_index,
                    "p4p_block_position": block_position,
                }
            )
        blocks.append(block)
    return blocks


def select_workflows(
    config: dict[str, Any], predictions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    return [
        workflow
        for block in select_workflow_blocks(config, predictions)
        for workflow in block
    ]


def _block_ids(blocks: list[list[dict[str, Any]]]) -> list[list[str]]:
    return [
        [str(workflow["workflow_id"]) for workflow in block] for block in blocks
    ]


def _selection_sha256(blocks: list[list[dict[str, Any]]]) -> str:
    payload = json.dumps(_block_ids(blocks), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _static_block_metrics(blocks: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    metrics = []
    for block_index, block in enumerate(blocks):
        protected = [
            (float(ttl), int(prefix), str(row["workflow_id"]))
            for row in block
            for ttl, prefix in zip(
                row["gated_conditional_ttls_ms"],
                row["prefix_tokens"],
                strict=True,
            )
            if float(ttl) > 0.0
        ]
        pair_count = sum(
            prefix_a == prefix_b
            and ttl_a != ttl_b
            and workflow_a != workflow_b
            for index, (ttl_a, prefix_a, workflow_a) in enumerate(protected)
            for ttl_b, prefix_b, workflow_b in protected[index + 1 :]
        )
        metrics.append(
            {
                "block_index": block_index,
                "workflow_count": len(block),
                "protected_agent_count": len(protected),
                "positive_ttl_counts": dict(
                    sorted(Counter(ttl for ttl, _, _ in protected).items())
                ),
                "cross_workflow_same_prefix_different_value_pairs": pair_count,
                "scenario_counts": dict(
                    sorted(Counter(row["scenario_id"] for row in block).items())
                ),
                "stratum_counts": {
                    f"{key[0]}::{key[1]}": value
                    for key, value in sorted(
                        Counter(
                            (row["workflow_type"], row["gate_action"])
                            for row in block
                        ).items()
                    )
                },
            }
        )
    return metrics


def _blocks_from_workflows(
    workflows: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    blocks = []
    for block_index in range(REPEATS):
        block = sorted(
            (
                row
                for row in workflows
                if int(row["p4p_block_index"]) == block_index
            ),
            key=lambda row: int(row["p4p_block_position"]),
        )
        blocks.append(block)
    return blocks


def workflow_order(
    workflows: list[dict[str, Any]], _load_index: int, repeat_index: int
) -> list[dict[str, Any]]:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4p matrix")
    block = _blocks_from_workflows(workflows)[repeat_index]
    if len(block) != WORKFLOWS_PER_BLOCK:
        raise ValueError("P4p runtime block is incomplete")
    return block


def workflow_shift(repeat_index: int) -> int:
    if not 0 <= repeat_index < REPEATS:
        raise ValueError("repeat index is outside the frozen P4p matrix")
    return repeat_index


def _order_integrity(
    sessions: list[dict[str, Any]], workflows: list[dict[str, Any]]
) -> dict[str, bool]:
    blocks = _blocks_from_workflows(workflows)
    expected_keys = {
        (repeat_index, arm)
        for repeat_index in range(REPEATS)
        for arm in p4k.ARMS
    }
    actual_keys = {
        (int(session["repeat_index"]), str(session["arm"]))
        for session in sessions
    }
    positions = {arm: Counter() for arm in p4k.ARMS}
    paired = True
    arm_orders = True
    arm_positions = True
    workflow_orders = True
    block_metadata = True
    populations = True
    for repeat_index in range(REPEATS):
        selected = [
            session
            for session in sessions
            if int(session["repeat_index"]) == repeat_index
        ]
        expected_arm_order = p4k.arm_order(0, repeat_index)
        expected_ids = tuple(
            str(row["workflow_id"]) for row in blocks[repeat_index]
        )
        paired = paired and len(
            {tuple(session["workflow_order"]) for session in selected}
        ) == 1
        arm_orders = arm_orders and all(
            tuple(session["arm_order"]) == expected_arm_order
            for session in selected
        )
        arm_positions = arm_positions and all(
            int(session["arm_order_index"])
            == expected_arm_order.index(str(session["arm"]))
            for session in selected
        )
        workflow_orders = workflow_orders and all(
            tuple(str(value) for value in session["workflow_order"])
            == expected_ids
            for session in selected
        )
        block_metadata = block_metadata and all(
            int(session["p4p_workflow_block_index"]) == repeat_index
            for session in selected
        )
        populations = populations and all(
            len(session["workflow_rows"]) == WORKFLOWS_PER_BLOCK
            and {
                str(row["workflow_id"]) for row in session["workflow_rows"]
            }
            == set(expected_ids)
            for session in selected
        )
        for session in selected:
            positions[str(session["arm"])][int(session["arm_order_index"])] += 1
    flat_ids = [item for block in _block_ids(blocks) for item in block]
    return {
        "matrix_complete_and_unique": actual_keys == expected_keys,
        "workflow_population_complete": populations,
        "paired_workflow_order_matched": paired,
        "actual_arm_orders_match_frozen": arm_orders,
        "actual_arm_positions_match_frozen": arm_positions,
        "actual_workflow_orders_match_frozen": workflow_orders,
        "arm_position_balanced": all(
            positions[arm] == Counter({0: 2, 1: 2}) for arm in p4k.ARMS
        ),
        "workflow_block_metadata_exact": block_metadata,
        "workflow_blocks_disjoint": len(flat_ids) == len(set(flat_ids)) == 60,
    }


@contextmanager
def _patched_p4k():
    replacements = {
        "RUN_ID": RUN_ID,
        "CLAIM_BOUNDARY": CLAIM_BOUNDARY,
        "REPEATS": REPEATS,
        "EXPECTED_SESSIONS": EXPECTED_SESSIONS,
        "EXPECTED_WORKFLOW_RUNS": EXPECTED_WORKFLOW_RUNS,
        "COLLECTION_SEED": COLLECTION_SEED,
        "WORKFLOW_SHIFT": 0,
        "_source_paths": _source_paths,
        "workflow_order": workflow_order,
        "workflow_shift": workflow_shift,
        "_order_integrity": _order_integrity,
        "collect": collect,
        "summarize": summarize,
        "evaluate": evaluate,
    }
    originals = {name: getattr(p4k, name) for name in replacements}
    original_select = p4k.p4h.select_workflows
    original_grace = p4k.p4e.INGRESS_GRACE_MS
    try:
        for name, value in replacements.items():
            setattr(p4k, name, value)
        p4k.p4h.select_workflows = select_workflows
        p4k.p4e.INGRESS_GRACE_MS = PHYSICAL_INGRESS_GRACE_MS
        yield
    finally:
        p4k.p4e.INGRESS_GRACE_MS = original_grace
        p4k.p4h.select_workflows = original_select
        for name, value in originals.items():
            setattr(p4k, name, value)


def _selection_config(
    blocks: list[list[dict[str, Any]]], metrics: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "source_population": "M-P frozen-gate workflows with no prior GPU run",
        "selection_seed": SELECTION_SEED,
        "label_blind_to_runtime_outcomes": True,
        "selection_rule": (
            "exclude the prior fifteen GPU workflows; within each frozen "
            "topology/gate stratum greedily preserve scenario diversity and "
            "take the minimum deterministic hash"
        ),
        "excluded_workflow_ids": list(p4k.p4h.EXPECTED_WORKFLOW_IDS),
        "stratum_counts_per_block": {
            f"{key[0]}::{key[1]}": value
            for key, value in STRATUM_COUNTS.items()
        },
        "selection_sha256": _selection_sha256(blocks),
        "workflow_blocks": _block_ids(blocks),
        "static_block_metrics": metrics,
    }


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    with _patched_p4k():
        check, config, workflows, predictions = _BASE_PREFLIGHT(output_root)
    blocks = _blocks_from_workflows(workflows)
    metrics = _static_block_metrics(blocks)
    selection_hash = _selection_sha256(blocks)
    p4k_parent = _read_json(P4K_RESULT)
    p4o_parent = _read_json(P4O_RESULT)
    checks = dict(check["checks"])
    checks.pop("selected_workflows_match_parent", None)
    checks["shared_mechanism_constants_frozen"] = (
        p4k.p4e.INGRESS_GRACE_MS == 250.0
        and PHYSICAL_INGRESS_GRACE_MS == 1000.0
        and p4k.p4e.POST_ARRIVAL_CAP_MS == 1000.0
        and p4k.p4e.EPISODE_MIN_ATTEMPTS == 2
        and p4k.p4e.EPISODE_MIN_BLOCKED_MS == 0.0
    )
    checks.update(
        {
            "selection_frozen": selection_hash == EXPECTED_SELECTION_SHA256,
            "four_disjoint_blocks": (
                len(blocks) == REPEATS
                and all(len(block) == WORKFLOWS_PER_BLOCK for block in blocks)
                and len(
                    {
                        str(row["workflow_id"])
                        for block in blocks
                        for row in block
                    }
                )
                == EXPECTED_WORKFLOW_RUNS // 2
            ),
            "all_workflows_gpu_naive": not (
                {
                    str(row["workflow_id"])
                    for block in blocks
                    for row in block
                }
                & set(p4k.p4h.EXPECTED_WORKFLOW_IDS)
            ),
            "static_exposure_geometry_frozen": (
                tuple(int(row["protected_agent_count"]) for row in metrics)
                == EXPECTED_HARD_SOURCES_BY_BLOCK
                and tuple(
                    int(row["cross_workflow_same_prefix_different_value_pairs"])
                    for row in metrics
                )
                == EXPECTED_VALUE_PAIR_COUNTS
            ),
            "p4k_config_frozen": p4k.p4b._sha256(P4K_CONFIG)
            == P4K_CONFIG_SHA256,
            "p4k_result_frozen": p4k.p4b._sha256(P4K_RESULT)
            == P4K_RESULT_SHA256,
            "p4k_decision_frozen": p4k.p4b._sha256(P4K_DECISION)
            == P4K_DECISION_SHA256,
            "p4k_manifest_frozen": p4k.p4b._sha256(P4K_MANIFEST)
            == P4K_MANIFEST_SHA256,
            "p4k_source_manifest_frozen": p4k.p4b._sha256(
                P4K_SOURCE_MANIFEST
            )
            == P4K_SOURCE_MANIFEST_SHA256,
            "p4k_manifest_exact": p4k._manifest_valid(
                P4K_RUN_DIR, P4K_MANIFEST
            ),
            "p4k_source_unchanged": not _manifest_drift(P4K_SOURCE_MANIFEST),
            "p4k_parent_boundary_exact": (
                p4k_parent["decision"]["status"]
                == "INCONCLUSIVE_P4K_NO_TIEBREAK_EXPOSURE"
                and bool(p4k_parent["decision"]["integrity_passed"])
                and not bool(p4k_parent["decision"]["mechanism_signal_passed"])
                and bool(p4k_parent["decision"]["performance_signal_passed"])
            ),
            "p4o_config_frozen": p4k.p4b._sha256(P4O_CONFIG)
            == P4O_CONFIG_SHA256,
            "p4o_result_frozen": p4k.p4b._sha256(P4O_RESULT)
            == P4O_RESULT_SHA256,
            "p4o_decision_frozen": p4k.p4b._sha256(P4O_DECISION)
            == P4O_DECISION_SHA256,
            "p4o_manifest_frozen": p4k.p4b._sha256(P4O_MANIFEST)
            == P4O_MANIFEST_SHA256,
            "p4o_source_manifest_frozen": p4k.p4b._sha256(
                P4O_SOURCE_MANIFEST
            )
            == P4O_SOURCE_MANIFEST_SHA256,
            "p4o_manifest_exact": p4k._manifest_valid(
                P4O_RUN_DIR, P4O_MANIFEST
            ),
            "p4o_source_unchanged": not _manifest_drift(P4O_SOURCE_MANIFEST),
            "p4o_parent_go_exact": (
                p4o_parent["decision"]["status"]
                == "GO_P4O_DEADLINE_ALIGNED_COLLISION"
                and bool(p4o_parent["decision"]["integrity_passed"])
                and bool(p4o_parent["decision"]["mechanism_signal_passed"])
                and bool(p4o_parent["decision"]["performance_signal_passed"])
            ),
        }
    )
    config["selection"] = _selection_config(blocks, metrics)
    check.update(
        {
            "passed": all(bool(value) for value in checks.values()),
            "checks": checks,
            "run_id": RUN_ID,
            "parent_run_ids": [P4K_RUN_ID, P4O_RUN_ID],
            "repeats": REPEATS,
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "selected_workflow_ids": [
                str(row["workflow_id"]) for row in workflows
            ],
            "workflow_blocks": _block_ids(blocks),
            "selection_sha256": selection_hash,
            "static_block_metrics": metrics,
            "physical_ingress_grace_ms": PHYSICAL_INGRESS_GRACE_MS,
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    return check, config, workflows, predictions


async def collect(
    base_config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with _patched_p4k():
        sessions, environment = await _BASE_COLLECT(
            base_config, workflows, trace_file
        )
    blocks = _blocks_from_workflows(workflows)
    for session in sessions:
        block_index = int(session["repeat_index"])
        session.update(
            {
                "p4p_workflow_block_index": block_index,
                "p4p_workflow_block_sha256": hashlib.sha256(
                    json.dumps(
                        _block_ids(blocks)[block_index], separators=(",", ":")
                    ).encode("utf-8")
                ).hexdigest(),
                "p4p_runtime_lineage": "p4k_natural_open_loop_collector",
            }
        )
    environment.update(
        {
            "p4p_workflow_block_count": REPEATS,
            "p4p_selection_sha256": _selection_sha256(blocks),
            "p4p_physical_ingress_grace_ms": PHYSICAL_INGRESS_GRACE_MS,
            "p4p_runtime_lineage": "p4k_natural_open_loop_collector",
        }
    )
    return sessions, environment


def _changed_action_lineage(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    arm = p4k.VALUE_ARM
    changed = summary["telemetry"]["shadow_trace_by_arm"][arm][
        "changed_actions"
    ]
    program_context: dict[str, dict[str, Any]] = {}
    for session in sessions:
        if str(session["arm"]) != arm:
            continue
        for workflow in session["workflow_rows"]:
            for agent in workflow["agents"]:
                program_id = (
                    f"e1t-{session['session_id']}-{workflow['workflow_id']}"
                    f"-agent-{int(agent['agent_index'])}"
                )
                program_context[program_id] = {
                    "workflow_id": str(workflow["workflow_id"]),
                    "block_index": int(session["repeat_index"]),
                    "agent": agent,
                }
    lease_context: dict[str, dict[str, Any]] = {}
    for row in lease_rows:
        if row.get("capture_arm") != arm or row.get("event_type") != "acquired":
            continue
        lease_context.setdefault(
            str(row["lease_id"]),
            {
                "program_id": str(row["workflow_id"]),
                "acquired_at": float(row["acquired_at"]),
            },
        )
    action_rows = {
        (int(row["capture_repeat_index"]), str(row["probe"]["attempt_id"])): row
        for row in admission_rows
        if row.get("capture_arm") == arm
        and bool(row["probe"]["revocation_applied"])
    }
    mapped_actions = 0
    changed_workflows: set[str] = set()
    changed_blocks: set[int] = set()
    useful_children = []
    for item in changed:
        repeat_index = int(item["repeat_index"])
        action = action_rows.get((repeat_index, str(item["attempt_id"])))
        if action is None:
            continue
        mapped_actions += 1
        changed_blocks.add(repeat_index)
        legacy_ids = {str(value) for value in item["legacy_lease_ids"]}
        value_ids = {str(value) for value in item["value_lease_ids"]}
        for lease_id in legacy_ids ^ value_ids:
            lease = lease_context.get(lease_id)
            if lease is None:
                continue
            context = program_context.get(str(lease["program_id"]))
            if context is not None:
                changed_workflows.add(str(context["workflow_id"]))
        for lease_id in legacy_ids - value_ids:
            lease = lease_context.get(lease_id)
            if lease is None:
                continue
            context = program_context.get(str(lease["program_id"]))
            if context is None:
                continue
            agent = context["agent"]
            if not bool(agent["continuation_requested"]):
                continue
            submitted = agent.get("continuation_submit_mono_s")
            if submitted is None:
                continue
            action_time = float(action["probe"]["decision_time"])
            deadline = float(lease["acquired_at"]) + float(
                agent["model_ttl_ms"]
            ) / 1000.0
            useful_children.append(
                {
                    "repeat_index": repeat_index,
                    "workflow_id": str(context["workflow_id"]),
                    "lease_id": lease_id,
                    "post_action": float(submitted) > action_time,
                    "before_logical_deadline": float(submitted) <= deadline,
                    "deadline_margin_ms": round(
                        (deadline - float(submitted)) * 1000.0, 6
                    ),
                }
            )
    return {
        "changed_action_count": len(changed),
        "mapped_action_count": mapped_actions,
        "action_mapping_complete": mapped_actions == len(changed),
        "changed_block_indices": sorted(changed_blocks),
        "changed_block_count": len(changed_blocks),
        "changed_workflow_ids": sorted(changed_workflows),
        "changed_workflow_count": len(changed_workflows),
        "value_preserved_useful_children": useful_children,
        "value_preserved_useful_child_count": len(useful_children),
        "all_value_preserved_useful_children_post_action": bool(useful_children)
        and all(bool(row["post_action"]) for row in useful_children),
        "all_value_preserved_useful_children_before_logical_deadline": bool(
            useful_children
        )
        and all(bool(row["before_logical_deadline"]) for row in useful_children),
        "minimum_value_preserved_deadline_margin_ms": (
            min(float(row["deadline_margin_ms"]) for row in useful_children)
            if useful_children
            else None
        ),
    }


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    with _patched_p4k():
        summary = _BASE_SUMMARIZE(
            sessions, workflows, environment, lease_rows, admission_rows
        )
    blocks = _blocks_from_workflows(workflows)
    summary["selection"].update(
        {
            "selection_seed": SELECTION_SEED,
            "selection_sha256": _selection_sha256(blocks),
            "workflow_ids": [
                str(row["workflow_id"]) for row in workflows
            ],
            "workflow_blocks": _block_ids(blocks),
            "static_block_metrics": _static_block_metrics(blocks),
            "prior_gpu_workflow_overlap_count": len(
                {
                    str(row["workflow_id"]) for row in workflows
                }
                & set(p4k.p4h.EXPECTED_WORKFLOW_IDS)
            ),
        }
    )
    summary["multiworkflow_bridge"] = _changed_action_lineage(
        summary, sessions, lease_rows, admission_rows
    )
    summary["parent_evidence"] = {
        "p4k": {
            "run_id": P4K_RUN_ID,
            "result_sha256": P4K_RESULT_SHA256,
            "status": _read_json(P4K_RESULT)["decision"]["status"],
        },
        "p4o": {
            "run_id": P4O_RUN_ID,
            "result_sha256": P4O_RESULT_SHA256,
            "status": _read_json(P4O_RESULT)["decision"]["status"],
        },
    }
    return summary


def evaluate(
    summary: dict[str, Any],
    sessions: list[dict[str, Any]],
    environment: dict[str, Any],
) -> dict[str, Any]:
    with _patched_p4k():
        decision = _BASE_EVALUATE(summary, sessions, environment)
    traces = summary["telemetry"]["shadow_trace_by_arm"]
    comparison = summary["comparison"]
    repeats = summary["repeat_comparisons"]
    bridge = summary["multiworkflow_bridge"]
    cells = summary["cells"]

    integrity = dict(decision["integrity_checks"])
    integrity.pop("parent_selection_exact", None)
    integrity.pop("matched_hard_source_counts", None)
    integrity.update(
        {
            "selection_and_blocks_frozen": (
                summary["selection"]["selection_sha256"]
                == EXPECTED_SELECTION_SHA256
                and int(summary["selection"]["prior_gpu_workflow_overlap_count"])
                == 0
            ),
            "matched_hard_source_counts": all(
                int(cells[arm]["hard_lease_sources"])
                == sum(EXPECTED_HARD_SOURCES_BY_BLOCK)
                for arm in p4k.ARMS
            ),
            "changed_action_lineage_complete": bool(
                bridge["action_mapping_complete"]
            ),
            "physical_ingress_grace_exact": float(
                environment.get("p4p_physical_ingress_grace_ms", -1.0)
            )
            == PHYSICAL_INGRESS_GRACE_MS,
            "p4k_parent_still_frozen": p4k.p4b._sha256(P4K_RESULT)
            == P4K_RESULT_SHA256,
            "p4o_parent_still_frozen": p4k.p4b._sha256(P4O_RESULT)
            == P4O_RESULT_SHA256,
        }
    )
    integrity_passed = all(bool(value) for value in integrity.values())

    signal = dict(decision["signal_checks"])
    signal.pop("four_of_six_repeats_avoid_5pct_jct_harm", None)
    signal["candidate_changed_action_count"] = int(
        bridge["changed_action_count"]
    )
    signal["candidate_changed_block_count"] = int(
        bridge["changed_block_count"]
    )
    signal["candidate_changed_workflow_count"] = int(
        bridge["changed_workflow_count"]
    )
    signal["candidate_tiebreak_exposed"] = (
        int(bridge["changed_action_count"]) >= MIN_CHANGED_ACTIONS
        and int(bridge["changed_block_count"]) >= MIN_CHANGED_BLOCKS
        and int(bridge["changed_workflow_count"]) >= MIN_CHANGED_WORKFLOWS
    )
    signal["value_preserved_children_post_action"] = bool(
        bridge["all_value_preserved_useful_children_post_action"]
    )
    signal["value_preserved_children_before_logical_deadline"] = bool(
        bridge["all_value_preserved_useful_children_before_logical_deadline"]
    )
    signal["three_of_four_blocks_computed_nonincreasing"] = sum(
        int(row["computed_token_delta"]) <= 0 for row in repeats
    ) >= 3
    signal["pooled_mean_jct_nonworse"] = float(
        comparison["mean_jct_improvement_pct"]
    ) >= 0.0
    signal["pooled_throughput_noninferior_1pct"] = float(
        comparison["throughput_change_pct"]
    ) >= -1.0
    signal["pooled_p95_noninferior_3pct"] = float(
        comparison["p95_jct_change_pct"]
    ) <= 3.0
    signal["three_of_four_blocks_avoid_5pct_jct_harm"] = sum(
        float(row["mean_jct_improvement_pct"]) >= -5.0 for row in repeats
    ) >= 3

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
        "value_preserved_children_post_action",
        "value_preserved_children_before_logical_deadline",
        "computed_tokens_nonincreasing",
        "three_of_four_blocks_computed_nonincreasing",
    )
    performance_keys = (
        "pooled_mean_jct_nonworse",
        "pooled_throughput_noninferior_1pct",
        "pooled_p95_noninferior_3pct",
        "three_of_four_blocks_avoid_5pct_jct_harm",
    )
    mechanism_passed = all(bool(signal[key]) for key in mechanism_keys)
    performance_passed = all(bool(signal[key]) for key in performance_keys)

    changed_count = int(bridge["changed_action_count"])
    if not integrity_passed:
        status = "HOLD_P4P_RUNTIME_INTEGRITY"
    elif changed_count == 0:
        status = "STOP_P4P_NO_NATURAL_TIEBREAK_EXPOSURE"
    elif not bool(signal["candidate_tiebreak_exposed"]):
        status = "HOLD_P4P_SPARSE_TIEBREAK_EXPOSURE"
    elif not all(
        bool(signal[key])
        for key in mechanism_keys
        if key not in (
            "computed_tokens_nonincreasing",
            "three_of_four_blocks_computed_nonincreasing",
        )
    ):
        status = "HOLD_P4P_VALUE_OR_TIMING_PROXY"
    elif not bool(signal["computed_tokens_nonincreasing"]) or not bool(
        signal["three_of_four_blocks_computed_nonincreasing"]
    ):
        status = "HOLD_P4P_COMPUTE_GUARDRAIL"
    elif not performance_passed:
        status = "HOLD_P4P_PERFORMANCE_GUARDRAIL"
    else:
        status = "GO_P4P_DISJOINT_MULTIWORKFLOW_BRIDGE"
    return {
        "status": status,
        "integrity_passed": integrity_passed,
        "mechanism_signal_passed": mechanism_passed,
        "performance_signal_passed": performance_passed,
        "worth_continuing": status == "GO_P4P_DISJOINT_MULTIWORKFLOW_BRIDGE",
        "paper_performance_claim_allowed": False,
        "primary_unit": "workflow_disjoint_paired_block",
        "primary_unit_count": REPEATS,
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "overload_3p8::ttl_value_v3_vs_legacy_v2_limit4",
        "next_gate": (
            "SCENARIO_LEVEL_MULTIWORKFLOW_REPLICATION"
            if status == "GO_P4P_DISJOINT_MULTIWORKFLOW_BRIDGE"
            else "STOP_OR_REDESIGN_VALUE_PROXY"
        ),
    }


def _rewrite_artifacts(
    run_dir: Path, result: dict[str, Any]
) -> dict[str, Any]:
    resolved_path = run_dir / "config/resolved.json"
    resolved = _read_json(resolved_path)
    resolved["upstream_p4j_lineage"] = {
        "run_id": resolved.get("parent_run_id"),
        "result_sha256": resolved.get("parent_result_sha256"),
        "manifest_sha256": resolved.get("parent_manifest_sha256"),
        "source_manifest_sha256": resolved.get("parent_source_manifest_sha256"),
    }
    resolved.update(
        {
            "run_id": RUN_ID,
            "parent_run_ids": [P4K_RUN_ID, P4O_RUN_ID],
            "parent_evidence": {
                "p4k": {
                    "result_sha256": P4K_RESULT_SHA256,
                    "decision_sha256": P4K_DECISION_SHA256,
                    "manifest_sha256": P4K_MANIFEST_SHA256,
                    "source_manifest_sha256": P4K_SOURCE_MANIFEST_SHA256,
                },
                "p4o": {
                    "result_sha256": P4O_RESULT_SHA256,
                    "decision_sha256": P4O_DECISION_SHA256,
                    "manifest_sha256": P4O_MANIFEST_SHA256,
                    "source_manifest_sha256": P4O_SOURCE_MANIFEST_SHA256,
                },
            },
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    resolved["mechanism"].update(
        {
            "physical_ingress_grace_ms": PHYSICAL_INGRESS_GRACE_MS,
            "runtime_lineage": "p4k_natural_open_loop_collector",
            "experimental_controls_removed": [
                "engine_fence",
                "held_tool_release",
                "synthetic_collision_pressure",
            ],
        }
    )
    resolved["matrix"].update(
        {
            "workflow_block_count": REPEATS,
            "workflows_per_block": WORKFLOWS_PER_BLOCK,
            "workflow_blocks": resolved["selection"]["workflow_blocks"],
            "primary_units_are_workflow_disjoint": True,
        }
    )
    resolved["frozen_decision_gates"] = {
        "candidate_changed_action_count_min": MIN_CHANGED_ACTIONS,
        "candidate_changed_block_count_min": MIN_CHANGED_BLOCKS,
        "candidate_changed_workflow_count_min": MIN_CHANGED_WORKFLOWS,
        "changed_actions_same_cost": True,
        "changed_action_value_strictly_lower": True,
        "changed_action_hindsight_total_must_improve": True,
        "value_preserved_children_post_action": True,
        "value_preserved_children_before_logical_deadline": True,
        "computed_token_change_pct_max": 0.0,
        "computed_nonincreasing_block_count_min": 3,
        "mean_jct_improvement_pct_min": 0.0,
        "throughput_change_pct_min": -1.0,
        "p95_jct_change_pct_max": 3.0,
        "block_mean_jct_improvement_pct_min": -5.0,
        "block_mean_jct_min_passing": 3,
    }
    p4k.p4h._write_json(resolved_path, resolved)

    result.update(
        {
            "schema_version": "ml_ttl_p4p_disjoint_multiworkflow_bridge_result_v1",
            "experiment_id": "p4p_disjoint_multiworkflow_bridge",
            "run_id": RUN_ID,
            "parent_run_ids": [P4K_RUN_ID, P4O_RUN_ID],
            "claim_boundary": list(CLAIM_BOUNDARY),
        }
    )
    result["artifact_checks"]["workflow_blocks_complete"] = (
        len(result["summary"]["selection"]["workflow_blocks"]) == REPEATS
        and all(
            len(block) == WORKFLOWS_PER_BLOCK
            for block in result["summary"]["selection"]["workflow_blocks"]
        )
    )
    p4k.p4h._write_json(run_dir / "summary/result.json", result)
    p4k.p4h._write_json(run_dir / "summary/decision.json", result["decision"])
    manifest = {}
    for artifact in sorted(run_dir.rglob("*")):
        if artifact.is_file() and artifact.name != "manifest.json":
            manifest[str(artifact.relative_to(run_dir))] = p4k.p4b._sha256(
                artifact
            )
    p4k.p4h._write_json(run_dir / "hashes/manifest.json", manifest)
    return result


def execute(
    output_root: Path,
    command: str,
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[Path, dict[str, Any]]:
    with _patched_p4k():
        run_dir, result = _BASE_EXECUTE(
            output_root, command, config, workflows, predictions
        )
    return run_dir, _rewrite_artifacts(run_dir, result)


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
