"""Run the P4f 2x2 arm/workflow-order robustness canary."""

from __future__ import annotations

import argparse
import asyncio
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
from ml_ttl.e1u_load_calibration import load_config  # noqa: E402

RUN_ID = "p4f_20260801_qwen3_8b_single_4090_order_robustness_v1"
P4E_RUN_DIR = (
    PROJECT_ROOT
    / "results/e1u"
    / "p4e_20260801_qwen3_8b_single_4090_event_time_selective_v1"
)
P4E_RESULT = P4E_RUN_DIR / "summary/result.json"
P4E_SOURCE_MANIFEST = P4E_RUN_DIR / "hashes/source_manifest.after.json"
P4E_RESULT_SHA256 = "449f8e220bab16a7d7ab6ffb2783f9c48c385ff4c399b195403d294d873baac6"
P4E_RUNNER_SHA256 = "06acaed3f1c5a999031a2e1956d25f2fb71987d3e372446c38a34f3cae0327f8"

REPEATS = 4
EXPECTED_SESSIONS = REPEATS * len(p4e.ARMS)
EXPECTED_WORKFLOW_RUNS = EXPECTED_SESSIONS * 15
ORDER_DESIGN = (
    {
        "repeat_index": 0,
        "arm_order_id": "forward",
        "workflow_order_id": "shift0",
        "workflow_shift": 0,
    },
    {
        "repeat_index": 1,
        "arm_order_id": "reverse",
        "workflow_order_id": "shift0",
        "workflow_shift": 0,
    },
    {
        "repeat_index": 2,
        "arm_order_id": "forward",
        "workflow_order_id": "shift3",
        "workflow_shift": 3,
    },
    {
        "repeat_index": 3,
        "arm_order_id": "reverse",
        "workflow_order_id": "shift3",
        "workflow_shift": 3,
    },
)

CLAIM_BOUNDARY = (
    "P4f freezes the complete P4e mechanism, thresholds, source set, and load.",
    (
        "The only factors changed are four crossed arm-order and workflow-order "
        "cells within one fresh engine run."
    ),
    (
        "Each order cell contains the same fifteen development workflows and is "
        "a technical order condition, not an independent population sample."
    ),
    (
        "The source set still uses frozen hindsight reuse outcomes; deployable "
        "selection and fresh-workflow generalization remain later gates."
    ),
    (
        "Order robustness supports mechanism stability within this finite burst "
        "and does not authorize a paper-level performance claim."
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


def order_cell(repeat_index: int) -> dict[str, Any]:
    try:
        return dict(ORDER_DESIGN[repeat_index])
    except IndexError as error:
        raise ValueError(f"unsupported P4f repeat: {repeat_index}") from error


def factorial_arm_order(
    _load_index: int,
    repeat_index: int,
) -> tuple[str, ...]:
    design = order_cell(repeat_index)
    if design["arm_order_id"] == "forward":
        return p4e.ARMS
    return tuple(reversed(p4e.ARMS))


def factorial_workflow_order(
    workflows: list[dict[str, Any]],
    _load_index: int,
    repeat_index: int,
) -> list[dict[str, Any]]:
    shift = int(order_cell(repeat_index)["workflow_shift"])
    return workflows[shift:] + workflows[:shift]


@contextmanager
def p4e_factorial_runtime() -> Iterator[None]:
    """Temporarily inject the P4f design without changing P4e source."""

    saved = {
        "RUN_ID": p4e.RUN_ID,
        "REPEATS": p4e.REPEATS,
        "EXPECTED_SESSIONS": p4e.EXPECTED_SESSIONS,
        "EXPECTED_WORKFLOW_RUNS": p4e.EXPECTED_WORKFLOW_RUNS,
        "_arm_order": p4e._arm_order,
    }
    saved_workflow_order = e1t.workflow_order
    p4e.RUN_ID = RUN_ID
    p4e.REPEATS = REPEATS
    p4e.EXPECTED_SESSIONS = EXPECTED_SESSIONS
    p4e.EXPECTED_WORKFLOW_RUNS = EXPECTED_WORKFLOW_RUNS
    p4e._arm_order = factorial_arm_order
    e1t.workflow_order = factorial_workflow_order
    try:
        yield
    finally:
        e1t.workflow_order = saved_workflow_order
        p4e._arm_order = saved["_arm_order"]
        p4e.EXPECTED_WORKFLOW_RUNS = saved["EXPECTED_WORKFLOW_RUNS"]
        p4e.EXPECTED_SESSIONS = saved["EXPECTED_SESSIONS"]
        p4e.REPEATS = saved["REPEATS"]
        p4e.RUN_ID = saved["RUN_ID"]


def _source_paths(config: dict[str, Any]) -> tuple[Path, ...]:
    return tuple(
        dict.fromkeys(
            (
                Path(__file__),
                P4E_RESULT,
                P4E_SOURCE_MANIFEST,
                *p4e._source_paths(config),
            )
        )
    )


def preflight(
    output_root: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    config = load_config(p4e.BASE_CONFIG)
    workflows = e1t.select_workflows(config)
    p4e_result = json.loads(P4E_RESULT.read_text(encoding="utf-8"))
    p4e_sources = json.loads(P4E_SOURCE_MANIFEST.read_text(encoding="utf-8"))
    runner_path = str(Path(p4e.__file__).resolve())
    source_paths = _source_paths(config)
    factor_pairs = {
        (row["arm_order_id"], row["workflow_order_id"]) for row in ORDER_DESIGN
    }
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "p4e_result_frozen": p4b._sha256(P4E_RESULT) == P4E_RESULT_SHA256,
        "p4e_runner_frozen": (
            p4b._sha256(Path(p4e.__file__)) == P4E_RUNNER_SHA256
            and p4e_sources.get(runner_path) == P4E_RUNNER_SHA256
        ),
        "p4e_gate_passed": (
            p4e_result["decision"]["status"] == "GO_SELECTIVE_MECHANISM_CANARY"
            and bool(p4e_result["decision"]["integrity_passed"])
        ),
        "mechanism_parameters_frozen": (
            p4e.INGRESS_GRACE_MS == 250.0
            and p4e.POST_ARRIVAL_CAP_MS == 1000.0
            and p4e.EPISODE_MIN_ATTEMPTS == 2
            and p4e.EPISODE_MIN_BLOCKED_MS == 0.0
            and p4e.SUBSET_LIMIT == 3
            and p4e.OFFERED_WORKFLOWS_PER_S == 3.8
        ),
        "selection_funnel_frozen": p4b._selection_funnel(workflows)
        == {
            "workflow_count": 15,
            "continuation_count": 23,
            "base_selected_sources": 26,
            "oracle_selected_sources": 17,
            "filtered_false_positive_sources": 9,
        },
        "factorial_design_complete": (
            len(ORDER_DESIGN) == REPEATS
            and len(factor_pairs) == 4
            and Counter(row["arm_order_id"] for row in ORDER_DESIGN)
            == {"forward": 2, "reverse": 2}
            and Counter(row["workflow_order_id"] for row in ORDER_DESIGN)
            == {"shift0": 2, "shift3": 2}
        ),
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
            "order_design": list(ORDER_DESIGN),
            "expected_sessions": EXPECTED_SESSIONS,
            "expected_workflow_runs": EXPECTED_WORKFLOW_RUNS,
            "frozen_parent_result_sha256": P4E_RESULT_SHA256,
            "frozen_parent_runner_sha256": P4E_RUNNER_SHA256,
            "claim_boundary": list(CLAIM_BOUNDARY),
        },
        config,
        workflows,
    )


async def collect(
    config: dict[str, Any],
    workflows: list[dict[str, Any]],
    trace_file: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with p4e_factorial_runtime():
        sessions, environment = await p4e.collect(config, workflows, trace_file)
    for session in sessions:
        design = order_cell(int(session["repeat_index"]))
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
    environment["p4f_order_design"] = list(ORDER_DESIGN)
    return sessions, environment


def _comparison_for_sessions(
    sessions: list[dict[str, Any]],
    candidate: str,
    baseline: str,
) -> dict[str, Any]:
    candidate_sessions = [row for row in sessions if row["arm"] == candidate]
    baseline_sessions = [row for row in sessions if row["arm"] == baseline]
    return p4b._comparison(
        p4e._cell(candidate_sessions),
        p4e._cell(baseline_sessions),
    )


def _paired_workflow_signs(
    sessions: list[dict[str, Any]],
    candidate: str,
    baseline: str,
) -> dict[str, int]:
    candidate_session = next(row for row in sessions if row["arm"] == candidate)
    baseline_session = next(row for row in sessions if row["arm"] == baseline)
    candidate_rows = {
        str(row["workflow_id"]): row for row in candidate_session["workflow_rows"]
    }
    baseline_rows = {
        str(row["workflow_id"]): row for row in baseline_session["workflow_rows"]
    }
    deltas = [
        float(candidate_rows[key]["workflow_wall_ms"])
        - float(baseline_rows[key]["workflow_wall_ms"])
        for key in sorted(candidate_rows)
    ]
    return {
        "pairs": len(deltas),
        "candidate_better": sum(delta < 0.0 for delta in deltas),
        "ties": sum(delta == 0.0 for delta in deltas),
        "candidate_worse": sum(delta > 0.0 for delta in deltas),
    }


def _order_cells(
    sessions: list[dict[str, Any]],
    mechanism: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for repeat_index in range(REPEATS):
        selected = [row for row in sessions if int(row["repeat_index"]) == repeat_index]
        selective_session = next(
            row for row in selected if row["arm"] == p4e.SELECTIVE_ARM
        )
        counters = p4e.extended_admission_counters(
            p4b._session_observations(selective_session)
        )
        design = order_cell(repeat_index)
        rows.append(
            {
                **design,
                "order_cell_id": (
                    f"{design['arm_order_id']}::{design['workflow_order_id']}"
                ),
                "comparisons": {
                    name: mechanism["repeat_comparisons"][name][repeat_index]
                    for name in (
                        "grace_vs_short",
                        "coarse_vs_grace",
                        "selective_vs_grace",
                        "selective_vs_coarse",
                        "selective_vs_short",
                    )
                },
                "selective_action": {
                    "events": counters["hard_admission_action_events"],
                    "leases": counters["hard_admission_action_leases"],
                    "reclaimed_blocks": counters[
                        "hard_admission_action_reclaimed_blocks"
                    ],
                    "probes": counters["hard_admission_probes"],
                    "subset_counterfactuals": counters[
                        "hard_admission_subset_counterfactuals"
                    ],
                },
                "paired_workflow_signs": {
                    "selective_vs_grace": _paired_workflow_signs(
                        selected, p4e.SELECTIVE_ARM, p4e.GRACE_ARM
                    ),
                    "selective_vs_short": _paired_workflow_signs(
                        selected, p4e.SELECTIVE_ARM, p4e.SHORT_ARM
                    ),
                    "selective_vs_coarse": _paired_workflow_signs(
                        selected, p4e.SELECTIVE_ARM, p4e.COARSE_ARM
                    ),
                },
            }
        )
    return rows


def _factor_levels(sessions: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for factor, levels in (
        ("arm_order", ("forward", "reverse")),
        ("workflow_order", ("shift0", "shift3")),
    ):
        field = f"factorial_{factor}"
        output[factor] = {}
        for level in levels:
            selected = [row for row in sessions if row[field] == level]
            output[factor][level] = {
                "sessions": len(selected),
                "selective_vs_grace": _comparison_for_sessions(
                    selected, p4e.SELECTIVE_ARM, p4e.GRACE_ARM
                ),
                "selective_vs_short": _comparison_for_sessions(
                    selected, p4e.SELECTIVE_ARM, p4e.SHORT_ARM
                ),
                "selective_vs_coarse": _comparison_for_sessions(
                    selected, p4e.SELECTIVE_ARM, p4e.COARSE_ARM
                ),
            }
    return output


def _order_integrity(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
) -> dict[str, bool]:
    workflow_ids = [str(row["workflow_id"]) for row in workflows]
    cells = Counter(str(row["order_cell_id"]) for row in sessions)
    return {
        "session_count": len(sessions) == EXPECTED_SESSIONS,
        "four_arms_per_order_cell": cells
        == {
            "forward::shift0": 4,
            "reverse::shift0": 4,
            "forward::shift3": 4,
            "reverse::shift3": 4,
        },
        "arm_orders_exact": all(
            tuple(session["arm_order"])
            == factorial_arm_order(0, int(session["repeat_index"]))
            for session in sessions
        ),
        "workflow_orders_exact": all(
            session["workflow_order"]
            == (
                workflow_ids[int(session["factorial_workflow_shift"]) :]
                + workflow_ids[: int(session["factorial_workflow_shift"])]
            )
            for session in sessions
        ),
        "paired_orders_within_cell": all(
            len(
                {
                    tuple(row["workflow_order"])
                    for row in sessions
                    if int(row["repeat_index"]) == repeat_index
                }
            )
            == 1
            for repeat_index in range(REPEATS)
        ),
    }


def summarize(
    sessions: list[dict[str, Any]],
    workflows: list[dict[str, Any]],
    environment: dict[str, Any],
    lease_rows: list[dict[str, Any]],
    admission_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    with p4e_factorial_runtime():
        mechanism = p4e.summarize(
            sessions, workflows, environment, lease_rows, admission_rows
        )
        parent_decision = p4e.evaluate(mechanism)
    return {
        "mechanism": mechanism,
        "parent_mechanism_decision": parent_decision,
        "order_cells": _order_cells(sessions, mechanism),
        "factor_levels": _factor_levels(sessions),
        "order_integrity": _order_integrity(sessions, workflows),
    }


def evaluate(summary: dict[str, Any]) -> dict[str, Any]:
    mechanism = summary["mechanism"]
    parent = summary["parent_mechanism_decision"]
    order_rows = summary["order_cells"]
    primary = mechanism["comparisons"]["selective_vs_grace"]
    vs_short = mechanism["comparisons"]["selective_vs_short"]
    primary_rows = [row["comparisons"]["selective_vs_grace"] for row in order_rows]
    integrity = {
        "parent_mechanism_integrity": bool(parent["integrity_passed"]),
        "order_matrix_integrity": all(summary["order_integrity"].values()),
        "four_order_cells": len(order_rows) == 4,
        "actions_in_every_cell": all(
            int(row["selective_action"]["events"]) > 0 for row in order_rows
        ),
    }
    positive_jct_cells = sum(
        float(row["mean_jct_improvement_pct"]) > 0.0 for row in primary_rows
    )
    positive_throughput_cells = sum(
        float(row["throughput_change_pct"]) > 0.0 for row in primary_rows
    )
    signal = {
        "pooled_selective_jct_relief_vs_grace": float(
            primary["mean_jct_improvement_pct"]
        )
        > 0.0,
        "pooled_selective_throughput_relief_vs_grace": float(
            primary["throughput_change_pct"]
        )
        > 0.0,
        "pooled_selective_net_jct_vs_short": float(vs_short["mean_jct_improvement_pct"])
        > 0.0,
        "positive_jct_order_cells": positive_jct_cells,
        "positive_throughput_order_cells": positive_throughput_cells,
        "minimum_order_cell_jct_improvement_pct": min(
            float(row["mean_jct_improvement_pct"]) for row in primary_rows
        ),
        "maximum_order_cell_jct_improvement_pct": max(
            float(row["mean_jct_improvement_pct"]) for row in primary_rows
        ),
        "all_order_cells_jct_positive": positive_jct_cells == 4,
        "at_least_three_throughput_cells_positive": (positive_throughput_cells >= 3),
    }
    pooled_core = all(
        signal[key]
        for key in (
            "pooled_selective_jct_relief_vs_grace",
            "pooled_selective_throughput_relief_vs_grace",
            "pooled_selective_net_jct_vs_short",
        )
    )
    if not all(integrity.values()):
        status = "HOLD_ORDER_RUNTIME_INTEGRITY"
    elif (
        pooled_core
        and signal["all_order_cells_jct_positive"]
        and signal["at_least_three_throughput_cells_positive"]
    ):
        status = "GO_ORDER_ROBUST"
    elif pooled_core and positive_jct_cells >= 3:
        status = "CONTINUE_ORDER_SENSITIVITY"
    else:
        status = "HOLD_ORDER_DEPENDENT_SIGNAL"
    return {
        "status": status,
        "integrity_passed": all(integrity.values()),
        "order_signal_passed": status == "GO_ORDER_ROBUST",
        "worth_continuing": status in ("GO_ORDER_ROBUST", "CONTINUE_ORDER_SENSITIVITY"),
        "integrity_checks": integrity,
        "signal_checks": signal,
        "primary_comparison": "selective_vs_grace",
        "paper_performance_claim_allowed": False,
        "next_gate": (
            "FRESH_WORKFLOW_PROSPECTIVE"
            if status == "GO_ORDER_ROBUST"
            else "ORDER_EFFECT_DIAGNOSIS"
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
            "parent_run_id": p4e.RUN_ID,
            "base_config": str(p4e.BASE_CONFIG),
            "selected_workflows": workflows,
            "order_design": list(ORDER_DESIGN),
            "frozen_mechanism": {
                "arms": list(p4e.ARMS),
                "arm_policies": p4e.ARM_POLICIES,
                "ingress_grace_ms": p4e.INGRESS_GRACE_MS,
                "post_arrival_cap_ms": p4e.POST_ARRIVAL_CAP_MS,
                "episode_min_attempts": p4e.EPISODE_MIN_ATTEMPTS,
                "episode_min_blocked_ms": p4e.EPISODE_MIN_BLOCKED_MS,
                "subset_limit": p4e.SUBSET_LIMIT,
                "offered_workflows_per_s": p4e.OFFERED_WORKFLOWS_PER_S,
                "seed": 2026080104,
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
            raise RuntimeError("runtime source files changed during P4f")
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
            raise RuntimeError("P4f raw artifact validation failed")
        finished = datetime.now(UTC)
        result = {
            "schema_version": "ml_ttl_p4f_order_robustness_result_v1",
            "experiment_id": "p4f_order_robustness_canary",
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
