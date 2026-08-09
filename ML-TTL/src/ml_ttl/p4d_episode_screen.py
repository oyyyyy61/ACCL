"""Screen episode-aware admission triggers on the frozen P4b trace."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
P4B_RUN_ID = "p4b_20260801_qwen3_8b_single_4090_factorized_hindsight_v2"
P4B_TRACE = PROJECT_ROOT / "results/e1u" / P4B_RUN_ID / "raw/hard_admission_trace.jsonl"
OUTPUT_NAME = "p4d_20260801_p4b_episode_screen_v1.json"
PARENT_ARM = "oracle_reuse_1000"
ACTION_ARM = "oracle_reuse_revoke_1000"
ATTEMPT_GRID = (1, 2, 3, 4, 8)
BLOCKED_MS_GRID = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_episodes(
    rows: Iterable[dict[str, Any]],
    *,
    arm: str = PARENT_ARM,
) -> list[dict[str, Any]]:
    """Group scheduler attempts by one request lifecycle within a session."""

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("capture_arm") != arm:
            continue
        probe = row["probe"]
        grouped[(str(row["capture_session_id"]), str(probe["request_id"]))].append(row)

    episodes = []
    for (session_id, request_id), observations in sorted(grouped.items()):
        observations.sort(
            key=lambda row: (
                float(row["probe"]["decision_time"]),
                int(row["probe"]["scheduler_step"]),
                str(row["probe"]["attempt_id"]),
            )
        )
        start_time = float(observations[0]["probe"]["decision_time"])
        normalized = []
        for attempt_index, row in enumerate(observations, start=1):
            probe = row["probe"]
            counterfactual = probe["counterfactual"]
            normalized.append(
                {
                    "attempt_id": str(probe["attempt_id"]),
                    "attempt_index": attempt_index,
                    "decision_time": float(probe["decision_time"]),
                    "elapsed_ms": max(
                        0.0,
                        (float(probe["decision_time"]) - start_time) * 1000.0,
                    ),
                    "scheduler_step": int(probe["scheduler_step"]),
                    "actual_outcome": str(row["actual_outcome"]),
                    "kv_admission_flip": bool(counterfactual["kv_admission_flip"]),
                    "lease_count": len(probe["lease_ids"]),
                    "marginal_reclaimable_blocks": int(
                        counterfactual["marginal_reclaimable_blocks"]
                    ),
                    "effective_capacity_gain": int(
                        counterfactual["effective_capacity_gain"]
                    ),
                }
            )
        episodes.append(
            {
                "session_id": session_id,
                "repeat_index": int(observations[0]["capture_repeat_index"]),
                "request_id": request_id,
                "observations": normalized,
                "probe_count": len(normalized),
                "blocked_probe_count": sum(
                    item["actual_outcome"] == "kv_blocked" for item in normalized
                ),
                "flip_probe_count": sum(
                    item["kv_admission_flip"] for item in normalized
                ),
                "actionable": any(
                    item["actual_outcome"] == "kv_blocked" and item["kv_admission_flip"]
                    for item in normalized
                ),
            }
        )
    return episodes


def _percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int(len(ordered) * probability)))
    return ordered[index]


def evaluate_rule(
    episodes: list[dict[str, Any]],
    *,
    min_attempts: int,
    min_blocked_ms: float,
) -> dict[str, Any]:
    """Estimate first-order probe savings after one locally exact release."""

    triggers = []
    total_probes = sum(int(episode["probe_count"]) for episode in episodes)
    actionable = [episode for episode in episodes if episode["actionable"]]
    estimated_removed_probes = 0
    for episode in actionable:
        trigger = next(
            (
                observation
                for observation in episode["observations"]
                if observation["actual_outcome"] == "kv_blocked"
                and observation["kv_admission_flip"]
                and int(observation["attempt_index"]) >= min_attempts
                and float(observation["elapsed_ms"]) >= min_blocked_ms
            ),
            None,
        )
        if trigger is None:
            continue
        probes_after_trigger = int(episode["probe_count"]) - int(
            trigger["attempt_index"]
        )
        estimated_removed_probes += probes_after_trigger
        triggers.append(
            {
                "session_id": episode["session_id"],
                "repeat_index": episode["repeat_index"],
                "request_id": episode["request_id"],
                "trigger_attempt_index": trigger["attempt_index"],
                "trigger_delay_ms": trigger["elapsed_ms"],
                "lease_count": trigger["lease_count"],
                "marginal_reclaimable_blocks": trigger["marginal_reclaimable_blocks"],
                "effective_capacity_gain": trigger["effective_capacity_gain"],
                "estimated_removed_probes": probes_after_trigger,
            }
        )
    delays = [float(trigger["trigger_delay_ms"]) for trigger in triggers]
    repeat_counts = {
        str(repeat): sum(int(trigger["repeat_index"]) == repeat for trigger in triggers)
        for repeat in sorted({int(episode["repeat_index"]) for episode in episodes})
    }
    return {
        "min_attempts": min_attempts,
        "min_blocked_ms": min_blocked_ms,
        "total_parent_probes": total_probes,
        "actionable_episodes": len(actionable),
        "triggered_episodes": len(triggers),
        "triggered_actionable_fraction": (
            len(triggers) / len(actionable) if actionable else 0.0
        ),
        "estimated_removed_probes": estimated_removed_probes,
        "estimated_remaining_probes": total_probes - estimated_removed_probes,
        "estimated_probe_reduction_fraction": (
            estimated_removed_probes / total_probes if total_probes else 0.0
        ),
        "trigger_delay_ms": {
            "min": min(delays) if delays else None,
            "median": _percentile(delays, 0.5),
            "p95": _percentile(delays, 0.95),
            "max": max(delays) if delays else None,
        },
        "max_trigger_lease_count": max(
            (int(trigger["lease_count"]) for trigger in triggers),
            default=0,
        ),
        "repeat_trigger_counts": repeat_counts,
        "triggers": triggers,
        "claim_boundary": (
            "Each trigger is exact only at its recorded allocation boundary; "
            "probe removal after release is a first-order estimate because "
            "runtime state would diverge."
        ),
    }


def screen(rows: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = build_episodes(rows)
    parent_rows = [row for row in rows if row.get("capture_arm") == PARENT_ARM]
    action_rows = [row for row in rows if row.get("capture_arm") == ACTION_ARM]
    attempts = [str(row["probe"]["attempt_id"]) for row in parent_rows]
    candidates = [
        evaluate_rule(
            episodes,
            min_attempts=min_attempts,
            min_blocked_ms=min_blocked_ms,
        )
        for min_attempts in ATTEMPT_GRID
        for min_blocked_ms in BLOCKED_MS_GRID
    ]
    actionable = [episode for episode in episodes if episode["actionable"]]
    return {
        "schema_version": "ml_ttl_p4d_episode_screen_v1",
        "parent_arm": PARENT_ARM,
        "action_reference_arm": ACTION_ARM,
        "integrity": {
            "parent_probe_count": len(parent_rows),
            "parent_attempt_ids_unique": len(attempts) == len(set(attempts)),
            "episode_probe_conservation": sum(
                int(episode["probe_count"]) for episode in episodes
            )
            == len(parent_rows),
            "repeat_indices": sorted(
                {int(row["capture_repeat_index"]) for row in parent_rows}
            ),
            "max_actionable_lease_count": max(
                (
                    int(observation["lease_count"])
                    for episode in actionable
                    for observation in episode["observations"]
                    if observation["kv_admission_flip"]
                ),
                default=0,
            ),
        },
        "episode_summary": {
            "episodes": len(episodes),
            "actionable_episodes": len(actionable),
            "single_probe_actionable_episodes": sum(
                int(episode["probe_count"]) == 1 for episode in actionable
            ),
            "probe_count_max": max(
                (int(episode["probe_count"]) for episode in episodes),
                default=0,
            ),
            "probe_count_by_repeat": {
                str(repeat): sum(
                    int(episode["probe_count"])
                    for episode in episodes
                    if int(episode["repeat_index"]) == repeat
                )
                for repeat in (0, 1)
            },
        },
        "coarse_action_reference": {
            "probes": len(action_rows),
            "actions": sum(
                bool(row["probe"]["revocation_applied"]) for row in action_rows
            ),
            "released_leases": sum(
                len(row["probe"]["revoked_lease_ids"]) for row in action_rows
            ),
        },
        "candidate_grid": candidates,
    }


def execute(trace_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"P4d output already exists: {output_path}")
    rows = load_rows(trace_path)
    result = screen(rows)
    result["source"] = {
        "trace_path": str(trace_path),
        "trace_sha256": _sha256(trace_path),
        "analysis_sha256": _sha256(Path(__file__)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=P4B_TRACE)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results/e1u" / OUTPUT_NAME,
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    preflight = {
        "trace_exists": args.trace.is_file(),
        "output_absent": not args.output.exists(),
    }
    print(json.dumps(preflight, sort_keys=True))
    if not all(preflight.values()):
        raise SystemExit(2)
    if not args.execute:
        return
    result = execute(args.trace, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "episodes": result["episode_summary"]["episodes"],
                "actionable_episodes": result["episode_summary"]["actionable_episodes"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
