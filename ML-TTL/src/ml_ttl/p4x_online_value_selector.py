"""Qualify online expected-loss ranking on frozen branching-workflow traces."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import shlex
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_ttl.e1h_workflow_holdout import (
    HoldoutEvent,
    frozen_predictions,
    load_config,
    load_training_events,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "p4x_20260803_online_value_selector_holdout_v1"
HORIZON_MS = 20.0
SINGLE_CAPACITIES = (96, 128, 160)
POOLED_CAPACITIES = (192, 256, 320)
PRIMARY_POOLED_CAPACITY = 256
PAIRING_SEED_START = 2026080301
PAIRING_REPETITIONS = 100
BOOTSTRAP_REPETITIONS = 20_000
SHUFFLE_REPETITIONS = 999
SHUFFLE_SEED = 2026081301

E1H_CONFIG = PROJECT_ROOT / "experiments/e1h/configs/confirmatory_holdout_v1.json"
E1H_RUN = (
    PROJECT_ROOT
    / "results/e1h/e1h_20260730_frozen_local_search_holdout_v1"
)
E1H_EVENTS = E1H_RUN / "raw/events.jsonl"
E1H_RESULT = E1H_RUN / "summary/result.json"
E1G_TRAINING = (
    PROJECT_ROOT
    / "results/e1g/e1g_20260730_controlled_multi_agent_search_development_v1"
    / "raw/events.jsonl"
)

FROZEN_SHA256 = {
    E1H_CONFIG: "54c2007fedb5b84fa4c495d17f4e72ace4b749dff3e95d36dff331deac3e8d31",
    E1H_EVENTS: "fb0d70631090638e5d6b2f852e143991ceff4cffa52eee884de1ccab06fd5d1b",
    E1H_RESULT: "f90ee799de4a3b0c0fc124b16ec7fa11b01f603b45857693ad13c18b837c2c83",
    E1G_TRAINING: "8db7636f66944a3b012ed3d77570b71a355ffbae8046f1a0cb0329330c1c5619",
}

POLICIES = (
    "v4_cardinality_first",
    "online_expected_loss",
    "benefit_only",
    "probability_only",
    "recompute_only",
    "oracle",
)

CLAIM_BOUNDARY = (
    "P4x is a CPU counterfactual selector gate over the frozen E1h holdout; "
    "it does not estimate end-to-end GPU performance.",
    "The continuation model is trained only on E1g development events. E1h "
    "outcomes and durations are used only as posterior evaluation labels.",
    "Online selection uses workflow type, query class, scope profile, team "
    "profile, measured prefix benefit, and a frozen 20 ms continuation "
    "probability. It excludes winner identity and future duration.",
    "Pooled episodes contain two independent race workflows and six live "
    "leases, yielding two posterior critical branches under shared pressure.",
    "Blocks are analytically additive in this gate. A GO permits a physical "
    "selector canary with exact marginal reclaimability and no performance claim.",
)


@dataclass(frozen=True)
class BranchLease:
    lease_id: str
    workflow_id: str
    blocks: int
    benefit_ms: float
    critical_probability: float
    actual_critical: bool

    @property
    def expected_loss_ms(self) -> float:
        return self.critical_probability * self.benefit_ms

    @property
    def realized_loss_ms(self) -> float:
        return self.benefit_ms if self.actual_critical else 0.0


@dataclass(frozen=True)
class ReleaseChoice:
    policy: str
    lease_ids: tuple[str, ...]
    released_blocks: int
    required_blocks: int
    expected_loss_ms: float
    probability_mass: float
    benefit_mass_ms: float
    realized_loss_ms: float
    released_critical_leases: int
    released_dead_leases: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _load_holdout_events() -> tuple[HoldoutEvent, ...]:
    events = []
    for line in E1H_EVENTS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(HoldoutEvent(**row))
    return tuple(events)


def load_race_workflows() -> dict[str, tuple[BranchLease, ...]]:
    config = load_config(E1H_CONFIG)
    training = load_training_events(config)
    holdout = _load_holdout_events()
    predictions = frozen_predictions(training, holdout, config)["conditional"]
    grouped: dict[str, list[BranchLease]] = defaultdict(list)
    for event in holdout:
        if event.workflow_type != "race":
            continue
        probability = float(predictions[(event.event_id, HORIZON_MS)])
        grouped[event.workflow_id].append(
            BranchLease(
                lease_id=event.event_id,
                workflow_id=event.workflow_id,
                blocks=event.cache_blocks,
                benefit_ms=event.benefit_ms,
                critical_probability=probability,
                actual_critical=(
                    event.outcome == "reuse"
                    and event.duration_ms is not None
                    and event.duration_ms <= HORIZON_MS
                ),
            )
        )
    return {
        workflow_id: tuple(sorted(branches, key=lambda branch: branch.lease_id))
        for workflow_id, branches in sorted(grouped.items())
    }


def _release_choices(
    branches: tuple[BranchLease, ...], capacity_blocks: int
) -> tuple[ReleaseChoice, ...]:
    if capacity_blocks <= 0:
        raise ValueError("capacity must be positive")
    required = max(0, sum(branch.blocks for branch in branches) - capacity_blocks)
    if required == 0:
        return (
            ReleaseChoice(
                policy="",
                lease_ids=(),
                released_blocks=0,
                required_blocks=0,
                expected_loss_ms=0.0,
                probability_mass=0.0,
                benefit_mass_ms=0.0,
                realized_loss_ms=0.0,
                released_critical_leases=0,
                released_dead_leases=0,
            ),
        )
    choices = []
    for subset_size in range(1, len(branches) + 1):
        for subset in itertools.combinations(branches, subset_size):
            released_blocks = sum(branch.blocks for branch in subset)
            if released_blocks < required:
                continue
            choices.append(
                ReleaseChoice(
                    policy="",
                    lease_ids=tuple(branch.lease_id for branch in subset),
                    released_blocks=released_blocks,
                    required_blocks=required,
                    expected_loss_ms=sum(
                        branch.expected_loss_ms for branch in subset
                    ),
                    probability_mass=sum(
                        branch.critical_probability for branch in subset
                    ),
                    benefit_mass_ms=sum(branch.benefit_ms for branch in subset),
                    realized_loss_ms=sum(
                        branch.realized_loss_ms for branch in subset
                    ),
                    released_critical_leases=sum(
                        branch.actual_critical for branch in subset
                    ),
                    released_dead_leases=sum(
                        not branch.actual_critical for branch in subset
                    ),
                )
            )
    if not choices:
        raise RuntimeError("pressure episode has no feasible release subset")
    return tuple(choices)


def select_release(
    branches: tuple[BranchLease, ...], capacity_blocks: int, policy: str
) -> ReleaseChoice:
    """Select a feasible release subset using only the named policy's inputs."""

    choices = _release_choices(branches, capacity_blocks)
    if policy == "v4_cardinality_first":
        key = lambda choice: (  # noqa: E731
            len(choice.lease_ids),
            choice.expected_loss_ms,
            choice.released_blocks,
            choice.lease_ids,
        )
    elif policy == "online_expected_loss":
        key = lambda choice: (  # noqa: E731
            choice.expected_loss_ms,
            choice.released_blocks - choice.required_blocks,
            len(choice.lease_ids),
            choice.lease_ids,
        )
    elif policy == "benefit_only":
        key = lambda choice: (  # noqa: E731
            choice.benefit_mass_ms,
            choice.released_blocks - choice.required_blocks,
            len(choice.lease_ids),
            choice.lease_ids,
        )
    elif policy == "probability_only":
        key = lambda choice: (  # noqa: E731
            choice.probability_mass,
            choice.released_blocks - choice.required_blocks,
            len(choice.lease_ids),
            choice.lease_ids,
        )
    elif policy == "recompute_only":
        key = lambda choice: (  # noqa: E731
            choice.released_blocks,
            len(choice.lease_ids),
            choice.lease_ids,
        )
    elif policy == "oracle":
        key = lambda choice: (  # noqa: E731
            choice.realized_loss_ms,
            choice.released_blocks - choice.required_blocks,
            len(choice.lease_ids),
            choice.lease_ids,
        )
    else:
        raise ValueError(f"unsupported release policy: {policy}")
    return replace(min(choices, key=key), policy=policy)


def _episode_row(
    episode_id: str,
    branches: tuple[BranchLease, ...],
    capacity_blocks: int,
) -> dict[str, Any]:
    total_critical = sum(branch.actual_critical for branch in branches)
    total_value = sum(branch.realized_loss_ms for branch in branches)
    selections = {
        policy: select_release(branches, capacity_blocks, policy)
        for policy in POLICIES
    }
    return {
        "episode_id": episode_id,
        "workflow_ids": sorted({branch.workflow_id for branch in branches}),
        "lease_count": len(branches),
        "posterior_top_k": total_critical,
        "total_blocks": sum(branch.blocks for branch in branches),
        "capacity_blocks": capacity_blocks,
        "total_critical_value_ms": total_value,
        "selections": {
            policy: {
                **choice.to_dict(),
                "critical_recall": (
                    (total_critical - choice.released_critical_leases)
                    / total_critical
                    if total_critical
                    else 1.0
                ),
                "critical_value_preserved_fraction": (
                    (total_value - choice.realized_loss_ms) / total_value
                    if total_value
                    else 1.0
                ),
                "dead_victim_precision": (
                    choice.released_dead_leases / len(choice.lease_ids)
                    if choice.lease_ids
                    else 1.0
                ),
            }
            for policy, choice in selections.items()
        },
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"episodes": len(rows), "policies": {}}
    for policy in POLICIES:
        selected = [row["selections"][policy] for row in rows]
        result["policies"][policy] = {
            "mean_realized_loss_ms": statistics.fmean(
                row["realized_loss_ms"] for row in selected
            ),
            "mean_expected_loss_ms": statistics.fmean(
                row["expected_loss_ms"] for row in selected
            ),
            "mean_released_blocks": statistics.fmean(
                row["released_blocks"] for row in selected
            ),
            "mean_released_tokens": 16.0
            * statistics.fmean(row["released_blocks"] for row in selected),
            "mean_critical_recall": statistics.fmean(
                row["critical_recall"] for row in selected
            ),
            "mean_critical_value_preserved_fraction": statistics.fmean(
                row["critical_value_preserved_fraction"] for row in selected
            ),
            "mean_dead_victim_precision": statistics.fmean(
                row["dead_victim_precision"] for row in selected
            ),
        }
    oracle_loss = result["policies"]["oracle"]["mean_realized_loss_ms"]
    for policy in POLICIES:
        result["policies"][policy]["oracle_regret_ms"] = (
            result["policies"][policy]["mean_realized_loss_ms"] - oracle_loss
        )
    return result


def _paired_bootstrap_ci(
    differences: list[float], repetitions: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    means = [
        statistics.fmean(rng.choice(differences) for _ in differences)
        for _ in range(repetitions)
    ]
    return _percentile(means, 0.025), _percentile(means, 0.975)


def _pair_workflows(
    workflows: dict[str, tuple[BranchLease, ...]], seed: int
) -> list[tuple[BranchLease, ...]]:
    ordered = sorted(
        workflows,
        key=lambda workflow_id: hashlib.sha256(
            f"{seed}:{workflow_id}".encode("ascii")
        ).hexdigest(),
    )
    if len(ordered) % 2:
        raise ValueError("pooled pairing requires an even workflow count")
    return [
        (*workflows[ordered[index]], *workflows[ordered[index + 1]])
        for index in range(0, len(ordered), 2)
    ]


def _rows_for_episodes(
    episodes: Iterable[tuple[BranchLease, ...]], capacity_blocks: int
) -> list[dict[str, Any]]:
    return [
        _episode_row(
            "+".join(sorted({branch.workflow_id for branch in branches})),
            tuple(branches),
            capacity_blocks,
        )
        for branches in episodes
    ]


def _policy_difference(
    rows: list[dict[str, Any]], baseline: str, candidate: str
) -> list[float]:
    return [
        row["selections"][baseline]["realized_loss_ms"]
        - row["selections"][candidate]["realized_loss_ms"]
        for row in rows
    ]


def _shuffle_control(
    workflows: dict[str, tuple[BranchLease, ...]],
    canonical_pairs: list[tuple[BranchLease, ...]],
    observed_loss_ms: float,
    repetitions: int,
) -> dict[str, Any]:
    branches = [branch for group in workflows.values() for branch in group]
    probabilities_by_benefit: dict[float, list[float]] = defaultdict(list)
    for branch in branches:
        probabilities_by_benefit[branch.benefit_ms].append(
            branch.critical_probability
        )
    null_losses = []
    for repetition in range(repetitions):
        rng = random.Random(SHUFFLE_SEED + repetition)
        shuffled: dict[str, float] = {}
        for benefit_ms, probabilities in probabilities_by_benefit.items():
            lease_ids = sorted(
                branch.lease_id
                for branch in branches
                if branch.benefit_ms == benefit_ms
            )
            values = list(probabilities)
            rng.shuffle(values)
            shuffled.update(zip(lease_ids, values, strict=True))
        shuffled_pairs = [
            tuple(
                replace(
                    branch,
                    critical_probability=shuffled[branch.lease_id],
                )
                for branch in pair
            )
            for pair in canonical_pairs
        ]
        rows = _rows_for_episodes(shuffled_pairs, PRIMARY_POOLED_CAPACITY)
        null_losses.append(
            _aggregate(rows)["policies"]["online_expected_loss"][
                "mean_realized_loss_ms"
            ]
        )
    return {
        "scheme": "within_benefit_probability_permutation",
        "repetitions": repetitions,
        "observed_mean_loss_ms": observed_loss_ms,
        "null_mean_loss_ms": statistics.fmean(null_losses),
        "null_q05_loss_ms": _percentile(null_losses, 0.05),
        "null_q95_loss_ms": _percentile(null_losses, 0.95),
        "lower_tail_p_value": (
            1 + sum(value <= observed_loss_ms for value in null_losses)
        )
        / (repetitions + 1),
    }


def analyze(
    *,
    pairing_repetitions: int = PAIRING_REPETITIONS,
    bootstrap_repetitions: int = BOOTSTRAP_REPETITIONS,
    shuffle_repetitions: int = SHUFFLE_REPETITIONS,
) -> dict[str, Any]:
    workflows = load_race_workflows()
    canonical_pairs = _pair_workflows(workflows, PAIRING_SEED_START)
    canonical_rows = _rows_for_episodes(
        canonical_pairs,
        PRIMARY_POOLED_CAPACITY,
    )
    canonical = _aggregate(canonical_rows)
    v4_differences = _policy_difference(
        canonical_rows,
        "v4_cardinality_first",
        "online_expected_loss",
    )
    benefit_differences = _policy_difference(
        canonical_rows,
        "benefit_only",
        "online_expected_loss",
    )
    v4_ci = _paired_bootstrap_ci(
        v4_differences,
        bootstrap_repetitions,
        PAIRING_SEED_START + 10_000,
    )
    benefit_ci = _paired_bootstrap_ci(
        benefit_differences,
        bootstrap_repetitions,
        PAIRING_SEED_START + 20_000,
    )

    pairing_rows = []
    for offset in range(pairing_repetitions):
        seed = PAIRING_SEED_START + offset
        rows = _rows_for_episodes(
            _pair_workflows(workflows, seed),
            PRIMARY_POOLED_CAPACITY,
        )
        pairing_rows.append(
            {
                "seed": seed,
                "gain_vs_v4_ms": statistics.fmean(
                    _policy_difference(
                        rows,
                        "v4_cardinality_first",
                        "online_expected_loss",
                    )
                ),
                "gain_vs_benefit_only_ms": statistics.fmean(
                    _policy_difference(
                        rows,
                        "benefit_only",
                        "online_expected_loss",
                    )
                ),
            }
        )

    single_episodes = list(workflows.values())
    single_pressure = {
        str(capacity): _aggregate(_rows_for_episodes(single_episodes, capacity))
        for capacity in SINGLE_CAPACITIES
    }
    pooled_pressure = {
        str(capacity): _aggregate(_rows_for_episodes(canonical_pairs, capacity))
        for capacity in POOLED_CAPACITIES
    }
    online_primary = canonical["policies"]["online_expected_loss"]
    v4_primary = canonical["policies"]["v4_cardinality_first"]
    shuffle = _shuffle_control(
        workflows,
        canonical_pairs,
        online_primary["mean_realized_loss_ms"],
        shuffle_repetitions,
    )
    v4_pairing_gains = [row["gain_vs_v4_ms"] for row in pairing_rows]
    benefit_pairing_gains = [
        row["gain_vs_benefit_only_ms"] for row in pairing_rows
    ]
    pooled_pressure_gains = {
        capacity: (
            summary["policies"]["v4_cardinality_first"][
                "mean_realized_loss_ms"
            ]
            - summary["policies"]["online_expected_loss"][
                "mean_realized_loss_ms"
            ]
        )
        for capacity, summary in pooled_pressure.items()
    }
    checks = {
        "frozen_inputs_exact": all(
            path.is_file() and _sha256(path) == expected
            for path, expected in FROZEN_SHA256.items()
        ),
        "race_population_exact": len(workflows) == 54
        and all(len(branches) == 3 for branches in workflows.values()),
        "posterior_top1_exact": all(
            sum(branch.actual_critical for branch in branches) == 1
            for branches in workflows.values()
        ),
        "pooled_six_lease_top2_exact": all(
            len(pair) == 6 and sum(branch.actual_critical for branch in pair) == 2
            for pair in canonical_pairs
        ),
        "canonical_gain_vs_v4_ci_positive": v4_ci[0] > 0.0,
        "v4_gain_positive_across_pairings": all(
            value > 0.0 for value in v4_pairing_gains
        ),
        "online_signal_adds_median_value": statistics.median(
            benefit_pairing_gains
        )
        > 0.0,
        "online_signal_adds_value_in_majority_of_pairings": sum(
            value > 0.0 for value in benefit_pairing_gains
        )
        > pairing_repetitions / 2,
        "probability_shuffle_rejected": shuffle["lower_tail_p_value"] <= 0.01,
        "pooled_pressure_gains_nonnegative": all(
            value >= 0.0 for value in pooled_pressure_gains.values()
        ),
        "released_blocks_do_not_increase": (
            online_primary["mean_released_blocks"]
            <= v4_primary["mean_released_blocks"]
        ),
    }
    passed = all(checks.values())
    return {
        "schema_version": "ml_ttl_p4x_online_value_selector_result_v1",
        "experiment_id": "p4x_online_value_selector",
        "run_id": RUN_ID,
        "claim_boundary": list(CLAIM_BOUNDARY),
        "dataset": {
            "training_events": 405,
            "holdout_events": 486,
            "race_workflows": len(workflows),
            "race_leases": sum(len(branches) for branches in workflows.values()),
            "horizon_ms": HORIZON_MS,
            "online_features": [
                "workflow_type",
                "query_class",
                "scope_profile",
                "team_profile",
                "prefix_benefit_ms",
            ],
            "posterior_labels": ["race_winner", "tool_duration_ms"],
        },
        "primary_pooled": {
            "pairing_seed": PAIRING_SEED_START,
            "capacity_blocks": PRIMARY_POOLED_CAPACITY,
            **canonical,
            "online_gain_vs_v4_ms": statistics.fmean(v4_differences),
            "online_gain_vs_v4_95ci_ms": list(v4_ci),
            "online_gain_vs_benefit_only_ms": statistics.fmean(
                benefit_differences
            ),
            "online_gain_vs_benefit_only_95ci_ms": list(benefit_ci),
        },
        "pairing_robustness": {
            "repetitions": pairing_repetitions,
            "gain_vs_v4_ms": {
                "min": min(v4_pairing_gains),
                "median": statistics.median(v4_pairing_gains),
                "max": max(v4_pairing_gains),
                "positive_repetitions": sum(
                    value > 0.0 for value in v4_pairing_gains
                ),
            },
            "gain_vs_benefit_only_ms": {
                "min": min(benefit_pairing_gains),
                "median": statistics.median(benefit_pairing_gains),
                "max": max(benefit_pairing_gains),
                "positive_repetitions": sum(
                    value > 0.0 for value in benefit_pairing_gains
                ),
            },
        },
        "pressure_sweep": {
            "single_workflow": single_pressure,
            "pooled_multiworkflow": pooled_pressure,
            "pooled_gain_vs_v4_ms": pooled_pressure_gains,
        },
        "shuffle_control": shuffle,
        "decision": {
            "status": (
                "GO_P4X_IMPLEMENT_ONLINE_EXPECTED_LOSS_V5"
                if passed
                else "HOLD_P4X_ONLINE_VALUE_SELECTOR"
            ),
            "passed": passed,
            "checks": checks,
            "gpu_action_allowed": False,
            "next_step": (
                "Implement a v5 expected-loss selector and run an observe-only "
                "physical six-lease conformance canary."
                if passed
                else "Revise the online signal before any physical action run."
            ),
        },
    }


def preflight(output_root: Path) -> dict[str, Any]:
    hashes = {
        str(path): _sha256(path) if path.is_file() else None
        for path in FROZEN_SHA256
    }
    checks = {
        "run_dir_absent": not (output_root / RUN_ID).exists(),
        "frozen_inputs_present": all(path.is_file() for path in FROZEN_SHA256),
        "frozen_hashes_exact": all(
            hashes[str(path)] == expected
            for path, expected in FROZEN_SHA256.items()
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "run_id": RUN_ID,
        "input_sha256": hashes,
        "claim_boundary": list(CLAIM_BOUNDARY),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def execute(output_root: Path, command: str) -> tuple[Path, dict[str, Any]]:
    run_dir = output_root / RUN_ID
    run_dir.mkdir(parents=True)
    started = datetime.now(UTC)
    result = analyze()
    result["started_at"] = started.isoformat()
    result["finished_at"] = datetime.now(UTC).isoformat()
    resolved = {
        "schema_version": "ml_ttl_p4x_online_value_selector_config_v1",
        "run_id": RUN_ID,
        "horizon_ms": HORIZON_MS,
        "single_capacities": list(SINGLE_CAPACITIES),
        "pooled_capacities": list(POOLED_CAPACITIES),
        "primary_pooled_capacity": PRIMARY_POOLED_CAPACITY,
        "pairing_seed_start": PAIRING_SEED_START,
        "pairing_repetitions": PAIRING_REPETITIONS,
        "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
        "shuffle_repetitions": SHUFFLE_REPETITIONS,
        "shuffle_seed": SHUFFLE_SEED,
        "frozen_sha256": {str(path): value for path, value in FROZEN_SHA256.items()},
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "claim_boundary": list(CLAIM_BOUNDARY),
    }
    _write_json(run_dir / "config/resolved.json", resolved)
    _write_json(run_dir / "summary/result.json", result)
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "logs/command.txt").write_text(command + "\n", encoding="utf-8")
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
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "results/e1u",
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    check = preflight(args.output_root)
    print(json.dumps(check, indent=2, sort_keys=True))
    if not check["passed"]:
        raise SystemExit(2)
    if not args.execute:
        print("status=PREFLIGHT_ONLY")
        return
    command = " ".join(shlex.quote(value) for value in (sys.executable, *sys.argv))
    run_dir, result = execute(args.output_root, command)
    print(f"run_dir={run_dir}")
    print(f"status={result['decision']['status']}")


if __name__ == "__main__":
    main()
