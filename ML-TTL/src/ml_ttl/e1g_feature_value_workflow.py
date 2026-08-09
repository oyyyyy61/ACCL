"""Controlled multi-agent workflow pilot for feature-to-value TTL decisions."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1g_feature_value_workflow_config_v1"
RESULT_SCHEMA = "ml_ttl_e1g_feature_value_workflow_result_v1"
EVENT_SCHEMA = "ml_ttl_e1g_workflow_event_v1"
WORKFLOW_TYPES = ("join", "screen", "race")
QUERY_CLASSES = ("common", "sparse", "absent")
TIMING_FEATURES = (
    "workflow_type",
    "team_profile",
    "query_class",
    "scope_profile",
    "scope_files",
)


@dataclass(frozen=True)
class WorkflowEvent:
    event_id: str
    workflow_id: str
    workflow_index: int
    agent_index: int
    workflow_type: str
    team_profile: str
    context_profile: str
    query_class: str
    scope_profile: str
    scope_files: int
    prefix_tokens: int
    benefit_ms: float
    team_prefix_blocks: int
    pressure_ratio: float
    holding_cost_rate: float
    outcome: str
    duration_ms: float | None
    terminal_reason: str | None
    decision_ns: int
    tool_start_ns: int
    tool_finish_ns: int
    next_arrival_ns: int | None
    tool_wall_ms: float
    match_count: int
    output_sha256: str

    def features(self) -> dict[str, str | int | float]:
        return {
            "workflow_type": self.workflow_type,
            "team_profile": self.team_profile,
            "context_profile": self.context_profile,
            "agent_index": self.agent_index,
            "query_class": self.query_class,
            "scope_profile": self.scope_profile,
            "scope_files": self.scope_files,
            "prefix_tokens": self.prefix_tokens,
            "team_prefix_blocks": self.team_prefix_blocks,
            "pressure_ratio": self.pressure_ratio,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": EVENT_SCHEMA, **asdict(self)}


class ConditionalCIF:
    """Hierarchical empirical cumulative-incidence model with shrinkage."""

    def __init__(
        self,
        events: Iterable[WorkflowEvent],
        horizons_ms: tuple[float, ...],
        features: tuple[str, ...],
        prior_strength: float,
    ) -> None:
        self.horizons_ms = horizons_ms
        self.features = features
        self.prior_strength = float(prior_strength)
        rows = tuple(events)
        if not rows:
            raise ValueError("conditional CIF requires training events")
        self.levels: list[dict[tuple[Any, ...], tuple[int, tuple[int, ...]]]] = []
        root_successes = tuple(
            sum(_arrived_by(event, horizon) for event in rows)
            for horizon in horizons_ms
        )
        self.root = (len(rows), root_successes)
        for depth in range(1, len(features) + 1):
            grouped: dict[tuple[Any, ...], list[WorkflowEvent]] = defaultdict(list)
            for event in rows:
                values = event.features()
                grouped[tuple(values[name] for name in features[:depth])].append(event)
            self.levels.append(
                {
                    key: (
                        len(group),
                        tuple(
                            sum(_arrived_by(event, horizon) for event in group)
                            for horizon in horizons_ms
                        ),
                    )
                    for key, group in grouped.items()
                }
            )

    def probability(self, event: WorkflowEvent, horizon_ms: float) -> float:
        index = self.horizons_ms.index(float(horizon_ms))
        count, successes = self.root
        probability = successes[index] / count
        values = event.features()
        for depth, level in enumerate(self.levels, start=1):
            key = tuple(values[name] for name in self.features[:depth])
            cell = level.get(key)
            if cell is None:
                break
            cell_count, cell_successes = cell
            probability = (
                cell_successes[index] + self.prior_strength * probability
            ) / (cell_count + self.prior_strength)
        return probability


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1g config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "corpus",
        "collection",
        "benefit_curve_ms",
        "cross_fitting",
        "model",
        "utility",
        "statistics",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1g config keys: {missing}")
    if config["mode"] != "development_pilot":
        raise ValueError("E1g remains a development pilot")
    run_id = str(config["run_id"])
    if not run_id or not all(
        character.isalnum() or character in "_-" for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    collection = config["collection"]
    if tuple(collection["workflow_types"]) != WORKFLOW_TYPES:
        raise ValueError("workflow types must be join, screen, and race")
    if int(collection["agents_per_workflow"]) != 3:
        raise ValueError("E1g requires three agents per workflow")
    if int(collection["replicates_per_cell"]) < 5:
        raise ValueError("at least five replicates per factorial cell are required")
    team_profiles = collection["team_profiles"]
    context_profiles = collection["context_profiles"]
    if set(team_profiles) != {"light", "balanced", "heavy"}:
        raise ValueError("invalid team profile set")
    if set(context_profiles) != {"short", "mixed", "long"}:
        raise ValueError("invalid context profile set")
    if any(len(values) != 3 for values in (*team_profiles.values(), *context_profiles.values())):
        raise ValueError("each team and context profile must contain three agents")
    benefit_curve = {int(key): float(value) for key, value in config["benefit_curve_ms"].items()}
    if any(int(tokens) not in benefit_curve for values in context_profiles.values() for tokens in values):
        raise ValueError("context profile lacks an E1d benefit anchor")
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    if not horizons or horizons != tuple(sorted(set(horizons))) or horizons[0] <= 0:
        raise ValueError("model horizons must be positive, sorted, and unique")
    folds = int(config["cross_fitting"]["folds"])
    if folds != int(collection["replicates_per_cell"]):
        raise ValueError("factorial replicates must equal cross-fitting folds")
    candidates = config["model"]["candidate_feature_sets"]
    if not candidates or tuple(candidates[0]) != ("workflow_type",):
        raise ValueError("first candidate must match the hierarchical baseline")
    if int(config["statistics"]["shuffle_repetitions"]) < 19:
        raise ValueError("at least 19 shuffle repetitions are required")
    return config


def _workflow_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    collection = config["collection"]
    plan = []
    for workflow_type in collection["workflow_types"]:
        for team_profile, scopes in collection["team_profiles"].items():
            for context_profile, prefixes in collection["context_profiles"].items():
                for replicate in range(int(collection["replicates_per_cell"])):
                    rotation = replicate % len(QUERY_CLASSES)
                    plan.append(
                        {
                            "workflow_type": workflow_type,
                            "team_profile": team_profile,
                            "context_profile": context_profile,
                            "replicate": replicate,
                            "scopes": tuple(scopes),
                            "prefixes": tuple(int(value) for value in prefixes),
                            "queries": tuple(
                                QUERY_CLASSES[(agent + rotation) % len(QUERY_CLASSES)]
                                for agent in range(3)
                            ),
                        }
                    )
    rng = random.Random(int(collection["order_seed"]))
    rng.shuffle(plan)
    return plan


def _query_pattern(query_class: str, config: dict[str, Any]) -> str:
    return str(config["collection"]["query_patterns"][query_class])


def _run_search(
    executable: str,
    target: Path,
    pattern: str,
    threads: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    command = [
        executable,
        "--threads",
        str(threads),
        "-F",
        "--count-matches",
        "--with-filename",
        pattern,
        str(target),
    ]
    environment = dict(os.environ)
    environment["LC_ALL"] = "C"
    environment.pop("RIPGREP_CONFIG_PATH", None)
    started = time.monotonic_ns()
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout_seconds,
        env=environment,
    )
    finished = time.monotonic_ns()
    if completed.returncode not in {0, 1}:
        raise RuntimeError(
            f"rg failed for {target}: {completed.stderr.decode('utf-8', 'replace')[-500:]}"
        )
    match_count = 0
    for line in completed.stdout.splitlines():
        try:
            match_count += int(line.rsplit(b":", 1)[1])
        except (IndexError, ValueError) as error:
            raise RuntimeError("unexpected rg count output") from error
    ready = time.monotonic_ns()
    return {
        "tool_start_ns": started,
        "tool_finish_ns": finished,
        "ready_ns": ready,
        "tool_wall_ms": (finished - started) / 1_000_000.0,
        "match_count": match_count,
        "output_sha256": hashlib.sha256(completed.stdout).hexdigest(),
    }


def collect_events(
    config: dict[str, Any], progress: Any | None = None
) -> tuple[WorkflowEvent, ...]:
    collection = config["collection"]
    corpus_root = _resolve_path(config["corpus"]["root"])
    executable = shutil.which(str(collection["executable"]))
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    for scope in ("small", "medium", "large"):
        _run_search(
            executable,
            corpus_root / scope,
            _query_pattern("common", config),
            int(collection["rg_threads"]),
            float(collection["timeout_seconds"]),
        )
    benefit_curve = {
        int(key): float(value) for key, value in config["benefit_curve_ms"].items()
    }
    capacity_blocks = int(config["utility"]["capacity_blocks"])
    pressure_multiplier = float(config["utility"]["pressure_multiplier"])
    minimum_pressure = float(config["utility"]["minimum_pressure_ratio"])
    lines_per_file = int(config["corpus"]["lines_per_file"])
    profile_files = {
        name: int(value) for name, value in config["corpus"]["profile_files"].items()
    }
    events: list[WorkflowEvent] = []
    plan = _workflow_plan(config)
    for workflow_index, item in enumerate(plan):
        workflow_id = f"e1g-workflow-{workflow_index:04d}"
        decision_ns = time.monotonic_ns()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(
                    _run_search,
                    executable,
                    corpus_root / item["scopes"][agent],
                    _query_pattern(item["queries"][agent], config),
                    int(collection["rg_threads"]),
                    float(collection["timeout_seconds"]),
                )
                for agent in range(3)
            ]
            outputs = [future.result() for future in futures]
        barrier_ns = time.monotonic_ns()
        eligible = [
            index for index, output in enumerate(outputs) if output["match_count"] > 0
        ]
        winner = (
            min(eligible, key=lambda index: outputs[index]["ready_ns"])
            if eligible
            else None
        )
        team_prefix_blocks = sum(item["prefixes"]) // 16
        pressure_ratio = team_prefix_blocks / capacity_blocks
        for agent, output in enumerate(outputs):
            if item["workflow_type"] == "join":
                next_arrival_ns = barrier_ns
                terminal_reason = None
            elif item["workflow_type"] == "screen" and output["match_count"] > 0:
                next_arrival_ns = int(output["ready_ns"])
                terminal_reason = None
            elif item["workflow_type"] == "race" and agent == winner:
                next_arrival_ns = int(output["ready_ns"])
                terminal_reason = None
            else:
                next_arrival_ns = None
                terminal_reason = (
                    "empty_result"
                    if output["match_count"] == 0
                    else "race_loser"
                )
            outcome = "reuse" if next_arrival_ns is not None else "terminal"
            duration_ms = (
                (next_arrival_ns - decision_ns) / 1_000_000.0
                if next_arrival_ns is not None
                else None
            )
            prefix_tokens = int(item["prefixes"][agent])
            holding_cost_rate = (
                pressure_multiplier
                * (prefix_tokens / 1024.0)
                * max(minimum_pressure, pressure_ratio)
            )
            event = WorkflowEvent(
                event_id=f"{workflow_id}:agent-{agent}",
                workflow_id=workflow_id,
                workflow_index=workflow_index,
                agent_index=agent,
                workflow_type=str(item["workflow_type"]),
                team_profile=str(item["team_profile"]),
                context_profile=str(item["context_profile"]),
                query_class=str(item["queries"][agent]),
                scope_profile=str(item["scopes"][agent]),
                scope_files=profile_files[str(item["scopes"][agent])],
                prefix_tokens=prefix_tokens,
                benefit_ms=benefit_curve[prefix_tokens],
                team_prefix_blocks=team_prefix_blocks,
                pressure_ratio=pressure_ratio,
                holding_cost_rate=holding_cost_rate,
                outcome=outcome,
                duration_ms=duration_ms,
                terminal_reason=terminal_reason,
                decision_ns=decision_ns,
                tool_start_ns=int(output["tool_start_ns"]),
                tool_finish_ns=int(output["tool_finish_ns"]),
                next_arrival_ns=next_arrival_ns,
                tool_wall_ms=float(output["tool_wall_ms"]),
                match_count=int(output["match_count"]),
                output_sha256=str(output["output_sha256"]),
            )
            expected_matches = {
                "common": profile_files[event.scope_profile] * lines_per_file,
                "sparse": profile_files[event.scope_profile],
                "absent": 0,
            }[event.query_class]
            if event.match_count != expected_matches:
                raise RuntimeError("search result count differs from corpus contract")
            events.append(event)
        if progress is not None:
            progress(workflow_index + 1, len(plan))
    return tuple(events)


def assign_workflow_folds(
    events: Iterable[WorkflowEvent], folds: int, seed: int
) -> dict[str, int]:
    metadata: dict[str, tuple[str, str, str]] = {}
    for event in events:
        metadata[event.workflow_id] = (
            event.workflow_type,
            event.team_profile,
            event.context_profile,
        )
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for workflow_id, stratum in metadata.items():
        strata[stratum].append(workflow_id)
    assignments = {}
    for stratum, workflow_ids in sorted(strata.items()):
        ordered = sorted(workflow_ids, key=lambda value: _stable_rank(value, seed))
        offset = _stable_rank("|".join(stratum), seed) % folds
        for index, workflow_id in enumerate(ordered):
            assignments[workflow_id] = (index + offset) % folds
    return assignments


def _fit_predictions(
    events: tuple[WorkflowEvent, ...], config: dict[str, Any]
) -> tuple[dict[str, dict[tuple[str, float], float]], list[dict[str, Any]]]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    folds = int(config["cross_fitting"]["folds"])
    assignments = assign_workflow_folds(
        events, folds, int(config["cross_fitting"]["seed"])
    )
    prior = float(config["model"]["prior_strength"])
    candidates = tuple(
        tuple(str(feature) for feature in features)
        for features in config["model"]["candidate_feature_sets"]
    )
    minimum = float(config["model"]["min_validation_brier_reduction_fraction"])
    predictions = {name: {} for name in ("pooled", "hierarchical", "conditional")}
    fold_rows = []
    for outer_fold in range(folds):
        validation_fold = (outer_fold + 1) % folds
        train = tuple(
            event
            for event in events
            if assignments[event.workflow_id] not in {outer_fold, validation_fold}
        )
        validation = tuple(
            event
            for event in events
            if assignments[event.workflow_id] == validation_fold
        )
        test = tuple(
            event
            for event in events
            if assignments[event.workflow_id] == outer_fold
        )
        selection_baseline = ConditionalCIF(
            train, horizons, ("workflow_type",), prior
        )
        baseline_brier = _brier(validation, selection_baseline, horizons)
        scored = []
        for features in candidates:
            candidate = ConditionalCIF(train, horizons, features, prior)
            scored.append((_brier(validation, candidate, horizons), features))
        best_brier, best_features = min(
            scored, key=lambda item: (item[0], len(item[1]), item[1])
        )
        improvement = (
            (baseline_brier - best_brier) / baseline_brier
            if baseline_brier > 0
            else 0.0
        )
        selected_features = (
            best_features if improvement >= minimum else ("workflow_type",)
        )
        development = tuple((*train, *validation))
        models = {
            "pooled": ConditionalCIF(development, horizons, (), prior),
            "hierarchical": ConditionalCIF(
                development, horizons, ("workflow_type",), prior
            ),
            "conditional": ConditionalCIF(
                development, horizons, selected_features, prior
            ),
        }
        for event in test:
            for horizon in horizons:
                key = (event.event_id, horizon)
                for name, model in models.items():
                    predictions[name][key] = model.probability(event, horizon)
        fold_rows.append(
            {
                "outer_fold": outer_fold,
                "validation_fold": validation_fold,
                "train_workflows": len({event.workflow_id for event in train}),
                "validation_workflows": len(
                    {event.workflow_id for event in validation}
                ),
                "test_workflows": len({event.workflow_id for event in test}),
                "baseline_validation_brier": baseline_brier,
                "best_validation_brier": best_brier,
                "validation_brier_reduction_fraction": improvement,
                "selected_features": list(selected_features),
            }
        )
    expected = {(event.event_id, horizon) for event in events for horizon in horizons}
    if any(set(values) != expected for values in predictions.values()):
        raise ValueError("cross-fit prediction coverage is incomplete")
    return predictions, fold_rows


def _prediction_metrics(
    events: tuple[WorkflowEvent, ...],
    predictions: dict[str, dict[tuple[str, float], float]],
    config: dict[str, Any],
) -> dict[str, Any]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    result = {}
    for name, values in predictions.items():
        losses = []
        calibration = []
        for horizon in horizons:
            observed = [_arrived_by(event, horizon) for event in events]
            predicted = [values[(event.event_id, horizon)] for event in events]
            losses.extend(
                (actual - probability) ** 2
                for actual, probability in zip(observed, predicted, strict=True)
            )
            calibration.append(
                abs(statistics.fmean(observed) - statistics.fmean(predicted))
            )
        result[name] = {
            "horizon_averaged_brier": statistics.fmean(losses),
            "mean_absolute_calibration_error": statistics.fmean(calibration),
        }
    pooled = result["pooled"]["horizon_averaged_brier"]
    hierarchical = result["hierarchical"]["horizon_averaged_brier"]
    conditional = result["conditional"]["horizon_averaged_brier"]
    result["conditional"]["reduction_vs_pooled_fraction"] = (
        (pooled - conditional) / pooled
    )
    result["conditional"]["reduction_vs_hierarchical_fraction"] = (
        (hierarchical - conditional) / hierarchical
    )
    return result


def _policy_summary(
    events: tuple[WorkflowEvent, ...],
    predictions: dict[str, dict[tuple[str, float], float]],
    config: dict[str, Any],
) -> dict[str, Any]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    reference_benefit = float(config["utility"]["probability_only_benefit_ms"])
    reference_cost = float(config["utility"]["probability_only_cost_rate"])
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        predictors = {
            "per_tool_ecdf": predictions["pooled"],
            "hierarchical_ecdf": predictions["hierarchical"],
            "conditional_value": predictions["conditional"],
        }
        for policy, probabilities in predictors.items():
            ttl = _select_ttl(
                event,
                horizons,
                probabilities,
                event.benefit_ms,
                event.holding_cost_rate,
            )
            rows[policy].append(_policy_row(event, ttl))
        ttl = _select_ttl(
            event,
            horizons,
            predictions["conditional"],
            reference_benefit,
            reference_cost,
        )
        rows["probability_only"].append(_policy_row(event, ttl))
        oracle_ttl = max(
            (0.0, *horizons),
            key=lambda ttl: (_realized_utility(event, ttl), -ttl),
        )
        rows["oracle"].append(_policy_row(event, oracle_ttl))
    means = {
        policy: statistics.fmean(row["utility_ms"] for row in values)
        for policy, values in rows.items()
    }
    oracle = means["oracle"]
    hierarchy_regret = oracle - means["hierarchical_ecdf"]
    conditional_regret = oracle - means["conditional_value"]
    workflow_gains: dict[str, list[float]] = defaultdict(list)
    hierarchy_lookup = {
        row["event_id"]: row for row in rows["hierarchical_ecdf"]
    }
    for row in rows["conditional_value"]:
        workflow_gains[row["workflow_id"]].append(
            row["utility_ms"] - hierarchy_lookup[row["event_id"]]["utility_ms"]
        )
    cluster_values = [statistics.fmean(values) for values in workflow_gains.values()]
    ci = _bootstrap_mean_ci(
        cluster_values,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]),
    )
    fold_assignments = assign_workflow_folds(
        events,
        int(config["cross_fitting"]["folds"]),
        int(config["cross_fitting"]["seed"]),
    )
    fold_gains = []
    for fold in range(int(config["cross_fitting"]["folds"])):
        selected = [
            value
            for workflow_id, value in zip(workflow_gains, cluster_values, strict=True)
            if fold_assignments[workflow_id] == fold
        ]
        fold_gains.append(statistics.fmean(selected))
    policies = {}
    for policy, values in rows.items():
        policies[policy] = {
            "mean_utility_ms": means[policy],
            "mean_ttl_ms": statistics.fmean(row["ttl_ms"] for row in values),
            "zero_ttl_rate": statistics.fmean(row["ttl_ms"] == 0.0 for row in values),
            "oracle_regret_ms": oracle - means[policy],
        }
    policies["conditional_value"].update(
        {
            "gain_vs_hierarchical_ms": (
                means["conditional_value"] - means["hierarchical_ecdf"]
            ),
            "gain_vs_per_tool_ms": (
                means["conditional_value"] - means["per_tool_ecdf"]
            ),
            "gain_vs_probability_only_ms": (
                means["conditional_value"] - means["probability_only"]
            ),
            "gain_vs_hierarchical_95ci_ms": list(ci),
            "oracle_regret_reduction_vs_hierarchical_fraction": (
                (hierarchy_regret - conditional_regret) / hierarchy_regret
                if hierarchy_regret > 0
                else 0.0
            ),
            "fold_gains_ms": fold_gains,
            "nonnegative_folds": sum(value >= 0.0 for value in fold_gains),
        }
    )
    return {"policies": policies, "rows": rows}


def permute_timing_features(
    events: tuple[WorkflowEvent, ...], seed: int
) -> tuple[WorkflowEvent, ...]:
    rng = random.Random(seed)
    workflows: dict[str, list[WorkflowEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    ordered_ids = sorted(workflows)
    sources = list(ordered_ids)
    rng.shuffle(sources)
    replacements = {}
    for target_id, source_id in zip(ordered_ids, sources, strict=True):
        targets = sorted(workflows[target_id], key=lambda event: event.agent_index)
        source_rows = sorted(workflows[source_id], key=lambda event: event.agent_index)
        for target, source in zip(targets, source_rows, strict=True):
            replacements[target.event_id] = replace(
                target,
                workflow_type=source.workflow_type,
                team_profile=source.team_profile,
                query_class=source.query_class,
                scope_profile=source.scope_profile,
                scope_files=source.scope_files,
            )
    return tuple(replacements[event.event_id] for event in events)


def _shuffle_control(
    events: tuple[WorkflowEvent, ...], observed_gain: float, config: dict[str, Any]
) -> dict[str, Any]:
    values = []
    repetitions = int(config["statistics"]["shuffle_repetitions"])
    seed = int(config["statistics"]["shuffle_seed"])
    for index in range(repetitions):
        permuted = permute_timing_features(events, seed + index)
        predictions, _ = _fit_predictions(permuted, config)
        policies = _policy_summary(permuted, predictions, config)["policies"]
        values.append(
            float(policies["conditional_value"]["gain_vs_hierarchical_ms"])
        )
    ordered = sorted(values)
    return {
        "repetitions": repetitions,
        "scheme": "workflow_trajectory_timing_feature_shuffle",
        "q95_gain_ms": _percentile(ordered, 0.95),
        "mean_gain_ms": statistics.fmean(values),
        "upper_tail_p_value": (
            1 + sum(value >= observed_gain for value in values)
        )
        / (repetitions + 1),
    }


def analyze_events(
    events: tuple[WorkflowEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    integrity = _integrity(events, config)
    predictions, folds = _fit_predictions(events, config)
    prediction = _prediction_metrics(events, predictions, config)
    policy_bundle = _policy_summary(events, predictions, config)
    policies = policy_bundle["policies"]
    observed_gain = float(
        policies["conditional_value"]["gain_vs_hierarchical_ms"]
    )
    shuffle = _shuffle_control(events, observed_gain, config)
    duration = _duration_summary(events)
    gates = config["gates"]
    terminal_rate = statistics.fmean(event.outcome == "terminal" for event in events)
    conditional = policies["conditional_value"]
    checks = {
        "integrity": bool(integrity["passed"]),
        "duration_separation": (
            duration["large_small_tool_wall_ratio"]
            >= float(gates["large_small_tool_wall_ratio_ge"])
        ),
        "terminal_rate": (
            float(gates["terminal_rate_ge"])
            <= terminal_rate
            <= float(gates["terminal_rate_le"])
        ),
        "brier_vs_pooled": (
            prediction["conditional"]["reduction_vs_pooled_fraction"]
            >= float(gates["brier_reduction_vs_pooled_ge"])
        ),
        "brier_vs_hierarchical": (
            prediction["conditional"]["reduction_vs_hierarchical_fraction"]
            >= float(gates["brier_reduction_vs_hierarchical_ge"])
        ),
        "utility_gain": (
            conditional["gain_vs_hierarchical_ms"]
            >= float(gates["utility_gain_vs_hierarchical_ms_ge"])
        ),
        "utility_ci": (
            conditional["gain_vs_hierarchical_95ci_ms"][0]
            > float(gates["utility_gain_ci_lower_gt_ms"])
        ),
        "regret_reduction": (
            conditional["oracle_regret_reduction_vs_hierarchical_fraction"]
            >= float(gates["oracle_regret_reduction_fraction_ge"])
        ),
        "fold_stability": (
            conditional["nonnegative_folds"]
            >= int(gates["nonnegative_folds_ge"])
        ),
        "shuffle_q95": observed_gain > float(shuffle["q95_gain_ms"]),
        "shuffle_p": (
            float(shuffle["upper_tail_p_value"])
            <= float(gates["shuffle_upper_tail_p_le"])
        ),
    }
    return {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": config["mode"],
        "scientific_decision": False,
        "dataset": {
            "events": len(events),
            "workflows": len({event.workflow_id for event in events}),
            "outcomes": {
                outcome: sum(event.outcome == outcome for event in events)
                for outcome in ("reuse", "terminal")
            },
            "terminal_rate": terminal_rate,
        },
        "duration": duration,
        "integrity": integrity,
        "cross_fitting": {"folds": folds},
        "prediction": prediction,
        "utility": policies,
        "shuffle_control": shuffle,
        "decision": {
            "status": "ADVANCE_TO_WORKFLOW_HOLDOUT" if all(checks.values()) else "HOLD_AND_DIAGNOSE",
            "passed": all(checks.values()),
            "checks": checks,
            "scope": "development_feature_to_value_pilot",
        },
        "claim_boundary": config["claim_boundary"],
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    corpus_root = _resolve_path(config["corpus"]["root"])
    manifest_path = _resolve_path(config["corpus"]["manifest_path"])
    run_dir = project_root / "results" / "e1g" / str(config["run_id"])
    expected_workflows = (
        len(config["collection"]["workflow_types"])
        * len(config["collection"]["team_profiles"])
        * len(config["collection"]["context_profiles"])
        * int(config["collection"]["replicates_per_cell"])
    )
    checks = {
        "corpus_root_exists": corpus_root.is_dir(),
        "corpus_manifest_exists": manifest_path.is_file(),
        "corpus_manifest_hash": (
            manifest_path.is_file()
            and _sha256(manifest_path) == config["corpus"]["manifest_sha256"]
        ),
        "profile_directories_exist": all(
            (corpus_root / profile).is_dir()
            for profile in config["corpus"]["profile_files"]
        ),
        "rg_available": shutil.which(str(config["collection"]["executable"])) is not None,
        "run_dir_absent": not run_dir.exists(),
        "factorial_workflows": expected_workflows == 135,
        "expected_events": expected_workflows * 3 == 405,
        "no_gpu_or_docker_dependency": True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "expected_workflows": expected_workflows,
        "expected_events": expected_workflows * 3,
        "python_executable": os.path.realpath(os.sys.executable),
    }


def execute(
    config_path: Path,
    output_root: Path,
    command: str,
    *,
    source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    started = datetime.now(UTC)
    log_path = run_dir / "logs" / "progress.jsonl"

    def progress(index: int, total: int) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"completed": index, "total": total}) + "\n")
        if index % 15 == 0 or index == total:
            print(f"[{index}/{total}] workflows completed", flush=True)

    events = collect_events(config, progress)
    result = analyze_events(events, config)
    finished = datetime.now(UTC)
    result["started_at"] = started.isoformat()
    result["finished_at"] = finished.isoformat()
    result["elapsed_s"] = round((finished - started).total_seconds(), 6)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "events.jsonl").open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", result["decision"])
    _write_json(
        run_dir / "env" / "environment.json",
        {
            "python_version": platform.python_version(),
            "python_executable": os.path.realpath(os.sys.executable),
            "platform": platform.platform(),
            "rg": shutil.which(str(config["collection"]["executable"])),
            "gpu_used": False,
            "docker_used": False,
        },
    )
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    inputs = tuple(
        dict.fromkeys(
            (
                config_path,
                *source_paths,
                _resolve_path(config["corpus"]["manifest_path"]),
            )
        )
    )
    _write_json(
        run_dir / "hashes" / "source_manifest.json",
        {str(path): _sha256(path) for path in inputs},
    )
    manifest = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def _arrived_by(event: WorkflowEvent, horizon_ms: float) -> int:
    return int(
        event.outcome == "reuse"
        and event.duration_ms is not None
        and event.duration_ms <= horizon_ms
    )


def _brier(
    events: Iterable[WorkflowEvent], model: ConditionalCIF, horizons: tuple[float, ...]
) -> float:
    return statistics.fmean(
        (_arrived_by(event, horizon) - model.probability(event, horizon)) ** 2
        for event in events
        for horizon in horizons
    )


def _select_ttl(
    event: WorkflowEvent,
    horizons: tuple[float, ...],
    probabilities: dict[tuple[str, float], float],
    benefit_ms: float,
    cost_rate: float,
) -> float:
    best_ttl = 0.0
    best_value = 0.0
    for ttl in horizons:
        expected = probabilities[(event.event_id, ttl)] * benefit_ms - cost_rate * ttl
        if expected > best_value + 1e-12:
            best_ttl = ttl
            best_value = expected
    return best_ttl


def _realized_utility(event: WorkflowEvent, ttl_ms: float) -> float:
    hit = _arrived_by(event, ttl_ms) if ttl_ms > 0 else 0
    return event.benefit_ms * hit - event.holding_cost_rate * ttl_ms


def _policy_row(event: WorkflowEvent, ttl_ms: float) -> dict[str, Any]:
    return {
        "event_id": event.event_id,
        "workflow_id": event.workflow_id,
        "ttl_ms": ttl_ms,
        "utility_ms": _realized_utility(event, ttl_ms),
    }


def _integrity(
    events: tuple[WorkflowEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    workflows: dict[str, list[WorkflowEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    expected_workflows = len(_workflow_plan(config))
    outcomes = {name: sum(event.outcome == name for event in events) for name in ("reuse", "terminal")}
    checks = {
        "event_count": len(events) == expected_workflows * 3,
        "workflow_count": len(workflows) == expected_workflows,
        "three_agents_per_workflow": all(len(rows) == 3 for rows in workflows.values()),
        "unique_event_ids": len({event.event_id for event in events}) == len(events),
        "expected_outcomes": outcomes == {"reuse": 270, "terminal": 135},
        "reuse_timestamps": all(
            event.duration_ms is not None and event.next_arrival_ns is not None
            for event in events
            if event.outcome == "reuse"
        ),
        "terminal_has_no_arrival": all(
            event.duration_ms is None and event.next_arrival_ns is None
            for event in events
            if event.outcome == "terminal"
        ),
        "positive_tool_wall": all(event.tool_wall_ms > 0 for event in events),
        "decision_precedes_tool": all(event.decision_ns <= event.tool_start_ns for event in events),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _duration_summary(events: tuple[WorkflowEvent, ...]) -> dict[str, Any]:
    profiles = {}
    for profile in ("small", "medium", "large"):
        values = sorted(
            event.tool_wall_ms for event in events if event.scope_profile == profile
        )
        profiles[profile] = {
            "events": len(values),
            "median_tool_wall_ms": statistics.median(values),
            "p90_tool_wall_ms": _percentile(values, 0.9),
        }
    reuse = sorted(
        float(event.duration_ms)
        for event in events
        if event.duration_ms is not None
    )
    return {
        "profiles": profiles,
        "large_small_tool_wall_ratio": (
            profiles["large"]["median_tool_wall_ms"]
            / profiles["small"]["median_tool_wall_ms"]
        ),
        "reuse_gap_ms": {
            "median": statistics.median(reuse),
            "p90": _percentile(reuse, 0.9),
            "max": reuse[-1],
        },
    }


def _bootstrap_mean_ci(
    values: list[float], repetitions: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = [
        statistics.fmean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(repetitions)
    ]
    samples.sort()
    return _percentile(samples, 0.025), _percentile(samples, 0.975)


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    if len(values) == 1:
        return values[0]
    position = probability * (len(values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _stable_rank(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
