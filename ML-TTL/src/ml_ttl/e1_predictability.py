"""Offline predictability gate for E1 SWE-Bench reuse intervals."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from ml_ttl.e1_trace import (
    MEASURED_DURATION_ORIGIN,
    TraceEvent,
    extract_continuum_replay_events,
    extract_scheduler_bundle_events,
    load_canonical_events,
    summarize_events,
    write_canonical_events,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class FeatureSplit:
    """One numeric threshold or categorical one-versus-rest split."""

    feature: str
    kind: str
    value: float | str | bool

    def branch(self, event: TraceEvent) -> bool:
        """Return the branch selected by an event's decision-time feature."""
        feature_value = event.features.get(self.feature)
        if feature_value is None:
            return False
        if self.kind == "numeric":
            return float(feature_value) > float(self.value)
        return feature_value == self.value

    @property
    def split_id(self) -> str:
        """Return a deterministic human-readable identifier."""
        operator = ">" if self.kind == "numeric" else "=="
        return f"{self.feature}{operator}{self.value}"


@dataclass(frozen=True)
class SplitEvents:
    """Leakage-safe train, validation, and test partitions."""

    train: tuple[TraceEvent, ...]
    validation: tuple[TraceEvent, ...]
    test: tuple[TraceEvent, ...]
    train_groups: tuple[str, ...]
    validation_groups: tuple[str, ...]
    test_groups: tuple[str, ...]


class PaperEcdf:
    """Continuum per-tool ECDF with paper cold-start fallbacks."""

    def __init__(
        self,
        events: Iterable[TraceEvent],
        history_threshold: int,
        default_mean_ms: float,
    ) -> None:
        durations = _observed_durations(events)
        if not durations:
            raise ValueError("paper ECDF requires observed reuse intervals")
        self.history_threshold = history_threshold
        self.default_mean_ms = default_mean_ms
        self.global_history = tuple(sorted(duration for _, duration in durations))
        by_tool: dict[str, list[float]] = {}
        for event, duration in durations:
            by_tool.setdefault(event.tool_name, []).append(duration)
        self.tool_histories = {
            tool: tuple(sorted(values)) for tool, values in by_tool.items()
        }

    def probability(self, event: TraceEvent, horizon_ms: float) -> float:
        """Predict reuse within one horizon using Continuum's fallback order."""
        history = self.tool_histories.get(event.tool_name, ())
        if len(history) > self.history_threshold:
            return _ecdf(history, horizon_ms)
        if len(self.global_history) > self.history_threshold:
            return _ecdf(self.global_history, horizon_ms)
        return 1.0 - math.exp(-max(0.0, horizon_ms) / self.default_mean_ms)

    def source(self, event: TraceEvent) -> str:
        """Return which paper history tier serves an event."""
        if len(self.tool_histories.get(event.tool_name, ())) > self.history_threshold:
            return "per_tool"
        if len(self.global_history) > self.history_threshold:
            return "global"
        return "fixed_exponential"


class ConditionalSurvivalTree:
    """Depth-one hierarchical empirical survival model."""

    def __init__(
        self,
        baseline: PaperEcdf,
        split: FeatureSplit | None,
        events: Iterable[TraceEvent],
        branch_prior_strength: float,
        tool_prior_strength: float,
    ) -> None:
        self.baseline = baseline
        self.split = split
        self.branch_prior_strength = branch_prior_strength
        self.tool_prior_strength = tool_prior_strength
        branch_histories: dict[bool, list[float]] = {False: [], True: []}
        tool_branch_histories: dict[tuple[str, bool], list[float]] = {}
        if split is not None:
            for event, duration in _observed_durations(events):
                branch = split.branch(event)
                branch_histories[branch].append(duration)
                tool_branch_histories.setdefault(
                    (event.tool_name, branch), []
                ).append(duration)
        self.branch_histories = {
            branch: tuple(sorted(values))
            for branch, values in branch_histories.items()
        }
        self.tool_branch_histories = {
            key: tuple(sorted(values))
            for key, values in tool_branch_histories.items()
        }

    def probability(self, event: TraceEvent, horizon_ms: float) -> float:
        """Predict a conditional CDF with two levels of empirical shrinkage."""
        baseline_probability = self.baseline.probability(event, horizon_ms)
        if self.split is None:
            return baseline_probability
        branch = self.split.branch(event)
        branch_history = self.branch_histories[branch]
        branch_successes = bisect.bisect_right(branch_history, horizon_ms)
        branch_probability = (
            branch_successes
            + self.branch_prior_strength * baseline_probability
        ) / (len(branch_history) + self.branch_prior_strength)
        tool_history = self.tool_branch_histories.get(
            (event.tool_name, branch), ()
        )
        tool_successes = bisect.bisect_right(tool_history, horizon_ms)
        return (
            tool_successes + self.tool_prior_strength * branch_probability
        ) / (len(tool_history) + self.tool_prior_strength)


def load_predictability_config(path: Path) -> dict[str, Any]:
    """Load and validate an E1 predictability configuration."""
    config = json.loads(path.read_text(encoding="utf-8"))
    schemas = {
        "ml_ttl_e1_predictability_config_v1",
        "ml_ttl_e1_predictability_config_v2",
    }
    if config.get("schema_version") not in schemas:
        raise ValueError("unsupported E1 predictability config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "data",
        "split",
        "methods",
        "metrics",
        "statistics",
        "readiness",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1 config keys: {missing}")
    run_id = str(config["run_id"])
    if not run_id or not all(
        character.isalnum() or character in "_-" for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    horizons = [float(value) for value in config["metrics"]["horizons_ms"]]
    if not horizons or any(value <= 0.0 for value in horizons):
        raise ValueError("metrics.horizons_ms must contain positive values")
    if horizons != sorted(set(horizons)):
        raise ValueError("metrics.horizons_ms must be sorted and unique")
    _permutation_settings(config["statistics"])
    return config


def load_configured_events(
    config: dict[str, Any],
) -> tuple[tuple[TraceEvent, ...], dict[str, Any]]:
    """Load one configured SWE-Bench event source."""
    data = config["data"]
    adapter = str(data["adapter"])
    source_id = str(data["source_id"])
    if adapter == "continuum_replay":
        paths = tuple(_resolve_path(value) for value in data["result_paths"])
        events, extraction = extract_continuum_replay_events(
            paths,
            _resolve_path(data["metadata_path"]),
            source_id,
        )
        return events, asdict(extraction)
    if adapter == "scheduler_bundle":
        events, extraction = extract_scheduler_bundle_events(
            _resolve_path(data["scheduler_path"]),
            _resolve_path(data["trajectory_root"]),
            _resolve_path(data["metadata_path"]),
            source_id,
        )
        return events, asdict(extraction)
    if adapter == "canonical_jsonl":
        events = load_canonical_events(_resolve_path(data["events_path"]))
        return events, {
            "source_id": source_id,
            "events": len(events),
            "adapter": adapter,
        }
    raise ValueError(f"unsupported E1 data adapter: {adapter}")


def grouped_chronological_split(
    events: Iterable[TraceEvent],
    group_field: str,
    ratios: tuple[float, float, float],
    stratify_by: str | None = None,
) -> SplitEvents:
    """Split complete groups in source chronology with no group overlap."""
    rows = tuple(events)
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to one")
    if group_field not in {"program_id", "repo"}:
        raise ValueError("group_field must be program_id or repo")
    if stratify_by not in {None, "repo"}:
        raise ValueError("stratify_by must be null or repo")
    if stratify_by == "repo" and group_field != "program_id":
        raise ValueError("repo stratification requires program_id groups")
    groups: dict[str, list[TraceEvent]] = {}
    for event in rows:
        group = str(getattr(event, group_field))
        groups.setdefault(group, []).append(event)
    if len(groups) < 3:
        raise ValueError("at least three split groups are required")
    ordered_groups = sorted(
        groups,
        key=lambda group: (
            min(event.source_order for event in groups[group]),
            group,
        ),
    )
    if stratify_by is None:
        train_groups, validation_groups, test_groups = _partition_groups(
            ordered_groups, ratios
        )
    else:
        assignments: dict[str, str] = {}
        repo_groups: dict[str, list[str]] = {}
        for group in ordered_groups:
            repo = groups[group][0].repo
            repo_groups.setdefault(repo, []).append(group)
        for repo in sorted(repo_groups):
            train, validation, test = _partition_groups(
                repo_groups[repo], ratios, allow_small=True
            )
            assignments.update({group: "train" for group in train})
            assignments.update({group: "validation" for group in validation})
            assignments.update({group: "test" for group in test})
        train_groups = tuple(
            group for group in ordered_groups if assignments[group] == "train"
        )
        validation_groups = tuple(
            group
            for group in ordered_groups
            if assignments[group] == "validation"
        )
        test_groups = tuple(
            group for group in ordered_groups if assignments[group] == "test"
        )

    def collect(selected: tuple[str, ...]) -> tuple[TraceEvent, ...]:
        return tuple(
            sorted(
                (
                    event
                    for group in selected
                    for event in groups[group]
                ),
                key=lambda event: (
                    event.source_order,
                    event.program_id,
                    event.turn_index,
                ),
            )
        )

    split = SplitEvents(
        train=collect(train_groups),
        validation=collect(validation_groups),
        test=collect(test_groups),
        train_groups=train_groups,
        validation_groups=validation_groups,
        test_groups=test_groups,
    )
    _validate_split(split)
    return split


def run_predictability(
    events: tuple[TraceEvent, ...],
    config: dict[str, Any],
    extraction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run E1 with calibrated selection and an independent permutation test."""
    split_config = config["split"]
    split = grouped_chronological_split(
        events,
        str(split_config["group_field"]),
        tuple(float(value) for value in split_config["ratios"]),
        (
            None
            if split_config.get("stratify_by") is None
            else str(split_config["stratify_by"])
        ),
    )
    method_config = config["methods"]
    baseline_config = method_config["baseline"]
    conditional_config = method_config["conditional"]
    horizons = tuple(float(value) for value in config["metrics"]["horizons_ms"])
    selection_baseline = PaperEcdf(
        split.train,
        int(baseline_config["history_threshold"]),
        float(baseline_config["default_mean_ms"]),
    )
    permutation_settings = _permutation_settings(config["statistics"])
    calibration = calibrate_selection_threshold(
        split,
        selection_baseline,
        horizons,
        conditional_config,
        permutation_settings,
    )
    conditional, selection = fit_conditional_tree(
        split.train,
        split.validation,
        selection_baseline,
        horizons,
        conditional_config,
        float(calibration["effective_selection_threshold_fraction"]),
    )
    test_baseline, test_model = refit_selected_model(
        split,
        conditional.split,
        baseline_config,
        conditional_config,
    )
    test_metrics = evaluate_models(
        split.test,
        test_baseline.probability,
        test_model.probability,
        horizons,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]),
        str(config["statistics"]["bootstrap_scheme"]),
    )
    permutation_control = evaluate_permutation_null(
        split,
        selection_baseline,
        horizons,
        conditional_config,
        baseline_config,
        permutation_settings,
        float(calibration["effective_selection_threshold_fraction"]),
        float(test_metrics["habs_reduction_fraction"]),
    )
    permutation_control["calibration"] = calibration
    ceiling = candidate_class_headroom(
        split,
        test_baseline,
        horizons,
        conditional_config,
    )
    data_summary = summarize_events(events)
    integrity = evaluate_integrity(events, split, extraction, config)
    readiness = evaluate_readiness(
        data_summary,
        config["readiness"],
        split,
        extraction,
    )
    gates = evaluate_gates(
        config,
        readiness,
        integrity,
        test_metrics,
        permutation_control,
        ceiling,
    )
    history_sources = {
        source: sum(test_baseline.source(event) == source for event in split.test)
        for source in ("per_tool", "global", "fixed_exponential")
    }
    return {
        "schema_version": "ml_ttl_e1_predictability_result_v2",
        "experiment_id": config["experiment_id"],
        "mode": config["mode"],
        "estimand": "reuse_gap_distribution_conditional_on_observed_reuse",
        "dataset": data_summary,
        "split": {
            "group_field": split_config["group_field"],
            "stratify_by": split_config.get("stratify_by"),
            "train_events": len(split.train),
            "validation_events": len(split.validation),
            "test_events": len(split.test),
            "train_groups": list(split.train_groups),
            "validation_groups": list(split.validation_groups),
            "test_groups": list(split.test_groups),
            "group_overlap": False,
            "repo_overlap": _repo_overlap(split),
        },
        "paper_baseline": {
            "history_threshold": test_baseline.history_threshold,
            "fit_observed_reuse_events": len(
                _evaluation_events((*split.train, *split.validation))
            ),
            "test_history_sources": history_sources,
        },
        "model_selection": selection,
        "test_metrics": test_metrics,
        "permutation_control": permutation_control,
        "candidate_class_headroom": ceiling,
        "integrity": integrity,
        "readiness": readiness,
        "gates": gates,
        "claim_boundary": config["claim_boundary"],
    }


def fit_conditional_tree(
    train: tuple[TraceEvent, ...],
    validation: tuple[TraceEvent, ...],
    baseline: PaperEcdf,
    horizons: tuple[float, ...],
    config: dict[str, Any],
    selection_threshold: float | None = None,
) -> tuple[ConditionalSurvivalTree, dict[str, Any]]:
    """Select a feature split using a fixed validation HABS threshold."""
    train_reuse = _evaluation_events(train)
    validation_reuse = _evaluation_events(validation)
    root = ConditionalSurvivalTree(
        baseline,
        None,
        train_reuse,
        float(config["branch_prior_strength"]),
        float(config["tool_prior_strength"]),
    )
    baseline_habs = _brier_score(
        validation_reuse, baseline.probability, horizons
    )
    candidates = build_feature_splits(
        train_reuse,
        tuple(str(name) for name in config["features"]),
        int(config["max_numeric_thresholds"]),
        int(config["max_categories"]),
    )
    best_model = root
    best_habs = baseline_habs
    best_split: FeatureSplit | None = None
    eligible_candidates = 0
    for candidate in candidates:
        if not _candidate_is_eligible(candidate, train_reuse, config):
            continue
        eligible_candidates += 1
        model = ConditionalSurvivalTree(
            baseline,
            candidate,
            train_reuse,
            float(config["branch_prior_strength"]),
            float(config["tool_prior_strength"]),
        )
        score = _brier_score(validation_reuse, model.probability, horizons)
        if score < best_habs:
            best_model = model
            best_habs = score
            best_split = candidate
    improvement_fraction = (
        (baseline_habs - best_habs) / baseline_habs
        if baseline_habs > 0.0
        else 0.0
    )
    configured_minimum = _configured_selection_minimum(config)
    minimum = (
        configured_minimum
        if selection_threshold is None
        else float(selection_threshold)
    )
    selected = best_split is not None and improvement_fraction > minimum
    candidate_split = best_split
    candidate_habs = best_habs
    candidate_improvement = improvement_fraction
    if not selected:
        best_model = root
        best_habs = baseline_habs
        best_split = None
        improvement_fraction = 0.0
    return best_model, {
        "candidate_count": len(candidates),
        "eligible_candidate_count": eligible_candidates,
        "selected": selected,
        "selected_split": None if best_split is None else best_split.split_id,
        "best_candidate_split": (
            None if candidate_split is None else candidate_split.split_id
        ),
        "baseline_validation_habs": baseline_habs,
        "best_candidate_validation_habs": candidate_habs,
        "best_candidate_validation_habs_reduction_fraction": (
            candidate_improvement
        ),
        "selected_validation_habs": best_habs,
        "validation_habs_reduction_fraction": improvement_fraction,
        "selection_threshold_fraction": minimum,
        "configured_selection_threshold_fraction": configured_minimum,
    }


def build_feature_splits(
    events: tuple[TraceEvent, ...],
    features: tuple[str, ...],
    max_numeric_thresholds: int,
    max_categories: int,
) -> tuple[FeatureSplit, ...]:
    """Generate a bounded deterministic set of depth-one feature splits."""
    candidates: list[FeatureSplit] = []
    for feature in features:
        values = [
            event.features.get(feature)
            for event in events
            if event.features.get(feature) is not None
        ]
        if len(values) < 2:
            continue
        if all(isinstance(value, (int, float)) for value in values):
            unique = sorted({float(value) for value in values})
            for threshold in _quantile_thresholds(
                unique, max_numeric_thresholds
            ):
                candidates.append(FeatureSplit(feature, "numeric", threshold))
            continue
        counts: dict[str | bool, int] = {}
        for value in values:
            key = value if isinstance(value, bool) else str(value)
            counts[key] = counts.get(key, 0) + 1
        ordered = sorted(counts, key=lambda value: (-counts[value], str(value)))
        for category in ordered[:max_categories]:
            candidates.append(FeatureSplit(feature, "categorical", category))
    return tuple(candidates)


def evaluate_models(
    events: tuple[TraceEvent, ...],
    baseline_predictor: Callable[[TraceEvent, float], float],
    model_predictor: Callable[[TraceEvent, float], float],
    horizons: tuple[float, ...],
    bootstrap_resamples: int,
    bootstrap_seed: int,
    bootstrap_scheme: str = "program_cluster_nonparametric",
) -> dict[str, Any]:
    """Evaluate paired HABS, horizon NLL, calibration, and clustered CI."""
    eligible = _evaluation_events(events)
    if not eligible:
        raise ValueError("evaluation split has no observed outcomes")
    baseline_losses: list[float] = []
    model_losses: list[float] = []
    baseline_nll: list[float] = []
    model_nll: list[float] = []
    calibration_rows: list[tuple[float, float, float]] = []
    by_program: dict[str, list[tuple[float, float]]] = {}
    program_repos: dict[str, str] = {}
    for horizon in horizons:
        observed_values: list[float] = []
        baseline_probabilities: list[float] = []
        model_probabilities: list[float] = []
        for event in eligible:
            observed = _observed_by_horizon(event, horizon)
            baseline_probability = _clip_probability(
                baseline_predictor(event, horizon)
            )
            model_probability = _clip_probability(
                model_predictor(event, horizon)
            )
            baseline_loss = (observed - baseline_probability) ** 2
            model_loss = (observed - model_probability) ** 2
            baseline_losses.append(baseline_loss)
            model_losses.append(model_loss)
            baseline_nll.append(_binary_nll(observed, baseline_probability))
            model_nll.append(_binary_nll(observed, model_probability))
            by_program.setdefault(event.program_id, []).append(
                (baseline_loss, model_loss)
            )
            program_repos[event.program_id] = event.repo
            observed_values.append(observed)
            baseline_probabilities.append(baseline_probability)
            model_probabilities.append(model_probability)
        calibration_rows.append(
            (
                statistics.fmean(observed_values),
                statistics.fmean(baseline_probabilities),
                statistics.fmean(model_probabilities),
            )
        )
    baseline_habs = statistics.fmean(baseline_losses)
    model_habs = statistics.fmean(model_losses)
    reduction_fraction = (
        (baseline_habs - model_habs) / baseline_habs
        if baseline_habs > 0.0
        else 0.0
    )
    program_clusters = [
        (
            program_repos[program_id],
            sum(pair[0] for pair in values),
            sum(pair[1] for pair in values),
            len(values),
        )
        for program_id, values in sorted(by_program.items())
    ]
    ci = _bootstrap_reduction_ci(
        program_clusters,
        bootstrap_resamples,
        bootstrap_seed,
        bootstrap_scheme,
    )
    baseline_calibration = statistics.fmean(
        abs(observed - baseline)
        for observed, baseline, _ in calibration_rows
    )
    model_calibration = statistics.fmean(
        abs(observed - model)
        for observed, _, model in calibration_rows
    )
    return {
        "events": len(eligible),
        "program_clusters": len(by_program),
        "repo_clusters": len(set(program_repos.values())),
        "bootstrap_scheme": bootstrap_scheme,
        "horizons_ms": list(horizons),
        "metric_name": "horizon_averaged_brier_score",
        "baseline_habs": baseline_habs,
        "model_habs": model_habs,
        "habs_reduction_fraction": reduction_fraction,
        "habs_reduction_pct": 100.0 * reduction_fraction,
        "habs_reduction_95ci_fraction": list(ci),
        "habs_reduction_95ci_pct": [100.0 * value for value in ci],
        "baseline_horizon_nll": statistics.fmean(baseline_nll),
        "model_horizon_nll": statistics.fmean(model_nll),
        "baseline_calibration_error": baseline_calibration,
        "model_calibration_error": model_calibration,
        "calibration_change": model_calibration - baseline_calibration,
    }


def refit_selected_model(
    split: SplitEvents,
    selected_split: FeatureSplit | None,
    baseline_config: dict[str, Any],
    conditional_config: dict[str, Any],
) -> tuple[PaperEcdf, ConditionalSurvivalTree]:
    """Refit the frozen selected split on train and validation events."""
    development = (*split.train, *split.validation)
    baseline = PaperEcdf(
        development,
        int(baseline_config["history_threshold"]),
        float(baseline_config["default_mean_ms"]),
    )
    model = ConditionalSurvivalTree(
        baseline,
        selected_split,
        development,
        float(conditional_config["branch_prior_strength"]),
        float(conditional_config["tool_prior_strength"]),
    )
    return baseline, model


def calibrate_selection_threshold(
    split: SplitEvents,
    baseline: PaperEcdf,
    horizons: tuple[float, ...],
    conditional_config: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Calibrate the selector against best-of-candidates null improvements."""
    seeds = _permutation_seeds(settings, "calibration")
    runs: list[dict[str, Any]] = []
    validation_permutable_programs: list[int] = []
    for seed in seeds:
        permuted, diagnostics = permute_split_feature_trajectories(split, seed)
        _, selection = fit_conditional_tree(
            permuted.train,
            permuted.validation,
            baseline,
            horizons,
            conditional_config,
            0.0,
        )
        improvement = float(
            selection[
                "best_candidate_validation_habs_reduction_fraction"
            ]
        )
        validation_diagnostics = diagnostics["validation"]
        validation_permutable_programs.append(
            int(validation_diagnostics["permutable_programs"])
        )
        runs.append(
            {
                "seed": seed,
                "assignment_hash": diagnostics["assignment_hash"],
                "best_candidate_split": selection["best_candidate_split"],
                "best_validation_habs_reduction_fraction": improvement,
            }
        )
    improvements = [
        float(run["best_validation_habs_reduction_fraction"])
        for run in runs
    ]
    alpha = float(settings["selection_alpha"])
    null_threshold, order_rank = _upper_order_statistic(improvements, alpha)
    configured = _configured_selection_minimum(conditional_config)
    effective = max(configured, null_threshold)
    min_permutable = int(settings["min_permutable_validation_programs"])
    observed_permutable = min(validation_permutable_programs)
    status = (
        "CALIBRATED"
        if observed_permutable >= min_permutable
        else "INSUFFICIENT_PERMUTABLE_VALIDATION"
    )
    return {
        "status": status,
        "scheme": settings["scheme"],
        "repetitions": len(runs),
        "selection_alpha": alpha,
        "seeds": list(seeds),
        "runs": runs,
        "configured_selection_threshold_fraction": configured,
        "null_selection_threshold_fraction": null_threshold,
        "effective_selection_threshold_fraction": effective,
        "upper_order_statistic_rank": order_rank,
        "minimum_permutable_validation_programs": min_permutable,
        "permutable_validation_programs": observed_permutable,
        "null_best_validation_reduction": _distribution_summary(improvements),
    }


def evaluate_permutation_null(
    split: SplitEvents,
    selection_baseline: PaperEcdf,
    horizons: tuple[float, ...],
    conditional_config: dict[str, Any],
    baseline_config: dict[str, Any],
    settings: dict[str, Any],
    selection_threshold: float,
    observed_reduction: float,
) -> dict[str, Any]:
    """Evaluate the full selector and test path under independent permutations."""
    seeds = _permutation_seeds(settings, "evaluation")
    label_hash = _split_label_hash(split)
    runs: list[dict[str, Any]] = []
    labels_preserved = True
    for seed in seeds:
        permuted, diagnostics = permute_split_feature_trajectories(split, seed)
        labels_preserved &= _split_label_hash(permuted) == label_hash
        model, selection = fit_conditional_tree(
            permuted.train,
            permuted.validation,
            selection_baseline,
            horizons,
            conditional_config,
            selection_threshold,
        )
        baseline, refit_model = refit_selected_model(
            permuted,
            model.split,
            baseline_config,
            conditional_config,
        )
        baseline_habs = _brier_score(
            permuted.test, baseline.probability, horizons
        )
        model_habs = _brier_score(
            permuted.test, refit_model.probability, horizons
        )
        reduction = (
            (baseline_habs - model_habs) / baseline_habs
            if baseline_habs > 0.0
            else 0.0
        )
        runs.append(
            {
                "seed": seed,
                "assignment_hash": diagnostics["assignment_hash"],
                "selected": selection["selected"],
                "selected_split": selection["selected_split"],
                "test_habs_reduction_fraction": reduction,
            }
        )
    reductions = [float(run["test_habs_reduction_fraction"]) for run in runs]
    upper_count = sum(value >= observed_reduction for value in reductions)
    lower_count = sum(value <= observed_reduction for value in reductions)
    repetitions = len(runs)
    upper_p = (1 + upper_count) / (repetitions + 1)
    lower_p = (1 + lower_count) / (repetitions + 1)
    two_sided_p = min(1.0, 2.0 * min(upper_p, lower_p))
    unique_seeds = len(set(seeds)) == repetitions
    calibration_seeds = set(_permutation_seeds(settings, "calibration"))
    disjoint_seeds = not calibration_seeds.intersection(seeds)
    integrity_checks = {
        "labels_preserved": labels_preserved,
        "unique_evaluation_seeds": unique_seeds,
        "calibration_evaluation_seeds_disjoint": disjoint_seeds,
        "all_repetitions_completed": repetitions
        == int(settings["evaluation_repetitions"]),
    }
    return {
        "scheme": settings["scheme"],
        "evaluation_repetitions": repetitions,
        "test_alpha": float(settings["test_alpha"]),
        "seeds": list(seeds),
        "runs": runs,
        "null_test_habs_reduction": _distribution_summary(reductions),
        "null_model_selection_rate": (
            sum(bool(run["selected"]) for run in runs) / repetitions
        ),
        "observed_habs_reduction_fraction": observed_reduction,
        "observed_upper_tail_p_value": upper_p,
        "observed_lower_tail_p_value": lower_p,
        "observed_two_sided_p_value": two_sided_p,
        "integrity": {
            "checks": integrity_checks,
            "passed": all(integrity_checks.values()),
        },
    }


def shuffle_split_features(split: SplitEvents, seed: int) -> SplitEvents:
    """Return the trajectory-block permutation for backward compatibility."""
    permuted, _ = permute_split_feature_trajectories(split, seed)
    return permuted


def permute_split_feature_trajectories(
    split: SplitEvents, seed: int
) -> tuple[SplitEvents, dict[str, Any]]:
    """Permute complete feature trajectories within exchangeable signatures."""
    rng = random.Random(seed)

    def permuted_partition(
        events: tuple[TraceEvent, ...],
    ) -> tuple[tuple[TraceEvent, ...], dict[str, Any]]:
        trajectories: dict[str, list[tuple[int, TraceEvent]]] = {}
        for index, event in enumerate(events):
            trajectories.setdefault(event.program_id, []).append((index, event))
        strata: dict[tuple[tuple[str, str], ...], list[str]] = {}
        for program_id, indexed_events in trajectories.items():
            ordered = sorted(
                indexed_events,
                key=lambda item: (item[1].turn_index, item[1].event_id),
            )
            signature = tuple(
                (event.tool_name, event.outcome) for _, event in ordered
            )
            strata.setdefault(signature, []).append(program_id)
        rows = list(events)
        permutable_programs = 0
        moved_programs = 0
        for program_ids in strata.values():
            ordered_ids = sorted(program_ids)
            if len(ordered_ids) < 2:
                continue
            permutable_programs += len(ordered_ids)
            source_ids = list(ordered_ids)
            rng.shuffle(source_ids)
            for target_id, source_id in zip(ordered_ids, source_ids):
                moved_programs += int(target_id != source_id)
                targets = sorted(
                    trajectories[target_id],
                    key=lambda item: (item[1].turn_index, item[1].event_id),
                )
                sources = sorted(
                    trajectories[source_id],
                    key=lambda item: (item[1].turn_index, item[1].event_id),
                )
                for (target_index, target), (_, source) in zip(targets, sources):
                    rows[target_index] = replace(
                        target,
                        features=dict(source.features),
                    )
        diagnostics = {
            "programs": len(trajectories),
            "strata": len(strata),
            "permutable_programs": permutable_programs,
            "moved_programs": moved_programs,
        }
        return tuple(rows), diagnostics

    train, train_diagnostics = permuted_partition(split.train)
    validation, validation_diagnostics = permuted_partition(split.validation)
    test, test_diagnostics = permuted_partition(split.test)
    permuted = SplitEvents(
        train=train,
        validation=validation,
        test=test,
        train_groups=split.train_groups,
        validation_groups=split.validation_groups,
        test_groups=split.test_groups,
    )
    diagnostics = {
        "train": train_diagnostics,
        "validation": validation_diagnostics,
        "test": test_diagnostics,
        "assignment_hash": _feature_assignment_hash(permuted),
    }
    return permuted, diagnostics


def candidate_class_headroom(
    split: SplitEvents,
    baseline: PaperEcdf,
    horizons: tuple[float, ...],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Estimate an optimistic ceiling by selecting a split on the test set."""
    training = _evaluation_events((*split.train, *split.validation))
    refit_baseline = PaperEcdf(
        training,
        baseline.history_threshold,
        baseline.default_mean_ms,
    )
    baseline_habs = _brier_score(
        split.test, refit_baseline.probability, horizons
    )
    best_habs = baseline_habs
    best_split: FeatureSplit | None = None
    for candidate in build_feature_splits(
        tuple(training),
        tuple(str(name) for name in config["features"]),
        int(config["max_numeric_thresholds"]),
        int(config["max_categories"]),
    ):
        if not _candidate_is_eligible(candidate, tuple(training), config):
            continue
        model = ConditionalSurvivalTree(
            refit_baseline,
            candidate,
            training,
            float(config["branch_prior_strength"]),
            float(config["tool_prior_strength"]),
        )
        score = _brier_score(split.test, model.probability, horizons)
        if score < best_habs:
            best_habs = score
            best_split = candidate
    reduction = (
        (baseline_habs - best_habs) / baseline_habs
        if baseline_habs > 0.0
        else 0.0
    )
    return {
        "interpretation": (
            "Optimistic candidate-class ceiling; the test set selects the split, "
            "so this value cannot be reported as model performance."
        ),
        "selected_split": None if best_split is None else best_split.split_id,
        "baseline_habs": baseline_habs,
        "best_candidate_habs": best_habs,
        "headroom_fraction": reduction,
        "headroom_pct": 100.0 * reduction,
    }


def evaluate_integrity(
    events: tuple[TraceEvent, ...],
    split: SplitEvents,
    extraction: dict[str, Any] | None,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Aggregate actual extraction, provenance, and split invariants."""
    extraction_summary = extraction or {}
    expected_source = str(config["data"]["source_id"])
    require_exact_join = bool(
        config["data"].get("require_exact_request_join", False)
    )
    event_ids = [event.event_id for event in events]
    event_programs = len({event.program_id for event in events})
    allowed_origins = {
        MEASURED_DURATION_ORIGIN,
        "generated_lognormal_replay",
    }
    checks = {
        "events_present": bool(events),
        "unique_event_ids": len(event_ids) == len(set(event_ids)),
        "exact_swebench_verified_dataset": all(
            event.dataset == "swebench_verified" for event in events
        ),
        "configured_source_matches": all(
            event.source_id == expected_source for event in events
        ),
        "known_duration_origins": all(
            event.duration_origin in allowed_origins for event in events
        ),
        "reuse_durations_positive": all(
            event.duration_ms is not None and event.duration_ms > 0.0
            for event in events
            if event.outcome == "reuse"
        ),
        "split_groups_disjoint": not _split_group_overlap(split),
        "extraction_event_count_matches": int(
            extraction_summary.get("events", len(events))
        )
        == len(events),
        "zero_mismatched_programs": int(
            extraction_summary.get("mismatched_programs", 0)
        )
        == 0,
        "zero_skipped_programs": int(
            extraction_summary.get("skipped_programs", 0)
        )
        == 0,
        "zero_extraction_warnings": not extraction_summary.get("warnings", []),
        "exact_request_id_join": (
            not require_exact_join
            or (
                int(
                    extraction_summary.get("exact_request_id_programs", 0)
                )
                >= event_programs
                and int(
                    extraction_summary.get(
                        "positional_fallback_programs", 0
                    )
                )
                == 0
            )
        ),
        "zero_unmatched_scheduler_requests": (
            not require_exact_join
            or int(
                extraction_summary.get("unmatched_scheduler_requests", 0)
            )
            == 0
        ),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "extraction": {
            "mismatched_programs": int(
                extraction_summary.get("mismatched_programs", 0)
            ),
            "skipped_programs": int(
                extraction_summary.get("skipped_programs", 0)
            ),
            "warning_count": len(extraction_summary.get("warnings", [])),
            "exact_request_id_programs": int(
                extraction_summary.get("exact_request_id_programs", 0)
            ),
            "positional_fallback_programs": int(
                extraction_summary.get("positional_fallback_programs", 0)
            ),
            "unmatched_scheduler_requests": int(
                extraction_summary.get("unmatched_scheduler_requests", 0)
            ),
        },
    }


def evaluate_readiness(
    data_summary: dict[str, Any],
    config: dict[str, Any],
    split: SplitEvents,
    extraction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate whether a trace can support a confirmatory E1 claim."""
    split_summary = _split_sample_summary(split)
    checks = {
        "measured_duration_origin": bool(
            data_summary["all_durations_measured"]
        ),
        "minimum_events": int(data_summary["reuse_events"])
        >= int(config["min_reuse_events"]),
        "minimum_programs": int(data_summary["programs"])
        >= int(config["min_programs"]),
        "minimum_repos": int(data_summary["repos"])
        >= int(config["min_repos"]),
        "minimum_train_programs": split_summary["train"]["programs"]
        >= int(config.get("min_train_programs", 1)),
        "minimum_validation_programs": split_summary["validation"]["programs"]
        >= int(config.get("min_validation_programs", 1)),
        "minimum_test_programs": split_summary["test"]["programs"]
        >= int(config.get("min_test_programs", 1)),
        "minimum_validation_repos": split_summary["validation"]["repos"]
        >= int(config.get("min_validation_repos", 1)),
        "minimum_test_repos": split_summary["test"]["repos"]
        >= int(config.get("min_test_repos", 1)),
        "zero_mismatched_programs": int(
            (extraction or {}).get("mismatched_programs", 0)
        )
        == 0,
        "zero_skipped_programs": int(
            (extraction or {}).get("skipped_programs", 0)
        )
        == 0,
    }
    return {
        "checks": checks,
        "split_samples": split_summary,
        "confirmatory_eligible": all(checks.values()),
    }


def evaluate_gates(
    config: dict[str, Any],
    readiness: dict[str, Any],
    integrity: dict[str, Any],
    metrics: dict[str, Any],
    permutation: dict[str, Any],
    ceiling: dict[str, Any],
) -> dict[str, Any]:
    """Apply mode-specific E1 stopping rules."""
    gate_config = config["gates"]
    calibration = permutation["calibration"]
    null_selection_rate = float(permutation["null_model_selection_rate"])
    null_calibrated = calibration["status"] == "CALIBRATED"
    permutation_integrity = bool(permutation["integrity"]["passed"])
    alpha = float(permutation["test_alpha"])
    null_q95 = float(
        permutation["null_test_habs_reduction"]["q95"]
    )
    control_tolerance = _control_tolerance(gate_config)
    if config["mode"] == "negative_control":
        checks = {
            "pipeline_integrity": bool(integrity["passed"])
            and permutation_integrity,
            "synthetic_source_not_claim_eligible": not readiness[
                "confirmatory_eligible"
            ],
            "conditional_gain_near_zero": abs(
                float(metrics["habs_reduction_fraction"])
            )
            <= control_tolerance,
            "observed_consistent_with_permutation_null": float(
                permutation["observed_two_sided_p_value"]
            )
            > alpha,
            "null_positive_gain_below_tolerance": null_q95
            < control_tolerance,
            "null_model_selection_rate_controlled": null_selection_rate
            <= float(gate_config["max_null_selection_rate"]),
            "selection_calibration_usable": null_calibrated,
        }
        if not checks["pipeline_integrity"]:
            decision = "INTEGRITY_FAIL"
        elif not null_calibrated:
            decision = "NEGATIVE_CONTROL_INCONCLUSIVE"
        elif all(checks.values()):
            decision = "NEGATIVE_CONTROL_PASS"
        else:
            decision = "NEGATIVE_CONTROL_FAIL"
        return {
            "scientific_decision": False,
            "checks": checks,
            "passed": all(checks.values()),
            "decision": decision,
        }
    model_ci = metrics["habs_reduction_95ci_fraction"]
    calibration_limit = float(
        gate_config["max_calibration_relative_degradation"]
    )
    baseline_calibration = float(metrics["baseline_calibration_error"])
    model_calibration = float(metrics["model_calibration_error"])
    checks = {
        "pipeline_integrity": bool(integrity["passed"])
        and permutation_integrity,
        "data_ready": bool(readiness["confirmatory_eligible"]),
        "habs_reduction_at_least_threshold": float(
            metrics["habs_reduction_fraction"]
        )
        >= float(gate_config["min_habs_reduction_fraction"]),
        "habs_ci_lower_above_zero": float(model_ci[0]) > 0.0,
        "calibration_not_degraded": model_calibration
        <= baseline_calibration * (1.0 + calibration_limit),
        "selection_calibration_usable": null_calibrated,
        "observed_exceeds_permutation_null": float(
            permutation["observed_upper_tail_p_value"]
        )
        <= alpha,
        "null_model_selection_rate_controlled": null_selection_rate
        <= float(gate_config["max_null_selection_rate"]),
    }
    passed = all(checks.values())
    if not checks["pipeline_integrity"]:
        decision = "INTEGRITY_FAIL"
    elif not checks["data_ready"]:
        decision = "DATA_NOT_READY"
    else:
        decision = "GO" if passed else "NO_GO"
    return {
        "scientific_decision": True,
        "checks": checks,
        "passed": passed,
        "decision": decision,
        "diagnostic_candidate_headroom_fraction": float(
            ceiling["headroom_fraction"]
        ),
    }


def execute_predictability(
    config_path: Path,
    output_root: Path,
    command: str,
    source_paths: Iterable[Path],
) -> tuple[Path, dict[str, Any]]:
    """Execute E1 and archive configuration, events, metrics, and hashes."""
    config = load_predictability_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
    for name in ("config", "raw", "summary", "report", "hashes", "env"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    events, extraction = load_configured_events(config)
    result = run_predictability(events, config, extraction)
    resolved = {
        **config,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "command": command,
    }
    _write_json(run_dir / "config" / "resolved.json", resolved)
    write_canonical_events(run_dir / "raw" / "events.jsonl", events)
    _write_json(run_dir / "raw" / "extraction.json", extraction)
    _write_json(run_dir / "raw" / "e1_results.json", result)
    _write_json(run_dir / "summary" / "metrics.json", result["test_metrics"])
    _write_json(
        run_dir / "summary" / "permutation_control.json",
        result["permutation_control"],
    )
    _write_json(run_dir / "summary" / "gates.json", result["gates"])
    (run_dir / "report" / "E1_REPORT.md").write_text(
        render_report(result), encoding="utf-8"
    )
    _write_json(run_dir / "env" / "environment.json", _environment())
    manifest = _write_manifest(
        run_dir,
        config_path,
        tuple(source_paths),
        tuple(_configured_input_paths(config)),
    )
    _write_json(run_dir / "hashes" / "MANIFEST.json", manifest)
    digest = _sha256(run_dir / "hashes" / "MANIFEST.json")
    (run_dir / "hashes" / "MANIFEST.json.sha256").write_text(
        f"{digest}  MANIFEST.json\n", encoding="utf-8"
    )
    return run_dir, result


def render_report(result: dict[str, Any]) -> str:
    """Render a concise Chinese report for one E1 run."""
    metrics = result["test_metrics"]
    permutation = result["permutation_control"]
    calibration = permutation["calibration"]
    selection = result["model_selection"]
    data = result["dataset"]
    gates = result["gates"]
    lines = [
        "# E1 SWE-Bench TTL 可预测性报告",
        "",
        "## 数据与资格",
        "",
        f"- 事件：{data['events']}；程序：{data['programs']}；"
        f"仓库：{data['repos']}；工具：{data['tools']}。",
        f"- 时长来源：`{', '.join(data['duration_origins'])}`。",
        f"- 主结论资格：`{result['readiness']['confirmatory_eligible']}`。",
        "",
        "## 预测结果",
        "",
        f"- 选中特征切分：`{selection['selected_split']}`。",
        f"- paper ECDF HABS：`{metrics['baseline_habs']:.6f}`。",
        f"- 条件模型 HABS：`{metrics['model_habs']:.6f}`。",
        f"- HABS 改善：`{metrics['habs_reduction_pct']:.3f}%`，"
        f"95% CI `[{metrics['habs_reduction_95ci_pct'][0]:.3f}%, "
        f"{metrics['habs_reduction_95ci_pct'][1]:.3f}%]`。",
        f"- 校准置换：`{calibration['repetitions']}` 次；状态："
        f"`{calibration['status']}`。",
        "- 有效 validation 选择阈值："
        f"`{calibration['effective_selection_threshold_fraction']:.6f}`。",
        f"- 评估置换：`{permutation['evaluation_repetitions']}` 次；"
        f"单侧 p=`{permutation['observed_upper_tail_p_value']:.6f}`。",
        "- 零分布模型选择率："
        f"`{permutation['null_model_selection_rate']:.3%}`。",
        "- 零分布 HABS 改善 95% 区间："
        f"`[{permutation['null_test_habs_reduction']['q025']:.3%}, "
        f"{permutation['null_test_habs_reduction']['q975']:.3%}]`。",
        "",
        "## 判定",
        "",
        f"- 判定：`{gates['decision']}`。",
        f"- Gate：`{json.dumps(gates['checks'], ensure_ascii=False)}`。",
        "",
        "## 解释边界",
        "",
    ]
    lines.extend(f"- {item}" for item in result["claim_boundary"])
    lines.append("")
    return "\n".join(lines)


def _partition_groups(
    groups: list[str],
    ratios: tuple[float, float, float],
    allow_small: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Partition ordered groups while preserving at least one final test group."""
    group_count = len(groups)
    if allow_small and group_count == 1:
        return (groups[0],), (), ()
    if allow_small and group_count == 2:
        return (groups[0],), (), (groups[1],)
    if group_count < 3:
        raise ValueError("at least three split groups are required")
    train_count = max(1, int(group_count * ratios[0]))
    validation_count = max(1, int(group_count * ratios[1]))
    if train_count + validation_count >= group_count:
        validation_count = 1
        train_count = group_count - 2
    train = tuple(groups[:train_count])
    validation = tuple(groups[train_count : train_count + validation_count])
    test = tuple(groups[train_count + validation_count :])
    return train, validation, test


def _configured_selection_minimum(config: dict[str, Any]) -> float:
    if "min_validation_habs_reduction_fraction" in config:
        return float(config["min_validation_habs_reduction_fraction"])
    return float(config["min_validation_ibs_reduction_fraction"])


def _candidate_is_eligible(
    candidate: FeatureSplit,
    events: tuple[TraceEvent, ...],
    config: dict[str, Any],
) -> bool:
    for branch in (False, True):
        branch_events = [
            event for event in events if candidate.branch(event) is branch
        ]
        if len(branch_events) < int(config["min_branch_samples"]):
            return False
        if len({event.program_id for event in branch_events}) < int(
            config.get("min_branch_programs", 1)
        ):
            return False
        if len({event.repo for event in branch_events}) < int(
            config.get("min_branch_repos", 1)
        ):
            return False
    return True


def _control_tolerance(config: dict[str, Any]) -> float:
    if "max_abs_control_habs_reduction_fraction" in config:
        return float(config["max_abs_control_habs_reduction_fraction"])
    return float(config["max_abs_control_ibs_reduction_fraction"])


def _permutation_settings(statistics_config: dict[str, Any]) -> dict[str, Any]:
    raw = statistics_config.get("permutation")
    if raw is None:
        repetitions = int(statistics_config.get("shuffle_repetitions", 19))
        raw = {
            "scheme": "program_trajectory_within_signature",
            "calibration_repetitions": repetitions,
            "evaluation_repetitions": repetitions,
            "seed": int(statistics_config.get("shuffle_seed", 0)),
            "selection_alpha": float(
                statistics_config.get("shuffle_test_alpha", 0.05)
            ),
            "test_alpha": float(
                statistics_config.get("shuffle_test_alpha", 0.05)
            ),
            "min_permutable_validation_programs": 2,
        }
    settings = {
        "scheme": str(raw["scheme"]),
        "calibration_repetitions": int(raw["calibration_repetitions"]),
        "evaluation_repetitions": int(raw["evaluation_repetitions"]),
        "seed": int(raw["seed"]),
        "selection_alpha": float(raw["selection_alpha"]),
        "test_alpha": float(raw["test_alpha"]),
        "min_permutable_validation_programs": int(
            raw["min_permutable_validation_programs"]
        ),
    }
    if settings["scheme"] != "program_trajectory_within_signature":
        raise ValueError("unsupported permutation scheme")
    if min(
        settings["calibration_repetitions"],
        settings["evaluation_repetitions"],
    ) <= 0:
        raise ValueError("permutation repetitions must be positive")
    for name in ("selection_alpha", "test_alpha"):
        if not 0.0 < settings[name] < 0.5:
            raise ValueError(f"permutation {name} must be between zero and 0.5")
    resolution = 1.0 / (settings["evaluation_repetitions"] + 1)
    if resolution > settings["test_alpha"]:
        raise ValueError("evaluation repetitions cannot resolve test_alpha")
    return settings


def _permutation_seeds(
    settings: dict[str, Any], phase: str
) -> tuple[int, ...]:
    calibration_count = int(settings["calibration_repetitions"])
    if phase == "calibration":
        start = int(settings["seed"])
        count = calibration_count
    elif phase == "evaluation":
        start = int(settings["seed"]) + calibration_count
        count = int(settings["evaluation_repetitions"])
    else:
        raise ValueError(f"unsupported permutation phase: {phase}")
    return tuple(start + index for index in range(count))


def _upper_order_statistic(
    values: list[float], alpha: float
) -> tuple[float, int]:
    if not values:
        raise ValueError("order statistic requires values")
    ordered = sorted(values)
    rank = math.ceil((len(ordered) + 1) * (1.0 - alpha))
    index = min(len(ordered) - 1, max(0, rank - 1))
    return ordered[index], index + 1


def _distribution_summary(values: list[float]) -> dict[str, float]:
    if not values:
        raise ValueError("distribution summary requires values")
    ordered = sorted(values)
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "q025": _percentile(ordered, 0.025),
        "q05": _percentile(ordered, 0.05),
        "q95": _percentile(ordered, 0.95),
        "q975": _percentile(ordered, 0.975),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _feature_assignment_hash(split: SplitEvents) -> str:
    rows = [
        (partition, event.event_id, event.features)
        for partition, events in (
            ("train", split.train),
            ("validation", split.validation),
            ("test", split.test),
        )
        for event in events
    ]
    payload = json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_label_hash(split: SplitEvents) -> str:
    rows = [
        (
            partition,
            event.event_id,
            event.tool_name,
            event.outcome,
            event.duration_ms,
        )
        for partition, events in (
            ("train", split.train),
            ("validation", split.validation),
            ("test", split.test),
        )
        for event in events
    ]
    payload = json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _split_group_overlap(split: SplitEvents) -> bool:
    train = set(split.train_groups)
    validation = set(split.validation_groups)
    test = set(split.test_groups)
    return bool(train & validation or train & test or validation & test)


def _repo_overlap(split: SplitEvents) -> bool:
    train = {event.repo for event in split.train}
    validation = {event.repo for event in split.validation}
    test = {event.repo for event in split.test}
    return bool(train & validation or train & test or validation & test)


def _split_sample_summary(split: SplitEvents) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for name, events in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        eligible = _evaluation_events(events)
        result[name] = {
            "events": len(eligible),
            "programs": len({event.program_id for event in eligible}),
            "repos": len({event.repo for event in eligible}),
        }
    return result


def _observed_durations(
    events: Iterable[TraceEvent],
) -> list[tuple[TraceEvent, float]]:
    return [
        (event, float(event.duration_ms))
        for event in events
        if event.outcome == "reuse" and event.duration_ms is not None
    ]


def _evaluation_events(events: Iterable[TraceEvent]) -> tuple[TraceEvent, ...]:
    """Return observed reuse gaps for the v2 conditional-gap estimand."""
    return tuple(
        event
        for event in events
        if event.outcome == "reuse" and event.duration_ms is not None
    )


def _observed_by_horizon(event: TraceEvent, horizon_ms: float) -> float:
    if event.outcome != "reuse" or event.duration_ms is None:
        return 0.0
    return float(event.duration_ms <= horizon_ms)


def _brier_score(
    events: Iterable[TraceEvent],
    predictor: Callable[[TraceEvent, float], float],
    horizons: tuple[float, ...],
) -> float:
    eligible = _evaluation_events(events)
    if not eligible:
        raise ValueError("Brier score requires observed outcomes")
    return statistics.fmean(
        (
            _observed_by_horizon(event, horizon)
            - _clip_probability(predictor(event, horizon))
        )
        ** 2
        for event in eligible
        for horizon in horizons
    )


def _ecdf(history: tuple[float, ...], horizon_ms: float) -> float:
    if not history:
        return 0.0
    return bisect.bisect_right(history, horizon_ms) / len(history)


def _quantile_thresholds(
    unique_values: list[float], max_thresholds: int
) -> tuple[float, ...]:
    if len(unique_values) < 2 or max_thresholds <= 0:
        return ()
    positions = {
        round(index * (len(unique_values) - 1) / (max_thresholds + 1))
        for index in range(1, max_thresholds + 1)
    }
    return tuple(
        unique_values[position]
        for position in sorted(positions)
        if position < len(unique_values) - 1
    )


def _binary_nll(observed: float, probability: float) -> float:
    return -(
        observed * math.log(probability)
        + (1.0 - observed) * math.log(1.0 - probability)
    )


def _clip_probability(value: float) -> float:
    return min(max(float(value), 1e-9), 1.0 - 1e-9)


def _bootstrap_reduction_ci(
    clusters: list[tuple[str, float, float, int]],
    resamples: int,
    seed: int,
    scheme: str,
) -> tuple[float, float]:
    if not clusters:
        raise ValueError("bootstrap requires program clusters")
    allowed = {
        "program_cluster_nonparametric",
        "repo_program_hierarchical_nonparametric",
    }
    if scheme not in allowed:
        raise ValueError(f"unsupported bootstrap scheme: {scheme}")
    rng = random.Random(seed)
    by_repo: dict[str, list[tuple[str, float, float, int]]] = {}
    for cluster in clusters:
        by_repo.setdefault(cluster[0], []).append(cluster)
    repos = sorted(by_repo)
    values: list[float] = []
    for _ in range(resamples):
        if scheme == "program_cluster_nonparametric":
            sample = [
                clusters[rng.randrange(len(clusters))] for _ in clusters
            ]
        else:
            sample = []
            for _ in repos:
                repo = repos[rng.randrange(len(repos))]
                programs = by_repo[repo]
                sample.extend(
                    programs[rng.randrange(len(programs))]
                    for _ in programs
                )
        observations = sum(value[3] for value in sample)
        baseline = sum(value[1] for value in sample) / observations
        model = sum(value[2] for value in sample) / observations
        values.append((baseline - model) / baseline if baseline > 0.0 else 0.0)
    values.sort()
    return _percentile(values, 0.025), _percentile(values, 0.975)


def _percentile(values: list[float], probability: float) -> float:
    if len(values) == 1:
        return values[0]
    position = probability * (len(values) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _validate_split(split: SplitEvents) -> None:
    group_sets = [
        set(split.train_groups),
        set(split.validation_groups),
        set(split.test_groups),
    ]
    if any(not events for events in (split.train, split.validation, split.test)):
        raise ValueError("each split must contain events")
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2]:
        raise ValueError("train groups overlap later splits")
    if group_sets[1] & group_sets[2]:
        raise ValueError("validation and test groups overlap")


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _configured_input_paths(config: dict[str, Any]) -> Iterable[Path]:
    data = config["data"]
    for key in (
        "events_path",
        "metadata_path",
        "scheduler_path",
        "trajectory_root",
    ):
        if data.get(key):
            yield _resolve_path(data[key])
    for value in data.get("result_paths", []):
        yield _resolve_path(value)


def _write_manifest(
    run_dir: Path,
    config_path: Path,
    source_paths: tuple[Path, ...],
    input_paths: tuple[Path, ...],
) -> dict[str, Any]:
    files = []
    candidates = (config_path, *source_paths, *input_paths)
    for path in candidates:
        if path.is_file():
            files.append({"path": str(path.resolve()), "sha256": _sha256(path)})
        elif path.is_dir():
            files.append({"path": str(path.resolve()), "kind": "directory"})
        else:
            files.append({"path": str(path.resolve()), "kind": "missing"})
    output_files = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and "hashes" not in path.relative_to(run_dir).parts
    )
    return {
        "schema_version": "ml_ttl_e1_manifest_v1",
        "inputs_and_code": files,
        "outputs": [
            {
                "path": str(path.relative_to(run_dir)),
                "sha256": _sha256(path),
            }
            for path in output_files
        ],
    }


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cwd": os.getcwd(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
