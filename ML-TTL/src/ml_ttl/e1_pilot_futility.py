"""Development-only futility screen for measured E1 pilot traces."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from ml_ttl.e1_predictability import (
    ConditionalSurvivalTree,
    FeatureSplit,
    PaperEcdf,
    SplitEvents,
    build_feature_splits,
    evaluate_models,
    fit_conditional_tree,
    refit_selected_model,
)
from ml_ttl.e1_trace import (
    TraceEvent,
    load_canonical_events,
    summarize_events,
    write_canonical_events,
)
from ml_ttl.e1c_promotion import build_promotion_audit


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1_pilot_futility_config_v1"
RESULT_SCHEMA = "ml_ttl_e1_pilot_futility_result_v1"


@dataclass(frozen=True)
class CrossFitArtifacts:
    """Internal predictions and public diagnostics from one feature family."""

    summary: dict[str, Any]
    baseline_probabilities: dict[tuple[str, float], float]
    model_probabilities: dict[tuple[str, float], float]
    ceiling_habs_probabilities: dict[tuple[str, float], float]
    ceiling_ttl_probabilities: dict[
        float, dict[tuple[str, float], float]
    ]


def load_futility_config(path: Path) -> dict[str, Any]:
    """Load and fail-closed validate a pilot futility configuration."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported pilot futility config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "input",
        "feature_families",
        "baseline",
        "model",
        "cross_fitting",
        "metrics",
        "statistics",
        "decision",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing pilot futility config keys: {missing}")
    if config["mode"] != "development_futility_screen":
        raise ValueError("pilot futility mode must remain development-only")
    run_id = str(config["run_id"])
    if not run_id or not all(
        character.isalnum() or character in "_-" for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    folds = int(config["cross_fitting"]["folds"])
    if folds < 3:
        raise ValueError("cross-fitting requires at least three folds")
    horizons = tuple(float(value) for value in config["metrics"]["horizons_ms"])
    candidates = tuple(
        float(value) for value in config["metrics"]["ttl_candidates_ms"]
    )
    benefits = tuple(
        float(value) for value in config["metrics"]["benefit_grid_ms"]
    )
    if not horizons or horizons != tuple(sorted(set(horizons))):
        raise ValueError("horizons must be sorted and unique")
    if not candidates or candidates[0] != 0.0:
        raise ValueError("TTL candidates must begin at zero")
    if tuple(value for value in candidates if value > 0.0) != horizons:
        raise ValueError("positive TTL candidates must equal prediction horizons")
    if any(value <= 0.0 for value in benefits):
        raise ValueError("benefit grid must be positive")
    repetitions = int(config["statistics"]["shuffle_repetitions"])
    if repetitions < 19:
        raise ValueError("pilot shuffle requires at least 19 repetitions")
    family_names = tuple(config["feature_families"])
    if "static" not in family_names or "combined" not in family_names:
        raise ValueError("static and combined feature families are required")
    for family, features in config["feature_families"].items():
        if not features or len(features) != len(set(features)):
            raise ValueError(f"invalid feature family: {family}")
    return config


def load_verified_pilot_events(
    config: dict[str, Any],
) -> tuple[tuple[TraceEvent, ...], dict[str, Any], tuple[Path, ...]]:
    """Re-audit promotion inputs and load only approved pilot events."""
    input_config = config["input"]
    promotion_path = _resolve_path(input_config["promotion_path"])
    if _sha256(promotion_path) != str(input_config["promotion_sha256"]):
        raise ValueError("pilot promotion SHA-256 differs from frozen config")
    promotion = _read_json(promotion_path)
    if promotion.get("decision") != input_config["expected_decision"]:
        raise ValueError("pilot promotion decision differs from frozen config")
    if not promotion.get("hard_gate_passed"):
        raise ValueError("pilot promotion hard gate did not pass")
    inputs = promotion.get("inputs")
    if not isinstance(inputs, list) or len(inputs) != int(
        input_config["expected_blocks"]
    ):
        raise ValueError("pilot promotion block count differs from frozen config")
    frozen = promotion.get("frozen_evidence", {})
    selection_manifest = Path(
        frozen.get("selection_manifest", {}).get("path", "")
    )
    agent_config = Path(frozen.get("agent_config", {}).get("path", ""))
    raw_runs = tuple(Path(item["raw_run"]) for item in inputs)
    result_runs = tuple(Path(item["result_run"]) for item in inputs)
    if any("main" in path.name.lower() for path in (*raw_runs, *result_runs)):
        raise ValueError("main run path is forbidden in pilot futility input")
    audit = build_promotion_audit(
        raw_runs,
        result_runs,
        selection_manifest=selection_manifest,
        agent_config=agent_config,
    )
    if audit.get("decision") != promotion.get("decision"):
        raise ValueError("recomputed promotion decision differs")
    if audit.get("aggregate_counts") != promotion.get("aggregate_counts"):
        raise ValueError("recomputed promotion counts differ")
    if not audit.get("hard_gate_passed"):
        raise ValueError("recomputed promotion hard gate failed")

    events: list[TraceEvent] = []
    input_paths: list[Path] = [promotion_path, selection_manifest, agent_config]
    for item, raw_run, result_run in zip(
        inputs, raw_runs, result_runs, strict=True
    ):
        manifest_path = Path(item["manifest_path"])
        if _sha256(manifest_path) != str(item["manifest_sha256"]):
            raise ValueError("pilot manifest SHA-256 differs from promotion")
        status_path = result_run / "summary" / "status.json"
        status = _read_json(status_path)
        if status.get("decision") != "TRACE_PILOT_PASS":
            raise ValueError("pilot bundle status is not TRACE_PILOT_PASS")
        canonical_path = raw_run / "canonical" / "events.jsonl"
        block_events = load_canonical_events(canonical_path)
        if not block_events:
            raise ValueError("pilot block has no canonical events")
        events.extend(block_events)
        input_paths.extend((manifest_path, status_path, canonical_path))

    combined = tuple(events)
    event_ids = [event.event_id for event in combined]
    programs = {event.program_id for event in combined}
    repos = {event.repo for event in combined}
    reuse = [event for event in combined if event.outcome == "reuse"]
    expected = {
        "events": int(input_config["expected_events"]),
        "programs": int(input_config["expected_programs"]),
        "repos": int(input_config["expected_repos"]),
        "reuse_gaps": int(input_config["expected_reuse_gaps"]),
    }
    observed = {
        "events": len(combined),
        "programs": len(programs),
        "repos": len(repos),
        "reuse_gaps": len(reuse),
    }
    if observed != expected:
        raise ValueError(
            f"pilot aggregate differs from frozen counts: {observed} != {expected}"
        )
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("duplicate event IDs across pilot blocks")
    return combined, audit, tuple(dict.fromkeys(input_paths))


def assign_program_folds(
    events: Iterable[TraceEvent], folds: int, seed: int
) -> dict[str, int]:
    """Assign complete programs to balanced repo-aware deterministic folds."""
    metadata: dict[str, tuple[str, float]] = {}
    for event in events:
        value = (event.repo, event.source_order)
        previous = metadata.setdefault(event.program_id, value)
        if previous != value:
            raise ValueError("program metadata changes within trace")
    by_repo: dict[str, list[str]] = defaultdict(list)
    for program_id, (repo, _) in metadata.items():
        by_repo[repo].append(program_id)
    total_counts = [0] * folds
    repo_counts = [Counter() for _ in range(folds)]
    assignments: dict[str, int] = {}
    for repo in sorted(by_repo, key=lambda value: _stable_rank(value, seed)):
        programs = sorted(
            by_repo[repo],
            key=lambda value: (metadata[value][1], _stable_rank(value, seed)),
        )
        offset = _stable_rank(repo, seed) % folds
        for program_id in programs:
            choices = sorted(
                range(folds),
                key=lambda fold: (
                    repo_counts[fold][repo],
                    total_counts[fold],
                    (fold - offset) % folds,
                ),
            )
            selected = choices[0]
            assignments[program_id] = selected
            total_counts[selected] += 1
            repo_counts[selected][repo] += 1
    if len(assignments) < folds or any(count == 0 for count in total_counts):
        raise ValueError("fold assignment produced an empty fold")
    return assignments


def crossfit_family(
    events: tuple[TraceEvent, ...],
    assignments: dict[str, int],
    features: tuple[str, ...],
    config: dict[str, Any],
    *,
    include_ceiling: bool = True,
) -> CrossFitArtifacts:
    """Fit a feature family with nested program-grouped cross-fitting."""
    folds = int(config["cross_fitting"]["folds"])
    validation_offset = int(
        config["cross_fitting"]["inner_validation_offset"]
    )
    horizons = tuple(float(value) for value in config["metrics"]["horizons_ms"])
    benefits = tuple(
        float(value) for value in config["metrics"]["benefit_grid_ms"]
    )
    baseline_config = config["baseline"]
    model_config = {**config["model"], "features": list(features)}
    baseline_predictions: dict[tuple[str, float], float] = {}
    model_predictions: dict[tuple[str, float], float] = {}
    ceiling_habs_predictions: dict[tuple[str, float], float] = {}
    ceiling_ttl_predictions = {benefit: {} for benefit in benefits}
    fold_rows: list[dict[str, Any]] = []

    for outer_fold in range(folds):
        validation_fold = (outer_fold + validation_offset) % folds
        train = tuple(
            event
            for event in events
            if assignments[event.program_id]
            not in {outer_fold, validation_fold}
        )
        validation = tuple(
            event
            for event in events
            if assignments[event.program_id] == validation_fold
        )
        test = tuple(
            event
            for event in events
            if assignments[event.program_id] == outer_fold
        )
        split = SplitEvents(
            train=train,
            validation=validation,
            test=test,
            train_groups=tuple(sorted({event.program_id for event in train})),
            validation_groups=tuple(
                sorted({event.program_id for event in validation})
            ),
            test_groups=tuple(sorted({event.program_id for event in test})),
        )
        selection_baseline = PaperEcdf(
            train,
            int(baseline_config["history_threshold"]),
            float(baseline_config["default_mean_ms"]),
        )
        model, selection = fit_conditional_tree(
            train,
            validation,
            selection_baseline,
            horizons,
            model_config,
            float(model_config["min_validation_habs_reduction_fraction"]),
        )
        baseline, refit_model = refit_selected_model(
            split, model.split, baseline_config, model_config
        )
        for event in test:
            for horizon in horizons:
                key = (event.event_id, horizon)
                baseline_predictions[key] = baseline.probability(event, horizon)
                model_predictions[key] = refit_model.probability(event, horizon)

        fold_baseline_habs = _habs(test, baseline.probability, horizons)
        fold_model_habs = _habs(test, refit_model.probability, horizons)
        reduction = _reduction(fold_baseline_habs, fold_model_habs)
        candidate_count = 0
        ceiling_split: FeatureSplit | None = None
        ceiling_habs = fold_baseline_habs
        ceiling_models: list[
            tuple[FeatureSplit | None, Callable[[TraceEvent, float], float]]
        ] = [(None, baseline.probability)]
        ceiling_ttl_splits: dict[str, str | None] = {}
        if include_ceiling:
            development = tuple((*train, *validation))
            for candidate in build_feature_splits(
                development,
                features,
                int(model_config["max_numeric_thresholds"]),
                int(model_config["max_categories"]),
            ):
                if not _candidate_is_eligible(
                    candidate, development, model_config
                ):
                    continue
                candidate_count += 1
                candidate_model = ConditionalSurvivalTree(
                    baseline,
                    candidate,
                    development,
                    float(model_config["branch_prior_strength"]),
                    float(model_config["tool_prior_strength"]),
                )
                ceiling_models.append((candidate, candidate_model.probability))
                score = _habs(test, candidate_model.probability, horizons)
                if score < ceiling_habs:
                    ceiling_habs = score
                    ceiling_split = candidate
            ceiling_predictor = next(
                predictor
                for candidate, predictor in ceiling_models
                if candidate == ceiling_split
            )
            for event in test:
                for horizon in horizons:
                    ceiling_habs_predictions[(event.event_id, horizon)] = (
                        ceiling_predictor(event, horizon)
                    )
            for benefit in benefits:
                best_split: FeatureSplit | None = None
                best_utility = _mean_realized_utility(
                    test,
                    baseline.probability,
                    horizons,
                    benefit,
                )
                best_predictor = baseline.probability
                for candidate, predictor in ceiling_models[1:]:
                    utility = _mean_realized_utility(
                        test, predictor, horizons, benefit
                    )
                    if utility > best_utility:
                        best_utility = utility
                        best_split = candidate
                        best_predictor = predictor
                for event in test:
                    for horizon in horizons:
                        ceiling_ttl_predictions[benefit][
                            (event.event_id, horizon)
                        ] = best_predictor(event, horizon)
                ceiling_ttl_splits[str(benefit)] = (
                    None if best_split is None else best_split.split_id
                )

        fold_rows.append(
            {
                "outer_fold": outer_fold,
                "inner_validation_fold": validation_fold,
                "train_programs": len(split.train_groups),
                "validation_programs": len(split.validation_groups),
                "test_programs": len(split.test_groups),
                "test_repos": len({event.repo for event in test}),
                "selected": bool(selection["selected"]),
                "selected_split": selection["selected_split"],
                "best_candidate_validation_habs_reduction_fraction": float(
                    selection[
                        "best_candidate_validation_habs_reduction_fraction"
                    ]
                ),
                "test_habs_reduction_fraction": reduction,
                "ceiling_candidate_count": candidate_count,
                "ceiling_habs_split": (
                    None if ceiling_split is None else ceiling_split.split_id
                ),
                "ceiling_habs_reduction_fraction": _reduction(
                    fold_baseline_habs, ceiling_habs
                ),
                "ceiling_ttl_splits": ceiling_ttl_splits,
            }
        )

    _validate_prediction_coverage(events, horizons, baseline_predictions)
    _validate_prediction_coverage(events, horizons, model_predictions)
    baseline_lookup = _lookup_predictor(baseline_predictions)
    model_lookup = _lookup_predictor(model_predictions)
    metrics = evaluate_models(
        events,
        baseline_lookup,
        model_lookup,
        horizons,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]),
        str(config["statistics"]["bootstrap_scheme"]),
    )
    if include_ceiling:
        _validate_prediction_coverage(events, horizons, ceiling_habs_predictions)
        ceiling_metrics = evaluate_models(
            events,
            baseline_lookup,
            _lookup_predictor(ceiling_habs_predictions),
            horizons,
            int(config["statistics"]["bootstrap_resamples"]),
            int(config["statistics"]["bootstrap_seed"]) + 1,
            str(config["statistics"]["bootstrap_scheme"]),
        )
        ttl = _ttl_diagnostics(
            events,
            horizons,
            tuple(float(value) for value in config["metrics"]["ttl_candidates_ms"]),
            benefits,
            baseline_predictions,
            model_predictions,
            ceiling_ttl_predictions,
        )
    else:
        ceiling_metrics = {}
        ttl = {}
    repo_contributions = _repo_contributions(
        events, horizons, baseline_predictions, model_predictions
    )
    summary = {
        "features": list(features),
        "metrics": metrics,
        "outer_folds": fold_rows,
        "selected_outer_folds": sum(row["selected"] for row in fold_rows),
        "nonnegative_outer_folds": sum(
            float(row["test_habs_reduction_fraction"]) >= 0.0
            for row in fold_rows
        ),
        "ceiling_habs": ceiling_metrics,
        "ttl": ttl,
        "repo_contributions": repo_contributions,
    }
    return CrossFitArtifacts(
        summary=summary,
        baseline_probabilities=baseline_predictions,
        model_probabilities=model_predictions,
        ceiling_habs_probabilities=ceiling_habs_predictions,
        ceiling_ttl_probabilities=ceiling_ttl_predictions,
    )


def permute_family_features(
    events: tuple[TraceEvent, ...], features: tuple[str, ...], seed: int
) -> tuple[tuple[TraceEvent, ...], dict[str, Any]]:
    """Move complete feature trajectories within length/outcome strata."""
    rng = random.Random(seed)
    programs: dict[str, list[TraceEvent]] = defaultdict(list)
    for event in events:
        programs[event.program_id].append(event)
    ordered_programs = {
        program_id: tuple(
            sorted(rows, key=lambda event: (event.turn_index, event.event_id))
        )
        for program_id, rows in programs.items()
    }
    strata: dict[tuple[int, tuple[str, ...]], list[str]] = defaultdict(list)
    for program_id, rows in ordered_programs.items():
        strata[(len(rows), tuple(event.outcome for event in rows))].append(
            program_id
        )
    source_for_target: dict[str, str] = {}
    permutable = 0
    for program_ids in strata.values():
        ordered_ids = sorted(program_ids)
        if len(ordered_ids) < 2:
            source_for_target[ordered_ids[0]] = ordered_ids[0]
            continue
        permutable += len(ordered_ids)
        sources = list(ordered_ids)
        for index in range(len(sources) - 1, 0, -1):
            other = rng.randrange(index)
            sources[index], sources[other] = sources[other], sources[index]
        source_for_target.update(zip(ordered_ids, sources, strict=True))
    replacements: dict[str, TraceEvent] = {}
    moved = 0
    for target_id, source_id in source_for_target.items():
        target_rows = ordered_programs[target_id]
        source_rows = ordered_programs[source_id]
        moved += int(target_id != source_id)
        for target, source in zip(target_rows, source_rows, strict=True):
            values = dict(target.features)
            for feature in features:
                if feature in source.features:
                    values[feature] = source.features[feature]
                else:
                    values.pop(feature, None)
            replacements[target.event_id] = replace(target, features=values)
    permuted = tuple(replacements[event.event_id] for event in events)
    before_hash = _label_hash(events)
    after_hash = _label_hash(permuted)
    return permuted, {
        "scheme": "program_trajectory_within_length_outcome",
        "seed": seed,
        "programs": len(programs),
        "permutable_programs": permutable,
        "moved_programs": moved,
        "labels_preserved": before_hash == after_hash,
        "label_hash": after_hash,
        "feature_assignment_hash": _feature_hash(permuted, features),
    }


def evaluate_shuffle_control(
    events: tuple[TraceEvent, ...],
    assignments: dict[str, int],
    features: tuple[str, ...],
    observed_reduction: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the cross-fit path over frozen trajectory-level shuffles."""
    repetitions = int(config["statistics"]["shuffle_repetitions"])
    seed = int(config["statistics"]["shuffle_seed"])
    runs: list[dict[str, Any]] = []
    labels_preserved = True
    for index in range(repetitions):
        permuted, diagnostics = permute_family_features(
            events, features, seed + index
        )
        labels_preserved &= bool(diagnostics["labels_preserved"])
        artifacts = crossfit_family(
            permuted,
            assignments,
            features,
            {**config, "statistics": {**config["statistics"], "bootstrap_resamples": 50}},
            include_ceiling=False,
        )
        runs.append(
            {
                "seed": seed + index,
                "habs_reduction_fraction": float(
                    artifacts.summary["metrics"]["habs_reduction_fraction"]
                ),
                "selected_outer_folds": int(
                    artifacts.summary["selected_outer_folds"]
                ),
                "moved_programs": int(diagnostics["moved_programs"]),
                "feature_assignment_hash": diagnostics[
                    "feature_assignment_hash"
                ],
            }
        )
    reductions = sorted(float(run["habs_reduction_fraction"]) for run in runs)
    upper_count = sum(value >= observed_reduction for value in reductions)
    return {
        "scheme": config["statistics"]["shuffle_scheme"],
        "repetitions": repetitions,
        "labels_preserved": labels_preserved,
        "permutable_programs": 28,
        "observed_habs_reduction_fraction": observed_reduction,
        "upper_tail_p_value": (1 + upper_count) / (repetitions + 1),
        "null_habs_reduction": _distribution_summary(reductions),
        "null_outer_fold_selection_rate": statistics.fmean(
            float(run["selected_outer_folds"])
            / float(config["cross_fitting"]["folds"])
            for run in runs
        ),
        "runs": runs,
    }


def run_futility_screen(
    events: tuple[TraceEvent, ...],
    config: dict[str, Any],
    input_audit: dict[str, Any],
) -> dict[str, Any]:
    """Run every frozen feature family and emit a development decision."""
    folds = int(config["cross_fitting"]["folds"])
    assignments = assign_program_folds(
        events, folds, int(config["cross_fitting"]["seed"])
    )
    family_results: dict[str, dict[str, Any]] = {}
    for family, names in config["feature_families"].items():
        features = tuple(str(name) for name in names)
        artifacts = crossfit_family(events, assignments, features, config)
        observed = float(
            artifacts.summary["metrics"]["habs_reduction_fraction"]
        )
        shuffle = evaluate_shuffle_control(
            events, assignments, features, observed, config
        )
        family_results[family] = {
            **artifacts.summary,
            "shuffle_control": shuffle,
        }
    integrity = _screen_integrity(events, assignments, family_results, input_audit)
    decision = make_futility_decision(family_results, integrity, config)
    return {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"],
        "mode": config["mode"],
        "scientific_decision": False,
        "estimand": "reuse_gap_distribution_conditional_on_observed_reuse",
        "dataset": summarize_events(events),
        "data_audit": _data_audit(events, config),
        "cross_fitting": {
            "folds": folds,
            "assignment": config["cross_fitting"]["assignment"],
            "program_folds": dict(sorted(assignments.items())),
            "fold_summary": _fold_summary(events, assignments, folds),
        },
        "families": family_results,
        "integrity": integrity,
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }


def make_futility_decision(
    families: dict[str, dict[str, Any]],
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Apply the frozen continue/revise/futility decision matrix."""
    thresholds = config["decision"]
    min_habs = float(thresholds["min_habs_reduction_fraction"])
    min_utility = float(
        thresholds["min_normalized_utility_headroom_fraction"]
    )
    min_folds = int(thresholds["min_nonnegative_outer_folds"])
    max_p = float(thresholds["max_development_upper_tail_p_value"])

    support: dict[str, dict[str, Any]] = {}
    max_ceiling_habs = 0.0
    max_ceiling_utility = 0.0
    for family, result in families.items():
        observed = float(result["metrics"]["habs_reduction_fraction"])
        null_q95 = float(
            result["shuffle_control"]["null_habs_reduction"]["q95"]
        )
        upper_p = float(result["shuffle_control"]["upper_tail_p_value"])
        ceiling_habs = float(
            result["ceiling_habs"].get("habs_reduction_fraction", 0.0)
        )
        utility_headrooms = [
            float(row["ceiling_normalized_gain_fraction"])
            for row in result["ttl"].values()
        ]
        ceiling_utility = max(utility_headrooms, default=0.0)
        max_ceiling_habs = max(max_ceiling_habs, ceiling_habs)
        max_ceiling_utility = max(max_ceiling_utility, ceiling_utility)
        checks = {
            "habs_at_least_practical_threshold": observed >= min_habs,
            "outer_fold_direction_stable": int(
                result["nonnegative_outer_folds"]
            )
            >= min_folds,
            "observed_above_shuffle_q95": observed > null_q95,
            "development_upper_tail_p_acceptable": upper_p <= max_p,
            "optimistic_ttl_headroom_present": ceiling_utility >= min_utility,
        }
        support[family] = {
            "supported": all(checks.values()),
            "checks": checks,
            "observed_habs_reduction_fraction": observed,
            "shuffle_q95_fraction": null_q95,
            "development_upper_tail_p_value": upper_p,
            "ceiling_habs_headroom_fraction": ceiling_habs,
            "max_ceiling_normalized_utility_headroom_fraction": ceiling_utility,
        }

    if not integrity["passed"]:
        status = "INVALID"
        rationale = "Input, label-preservation, or cross-fit isolation failed."
    elif support["static"]["supported"]:
        status = "CONTINUE_FROZEN_MAIN"
        rationale = "The frozen static feature family passed the pilot continuation screen."
    else:
        dynamic = [
            family
            for family in ("action", "stage", "history", "combined")
            if support.get(family, {}).get("supported")
        ]
        if dynamic:
            status = "REVISE_ANALYSIS_BEFORE_CONTINUE"
            rationale = "Dynamic decision-time features passed while the frozen static family did not."
        elif max_ceiling_habs >= min_habs or max_ceiling_utility >= min_utility:
            status = "REVISE_MODEL_BEFORE_CONTINUE"
            rationale = "Optimistic candidate headroom remains, but no cross-fitted family captured it reliably."
        elif max_ceiling_habs < min_habs and max_ceiling_utility < min_utility:
            status = "FUTILITY_STOP"
            rationale = "Even optimistic candidate-class HABS and TTL headroom stayed below the practical thresholds."
        else:
            status = "INCONCLUSIVE"
            rationale = "The pilot cannot distinguish plausible benefit from futility."
    return {
        "status": status,
        "rationale": rationale,
        "family_support": support,
        "max_optimistic_habs_headroom_fraction": max_ceiling_habs,
        "max_optimistic_normalized_utility_headroom_fraction": (
            max_ceiling_utility
        ),
        "scientific_decision": False,
    }


def execute_futility_screen(
    config_path: Path,
    output_root: Path,
    command: str,
    source_paths: Iterable[Path],
) -> tuple[Path, dict[str, Any]]:
    """Execute the immutable pilot screen and archive all evidence."""
    config = load_futility_config(config_path)
    run_dir = Path(output_root) / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
    events, input_audit, input_paths = load_verified_pilot_events(config)
    result = run_futility_screen(events, config, input_audit)
    for name in ("config", "raw", "summary", "report", "hashes", "env"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    resolved = {
        **config,
        "executed_at_utc": datetime.now(UTC).isoformat(),
        "command": command,
    }
    _write_json(run_dir / "config" / "resolved.json", resolved)
    write_canonical_events(run_dir / "raw" / "pilot_events.jsonl", events)
    _write_json(run_dir / "raw" / "input_audit.json", input_audit)
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", result["decision"])
    (run_dir / "report" / "PILOT_FUTILITY_REPORT.md").write_text(
        render_futility_report(result), encoding="utf-8"
    )
    _write_json(run_dir / "env" / "environment.json", _environment())
    manifest = _write_manifest(
        run_dir,
        Path(config_path),
        tuple(source_paths),
        input_paths,
    )
    _write_json(run_dir / "hashes" / "MANIFEST.json", manifest)
    digest = _sha256(run_dir / "hashes" / "MANIFEST.json")
    (run_dir / "hashes" / "MANIFEST.json.sha256").write_text(
        f"{digest}  MANIFEST.json\n", encoding="utf-8"
    )
    return run_dir, result


def render_futility_report(result: dict[str, Any]) -> str:
    """Render a concise Chinese report from a pilot futility result."""
    dataset = result["dataset"]
    decision = result["decision"]
    lines = [
        "# E1 measured pilot 无效性筛查报告",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: academic-research-suite / experiment-agent",
        "- Origin Mode: run + validate",
        f"- Verification Status: {'ANALYZED' if result['integrity']['passed'] else 'INVALID'}",
        "- Scientific Decision: `false`",
        "",
        "## 数据与隔离",
        "",
        f"- events={dataset['events']}，programs={dataset['programs']}，"
        f"repos={dataset['repos']}，reuse gaps={dataset['reuse_events']}。",
        "- 输入仅包含 promotion 批准的三个 v3 pilot；main s00-s02 未进入分析。",
        f"- 完整性：`{result['integrity']['passed']}`。",
        "",
        "## 特征族结果",
        "",
        "| 特征族 | HABS 改善 | 95% CI | 非负 folds | shuffle q95 | p | optimistic HABS | max TTL headroom |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, row in result["families"].items():
        metrics = row["metrics"]
        ceiling = row["ceiling_habs"]
        shuffle = row["shuffle_control"]
        max_ttl = max(
            float(value["ceiling_normalized_gain_fraction"])
            for value in row["ttl"].values()
        )
        ci = metrics["habs_reduction_95ci_pct"]
        lines.append(
            f"| {family} | {metrics['habs_reduction_pct']:.3f}% | "
            f"[{ci[0]:.3f}%, {ci[1]:.3f}%] | "
            f"{row['nonnegative_outer_folds']}/5 | "
            f"{100.0 * shuffle['null_habs_reduction']['q95']:.3f}% | "
            f"{shuffle['upper_tail_p_value']:.3f} | "
            f"{100.0 * ceiling['habs_reduction_fraction']:.3f}% | "
            f"{100.0 * max_ttl:.3f}% |"
        )
    lines.extend(
        [
            "",
            "## 开发性判定",
            "",
            f"- 状态：`{decision['status']}`。",
            f"- 理由：{decision['rationale']}",
            "- 该状态用于决定是否继续采集、修订分析或暂停路线，不构成正式 E1 结论。",
            "",
            "## 解释边界",
            "",
        ]
    )
    lines.extend(f"- {item}" for item in result["claim_boundary"])
    lines.append("")
    return "\n".join(lines)


def _data_audit(events: tuple[TraceEvent, ...], config: dict[str, Any]) -> dict[str, Any]:
    reuse = tuple(event for event in events if event.outcome == "reuse")
    durations = sorted(float(event.duration_ms) for event in reuse)
    features = tuple(
        dict.fromkeys(
            feature
            for names in config["feature_families"].values()
            for feature in names
        )
    )
    coverage = {}
    for feature in features:
        values = [event.features.get(feature) for event in events]
        present = [value for value in values if value is not None]
        coverage[feature] = {
            "present": len(present),
            "missing": len(values) - len(present),
            "unique": len({json.dumps(value, sort_keys=True) for value in present}),
        }
    by_tool: dict[str, list[float]] = defaultdict(list)
    for event in reuse:
        by_tool[event.tool_name].append(float(event.duration_ms))
    tool_rows = {
        tool: {
            "events": len(values),
            "programs": len(
                {event.program_id for event in reuse if event.tool_name == tool}
            ),
            "median_ms": statistics.median(values),
            "p90_ms": _percentile(sorted(values), 0.90),
            "cv": _cv(values),
        }
        for tool, values in sorted(by_tool.items(), key=lambda item: (-len(item[1]), item[0]))
    }
    return {
        "outcomes": dict(sorted(Counter(event.outcome for event in events).items())),
        "duration_ms": {
            "median": statistics.median(durations),
            "p90": _percentile(durations, 0.90),
            "p95": _percentile(durations, 0.95),
            "min": durations[0],
            "max": durations[-1],
            "cv": _cv(durations),
        },
        "feature_coverage": coverage,
        "tools": tool_rows,
        "top_tool_event_share": max(len(values) for values in by_tool.values())
        / len(reuse),
    }


def _screen_integrity(
    events: tuple[TraceEvent, ...],
    assignments: dict[str, int],
    families: dict[str, dict[str, Any]],
    input_audit: dict[str, Any],
) -> dict[str, Any]:
    checks = {
        "promotion_reaudit_passed": bool(input_audit.get("hard_gate_passed")),
        "exact_pilot_counts": len(events) == 296
        and len({event.program_id for event in events}) == 30
        and len({event.repo for event in events}) == 12
        and sum(event.outcome == "reuse" for event in events) == 266,
        "unique_event_ids": len({event.event_id for event in events}) == len(events),
        "all_programs_assigned_once": set(assignments)
        == {event.program_id for event in events},
        "shuffle_labels_preserved": all(
            bool(row["shuffle_control"]["labels_preserved"])
            for row in families.values()
        ),
        "shuffle_has_28_permutable_programs": all(
            int(row["shuffle_control"]["permutable_programs"]) == 28
            for row in families.values()
        ),
        "all_crossfit_predictions_complete": all(
            int(row["metrics"]["events"]) == 266 for row in families.values()
        ),
    }
    return {"checks": checks, "passed": all(checks.values())}


def _ttl_diagnostics(
    events: tuple[TraceEvent, ...],
    horizons: tuple[float, ...],
    ttl_candidates: tuple[float, ...],
    benefits: tuple[float, ...],
    baseline: dict[tuple[str, float], float],
    model: dict[tuple[str, float], float],
    ceiling: dict[float, dict[tuple[str, float], float]],
) -> dict[str, Any]:
    eligible = tuple(event for event in events if event.outcome == "reuse")
    result = {}
    for benefit in benefits:
        baseline_rows = _ttl_rows(
            eligible, horizons, ttl_candidates, benefit, baseline
        )
        model_rows = _ttl_rows(eligible, horizons, ttl_candidates, benefit, model)
        ceiling_rows = _ttl_rows(
            eligible, horizons, ttl_candidates, benefit, ceiling[benefit]
        )
        baseline_utility = statistics.fmean(row["utility"] for row in baseline_rows)
        model_utility = statistics.fmean(row["utility"] for row in model_rows)
        ceiling_utility = statistics.fmean(row["utility"] for row in ceiling_rows)
        result[str(benefit)] = {
            "benefit_ms": benefit,
            "baseline_mean_utility_ms": baseline_utility,
            "model_mean_utility_ms": model_utility,
            "model_gain_ms_per_event": model_utility - baseline_utility,
            "model_normalized_gain_fraction": (
                model_utility - baseline_utility
            )
            / benefit,
            "ceiling_mean_utility_ms": ceiling_utility,
            "ceiling_gain_ms_per_event": ceiling_utility - baseline_utility,
            "ceiling_normalized_gain_fraction": (
                ceiling_utility - baseline_utility
            )
            / benefit,
            "model_ttl_disagreement_rate": statistics.fmean(
                left["ttl_ms"] != right["ttl_ms"]
                for left, right in zip(baseline_rows, model_rows, strict=True)
            ),
            "ceiling_ttl_disagreement_rate": statistics.fmean(
                left["ttl_ms"] != right["ttl_ms"]
                for left, right in zip(baseline_rows, ceiling_rows, strict=True)
            ),
            "baseline_mean_ttl_ms": statistics.fmean(
                row["ttl_ms"] for row in baseline_rows
            ),
            "model_mean_ttl_ms": statistics.fmean(
                row["ttl_ms"] for row in model_rows
            ),
            "model_zero_ttl_rate": statistics.fmean(
                row["ttl_ms"] == 0.0 for row in model_rows
            ),
        }
    return result


def _ttl_rows(
    events: tuple[TraceEvent, ...],
    horizons: tuple[float, ...],
    candidates: tuple[float, ...],
    benefit: float,
    probabilities: dict[tuple[str, float], float],
) -> list[dict[str, float]]:
    rows = []
    for event in events:
        best_ttl = 0.0
        best_expected = 0.0
        for ttl in candidates[1:]:
            probability = probabilities[(event.event_id, ttl)]
            expected = benefit * probability - ttl
            if expected > best_expected:
                best_expected = expected
                best_ttl = ttl
        utility = (
            benefit
            if best_ttl > 0.0 and float(event.duration_ms) <= best_ttl
            else 0.0
        ) - best_ttl
        rows.append({"ttl_ms": best_ttl, "utility": utility})
    return rows


def _mean_realized_utility(
    events: tuple[TraceEvent, ...],
    predictor: Callable[[TraceEvent, float], float],
    horizons: tuple[float, ...],
    benefit: float,
) -> float:
    eligible = tuple(event for event in events if event.outcome == "reuse")
    values = []
    for event in eligible:
        best_ttl = 0.0
        best_expected = 0.0
        for ttl in horizons:
            expected = benefit * predictor(event, ttl) - ttl
            if expected > best_expected:
                best_expected = expected
                best_ttl = ttl
        values.append(
            (
                benefit
                if best_ttl > 0.0 and float(event.duration_ms) <= best_ttl
                else 0.0
            )
            - best_ttl
        )
    return statistics.fmean(values)


def _repo_contributions(
    events: tuple[TraceEvent, ...],
    horizons: tuple[float, ...],
    baseline: dict[tuple[str, float], float],
    model: dict[tuple[str, float], float],
) -> dict[str, Any]:
    rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for event in events:
        if event.outcome != "reuse":
            continue
        for horizon in horizons:
            observed = float(float(event.duration_ms) <= horizon)
            base = baseline[(event.event_id, horizon)]
            conditional = model[(event.event_id, horizon)]
            rows[event.repo].append(
                ((observed - base) ** 2, (observed - conditional) ** 2)
            )
    by_repo = {}
    for repo, losses in sorted(rows.items()):
        base = statistics.fmean(left for left, _ in losses)
        conditional = statistics.fmean(right for _, right in losses)
        by_repo[repo] = {
            "events_x_horizons": len(losses),
            "baseline_habs": base,
            "model_habs": conditional,
            "habs_reduction_fraction": _reduction(base, conditional),
        }
    return {
        "positive_repos": sum(
            row["habs_reduction_fraction"] > 0.0 for row in by_repo.values()
        ),
        "repos": by_repo,
    }


def _fold_summary(
    events: tuple[TraceEvent, ...], assignments: dict[str, int], folds: int
) -> list[dict[str, int]]:
    rows = []
    for fold in range(folds):
        selected = tuple(
            event for event in events if assignments[event.program_id] == fold
        )
        rows.append(
            {
                "fold": fold,
                "events": len(selected),
                "reuse_gaps": sum(event.outcome == "reuse" for event in selected),
                "programs": len({event.program_id for event in selected}),
                "repos": len({event.repo for event in selected}),
            }
        )
    return rows


def _candidate_is_eligible(
    candidate: FeatureSplit,
    events: tuple[TraceEvent, ...],
    config: dict[str, Any],
) -> bool:
    for branch in (False, True):
        rows = tuple(event for event in events if candidate.branch(event) is branch)
        if len(rows) < int(config["min_branch_samples"]):
            return False
        if len({event.program_id for event in rows}) < int(
            config["min_branch_programs"]
        ):
            return False
        if len({event.repo for event in rows}) < int(config["min_branch_repos"]):
            return False
    return True


def _habs(
    events: tuple[TraceEvent, ...],
    predictor: Callable[[TraceEvent, float], float],
    horizons: tuple[float, ...],
) -> float:
    losses = []
    for event in events:
        if event.outcome != "reuse":
            continue
        for horizon in horizons:
            observed = float(float(event.duration_ms) <= horizon)
            probability = min(1.0, max(0.0, predictor(event, horizon)))
            losses.append((observed - probability) ** 2)
    if not losses:
        raise ValueError("HABS requires observed reuse events")
    return statistics.fmean(losses)


def _lookup_predictor(
    values: dict[tuple[str, float], float]
) -> Callable[[TraceEvent, float], float]:
    return lambda event, horizon: values[(event.event_id, float(horizon))]


def _validate_prediction_coverage(
    events: tuple[TraceEvent, ...],
    horizons: tuple[float, ...],
    predictions: dict[tuple[str, float], float],
) -> None:
    expected = {
        (event.event_id, horizon)
        for event in events
        for horizon in horizons
    }
    if set(predictions) != expected:
        raise ValueError("cross-fit prediction coverage is incomplete")


def _reduction(baseline: float, model: float) -> float:
    return (baseline - model) / baseline if baseline > 0.0 else 0.0


def _cv(values: list[float]) -> float:
    mean = statistics.fmean(values)
    return statistics.pstdev(values) / mean if mean > 0.0 else 0.0


def _percentile(values: list[float], probability: float) -> float:
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _distribution_summary(values: list[float]) -> dict[str, float]:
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


def _stable_rank(value: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _label_hash(events: Iterable[TraceEvent]) -> str:
    rows = [
        (event.event_id, event.tool_name, event.outcome, event.duration_ms)
        for event in events
    ]
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _feature_hash(events: Iterable[TraceEvent], features: tuple[str, ...]) -> str:
    rows = [
        (event.event_id, {name: event.features.get(name) for name in features})
        for event in events
    ]
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _write_manifest(
    run_dir: Path,
    config_path: Path,
    source_paths: tuple[Path, ...],
    input_paths: tuple[Path, ...],
) -> dict[str, Any]:
    outputs = sorted(
        path
        for path in run_dir.rglob("*")
        if path.is_file() and "hashes" not in path.parts
    )
    sources = tuple(dict.fromkeys((config_path, *source_paths, *input_paths)))
    return {
        "schema_version": "ml_ttl_e1_pilot_futility_manifest_v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "inputs": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in sources
        ],
        "outputs": [
            {
                "path": str(path.relative_to(run_dir)),
                "sha256": _sha256(path),
            }
            for path in outputs
        ],
    }


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "cwd": os.getcwd(),
    }


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
