"""Develop a grouped cross-fitted action-reliability gate for E1l."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


CONFIG_SCHEMA = "ml_ttl_e1l_action_reliability_config_v1"
RESULT_SCHEMA = "ml_ttl_e1l_action_reliability_result_v1"
ARTIFACT_SCHEMA = "ml_ttl_e1l_logistic_gate_v1"
CATEGORIES = {
    "workflow_type": ("join", "screen", "race"),
    "value_profile": ("aligned", "crossed", "uniform"),
    "team_profile": ("balanced", "heavy", "light"),
}
NUMERIC_FEATURES = (
    "conditional_advantage_ms",
    "conditional_runner_up_margin_ms",
    "action_l1_ms",
    "conditional_active_count",
    "per_tool_active_count",
    "conditional_total_ttl_ms",
    "conditional_max_ttl_ms",
    "pressure_ratio",
    "selected_min_cell_support",
    "selected_probability_min",
    "selected_probability_disagreement_max",
    "selected_score_inflation_ms",
    "selected_utility_uncertainty_ms",
    "selected_benefit_max_ms",
)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1l-1 config schema")
    required = {
        "experiment_id", "run_id", "mode", "inputs", "model",
        "cross_validation", "gates", "statistics", "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1l-1 config keys: {missing}")
    if config["mode"] != "nested_grouped_development":
        raise ValueError("E1l-1 mode changed")
    if int(config["cross_validation"]["outer_folds"]) < 3:
        raise ValueError("at least three outer folds are required")
    if int(config["cross_validation"]["inner_folds"]) < 3:
        raise ValueError("at least three inner folds are required")
    thresholds = [float(value) for value in config["model"]["thresholds"]]
    if thresholds != sorted(set(thresholds)):
        raise ValueError("threshold grid must be sorted and unique")
    penalties = [float(value) for value in config["model"]["l2_penalties"]]
    if any(value < 0 for value in penalties) or penalties != sorted(set(penalties)):
        raise ValueError("L2 penalty grid must be sorted, unique, and nonnegative")
    return config


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    run_dir = project_root / "results" / "e1l" / str(config["run_id"])
    checks = {"run_dir_absent": not run_dir.exists()}
    for name, item in config["inputs"]["frozen_files"].items():
        path = Path(item["path"])
        checks[f"{name}_exists"] = path.is_file()
        checks[f"{name}_hash"] = path.is_file() and _sha256(path) == item["sha256"]
    return {"passed": all(checks.values()), "checks": checks}


def load_examples(config: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    rows = _read_jsonl(Path(config["inputs"]["workflow_decisions_path"]))
    events = _read_jsonl(Path(config["inputs"]["events_path"]))
    metadata: dict[str, dict[str, Any]] = {}
    for event in events:
        existing = metadata.setdefault(
            event["workflow_id"],
            {
                "team_profile": event["team_profile"],
                "pressure_ratio": float(event["pressure_ratio"]),
                "scenario_id": str(event["workflow_id"]).split("::", 1)[0],
            },
        )
        if existing["team_profile"] != event["team_profile"]:
            raise ValueError("team profile differs within workflow")
    prediction_risk = _prediction_risk_features(config, events, rows)
    examples = []
    for row in rows:
        if not bool(row["selection_conflict"]):
            continue
        meta = metadata[row["workflow_id"]]
        conditional = tuple(float(value) for value in row["conditional_action_ms"])
        per_tool = tuple(float(value) for value in row["per_tool_action_ms"])
        fallback_gain = float(row["per_tool_utility_ms"]) - float(
            row["conditional_utility_ms"]
        )
        example = dict(row)
        example.update(meta)
        group_key = tuple(config["cross_validation"]["group_key"])
        group_values = {
            "workflow_type": row["workflow_type"],
            "value_profile": row["value_profile"],
            **meta,
        }
        example.update({
            "action_l1_ms": sum(
                abs(left - right)
                for left, right in zip(conditional, per_tool, strict=True)
            ),
            "conditional_active_count": sum(value > 0 for value in conditional),
            "per_tool_active_count": sum(value > 0 for value in per_tool),
            "conditional_total_ttl_ms": sum(conditional),
            "conditional_max_ttl_ms": max(conditional),
            "fallback_gain_ms": fallback_gain,
            "harmful_conditional": fallback_gain > 0,
            "beneficial_conditional": fallback_gain < 0,
            "scenario_id": meta["scenario_id"],
            "cv_group": "|".join(str(group_values[name]) for name in group_key),
            **prediction_risk.get(row["workflow_id"], _empty_prediction_risk()),
        })
        examples.append(example)
    return examples, len(rows) * 3


def grouped_folds(
    examples: list[dict[str, Any]], folds: int, seed: int
) -> list[list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(examples):
        groups[str(row["cv_group"])].append(index)
    if len(groups) < folds:
        raise ValueError("fewer groups than requested folds")
    rng = random.Random(seed)
    tie = {name: rng.random() for name in groups}
    stats = []
    for name, indices in groups.items():
        positive = sum(bool(examples[index]["harmful_conditional"]) for index in indices)
        stats.append((name, indices, positive, len(indices) - positive))
    stats.sort(key=lambda item: (-max(item[2], item[3]), -len(item[1]), tie[item[0]]))
    assignments: list[list[int]] = [[] for _ in range(folds)]
    fold_positive = [0] * folds
    fold_negative = [0] * folds
    target_positive = sum(item[2] for item in stats) / folds
    target_negative = sum(item[3] for item in stats) / folds
    for position, (_, indices, positive, negative) in enumerate(stats):
        if position < folds:
            selected = position
        else:
            selected = min(
                range(folds),
                key=lambda fold: (
                    (fold_positive[fold] + positive - target_positive) ** 2
                    + (fold_negative[fold] + negative - target_negative) ** 2,
                    len(assignments[fold]),
                    fold,
                ),
            )
        assignments[selected].extend(indices)
        fold_positive[selected] += positive
        fold_negative[selected] += negative
    return [sorted(values) for values in assignments]


def fit_logistic(
    examples: list[dict[str, Any]], l2_penalty: float, config: dict[str, Any]
) -> dict[str, Any]:
    if not examples:
        raise ValueError("cannot fit an empty reliability model")
    positives = sum(bool(row["harmful_conditional"]) for row in examples)
    negatives = len(examples) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("reliability training fold requires both classes")
    means = {
        name: statistics.fmean(float(row[name]) for row in examples)
        for name in NUMERIC_FEATURES
    }
    scales = {}
    for name in NUMERIC_FEATURES:
        variance = statistics.fmean(
            (float(row[name]) - means[name]) ** 2 for row in examples
        )
        scales[name] = math.sqrt(variance) if variance > 1e-12 else 1.0
    vectors = [_vector(row, means, scales) for row in examples]
    labels = [float(bool(row["harmful_conditional"])) for row in examples]
    weighting = str(config["model"].get("sample_weighting", "class_balanced"))
    if weighting == "class_balanced":
        positive_weight = len(examples) / (2.0 * positives)
        negative_weight = len(examples) / (2.0 * negatives)
        sample_weights = [
            positive_weight if label else negative_weight for label in labels
        ]
    elif weighting == "absolute_fallback_gain":
        sample_weights = [abs(float(row["fallback_gain_ms"])) for row in examples]
        if sum(sample_weights) <= 0:
            raise ValueError("utility-weighted fold has no nonzero fallback value")
    else:
        raise ValueError(f"unsupported sample weighting: {weighting}")
    weights = [0.0] * len(vectors[0])
    learning_rate = float(config["model"]["learning_rate"])
    max_steps = int(config["model"]["max_steps"])
    tolerance = float(config["model"]["tolerance"])
    normalizer = sum(sample_weights)
    completed_steps = 0
    for step in range(max_steps):
        gradient = [0.0] * len(weights)
        for vector, label, sample_weight in zip(
            vectors, labels, sample_weights, strict=True
        ):
            error = _sigmoid(_dot(weights, vector)) - label
            for index, value in enumerate(vector):
                gradient[index] += sample_weight * error * value / normalizer
        for index in range(1, len(weights)):
            gradient[index] += l2_penalty * weights[index]
        max_change = 0.0
        for index, value in enumerate(gradient):
            change = learning_rate * value
            weights[index] -= change
            max_change = max(max_change, abs(change))
        completed_steps = step + 1
        if max_change < tolerance:
            break
    return {
        "schema_version": ARTIFACT_SCHEMA,
        "l2_penalty": l2_penalty,
        "means": means,
        "scales": scales,
        "weights": weights,
        "steps": completed_steps,
        "training_examples": len(examples),
        "training_harmful": positives,
        "sample_weighting": weighting,
    }


def predict_probability(model: dict[str, Any], row: dict[str, Any]) -> float:
    return _sigmoid(
        _dot(model["weights"], _vector(row, model["means"], model["scales"]))
    )


def select_candidate(
    train: list[dict[str, Any]], config: dict[str, Any], seed: int
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    folds = grouped_folds(train, int(config["cross_validation"]["inner_folds"]), seed)
    candidates = []
    for penalty in config["model"]["l2_penalties"]:
        probabilities = [0.0] * len(train)
        for validation_indices in folds:
            validation = set(validation_indices)
            fitted = fit_logistic(
                [row for index, row in enumerate(train) if index not in validation],
                float(penalty), config,
            )
            for index in validation_indices:
                probabilities[index] = predict_probability(fitted, train[index])
        for threshold in config["model"]["thresholds"]:
            summary = _gate_summary(
                train, probabilities, float(threshold), len(train) * 3
            )
            candidates.append({
                "l2_penalty": float(penalty),
                "threshold": float(threshold),
                **summary,
            })
    feasible = [
        row for row in candidates
        if row["harmful_recall"] >= float(config["gates"]["min_harmful_recall"])
        and row["beneficial_retention"] >= float(
            config["gates"]["min_beneficial_retention"]
        )
    ]
    pool = feasible or candidates
    selected = max(
        pool,
        key=lambda row: (
            row["fallback_gain_ms_total"], row["beneficial_retention"],
            row["harmful_recall"], row["threshold"], -row["l2_penalty"],
        ),
    )
    return {
        "l2_penalty": selected["l2_penalty"],
        "threshold": selected["threshold"],
    }, candidates


def nested_oof(
    examples: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[float], list[float], list[dict[str, Any]]]:
    outer = grouped_folds(
        examples, int(config["cross_validation"]["outer_folds"]),
        int(config["cross_validation"]["outer_seed"]),
    )
    probabilities = [0.0] * len(examples)
    thresholds = [0.0] * len(examples)
    folds = []
    for fold_index, test_indices in enumerate(outer):
        test = set(test_indices)
        train = [row for index, row in enumerate(examples) if index not in test]
        choice, _ = select_candidate(
            train, config,
            int(config["cross_validation"]["inner_seed"]) + fold_index,
        )
        model = fit_logistic(train, choice["l2_penalty"], config)
        for index in test_indices:
            probabilities[index] = predict_probability(model, examples[index])
            thresholds[index] = choice["threshold"]
        folds.append({
            "fold": fold_index,
            "test_examples": len(test_indices),
            "test_groups": sorted({examples[index]["cv_group"] for index in test_indices}),
            **choice,
        })
    return probabilities, thresholds, folds


def _gate_summary(
    rows: list[dict[str, Any]], probabilities: list[float],
    threshold: float | list[float],
    event_denominator: int,
) -> dict[str, Any]:
    thresholds = (
        [float(threshold)] * len(probabilities)
        if isinstance(threshold, (int, float)) else threshold
    )
    fallbacks = [
        probability >= cutoff
        for probability, cutoff in zip(probabilities, thresholds, strict=True)
    ]
    harmful = [bool(row["harmful_conditional"]) for row in rows]
    beneficial = [bool(row["beneficial_conditional"]) for row in rows]
    harmful_count = sum(harmful)
    beneficial_count = sum(beneficial)
    gain = sum(
        float(row["fallback_gain_ms"])
        for row, fallback in zip(rows, fallbacks, strict=True) if fallback
    )
    return {
        "fallbacks": sum(fallbacks),
        "fallback_gain_ms_total": gain,
        "fallback_gain_ms_per_event": gain / event_denominator,
        "harmful_recall": (
            sum(fallback and label for fallback, label in zip(fallbacks, harmful))
            / harmful_count
        ),
        "beneficial_retention": (
            sum((not fallback) and label for fallback, label in zip(fallbacks, beneficial))
            / beneficial_count
        ),
        "harmful_count": harmful_count,
        "beneficial_count": beneficial_count,
    }


def bootstrap_gain_interval(
    rows: list[dict[str, Any]], probabilities: list[float],
    threshold: float | list[float],
    event_denominator: int, resamples: int, seed: int,
) -> list[float]:
    thresholds = (
        [float(threshold)] * len(probabilities)
        if isinstance(threshold, (int, float)) else threshold
    )
    gains = [
        float(row["fallback_gain_ms"]) if probability >= cutoff else 0.0
        for row, probability, cutoff in zip(
            rows, probabilities, thresholds, strict=True
        )
    ]
    rng = random.Random(seed)
    values = []
    workflow_count = event_denominator // 3
    population = [*gains, *([0.0] * (workflow_count - len(gains)))]
    for _ in range(resamples):
        total = sum(
            population[rng.randrange(len(population))] for _ in range(workflow_count)
        )
        values.append(total / (workflow_count * 3))
    return [_percentile(values, 0.025), _percentile(values, 0.975)]


def execute(
    config_path: Path, output_root: Path, command: str,
    *, source_paths: Iterable[Path] = (),
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    started = datetime.now(UTC)
    examples, event_denominator = load_examples(config)
    probabilities, oof_thresholds, outer_folds = nested_oof(examples, config)
    final_choice, sweep = select_candidate(
        examples, config, int(config["cross_validation"]["final_seed"])
    )
    threshold = float(final_choice["threshold"])
    oof_summary = _gate_summary(
        examples, probabilities, oof_thresholds, event_denominator
    )
    interval = bootstrap_gain_interval(
        examples, probabilities, oof_thresholds, event_denominator,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"]),
    )
    final_model = fit_logistic(examples, final_choice["l2_penalty"], config)
    final_model["threshold"] = threshold
    final_model["feature_names"] = [
        "intercept",
        *(f"{name}={value}" for name, values in CATEGORIES.items() for value in values),
        *NUMERIC_FEATURES,
    ]
    gates = {
        "positive_oof_gain": oof_summary["fallback_gain_ms_per_event"] > 0,
        "gain_ci_lower_positive": interval[0] > 0,
        "harmful_recall": oof_summary["harmful_recall"] >= float(
            config["gates"]["min_harmful_recall"]
        ),
        "beneficial_retention": oof_summary["beneficial_retention"] >= float(
            config["gates"]["min_beneficial_retention"]
        ),
    }
    statistical_pass = all(gates.values())
    allow_freeze = bool(config["gates"].get("allow_freeze", True))
    decision = {
        "passed": statistical_pass and allow_freeze, "checks": gates,
        "statistical_pass": statistical_pass,
        "freeze_allowed": allow_freeze,
        "status": (
            "FREEZE_FOR_NEW_HOLDOUT"
            if statistical_pass and allow_freeze else (
                "STATISTICAL_PASS_COVERAGE_HOLD"
                if statistical_pass else "HOLD_RELIABILITY_MODEL"
            )
        ),
        "scope": "nested_grouped_development_only",
    }
    finished = datetime.now(UTC)
    result = {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"], "run_id": config["run_id"],
        "mode": config["mode"], "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "elapsed_s": round((finished - started).total_seconds(), 6),
        "data": {
            "workflows": event_denominator // 3, "events": event_denominator,
            "selection_conflicts": len(examples),
            "cv_groups": len({row["cv_group"] for row in examples}),
            "labels": dict(sorted(Counter(
                "harmful" if row["harmful_conditional"] else (
                    "beneficial" if row["beneficial_conditional"] else "equal"
                ) for row in examples
            ).items())),
        },
        "selected": final_choice,
        "nested_oof": {**oof_summary, "gain_95_ci_ms_per_event": interval},
        "outer_folds": outer_folds,
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }
    for subdir in ("config", "raw", "summary", "model", "hashes", "logs"):
        (run_dir / subdir).mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "config" / "resolved.json", config)
    with (run_dir / "raw" / "nested_oof_predictions.jsonl").open(
        "w", encoding="utf-8"
    ) as handle:
        for row, probability, oof_threshold in zip(
            examples, probabilities, oof_thresholds, strict=True
        ):
            handle.write(json.dumps({
                "workflow_id": row["workflow_id"], "cv_group": row["cv_group"],
                "harmful_conditional": row["harmful_conditional"],
                "fallback_gain_ms": row["fallback_gain_ms"],
                "harm_probability": probability,
                "oof_threshold": oof_threshold,
                "fallback_to_per_tool": probability >= oof_threshold,
            }, sort_keys=True) + "\n")
    _write_json(run_dir / "summary" / "result.json", result)
    _write_json(run_dir / "summary" / "decision.json", decision)
    _write_json(run_dir / "summary" / "candidate_sweep.json", sweep)
    _write_json(run_dir / "model" / "frozen_gate.json", final_model)
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    frozen = tuple(
        Path(item["path"]) for item in config["inputs"]["frozen_files"].values()
    )
    sources = tuple(dict.fromkeys((config_path, *source_paths, *frozen)))
    _write_json(
        run_dir / "hashes" / "source_manifest.json",
        {str(path): _sha256(path) for path in sources},
    )
    manifest = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest)
    return run_dir, result


def _vector(
    row: dict[str, Any], means: dict[str, float], scales: dict[str, float]
) -> list[float]:
    values = [1.0]
    for name, categories in CATEGORIES.items():
        current = str(row[name])
        if current not in categories:
            raise ValueError(f"unknown {name}: {current}")
        values.extend(float(current == category) for category in categories)
    values.extend(
        (float(row[name]) - float(means[name])) / float(scales[name])
        for name in NUMERIC_FEATURES
    )
    return values


def _prediction_risk_features(
    config: dict[str, Any], event_rows: list[dict[str, Any]],
    decision_rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    training_path = config["inputs"].get("training_events_path")
    collection_config_path = config["inputs"].get("collection_config_path")
    if training_path is None or collection_config_path is None:
        return {}
    from ml_ttl.e1g_feature_value_workflow import ConditionalCIF, WorkflowEvent
    from ml_ttl.e1h_workflow_holdout import HoldoutEvent, frozen_predictions

    collection = json.loads(Path(collection_config_path).read_text(encoding="utf-8"))
    training = []
    for source in _read_jsonl(Path(training_path)):
        source.pop("schema_version", None)
        training.append(WorkflowEvent(**source))
    holdout = []
    for source in event_rows:
        source = dict(source)
        source.pop("schema_version", None)
        holdout.append(HoldoutEvent(**source))
    predictions = frozen_predictions(tuple(training), tuple(holdout), collection)
    horizons = tuple(float(value) for value in collection["model"]["horizons_ms"])
    selected_features = tuple(collection["model"]["selected_features"])
    conditional_model = ConditionalCIF(
        tuple(training), horizons, selected_features,
        float(collection["model"]["prior_strength"]),
    )
    events_by_workflow: dict[str, list[Any]] = defaultdict(list)
    for event in holdout:
        events_by_workflow[event.workflow_id].append(event)
    result = {}
    for row in decision_rows:
        group = sorted(
            events_by_workflow[row["workflow_id"]], key=lambda event: event.agent_index
        )
        probabilities = []
        disagreements = []
        supports = []
        inflation = 0.0
        variance = 0.0
        benefits = []
        for event, ttl in zip(
            group, row["conditional_action_ms"], strict=True
        ):
            ttl = float(ttl)
            if ttl <= 0:
                continue
            conditional = predictions["conditional"][(event.event_id, ttl)]
            pooled = predictions["pooled"][(event.event_id, ttl)]
            probabilities.append(conditional)
            disagreements.append(abs(conditional - pooled))
            inflation += (conditional - pooled) * float(event.benefit_ms)
            variance += conditional * (1.0 - conditional) * float(event.benefit_ms) ** 2
            benefits.append(float(event.benefit_ms))
            values = event.features()
            key = tuple(values[name] for name in selected_features)
            cell = conditional_model.levels[-1].get(key)
            supports.append(int(cell[0]) if cell is not None else 0)
        result[row["workflow_id"]] = {
            "selected_min_cell_support": float(min(supports, default=0)),
            "selected_probability_min": min(probabilities, default=0.0),
            "selected_probability_disagreement_max": max(disagreements, default=0.0),
            "selected_score_inflation_ms": inflation,
            "selected_utility_uncertainty_ms": math.sqrt(variance),
            "selected_benefit_max_ms": max(benefits, default=0.0),
        }
    return result


def _empty_prediction_risk() -> dict[str, float]:
    return {
        "selected_min_cell_support": 0.0,
        "selected_probability_min": 0.0,
        "selected_probability_disagreement_max": 0.0,
        "selected_score_inflation_ms": 0.0,
        "selected_utility_uncertainty_ms": 0.0,
        "selected_benefit_max_ms": 0.0,
    }


def _sigmoid(value: float) -> float:
    if value >= 0:
        exponent = math.exp(-value)
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
