"""Independent workflow holdout for capacity-aware continuation TTL policies."""

from __future__ import annotations

import concurrent.futures
import hashlib
import itertools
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

from ml_ttl.e1g_feature_value_workflow import ConditionalCIF, WorkflowEvent


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1h_workflow_holdout_config_v1"
RESULT_SCHEMA = "ml_ttl_e1h_workflow_holdout_result_v1"
EVENT_SCHEMA = "ml_ttl_e1h_workflow_event_v1"
QUERY_CLASSES = ("common", "sparse", "absent")


@dataclass(frozen=True)
class HoldoutEvent:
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
    query_pattern: str
    target_digest: str
    cache_blocks: int
    conflict_role: str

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


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E1h config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "training",
        "corpus",
        "collection",
        "benefit_curve_ms",
        "model",
        "utility",
        "statistics",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E1h config keys: {missing}")
    if config["mode"] != "confirmatory_workflow_holdout":
        raise ValueError("E1h requires confirmatory holdout mode")
    collection = config["collection"]
    if tuple(collection["workflow_types"]) != ("join", "screen", "race"):
        raise ValueError("frozen workflow feature vocabulary changed")
    if int(collection["agents_per_workflow"]) != 3:
        raise ValueError("E1h requires three agents per workflow")
    if set(collection["team_profiles"]) != {"light", "balanced", "heavy"}:
        raise ValueError("frozen team feature vocabulary changed")
    if set(collection["value_profiles"]) != {"aligned", "crossed", "uniform"}:
        raise ValueError("invalid value profiles")
    if any(
        set(mapping) != set(QUERY_CLASSES)
        for mapping in collection["value_profiles"].values()
    ):
        raise ValueError("each value profile must map all query classes")
    selected = tuple(config["model"]["selected_features"])
    if selected != (
        "workflow_type",
        "query_class",
        "scope_profile",
        "team_profile",
    ):
        raise ValueError("E1g-selected features must remain frozen")
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    if horizons != tuple(sorted(set(horizons))) or not horizons or horizons[0] <= 0:
        raise ValueError("invalid TTL horizons")
    if int(config["statistics"]["shuffle_repetitions"]) < 19:
        raise ValueError("at least 19 shuffles are required")
    if int(config["utility"]["capacity_blocks"]) <= 0:
        raise ValueError("capacity must be positive")
    return config


def ensure_corpus(config: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    spec = config["corpus"]
    root = _resolve_path(spec["root"])
    manifest_path = root / "CORPUS_MANIFEST.json"
    if root.exists():
        if not manifest_path.is_file():
            raise ValueError("existing E1h corpus has no manifest")
        manifest = _read_json(manifest_path)
        _verify_corpus(root, spec, manifest)
        return root, manifest

    root.mkdir(parents=True, exist_ok=False)
    files_dir = root / "files"
    files_dir.mkdir()
    marker_files: dict[str, list[str]] = {
        pattern: []
        for patterns in spec["query_patterns"].values()
        for pattern in patterns
    }
    files: list[dict[str, Any]] = []
    for file_index in range(int(spec["file_count"])):
        relative = f"files/part_{file_index:04d}.txt"
        path = root / relative
        present = []
        for query_class in ("common", "sparse"):
            density = float(spec["marker_file_probability"][query_class])
            for pattern in spec["query_patterns"][query_class]:
                if _stable_unit(f"{spec['seed']}:{file_index}:{pattern}") < density:
                    present.append(pattern)
                    marker_files[pattern].append(relative)
        with path.open("w", encoding="ascii", newline="\n") as handle:
            for line_index in range(int(spec["lines_per_file"])):
                digest = hashlib.sha256(
                    f"{spec['seed']}:{file_index}:{line_index}".encode("ascii")
                ).hexdigest()
                markers = " ".join(present) if line_index == 0 else ""
                handle.write(
                    f"e1h file={file_index:04d} line={line_index:04d} "
                    f"{digest} {digest[:32]} {markers}\n"
                )
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    manifest = {
        "schema_version": "ml_ttl_e1h_corpus_manifest_v1",
        "spec": spec,
        "file_count": len(files),
        "total_bytes": sum(row["bytes"] for row in files),
        "marker_files": marker_files,
        "files": files,
    }
    _write_json(manifest_path, manifest)
    _verify_corpus(root, spec, manifest)
    return root, manifest


def _verify_corpus(root: Path, spec: dict[str, Any], manifest: dict[str, Any]) -> None:
    if manifest.get("schema_version") != "ml_ttl_e1h_corpus_manifest_v1":
        raise ValueError("unsupported E1h corpus manifest")
    manifest_spec = dict(manifest.get("spec", {}))
    expected_spec = dict(spec)
    manifest_spec.pop("manifest_sha256", None)
    expected_spec.pop("manifest_sha256", None)
    if manifest_spec != expected_spec:
        raise ValueError("E1h corpus spec differs from manifest")
    if int(manifest.get("file_count", -1)) != int(spec["file_count"]):
        raise ValueError("E1h corpus file count differs")
    for row in manifest["files"]:
        path = root / row["path"]
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"E1h corpus file missing or resized: {path}")
        if _sha256(path) != row["sha256"]:
            raise ValueError(f"E1h corpus file hash differs: {path}")


def _workflow_plan(config: dict[str, Any]) -> list[dict[str, Any]]:
    collection = config["collection"]
    plan = []
    workflow_types = tuple(collection["workflow_types"])
    for workflow_type in workflow_types:
        for team_profile, raw_scopes in collection["team_profiles"].items():
            for value_profile, prefix_map in collection["value_profiles"].items():
                for replicate in range(int(collection["replicates_per_cell"])):
                    query_rotation = (
                        replicate + workflow_types.index(workflow_type)
                    ) % len(QUERY_CLASSES)
                    scope_rotation = (2 * replicate + 1) % 3
                    queries = tuple(
                        QUERY_CLASSES[(agent + query_rotation) % 3]
                        for agent in range(3)
                    )
                    scopes = tuple(
                        raw_scopes[(agent + scope_rotation) % 3]
                        for agent in range(3)
                    )
                    plan.append(
                        {
                            "workflow_type": workflow_type,
                            "team_profile": team_profile,
                            "value_profile": value_profile,
                            "replicate": replicate,
                            "queries": queries,
                            "scopes": scopes,
                            "prefixes": tuple(int(prefix_map[q]) for q in queries),
                        }
                    )
    rng = random.Random(int(collection["order_seed"]))
    rng.shuffle(plan)
    return plan


def _targets_for(
    files: tuple[Path, ...], scope: str, workflow_index: int, agent: int, config: dict[str, Any]
) -> tuple[Path, ...]:
    choices = tuple(int(value) for value in config["collection"]["target_file_counts"][scope])
    count = choices[(workflow_index + agent) % len(choices)]
    seed = int(config["collection"]["target_seed"]) + workflow_index * 17 + agent
    return tuple(sorted(random.Random(seed).sample(files, count)))


def _run_search(
    executable: str,
    targets: tuple[Path, ...],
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
        *(str(path) for path in targets),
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
        raise RuntimeError(completed.stderr.decode("utf-8", "replace")[-500:])
    match_count = 0
    for line in completed.stdout.splitlines():
        try:
            match_count += int(line.rsplit(b":", 1)[1])
        except (IndexError, ValueError) as error:
            raise RuntimeError("unexpected rg count output") from error
    return {
        "tool_start_ns": started,
        "tool_finish_ns": finished,
        "ready_ns": time.monotonic_ns(),
        "tool_wall_ms": (finished - started) / 1_000_000.0,
        "match_count": match_count,
        "output_sha256": hashlib.sha256(completed.stdout).hexdigest(),
    }


def collect_events(
    config: dict[str, Any], corpus_root: Path, manifest: dict[str, Any], progress: Any | None = None
) -> tuple[HoldoutEvent, ...]:
    executable = shutil.which(str(config["collection"]["executable"]))
    if executable is None:
        raise RuntimeError("rg executable is unavailable")
    files = tuple(corpus_root / row["path"] for row in manifest["files"])
    marker_files = {
        pattern: set(paths) for pattern, paths in manifest["marker_files"].items()
    }
    benefits = {int(k): float(v) for k, v in config["benefit_curve_ms"].items()}
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    patterns = config["corpus"]["query_patterns"]
    capacity = int(config["utility"]["capacity_blocks"])
    pressure_multiplier = float(config["utility"]["pressure_multiplier"])
    events: list[HoldoutEvent] = []
    plan = _workflow_plan(config)
    for workflow_index, item in enumerate(plan):
        workflow_id = f"e1h-workflow-{workflow_index:04d}"
        decision_ns = time.monotonic_ns()
        jobs = []
        for agent in range(3):
            query_class = item["queries"][agent]
            pattern_options = patterns[query_class]
            pattern = pattern_options[(workflow_index + agent) % len(pattern_options)]
            targets = _targets_for(
                files, item["scopes"][agent], workflow_index, agent, config
            )
            jobs.append((query_class, pattern, targets))
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            futures = [
                executor.submit(
                    _run_search,
                    executable,
                    targets,
                    pattern,
                    int(config["collection"]["rg_threads"]),
                    float(config["collection"]["timeout_seconds"]),
                )
                for _, pattern, targets in jobs
            ]
            outputs = [future.result() for future in futures]
        barrier_ns = time.monotonic_ns()
        for (_, pattern, targets), output in zip(jobs, outputs, strict=True):
            relative_targets = {path.relative_to(corpus_root).as_posix() for path in targets}
            expected = len(relative_targets & marker_files[pattern])
            if output["match_count"] != expected:
                raise RuntimeError("search result count differs from corpus manifest")
        eligible = [index for index, row in enumerate(outputs) if row["match_count"] > 0]
        winner = min(eligible, key=lambda index: outputs[index]["ready_ns"]) if eligible else None
        quorum = len(eligible) >= int(config["collection"]["join_quorum"])
        team_blocks = sum(int(tokens) // 16 for tokens in item["prefixes"])
        pressure_ratio = team_blocks / capacity
        for agent, ((query_class, pattern, targets), output) in enumerate(
            zip(jobs, outputs, strict=True)
        ):
            if item["workflow_type"] == "join" and quorum:
                next_arrival_ns, reason = barrier_ns, None
            elif item["workflow_type"] == "screen" and output["match_count"] > 0:
                next_arrival_ns, reason = int(output["ready_ns"]), None
            elif item["workflow_type"] == "race" and agent == winner:
                next_arrival_ns, reason = int(output["ready_ns"]), None
            else:
                next_arrival_ns = None
                if item["workflow_type"] == "join":
                    reason = "quorum_not_reached"
                elif output["match_count"] == 0:
                    reason = "empty_result"
                else:
                    reason = "race_loser"
            prefix = int(item["prefixes"][agent])
            cache_blocks = prefix // 16
            duration = (
                (next_arrival_ns - decision_ns) / 1_000_000.0
                if next_arrival_ns is not None
                else None
            )
            holding_cost = (
                pressure_multiplier
                * (prefix / 1024.0)
                * max(1.0, pressure_ratio)
            )
            conflict_role = "neutral"
            if item["value_profile"] == "crossed" and query_class == "common":
                conflict_role = "high_probability_low_benefit"
            elif item["value_profile"] == "crossed" and query_class == "sparse":
                conflict_role = "lower_probability_high_benefit"
            event = HoldoutEvent(
                event_id=f"{workflow_id}:agent-{agent}",
                workflow_id=workflow_id,
                workflow_index=workflow_index,
                agent_index=agent,
                workflow_type=item["workflow_type"],
                team_profile=item["team_profile"],
                context_profile=item["value_profile"],
                query_class=query_class,
                scope_profile=item["scopes"][agent],
                scope_files=len(targets),
                prefix_tokens=prefix,
                benefit_ms=benefits[prefix],
                team_prefix_blocks=team_blocks,
                pressure_ratio=pressure_ratio,
                holding_cost_rate=holding_cost,
                outcome="reuse" if next_arrival_ns is not None else "terminal",
                duration_ms=duration,
                terminal_reason=reason,
                decision_ns=decision_ns,
                tool_start_ns=int(output["tool_start_ns"]),
                tool_finish_ns=int(output["tool_finish_ns"]),
                next_arrival_ns=next_arrival_ns,
                tool_wall_ms=float(output["tool_wall_ms"]),
                match_count=int(output["match_count"]),
                output_sha256=str(output["output_sha256"]),
                query_pattern=pattern,
                target_digest=hashlib.sha256(
                    "\n".join(str(path) for path in targets).encode("utf-8")
                ).hexdigest(),
                cache_blocks=cache_blocks,
                conflict_role=conflict_role,
            )
            if event.duration_ms is not None and event.duration_ms > horizons[-1] * 10:
                raise RuntimeError("continuation duration exceeds holdout safety range")
            events.append(event)
        if progress is not None:
            progress(workflow_index + 1, len(plan))
    return tuple(events)


def load_training_events(config: dict[str, Any]) -> tuple[WorkflowEvent, ...]:
    path = _resolve_path(config["training"]["events_path"])
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        row.pop("schema_version", None)
        events.append(WorkflowEvent(**row))
    return tuple(events)


def frozen_predictions(
    training: tuple[WorkflowEvent, ...], holdout: tuple[HoldoutEvent, ...], config: dict[str, Any]
) -> dict[str, dict[tuple[str, float], float]]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    prior = float(config["model"]["prior_strength"])
    models = {
        "pooled": ConditionalCIF(training, horizons, (), prior),
        "hierarchical": ConditionalCIF(training, horizons, ("workflow_type",), prior),
        "conditional": ConditionalCIF(
            training, horizons, tuple(config["model"]["selected_features"]), prior
        ),
    }
    return {
        name: {
            (event.event_id, horizon): model.probability(event, horizon)
            for event in holdout
            for horizon in horizons
        }
        for name, model in models.items()
    }


def _arrived_by(event: HoldoutEvent, ttl_ms: float) -> int:
    return int(
        event.outcome == "reuse"
        and event.duration_ms is not None
        and event.duration_ms <= ttl_ms
    )


def _prediction_metrics(
    events: tuple[HoldoutEvent, ...], predictions: dict[str, dict[tuple[str, float], float]], config: dict[str, Any]
) -> dict[str, Any]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    result = {}
    for name, values in predictions.items():
        losses, calibration = [], []
        for horizon in horizons:
            observed = [_arrived_by(event, horizon) for event in events]
            predicted = [values[(event.event_id, horizon)] for event in events]
            losses.extend((y - p) ** 2 for y, p in zip(observed, predicted, strict=True))
            calibration.append(abs(statistics.fmean(observed) - statistics.fmean(predicted)))
        result[name] = {
            "horizon_averaged_brier": statistics.fmean(losses),
            "mean_absolute_calibration_error": statistics.fmean(calibration),
        }
    pooled = result["pooled"]["horizon_averaged_brier"]
    hierarchy = result["hierarchical"]["horizon_averaged_brier"]
    conditional = result["conditional"]["horizon_averaged_brier"]
    result["conditional"]["reduction_vs_pooled_fraction"] = (pooled - conditional) / pooled
    result["conditional"]["reduction_vs_hierarchical_fraction"] = (
        hierarchy - conditional
    ) / hierarchy
    result["conditional"]["calibration_excess_vs_hierarchical"] = (
        result["conditional"]["mean_absolute_calibration_error"]
        - result["hierarchical"]["mean_absolute_calibration_error"]
    )
    return result


def _candidate_ttls(events: tuple[HoldoutEvent, ...], config: dict[str, Any]) -> Iterable[tuple[float, ...]]:
    candidates = (0.0, *(float(value) for value in config["model"]["horizons_ms"]))
    capacity = int(config["utility"]["capacity_blocks"])
    for ttls in itertools.product(candidates, repeat=len(events)):
        if sum(event.cache_blocks for event, ttl in zip(events, ttls, strict=True) if ttl > 0) <= capacity:
            yield ttls


def _optimize(
    events: tuple[HoldoutEvent, ...],
    probabilities: dict[tuple[str, float], float] | None,
    config: dict[str, Any],
    value_mode: str,
) -> tuple[float, ...]:
    reference_benefit = float(config["utility"]["probability_only_benefit_ms"])
    reference_cost = float(config["utility"]["probability_only_cost_rate"])
    best_score, best = 0.0, (0.0,) * len(events)
    for ttls in _candidate_ttls(events, config):
        score = 0.0
        for event, ttl in zip(events, ttls, strict=True):
            if ttl <= 0:
                continue
            if value_mode == "oracle":
                score += event.benefit_ms * _arrived_by(event, ttl) - event.holding_cost_rate * ttl
            else:
                probability = 1.0 if value_mode == "benefit_only" else probabilities[(event.event_id, ttl)]
                if value_mode == "probability_only":
                    score += probability * reference_benefit - reference_cost * ttl
                else:
                    score += probability * event.benefit_ms - event.holding_cost_rate * ttl
        if score > best_score + 1e-12 or (abs(score - best_score) <= 1e-12 and ttls < best):
            best_score, best = score, ttls
    return best


def _realized(events: tuple[HoldoutEvent, ...], ttls: tuple[float, ...]) -> float:
    return sum(
        event.benefit_ms * _arrived_by(event, ttl) - event.holding_cost_rate * ttl
        for event, ttl in zip(events, ttls, strict=True)
    )


def _policy_summary(
    events: tuple[HoldoutEvent, ...], predictions: dict[str, dict[tuple[str, float], float]], config: dict[str, Any]
) -> dict[str, Any]:
    workflows: dict[str, list[HoldoutEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    policy_specs = {
        "per_tool_ecdf": (predictions["pooled"], "value"),
        "hierarchical_ecdf": (predictions["hierarchical"], "value"),
        "conditional_value": (predictions["conditional"], "value"),
        "probability_only": (predictions["conditional"], "probability_only"),
        "benefit_only": (None, "benefit_only"),
        "oracle": (None, "oracle"),
    }
    for workflow_id, raw in sorted(workflows.items()):
        group = tuple(sorted(raw, key=lambda event: event.agent_index))
        for policy, (probabilities, mode) in policy_specs.items():
            ttls = _optimize(group, probabilities, config, mode)
            rows[policy].append(
                {
                    "workflow_id": workflow_id,
                    "value_profile": group[0].context_profile,
                    "utility_ms": _realized(group, ttls),
                    "ttls_ms": list(ttls),
                    "selected_blocks": sum(
                        event.cache_blocks
                        for event, ttl in zip(group, ttls, strict=True)
                        if ttl > 0
                    ),
                    "selected_event_ids": [
                        event.event_id
                        for event, ttl in zip(group, ttls, strict=True)
                        if ttl > 0
                    ],
                }
            )
    agents = int(config["collection"]["agents_per_workflow"])
    means = {
        policy: statistics.fmean(row["utility_ms"] for row in values) / agents
        for policy, values in rows.items()
    }
    summaries = {}
    oracle_mean = means["oracle"]
    for policy, values in rows.items():
        summaries[policy] = {
            "mean_utility_ms_per_event": means[policy],
            "oracle_regret_ms_per_event": oracle_mean - means[policy],
            "mean_selected_blocks": statistics.fmean(row["selected_blocks"] for row in values),
            "zero_selection_rate": statistics.fmean(not row["selected_event_ids"] for row in values),
        }

    def comparison(left: str, right: str, profile: str | None = None) -> dict[str, Any]:
        selected = [
            (a, b)
            for a, b in zip(rows[left], rows[right], strict=True)
            if profile is None or a["value_profile"] == profile
        ]
        gains = [(a["utility_ms"] - b["utility_ms"]) / agents for a, b in selected]
        ci = _bootstrap_mean_ci(
            gains,
            int(config["statistics"]["bootstrap_resamples"]),
            int(config["statistics"]["bootstrap_seed"]) + (1 if profile else 0),
        )
        oracle_lookup = {row["workflow_id"]: row for row in rows["oracle"]}
        left_regret = statistics.fmean(
            (oracle_lookup[a["workflow_id"]]["utility_ms"] - a["utility_ms"]) / agents
            for a, _ in selected
        )
        right_regret = statistics.fmean(
            (oracle_lookup[b["workflow_id"]]["utility_ms"] - b["utility_ms"]) / agents
            for _, b in selected
        )
        return {
            "workflows": len(selected),
            "gain_ms_per_event": statistics.fmean(gains),
            "gain_95ci_ms_per_event": list(ci),
            "left_oracle_regret_ms_per_event": left_regret,
            "right_oracle_regret_ms_per_event": right_regret,
            "regret_reduction_fraction": (
                (right_regret - left_regret) / right_regret if right_regret > 0 else 0.0
            ),
            "selection_divergence_rate": statistics.fmean(
                set(a["selected_event_ids"]) != set(b["selected_event_ids"])
                for a, b in selected
            ),
        }

    comparisons = {
        "conditional_vs_probability_overall": comparison("conditional_value", "probability_only"),
        "conditional_vs_probability_crossed": comparison(
            "conditional_value", "probability_only", "crossed"
        ),
        "conditional_vs_hierarchical": comparison("conditional_value", "hierarchical_ecdf"),
    }
    return {"policies": summaries, "comparisons": comparisons, "rows": rows}


def permute_timing_features(events: tuple[HoldoutEvent, ...], seed: int) -> tuple[HoldoutEvent, ...]:
    workflows: dict[str, list[HoldoutEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    targets = sorted(workflows)
    sources = list(targets)
    random.Random(seed).shuffle(sources)
    replacements = {}
    for target_id, source_id in zip(targets, sources, strict=True):
        target_rows = sorted(workflows[target_id], key=lambda row: row.agent_index)
        source_rows = sorted(workflows[source_id], key=lambda row: row.agent_index)
        for target, source in zip(target_rows, source_rows, strict=True):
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
    training: tuple[WorkflowEvent, ...], events: tuple[HoldoutEvent, ...], observed: float, config: dict[str, Any]
) -> dict[str, Any]:
    gains = []
    repetitions = int(config["statistics"]["shuffle_repetitions"])
    seed = int(config["statistics"]["shuffle_seed"])
    for index in range(repetitions):
        shuffled = permute_timing_features(events, seed + index)
        predictions = frozen_predictions(training, shuffled, config)
        summary = _policy_summary(shuffled, predictions, config)
        gains.append(
            summary["comparisons"]["conditional_vs_hierarchical"]["gain_ms_per_event"]
        )
    ordered = sorted(gains)
    return {
        "scheme": "frozen_model_workflow_trajectory_feature_shuffle",
        "repetitions": repetitions,
        "mean_gain_ms_per_event": statistics.fmean(gains),
        "q95_gain_ms_per_event": _percentile(ordered, 0.95),
        "upper_tail_p_value": (1 + sum(value >= observed for value in gains)) / (repetitions + 1),
    }


def analyze_events(
    training: tuple[WorkflowEvent, ...], events: tuple[HoldoutEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    predictions = frozen_predictions(training, events, config)
    prediction = _prediction_metrics(events, predictions, config)
    policy = _policy_summary(events, predictions, config)
    overall = policy["comparisons"]["conditional_vs_probability_overall"]
    crossed = policy["comparisons"]["conditional_vs_probability_crossed"]
    hierarchy = policy["comparisons"]["conditional_vs_hierarchical"]
    shuffle = _shuffle_control(
        training, events, hierarchy["gain_ms_per_event"], config
    )
    integrity = _integrity(training, events, config)
    duration = _duration_summary(events)
    terminal_rate = statistics.fmean(event.outcome == "terminal" for event in events)
    gates = config["gates"]
    checks = {
        "integrity": integrity["passed"],
        "duration_separation": duration["large_small_tool_wall_ratio"] >= float(gates["large_small_tool_wall_ratio_ge"]),
        "terminal_rate": float(gates["terminal_rate_ge"]) <= terminal_rate <= float(gates["terminal_rate_le"]),
        "brier_vs_hierarchical": prediction["conditional"]["reduction_vs_hierarchical_fraction"] >= float(gates["brier_reduction_vs_hierarchical_ge"]),
        "calibration_guardrail": prediction["conditional"]["calibration_excess_vs_hierarchical"] <= float(gates["calibration_excess_vs_hierarchical_le"]),
        "overall_value_gain": overall["gain_ms_per_event"] >= float(gates["value_gain_vs_probability_ms_ge"]),
        "overall_value_ci": overall["gain_95ci_ms_per_event"][0] > float(gates["value_gain_ci_lower_gt_ms"]),
        "crossed_value_gain": crossed["gain_ms_per_event"] >= float(gates["crossed_value_gain_ms_ge"]),
        "crossed_value_ci": crossed["gain_95ci_ms_per_event"][0] > float(gates["crossed_value_ci_lower_gt_ms"]),
        "crossed_regret_reduction": crossed["regret_reduction_fraction"] >= float(gates["crossed_regret_reduction_fraction_ge"]),
        "crossed_policy_divergence": crossed["selection_divergence_rate"] >= float(gates["crossed_selection_divergence_rate_ge"]),
        "shuffle_q95": hierarchy["gain_ms_per_event"] > shuffle["q95_gain_ms_per_event"],
        "shuffle_p": shuffle["upper_tail_p_value"] <= float(gates["shuffle_upper_tail_p_le"]),
    }
    return {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": config["experiment_id"],
        "run_id": config["run_id"],
        "mode": config["mode"],
        "scientific_decision": True,
        "training": {"events": len(training), "source": config["training"]},
        "dataset": {
            "events": len(events),
            "workflows": len({event.workflow_id for event in events}),
            "outcomes": {name: sum(event.outcome == name for event in events) for name in ("reuse", "terminal")},
            "terminal_rate": terminal_rate,
        },
        "duration": duration,
        "integrity": integrity,
        "prediction": prediction,
        "utility": policy["policies"],
        "comparisons": policy["comparisons"],
        "shuffle_control": shuffle,
        "decision": {
            "status": "ADVANCE_TO_PHYSICAL_TTL_AB" if all(checks.values()) else "HOLD_AND_DIAGNOSE",
            "passed": all(checks.values()),
            "checks": checks,
            "scope": "confirmatory_local_workflow_holdout",
        },
        "claim_boundary": config["claim_boundary"],
    }


def _integrity(
    training: tuple[WorkflowEvent, ...], events: tuple[HoldoutEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    workflows: dict[str, list[HoldoutEvent]] = defaultdict(list)
    for event in events:
        workflows[event.workflow_id].append(event)
    expected_workflows = len(_workflow_plan(config))
    checks = {
        "frozen_training_count": len(training) == int(config["training"]["expected_events"]),
        "event_count": len(events) == expected_workflows * 3,
        "workflow_count": len(workflows) == expected_workflows,
        "three_agents_per_workflow": all(len(rows) == 3 for rows in workflows.values()),
        "unique_event_ids": len({event.event_id for event in events}) == len(events),
        "timestamps": all(
            event.decision_ns <= event.tool_start_ns <= event.tool_finish_ns
            and ((event.duration_ms is None) == (event.next_arrival_ns is None))
            for event in events
        ),
        "positive_tool_wall": all(event.tool_wall_ms > 0 for event in events),
        "value_conflict_coverage": all(
            {row.conflict_role for row in rows} >= {
                "high_probability_low_benefit",
                "lower_probability_high_benefit",
            }
            for rows in workflows.values()
            if rows[0].context_profile == "crossed"
        ),
        "capacity_pressure": all(
            sum(row.cache_blocks for row in rows) > int(config["utility"]["capacity_blocks"])
            for rows in workflows.values()
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def _duration_summary(events: tuple[HoldoutEvent, ...]) -> dict[str, Any]:
    profiles = {}
    for profile in ("small", "medium", "large"):
        values = sorted(event.tool_wall_ms for event in events if event.scope_profile == profile)
        profiles[profile] = {
            "events": len(values),
            "median_tool_wall_ms": statistics.median(values),
            "p90_tool_wall_ms": _percentile(values, 0.9),
        }
    reuse = sorted(event.duration_ms for event in events if event.duration_ms is not None)
    return {
        "profiles": profiles,
        "large_small_tool_wall_ratio": profiles["large"]["median_tool_wall_ms"] / profiles["small"]["median_tool_wall_ms"],
        "reuse_gap_ms": {
            "median": statistics.median(reuse),
            "p90": _percentile(reuse, 0.9),
            "max": reuse[-1],
        },
    }


def preflight(config: dict[str, Any], project_root: Path) -> dict[str, Any]:
    training_path = _resolve_path(config["training"]["events_path"])
    corpus_root = _resolve_path(config["corpus"]["root"])
    manifest_path = corpus_root / "CORPUS_MANIFEST.json"
    run_dir = project_root / "results" / "e1h" / str(config["run_id"])
    expected_workflows = len(_workflow_plan(config))
    checks = {
        "training_exists": training_path.is_file(),
        "training_hash": training_path.is_file() and _sha256(training_path) == config["training"]["events_sha256"],
        "e1g_source_hash": _sha256(_resolve_path(config["training"]["model_source_path"])) == config["training"]["model_source_sha256"],
        "corpus_exists": corpus_root.is_dir(),
        "manifest_exists": manifest_path.is_file(),
        "manifest_hash": manifest_path.is_file() and _sha256(manifest_path) == config["corpus"]["manifest_sha256"],
        "rg_available": shutil.which(str(config["collection"]["executable"])) is not None,
        "run_dir_absent": not run_dir.exists(),
        "expected_workflows": expected_workflows == 162,
        "expected_events": expected_workflows * 3 == 486,
        "no_gpu_docker_network": True,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "expected_workflows": expected_workflows,
        "expected_events": expected_workflows * 3,
        "python_executable": os.path.realpath(os.sys.executable),
    }


def execute(
    config_path: Path, output_root: Path, command: str, *, source_paths: Iterable[Path] = ()
) -> tuple[Path, dict[str, Any]]:
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"run directory already exists: {run_dir}")
    for name in ("config", "raw", "summary", "env", "hashes", "logs"):
        (run_dir / name).mkdir(parents=True, exist_ok=False)
    corpus_root, manifest = ensure_corpus(config)
    training = load_training_events(config)
    started = datetime.now(UTC)
    log_path = run_dir / "logs" / "progress.jsonl"

    def progress(index: int, total: int) -> None:
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"completed": index, "total": total}) + "\n")
        if index % 18 == 0 or index == total:
            print(f"[{index}/{total}] workflows completed", flush=True)

    events = collect_events(config, corpus_root, manifest, progress)
    result = analyze_events(training, events, config)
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
            "network_used": False,
        },
    )
    (run_dir / "logs" / "command.txt").write_text(command + "\n", encoding="utf-8")
    inputs = tuple(
        dict.fromkeys(
            (
                config_path,
                *source_paths,
                _resolve_path(config["training"]["events_path"]),
                _resolve_path(config["training"]["model_source_path"]),
                corpus_root / "CORPUS_MANIFEST.json",
            )
        )
    )
    _write_json(run_dir / "hashes" / "source_manifest.json", {str(path): _sha256(path) for path in inputs})
    manifest_hashes = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest_hashes[str(path.relative_to(run_dir))] = _sha256(path)
    _write_json(run_dir / "hashes" / "manifest.json", manifest_hashes)
    return run_dir, result


def _bootstrap_mean_ci(values: list[float], repetitions: int, seed: int) -> tuple[float, float]:
    rng = random.Random(seed)
    samples = [statistics.fmean(values[rng.randrange(len(values))] for _ in values) for _ in range(repetitions)]
    samples.sort()
    return _percentile(samples, 0.025), _percentile(samples, 0.975)


def _percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("percentile requires values")
    position = probability * (len(values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1 - weight) + values[upper] * weight


def _stable_unit(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
