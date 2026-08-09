"""Controlled real-search experiment for selective ML-TTL activation."""

from __future__ import annotations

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
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from ml_ttl.e0a_probe import paper_utility_ms


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e0c_config_v1"
RESULT_SCHEMA = "ml_ttl_e0c_result_v1"
ProgressCallback = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class SearchEvent:
    """One measured search-to-continuation interval."""

    event_id: str
    block_id: str
    block_index: int
    order_in_block: int
    split: str
    tool_name: str
    true_scope: str
    observed_scope: str
    scope_files: int
    continuation_gap_ms: float
    tool_wall_ms: float
    client_overhead_ms: float
    departure_ns: int
    tool_finish_ns: int
    next_arrival_ns: int
    match_count: int
    output_sha256: str


def load_config(path: Path) -> dict[str, Any]:
    """Load and fail-closed validate an E0c configuration."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported E0c config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "question",
        "corpus",
        "collection",
        "feature_availability",
        "decision",
        "gate",
        "statistics",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing E0c config keys: {missing}")
    if config["mode"] not in {"smoke", "main"}:
        raise ValueError("E0c mode must be smoke or main")
    run_id = str(config["run_id"])
    if not run_id or not all(
        character.isalnum() or character in "_-" for character in run_id
    ):
        raise ValueError("run_id contains unsupported characters")
    profiles = config["corpus"]["profiles"]
    if tuple(profiles) != ("small", "medium", "large"):
        raise ValueError("corpus profiles must be ordered small, medium, large")
    counts = [int(value) for value in profiles.values()]
    if counts[0] <= 0 or counts != sorted(set(counts)):
        raise ValueError("profile file counts must be positive and increasing")
    collection = config["collection"]
    blocks = int(collection["measured_blocks"])
    if blocks < 10 or int(collection["warmup_blocks"]) < 0:
        raise ValueError("E0c requires at least ten measured blocks")
    train_fraction = float(collection["train_fraction"])
    validation_fraction = float(collection["validation_fraction"])
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between zero and one")
    if not 0.0 < validation_fraction < 1.0 - train_fraction:
        raise ValueError("validation_fraction leaves no test split")
    keep = tuple(
        float(value)
        for value in config["feature_availability"]["keep_probabilities"]
    )
    if not keep or keep != tuple(sorted(set(keep), reverse=True)):
        raise ValueError("keep probabilities must be unique and descending")
    if keep[0] != 1.0 or keep[-1] != 0.0:
        raise ValueError("keep probabilities must include one and zero")
    quantiles = tuple(float(value) for value in config["decision"]["candidate_quantiles"])
    if not quantiles or quantiles != tuple(sorted(set(quantiles))):
        raise ValueError("candidate quantiles must be sorted and unique")
    if quantiles[0] <= 0.0 or quantiles[-1] != 1.0:
        raise ValueError("candidate quantiles must lie in (0, 1] and include one")
    decision = config["decision"]
    if float(decision["primary_keep_probability"]) not in keep:
        raise ValueError("primary keep probability is absent from scan")
    benefits = tuple(float(value) for value in decision["benefit_median_multipliers"])
    pressures = tuple(float(value) for value in decision["pressure_cost_multipliers"])
    if any(value <= 0.0 for value in (*benefits, *pressures)):
        raise ValueError("benefit and pressure multipliers must be positive")
    if float(decision["primary_benefit_multiplier"]) not in benefits:
        raise ValueError("primary benefit multiplier is absent from scan")
    if float(decision["primary_pressure_cost_multiplier"]) not in pressures:
        raise ValueError("primary pressure multiplier is absent from scan")
    gate = config["gate"]
    statistic = str(gate.get("selection_statistic", "per_scope_max_gain"))
    if statistic not in {"per_scope_max_gain", "coverage_weighted_policy_gain"}:
        raise ValueError("unsupported E0c gate selection statistic")
    calibration = int(gate["calibration_permutations"])
    evaluation = int(gate["evaluation_permutations"])
    if calibration < 19 or evaluation < 19:
        raise ValueError("E0c requires at least 19 permutations per phase")
    alpha = float(gate["alpha"])
    if not 0.0 < alpha < 0.5:
        raise ValueError("gate alpha must be between zero and 0.5")
    return config


def ensure_corpus(config: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    """Create or verify the deterministic local search corpus."""
    spec = config["corpus"]
    root = _resolve_path(spec["root"])
    manifest_path = root / "CORPUS_MANIFEST.json"
    if root.exists():
        if not manifest_path.is_file():
            raise ValueError("existing E0c corpus has no manifest")
        manifest = _read_json(manifest_path)
        _verify_corpus(root, spec, manifest)
        return root, manifest

    root.mkdir(parents=True, exist_ok=False)
    files: list[dict[str, Any]] = []
    try:
        for profile, raw_count in spec["profiles"].items():
            profile_dir = root / profile
            profile_dir.mkdir()
            for file_index in range(int(raw_count)):
                path = profile_dir / f"part_{file_index:04d}.txt"
                with path.open("w", encoding="ascii", newline="\n") as handle:
                    for line_index in range(int(spec["lines_per_file"])):
                        handle.write(_corpus_line(spec, profile, file_index, line_index))
                files.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": _sha256(path),
                    }
                )
        manifest = {
            "schema_version": "ml_ttl_e0c_corpus_manifest_v1",
            "spec": spec,
            "file_count": len(files),
            "total_bytes": sum(int(item["bytes"]) for item in files),
            "files": files,
        }
        _write_json(manifest_path, manifest)
        _verify_corpus(root, spec, manifest)
        return root, manifest
    except Exception:
        # Preserve partial construction for diagnosis; a retry must use a new root.
        raise


def collect_events(
    config: dict[str, Any],
    corpus_root: Path,
    progress: ProgressCallback | None = None,
) -> tuple[SearchEvent, ...]:
    """Execute measured rg calls and emit continuation-gap events."""
    collection = config["collection"]
    executable = shutil.which(str(collection["executable"]))
    if executable is None:
        raise RuntimeError(f"search executable not found: {collection['executable']}")
    profiles = tuple(config["corpus"]["profiles"])
    warmup_blocks = int(collection["warmup_blocks"])
    measured_blocks = int(collection["measured_blocks"])
    total_blocks = warmup_blocks + measured_blocks
    events: list[SearchEvent] = []
    for physical_block in range(total_blocks):
        measured_index = physical_block - warmup_blocks
        rng = random.Random(int(collection["order_seed"]) + physical_block)
        order = list(profiles)
        rng.shuffle(order)
        for order_index, profile in enumerate(order):
            measurement = _run_search(
                executable,
                corpus_root / profile,
                str(config["corpus"]["pattern"]),
                int(collection["threads"]),
                float(collection["timeout_seconds"]),
            )
            if physical_block < warmup_blocks:
                continue
            split = _split_for_block(measured_index, measured_blocks, collection)
            event_id = f"block_{measured_index:03d}:{profile}"
            events.append(
                SearchEvent(
                    event_id=event_id,
                    block_id=f"block_{measured_index:03d}",
                    block_index=measured_index,
                    order_in_block=order_index,
                    split=split,
                    tool_name=str(collection["tool_name"]),
                    true_scope=profile,
                    observed_scope=profile,
                    scope_files=int(config["corpus"]["profiles"][profile]),
                    **measurement,
                )
            )
        if progress is not None:
            progress(
                "collection_block_completed",
                {
                    "index": physical_block + 1,
                    "total": total_blocks,
                    "warmup": physical_block < warmup_blocks,
                },
            )
    return tuple(events)


def apply_feature_availability(
    events: Iterable[SearchEvent],
    keep_probability: float,
    seed: int,
    unknown_label: str = "unknown",
) -> tuple[SearchEvent, ...]:
    """Apply a deterministic nested missing-feature mask."""
    if not 0.0 <= keep_probability <= 1.0:
        raise ValueError("keep probability must lie in [0, 1]")
    rows = []
    for event in events:
        value = _stable_uniform(event.event_id, seed)
        observed = event.true_scope if value < keep_probability else unknown_label
        rows.append(replace(event, observed_scope=observed))
    return tuple(rows)


def permute_scope_labels(
    events: Iterable[SearchEvent], seed: int, unknown_label: str = "unknown"
) -> tuple[SearchEvent, ...]:
    """Shuffle available scope labels within complete blocks and splits."""
    rng = random.Random(seed)
    rows = list(events)
    by_block: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, event in enumerate(rows):
        if event.observed_scope != unknown_label:
            by_block[(event.split, event.block_id)].append(index)
    for indices in by_block.values():
        labels = [rows[index].observed_scope for index in indices]
        rng.shuffle(labels)
        for index, label in zip(indices, labels, strict=True):
            rows[index] = replace(rows[index], observed_scope=label)
    return tuple(rows)


def analyze_events(
    events: tuple[SearchEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    """Run the frozen availability, pressure, and selective-gate analyses."""
    _validate_collected_events(events, config)
    decision = config["decision"]
    train = tuple(event for event in events if event.split == "train")
    training_median_ms = statistics.median(
        event.continuation_gap_ms for event in train
    )
    candidates = _candidate_ttls(
        tuple(event.continuation_gap_ms for event in train),
        tuple(float(value) for value in decision["candidate_quantiles"]),
    )
    scenarios = []
    for keep_probability in config["feature_availability"]["keep_probabilities"]:
        available = apply_feature_availability(
            events,
            float(keep_probability),
            int(config["feature_availability"]["mask_seed"]),
            str(config["feature_availability"]["unknown_label"]),
        )
        for benefit_multiplier in decision["benefit_median_multipliers"]:
            benefit_ms = training_median_ms * float(benefit_multiplier)
            for pressure_multiplier in decision["pressure_cost_multipliers"]:
                scenarios.append(
                    _analyze_context(
                        available,
                        config,
                        candidates,
                        benefit_ms,
                        float(benefit_multiplier),
                        float(pressure_multiplier),
                        float(keep_probability),
                    )
                )
    duration = _duration_summary(events, config)
    integrity = _integrity(events, config, candidates)
    decision_result = _evaluate_decision(
        scenarios, duration, integrity, config
    )
    return {
        "schema_version": RESULT_SCHEMA,
        "experiment_id": str(config["experiment_id"]),
        "run_id": str(config["run_id"]),
        "mode": str(config["mode"]),
        "question": str(config["question"]),
        "training_median_gap_ms": training_median_ms,
        "candidate_ttls_ms": list(candidates),
        "duration": duration,
        "integrity": integrity,
        "scenarios": scenarios,
        "decision": decision_result,
        "claim_boundary": " ".join(str(value) for value in config["claim_boundary"]),
    }


def execute_experiment(
    config_path: Path,
    output_root: Path,
    command: str,
    source_paths: tuple[Path, ...] = (),
) -> tuple[Path, dict[str, Any]]:
    """Collect, analyze, and archive an immutable E0c run."""
    config = load_config(config_path)
    run_dir = Path(output_root) / str(config["run_id"])
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config", "raw", "summary", "report", "hashes", "logs", "env"):
        (run_dir / name).mkdir()
    started_at = _utc_now()
    _write_json(run_dir / "config" / "resolved.json", config)
    _write_json(run_dir / "status.json", {"status": "RUNNING", "started_at": started_at})
    log_path = run_dir / "logs" / "progress.log"

    def progress(event: str, payload: dict[str, Any]) -> None:
        record = {"timestamp": _utc_now(), "event": event, **payload}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(
            f"[{payload.get('index', 0)}/{payload.get('total', 0)}] {event}",
            flush=True,
        )

    try:
        corpus_root, corpus_manifest = ensure_corpus(config)
        events = collect_events(config, corpus_root, progress)
        _write_events(run_dir / "raw" / "events.jsonl", events)
        result = analyze_events(events, config)
        result["corpus"] = {
            "root": str(corpus_root),
            "manifest_path": str(corpus_root / "CORPUS_MANIFEST.json"),
            "manifest_sha256": _sha256(corpus_root / "CORPUS_MANIFEST.json"),
            "file_count": int(corpus_manifest["file_count"]),
            "total_bytes": int(corpus_manifest["total_bytes"]),
        }
        _write_json(run_dir / "summary" / "result.json", result)
        _write_json(run_dir / "summary" / "decision.json", result["decision"])
        (run_dir / "report" / "E0C_REPORT.md").write_text(
            render_report(result, command), encoding="utf-8"
        )
        _write_json(run_dir / "env" / "environment.json", _environment(config))
        _write_json(
            run_dir / "status.json",
            {
                "status": "COMPLETED",
                "started_at": started_at,
                "completed_at": _utc_now(),
                "decision": result["decision"]["status"],
            },
        )
        inputs = tuple(dict.fromkeys((Path(config_path), *source_paths, corpus_root / "CORPUS_MANIFEST.json")))
        _write_manifest(run_dir, inputs, command)
        return run_dir, result
    except Exception as error:
        _write_json(
            run_dir / "status.json",
            {
                "status": "FAILED",
                "started_at": started_at,
                "failed_at": _utc_now(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise


def render_report(result: dict[str, Any], command: str) -> str:
    """Render a compact E0c Markdown report."""
    primary = _primary_scenario(result["scenarios"], result["decision"]["primary_context"])
    lines = [
        "# E0c 真实本地 Search 选择性 ML-TTL 报告",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: academic-research-suite / experiment-agent",
        "- Origin Mode: run",
        f"- Origin Date: {datetime.now(UTC).date().isoformat()}",
        "- Verification Status: ANALYZED",
        f"- Scientific Decision: `{result['decision']['scientific_decision']}`",
        f"- Run ID: `{result['run_id']}`",
        "",
        "## 判定",
        "",
        f"- Status: `{result['decision']['status']}`",
        f"- Events: `{result['integrity']['events']}`; blocks: `{result['integrity']['blocks']}`.",
        f"- large/small median gap ratio: `{result['duration']['large_small_median_ratio']:.3f}`.",
        "",
        "## 主上下文",
        "",
        "| keep | B factor | pressure | selective gain | 95% CI | normalized | oracle headroom | capture | coverage | null activation |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| {primary['keep_probability']:.2f} | {primary['benefit_multiplier']:.2f} | "
            f"{primary['pressure_cost_multiplier']:.2f} | {primary['selective_gain_ms']:.4f} | "
            f"[{primary['selective_gain_95ci_ms'][0]:.4f}, {primary['selective_gain_95ci_ms'][1]:.4f}] | "
            f"{primary['selective_gain_normalized']:.3%} | "
            f"{primary['oracle_headroom_normalized']:.3%} | "
            f"{_format_optional_pct(primary['headroom_capture_fraction'])} | "
            f"{primary['gate_coverage']:.3%} | {primary['null_activation_rate']:.3%} |"
        ),
        "",
        f"- Selected scopes: `{primary['selected_scopes']}`.",
        f"- Baseline TTL: `{primary['baseline_ttl_ms']:.4f} ms`.",
        f"- Conditional TTLs: `{primary['conditional_ttls_ms']}`.",
        "",
        "## Keep Probability 扫描（主 B/pressure）",
        "",
        "| keep | selective gain | normalized | coverage | selected scopes |",
        "|---:|---:|---:|---:|---|",
    ]
    context = result["decision"]["primary_context"]
    rows = sorted(
        (
            item
            for item in result["scenarios"]
            if math.isclose(item["benefit_multiplier"], context["benefit_multiplier"])
            and math.isclose(item["pressure_cost_multiplier"], context["pressure_cost_multiplier"])
        ),
        key=lambda item: item["keep_probability"],
        reverse=True,
    )
    for item in rows:
        lines.append(
            f"| {item['keep_probability']:.2f} | {item['selective_gain_ms']:.4f} | "
            f"{item['selective_gain_normalized']:.3%} | {item['gate_coverage']:.3%} | "
            f"`{item['selected_scopes']}` |"
        )
    lines.extend(["", "## Checks", ""])
    for name, passed in result["decision"]["checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            "```bash",
            command,
            "```",
            "",
            "## Claim Boundary",
            "",
            result["claim_boundary"],
            "",
        ]
    )
    return "\n".join(lines)


def _analyze_context(
    events: tuple[SearchEvent, ...],
    config: dict[str, Any],
    candidates: tuple[float, ...],
    benefit_ms: float,
    benefit_multiplier: float,
    pressure: float,
    keep_probability: float,
) -> dict[str, Any]:
    profiles = tuple(config["corpus"]["profiles"])
    unknown = str(config["feature_availability"]["unknown_label"])
    gate_config = config["gate"]
    baseline_ttl = _select_ttl(
        [event.continuation_gap_ms for event in events if event.split == "train"],
        candidates,
        benefit_ms,
        pressure,
    )
    conditional = _conditional_ttls(events, profiles, candidates, benefit_ms, pressure, config)
    calibration_maxima = []
    base_seed = int(gate_config["seed"])
    calibration_repetitions = int(gate_config["calibration_permutations"])
    for index in range(calibration_repetitions):
        permuted = permute_scope_labels(events, base_seed + index, unknown)
        ttls = _conditional_ttls(permuted, profiles, candidates, benefit_ms, pressure, config)
        gains = _validation_scope_gains(
            permuted, profiles, baseline_ttl, ttls, benefit_ms, pressure, config
        )
        calibration_maxima.append(
            _selection_candidate(
                permuted,
                profiles,
                baseline_ttl,
                ttls,
                gains,
                benefit_ms,
                pressure,
                config,
            )[0]
        )
    threshold = max(
        0.0,
        _quantile(
            sorted(calibration_maxima),
            1.0 - float(gate_config["alpha"]),
        ),
    )
    observed_gains = _validation_scope_gains(
        events, profiles, baseline_ttl, conditional, benefit_ms, pressure, config
    )
    observed_selection_gain, observed_candidate_scopes = _selection_candidate(
        events,
        profiles,
        baseline_ttl,
        conditional,
        observed_gains,
        benefit_ms,
        pressure,
        config,
    )
    selection_statistic = str(
        gate_config.get("selection_statistic", "per_scope_max_gain")
    )
    if selection_statistic == "per_scope_max_gain":
        selected = tuple(
            profile
            for profile in observed_candidate_scopes
            if observed_gains[profile] > threshold
        )
    else:
        selected = (
            observed_candidate_scopes
            if observed_selection_gain > threshold
            else ()
        )
    adjusted_p_value = (
        1
        + sum(value >= observed_selection_gain for value in calibration_maxima)
    ) / (calibration_repetitions + 1)
    test = tuple(event for event in events if event.split == "test")
    baseline_ttls = {event.event_id: baseline_ttl for event in test}
    ungated_ttls = {
        event.event_id: (
            conditional.get(event.observed_scope, baseline_ttl)
            if event.observed_scope != unknown
            else baseline_ttl
        )
        for event in test
    }
    selective_ttls = {
        event.event_id: (
            conditional.get(event.observed_scope, baseline_ttl)
            if event.observed_scope in selected
            else baseline_ttl
        )
        for event in test
    }
    oracle_ttls = _test_selected_oracle_ttls(
        test, profiles, candidates, baseline_ttl, benefit_ms, pressure, config
    )
    baseline_utility = _mean_utility(test, baseline_ttls, benefit_ms, pressure)
    ungated_utility = _mean_utility(test, ungated_ttls, benefit_ms, pressure)
    selective_utility = _mean_utility(test, selective_ttls, benefit_ms, pressure)
    oracle_utility = _mean_utility(test, oracle_ttls, benefit_ms, pressure)
    block_gains = _block_gain_values(
        test, selective_ttls, baseline_ttls, benefit_ms, pressure
    )
    ci = _bootstrap_mean_ci(
        block_gains,
        int(config["statistics"]["bootstrap_resamples"]),
        int(config["statistics"]["bootstrap_seed"])
        + int(round(keep_probability * 1000))
        + int(round(benefit_multiplier * 100))
        + int(round(pressure * 10)),
    )
    evaluation_repetitions = int(gate_config["evaluation_permutations"])
    evaluation_seed = base_seed + calibration_repetitions + 1_000_000
    null_activations = 0
    null_test_gains = []
    for index in range(evaluation_repetitions):
        permuted = permute_scope_labels(events, evaluation_seed + index, unknown)
        null_ttls = _conditional_ttls(
            permuted, profiles, candidates, benefit_ms, pressure, config
        )
        null_gains = _validation_scope_gains(
            permuted, profiles, baseline_ttl, null_ttls, benefit_ms, pressure, config
        )
        null_selection_gain, null_candidate_scopes = _selection_candidate(
            permuted,
            profiles,
            baseline_ttl,
            null_ttls,
            null_gains,
            benefit_ms,
            pressure,
            config,
        )
        if selection_statistic == "per_scope_max_gain":
            null_selected = tuple(
                profile
                for profile in null_candidate_scopes
                if null_gains[profile] > threshold
            )
        else:
            null_selected = (
                null_candidate_scopes if null_selection_gain > threshold else ()
            )
        null_activations += bool(null_selected)
        permuted_test = tuple(event for event in permuted if event.split == "test")
        null_policy = {
            event.event_id: (
                null_ttls.get(event.observed_scope, baseline_ttl)
                if event.observed_scope in null_selected
                else baseline_ttl
            )
            for event in permuted_test
        }
        null_test_gains.append(
            _mean_utility(permuted_test, null_policy, benefit_ms, pressure)
            - _mean_utility(permuted_test, baseline_ttls, benefit_ms, pressure)
        )
    oracle_headroom = oracle_utility - baseline_utility
    selective_gain = selective_utility - baseline_utility
    unknown_exact = all(
        selective_ttls[event.event_id] == baseline_ttl
        for event in test
        if event.observed_scope == unknown
    )
    return {
        "keep_probability": keep_probability,
        "benefit_multiplier": benefit_multiplier,
        "benefit_ms": benefit_ms,
        "pressure_cost_multiplier": pressure,
        "baseline_ttl_ms": baseline_ttl,
        "conditional_ttls_ms": conditional,
        "selected_scopes": list(selected),
        "validation_scope_gain_ms": observed_gains,
        "validation_policy_gain_ms": observed_selection_gain,
        "candidate_scopes": list(observed_candidate_scopes),
        "selection_threshold_ms": threshold,
        "selection_adjusted_p_value": adjusted_p_value,
        "baseline_utility_ms": baseline_utility,
        "ungated_utility_ms": ungated_utility,
        "ungated_gain_ms": ungated_utility - baseline_utility,
        "selective_utility_ms": selective_utility,
        "selective_gain_ms": selective_gain,
        "selective_gain_95ci_ms": list(ci),
        "selective_gain_normalized": selective_gain / benefit_ms,
        "oracle_utility_ms": oracle_utility,
        "oracle_headroom_ms": oracle_headroom,
        "oracle_headroom_normalized": oracle_headroom / benefit_ms,
        "headroom_capture_fraction": (
            selective_gain / oracle_headroom if oracle_headroom > 1e-12 else None
        ),
        "gate_coverage": sum(
            event.observed_scope in selected for event in test
        )
        / len(test),
        "ttl_disagreement_rate": sum(
            selective_ttls[event.event_id] != baseline_ttl for event in test
        )
        / len(test),
        "unknown_events": sum(event.observed_scope == unknown for event in test),
        "unknown_exact_fallback": unknown_exact,
        "null_activation_rate": null_activations / evaluation_repetitions,
        "null_test_gain_ms": _distribution_summary(null_test_gains),
        "permutation": {
            "scheme": "available_scope_labels_within_complete_block",
            "selection_statistic": str(
                gate_config.get("selection_statistic", "per_scope_max_gain")
            ),
            "alpha": float(gate_config["alpha"]),
            "calibration_repetitions": calibration_repetitions,
            "evaluation_repetitions": evaluation_repetitions,
            "calibration_seed_start": base_seed,
            "evaluation_seed_start": evaluation_seed,
            "seed_sets_disjoint": True,
        },
    }


def _selection_candidate(
    events: tuple[SearchEvent, ...],
    profiles: tuple[str, ...],
    baseline_ttl: float,
    conditional_ttls: dict[str, float],
    scope_gains: dict[str, float],
    benefit_ms: float,
    pressure: float,
    config: dict[str, Any],
) -> tuple[float, tuple[str, ...]]:
    """Return the best validation-time gate candidate and its statistic."""
    statistic = str(
        config["gate"].get("selection_statistic", "per_scope_max_gain")
    )
    eligible = tuple(
        profile
        for profile in profiles
        if profile in scope_gains
        and conditional_ttls.get(profile, baseline_ttl) != baseline_ttl
    )
    if not eligible:
        return 0.0, ()
    if statistic == "per_scope_max_gain":
        return max(scope_gains[item] for item in eligible), eligible
    if statistic != "coverage_weighted_policy_gain":
        raise ValueError("unsupported E0c gate selection statistic")
    validation = tuple(event for event in events if event.split == "validation")
    candidates: list[tuple[float, tuple[str, ...]]] = [(0.0, ())]
    for count in range(1, len(eligible) + 1):
        for subset in itertools.combinations(eligible, count):
            gain = statistics.fmean(
                _utility(
                    event.continuation_gap_ms,
                    conditional_ttls.get(event.observed_scope, baseline_ttl)
                    if event.observed_scope in subset
                    else baseline_ttl,
                    benefit_ms,
                    pressure,
                )
                - _utility(
                    event.continuation_gap_ms,
                    baseline_ttl,
                    benefit_ms,
                    pressure,
                )
                for event in validation
            )
            candidates.append((gain, subset))
    return max(candidates, key=lambda item: (item[0], -len(item[1]), item[1]))


def _conditional_ttls(
    events: tuple[SearchEvent, ...],
    profiles: tuple[str, ...],
    candidates: tuple[float, ...],
    benefit_ms: float,
    pressure: float,
    config: dict[str, Any],
) -> dict[str, float]:
    minimum = int(config["gate"]["min_train_events_per_scope"])
    train = tuple(event for event in events if event.split == "train")
    result = {}
    for profile in profiles:
        durations = [
            event.continuation_gap_ms
            for event in train
            if event.observed_scope == profile
        ]
        if len(durations) >= minimum:
            result[profile] = _select_ttl(
                durations, candidates, benefit_ms, pressure
            )
    return result


def _validation_scope_gains(
    events: tuple[SearchEvent, ...],
    profiles: tuple[str, ...],
    baseline_ttl: float,
    conditional_ttls: dict[str, float],
    benefit_ms: float,
    pressure: float,
    config: dict[str, Any],
) -> dict[str, float]:
    minimum = int(config["gate"]["min_validation_events_per_scope"])
    result = {}
    for profile in profiles:
        rows = [
            event
            for event in events
            if event.split == "validation" and event.observed_scope == profile
        ]
        if len(rows) < minimum or profile not in conditional_ttls:
            continue
        ttl = conditional_ttls[profile]
        result[profile] = statistics.fmean(
            _utility(event.continuation_gap_ms, ttl, benefit_ms, pressure)
            - _utility(
                event.continuation_gap_ms, baseline_ttl, benefit_ms, pressure
            )
            for event in rows
        )
    return result


def _test_selected_oracle_ttls(
    test: tuple[SearchEvent, ...],
    profiles: tuple[str, ...],
    candidates: tuple[float, ...],
    baseline_ttl: float,
    benefit_ms: float,
    pressure: float,
    config: dict[str, Any],
) -> dict[str, float]:
    unknown = str(config["feature_availability"]["unknown_label"])
    best_by_profile = {}
    for profile in profiles:
        durations = [
            event.continuation_gap_ms
            for event in test
            if event.observed_scope == profile
        ]
        if durations:
            candidate = _select_ttl(durations, candidates, benefit_ms, pressure)
            baseline_value = statistics.fmean(
                _utility(value, baseline_ttl, benefit_ms, pressure)
                for value in durations
            )
            candidate_value = statistics.fmean(
                _utility(value, candidate, benefit_ms, pressure)
                for value in durations
            )
            best_by_profile[profile] = (
                candidate if candidate_value > baseline_value else baseline_ttl
            )
    return {
        event.event_id: (
            best_by_profile.get(event.observed_scope, baseline_ttl)
            if event.observed_scope != unknown
            else baseline_ttl
        )
        for event in test
    }


def _evaluate_decision(
    scenarios: list[dict[str, Any]],
    duration: dict[str, Any],
    integrity: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    decision = config["decision"]
    primary_context = {
        "keep_probability": float(decision["primary_keep_probability"]),
        "benefit_multiplier": float(decision["primary_benefit_multiplier"]),
        "pressure_cost_multiplier": float(
            decision["primary_pressure_cost_multiplier"]
        ),
    }
    primary = _primary_scenario(scenarios, primary_context)
    zero = _find_scenario(
        scenarios,
        0.0,
        primary_context["benefit_multiplier"],
        primary_context["pressure_cost_multiplier"],
    )
    monotonic = _keep_monotonic_fraction(
        scenarios,
        primary_context["benefit_multiplier"],
        primary_context["pressure_cost_multiplier"],
    )
    if config["mode"] == "smoke":
        checks = {
            "collection_complete": integrity["checks"]["event_count"],
            "unique_event_ids": integrity["checks"]["unique_event_ids"],
            "block_split_isolation": integrity["checks"]["block_split_isolation"],
            "all_matches_verified": integrity["checks"]["all_matches_verified"],
            "nested_availability_masks": integrity["checks"]["nested_availability_masks"],
            "unknown_exact_fallback": all(
                item["unknown_exact_fallback"] for item in scenarios
            ),
            "permutation_seed_sets_disjoint": all(
                item["permutation"]["seed_sets_disjoint"] for item in scenarios
            ),
            "all_metrics_finite": _all_metrics_finite(scenarios),
        }
        return {
            "status": "SMOKE_PASS" if all(checks.values()) else "SMOKE_FAIL",
            "scientific_decision": False,
            "checks": checks,
            "primary_context": primary_context,
            "keep_monotonic_fraction": monotonic,
        }
    gates = config["gates"]
    ci = primary["selective_gain_95ci_ms"]
    zero_ci = zero["selective_gain_95ci_ms"]
    capture = primary["headroom_capture_fraction"]
    checks = {
        "duration_separation": duration["large_small_median_ratio"]
        >= float(gates["duration_large_small_median_ratio_ge"]),
        "primary_oracle_headroom": primary["oracle_headroom_normalized"]
        >= float(gates["primary_oracle_headroom_normalized_ge"]),
        "primary_selective_gain": primary["selective_gain_normalized"]
        >= float(gates["primary_selective_gain_normalized_ge"]),
        "primary_gain_ci_lower": ci[0]
        > float(gates["primary_selective_gain_ci_lower_gt_ms"]),
        "primary_headroom_capture": capture is not None
        and capture >= float(gates["primary_headroom_capture_ge"]),
        "primary_gate_coverage_lower": primary["gate_coverage"]
        >= float(gates["primary_gate_coverage_ge"]),
        "primary_gate_coverage_upper": primary["gate_coverage"]
        <= float(gates["primary_gate_coverage_le"]),
        "null_activation_rate": primary["null_activation_rate"]
        <= float(gates["null_activation_rate_le"]),
        "zero_keep_abs_gain": abs(zero["selective_gain_normalized"])
        <= float(gates["zero_keep_abs_gain_normalized_le"]),
        "zero_keep_ci_contains_zero": zero_ci[0] <= 0.0 <= zero_ci[1],
        "keep_monotonic": monotonic
        >= float(gates["keep_monotonic_fraction_ge"]),
        "unknown_exact_fallback": all(
            item["unknown_exact_fallback"] for item in scenarios
        ),
        "integrity": bool(integrity["passed"]),
        "all_metrics_finite": _all_metrics_finite(scenarios),
    }
    if all(checks.values()):
        status = "READY_FOR_SEALED_STAGE_A"
    elif not checks["primary_oracle_headroom"]:
        status = "STOP_REAL_SEARCH_ROUTE"
    else:
        status = "REVISE_GATE"
    return {
        "status": status,
        "scientific_decision": True,
        "passed": all(checks.values()),
        "checks": checks,
        "primary_context": primary_context,
        "keep_monotonic_fraction": monotonic,
    }


def _duration_summary(
    events: tuple[SearchEvent, ...], config: dict[str, Any]
) -> dict[str, Any]:
    profiles = tuple(config["corpus"]["profiles"])
    by_profile = {}
    for profile in profiles:
        values = sorted(
            event.continuation_gap_ms
            for event in events
            if event.true_scope == profile
        )
        by_profile[profile] = {
            "events": len(values),
            "mean_ms": statistics.fmean(values),
            "median_ms": statistics.median(values),
            "p90_ms": _quantile(values, 0.9),
            "min_ms": values[0],
            "max_ms": values[-1],
        }
    return {
        "profiles": by_profile,
        "large_small_median_ratio": (
            by_profile["large"]["median_ms"]
            / by_profile["small"]["median_ms"]
        ),
    }


def _integrity(
    events: tuple[SearchEvent, ...],
    config: dict[str, Any],
    candidates: tuple[float, ...],
) -> dict[str, Any]:
    profiles = tuple(config["corpus"]["profiles"])
    expected_events = int(config["collection"]["measured_blocks"]) * len(profiles)
    by_block: dict[str, list[SearchEvent]] = defaultdict(list)
    for event in events:
        by_block[event.block_id].append(event)
    split_isolation = all(
        len({event.split for event in rows}) == 1
        and {event.true_scope for event in rows} == set(profiles)
        for rows in by_block.values()
    )
    masks = []
    for keep in config["feature_availability"]["keep_probabilities"]:
        available = apply_feature_availability(
            events,
            float(keep),
            int(config["feature_availability"]["mask_seed"]),
            str(config["feature_availability"]["unknown_label"]),
        )
        masks.append(
            {
                event.event_id
                for event in available
                if event.observed_scope != config["feature_availability"]["unknown_label"]
            }
        )
    nested = all(right.issubset(left) for left, right in zip(masks, masks[1:]))
    checks = {
        "event_count": len(events) == expected_events,
        "unique_event_ids": len({event.event_id for event in events}) == len(events),
        "block_split_isolation": split_isolation,
        "all_matches_verified": all(
            event.match_count
            == int(config["corpus"]["profiles"][event.true_scope])
            * int(config["corpus"]["lines_per_file"])
            for event in events
        ),
        "positive_monotonic_durations": all(
            event.continuation_gap_ms >= event.tool_wall_ms > 0.0
            and event.client_overhead_ms >= 0.0
            for event in events
        ),
        "nested_availability_masks": nested,
        "candidate_zero_and_unique": bool(candidates)
        and candidates[0] == 0.0
        and len(candidates) == len(set(candidates)),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "events": len(events),
        "blocks": len(by_block),
        "split_events": {
            split: sum(event.split == split for event in events)
            for split in ("train", "validation", "test")
        },
    }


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
    departure_ns = time.monotonic_ns()
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=timeout_seconds,
        env=environment,
    )
    tool_finish_ns = time.monotonic_ns()
    if completed.returncode != 0:
        raise RuntimeError(
            f"rg failed for {target}: {completed.stderr.decode('utf-8', 'replace')[-500:]}"
        )
    match_count = 0
    for line in completed.stdout.splitlines():
        try:
            match_count += int(line.rsplit(b":", 1)[1])
        except (IndexError, ValueError) as error:
            raise RuntimeError("unexpected rg count output") from error
    next_arrival_ns = time.monotonic_ns()
    return {
        "continuation_gap_ms": (next_arrival_ns - departure_ns) / 1_000_000.0,
        "tool_wall_ms": (tool_finish_ns - departure_ns) / 1_000_000.0,
        "client_overhead_ms": (next_arrival_ns - tool_finish_ns) / 1_000_000.0,
        "departure_ns": departure_ns,
        "tool_finish_ns": tool_finish_ns,
        "next_arrival_ns": next_arrival_ns,
        "match_count": match_count,
        "output_sha256": hashlib.sha256(completed.stdout).hexdigest(),
    }


def _select_ttl(
    durations: Iterable[float],
    candidates: tuple[float, ...],
    benefit_ms: float,
    pressure: float,
) -> float:
    values = tuple(float(value) for value in durations)
    if not values:
        return 0.0
    best_ttl = 0.0
    best_utility = 0.0
    for ttl in candidates:
        hit_rate = sum(value <= ttl for value in values) / len(values)
        expected = benefit_ms * hit_rate - pressure * ttl
        if expected > best_utility + 1e-12:
            best_ttl = ttl
            best_utility = expected
    return best_ttl


def _candidate_ttls(
    durations: tuple[float, ...], quantiles: tuple[float, ...]
) -> tuple[float, ...]:
    ordered = sorted(durations)
    values = [0.0]
    values.extend(_quantile(ordered, quantile) for quantile in quantiles)
    return tuple(sorted(set(values)))


def _utility(duration: float, ttl: float, benefit: float, pressure: float) -> float:
    return paper_utility_ms(duration, ttl, benefit) - (pressure - 1.0) * ttl


def _mean_utility(
    events: tuple[SearchEvent, ...],
    ttls: dict[str, float],
    benefit: float,
    pressure: float,
) -> float:
    return statistics.fmean(
        _utility(
            event.continuation_gap_ms,
            ttls[event.event_id],
            benefit,
            pressure,
        )
        for event in events
    )


def _block_gain_values(
    events: tuple[SearchEvent, ...],
    policy_ttls: dict[str, float],
    baseline_ttls: dict[str, float],
    benefit: float,
    pressure: float,
) -> list[float]:
    by_block: dict[str, list[float]] = defaultdict(list)
    for event in events:
        by_block[event.block_id].append(
            _utility(
                event.continuation_gap_ms,
                policy_ttls[event.event_id],
                benefit,
                pressure,
            )
            - _utility(
                event.continuation_gap_ms,
                baseline_ttls[event.event_id],
                benefit,
                pressure,
            )
        )
    return [statistics.fmean(values) for _, values in sorted(by_block.items())]


def _split_for_block(
    index: int, total: int, collection: dict[str, Any]
) -> str:
    train_end = int(total * float(collection["train_fraction"]))
    validation_end = train_end + int(
        total * float(collection["validation_fraction"])
    )
    if index < train_end:
        return "train"
    if index < validation_end:
        return "validation"
    return "test"


def _keep_monotonic_fraction(
    scenarios: list[dict[str, Any]], benefit: float, pressure: float
) -> float:
    rows = sorted(
        (
            item
            for item in scenarios
            if math.isclose(item["benefit_multiplier"], benefit)
            and math.isclose(item["pressure_cost_multiplier"], pressure)
        ),
        key=lambda item: item["keep_probability"],
    )
    if len(rows) < 2:
        return 1.0
    return sum(
        right["selective_gain_ms"] + 1e-12 >= left["selective_gain_ms"]
        for left, right in zip(rows, rows[1:])
    ) / (len(rows) - 1)


def _primary_scenario(
    scenarios: list[dict[str, Any]], context: dict[str, float]
) -> dict[str, Any]:
    return _find_scenario(
        scenarios,
        float(context["keep_probability"]),
        float(context["benefit_multiplier"]),
        float(context["pressure_cost_multiplier"]),
    )


def _find_scenario(
    scenarios: list[dict[str, Any]], keep: float, benefit: float, pressure: float
) -> dict[str, Any]:
    for item in scenarios:
        if (
            math.isclose(item["keep_probability"], keep)
            and math.isclose(item["benefit_multiplier"], benefit)
            and math.isclose(item["pressure_cost_multiplier"], pressure)
        ):
            return item
    raise KeyError((keep, benefit, pressure))


def _validate_collected_events(
    events: tuple[SearchEvent, ...], config: dict[str, Any]
) -> None:
    if not events:
        raise ValueError("E0c collection produced no events")
    expected = int(config["collection"]["measured_blocks"]) * len(
        config["corpus"]["profiles"]
    )
    if len(events) != expected:
        raise ValueError("E0c collection event count differs from config")
    if len({event.event_id for event in events}) != len(events):
        raise ValueError("duplicate E0c event IDs")
    if {event.split for event in events} != {"train", "validation", "test"}:
        raise ValueError("E0c collection is missing a split")


def _corpus_line(
    spec: dict[str, Any], profile: str, file_index: int, line_index: int
) -> str:
    digest = hashlib.sha256(
        f"{spec['seed']}:{profile}:{file_index}:{line_index}".encode("ascii")
    ).hexdigest()
    padding = (digest * 4)[: int(spec["line_padding_chars"])]
    return (
        f"{spec['pattern']} profile={profile} file={file_index:04d} "
        f"line={line_index:04d} payload={padding}\n"
    )


def _verify_corpus(
    root: Path, spec: dict[str, Any], manifest: dict[str, Any]
) -> None:
    if manifest.get("schema_version") != "ml_ttl_e0c_corpus_manifest_v1":
        raise ValueError("unsupported E0c corpus manifest")
    if manifest.get("spec") != spec:
        raise ValueError("E0c corpus spec differs from manifest")
    expected_count = sum(int(value) for value in spec["profiles"].values())
    files = manifest.get("files", [])
    if len(files) != expected_count or int(manifest.get("file_count", -1)) != expected_count:
        raise ValueError("E0c corpus file count differs")
    total = 0
    for item in files:
        path = root / str(item["path"])
        if not path.is_file() or _sha256(path) != str(item["sha256"]):
            raise ValueError(f"E0c corpus file hash mismatch: {path}")
        if path.stat().st_size != int(item["bytes"]):
            raise ValueError(f"E0c corpus file size mismatch: {path}")
        total += path.stat().st_size
    if total != int(manifest["total_bytes"]):
        raise ValueError("E0c corpus total bytes differ")


def _bootstrap_mean_ci(
    values: list[float], repetitions: int, seed: int
) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap requires block values")
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values)
        for _ in range(repetitions)
    )
    return _quantile(means, 0.025), _quantile(means, 0.975)


def _distribution_summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "q05": _quantile(ordered, 0.05),
        "median": statistics.median(ordered),
        "mean": statistics.fmean(ordered),
        "q95": _quantile(ordered, 0.95),
        "max": ordered[-1],
    }


def _quantile(ordered: list[float] | tuple[float, ...], probability: float) -> float:
    if not ordered:
        raise ValueError("quantile requires values")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability is outside [0, 1]")
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower]) * (1.0 - weight) + float(ordered[upper]) * weight


def _stable_uniform(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _all_metrics_finite(scenarios: list[dict[str, Any]]) -> bool:
    keys = (
        "benefit_ms",
        "baseline_ttl_ms",
        "baseline_utility_ms",
        "ungated_gain_ms",
        "selective_gain_ms",
        "selective_gain_normalized",
        "oracle_headroom_ms",
        "oracle_headroom_normalized",
        "gate_coverage",
        "null_activation_rate",
    )
    return all(
        math.isfinite(float(item[key]))
        and all(math.isfinite(float(value)) for value in item["selective_gain_95ci_ms"])
        for item in scenarios
        for key in keys
    )


def _write_events(path: Path, events: tuple[SearchEvent, ...]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(asdict(event), sort_keys=True) + "\n")


def _write_manifest(
    run_dir: Path, input_paths: tuple[Path, ...], command: str
) -> None:
    outputs = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and "hashes" not in path.relative_to(run_dir).parts:
            outputs.append(
                {
                    "path": path.relative_to(run_dir).as_posix(),
                    "sha256": _sha256(path),
                }
            )
    inputs = [
        {"path": str(path.resolve()), "sha256": _sha256(path)}
        for path in input_paths
        if path.is_file()
    ]
    manifest_path = run_dir / "hashes" / "MANIFEST.json"
    _write_json(
        manifest_path,
        {
            "schema_version": "ml_ttl_e0c_run_manifest_v1",
            "created_at_utc": _utc_now(),
            "command": command,
            "inputs": inputs,
            "outputs": outputs,
        },
    )
    (run_dir / "hashes" / "MANIFEST.json.sha256").write_text(
        f"{_sha256(manifest_path)}  MANIFEST.json\n", encoding="ascii"
    )


def _environment(config: dict[str, Any]) -> dict[str, Any]:
    executable = shutil.which(str(config["collection"]["executable"]))
    version = None
    if executable is not None:
        completed = subprocess.run(
            [executable, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        version = completed.stdout.decode("utf-8", "replace").splitlines()[0]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "search_executable": executable,
        "search_version": version,
        "cpu_count": os.cpu_count(),
    }


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _format_optional_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.3%}"
