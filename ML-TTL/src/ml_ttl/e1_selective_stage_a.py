"""Selective ML-TTL Stage-A analysis on measured Agent continuation traces."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from ml_ttl.e1_action_features import BundleSpec, EnrichedEvent, load_enriched_bundles


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_SCHEMA = "ml_ttl_e1_selective_stage_a_config_v1"


@dataclass(frozen=True)
class EmpiricalPolicy:
    """Hierarchical empirical CDF with Continuum-compatible fallback."""

    global_history: tuple[float, ...]
    tool_histories: dict[str, tuple[float, ...]]
    profile_histories: dict[str, tuple[float, ...]]
    history_threshold: int
    default_mean_ms: float
    profile_prior_strength: float

    def baseline_probability(self, row: EnrichedEvent, ttl_ms: float) -> float:
        history = self.tool_histories.get(row.event.tool_name, ())
        if len(history) > self.history_threshold:
            return _ecdf(history, ttl_ms)
        if len(self.global_history) > self.history_threshold:
            return _ecdf(self.global_history, ttl_ms)
        return 1.0 - math.exp(-max(0.0, ttl_ms) / self.default_mean_ms)

    def conditional_probability(self, row: EnrichedEvent, ttl_ms: float) -> float:
        baseline = self.baseline_probability(row, ttl_ms)
        history = self.profile_histories.get(row.action_profile, ())
        if not history:
            return baseline
        successes = bisect.bisect_right(history, ttl_ms)
        return (successes + self.profile_prior_strength * baseline) / (
            len(history) + self.profile_prior_strength
        )


def load_config(path: Path) -> dict[str, Any]:
    """Load and fail-closed validate a Stage-A config."""
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError("unsupported Stage-A config schema")
    required = {
        "experiment_id",
        "run_id",
        "mode",
        "input",
        "split",
        "baseline",
        "model",
        "utility",
        "statistics",
        "gates",
        "claim_boundary",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"missing Stage-A config keys: {missing}")
    if config["mode"] not in {"development", "sealed_stage_a"}:
        raise ValueError("mode must be development or sealed_stage_a")
    if int(config["input"]["pressure_active_requests_ge"]) < 1:
        raise ValueError("pressure threshold must be positive")
    candidates = [float(value) for value in config["utility"]["ttl_candidates_ms"]]
    if not candidates or candidates[0] != 0.0 or candidates != sorted(set(candidates)):
        raise ValueError("TTL candidates must be unique, sorted, and start at zero")
    benefits = [float(value) for value in config["utility"]["benefit_grid_ms"]]
    if any(value <= 0 for value in benefits):
        raise ValueError("benefits must be positive")
    if float(config["utility"]["primary_benefit_ms"]) not in benefits:
        raise ValueError("primary benefit must appear in benefit grid")
    statistics_config = config["statistics"]
    if int(statistics_config["calibration_permutations"]) < 19:
        raise ValueError("at least 19 calibration permutations are required")
    if int(statistics_config["evaluation_permutations"]) < 19:
        raise ValueError("at least 19 evaluation permutations are required")
    if not 0.0 < float(statistics_config["alpha"]) < 0.5:
        raise ValueError("alpha must lie between zero and 0.5")
    return config


def load_stage_events(
    config: dict[str, Any], *, verify_hashes: bool = True
) -> tuple[tuple[EnrichedEvent, ...], dict[str, Any]]:
    """Load configured bundles and apply a frozen program-level split."""
    specs = []
    for item in config["input"]["bundles"]:
        split_map: dict[str, str] = {}
        collection_path = item.get("collection_config_path")
        if collection_path:
            resolved_collection = _resolve(collection_path)
            expected_collection_hash = str(
                item.get("collection_config_sha256") or ""
            )
            if _sha256(resolved_collection) != expected_collection_hash:
                raise ValueError(
                    f"collection config hash mismatch: {resolved_collection}"
                )
            collection = _read_json(resolved_collection)
            split_map = {
                str(task["instance_id"]): str(task["planned_split"])
                for task in collection["selection"]["tasks"]
            }
        specs.append(
            BundleSpec(
                raw_run=_resolve(item["raw_run"]),
                result_run=_resolve(item["result_run"]),
                manifest_sha256=str(item["manifest_sha256"]),
                planned_splits=split_map,
            )
        )
    rows, audit = load_enriched_bundles(
        specs,
        pressure_threshold=int(config["input"]["pressure_active_requests_ge"]),
        verify_hashes=verify_hashes,
    )
    split_method = str(config["split"]["method"])
    if split_method == "planned_manifest":
        if any(row.split not in {"train", "validation", "test"} for row in rows):
            raise ValueError("planned split is incomplete")
    elif split_method == "repo_chronological":
        rows = _development_split(rows, tuple(float(x) for x in config["split"]["ratios"]))
    else:
        raise ValueError(f"unsupported split method: {split_method}")
    _validate_split(rows)
    audit["split_counts"] = dict(sorted(Counter(row.split for row in rows).items()))
    audit["split_programs"] = {
        split: len({row.event.program_id for row in rows if row.split == split})
        for split in ("train", "validation", "test")
    }
    return rows, audit


def analyze(
    rows: tuple[EnrichedEvent, ...], config: dict[str, Any], audit: dict[str, Any]
) -> dict[str, Any]:
    """Fit on train, gate on validation, and evaluate once on test."""
    observed = tuple(row for row in rows if row.event.outcome == "reuse")
    train = tuple(row for row in observed if row.split == "train")
    validation = tuple(row for row in observed if row.split == "validation")
    test = tuple(row for row in observed if row.split == "test")
    utility_config = config["utility"]
    primary_benefit = float(utility_config["primary_benefit_ms"])
    candidates = tuple(float(value) for value in utility_config["ttl_candidates_ms"])
    alpha = float(config["statistics"]["alpha"])
    calibration_values = []
    permutable_counts = []
    calibration_seed = int(config["statistics"]["calibration_seed"])
    for index in range(int(config["statistics"]["calibration_permutations"])):
        permuted, diagnostics = permute_action_trajectories(rows, calibration_seed + index)
        permutable_counts.append(int(diagnostics["permutable_programs"]))
        calibration_values.append(
            _validation_candidate(
                tuple(row for row in permuted if row.event.outcome == "reuse"),
                config,
                primary_benefit,
            )["policy_gain_ms"]
        )
    threshold = _upper_quantile(calibration_values, 1.0 - alpha)
    observed_selection = _validation_candidate(observed, config, primary_benefit)
    selected_profiles = (
        tuple(observed_selection["positive_profiles"])
        if observed_selection["policy_gain_ms"] > threshold
        else ()
    )
    scenario_rows = []
    for benefit in utility_config["benefit_grid_ms"]:
        scenario_rows.append(
            _evaluate_scenario(
                train,
                validation,
                test,
                selected_profiles,
                float(benefit),
                candidates,
                config,
            )
        )
    primary = next(
        item for item in scenario_rows if item["benefit_ms"] == primary_benefit
    )
    null_test_gains = []
    activations = 0
    evaluation_seed = int(config["statistics"]["evaluation_seed"])
    for index in range(int(config["statistics"]["evaluation_permutations"])):
        permuted, _ = permute_action_trajectories(rows, evaluation_seed + index)
        permuted_observed = tuple(
            row for row in permuted if row.event.outcome == "reuse"
        )
        selection = _validation_candidate(
            permuted_observed, config, primary_benefit
        )
        null_selected = (
            tuple(selection["positive_profiles"])
            if selection["policy_gain_ms"] > threshold
            else ()
        )
        activations += bool(null_selected)
        split = _split_rows(permuted_observed)
        null_result = _evaluate_scenario(
            *split,
            null_selected,
            primary_benefit,
            candidates,
            config,
            bootstrap=False,
        )
        null_test_gains.append(float(null_result["selective_gain_ms_per_event"]))
    p_value = (
        1 + sum(value >= primary["selective_gain_ms_per_event"] for value in null_test_gains)
    ) / (len(null_test_gains) + 1)
    primary["permutation_upper_tail_p_value"] = p_value
    primary["null_activation_rate"] = activations / len(null_test_gains)
    primary["null_test_gain_distribution"] = _summary(null_test_gains)
    integrity_checks = {
        "bundle_outputs_verified": all(
            item.get("verified") is True for item in audit["bundles"]
        ),
        "all_actions_joined": all(
            item["events"] == item["actions_joined"] for item in audit["bundles"]
        ),
        "split_isolation": _split_isolated(rows),
        "measured_reuse_events": all(
            row.event.duration_ms is not None and row.event.duration_ms > 0
            for row in observed
        ),
        "permutation_labels_preserved": permutable_counts
        and min(permutable_counts) >= int(config["statistics"]["min_permutable_programs"]),
        "permutation_seed_sets_disjoint": _seed_sets_disjoint(config),
    }
    decision = _decision(primary, integrity_checks, config)
    return {
        "schema_version": "ml_ttl_e1_selective_stage_a_result_v1",
        "experiment_id": config["experiment_id"],
        "mode": config["mode"],
        "estimand": "offline_ttl_utility_conditional_on_observed_continuation_reuse",
        "input_audit": audit,
        "data": _data_summary(rows),
        "selection": {
            **observed_selection,
            "calibration_threshold_ms_per_event": threshold,
            "calibration_null": _summary(calibration_values),
            "selected_profiles": list(selected_profiles),
            "permutable_programs_min": min(permutable_counts),
        },
        "scenarios": scenario_rows,
        "primary": primary,
        "integrity": {"checks": integrity_checks, "passed": all(integrity_checks.values())},
        "decision": decision,
        "claim_boundary": config["claim_boundary"],
    }


def execute(
    config_path: Path,
    output_root: Path,
    command: str,
    source_paths: Iterable[Path],
) -> tuple[Path, dict[str, Any]]:
    """Execute Stage-A and archive a deterministic evidence bundle."""
    config = load_config(config_path)
    run_dir = output_root / str(config["run_id"])
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {run_dir}")
    rows, audit = load_stage_events(config)
    result = analyze(rows, config, audit)
    for name in ("config", "summary", "report", "env", "hashes"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config" / "resolved.json", config)
    _write_json(run_dir / "summary" / "result.json", result)
    (run_dir / "report" / "STAGE_A_REPORT.md").write_text(
        _render_report(result), encoding="utf-8"
    )
    _write_json(
        run_dir / "env" / "environment.json",
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "command": command,
        },
    )
    manifest = {
        "schema_version": "ml_ttl_stage_a_manifest_v1",
        "inputs_and_code": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in (*source_paths, config_path)
        ],
        "outputs": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and path.name != "MANIFEST.json"
        ],
    }
    _write_json(run_dir / "hashes" / "MANIFEST.json", manifest)
    (run_dir / "hashes" / "MANIFEST.json.sha256").write_text(
        f"{_sha256(run_dir / 'hashes' / 'MANIFEST.json')}  MANIFEST.json\n",
        encoding="ascii",
    )
    return run_dir, result


def permute_action_trajectories(
    rows: tuple[EnrichedEvent, ...], seed: int
) -> tuple[tuple[EnrichedEvent, ...], dict[str, Any]]:
    """Shuffle complete action trajectories within length/outcome strata."""
    by_program: dict[str, list[EnrichedEvent]] = {}
    for row in rows:
        by_program.setdefault(row.event.program_id, []).append(row)
    for values in by_program.values():
        values.sort(key=lambda row: row.event.turn_index)
    strata: dict[tuple[int, tuple[str, ...]], list[str]] = {}
    for program, values in by_program.items():
        key = (len(values), tuple(row.event.outcome for row in values))
        strata.setdefault(key, []).append(program)
    rng = random.Random(seed)
    replacements: dict[str, EnrichedEvent] = {}
    permutable = 0
    for programs in strata.values():
        ordered = sorted(programs)
        sources = list(ordered)
        if len(sources) > 1:
            rng.shuffle(sources)
            if sources == ordered:
                sources = sources[1:] + sources[:1]
            permutable += len(sources)
        for target_program, source_program in zip(ordered, sources, strict=True):
            for target, source in zip(
                by_program[target_program], by_program[source_program], strict=True
            ):
                replacements[target.event.event_id] = replace(
                    target,
                    action=source.action,
                    action_family=source.action_family,
                    action_scope=source.action_scope,
                    action_profile=source.action_profile,
                    command_count=source.command_count,
                    path_count=source.path_count,
                    has_recursive=source.has_recursive,
                    has_regex=source.has_regex,
                    has_wildcard=source.has_wildcard,
                )
    permuted = tuple(replacements[row.event.event_id] for row in rows)
    labels_before = [(row.event.event_id, row.event.duration_ms, row.event.outcome) for row in rows]
    labels_after = [(row.event.event_id, row.event.duration_ms, row.event.outcome) for row in permuted]
    return permuted, {
        "scheme": "program_action_trajectory_within_length_outcome",
        "permutable_programs": permutable,
        "labels_preserved": labels_before == labels_after,
    }


def _validation_candidate(
    observed: tuple[EnrichedEvent, ...], config: dict[str, Any], benefit: float
) -> dict[str, Any]:
    train, validation, _ = _split_rows(observed)
    candidates = tuple(float(value) for value in config["utility"]["ttl_candidates_ms"])
    policy = _fit_policy(train, config)
    profiles = sorted({row.action_profile for row in train})
    positive = []
    gains = {}
    support = {}
    for profile in profiles:
        train_rows = [row for row in train if row.action_profile == profile]
        val_rows = [row for row in validation if row.action_profile == profile]
        val_programs = {row.event.program_id for row in val_rows}
        eligible = (
            len(train_rows) >= int(config["model"]["min_train_events_per_profile"])
            and len(val_rows) >= int(config["model"]["min_validation_events_per_profile"])
            and len(val_programs) >= int(config["model"]["min_validation_programs_per_profile"])
        )
        support[profile] = {
            "train_events": len(train_rows),
            "validation_events": len(val_rows),
            "validation_programs": len(val_programs),
            "eligible": eligible,
        }
        if not eligible:
            continue
        gain = statistics.fmean(
            _row_utility(row, _conditional_ttl(policy, row, candidates, benefit, config), benefit, config)
            - _row_utility(row, _baseline_ttl(policy, row, candidates, benefit, config), benefit, config)
            for row in val_rows
        )
        gains[profile] = gain
        if gain > 0.0:
            positive.append(profile)
    policy_gain = statistics.fmean(
        _row_utility(
            row,
            _conditional_ttl(policy, row, candidates, benefit, config)
            if row.action_profile in positive
            else _baseline_ttl(policy, row, candidates, benefit, config),
            benefit,
            config,
        )
        - _row_utility(
            row, _baseline_ttl(policy, row, candidates, benefit, config), benefit, config
        )
        for row in validation
    )
    return {
        "positive_profiles": positive,
        "profile_validation_gain_ms": gains,
        "profile_support": support,
        "policy_gain_ms": policy_gain,
    }


def _evaluate_scenario(
    train: tuple[EnrichedEvent, ...],
    validation: tuple[EnrichedEvent, ...],
    test: tuple[EnrichedEvent, ...],
    selected_profiles: tuple[str, ...],
    benefit: float,
    candidates: tuple[float, ...],
    config: dict[str, Any],
    *,
    bootstrap: bool = True,
) -> dict[str, Any]:
    policy = _fit_policy((*train, *validation), config)
    differences = []
    representative_ttls: dict[str, dict[str, float]] = {}
    for profile in selected_profiles:
        example = next((row for row in test if row.action_profile == profile), None)
        if example is None:
            example = next((row for row in (*train, *validation) if row.action_profile == profile), None)
        if example is None:
            continue
        representative_ttls[profile] = {}
        for pressure_bin in ("low", "high"):
            probe = replace(example, pressure_bin=pressure_bin)
            representative_ttls[profile][pressure_bin] = _conditional_ttl(
                policy, probe, candidates, benefit, config
            )
    for row in test:
        baseline_ttl = _baseline_ttl(policy, row, candidates, benefit, config)
        selected_ttl = (
            _conditional_ttl(policy, row, candidates, benefit, config)
            if row.action_profile in selected_profiles
            else baseline_ttl
        )
        differences.append(
            (
                row,
                _row_utility(row, selected_ttl, benefit, config)
                - _row_utility(row, baseline_ttl, benefit, config),
                baseline_ttl,
                selected_ttl,
            )
        )
    gain = statistics.fmean(item[1] for item in differences)
    ci = (
        _program_bootstrap_ci(differences, config)
        if bootstrap
        else (float("nan"), float("nan"))
    )
    oracle_gain = _oracle_gain(test, policy, candidates, benefit, config)
    survival = _survival_guardrail(test, policy, selected_profiles, config)
    return {
        "benefit_ms": benefit,
        "selected_profiles": list(selected_profiles),
        "representative_conditional_ttls_ms": representative_ttls,
        "test_events": len(test),
        "selective_gain_ms_per_event": gain,
        "selective_gain_normalized": gain / benefit,
        "selective_gain_95ci_ms_per_event": list(ci),
        "gate_coverage": sum(row.action_profile in selected_profiles for row in test) / len(test),
        "ttl_disagreement_rate": sum(item[2] != item[3] for item in differences) / len(test),
        "oracle_headroom_ms_per_event": oracle_gain,
        "oracle_headroom_normalized": oracle_gain / benefit,
        "headroom_capture_fraction": gain / oracle_gain if oracle_gain > 1e-12 else None,
        "survival_guardrail": survival,
    }


def _fit_policy(rows: Iterable[EnrichedEvent], config: dict[str, Any]) -> EmpiricalPolicy:
    observed = tuple(row for row in rows if row.event.outcome == "reuse")
    global_history = tuple(sorted(float(row.event.duration_ms) for row in observed))
    if not global_history:
        raise ValueError("policy fit requires reuse events")
    by_tool: dict[str, list[float]] = {}
    by_profile: dict[str, list[float]] = {}
    for row in observed:
        duration = float(row.event.duration_ms)
        by_tool.setdefault(row.event.tool_name, []).append(duration)
        by_profile.setdefault(row.action_profile, []).append(duration)
    minimum = int(config["model"]["min_train_events_per_profile"])
    return EmpiricalPolicy(
        global_history=global_history,
        tool_histories={key: tuple(sorted(value)) for key, value in by_tool.items()},
        profile_histories={
            key: tuple(sorted(value))
            for key, value in by_profile.items()
            if len(value) >= minimum
        },
        history_threshold=int(config["baseline"]["history_threshold"]),
        default_mean_ms=float(config["baseline"]["default_mean_ms"]),
        profile_prior_strength=float(config["model"]["profile_prior_strength"]),
    )


def _baseline_ttl(
    policy: EmpiricalPolicy,
    row: EnrichedEvent,
    candidates: tuple[float, ...],
    benefit: float,
    config: dict[str, Any],
) -> float:
    return _select_ttl(
        candidates,
        lambda ttl: policy.baseline_probability(row, ttl),
        benefit,
        _pressure(row, config),
    )


def _conditional_ttl(
    policy: EmpiricalPolicy,
    row: EnrichedEvent,
    candidates: tuple[float, ...],
    benefit: float,
    config: dict[str, Any],
) -> float:
    return _select_ttl(
        candidates,
        lambda ttl: policy.conditional_probability(row, ttl),
        benefit,
        _pressure(row, config),
    )


def _select_ttl(candidates, probability, benefit: float, pressure: float) -> float:
    best = (0.0, 0.0)
    for ttl in candidates:
        value = benefit * probability(ttl) - pressure * ttl
        if value > best[1] + 1e-12:
            best = (ttl, value)
    return float(best[0])


def _pressure(row: EnrichedEvent, config: dict[str, Any]) -> float:
    multiplier = (
        float(config["utility"]["high_pressure_cost_multiplier"])
        if row.pressure_bin == "high"
        else float(config["utility"]["low_pressure_cost_multiplier"])
    )
    return float(config["utility"]["base_pressure_cost_multiplier"]) * multiplier


def _row_utility(
    row: EnrichedEvent, ttl: float, benefit: float, config: dict[str, Any]
) -> float:
    duration = float(row.event.duration_ms)
    return benefit * (duration <= ttl) - _pressure(row, config) * ttl


def _oracle_gain(test, baseline_policy, candidates, benefit, config) -> float:
    by_profile: dict[str, list[EnrichedEvent]] = {}
    for row in test:
        by_profile.setdefault(row.action_profile, []).append(row)
    oracle_ttls: dict[tuple[str, str], float] = {}
    for profile, values in by_profile.items():
        for pressure_bin in ("low", "high"):
            subset = [row for row in values if row.pressure_bin == pressure_bin]
            if not subset:
                continue
            pressure = _pressure(subset[0], config)
            oracle_ttls[(profile, pressure_bin)] = max(
                candidates,
                key=lambda ttl: (
                    statistics.fmean(
                        benefit * (float(row.event.duration_ms) <= ttl) - pressure * ttl
                        for row in subset
                    ),
                    -ttl,
                ),
            )
    return statistics.fmean(
        _row_utility(
            row,
            oracle_ttls[(row.action_profile, row.pressure_bin)],
            benefit,
            config,
        )
        - _row_utility(
            row,
            _baseline_ttl(baseline_policy, row, candidates, benefit, config),
            benefit,
            config,
        )
        for row in test
    )


def _survival_guardrail(test, policy, selected_profiles, config) -> dict[str, float]:
    horizons = tuple(float(value) for value in config["model"]["horizons_ms"])
    baseline_losses = []
    model_losses = []
    baseline_calibration = []
    model_calibration = []
    for ttl in horizons:
        observed = [float(row.event.duration_ms) <= ttl for row in test]
        baseline = [policy.baseline_probability(row, ttl) for row in test]
        model = [
            policy.conditional_probability(row, ttl)
            if row.action_profile in selected_profiles
            else policy.baseline_probability(row, ttl)
            for row in test
        ]
        baseline_losses.extend((float(y) - p) ** 2 for y, p in zip(observed, baseline))
        model_losses.extend((float(y) - p) ** 2 for y, p in zip(observed, model))
        rate = statistics.fmean(observed)
        baseline_calibration.append(abs(rate - statistics.fmean(baseline)))
        model_calibration.append(abs(rate - statistics.fmean(model)))
    baseline_habs = statistics.fmean(baseline_losses)
    model_habs = statistics.fmean(model_losses)
    return {
        "baseline_habs": baseline_habs,
        "model_habs": model_habs,
        "habs_change_fraction": (model_habs - baseline_habs) / baseline_habs,
        "baseline_mean_absolute_calibration_error": statistics.fmean(baseline_calibration),
        "model_mean_absolute_calibration_error": statistics.fmean(model_calibration),
    }


def _program_bootstrap_ci(differences, config) -> tuple[float, float]:
    by_program: dict[str, list[float]] = {}
    for row, value, _, _ in differences:
        by_program.setdefault(row.event.program_id, []).append(value)
    programs = sorted(by_program)
    rng = random.Random(int(config["statistics"]["bootstrap_seed"]))
    draws = []
    for _ in range(int(config["statistics"]["bootstrap_resamples"])):
        sample = [rng.choice(programs) for _ in programs]
        values = [value for program in sample for value in by_program[program]]
        draws.append(statistics.fmean(values))
    return _upper_quantile(draws, 0.025), _upper_quantile(draws, 0.975)


def _decision(primary, integrity, config) -> dict[str, Any]:
    gates = config["gates"]
    checks = {
        "integrity": all(integrity.values()),
        "oracle_headroom": primary["oracle_headroom_normalized"]
        >= float(gates["min_oracle_headroom_normalized"]),
        "positive_selective_gain": primary["selective_gain_ms_per_event"]
        > float(gates["min_selective_gain_ms_per_event"]),
        "permutation_support": primary["permutation_upper_tail_p_value"]
        <= float(gates["max_upper_tail_p_value"]),
        "null_activation_controlled": primary["null_activation_rate"]
        <= float(gates["max_null_activation_rate"]),
        "survival_calibration_guardrail": primary["survival_guardrail"]["habs_change_fraction"]
        <= float(gates["max_habs_degradation_fraction"]),
        "minimum_coverage": primary["gate_coverage"] >= float(gates["min_gate_coverage"]),
    }
    if not checks["integrity"]:
        status = "STAGE_A_INTEGRITY_FAIL"
    elif not checks["oracle_headroom"]:
        status = "STOP_ML_TTL_ROUTE"
    elif all(checks.values()):
        status = "CONTINUE_S03_S05"
    else:
        status = "HOLD_AND_DIAGNOSE"
    return {
        "status": status,
        "scientific_decision": False,
        "checks": checks,
        "binding": False,
    }


def _development_split(rows, ratios):
    if not math.isclose(sum(ratios), 1.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to one")
    by_repo: dict[str, list[str]] = {}
    by_program: dict[str, list[EnrichedEvent]] = {}
    for row in rows:
        by_program.setdefault(row.event.program_id, []).append(row)
    for program, values in by_program.items():
        by_repo.setdefault(values[0].event.repo, []).append(program)
    assignments = {}
    for repo in sorted(by_repo):
        programs = sorted(
            by_repo[repo],
            key=lambda program: (
                min(row.event.source_order for row in by_program[program]),
                program,
            ),
        )
        n = len(programs)
        train_n = max(1, int(math.floor(ratios[0] * n)))
        val_n = max(1, int(math.floor(ratios[1] * n))) if n >= 3 else 0
        if train_n + val_n >= n and n >= 3:
            train_n = n - val_n - 1
        for index, program in enumerate(programs):
            assignments[program] = (
                "train" if index < train_n else "validation" if index < train_n + val_n else "test"
            )
    # Tiny repositories cannot populate three sets; hash assignment balances them globally.
    for program in sorted(assignments):
        if len(by_repo[by_program[program][0].event.repo]) < 3:
            bucket = int(hashlib.sha256(program.encode()).hexdigest()[:8], 16) % 5
            assignments[program] = "train" if bucket < 3 else "validation" if bucket == 3 else "test"
    result = tuple(replace(row, split=assignments[row.event.program_id]) for row in rows)
    if any(not {row.event.program_id for row in result if row.split == split} for split in ("train", "validation", "test")):
        raise ValueError("development split produced an empty partition")
    return result


def _validate_split(rows):
    by_program: dict[str, set[str]] = {}
    for row in rows:
        by_program.setdefault(row.event.program_id, set()).add(row.split)
    if any(len(value) != 1 for value in by_program.values()):
        raise ValueError("program appears in multiple splits")


def _split_isolated(rows) -> bool:
    by_program: dict[str, set[str]] = {}
    for row in rows:
        by_program.setdefault(row.event.program_id, set()).add(row.split)
    return all(len(value) == 1 for value in by_program.values())


def _split_rows(rows):
    return tuple(tuple(row for row in rows if row.split == split) for split in ("train", "validation", "test"))


def _data_summary(rows):
    reuse = [row for row in rows if row.event.outcome == "reuse"]
    return {
        "events": len(rows),
        "reuse_events": len(reuse),
        "programs": len({row.event.program_id for row in rows}),
        "repos": len({row.event.repo for row in rows}),
        "profile_counts_reuse": dict(sorted(Counter(row.action_profile for row in reuse).items())),
        "pressure_counts_reuse": dict(sorted(Counter(row.pressure_bin for row in reuse).items())),
        "split_reuse_events": dict(sorted(Counter(row.split for row in reuse).items())),
        "shell_parse_exact_fraction": statistics.fmean(
            bool(row.event.features["action_shell_parse_exact"]) for row in rows
        ),
    }


def _seed_sets_disjoint(config):
    stats = config["statistics"]
    first = set(range(int(stats["calibration_seed"]), int(stats["calibration_seed"]) + int(stats["calibration_permutations"])))
    second = set(range(int(stats["evaluation_seed"]), int(stats["evaluation_seed"]) + int(stats["evaluation_permutations"])))
    return first.isdisjoint(second)


def _ecdf(history, ttl):
    return bisect.bisect_right(history, ttl) / len(history)


def _upper_quantile(values, q):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("quantile requires values")
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _summary(values):
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "q05": _upper_quantile(values, 0.05),
        "q50": _upper_quantile(values, 0.50),
        "q95": _upper_quantile(values, 0.95),
        "max": max(values),
    }


def _render_report(result):
    primary = result["primary"]
    decision = result["decision"]
    lines = [
        "# E1 Selective ML-TTL Stage-A Report",
        "",
        "## Material Passport",
        "",
        "- Origin Skill: academic-research-suite / experiment-agent",
        "- Origin Mode: validate",
        f"- Verification Status: {decision['status']}",
        "- Scientific Decision: false (non-binding early screen)",
        "",
        "## Primary result",
        "",
        f"- Selected profiles: {', '.join(primary['selected_profiles']) or 'none'}",
        f"- Selective utility gain: {primary['selective_gain_ms_per_event']:.6f} ms/event",
        f"- 95% program-bootstrap CI: [{primary['selective_gain_95ci_ms_per_event'][0]:.6f}, {primary['selective_gain_95ci_ms_per_event'][1]:.6f}]",
        f"- Normalized gain: {100 * primary['selective_gain_normalized']:.3f}%",
        f"- Oracle headroom: {100 * primary['oracle_headroom_normalized']:.3f}%",
        f"- Gate coverage: {100 * primary['gate_coverage']:.3f}%",
        f"- Permutation p-value: {primary['permutation_upper_tail_p_value']:.6f}",
        f"- Null activation rate: {100 * primary['null_activation_rate']:.3f}%",
        f"- HABS change: {100 * primary['survival_guardrail']['habs_change_fraction']:.3f}%",
        "",
        "## Decision",
        "",
        f"`{decision['status']}`",
        "",
        "This screen estimates offline TTL utility on observed continuation reuse gaps. It does not measure end-to-end workflow latency, throughput, GPU KV occupancy, or recomputation savings.",
        "",
    ]
    return "\n".join(lines)


def _resolve(value):
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root is not an object: {path}")
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
