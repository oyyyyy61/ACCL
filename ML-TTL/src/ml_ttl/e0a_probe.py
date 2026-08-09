"""Offline probe for feature-aware TTL prediction value."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import statistics
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_BRIER_HORIZONS_MS = (25.0, 50.0, 75.0, 100.0, 150.0,
                             200.0, 400.0, 800.0)


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for the controlled TTL value probe."""

    seeds: int = 20
    train_samples: int = 2000
    validation_samples: int = 500
    test_samples: int = 10000
    fast_mean_ms: float = 50.0
    slow_mean_ms: float = 400.0
    duration_cv: float = 0.5
    slow_fraction: float = 0.5
    benefit_ms: float = 200.0
    max_ttl_ms: float = 1000.0
    min_validation_gain_ms: float = 2.0
    bootstrap_resamples: int = 10000
    bootstrap_seed: int = 20260728


@dataclass(frozen=True)
class ToolEvent:
    """One invocation of a shared tool with a decision-time task feature."""

    duration_ms: float
    large_payload: bool


@dataclass(frozen=True)
class SurvivalStump:
    """A depth-one conditional survival model with empirical leaf CDFs."""

    root_history_ms: tuple[float, ...]
    leaf_history_ms: tuple[tuple[float, ...], tuple[float, ...]]
    root_ttl_ms: float
    leaf_ttl_ms: tuple[float, float]
    validation_gain_ms: float
    use_split: bool

    def ttl_ms(self, event: ToolEvent) -> float:
        if not self.use_split:
            return self.root_ttl_ms
        return self.leaf_ttl_ms[int(event.large_payload)]

    def finish_probability(self, event: ToolEvent, ttl_ms: float) -> float:
        history = self.root_history_ms
        if self.use_split:
            history = self.leaf_history_ms[int(event.large_payload)]
        return empirical_cdf(history, ttl_ms)


def empirical_cdf(sorted_history_ms: tuple[float, ...], ttl_ms: float) -> float:
    """Return the empirical probability of finishing within ``ttl_ms``."""
    if not sorted_history_ms:
        return 0.0
    count = bisect.bisect_right(sorted_history_ms, ttl_ms)
    return count / len(sorted_history_ms)


def paper_utility_ms(duration_ms: float, ttl_ms: float,
                     benefit_ms: float) -> float:
    """Evaluate the realized utility induced by the paper's TTL objective."""
    return benefit_ms * float(duration_ms <= ttl_ms) - ttl_ms


def select_ecdf_ttl_ms(
    sorted_history_ms: tuple[float, ...],
    candidates_ms: tuple[float, ...],
    benefit_ms: float,
) -> float:
    """Select TTL with the paper's per-tool ECDF objective."""
    best_ttl_ms = 0.0
    best_expected_utility_ms = 0.0
    for ttl_ms in candidates_ms:
        expected_utility_ms = (
            empirical_cdf(sorted_history_ms, ttl_ms) * benefit_ms - ttl_ms
        )
        if expected_utility_ms > best_expected_utility_ms:
            best_ttl_ms = ttl_ms
            best_expected_utility_ms = expected_utility_ms
    return best_ttl_ms


def fit_survival_stump(
    train: tuple[ToolEvent, ...],
    validation: tuple[ToolEvent, ...],
    candidates_ms: tuple[float, ...],
    benefit_ms: float,
    min_validation_gain_ms: float,
) -> SurvivalStump:
    """Fit a feature-aware empirical survival stump."""
    root_history = tuple(sorted(event.duration_ms for event in train))
    leaves = tuple(
        tuple(
            sorted(
                event.duration_ms
                for event in train
                if event.large_payload is bool(leaf_index)
            )
        )
        for leaf_index in range(2)
    )
    if any(not leaf for leaf in leaves):
        raise ValueError("each survival-tree leaf needs training observations")
    root_ttl_ms = select_ecdf_ttl_ms(
        root_history,
        candidates_ms,
        benefit_ms,
    )
    leaf_ttls_ms = tuple(
        select_ecdf_ttl_ms(leaf, candidates_ms, benefit_ms) for leaf in leaves
    )
    root_utility_ms = statistics.fmean(
        paper_utility_ms(event.duration_ms, root_ttl_ms, benefit_ms)
        for event in validation
    )
    split_utility_ms = statistics.fmean(
        paper_utility_ms(
            event.duration_ms,
            leaf_ttls_ms[int(event.large_payload)],
            benefit_ms,
        )
        for event in validation
    )
    validation_gain_ms = split_utility_ms - root_utility_ms
    return SurvivalStump(
        root_history_ms=root_history,
        leaf_history_ms=leaves,
        root_ttl_ms=root_ttl_ms,
        leaf_ttl_ms=(leaf_ttls_ms[0], leaf_ttls_ms[1]),
        validation_gain_ms=validation_gain_ms,
        use_split=validation_gain_ms > min_validation_gain_ms,
    )


def run_probe(config: ProbeConfig) -> dict[str, Any]:
    """Run signal and shuffled-feature scenarios over paired random seeds."""
    _validate_config(config)
    signal_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []
    paired_inputs_verified = True
    for seed in range(config.seeds):
        rng = random.Random(seed)
        train = _generate_events(rng, config.train_samples, config)
        validation = _generate_events(rng, config.validation_samples, config)
        test = _generate_events(rng, config.test_samples, config)
        candidates_ms = _candidate_ttls(train, config.max_ttl_ms)
        signal = _run_scenario(
            train,
            validation,
            test,
            candidates_ms,
            config,
            signal_available=True,
        )
        control_rng = random.Random(1_000_000 + seed)
        shuffled_train = _shuffle_features(train, control_rng)
        shuffled_validation = _shuffle_features(validation, control_rng)
        shuffled_test = _shuffle_features(test, control_rng)
        control = _run_scenario(
            shuffled_train,
            shuffled_validation,
            shuffled_test,
            candidates_ms,
            config,
            signal_available=False,
        )
        duration_hash = _duration_hash(test)
        paired_inputs_verified &= duration_hash == _duration_hash(shuffled_test)
        signal_rows.append({"seed": seed, "duration_hash": duration_hash,
                            **signal})
        control_rows.append({"seed": seed, "duration_hash": duration_hash,
                             **control})
    signal_summary = _summarize_rows(signal_rows, config)
    control_summary = _summarize_rows(control_rows, config)
    gates = _evaluate_gates(
        signal_rows,
        signal_summary,
        control_summary,
        paired_inputs_verified,
        config,
    )
    return {
        "experiment": "continuum_ttl_ml_value_probe_v1",
        "question": (
            "Can a feature-aware survival model improve held-out paper utility "
            "over per-tool ECDF when one tool has predictable task heterogeneity?"
        ),
        "config": asdict(config),
        "fixed_design": {
            "tool_name": "database_query",
            "task_feature": "large_payload",
            "baseline": "paper per-tool ECDF",
            "ml_model": "validated depth-one empirical survival tree",
            "utility": "benefit_ms * I(duration_ms <= ttl_ms) - ttl_ms",
            "shared_candidates": True,
            "shared_test_events": True,
            "control": "task feature shuffled within each data split",
        },
        "paired_inputs_verified": paired_inputs_verified,
        "signal": signal_summary,
        "shuffled_control": control_summary,
        "gates": gates,
        "per_seed": {
            "signal": signal_rows,
            "shuffled_control": control_rows,
        },
        "claim_boundary": (
            "A pass establishes synthetic decision-value headroom. It does not "
            "establish gains on real traces or end-to-end scheduler speedup."
        ),
    }


def _run_scenario(
    train: tuple[ToolEvent, ...],
    validation: tuple[ToolEvent, ...],
    test: tuple[ToolEvent, ...],
    candidates_ms: tuple[float, ...],
    config: ProbeConfig,
    *,
    signal_available: bool,
) -> dict[str, Any]:
    stump = fit_survival_stump(
        train,
        validation,
        candidates_ms,
        config.benefit_ms,
        config.min_validation_gain_ms,
    )
    oracle_ttls_ms = tuple(
        _select_oracle_ttl_ms(
            candidates_ms,
            config,
            large_payload=bool(leaf_index),
            signal_available=signal_available,
        )
        for leaf_index in range(2)
    )
    ecdf_utilities: list[float] = []
    ml_utilities: list[float] = []
    oracle_utilities: list[float] = []
    ecdf_hits = 0
    ml_hits = 0
    for event in test:
        ecdf_ttl_ms = stump.root_ttl_ms
        ml_ttl_ms = stump.ttl_ms(event)
        oracle_ttl_ms = oracle_ttls_ms[int(event.large_payload)]
        ecdf_utilities.append(
            paper_utility_ms(event.duration_ms, ecdf_ttl_ms, config.benefit_ms)
        )
        ml_utilities.append(
            paper_utility_ms(event.duration_ms, ml_ttl_ms, config.benefit_ms)
        )
        oracle_utilities.append(
            paper_utility_ms(event.duration_ms, oracle_ttl_ms, config.benefit_ms)
        )
        ecdf_hits += event.duration_ms <= ecdf_ttl_ms
        ml_hits += event.duration_ms <= ml_ttl_ms
    ecdf_utility_ms = statistics.fmean(ecdf_utilities)
    ml_utility_ms = statistics.fmean(ml_utilities)
    oracle_utility_ms = statistics.fmean(oracle_utilities)
    ecdf_brier = _brier_score(test, stump, conditional=False)
    ml_brier = _brier_score(test, stump, conditional=True)
    return {
        "ecdf_utility_ms": ecdf_utility_ms,
        "ml_utility_ms": ml_utility_ms,
        "ml_gain_ms": ml_utility_ms - ecdf_utility_ms,
        "oracle_utility_ms": oracle_utility_ms,
        "ecdf_regret_ms": oracle_utility_ms - ecdf_utility_ms,
        "ml_regret_ms": oracle_utility_ms - ml_utility_ms,
        "ecdf_brier": ecdf_brier,
        "ml_brier": ml_brier,
        "ecdf_hit_rate": ecdf_hits / len(test),
        "ml_hit_rate": ml_hits / len(test),
        "ecdf_ttl_ms": stump.root_ttl_ms,
        "ml_fast_ttl_ms": stump.ttl_ms(ToolEvent(1.0, False)),
        "ml_slow_ttl_ms": stump.ttl_ms(ToolEvent(1.0, True)),
        "oracle_fast_ttl_ms": oracle_ttls_ms[0],
        "oracle_slow_ttl_ms": oracle_ttls_ms[1],
        "validation_gain_ms": stump.validation_gain_ms,
        "split_selected": stump.use_split,
        "candidate_count": len(candidates_ms),
    }


def _brier_score(
    test: tuple[ToolEvent, ...],
    stump: SurvivalStump,
    *,
    conditional: bool,
) -> float:
    squared_errors = 0.0
    for ttl_ms in DEFAULT_BRIER_HORIZONS_MS:
        root_probability = empirical_cdf(stump.root_history_ms, ttl_ms)
        for event in test:
            probability = root_probability
            if conditional:
                probability = stump.finish_probability(event, ttl_ms)
            outcome = float(event.duration_ms <= ttl_ms)
            squared_errors += (probability - outcome) ** 2
    return squared_errors / (len(test) * len(DEFAULT_BRIER_HORIZONS_MS))


def _summarize_rows(
    rows: list[dict[str, Any]],
    config: ProbeConfig,
) -> dict[str, Any]:
    numeric_keys = (
        "ecdf_utility_ms",
        "ml_utility_ms",
        "ml_gain_ms",
        "oracle_utility_ms",
        "ecdf_regret_ms",
        "ml_regret_ms",
        "ecdf_brier",
        "ml_brier",
        "ecdf_hit_rate",
        "ml_hit_rate",
        "ecdf_ttl_ms",
        "ml_fast_ttl_ms",
        "ml_slow_ttl_ms",
        "oracle_fast_ttl_ms",
        "oracle_slow_ttl_ms",
        "validation_gain_ms",
    )
    summary = {
        key: statistics.fmean(float(row[key]) for row in rows)
        for key in numeric_keys
    }
    gain_values = [float(row["ml_gain_ms"]) for row in rows]
    summary["ml_gain_95ci_ms"] = list(
        _bootstrap_mean_ci(
            gain_values,
            config.bootstrap_resamples,
            config.bootstrap_seed,
        )
    )
    ecdf_regret = float(summary["ecdf_regret_ms"])
    summary["regret_reduction_pct"] = (
        100.0 * (ecdf_regret - float(summary["ml_regret_ms"])) / ecdf_regret
        if abs(ecdf_regret) > 1e-12
        else 0.0
    )
    ecdf_brier = float(summary["ecdf_brier"])
    summary["brier_reduction_pct"] = (
        100.0 * (ecdf_brier - float(summary["ml_brier"])) / ecdf_brier
        if ecdf_brier > 0.0
        else 0.0
    )
    summary["positive_gain_seeds"] = sum(
        float(row["ml_gain_ms"]) > 0.0 for row in rows
    )
    summary["split_selected_seeds"] = sum(
        bool(row["split_selected"]) for row in rows
    )
    return summary


def _evaluate_gates(
    signal_rows: list[dict[str, Any]],
    signal: dict[str, Any],
    control: dict[str, Any],
    paired_inputs_verified: bool,
    config: ProbeConfig,
) -> dict[str, Any]:
    signal_ci = signal["ml_gain_95ci_ms"]
    control_ci = control["ml_gain_95ci_ms"]
    fast_slow_separation = sum(
        float(row["ml_fast_ttl_ms"]) > 50.0
        and float(row["ml_slow_ttl_ms"]) == 0.0
        for row in signal_rows
    )
    checks = {
        "signal_gain_ci_lower_gt_10ms": float(signal_ci[0]) > 10.0,
        "regret_reduction_ge_25pct": (
            float(signal["regret_reduction_pct"]) >= 25.0
        ),
        "brier_reduction_ge_10pct": (
            float(signal["brier_reduction_pct"]) >= 10.0
        ),
        "positive_gain_at_least_18_of_20_scaled": (
            int(signal["positive_gain_seeds"])
            >= math.ceil(0.9 * config.seeds)
        ),
        "fast_slow_ttl_separation_at_least_90pct": (
            fast_slow_separation >= math.ceil(0.9 * config.seeds)
        ),
        "control_abs_gain_lt_2ms": abs(float(control["ml_gain_ms"])) < 2.0,
        "control_ci_contains_zero": (
            float(control_ci[0]) <= 0.0 <= float(control_ci[1])
        ),
        "paired_inputs_verified": paired_inputs_verified,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _generate_events(
    rng: random.Random,
    count: int,
    config: ProbeConfig,
) -> tuple[ToolEvent, ...]:
    sigma_squared = math.log1p(config.duration_cv**2)
    sigma = math.sqrt(sigma_squared)
    events: list[ToolEvent] = []
    for _ in range(count):
        large_payload = rng.random() < config.slow_fraction
        mean_ms = (
            config.slow_mean_ms if large_payload else config.fast_mean_ms
        )
        mu = math.log(mean_ms) - sigma_squared / 2.0
        duration_ms = rng.lognormvariate(mu, sigma)
        events.append(ToolEvent(duration_ms, large_payload))
    return tuple(events)


def _shuffle_features(
    events: tuple[ToolEvent, ...],
    rng: random.Random,
) -> tuple[ToolEvent, ...]:
    features = [event.large_payload for event in events]
    rng.shuffle(features)
    return tuple(
        ToolEvent(event.duration_ms, large_payload)
        for event, large_payload in zip(events, features)
    )


def _candidate_ttls(
    train: tuple[ToolEvent, ...],
    max_ttl_ms: float,
) -> tuple[float, ...]:
    return tuple(
        sorted(
            {
                0.0,
                *(min(event.duration_ms, max_ttl_ms) for event in train),
            }
        )
    )


def _select_oracle_ttl_ms(
    candidates_ms: tuple[float, ...],
    config: ProbeConfig,
    *,
    large_payload: bool,
    signal_available: bool,
) -> float:
    best_ttl_ms = 0.0
    best_expected_utility_ms = 0.0
    for ttl_ms in candidates_ms:
        if signal_available:
            mean_ms = (
                config.slow_mean_ms if large_payload else config.fast_mean_ms
            )
            probability = _lognormal_cdf(
                ttl_ms,
                mean_ms,
                config.duration_cv,
            )
        else:
            fast_probability = _lognormal_cdf(
                ttl_ms,
                config.fast_mean_ms,
                config.duration_cv,
            )
            slow_probability = _lognormal_cdf(
                ttl_ms,
                config.slow_mean_ms,
                config.duration_cv,
            )
            probability = (
                (1.0 - config.slow_fraction) * fast_probability
                + config.slow_fraction * slow_probability
            )
        expected_utility_ms = probability * config.benefit_ms - ttl_ms
        if expected_utility_ms > best_expected_utility_ms:
            best_ttl_ms = ttl_ms
            best_expected_utility_ms = expected_utility_ms
    return best_ttl_ms


def _lognormal_cdf(ttl_ms: float, mean_ms: float, cv: float) -> float:
    if ttl_ms <= 0.0:
        return 0.0
    sigma_squared = math.log1p(cv**2)
    sigma = math.sqrt(sigma_squared)
    mu = math.log(mean_ms) - sigma_squared / 2.0
    z_score = (math.log(ttl_ms) - mu) / sigma
    return 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))


def _bootstrap_mean_ci(
    values: list[float],
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    if len(values) == 1 or resamples == 0:
        mean = statistics.fmean(values)
        return mean, mean
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choices(values, k=len(values)))
        for _ in range(resamples)
    )
    lower_index = int(0.025 * (len(means) - 1))
    upper_index = int(0.975 * (len(means) - 1))
    return means[lower_index], means[upper_index]


def _duration_hash(events: tuple[ToolEvent, ...]) -> str:
    digest = hashlib.sha256()
    for event in events:
        digest.update(struct.pack("!d", event.duration_ms))
    return digest.hexdigest()


def _validate_config(config: ProbeConfig) -> None:
    if config.seeds <= 0:
        raise ValueError("seeds must be positive")
    if min(
        config.train_samples,
        config.validation_samples,
        config.test_samples,
    ) <= 0:
        raise ValueError("all split sizes must be positive")
    if not 0.0 < config.slow_fraction < 1.0:
        raise ValueError("slow_fraction must be between zero and one")
    if min(
        config.fast_mean_ms,
        config.slow_mean_ms,
        config.duration_cv,
        config.benefit_ms,
        config.max_ttl_ms,
    ) <= 0.0:
        raise ValueError("duration and utility parameters must be positive")
    if config.bootstrap_resamples < 0:
        raise ValueError("bootstrap_resamples must be non-negative")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--train-samples", type=int, default=2000)
    parser.add_argument("--validation-samples", type=int, default=500)
    parser.add_argument("--test-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    """Run the probe from the command line."""
    args = _parse_args()
    config = ProbeConfig(
        seeds=args.seeds,
        train_samples=args.train_samples,
        validation_samples=args.validation_samples,
        test_samples=args.test_samples,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    result = run_probe(config)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
