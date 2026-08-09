"""Continuum-style TTL cost model and request metadata."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContinuumTTLConfig:
    history_threshold: int = 100
    history_window: int = 512
    cold_start_tool_ms: float = 100.0
    initial_queue_wait_ms: float = 0.0
    min_ttl_ms: float = 0.0
    max_ttl_ms: float = 5000.0
    min_natural_prefix_eviction_probability: float = 0.5
    candidate_multipliers: tuple[float, ...] = (
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
    )


@dataclass(frozen=True)
class PrefillCostModel:
    """Estimate no-contention prefill time from profiled context sizes."""

    fit_mode: str
    points: tuple[tuple[int, float], ...]
    coefficients: tuple[float, float, float] | None = None
    scale_tokens: float = 1.0
    ms_per_token: float | None = None

    @classmethod
    def from_ms_per_token(cls, ms_per_token: float) -> PrefillCostModel:
        value = _nonnegative_finite(ms_per_token, "ms_per_token")
        return cls(
            fit_mode="per_token",
            points=(),
            ms_per_token=value,
        )

    @classmethod
    def from_profile_samples(
        cls,
        samples: Iterable[dict[str, Any]],
        *,
        fit_mode: str,
    ) -> PrefillCostModel:
        if fit_mode not in {"piecewise", "quadratic"}:
            raise ValueError(f"unsupported prefill fit mode: {fit_mode}")
        by_tokens: dict[int, float] = {}
        for sample in samples:
            tokens = int(sample["prompt_tokens"])
            if tokens <= 0:
                raise ValueError("prefill profile prompt_tokens must be positive")
            by_tokens[tokens] = _nonnegative_finite(
                sample["wall_ms"],
                "prefill wall_ms",
            )
        points = tuple(sorted(by_tokens.items()))
        if not points:
            raise ValueError("prefill profile requires at least one sample")
        if fit_mode == "quadratic" and len(points) >= 3:
            scale_tokens = float(max(tokens for tokens, _ in points))
            normalized = [
                (tokens / scale_tokens, wall_ms) for tokens, wall_ms in points
            ]
            coefficients = _quadratic_least_squares(normalized)
            return cls(
                fit_mode=fit_mode,
                points=points,
                coefficients=coefficients,
                scale_tokens=scale_tokens,
            )
        return cls(fit_mode="piecewise", points=points)

    def estimate_ms(self, prompt_tokens: int) -> float:
        tokens = max(0, int(prompt_tokens))
        if self.ms_per_token is not None:
            return tokens * self.ms_per_token
        if self.coefficients is not None:
            normalized = tokens / max(1.0, self.scale_tokens)
            intercept, linear, quadratic = self.coefficients
            return max(
                0.0,
                intercept + linear * normalized + quadratic * normalized**2,
            )
        return _piecewise_estimate(float(tokens), self.points)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fit_mode": self.fit_mode,
            "points": [
                {"prompt_tokens": tokens, "wall_ms": round(wall_ms, 6)}
                for tokens, wall_ms in self.points
            ],
            "coefficients": (
                [round(value, 12) for value in self.coefficients]
                if self.coefficients is not None
                else None
            ),
            "scale_tokens": round(self.scale_tokens, 6),
            "ms_per_token": self.ms_per_token,
        }


class ContinuumTTLController:
    """Select TTL by maximizing the expected net benefit from Continuum."""

    def __init__(self, config: ContinuumTTLConfig | None = None) -> None:
        self.config = config or ContinuumTTLConfig()
        self._global_tool_ms: deque[float] = deque(maxlen=self.config.history_window)
        self._tool_ms: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self.config.history_window)
        )
        self._queue_wait_ms: deque[float] = deque(maxlen=self.config.history_window)

    def observe_tool_duration(self, tool_name: str, duration_ms: float) -> None:
        duration = _nonnegative_finite(duration_ms, "tool duration")
        self._global_tool_ms.append(duration)
        self._tool_ms[tool_name].append(duration)

    def observe_evicted_queue_wait(self, queue_wait_ms: float) -> None:
        self._queue_wait_ms.append(_nonnegative_finite(queue_wait_ms, "queue wait"))

    def load_state(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != "continuum_ttl_history_v1":
            raise ValueError("unsupported Continuum history schema")
        global_values = _history_values(
            state.get("global_tool_durations_ms", ()),
            "global_tool_durations_ms",
        )
        queue_values = _history_values(
            state.get("evicted_queue_wait_ms", ()),
            "evicted_queue_wait_ms",
        )
        raw_tools = state.get("tool_durations_ms", {})
        if not isinstance(raw_tools, dict):
            raise ValueError("tool_durations_ms must be an object")
        tool_values = {
            str(tool_name): _history_values(values, str(tool_name))
            for tool_name, values in raw_tools.items()
        }
        self._global_tool_ms.clear()
        self._queue_wait_ms.clear()
        self._tool_ms.clear()
        self._global_tool_ms.extend(global_values)
        self._queue_wait_ms.extend(queue_values)
        for tool_name, values in tool_values.items():
            self._tool_ms[tool_name].extend(values)

    def export_state(self) -> dict[str, Any]:
        return {
            "schema_version": "continuum_ttl_history_v1",
            "global_tool_durations_ms": list(self._global_tool_ms),
            "tool_durations_ms": {
                tool_name: list(values)
                for tool_name, values in sorted(self._tool_ms.items())
            },
            "evicted_queue_wait_ms": list(self._queue_wait_ms),
        }

    def history_summary(self) -> dict[str, Any]:
        threshold = max(0, self.config.history_threshold)
        per_tool = {
            tool_name: len(values)
            for tool_name, values in sorted(self._tool_ms.items())
        }
        return {
            "global_tool_samples": len(self._global_tool_ms),
            "evicted_queue_wait_samples": len(self._queue_wait_ms),
            "per_tool_samples": per_tool,
            "history_threshold": threshold,
            "global_ready": len(self._global_tool_ms) > threshold,
            "tool_ready": {
                tool_name: count > threshold for tool_name, count in per_tool.items()
            },
        }

    @property
    def average_queue_wait_ms(self) -> float:
        if self._queue_wait_ms:
            return statistics.fmean(self._queue_wait_ms)
        return max(0.0, self.config.initial_queue_wait_ms)

    def select_ttl_ms(
        self,
        *,
        tool_name: str,
        prefill_reload_ms: float,
        memoryfulness: float,
        natural_prefix_eviction_probability: float = 1.0,
    ) -> tuple[float, dict[str, Any]]:
        history, history_source = self._select_history(tool_name)
        candidates = self._candidate_ttls(history)
        queue_wait_ms = self.average_queue_wait_ms
        raw_benefit_ms = max(0.0, float(prefill_reload_ms)) + (
            queue_wait_ms * float(memoryfulness)
        )
        eviction_probability = min(
            1.0,
            _nonnegative_finite(
                natural_prefix_eviction_probability,
                "natural prefix eviction probability",
            ),
        )
        retention_guard_applied = (
            eviction_probability < self.config.min_natural_prefix_eviction_probability
        )
        benefit_ms = 0.0 if retention_guard_applied else raw_benefit_ms
        if not history:
            exponential_optimum = self._cold_start_optimum_ms(benefit_ms)
            candidates = sorted({*candidates, exponential_optimum})
        best_ttl_ms = 0.0
        best_reward_ms = 0.0
        rewards: list[tuple[float, float, float]] = []
        for ttl_ms in candidates:
            probability = self._finish_probability(ttl_ms, history)
            reward_ms = probability * benefit_ms - ttl_ms
            rewards.append((ttl_ms, probability, reward_ms))
            if reward_ms > best_reward_ms:
                best_ttl_ms = ttl_ms
                best_reward_ms = reward_ms
        best_ttl_ms = self._clamp_ttl(best_ttl_ms)
        return best_ttl_ms, {
            "history_source": history_source,
            "history_samples": len(history),
            "queue_wait_ms": round(queue_wait_ms, 6),
            "memoryfulness": round(float(memoryfulness), 6),
            "prefill_reload_ms": round(float(prefill_reload_ms), 6),
            "raw_benefit_ms": round(raw_benefit_ms, 6),
            "natural_prefix_eviction_probability": round(
                eviction_probability,
                6,
            ),
            "min_natural_prefix_eviction_probability": round(
                self.config.min_natural_prefix_eviction_probability,
                6,
            ),
            "natural_retention_guard_applied": retention_guard_applied,
            "benefit_ms": round(benefit_ms, 6),
            "selected_ttl_ms": round(best_ttl_ms, 6),
            "selected_reward_ms": round(best_reward_ms, 6),
            "candidate_count": len(rewards),
        }

    def _select_history(self, tool_name: str) -> tuple[tuple[float, ...], str]:
        threshold = max(0, self.config.history_threshold)
        tool_history = self._tool_ms.get(tool_name, ())
        if len(tool_history) > threshold:
            return tuple(tool_history), "tool"
        if len(self._global_tool_ms) > threshold:
            return tuple(self._global_tool_ms), "global"
        return (), "cold_start_exponential"

    def _candidate_ttls(self, history: tuple[float, ...]) -> list[float]:
        if history:
            candidates = {0.0, *(self._clamp_ttl(value) for value in history)}
        else:
            mean_ms = max(1e-6, self.config.cold_start_tool_ms)
            candidates = {
                self._clamp_ttl(mean_ms * multiplier)
                for multiplier in self.config.candidate_multipliers
            }
        return sorted(candidates)

    def _finish_probability(
        self,
        ttl_ms: float,
        history: tuple[float, ...],
    ) -> float:
        if history:
            return sum(value <= ttl_ms for value in history) / len(history)
        mean_ms = max(1e-6, self.config.cold_start_tool_ms)
        return 1.0 - math.exp(-max(0.0, ttl_ms) / mean_ms)

    def _clamp_ttl(self, ttl_ms: float) -> float:
        return min(
            max(float(ttl_ms), self.config.min_ttl_ms),
            self.config.max_ttl_ms,
        )

    def _cold_start_optimum_ms(self, benefit_ms: float) -> float:
        mean_ms = max(1e-6, self.config.cold_start_tool_ms)
        if benefit_ms <= mean_ms:
            return self._clamp_ttl(0.0)
        return self._clamp_ttl(mean_ms * math.log(benefit_ms / mean_ms))


def _nonnegative_finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return number


def _history_values(values: Any, label: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ValueError(f"{label} must be an array")
    return tuple(_nonnegative_finite(value, label) for value in values)


def _piecewise_estimate(
    tokens: float,
    points: tuple[tuple[int, float], ...],
) -> float:
    if tokens <= 0 or not points:
        return 0.0
    if len(points) == 1:
        point_tokens, point_ms = points[0]
        return tokens * point_ms / max(1, point_tokens)
    augmented = ((0, 0.0), *points)
    for (left_tokens, left_ms), (right_tokens, right_ms) in zip(
        augmented,
        augmented[1:],
    ):
        if tokens <= right_tokens:
            width = max(1.0, right_tokens - left_tokens)
            weight = (tokens - left_tokens) / width
            return max(0.0, left_ms + weight * (right_ms - left_ms))
    left_tokens, left_ms = points[-2]
    right_tokens, right_ms = points[-1]
    slope = (right_ms - left_ms) / max(1.0, right_tokens - left_tokens)
    return max(0.0, right_ms + (tokens - right_tokens) * slope)


def _quadratic_least_squares(
    points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    sums = [sum(x**power for x, _ in points) for power in range(5)]
    targets = [sum((x**power) * y for x, y in points) for power in range(3)]
    matrix = [
        [sums[0], sums[1], sums[2], targets[0]],
        [sums[1], sums[2], sums[3], targets[1]],
        [sums[2], sums[3], sums[4], targets[2]],
    ]
    for pivot_index in range(3):
        pivot_row = max(
            range(pivot_index, 3),
            key=lambda index: abs(matrix[index][pivot_index]),
        )
        matrix[pivot_index], matrix[pivot_row] = (
            matrix[pivot_row],
            matrix[pivot_index],
        )
        pivot = matrix[pivot_index][pivot_index]
        if abs(pivot) < 1e-12:
            raise ValueError("prefill profile cannot fit a quadratic curve")
        matrix[pivot_index] = [value / pivot for value in matrix[pivot_index]]
        for row_index in range(3):
            if row_index == pivot_index:
                continue
            factor = matrix[row_index][pivot_index]
            matrix[row_index] = [
                value - factor * pivot_value
                for value, pivot_value in zip(
                    matrix[row_index],
                    matrix[pivot_index],
                )
            ]
    return tuple(matrix[index][3] for index in range(3))  # type: ignore[return-value]


def build_continuum_kv_params(
    *,
    program_id: str,
    program_order: int,
    turn_index: int,
    total_turns: int,
    tool_name: str,
    ttl_ms: float,
    mode: str,
    pin_headroom_fraction: float = 0.0,
    trace_file: str | None = None,
    ttl_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "continuum_enabled": True,
        "continuum_mode": mode,
        "continuum_program_id": program_id,
        "continuum_program_order": int(program_order),
        "continuum_turn_index": int(turn_index),
        "continuum_total_turns": int(total_turns),
        "continuum_last_turn": turn_index + 1 >= total_turns,
        "continuum_tool_name": tool_name,
        "continuum_ttl_ms": max(0.0, float(ttl_ms)),
        "continuum_pin_headroom_fraction": min(
            1.0,
            max(0.0, float(pin_headroom_fraction)),
        ),
    }
    if trace_file:
        params["continuum_trace_file"] = trace_file
    if ttl_decision:
        params["continuum_ttl_decision"] = dict(ttl_decision)
    return params
