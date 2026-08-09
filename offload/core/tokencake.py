"""Tokencake scheduling policies derived from arXiv:2510.18586v2."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TokencakeConfig:
    prediction_hint_weight: float = 0.5
    history_ewma_weight: float = 0.5
    cold_start_function_ms: float = 300.0
    transfer_fixed_ms: float = 0.0
    d2h_ms_per_block: float = 0.015
    h2d_ms_per_block: float = 0.015
    critical_ratio: float = 0.25
    static_priority_weight: float = 1.0
    gpu_usage_high: float = 0.85
    gpu_usage_low: float = 0.60
    reserve_adjustment_step: float = 0.05
    initial_reserve_ratio: float = 0.10
    min_reserve_ratio: float = 0.0
    max_reserve_ratio: float = 0.50
    gradual_reservation_cycles: int = 4

    def __post_init__(self) -> None:
        for name in (
            "prediction_hint_weight",
            "history_ewma_weight",
            "critical_ratio",
            "gpu_usage_high",
            "gpu_usage_low",
            "initial_reserve_ratio",
            "min_reserve_ratio",
            "max_reserve_ratio",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.gpu_usage_low > self.gpu_usage_high:
            raise ValueError("gpu_usage_low must not exceed gpu_usage_high")
        if not self.min_reserve_ratio <= self.initial_reserve_ratio:
            raise ValueError("initial_reserve_ratio is below min_reserve_ratio")
        if not self.initial_reserve_ratio <= self.max_reserve_ratio:
            raise ValueError("initial_reserve_ratio exceeds max_reserve_ratio")
        if self.reserve_adjustment_step < 0:
            raise ValueError("reserve_adjustment_step must be non-negative")
        if self.gradual_reservation_cycles <= 0:
            raise ValueError("gradual_reservation_cycles must be positive")
        for name in (
            "cold_start_function_ms",
            "transfer_fixed_ms",
            "d2h_ms_per_block",
            "h2d_ms_per_block",
            "static_priority_weight",
        ):
            if float(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")


class FunctionDurationPredictor:
    """Per-function EWMA combined with an optional developer hint."""

    def __init__(self, config: TokencakeConfig | None = None) -> None:
        self.config = config or TokencakeConfig()
        self._history_ms: dict[str, float] = {}
        self._observations: dict[str, int] = {}

    def predict(self, function_type: str, developer_hint_ms: float | None) -> float:
        history = self._history_ms.get(function_type)
        hint = _nonnegative_optional(developer_hint_ms)
        if history is None:
            return hint if hint is not None else self.config.cold_start_function_ms
        if hint is None:
            return history
        alpha = self.config.prediction_hint_weight
        return alpha * hint + (1.0 - alpha) * history

    def observe(self, function_type: str, actual_ms: float) -> float:
        actual = _nonnegative(actual_ms, "actual_ms")
        previous = self._history_ms.get(function_type)
        if previous is None:
            updated = actual
        else:
            beta = self.config.history_ewma_weight
            updated = beta * actual + (1.0 - beta) * previous
        self._history_ms[function_type] = updated
        self._observations[function_type] = self._observations.get(function_type, 0) + 1
        return updated

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        return {
            function_type: {
                "ewma_ms": round(value, 6),
                "observations": self._observations.get(function_type, 0),
            }
            for function_type, value in sorted(self._history_ms.items())
        }


@dataclass(frozen=True)
class WaitingRequest:
    request_id: str
    total_tokens: int
    required_blocks: int
    wait_ms: float = 0.0

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id is required")
        if self.total_tokens < 0 or self.required_blocks < 0 or self.wait_ms < 0:
            raise ValueError("waiting request values must be non-negative")


@dataclass(frozen=True)
class TransferEstimate:
    d2h_ms: float
    h2d_ms: float
    total_ms: float


@dataclass(frozen=True)
class TimeSchedulerDecision:
    should_offload: bool
    predicted_function_ms: float
    transfer: TransferEstimate
    scheduling_window_ms: float
    computable_tokens: int
    selected_request_id: str | None
    reason: str


class TimeSchedulerPolicy:
    """Paper Algorithm 1: offload only when the free window has useful work."""

    def __init__(self, config: TokencakeConfig | None = None) -> None:
        self.config = config or TokencakeConfig()

    def transfer_estimate(self, num_blocks: int) -> TransferEstimate:
        if num_blocks < 0:
            raise ValueError("num_blocks must be non-negative")
        d2h = self.config.transfer_fixed_ms + num_blocks * self.config.d2h_ms_per_block
        h2d = self.config.transfer_fixed_ms + num_blocks * self.config.h2d_ms_per_block
        return TransferEstimate(d2h_ms=d2h, h2d_ms=h2d, total_ms=d2h + h2d)

    def decide(
        self,
        *,
        predicted_function_ms: float,
        num_blocks: int,
        throughput_tokens_per_ms: float,
        waiting_requests: tuple[WaitingRequest, ...],
    ) -> TimeSchedulerDecision:
        predicted = _nonnegative(predicted_function_ms, "predicted_function_ms")
        throughput = _nonnegative(
            throughput_tokens_per_ms,
            "throughput_tokens_per_ms",
        )
        transfer = self.transfer_estimate(num_blocks)
        window = max(0.0, predicted - transfer.total_ms)
        capacity = max(0, math.floor(window * throughput))
        if predicted <= transfer.total_ms:
            return TimeSchedulerDecision(
                False,
                predicted,
                transfer,
                window,
                capacity,
                None,
                "function_call_shorter_than_transfer",
            )
        candidates = [
            request
            for request in waiting_requests
            if request.total_tokens <= capacity
            and request.required_blocks <= num_blocks
        ]
        if not candidates:
            return TimeSchedulerDecision(
                False,
                predicted,
                transfer,
                window,
                capacity,
                None,
                "no_waiting_request_fits_window",
            )
        selected = max(
            candidates,
            key=lambda request: (
                request.total_tokens,
                request.wait_ms,
                -request.required_blocks,
                request.request_id,
            ),
        )
        return TimeSchedulerDecision(
            True,
            predicted,
            transfer,
            window,
            capacity,
            selected.request_id,
            "waiting_request_fits_window",
        )


@dataclass(frozen=True)
class AgentSnapshot:
    agent_type: str
    node_depth: int
    node_out_degree: int
    wait_ms: float
    request_tokens: int
    gpu_blocks: int

    def __post_init__(self) -> None:
        if not self.agent_type:
            raise ValueError("agent_type is required")
        if (
            min(
                self.node_depth,
                self.node_out_degree,
                self.request_tokens,
                self.gpu_blocks,
            )
            < 0
            or self.wait_ms < 0
        ):
            raise ValueError("agent snapshot values must be non-negative")


@dataclass(frozen=True)
class AgentPriority:
    agent_type: str
    static: float
    dynamic: float
    combined: float


def hybrid_priority(
    agent: AgentSnapshot,
    *,
    static_weight: float = 1.0,
) -> AgentPriority:
    static = static_weight * agent.node_depth * agent.node_out_degree
    wait = max(1e-6, agent.wait_ms)
    token_ratio = max(1.0, agent.request_tokens / wait)
    dynamic = agent.wait_ms * math.log(token_ratio)
    return AgentPriority(
        agent_type=agent.agent_type,
        static=static,
        dynamic=dynamic,
        combined=static + dynamic,
    )


@dataclass(frozen=True)
class SpaceReservationPlan:
    gpu_usage_ratio: float
    total_reserve_ratio: float
    total_reserved_blocks: int
    critical_agents: tuple[str, ...]
    reserved_blocks_by_agent: dict[str, int]
    priorities: dict[str, AgentPriority]


class SpaceSchedulerPolicy:
    """Paper Algorithm 2 dynamic reserve pool and per-critical-agent shares."""

    def __init__(self, config: TokencakeConfig | None = None) -> None:
        self.config = config or TokencakeConfig()
        self.total_reserve_ratio = self.config.initial_reserve_ratio

    def update(
        self,
        *,
        used_gpu_blocks: int,
        total_gpu_blocks: int,
        agents: tuple[AgentSnapshot, ...],
    ) -> SpaceReservationPlan:
        if total_gpu_blocks <= 0:
            raise ValueError("total_gpu_blocks must be positive")
        if not 0 <= used_gpu_blocks <= total_gpu_blocks:
            raise ValueError("used_gpu_blocks must be within GPU capacity")
        usage_ratio = used_gpu_blocks / total_gpu_blocks
        if usage_ratio >= self.config.gpu_usage_high:
            self.total_reserve_ratio += self.config.reserve_adjustment_step
        elif usage_ratio <= self.config.gpu_usage_low:
            self.total_reserve_ratio -= self.config.reserve_adjustment_step
        self.total_reserve_ratio = min(
            self.config.max_reserve_ratio,
            max(self.config.min_reserve_ratio, self.total_reserve_ratio),
        )
        priorities = {
            agent.agent_type: hybrid_priority(
                agent,
                static_weight=self.config.static_priority_weight,
            )
            for agent in agents
        }
        critical_count = (
            min(
                len(agents), max(1, math.ceil(len(agents) * self.config.critical_ratio))
            )
            if agents
            else 0
        )
        critical = tuple(
            item.agent_type
            for item in sorted(
                agents,
                key=lambda item: (
                    priorities[item.agent_type].combined,
                    item.wait_ms,
                    item.agent_type,
                ),
                reverse=True,
            )[:critical_count]
        )
        total_reserved = math.floor(total_gpu_blocks * self.total_reserve_ratio)
        score_total = sum(max(0.0, priorities[name].combined) for name in critical)
        raw_shares: dict[str, float] = {}
        for name in critical:
            agent = next(item for item in agents if item.agent_type == name)
            memory_ratio = agent.gpu_blocks / total_gpu_blocks
            priority_ratio = (
                max(0.0, priorities[name].combined) / score_total
                if score_total > 0
                else 1.0 / max(1, len(critical))
            )
            raw_shares[name] = (memory_ratio + priority_ratio) / 2.0
        reserved = _bounded_block_shares(raw_shares, total_reserved)
        return SpaceReservationPlan(
            gpu_usage_ratio=usage_ratio,
            total_reserve_ratio=self.total_reserve_ratio,
            total_reserved_blocks=total_reserved,
            critical_agents=critical,
            reserved_blocks_by_agent=reserved,
            priorities=priorities,
        )


def gradual_reservation_targets(target_blocks: int, cycles: int) -> tuple[int, ...]:
    if target_blocks < 0:
        raise ValueError("target_blocks must be non-negative")
    if cycles <= 0:
        raise ValueError("cycles must be positive")
    if target_blocks == 0:
        return ()
    targets = {
        min(target_blocks, max(1, math.ceil(target_blocks * index / cycles)))
        for index in range(1, cycles + 1)
    }
    targets.add(target_blocks)
    return tuple(sorted(targets))


def _bounded_block_shares(
    raw_shares: dict[str, float],
    total_blocks: int,
) -> dict[str, int]:
    if total_blocks <= 0 or not raw_shares:
        return {name: 0 for name in raw_shares}
    total_weight = sum(max(0.0, value) for value in raw_shares.values())
    if total_weight <= 0:
        total_weight = float(len(raw_shares))
        raw_shares = {name: 1.0 for name in raw_shares}
    exact = {
        name: total_blocks * max(0.0, value) / total_weight
        for name, value in raw_shares.items()
    }
    allocated = {name: math.floor(value) for name, value in exact.items()}
    remaining = total_blocks - sum(allocated.values())
    for name in sorted(
        exact,
        key=lambda item: (exact[item] - allocated[item], item),
        reverse=True,
    )[:remaining]:
        allocated[name] += 1
    return allocated


def _nonnegative(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _nonnegative_optional(value: float | None) -> float | None:
    return None if value is None else _nonnegative(value, "developer_hint_ms")
