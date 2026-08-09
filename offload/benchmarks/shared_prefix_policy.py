"""Shared-prefix protection policy for multi-agent KV cache reuse."""

from dataclasses import dataclass

from offload.core.policy import SegmentAction
from offload.core.types import KVBlockEntry, SegmentType


@dataclass(frozen=True)
class SharedPrefixPolicyConfig:
    enabled: bool = True
    l0_protect_score: float = 1.0
    l1_base_score: float = 0.72
    shared_ref_bonus: float = 0.04
    recompute_cost_weight: float = 0.15
    high_pressure_threshold: float = 0.85
    protect_threshold: float = 0.85
    keep_gpu_threshold: float = 0.65
    offload_threshold: float = 0.35
    max_recompute_cost_tokens: int = 4096


@dataclass(frozen=True)
class SharedPrefixDecision:
    request_id: str
    logical_block_id: int
    segment_type: SegmentType
    action_hint: SegmentAction
    shared_score: float
    reason: str


class SharedPrefixPolicy:
    """Scores L0/L1 prefix blocks by reuse fanout and recompute cost."""

    def __init__(self, config: SharedPrefixPolicyConfig | None = None) -> None:
        self.config = config or SharedPrefixPolicyConfig()

    def decide(
        self,
        entry: KVBlockEntry,
        *,
        recompute_cost_tokens: int = 0,
        active_ref_count: int | None = None,
        gpu_pressure: float | None = None,
        workflow_finished: bool = False,
    ) -> SharedPrefixDecision:
        if not self.config.enabled:
            return self._decision(entry, SegmentAction.KEEP_GPU, 0.0, "policy disabled")

        if workflow_finished and entry.segment_type == SegmentType.L0:
            return self._decision(
                entry,
                SegmentAction.MARK_RECLAIMABLE,
                0.0,
                "workflow finished",
            )

        if entry.segment_type not in {SegmentType.L0, SegmentType.L1}:
            return self._decision(
                entry,
                SegmentAction.KEEP_GPU,
                0.0,
                f"{entry.segment_type} is not a shared prefix",
            )

        ref_count = active_ref_count if active_ref_count is not None else entry.ref_count
        score = self._score(entry, ref_count, recompute_cost_tokens)
        pressure_high = (
            gpu_pressure is not None and gpu_pressure >= self.config.high_pressure_threshold
        )

        if entry.segment_type == SegmentType.L0:
            return self._decision(
                entry,
                SegmentAction.PROTECT,
                score,
                f"L0 active workflow root prefix ref_count={ref_count}",
            )

        if score >= self.config.protect_threshold:
            return self._decision(
                entry,
                SegmentAction.PROTECT,
                score,
                f"L1 high fanout ref_count={ref_count}",
            )
        if score >= self.config.keep_gpu_threshold and not pressure_high:
            return self._decision(
                entry,
                SegmentAction.KEEP_GPU,
                score,
                f"L1 shared prefix ref_count={ref_count}",
            )
        if score >= self.config.offload_threshold:
            if not pressure_high:
                return self._decision(
                    entry,
                    SegmentAction.OFFLOAD_ELIGIBLE,
                    score,
                    f"L1 offload eligible under pressure={pressure_high}",
                )
            return self._decision(
                entry,
                SegmentAction.OFFLOAD_CPU,
                score,
                f"L1 offloadable under pressure={pressure_high}",
            )
        return self._decision(
            entry,
            SegmentAction.MARK_RECLAIMABLE,
            score,
            f"L1 low reuse ref_count={ref_count}",
        )

    def decide_many(
        self,
        entries: list[KVBlockEntry],
        *,
        recompute_cost_by_logical_id: dict[int, int] | None = None,
        active_ref_count_by_logical_id: dict[int, int] | None = None,
        gpu_pressure: float | None = None,
        workflow_finished: bool = False,
    ) -> list[SharedPrefixDecision]:
        recompute_cost_by_logical_id = recompute_cost_by_logical_id or {}
        active_ref_count_by_logical_id = active_ref_count_by_logical_id or {}
        return [
            self.decide(
                entry,
                recompute_cost_tokens=recompute_cost_by_logical_id.get(
                    entry.logical_block_id,
                    0,
                ),
                active_ref_count=active_ref_count_by_logical_id.get(
                    entry.logical_block_id
                ),
                gpu_pressure=gpu_pressure,
                workflow_finished=workflow_finished,
            )
            for entry in entries
        ]

    def _score(
        self,
        entry: KVBlockEntry,
        ref_count: int,
        recompute_cost_tokens: int,
    ) -> float:
        if entry.segment_type == SegmentType.L0:
            return self.config.l0_protect_score
        ref_bonus = max(0, ref_count - 1) * self.config.shared_ref_bonus
        cost_ratio = min(
            max(recompute_cost_tokens, 0) / self.config.max_recompute_cost_tokens,
            1.0,
        )
        score = (
            self.config.l1_base_score
            + ref_bonus
            + cost_ratio * self.config.recompute_cost_weight
        )
        return min(score, 1.0)

    @staticmethod
    def _decision(
        entry: KVBlockEntry,
        action_hint: SegmentAction,
        shared_score: float,
        reason: str,
    ) -> SharedPrefixDecision:
        return SharedPrefixDecision(
            request_id=entry.request_id,
            logical_block_id=entry.logical_block_id,
            segment_type=entry.segment_type,
            action_hint=action_hint,
            shared_score=round(shared_score, 4),
            reason=reason,
        )
