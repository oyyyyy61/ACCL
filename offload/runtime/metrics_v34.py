"""v3.4 correctness and hit-ratio metrics."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class HitRatioMetrics:
    required_blocks: int = 0
    gpu_ready_hits: int = 0
    cpu_restore_hits: int = 0
    prefill_misses: int = 0

    def record_required_block(
        self,
        *,
        gpu_ready: bool = False,
        cpu_restored: bool = False,
        prefill_rebuilt: bool = False,
    ) -> None:
        outcomes = [gpu_ready, cpu_restored, prefill_rebuilt]
        if sum(1 for value in outcomes if value) > 1:
            raise ValueError("only one required-block outcome can be recorded")
        self.required_blocks += 1
        if gpu_ready:
            self.gpu_ready_hits += 1
        if cpu_restored:
            self.cpu_restore_hits += 1
        if prefill_rebuilt:
            self.prefill_misses += 1

    @property
    def gpu_hit_ratio(self) -> float:
        return _ratio(self.gpu_ready_hits, self.required_blocks)

    @property
    def cpu_restore_hit_ratio(self) -> float:
        return _ratio(self.cpu_restore_hits, self.required_blocks)

    @property
    def prefill_miss_ratio(self) -> float:
        return _ratio(self.prefill_misses, self.required_blocks)

    def snapshot(self) -> dict[str, float | int]:
        return {
            "required_blocks": self.required_blocks,
            "gpu_ready_hits": self.gpu_ready_hits,
            "cpu_restore_hits": self.cpu_restore_hits,
            "prefill_misses": self.prefill_misses,
            "gpu_hit_ratio": self.gpu_hit_ratio,
            "cpu_restore_hit_ratio": self.cpu_restore_hit_ratio,
            "prefill_miss_ratio": self.prefill_miss_ratio,
        }


@dataclass
class V34Metrics:
    hit_ratio: HitRatioMetrics | None = None
    kv_checksum_mismatch_count: int = 0
    gpu_only_output_mismatch_count: int = 0
    prefill_rebuild_mismatch_count: int = 0
    request_before_ready_count: int = 0
    late_prefetch_count: int = 0
    incorrect_reclaim_count: int = 0
    stale_event_applied_count: int = 0
    illegal_state_transition_count: int = 0

    def __post_init__(self) -> None:
        if self.hit_ratio is None:
            self.hit_ratio = HitRatioMetrics()

    def record_checksum_validation(self, checksum_before: str | None, checksum_after: str | None) -> bool:
        if checksum_before is None or checksum_after is None:
            self.kv_checksum_mismatch_count += 1
            return False
        if checksum_before != checksum_after:
            self.kv_checksum_mismatch_count += 1
            return False
        return True

    def record_stale_applied(self) -> None:
        self.stale_event_applied_count += 1

    def record_request_before_ready(self) -> None:
        self.request_before_ready_count += 1

    def record_late_prefetch(self) -> None:
        self.late_prefetch_count += 1

    def snapshot(self) -> dict[str, object]:
        return {
            "kv_checksum_mismatch_count": self.kv_checksum_mismatch_count,
            "gpu_only_output_mismatch_count": self.gpu_only_output_mismatch_count,
            "prefill_rebuild_mismatch_count": self.prefill_rebuild_mismatch_count,
            "request_before_ready_count": self.request_before_ready_count,
            "late_prefetch_count": self.late_prefetch_count,
            "incorrect_reclaim_count": self.incorrect_reclaim_count,
            "stale_event_applied_count": self.stale_event_applied_count,
            "illegal_state_transition_count": self.illegal_state_transition_count,
            "hit_ratio": self.hit_ratio.snapshot(),
        }


def _ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
