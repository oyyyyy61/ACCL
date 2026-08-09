# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.kv_offload.base import LoadStoreSpec

ReqId = str

FANOUT_LAYERWISE_LOAD_AUTO = "auto"
DEFAULT_FANOUT_LAYERWISE_LOAD_THRESHOLD_BYTES = 256 * 1024 * 1024


def parse_fanout_layerwise_load(value: object) -> bool | None:
    """Parse fanout_layerwise_load.

    Returns:
        True/False for explicit modes, or None for auto.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == FANOUT_LAYERWISE_LOAD_AUTO:
            return None
        if normalized in ("1", "true", "yes", "on"):
            return True
        if normalized in ("0", "false", "no", "off"):
            return False
    raise ValueError(
        f"fanout_layerwise_load must be a boolean or 'auto', got {value!r}"
    )


def resolve_fanout_layerwise_load(
    value: object,
    *,
    fanout_offload: bool,
    has_full_cudagraphs: bool,
    estimated_load_bytes: int = 0,
    threshold_bytes: int = DEFAULT_FANOUT_LAYERWISE_LOAD_THRESHOLD_BYTES,
) -> bool:
    parsed = parse_fanout_layerwise_load(value)
    if parsed is not None:
        return parsed
    if not fanout_offload:
        return False
    # FULL cudagraph replay was faster than layerwise overlap for the long
    # fanout workload we profiled. Keep it unless the user explicitly asks for
    # layerwise load.
    if has_full_cudagraphs:
        return False
    if threshold_bytes <= 0:
        return True
    return estimated_load_bytes >= threshold_bytes


def fanout_profiling_enabled(
    extra_config: dict[str, Any],
    vllm_config: Any,
) -> bool:
    if bool(extra_config.get("fanout_profile", False)):
        return True
    profiler_config = getattr(vllm_config, "profiler_config", None)
    return getattr(profiler_config, "profiler", None) is not None


@dataclass(slots=True)
class DirectionalTransferStats:
    bytes: int = 0
    time: float = 0.0
    sizes: list[int | float] = field(default_factory=list)

    def aggregate(
        self, other: "DirectionalTransferStats"
    ) -> "DirectionalTransferStats":
        return DirectionalTransferStats(
            bytes=self.bytes + other.bytes,
            time=self.time + other.time,
            sizes=[*self.sizes, *other.sizes],
        )

    def record(self, num_bytes: int, time: float) -> None:
        self.bytes += num_bytes
        self.time += time
        self.sizes.append(num_bytes)

    def is_empty(self) -> bool:
        return self.bytes == 0 and self.time == 0.0 and not self.sizes


@dataclass(slots=True)
class TransferStats:
    load: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)
    store: DirectionalTransferStats = field(default_factory=DirectionalTransferStats)

    def aggregate(self, other: "TransferStats") -> "TransferStats":
        return TransferStats(
            load=self.load.aggregate(other.load),
            store=self.store.aggregate(other.store),
        )

    def is_empty(self) -> bool:
        return self.load.is_empty() and self.store.is_empty()


@dataclass
class TransferJob:
    """A transfer job bundling request context with transfer spec.

    Used for both loads and stores, keyed by scheduler-assigned job ID.
    The worker reports the job ID back when the transfer finishes,
    and the scheduler processes the completion.
    """

    req_id: ReqId
    src_spec: LoadStoreSpec
    dst_spec: LoadStoreSpec


@dataclass
class OffloadingConnectorMetadata(KVConnectorMetadata):
    # Keyed by scheduler-assigned job IDs.
    load_jobs: dict[int, TransferJob]
    store_jobs: dict[int, TransferJob]
    jobs_to_flush: set[int] | None = None


@dataclass(frozen=True, slots=True)
class TransferWorkerResult:
    """Terminal transfer result reported by one worker rank."""

    worker_rank: int | None
    success: bool
    observed_bytes: int | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.worker_rank is not None and (
            type(self.worker_rank) is not int or self.worker_rank < 0
        ):
            raise ValueError("worker_rank must be a non-negative integer")
        if type(self.success) is not bool:
            raise ValueError("success must be a bool")
        if self.observed_bytes is not None and (
            type(self.observed_bytes) is not int or self.observed_bytes < 0
        ):
            raise ValueError("observed_bytes must be a non-negative integer")
        if self.failure_reason is not None and (
            not isinstance(self.failure_reason, str) or len(self.failure_reason) > 160
        ):
            raise ValueError(
                "failure_reason must be a string of at most 160 characters"
            )


@dataclass
class OffloadingWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler metadata for completed transfer jobs.

    ``completed_jobs`` and ``completed_job_bytes`` remain as compatibility
    summaries. ``completed_job_byte_reports`` distinguishes a missing byte
    observation from an observed zero-byte transfer. ``completed_job_results``
    preserves each rank-level outcome so the scheduler can deduplicate reports
    and wait for every worker before choosing a single terminal state.
    """

    completed_jobs: dict[int, int] = field(default_factory=dict)
    completed_job_bytes: dict[int, int] = field(default_factory=dict)
    completed_job_byte_reports: dict[int, int] = field(default_factory=dict)
    completed_job_results: dict[int, tuple[TransferWorkerResult, ...]] = field(
        default_factory=dict
    )
    transfer_stats: TransferStats = field(default_factory=TransferStats)

    def mark_completed(
        self,
        job_id: int,
        num_bytes: int | None = None,
        *,
        success: bool = True,
        failure_reason: str | None = None,
        worker_rank: int | None = None,
    ) -> None:
        """Record one terminal transfer result from this worker."""
        if not success and not failure_reason:
            failure_reason = "worker_reported_failure"
        if failure_reason is not None:
            failure_reason = failure_reason[:160]

        result = TransferWorkerResult(
            worker_rank=worker_rank,
            success=success,
            observed_bytes=num_bytes,
            failure_reason=failure_reason,
        )
        if job_id in self.completed_jobs:
            if self.completed_job_results.get(job_id) == (result,):
                return
            raise RuntimeError(f"conflicting duplicate worker result for job {job_id}")

        self.completed_jobs[job_id] = 1
        if num_bytes is not None:
            self.completed_job_bytes[job_id] = num_bytes
            self.completed_job_byte_reports[job_id] = 1
        self.completed_job_results[job_id] = (result,)

    def byte_report_count(self, job_id: int) -> int:
        """Return proven byte reports, including conservative legacy input."""
        if job_id in self.completed_job_byte_reports:
            return self.completed_job_byte_reports[job_id]

        results = self.completed_job_results.get(job_id, ())
        result_count = sum(result.observed_bytes is not None for result in results)
        if job_id not in self.completed_job_bytes:
            return result_count

        # Legacy metadata has no byte-report count. A byte summary proves at
        # least one report, but an aggregate count greater than one cannot
        # prove that every worker supplied bytes.
        summary_bytes = self.completed_job_bytes[job_id]
        result_bytes = sum(result.observed_bytes or 0 for result in results)
        legacy_report = int(not results or summary_bytes != result_bytes)
        return min(
            self.completed_jobs.get(job_id, result_count + legacy_report),
            result_count + legacy_report,
        )

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        assert isinstance(other, OffloadingWorkerMetadata)

        merged = dict(self.completed_jobs)
        for job_id, v in other.completed_jobs.items():
            merged[job_id] = merged.get(job_id, 0) + v
        merged_bytes = dict(self.completed_job_bytes)
        for job_id, num_bytes in other.completed_job_bytes.items():
            merged_bytes[job_id] = merged_bytes.get(job_id, 0) + num_bytes
        merged_byte_reports: dict[int, int] = {}
        for job_id in set(merged) | set(merged_bytes):
            report_count = self.byte_report_count(job_id) + other.byte_report_count(
                job_id
            )
            if report_count:
                merged_byte_reports[job_id] = report_count
        merged_results = dict(self.completed_job_results)
        for job_id, results in other.completed_job_results.items():
            merged_results[job_id] = (*merged_results.get(job_id, ()), *results)

        return OffloadingWorkerMetadata(
            completed_jobs=merged,
            completed_job_bytes=merged_bytes,
            completed_job_byte_reports=merged_byte_reports,
            completed_job_results=merged_results,
            transfer_stats=self.transfer_stats.aggregate(other.transfer_stats),
        )
