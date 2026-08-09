# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
FileSystemTierManager: Pure-Python file system secondary tier for KV cache offloading.

Store path:
    Data is written to a temp file (<dest_path.tmp>) via os.write,
    then os.replace'd to the final path (without .tmp).

Load path:
    Data is read from the block file directly via os.readv into the
    provided memoryview slice.

File naming:  <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin
              (hash-based subdirectories to limit directory fan-out)
"""

import functools
import json
import os
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadingCounterMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.base import (
    JobMetadata,
    JobResult,
    RequestOffloadingContext,
    SecondaryTierManager,
)
from vllm.v1.kv_offload.tiering.fs.io import load_block, store_block
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)


def _append_tier_trace(
    req_context: ReqContext,
    event: str,
    **payload: object,
) -> None:
    params = req_context.kv_transfer_params
    if not params:
        return
    trace_file = params.get("offload_trace_file")
    trace_id = params.get("offload_trace_id")
    if not isinstance(trace_file, str) or not trace_file:
        return
    if not isinstance(trace_id, str) or not trace_id:
        trace_id = req_context.req_id
    row = {
        "time": time.time(),
        "event": event,
        "request_id": req_context.req_id,
        "trace_id": trace_id,
        **payload,
    }
    try:
        os.makedirs(os.path.dirname(trace_file), exist_ok=True)
        with open(trace_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    except OSError:
        logger.exception("Failed to append FS KV offload trace to %s", trace_file)


class FSTierMetrics:
    STORE_JOBS = "vllm:kv_offload_fs_store_jobs"
    STORE_BLOCKS = "vllm:kv_offload_fs_store_blocks"
    STORE_FAILED_JOBS = "vllm:kv_offload_fs_store_failed_jobs"
    LOAD_JOBS = "vllm:kv_offload_fs_load_jobs"
    LOAD_BLOCKS = "vllm:kv_offload_fs_load_blocks"
    LOAD_FAILED_JOBS = "vllm:kv_offload_fs_load_failed_jobs"


class FsAsyncLookupManager(AsyncLookupManager):
    """Async lookup manager for FileSystemTierManager."""

    def __init__(
        self,
        tier: "FileSystemTierManager",
        tier_type: str,
    ) -> None:
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        return (os.path.exists(self._tier._file_name(k, req_context)) for k in keys)


class FileSystemTierManager(SecondaryTierManager):
    """
    Pure-Python disk-backed secondary tier.

    Read-priority threads service load jobs preferentially; write-priority
    threads service store jobs preferentially.  Both groups can drain either
    queue, so neither starves.

    submit_store / submit_load are non-blocking: they enqueue tasks and return.
    get_finished_jobs() polls job completion and returns completed JobResults.

    Cross-process sharing:
        In order to enable KV cache sharing between multiple vLLM instances
        using the same ``root_dir`` (e.g., via a shared PVC) the environment
        variable ``PYTHONHASHSEED`` must be set to the same fixed value
        (e.g., "0") on all instances. Without this, each process initializes
        ``NONE_HASH`` (the chain-hash seed for block content hashes) with
        random bytes, producing different block filenames for identical token
        content.
    """

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        primary_kv_view: memoryview,
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
    ):
        """
        Args:
            offloading_spec: contains the vllm_config, kv_cache_config
                and block_size_factor.
            primary_kv_view: Memoryview of the primary tier's CPU KV cache.
            tier_type: Tier type identifier, set by SecondaryTierFactory.
            root_dir: Root directory for block files.
            n_read_threads: Number of read-priority I/O threads.
            n_write_threads: Number of write-priority I/O threads.
        """
        super().__init__(offloading_spec, primary_kv_view, tier_type)

        # Extract block size from primary view
        assert primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._block_size: int = primary_kv_view.strides[0]

        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            gpu_blocks_per_file=offloading_spec.block_size_factor,
            parallel_agnostic=True,
        )

        # Write config file
        config_path = self.file_mapper.get_config_file_path()
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        if not os.path.exists(config_path):
            with open(config_path, "w") as f:
                json.dump(
                    self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                )

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._lookup_manager = FsAsyncLookupManager(tier=self, tier_type=self.tier_type)
        self._submitted_store_jobs = 0
        self._submitted_store_blocks = 0
        self._failed_store_jobs = 0
        self._submitted_load_jobs = 0
        self._submitted_load_blocks = 0
        self._failed_load_jobs = 0
        self._job_kinds: dict[int, tuple[str, ReqContext, int]] = {}

    @staticmethod
    def _namespace(req_context: ReqContext) -> str | None:
        params = req_context.kv_transfer_params
        if not params:
            return None
        raw = params.get("offload_tier_namespace")
        if not isinstance(raw, str) or not raw:
            return None
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)
        return safe[:128] or None

    def _file_name(self, key: OffloadKey, req_context: ReqContext) -> str:
        file_name = self.file_mapper.get_file_name(key)
        namespace = self._namespace(req_context)
        if namespace is None:
            return file_name
        rank_prefix = f"{self.file_mapper.base_path}_r{self.file_mapper.rank}"
        namespaced_prefix = (
            f"{self.file_mapper.base_path}_ns_{namespace}_r{self.file_mapper.rank}"
        )
        if file_name.startswith(rank_prefix):
            return namespaced_prefix + file_name[len(rank_prefix) :]
        return file_name

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        return {
            FSTierMetrics.STORE_JOBS: OffloadingCounterMetadata(
                documentation="Number of filesystem-tier store jobs submitted."
            ),
            FSTierMetrics.STORE_BLOCKS: OffloadingCounterMetadata(
                documentation="Number of KV blocks submitted to filesystem-tier stores."
            ),
            FSTierMetrics.STORE_FAILED_JOBS: OffloadingCounterMetadata(
                documentation="Number of filesystem-tier store jobs that failed."
            ),
            FSTierMetrics.LOAD_JOBS: OffloadingCounterMetadata(
                documentation="Number of filesystem-tier load jobs submitted."
            ),
            FSTierMetrics.LOAD_BLOCKS: OffloadingCounterMetadata(
                documentation="Number of KV blocks submitted to filesystem-tier loads."
            ),
            FSTierMetrics.LOAD_FAILED_JOBS: OffloadingCounterMetadata(
                documentation="Number of filesystem-tier load jobs that failed."
            ),
        }

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: JobMetadata) -> None:
        num_blocks = len(job_metadata.keys)
        self._submitted_store_jobs += 1
        self._submitted_store_blocks += num_blocks
        self._job_kinds[job_metadata.job_id] = (
            "store",
            job_metadata.req_context,
            num_blocks,
        )
        _append_tier_trace(
            job_metadata.req_context,
            "fs_store_scheduled",
            fs_store_blocks=num_blocks,
            fs_tier_type=self.tier_type,
        )
        tasks = (
            functools.partial(
                store_block,
                self._file_name(key, job_metadata.req_context),
                self._primary_kv_view,
                int(bid) * self._block_size,
                self._block_size,
            )
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        )
        self._pool.enqueue_store(job_metadata.job_id, num_blocks, tasks)

    @override
    def submit_load(self, job_metadata: JobMetadata) -> None:
        num_blocks = len(job_metadata.keys)
        self._submitted_load_jobs += 1
        self._submitted_load_blocks += num_blocks
        self._job_kinds[job_metadata.job_id] = (
            "load",
            job_metadata.req_context,
            num_blocks,
        )
        _append_tier_trace(
            job_metadata.req_context,
            "fs_load_scheduled",
            fs_load_blocks=num_blocks,
            fs_tier_type=self.tier_type,
        )
        tasks = (
            functools.partial(
                load_block,
                self._file_name(key, job_metadata.req_context),
                self._primary_kv_view,
                int(bid) * self._block_size,
                self._block_size,
            )
            for key, bid in zip(job_metadata.keys, job_metadata.block_ids)
        )
        self._pool.enqueue_load(job_metadata.job_id, num_blocks, tasks)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """
        Collect completed jobs from the finished-jobs queue.
        """
        results = []
        for job_id, success in self._pool.get_finished():
            job_info = self._job_kinds.pop(job_id, None)
            kind = job_info[0] if job_info is not None else None
            req_context = job_info[1] if job_info is not None else None
            num_blocks = job_info[2] if job_info is not None else 0
            if not success:
                if kind == "store":
                    self._failed_store_jobs += 1
                elif kind == "load":
                    self._failed_load_jobs += 1
            if req_context is not None:
                if kind == "store":
                    _append_tier_trace(
                        req_context,
                        "fs_store_complete",
                        fs_store_blocks=num_blocks,
                        fs_store_success=success,
                        fs_tier_type=self.tier_type,
                    )
                elif kind == "load":
                    _append_tier_trace(
                        req_context,
                        "fs_load_complete",
                        fs_load_blocks=num_blocks,
                        fs_load_success=success,
                        fs_tier_type=self.tier_type,
                    )
            results.append(JobResult(job_id=job_id, success=success))
        return results

    @override
    def drain_jobs(self) -> None:
        """Block until all in-flight transfers in the threadpool finish."""
        self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self) -> None:
        self._lookup_manager.flush()

    @override
    def get_stats(self):
        if not any(
            (
                self._submitted_store_jobs,
                self._submitted_store_blocks,
                self._failed_store_jobs,
                self._submitted_load_jobs,
                self._submitted_load_blocks,
                self._failed_load_jobs,
            )
        ):
            return None
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
            OffloadingConnectorStats,
        )

        stats = OffloadingConnectorStats()
        stats.increase_counter(FSTierMetrics.STORE_JOBS, self._submitted_store_jobs)
        stats.increase_counter(FSTierMetrics.STORE_BLOCKS, self._submitted_store_blocks)
        stats.increase_counter(FSTierMetrics.STORE_FAILED_JOBS, self._failed_store_jobs)
        stats.increase_counter(FSTierMetrics.LOAD_JOBS, self._submitted_load_jobs)
        stats.increase_counter(FSTierMetrics.LOAD_BLOCKS, self._submitted_load_blocks)
        stats.increase_counter(FSTierMetrics.LOAD_FAILED_JOBS, self._failed_load_jobs)
        self._submitted_store_jobs = 0
        self._submitted_store_blocks = 0
        self._failed_store_jobs = 0
        self._submitted_load_jobs = 0
        self._submitted_load_blocks = 0
        self._failed_load_jobs = 0
        return stats

    @override
    def shutdown(self) -> None:
        """
        Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        self._pool.shutdown(wait=True)
