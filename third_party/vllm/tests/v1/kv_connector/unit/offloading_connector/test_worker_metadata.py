# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    DirectionalTransferStats,
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    TransferJob,
    TransferStats,
    TransferWorkerResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    OffloadingConnectorWorker,
    _replica_worker_rank,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    TransferResult,
)

pytestmark = pytest.mark.cpu_test


def test_aggregate_sums_counts():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    result = meta1.aggregate(meta2)
    assert result.completed_jobs == {42: 2, 7: 2}


def test_aggregate_completed_job_bytes():
    meta1 = OffloadingWorkerMetadata(
        completed_jobs={42: 1},
        completed_job_bytes={42: 1024},
    )
    meta2 = OffloadingWorkerMetadata(
        completed_jobs={42: 1, 7: 1},
        completed_job_bytes={42: 1024, 7: 512},
    )

    result = meta1.aggregate(meta2)

    assert result.completed_jobs == {42: 2, 7: 1}
    assert result.completed_job_bytes == {42: 2048, 7: 512}
    assert result.completed_job_byte_reports == {42: 2, 7: 1}


def test_mark_completed_records_observed_bytes():
    meta = OffloadingWorkerMetadata()

    meta.mark_completed(42, 4096)

    assert meta.completed_jobs == {42: 1}
    assert meta.completed_job_bytes == {42: 4096}
    assert meta.completed_job_byte_reports == {42: 1}


def test_mark_completed_records_ranked_failure():
    meta = OffloadingWorkerMetadata()

    meta.mark_completed(
        42,
        768,
        success=False,
        failure_reason="dma_copy_failed",
        worker_rank=3,
    )

    assert meta.completed_jobs == {42: 1}
    assert meta.completed_job_results == {
        42: (
            TransferWorkerResult(
                worker_rank=3,
                success=False,
                observed_bytes=768,
                failure_reason="dma_copy_failed",
            ),
        )
    }


def test_mark_completed_identical_duplicate_is_idempotent():
    meta = OffloadingWorkerMetadata()

    meta.mark_completed(42, 768, worker_rank=3)
    meta.mark_completed(42, 768, worker_rank=3)

    assert meta.completed_jobs == {42: 1}
    assert meta.completed_job_bytes == {42: 768}
    assert len(meta.completed_job_results[42]) == 1


def test_mark_completed_conflicting_duplicate_fails_closed():
    meta = OffloadingWorkerMetadata()
    meta.mark_completed(42, 768, worker_rank=3)

    with pytest.raises(RuntimeError, match="conflicting duplicate worker result"):
        meta.mark_completed(42, 767, worker_rank=3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"worker_rank": True, "success": True},
        {"worker_rank": 0, "success": 1},
        {"worker_rank": 0, "success": True, "observed_bytes": False},
        {"worker_rank": 0, "success": False, "failure_reason": 7},
    ],
)
def test_transfer_worker_result_rejects_ambiguous_types(kwargs):
    with pytest.raises(ValueError):
        TransferWorkerResult(**kwargs)


def test_aggregate_preserves_each_rank_result():
    rank_zero = OffloadingWorkerMetadata()
    rank_zero.mark_completed(42, 1024, worker_rank=0)
    rank_one = OffloadingWorkerMetadata()
    rank_one.mark_completed(
        42,
        256,
        success=False,
        failure_reason="backend_reported_failure",
        worker_rank=1,
    )

    result = rank_zero.aggregate(rank_one)

    assert result.completed_jobs == {42: 2}
    assert result.completed_job_bytes == {42: 1280}
    assert result.completed_job_byte_reports == {42: 2}
    assert [entry.worker_rank for entry in result.completed_job_results[42]] == [
        0,
        1,
    ]
    assert [entry.success for entry in result.completed_job_results[42]] == [
        True,
        False,
    ]


@pytest.mark.parametrize("global_rank", [1, 5, 9])
def test_replica_worker_rank_removes_dp_offset(global_rank: int):
    spec = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(rank=global_rank, world_size=4)
        )
    )

    assert _replica_worker_rank(spec) == 1


def test_replica_worker_rank_missing_config_falls_back_to_zero():
    assert _replica_worker_rank(SimpleNamespace()) == 0


def test_mixed_metadata_preserves_missing_byte_report():
    ranked = OffloadingWorkerMetadata()
    ranked.mark_completed(42, 512, worker_rank=0)
    legacy_without_bytes = OffloadingWorkerMetadata(completed_jobs={42: 1})

    result = ranked.aggregate(legacy_without_bytes)

    assert result.completed_jobs == {42: 2}
    assert result.completed_job_bytes == {42: 512}
    assert result.completed_job_byte_reports == {42: 1}


def _make_load_worker(*, synchronous: bool) -> OffloadingConnectorWorker:
    worker = object.__new__(OffloadingConnectorWorker)
    worker.worker = MagicMock()
    worker._layerwise_load = synchronous
    worker._load_jobs = {}
    worker._load_error_block_ids = set()
    worker._failed_async_load_req_ids = set()
    worker._unsubmitted_store_jobs = []
    worker._worker_rank = 0
    worker._connector_worker_meta = OffloadingWorkerMetadata()
    return worker


def _load_metadata() -> OffloadingConnectorMetadata:
    return OffloadingConnectorMetadata(
        load_jobs={
            7: TransferJob(
                req_id="load-req",
                src_spec=MagicMock(spec=LoadStoreSpec),
                dst_spec=GPULoadStoreSpec(
                    block_ids=[11, 12],
                    group_sizes=[2],
                    block_indices=[0],
                ),
            )
        },
        store_jobs={},
    )


def test_async_load_submit_rejection_reports_invalid_blocks_and_finishes():
    worker = _make_load_worker(synchronous=False)
    worker.worker.submit_load.return_value = False
    worker.worker.get_finished.return_value = []

    worker.start_kv_transfers(_load_metadata())
    _finished_sending, finished_recving = worker.get_finished(set())

    assert finished_recving == {"load-req"}
    assert worker.get_block_ids_with_load_errors() == {11, 12}
    assert worker.get_block_ids_with_load_errors() == set()
    result = worker.build_connector_worker_meta()
    assert result is not None
    assert result.completed_job_results[7][0].success is False
    assert result.completed_job_results[7][0].observed_bytes == 0
    assert result.completed_job_bytes == {7: 0}
    assert result.completed_job_byte_reports == {7: 1}
    assert result.completed_job_results[7][0].failure_reason == ("submit_load_rejected")


def test_store_submit_rejection_reports_zero_observed_bytes():
    worker = _make_load_worker(synchronous=False)
    worker.worker.submit_store.return_value = False
    worker._unsubmitted_store_jobs = [
        (
            9,
            MagicMock(spec=GPULoadStoreSpec),
            MagicMock(spec=LoadStoreSpec),
        )
    ]

    worker.handle_preemptions(OffloadingConnectorMetadata(load_jobs={}, store_jobs={}))

    result = worker.build_connector_worker_meta()
    assert result is not None
    worker_result = result.completed_job_results[9][0]
    assert worker_result.success is False
    assert worker_result.observed_bytes == 0
    assert worker_result.failure_reason == "submit_store_rejected"


def test_async_backend_load_failure_reports_invalid_blocks_and_finishes():
    worker = _make_load_worker(synchronous=False)
    worker.worker.submit_load.return_value = True
    worker.worker.get_finished.return_value = [
        TransferResult(
            job_id=7,
            success=False,
            transfer_size=256,
            transfer_time=0.01,
        )
    ]

    worker.start_kv_transfers(_load_metadata())
    _finished_sending, finished_recving = worker.get_finished(set())

    assert finished_recving == {"load-req"}
    assert worker.get_block_ids_with_load_errors() == {11, 12}


def test_successful_async_load_has_no_invalid_blocks():
    worker = _make_load_worker(synchronous=False)
    worker.worker.submit_load.return_value = True
    worker.worker.get_finished.return_value = [
        TransferResult(
            job_id=7,
            success=True,
            transfer_size=256,
            transfer_time=0.01,
        )
    ]

    worker.start_kv_transfers(_load_metadata())
    _finished_sending, finished_recving = worker.get_finished(set())

    assert finished_recving == {"load-req"}
    assert worker.get_block_ids_with_load_errors() == set()


def test_synchronous_load_failure_reports_blocks_without_finished_request():
    worker = _make_load_worker(synchronous=True)
    worker.worker.submit_load.return_value = True
    worker.worker.get_finished.return_value = [
        TransferResult(job_id=7, success=False, transfer_size=256)
    ]

    worker.start_kv_transfers(_load_metadata())
    _finished_sending, finished_recving = worker.get_finished(set())

    assert finished_recving == set()
    assert worker.get_block_ids_with_load_errors() == {11, 12}


def test_offloading_connector_delegates_load_error_drain():
    connector = object.__new__(OffloadingConnector)
    connector.connector_worker = MagicMock()
    connector.connector_worker.get_block_ids_with_load_errors.return_value = {3, 5}

    assert connector.get_block_ids_with_load_errors() == {3, 5}
    connector.connector_worker.get_block_ids_with_load_errors.assert_called_once_with()


def test_aggregate_disjoint_jobs():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={43: 1, 8: 1})
    result = meta1.aggregate(meta2)
    assert result.completed_jobs == {42: 1, 7: 1, 43: 1, 8: 1}


def test_aggregate_multiple_workers():
    meta1 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 7: 1})
    meta2 = OffloadingWorkerMetadata(completed_jobs={42: 1, 7: 1, 8: 1})
    meta3 = OffloadingWorkerMetadata(completed_jobs={42: 1, 43: 1, 8: 1})
    result = meta1.aggregate(meta2).aggregate(meta3)
    assert result.completed_jobs == {42: 3, 43: 2, 7: 2, 8: 2}


def test_aggregate_transfer_stats():
    meta1 = OffloadingWorkerMetadata(
        transfer_stats=TransferStats(
            load=DirectionalTransferStats(bytes=10, time=0.5, sizes=[10])
        )
    )
    meta2 = OffloadingWorkerMetadata(
        transfer_stats=TransferStats(
            load=DirectionalTransferStats(bytes=20, time=1.0, sizes=[20, 30])
        )
    )

    result = meta1.aggregate(meta2)

    assert result.transfer_stats.load.bytes == 30
    assert result.transfer_stats.load.time == 1.5
    assert result.transfer_stats.load.sizes == [10, 20, 30]
