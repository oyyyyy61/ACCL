import pytest

from offload.runtime.execution_table import ExecutionBlockCommitError, ExecutionBlockTable
from offload.core.identity import CacheBlockKey, DeviceType, ExecutionBlockRef, ReplicaHandle
from offload.runtime.transfer_task import TransferDirection, TransferTask


def key():
    return CacheBlockKey("h1", None, "model", "tok", None, 16, "fp16")


def cpu_replica():
    return ReplicaHandle(DeviceType.CPU, "cpu", "cpu-1", 1)


def gpu_replica():
    return ReplicaHandle(DeviceType.GPU, 0, "gpu-1", 1)


def ref(index):
    return ExecutionBlockRef("seq", index, "req")


def h2d_task():
    task = TransferTask(
        task_id="t1",
        intent_id="i1",
        attempt=1,
        cache_block_key=key(),
        direction=TransferDirection.H2D,
        source_replica=cpu_replica(),
        target_replica=gpu_replica(),
        expected_location_version=3,
        expected_content_version=7,
        expected_block_policy_version=2,
        created_at_mono=1.0,
        expires_at_mono=31.0,
    )
    task.mark_copying()
    return task


def test_execution_table_commit_is_all_or_nothing_on_failure():
    table = ExecutionBlockTable()
    first = ref(0)
    second = ref(1)

    with pytest.raises(ExecutionBlockCommitError):
        table.commit_h2d(h2d_task(), execution_block_refs=(first, second), committed_at_mono=2.0, fail_commit=True)

    assert table.mapping_for(first) is None
    assert table.mapping_for(second) is None


def test_execution_table_commit_records_all_refs_atomically():
    table = ExecutionBlockTable()
    first = ref(0)
    second = ref(1)

    updates = table.commit_h2d(h2d_task(), execution_block_refs=(first, second), committed_at_mono=2.0)

    assert len(updates) == 2
    assert table.is_ready(first, key(), gpu_replica())
    assert table.is_ready(second, key(), gpu_replica())
