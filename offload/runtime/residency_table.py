"""v3.4 canonical residency table and static transfer executor."""

from __future__ import annotations

from itertools import count

from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    ReplicaHandle,
)
from offload.runtime.execution_table import (
    ExecutionBlockCommitError,
    ExecutionBlockTable,
)
from offload.runtime.kv_block_bundle import KVBlockBundle
from offload.runtime.metrics_v34 import V34Metrics
from offload.runtime.replay_log import ReplayLog
from offload.runtime.residency import BlockResidencyRecord, ResidencyState
from offload.runtime.transfer_task import (
    TransferDirection,
    TransferStatus,
    TransferTask,
)


class StaticResidencyTable:
    """In-memory canonical residency table for correctness-first tests."""

    def __init__(
        self,
        *,
        replay_log: ReplayLog | None = None,
        metrics: V34Metrics | None = None,
        execution_table: ExecutionBlockTable | None = None,
    ) -> None:
        self._records: dict[CacheBlockKey, BlockResidencyRecord] = {}
        self._gpu_payloads: dict[ReplicaHandle, bytes] = {}
        self._cpu_payloads: dict[ReplicaHandle, bytes] = {}
        self._tasks: dict[str, TransferTask] = {}
        self._task_ids = count(1)
        self._gpu_alloc_ids = count(1)
        self._cpu_alloc_ids = count(1)
        self.replay_log = replay_log
        self.metrics = metrics
        self.execution_table = execution_table

    def put_gpu_bundle(
        self, bundle: KVBlockBundle, replica: ReplicaHandle
    ) -> BlockResidencyRecord:
        bundle.require_transferable()
        existing = self._records.get(bundle.cache_block_key)
        if existing is not None and existing.state != ResidencyState.FREED:
            raise RuntimeError("cannot overwrite a live canonical residency record")
        for other in self._records.values():
            if (
                other.cache_block_key != bundle.cache_block_key
                and other.state != ResidencyState.FREED
                and other.gpu_replica == replica
            ):
                raise RuntimeError(
                    "cannot alias one live GPU replica across canonical blocks"
                )
        record = BlockResidencyRecord(
            cache_block_key=bundle.cache_block_key,
            state=ResidencyState.GPU_ONLY,
            gpu_replica=replica,
            gpu_copy_valid=True,
            cpu_copy_valid=False,
            execution_mapping_ready=True,
            content_version=bundle.content_version,
            location_version=1,
            sealed=True,
        )
        self._records[bundle.cache_block_key] = record
        self._gpu_payloads[replica] = bundle.payload
        self._append(
            "gpu_bundle_registered",
            0.0,
            cache_block_key=bundle.cache_block_key.block_hash,
            location_version=1,
        )
        return record

    def get(self, cache_block_key: CacheBlockKey) -> BlockResidencyRecord:
        return self._records[cache_block_key]

    def records(self) -> tuple[BlockResidencyRecord, ...]:
        return tuple(self._records.values())

    def task(self, task_id: str) -> TransferTask:
        return self._tasks[task_id]

    def read_gpu_payload(self, replica: ReplicaHandle) -> bytes:
        return self._gpu_payloads[replica]

    def read_cpu_payload(self, replica: ReplicaHandle) -> bytes:
        return self._cpu_payloads[replica]

    def start_d2h(
        self,
        *,
        intent_id: str,
        cache_block_key: CacheBlockKey,
        expected_block_policy_version: int,
        now_mono: float,
        ttl_seconds: float = 30.0,
    ) -> TransferTask:
        record = self.get(cache_block_key)
        if record.state != ResidencyState.GPU_ONLY or record.gpu_replica is None:
            raise RuntimeError("D2H requires a GPU_ONLY source replica")
        if not record.sealed:
            raise RuntimeError("D2H requires a sealed block")
        target = ReplicaHandle(
            DeviceType.CPU, "cpu", f"cpu-{next(self._cpu_alloc_ids)}", 1
        )
        task = TransferTask(
            task_id=f"transfer-{next(self._task_ids)}",
            intent_id=intent_id,
            attempt=1,
            cache_block_key=cache_block_key,
            direction=TransferDirection.D2H,
            source_replica=record.gpu_replica,
            target_replica=target,
            expected_location_version=record.location_version,
            expected_content_version=record.content_version,
            expected_block_policy_version=expected_block_policy_version,
            created_at_mono=now_mono,
            expires_at_mono=now_mono + ttl_seconds,
            checksum_before=_checksum(self._gpu_payloads[record.gpu_replica]),
        )
        task.mark_copying()
        record.state = ResidencyState.D2H_COPYING
        record.inflight_transfer_task_id = task.task_id
        self._tasks[task.task_id] = task
        self._append(
            "copy_started",
            now_mono,
            task_id=task.task_id,
            intent_id=intent_id,
            direction=task.direction.value,
        )
        return task

    def complete_d2h(
        self,
        task_id: str,
        *,
        current_block_policy_version: int | None = None,
        copied_payload: bytes | None = None,
    ) -> TransferTask:
        task = self._tasks[task_id]
        record = self.get(task.cache_block_key)
        stale = self._classify_completion(task, record, current_block_policy_version)
        if stale is not None:
            self._rollback_stale(task, record, stale)
            return task
        source_payload = self._gpu_payloads[task.source_replica]
        payload = bytes(source_payload if copied_payload is None else copied_payload)
        checksum_after = _checksum(payload)
        if not self._checksum_valid(task.checksum_before, checksum_after):
            task.checksum_after = checksum_after
            self._rollback_stale(task, record, TransferStatus.DATA_STALE)
            return task
        self._cpu_payloads[task.target_replica] = payload
        record.cpu_replica = task.target_replica
        record.cpu_copy_valid = True
        record.state = ResidencyState.GPU_AND_CPU
        record.location_version += 1
        record.inflight_transfer_task_id = None
        task.mark_completed(checksum_after)
        self._append_completion(task, record)
        return task

    def start_h2d(
        self,
        *,
        intent_id: str,
        cache_block_key: CacheBlockKey,
        expected_block_policy_version: int,
        now_mono: float,
        ttl_seconds: float = 30.0,
        execution_block_refs: tuple[ExecutionBlockRef, ...]
        | list[ExecutionBlockRef]
        | None = None,
    ) -> TransferTask:
        record = self.get(cache_block_key)
        if record.state != ResidencyState.CPU_ONLY or record.cpu_replica is None:
            raise RuntimeError("H2D requires a CPU_ONLY source replica")
        if not record.cpu_copy_valid:
            raise RuntimeError("H2D requires a valid CPU copy")
        target = ReplicaHandle(DeviceType.GPU, 0, f"gpu-{next(self._gpu_alloc_ids)}", 1)
        task = TransferTask(
            task_id=f"transfer-{next(self._task_ids)}",
            intent_id=intent_id,
            attempt=1,
            cache_block_key=cache_block_key,
            direction=TransferDirection.H2D,
            source_replica=record.cpu_replica,
            target_replica=target,
            expected_location_version=record.location_version,
            expected_content_version=record.content_version,
            expected_block_policy_version=expected_block_policy_version,
            created_at_mono=now_mono,
            expires_at_mono=now_mono + ttl_seconds,
            execution_block_refs=tuple(execution_block_refs or ()),
            checksum_before=_checksum(self._cpu_payloads[record.cpu_replica]),
        )
        task.mark_copying()
        record.state = ResidencyState.H2D_COPYING
        record.execution_mapping_ready = False
        record.inflight_transfer_task_id = task.task_id
        self._tasks[task.task_id] = task
        self._append(
            "copy_started",
            now_mono,
            task_id=task.task_id,
            intent_id=intent_id,
            direction=task.direction.value,
        )
        return task

    def complete_h2d(
        self,
        task_id: str,
        *,
        commit_execution_mapping: bool = True,
        current_block_policy_version: int | None = None,
        copied_payload: bytes | None = None,
    ) -> TransferTask:
        task = self._tasks[task_id]
        record = self.get(task.cache_block_key)
        stale = self._classify_completion(task, record, current_block_policy_version)
        if stale is not None:
            self._rollback_stale(task, record, stale)
            return task
        if not commit_execution_mapping:
            task.status = TransferStatus.FAILED
            record.state = ResidencyState.CPU_ONLY
            record.gpu_replica = None
            record.gpu_copy_valid = False
            record.execution_mapping_ready = False
            record.inflight_transfer_task_id = None
            self._append_completion(
                task, record, error="execution_block_table_commit_failed"
            )
            return task
        source_payload = self._cpu_payloads[task.source_replica]
        payload = bytes(source_payload if copied_payload is None else copied_payload)
        checksum_after = _checksum(payload)
        if not self._checksum_valid(task.checksum_before, checksum_after):
            task.checksum_after = checksum_after
            self._rollback_stale(task, record, TransferStatus.DATA_STALE)
            return task
        if self.execution_table is not None:
            try:
                self.execution_table.commit_h2d(
                    task,
                    execution_block_refs=task.execution_block_refs,
                    committed_at_mono=task.created_at_mono,
                )
            except ExecutionBlockCommitError:
                task.status = TransferStatus.FAILED
                record.state = ResidencyState.CPU_ONLY
                record.gpu_replica = None
                record.gpu_copy_valid = False
                record.execution_mapping_ready = False
                record.inflight_transfer_task_id = None
                self._append_completion(
                    task, record, error="execution_block_table_commit_failed"
                )
                return task
        self._gpu_payloads[task.target_replica] = payload
        record.gpu_replica = task.target_replica
        record.gpu_copy_valid = True
        record.execution_mapping_ready = True
        record.state = ResidencyState.GPU_AND_CPU
        record.location_version += 1
        record.inflight_transfer_task_id = None
        task.mark_completed(checksum_after)
        self._append_completion(task, record)
        return task

    def cancel_transfer(
        self, task_id: str, *, status: TransferStatus = TransferStatus.CANCELLED
    ) -> TransferTask:
        if status not in {
            TransferStatus.CANCELLED,
            TransferStatus.FAILED,
            TransferStatus.DATA_STALE,
            TransferStatus.ALLOCATION_STALE,
        }:
            raise ValueError("cancel_transfer requires a rollback status")
        task = self._tasks[task_id]
        record = self.get(task.cache_block_key)
        self._rollback_stale(task, record, status)
        return task

    def fail_transfer(self, task_id: str) -> TransferTask:
        return self.cancel_transfer(task_id, status=TransferStatus.FAILED)

    def drop_gpu_copy(self, cache_block_key: CacheBlockKey) -> None:
        record = self.get(cache_block_key)
        if record.inflight_transfer_task_id is not None:
            raise RuntimeError("cannot drop GPU copy while transfer is inflight")
        if record.gpu_replica is None and not record.gpu_copy_valid:
            return
        if self.execution_table is not None and self.execution_table.mappings_for_block(
            cache_block_key
        ):
            raise RuntimeError(
                "cannot drop GPU copy while execution mappings reference it"
            )
        if record.gpu_replica is not None:
            self._gpu_payloads.pop(record.gpu_replica, None)
        record.gpu_replica = None
        record.gpu_copy_valid = False
        record.execution_mapping_ready = False
        if record.cpu_copy_valid:
            record.state = ResidencyState.CPU_ONLY
        else:
            record.state = ResidencyState.FREED
        record.location_version += 1
        self._append(
            "drop_gpu_copy",
            0.0,
            cache_block_key=cache_block_key.block_hash,
            location_version=record.location_version,
        )

    def drop_cpu_copy(self, cache_block_key: CacheBlockKey) -> None:
        record = self.get(cache_block_key)
        if record.inflight_transfer_task_id is not None:
            raise RuntimeError("cannot drop CPU copy while transfer is inflight")
        if record.cpu_replica is None and not record.cpu_copy_valid:
            return
        if record.cpu_replica is not None:
            self._cpu_payloads.pop(record.cpu_replica, None)
        record.cpu_replica = None
        record.cpu_copy_valid = False
        if record.gpu_copy_valid:
            record.state = ResidencyState.GPU_ONLY
            record.execution_mapping_ready = True
        else:
            record.state = ResidencyState.FREED
            record.execution_mapping_ready = False
        record.location_version += 1
        self._append(
            "drop_cpu_copy",
            0.0,
            cache_block_key=cache_block_key.block_hash,
            location_version=record.location_version,
        )

    def final_reclaim(self, cache_block_key: CacheBlockKey) -> None:
        record = self.get(cache_block_key)
        if record.state == ResidencyState.FREED:
            return
        if record.inflight_transfer_task_id is not None:
            raise RuntimeError("cannot final reclaim while transfer is inflight")
        if self.execution_table is not None and self.execution_table.mappings_for_block(
            cache_block_key
        ):
            raise RuntimeError(
                "cannot final reclaim while execution mappings reference the block"
            )
        if record.gpu_replica is not None:
            self._gpu_payloads.pop(record.gpu_replica, None)
        if record.cpu_replica is not None:
            self._cpu_payloads.pop(record.cpu_replica, None)
        record.gpu_replica = None
        record.cpu_replica = None
        record.gpu_copy_valid = False
        record.cpu_copy_valid = False
        record.execution_mapping_ready = False
        record.state = ResidencyState.FREED
        record.location_version += 1
        self._append(
            "final_reclaim",
            0.0,
            cache_block_key=cache_block_key.block_hash,
            location_version=record.location_version,
        )

    def _classify_completion(
        self,
        task: TransferTask,
        record: BlockResidencyRecord,
        current_block_policy_version: int | None,
    ) -> TransferStatus | None:
        if record.inflight_transfer_task_id != task.task_id:
            return TransferStatus.ALLOCATION_STALE
        if record.content_version != task.expected_content_version:
            return TransferStatus.DATA_STALE
        if (
            task.direction == TransferDirection.D2H
            and record.gpu_replica != task.source_replica
        ):
            return TransferStatus.ALLOCATION_STALE
        if (
            task.direction == TransferDirection.H2D
            and record.cpu_replica != task.source_replica
        ):
            return TransferStatus.ALLOCATION_STALE
        if (
            current_block_policy_version is not None
            and current_block_policy_version != task.expected_block_policy_version
        ):
            return TransferStatus.POLICY_STALE
        return None

    def _rollback_stale(
        self, task: TransferTask, record: BlockResidencyRecord, status: TransferStatus
    ) -> None:
        task.status = status
        record.inflight_transfer_task_id = None
        if status == TransferStatus.POLICY_STALE:
            if task.direction == TransferDirection.D2H:
                payload = self._gpu_payloads[task.source_replica]
                self._cpu_payloads[task.target_replica] = bytes(payload)
                record.cpu_replica = task.target_replica
                record.cpu_copy_valid = True
            else:
                payload = self._cpu_payloads[task.source_replica]
                self._gpu_payloads[task.target_replica] = bytes(payload)
                record.gpu_replica = task.target_replica
                record.gpu_copy_valid = True
                record.execution_mapping_ready = self.execution_table is None
            record.state = ResidencyState.GPU_AND_CPU
            record.location_version += 1
            task.checksum_after = _checksum(payload)
            if self.metrics is not None:
                self.metrics.record_stale_applied()
            self._append_completion(task, record)
            return
        if task.direction == TransferDirection.D2H:
            record.state = ResidencyState.GPU_ONLY
            record.cpu_replica = None
            record.cpu_copy_valid = False
        else:
            record.state = ResidencyState.CPU_ONLY
            record.gpu_replica = None
            record.gpu_copy_valid = False
            record.execution_mapping_ready = False
        if (
            status in {TransferStatus.DATA_STALE, TransferStatus.ALLOCATION_STALE}
            and self.metrics is not None
        ):
            self.metrics.record_stale_applied()
        self._append_completion(task, record)

    def _checksum_valid(
        self, checksum_before: str | None, checksum_after: str | None
    ) -> bool:
        if self.metrics is None:
            return checksum_before == checksum_after
        return self.metrics.record_checksum_validation(checksum_before, checksum_after)

    def _append_completion(
        self, task: TransferTask, record: BlockResidencyRecord, error: str | None = None
    ) -> None:
        self._append(
            "copy_completed",
            task.created_at_mono,
            task_id=task.task_id,
            intent_id=task.intent_id,
            direction=task.direction.value,
            status=task.status.value,
            location_version_after=record.location_version,
            error=error,
        )

    def _append(
        self, event_type: str, created_at_mono: float, **payload: object
    ) -> None:
        if self.replay_log is not None:
            self.replay_log.append(
                event_type, created_at_mono=created_at_mono, payload=payload
            )


def _checksum(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()
