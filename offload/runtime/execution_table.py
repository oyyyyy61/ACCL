"""Execution Block Table and atomic H2D mapping commits for v3.4."""

from __future__ import annotations

from dataclasses import dataclass

from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    ReplicaHandle,
)
from offload.runtime.transfer_task import (
    TransferDirection,
    TransferStatus,
    TransferTask,
)


class ExecutionBlockCommitError(RuntimeError):
    """Raised when an execution mapping commit cannot be applied atomically."""


@dataclass(frozen=True)
class ExecutionBlockMapping:
    execution_block_ref: ExecutionBlockRef
    cache_block_key: CacheBlockKey
    gpu_replica: ReplicaHandle
    content_version: int
    location_version: int
    committed_at_mono: float


class ExecutionBlockTable:
    """Request-local logical block table with all-or-nothing commits."""

    def __init__(self) -> None:
        self._mappings: dict[ExecutionBlockRef, ExecutionBlockMapping] = {}
        self.fail_next_commit = False

    def mapping_for(
        self, execution_block_ref: ExecutionBlockRef
    ) -> ExecutionBlockMapping | None:
        return self._mappings.get(execution_block_ref)

    def mappings_for_block(
        self,
        cache_block_key: CacheBlockKey,
    ) -> tuple[ExecutionBlockMapping, ...]:
        return tuple(
            mapping
            for mapping in self._mappings.values()
            if mapping.cache_block_key == cache_block_key
        )

    def mappings(self) -> tuple[ExecutionBlockMapping, ...]:
        return tuple(self._mappings.values())

    def bind_existing_gpu(
        self,
        *,
        cache_block_key: CacheBlockKey,
        gpu_replica: ReplicaHandle,
        content_version: int,
        location_version: int,
        execution_block_refs: tuple[ExecutionBlockRef, ...],
        committed_at_mono: float,
    ) -> tuple[ExecutionBlockMapping, ...]:
        if gpu_replica.device_type != DeviceType.GPU:
            raise ExecutionBlockCommitError("execution table requires a GPU replica")
        if not execution_block_refs:
            raise ExecutionBlockCommitError(
                "at least one ExecutionBlockRef is required"
            )
        if len(set(execution_block_refs)) != len(execution_block_refs):
            raise ExecutionBlockCommitError("ExecutionBlockRef values must be unique")

        updates: list[ExecutionBlockMapping] = []
        for ref in execution_block_refs:
            existing = self._mappings.get(ref)
            if existing is not None:
                if (
                    existing.cache_block_key == cache_block_key
                    and existing.gpu_replica == gpu_replica
                    and existing.content_version == content_version
                    and existing.location_version == location_version
                ):
                    updates.append(existing)
                    continue
                raise ExecutionBlockCommitError(
                    "ExecutionBlockRef is already mapped to different content "
                    "or allocation"
                )
            updates.append(
                ExecutionBlockMapping(
                    execution_block_ref=ref,
                    cache_block_key=cache_block_key,
                    gpu_replica=gpu_replica,
                    content_version=content_version,
                    location_version=location_version,
                    committed_at_mono=committed_at_mono,
                )
            )

        next_mappings = dict(self._mappings)
        for update in updates:
            next_mappings[update.execution_block_ref] = update
        self._mappings = next_mappings
        return tuple(updates)

    def unmap(
        self,
        execution_block_ref: ExecutionBlockRef,
        *,
        expected_cache_block_key: CacheBlockKey | None = None,
        expected_gpu_replica: ReplicaHandle | None = None,
    ) -> bool:
        mapping = self._mappings.get(execution_block_ref)
        if mapping is None:
            return False
        if (
            expected_cache_block_key is not None
            and mapping.cache_block_key != expected_cache_block_key
        ):
            raise ExecutionBlockCommitError(
                "refusing to unmap an ExecutionBlockRef owned by different content"
            )
        if (
            expected_gpu_replica is not None
            and mapping.gpu_replica != expected_gpu_replica
        ):
            raise ExecutionBlockCommitError(
                "refusing to unmap an ExecutionBlockRef owned by a different allocation"
            )
        del self._mappings[execution_block_ref]
        return True

    def unmap_block(
        self,
        cache_block_key: CacheBlockKey,
        *,
        expected_gpu_replica: ReplicaHandle | None = None,
    ) -> tuple[ExecutionBlockRef, ...]:
        refs = tuple(
            mapping.execution_block_ref
            for mapping in self.mappings_for_block(cache_block_key)
        )
        for ref in refs:
            self.unmap(
                ref,
                expected_cache_block_key=cache_block_key,
                expected_gpu_replica=expected_gpu_replica,
            )
        return refs

    def is_ready(
        self,
        execution_block_ref: ExecutionBlockRef,
        cache_block_key: CacheBlockKey,
        gpu_replica: ReplicaHandle | None = None,
    ) -> bool:
        mapping = self._mappings.get(execution_block_ref)
        if mapping is None or mapping.cache_block_key != cache_block_key:
            return False
        return gpu_replica is None or mapping.gpu_replica == gpu_replica

    def commit_h2d(
        self,
        task: TransferTask,
        *,
        execution_block_refs: tuple[ExecutionBlockRef, ...],
        committed_at_mono: float,
        fail_commit: bool = False,
    ) -> tuple[ExecutionBlockMapping, ...]:
        if task.direction != TransferDirection.H2D:
            raise ExecutionBlockCommitError(
                "execution table commits are only valid for H2D"
            )
        if task.status != TransferStatus.COPYING:
            raise ExecutionBlockCommitError(
                "H2D task must still be copying at commit time"
            )
        if task.target_replica.device_type != DeviceType.GPU:
            raise ExecutionBlockCommitError(
                "execution table target must be a GPU replica"
            )
        if not execution_block_refs:
            raise ExecutionBlockCommitError(
                "H2D commit requires at least one ExecutionBlockRef"
            )
        if len(set(execution_block_refs)) != len(execution_block_refs):
            raise ExecutionBlockCommitError("ExecutionBlockRef values must be unique")
        if fail_commit or self.fail_next_commit:
            self.fail_next_commit = False
            raise ExecutionBlockCommitError("execution block table commit failed")

        for ref in execution_block_refs:
            existing = self._mappings.get(ref)
            if (
                existing is not None
                and existing.cache_block_key != task.cache_block_key
            ):
                raise ExecutionBlockCommitError(
                    "ExecutionBlockRef is already mapped to different content"
                )

        updates = tuple(
            ExecutionBlockMapping(
                execution_block_ref=ref,
                cache_block_key=task.cache_block_key,
                gpu_replica=task.target_replica,
                content_version=task.expected_content_version,
                location_version=task.expected_location_version + 1,
                committed_at_mono=committed_at_mono,
            )
            for ref in execution_block_refs
        )
        next_mappings = dict(self._mappings)
        for update in updates:
            next_mappings[update.execution_block_ref] = update
        self._mappings = next_mappings
        return updates
