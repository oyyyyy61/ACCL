"""Single-process canonical lifecycle control plane for dynamic DAG blocks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import count

from offload.core.action_intent import (
    ActionAck,
    ActionAckStatus,
    ActionCompletion,
    ActionIntent,
    ActionPriority,
    ActionType,
)
from offload.core.block_policy import BlockPolicy, BlockPolicyResolver
from offload.core.identity import CacheBlockKey, ExecutionBlockRef, ReplicaHandle
from offload.core.policy_engine_v34 import (
    CopyQueueSnapshot,
    PolicyEngine,
    PressureSnapshot,
)
from offload.core.segment_binding import SegmentBinding, SegmentMeta
from offload.core.ttl_lease import TTLLease, TTLLeaseTable
from offload.runtime.execution_table import ExecutionBlockTable
from offload.runtime.kv_block_bundle import KVBlockBundle
from offload.runtime.ready_gate import GPUReadyGate, ReadyGateResult
from offload.runtime.residency import ResidencyState
from offload.runtime.residency_table import StaticResidencyTable
from offload.runtime.v34_runtime_adapter import V34RuntimeAdapter


@dataclass(frozen=True)
class BindingReleaseResult:
    binding_id: str
    already_closed: bool
    invalidated_lease_ids: tuple[str, ...]
    unmapped_execution_refs: tuple[ExecutionBlockRef, ...]
    remaining_active_bindings: int


@dataclass(frozen=True)
class LifecycleOrchestratorAudit:
    active_bindings: int
    active_leases: int
    execution_mappings: int
    orphan_lease_ids: tuple[str, ...]
    orphan_execution_refs: tuple[ExecutionBlockRef, ...]
    missing_execution_refs: tuple[ExecutionBlockRef, ...]
    stale_allocation_refs: tuple[ExecutionBlockRef, ...]
    freed_blocks_with_live_owners: tuple[CacheBlockKey, ...]

    @property
    def passed(self) -> bool:
        return not (
            self.orphan_lease_ids
            or self.orphan_execution_refs
            or self.missing_execution_refs
            or self.stale_allocation_refs
            or self.freed_blocks_with_live_owners
        )


class DAGLifecycleOrchestrator:
    """Own canonical bindings, leases, residency, mappings, and actions."""

    def __init__(
        self,
        *,
        execution_table: ExecutionBlockTable | None = None,
        residency_table: StaticResidencyTable | None = None,
        lease_table: TTLLeaseTable | None = None,
        policy_resolver: BlockPolicyResolver | None = None,
        policy_engine: PolicyEngine | None = None,
        runtime_adapter: V34RuntimeAdapter | None = None,
    ) -> None:
        resolved_execution_table = execution_table
        if residency_table is not None and residency_table.execution_table is not None:
            if (
                resolved_execution_table is not None
                and residency_table.execution_table is not resolved_execution_table
            ):
                raise ValueError("residency and orchestrator execution tables differ")
            resolved_execution_table = residency_table.execution_table
        self.execution_table = resolved_execution_table or ExecutionBlockTable()
        self.residency_table = residency_table or StaticResidencyTable(
            execution_table=self.execution_table
        )
        if self.residency_table.execution_table is None:
            self.residency_table.execution_table = self.execution_table
        elif self.residency_table.execution_table is not self.execution_table:
            raise ValueError("residency and orchestrator execution tables differ")

        self.lease_table = lease_table or TTLLeaseTable()
        self.policy_resolver = policy_resolver or BlockPolicyResolver()
        self.policy_engine = policy_engine or PolicyEngine()
        self.runtime_adapter = runtime_adapter or V34RuntimeAdapter(
            self.residency_table
        )
        if self.runtime_adapter.residency_table is not self.residency_table:
            raise ValueError("runtime adapter uses a different residency table")
        self.ready_gate = GPUReadyGate(
            self.residency_table,
            execution_table=self.execution_table,
        )

        self.segments_by_id: dict[str, SegmentMeta] = {}
        self.bindings_by_id: dict[str, SegmentBinding] = {}
        self._binding_ids_by_block: dict[CacheBlockKey, set[str]] = {}
        self._binding_id_by_execution_ref: dict[ExecutionBlockRef, str] = {}
        self._intent_ids = count(1)

    def register_segment(self, segment: SegmentMeta) -> None:
        if segment.segment_id in self.segments_by_id:
            raise RuntimeError(f"duplicate segment_id: {segment.segment_id}")
        self.segments_by_id[segment.segment_id] = segment

    def register_binding(self, binding: SegmentBinding) -> None:
        if binding.binding_id in self.bindings_by_id:
            raise RuntimeError(f"duplicate binding_id: {binding.binding_id}")
        segment = self.segments_by_id.get(binding.segment_id)
        if segment is None:
            raise RuntimeError(f"unknown segment_id: {binding.segment_id}")
        self._validate_binding_projection(binding, segment)
        if not binding.is_active:
            raise RuntimeError("cannot register a closed binding")
        if len(binding.execution_block_refs) != len(binding.cache_block_keys):
            raise ValueError(
                "execution_block_refs and cache_block_keys must have equal length"
            )
        if len(set(binding.execution_block_refs)) != len(binding.execution_block_refs):
            raise ValueError("binding execution_block_refs must be unique")
        for ref in binding.execution_block_refs:
            if ref.request_id != binding.request_id:
                raise ValueError("ExecutionBlockRef request_id differs from binding")
            previous_binding_id = self._binding_id_by_execution_ref.get(ref)
            if previous_binding_id is not None:
                previous = self.bindings_by_id[previous_binding_id]
                if previous.is_active:
                    raise RuntimeError(
                        "ExecutionBlockRef is already owned by an active binding"
                    )

        self.bindings_by_id[binding.binding_id] = binding
        for ref, cache_block_key in zip(
            binding.execution_block_refs,
            binding.cache_block_keys,
            strict=True,
        ):
            self._binding_id_by_execution_ref[ref] = binding.binding_id
            self._binding_ids_by_block.setdefault(cache_block_key, set()).add(
                binding.binding_id
            )
            self._bind_existing_gpu_ref(cache_block_key, ref, binding.created_at_mono)

    def register_gpu_bundle(
        self,
        bundle: KVBlockBundle,
        replica: ReplicaHandle,
        *,
        now_mono: float,
    ) -> None:
        record = self.residency_table.put_gpu_bundle(bundle, replica)
        refs = self.execution_refs_for_block(bundle.cache_block_key)
        if refs:
            self.execution_table.bind_existing_gpu(
                cache_block_key=bundle.cache_block_key,
                gpu_replica=replica,
                content_version=record.content_version,
                location_version=record.location_version,
                execution_block_refs=refs,
                committed_at_mono=now_mono,
            )

    def add_lease(self, lease: TTLLease) -> None:
        binding = self.bindings_by_id.get(lease.binding_id)
        if binding is None or not binding.is_active:
            raise RuntimeError("lease requires an active canonical binding")
        if lease.owner_request_id != binding.request_id:
            raise ValueError("lease owner_request_id differs from binding")
        if lease.workflow_id != binding.workflow_id:
            raise ValueError("lease workflow_id differs from binding")
        if lease.workflow_epoch != binding.workflow_epoch:
            raise ValueError("lease workflow_epoch differs from binding")
        if not set(lease.covered_cache_block_keys).issubset(binding.cache_block_keys):
            raise ValueError("lease covers a block outside its binding")
        self.lease_table.add(lease)

    def invalidate_lease(self, lease_id: str, *, now_mono: float) -> bool:
        lease = self.lease_table.get(lease_id)
        if not lease.valid:
            return False
        lease.invalidate(now_mono)
        return True

    def mark_required(self, binding_id: str) -> None:
        self.bindings_by_id[binding_id].mark_required()

    def mark_tool_waiting(self, binding_id: str) -> None:
        self.bindings_by_id[binding_id].mark_tool_waiting()

    def mark_retained_cache(self, binding_id: str) -> None:
        self.bindings_by_id[binding_id].mark_retained_cache()

    def policy_for(self, cache_block_key: CacheBlockKey) -> BlockPolicy:
        return self.policy_resolver.resolve(
            cache_block_key,
            bindings=list(self.bindings_by_id.values()),
            segments_by_id=self.segments_by_id,
            lease_table=self.lease_table,
        )

    def plan_actions(
        self,
        cache_block_key: CacheBlockKey,
        *,
        now_mono: float,
        pressure: PressureSnapshot | None = None,
        copy_queue: CopyQueueSnapshot | None = None,
    ) -> tuple[ActionIntent, ...]:
        self.lease_table.expire(now_mono)
        policy = self.policy_for(cache_block_key)
        record = self.residency_table.get(cache_block_key)
        intents = self.policy_engine.decide(
            policy,
            record,
            now_mono=now_mono,
            pressure=pressure,
            copy_queue=copy_queue,
        )
        execution_refs = self.execution_refs_for_block(cache_block_key)
        return tuple(
            replace(intent, execution_block_refs=execution_refs)
            if intent.action == ActionType.RESTORE_H2D
            else intent
            for intent in intents
        )

    def submit_action(self, intent: ActionIntent, *, now_mono: float) -> ActionAck:
        record = self.residency_table.get(intent.cache_block_key)
        current_policy = self.policy_for(intent.cache_block_key)
        if intent.expected_location_version != record.location_version:
            raise RuntimeError("stale action location version")
        if intent.expected_content_version != record.content_version:
            raise RuntimeError("stale action content version")
        if intent.expected_block_policy_version != current_policy.block_policy_version:
            raise RuntimeError("stale action policy version")
        if intent.action == ActionType.FINAL_RECLAIM:
            self._require_reclaimable(intent.cache_block_key, policy=current_policy)
        return self.runtime_adapter.submit(intent, now_mono=now_mono)

    def complete_action(
        self,
        intent_id: str,
        *,
        now_mono: float,
    ) -> ActionCompletion:
        task = self.runtime_adapter.task_for_intent(intent_id)
        current_policy = self.policy_for(task.cache_block_key)
        return self.runtime_adapter.complete(
            intent_id,
            current_block_policy_version=current_policy.block_policy_version,
            now_mono=now_mono,
        )

    def drop_gpu_copy(
        self, cache_block_key: CacheBlockKey, *, now_mono: float
    ) -> ActionAck:
        policy = self.policy_for(cache_block_key)
        if policy.required_now:
            raise RuntimeError("cannot drop a GPU copy required by an active binding")
        if policy.has_active_lease:
            raise RuntimeError("cannot drop a GPU copy protected by an active lease")
        record = self.residency_table.get(cache_block_key)
        if record.state == ResidencyState.CPU_ONLY:
            return self._already_applied_ack(
                cache_block_key,
                ActionType.DROP_GPU_COPY,
                now_mono,
            )
        if record.state != ResidencyState.GPU_AND_CPU or record.gpu_replica is None:
            raise RuntimeError("drop_gpu_copy requires GPU_AND_CPU residency")

        mappings = self.execution_table.mappings_for_block(cache_block_key)
        self.execution_table.unmap_block(
            cache_block_key,
            expected_gpu_replica=record.gpu_replica,
        )
        intent = self._manual_intent(
            ActionType.DROP_GPU_COPY,
            cache_block_key,
            policy,
            now_mono,
            reason="orchestrator_safe_drop_gpu_copy",
        )
        ack = self.runtime_adapter.submit(intent, now_mono=now_mono)
        if ack.status != ActionAckStatus.ACCEPTED:
            self.execution_table.bind_existing_gpu(
                cache_block_key=cache_block_key,
                gpu_replica=record.gpu_replica,
                content_version=record.content_version,
                location_version=record.location_version,
                execution_block_refs=tuple(
                    mapping.execution_block_ref for mapping in mappings
                ),
                committed_at_mono=now_mono,
            )
            raise RuntimeError(f"GPU drop rejected after mapping drain: {ack.reason}")
        return ack

    def release_binding(
        self,
        binding_id: str,
        *,
        now_mono: float,
    ) -> BindingReleaseResult:
        binding = self.bindings_by_id[binding_id]
        if not binding.is_active:
            return BindingReleaseResult(
                binding_id=binding_id,
                already_closed=True,
                invalidated_lease_ids=(),
                unmapped_execution_refs=(),
                remaining_active_bindings=self._active_binding_count(),
            )

        invalidated = self.lease_table.close_binding(binding_id, now_mono)
        unmapped: list[ExecutionBlockRef] = []
        for ref, cache_block_key in zip(
            binding.execution_block_refs,
            binding.cache_block_keys,
            strict=True,
        ):
            if self.execution_table.unmap(
                ref,
                expected_cache_block_key=cache_block_key,
            ):
                unmapped.append(ref)
        binding.close(now_mono)
        return BindingReleaseResult(
            binding_id=binding_id,
            already_closed=False,
            invalidated_lease_ids=tuple(lease.lease_id for lease in invalidated),
            unmapped_execution_refs=tuple(unmapped),
            remaining_active_bindings=self._active_binding_count(),
        )

    def request_done(
        self,
        request_id: str,
        *,
        now_mono: float,
    ) -> tuple[BindingReleaseResult, ...]:
        return tuple(
            self.release_binding(binding.binding_id, now_mono=now_mono)
            for binding in self.bindings_by_id.values()
            if binding.request_id == request_id and binding.is_active
        )

    def workflow_done(
        self,
        workflow_id: str,
        *,
        now_mono: float,
    ) -> tuple[BindingReleaseResult, ...]:
        return tuple(
            self.release_binding(binding.binding_id, now_mono=now_mono)
            for binding in self.bindings_by_id.values()
            if binding.workflow_id == workflow_id and binding.is_active
        )

    def final_reclaim(self, cache_block_key: CacheBlockKey, *, now_mono: float) -> bool:
        record = self.residency_table.get(cache_block_key)
        if record.state == ResidencyState.FREED:
            return False
        policy = self.policy_for(cache_block_key)
        self._require_reclaimable(cache_block_key, policy=policy)
        intent = self._manual_intent(
            ActionType.FINAL_RECLAIM,
            cache_block_key,
            policy,
            now_mono,
            reason="orchestrator_last_owner_reclaim",
        )
        ack = self.runtime_adapter.submit(intent, now_mono=now_mono)
        if ack.status != ActionAckStatus.ACCEPTED:
            raise RuntimeError(f"final reclaim rejected: {ack.reason}")
        return True

    def ready_for_binding(self, binding_id: str) -> ReadyGateResult:
        binding = self.bindings_by_id[binding_id]
        refs_by_block: dict[CacheBlockKey, list[ExecutionBlockRef]] = {}
        for ref, cache_block_key in zip(
            binding.execution_block_refs,
            binding.cache_block_keys,
            strict=True,
        ):
            refs_by_block.setdefault(cache_block_key, []).append(ref)
        return self.ready_gate.evaluate(
            binding.cache_block_keys,
            execution_refs_by_block=refs_by_block,
        )

    def execution_refs_for_block(
        self,
        cache_block_key: CacheBlockKey,
    ) -> tuple[ExecutionBlockRef, ...]:
        refs: list[ExecutionBlockRef] = []
        for binding_id in sorted(self._binding_ids_by_block.get(cache_block_key, ())):
            binding = self.bindings_by_id[binding_id]
            if not binding.is_active:
                continue
            refs.extend(
                ref
                for ref, block in zip(
                    binding.execution_block_refs,
                    binding.cache_block_keys,
                    strict=True,
                )
                if block == cache_block_key
            )
        return tuple(refs)

    def audit(self) -> LifecycleOrchestratorAudit:
        orphan_lease_ids: list[str] = []
        orphan_refs: list[ExecutionBlockRef] = []
        missing_refs: list[ExecutionBlockRef] = []
        stale_refs: list[ExecutionBlockRef] = []
        records_by_block = {
            record.cache_block_key: record for record in self.residency_table.records()
        }
        mappings = self.execution_table.mappings()
        for mapping in mappings:
            binding_id = self._binding_id_by_execution_ref.get(
                mapping.execution_block_ref
            )
            binding = (
                self.bindings_by_id.get(binding_id) if binding_id is not None else None
            )
            if (
                binding is None
                or not binding.is_active
                or mapping.cache_block_key not in binding.cache_block_keys
            ):
                orphan_refs.append(mapping.execution_block_ref)
            record = records_by_block.get(mapping.cache_block_key)
            if record is None or record.gpu_replica != mapping.gpu_replica:
                stale_refs.append(mapping.execution_block_ref)

        for lease in self.lease_table.leases():
            if not lease.valid:
                continue
            binding = self.bindings_by_id.get(lease.binding_id)
            if (
                binding is None
                or not binding.is_active
                or lease.owner_request_id != binding.request_id
                or not set(lease.covered_cache_block_keys).issubset(
                    binding.cache_block_keys
                )
            ):
                orphan_lease_ids.append(lease.lease_id)

        for record in self.residency_table.records():
            if (
                not record.gpu_copy_valid
                or not record.execution_mapping_ready
                or record.gpu_replica is None
            ):
                continue
            for ref in self.execution_refs_for_block(record.cache_block_key):
                if not self.execution_table.is_ready(
                    ref,
                    record.cache_block_key,
                    record.gpu_replica,
                ):
                    missing_refs.append(ref)

        unsafe_freed = []
        for record in self.residency_table.records():
            if record.state != ResidencyState.FREED:
                continue
            if self._active_bindings_for_block(
                record.cache_block_key
            ) or self.lease_table.has_active_lease(record.cache_block_key):
                unsafe_freed.append(record.cache_block_key)
        return LifecycleOrchestratorAudit(
            active_bindings=self._active_binding_count(),
            active_leases=sum(lease.valid for lease in self.lease_table.leases()),
            execution_mappings=len(mappings),
            orphan_lease_ids=tuple(orphan_lease_ids),
            orphan_execution_refs=tuple(orphan_refs),
            missing_execution_refs=tuple(missing_refs),
            stale_allocation_refs=tuple(stale_refs),
            freed_blocks_with_live_owners=tuple(unsafe_freed),
        )

    def assert_invariants(self) -> None:
        audit = self.audit()
        if not audit.passed:
            raise RuntimeError(f"canonical lifecycle invariant failure: {audit}")

    def _bind_existing_gpu_ref(
        self,
        cache_block_key: CacheBlockKey,
        ref: ExecutionBlockRef,
        now_mono: float,
    ) -> None:
        try:
            record = self.residency_table.get(cache_block_key)
        except KeyError:
            return
        if (
            record.gpu_replica is None
            or not record.gpu_copy_valid
            or record.state not in {ResidencyState.GPU_ONLY, ResidencyState.GPU_AND_CPU}
        ):
            return
        self.execution_table.bind_existing_gpu(
            cache_block_key=cache_block_key,
            gpu_replica=record.gpu_replica,
            content_version=record.content_version,
            location_version=record.location_version,
            execution_block_refs=(ref,),
            committed_at_mono=now_mono,
        )

    def _manual_intent(
        self,
        action: ActionType,
        cache_block_key: CacheBlockKey,
        policy: BlockPolicy,
        now_mono: float,
        *,
        reason: str,
    ) -> ActionIntent:
        ordinal = next(self._intent_ids)
        intent_id = f"orchestrator-{action.value.lower()}-{ordinal}"
        record = self.residency_table.get(cache_block_key)
        priority = (
            ActionPriority.SEMANTIC_DEAD_RECLAIM
            if action == ActionType.FINAL_RECLAIM
            else ActionPriority.CACHE_EVICTABLE_D2H
        )
        return ActionIntent(
            intent_id=intent_id,
            idempotency_key=intent_id,
            attempt=1,
            action=action,
            cache_block_key=cache_block_key,
            expected_block_policy_version=policy.block_policy_version,
            expected_location_version=record.location_version,
            expected_content_version=record.content_version,
            priority=priority,
            deadline_mono=None,
            reason_code=reason,
            created_at_mono=now_mono,
            expires_at_mono=now_mono + 30.0,
        )

    def _already_applied_ack(
        self,
        cache_block_key: CacheBlockKey,
        action: ActionType,
        now_mono: float,
    ) -> ActionAck:
        ordinal = next(self._intent_ids)
        return ActionAck(
            intent_id=f"orchestrator-{action.value.lower()}-{ordinal}",
            action=action,
            status=ActionAckStatus.DUPLICATE,
            reason=f"already applied for {cache_block_key.block_hash}",
            previous_result=ActionAckStatus.ACCEPTED.value,
            created_at_mono=now_mono,
        )

    def _require_reclaimable(
        self,
        cache_block_key: CacheBlockKey,
        *,
        policy: BlockPolicy | None = None,
    ) -> None:
        resolved_policy = policy or self.policy_for(cache_block_key)
        if resolved_policy.active_binding_count:
            raise RuntimeError("cannot reclaim a block with active bindings")
        if resolved_policy.has_active_lease:
            raise RuntimeError("cannot reclaim a block with active leases")
        if self.execution_table.mappings_for_block(cache_block_key):
            raise RuntimeError("cannot reclaim a block with execution mappings")
        record = self.residency_table.get(cache_block_key)
        if record.inflight_transfer_task_id is not None:
            raise RuntimeError("cannot reclaim a block with an inflight transfer")

    def _active_bindings_for_block(
        self,
        cache_block_key: CacheBlockKey,
    ) -> tuple[SegmentBinding, ...]:
        return tuple(
            self.bindings_by_id[binding_id]
            for binding_id in self._binding_ids_by_block.get(cache_block_key, ())
            if self.bindings_by_id[binding_id].is_active
        )

    def _active_binding_count(self) -> int:
        return sum(binding.is_active for binding in self.bindings_by_id.values())

    @staticmethod
    def _validate_binding_projection(
        binding: SegmentBinding,
        segment: SegmentMeta,
    ) -> None:
        expected = (
            segment.semantic_segment_id,
            segment.request_id,
            segment.program_id,
            segment.workflow_id,
            segment.workflow_epoch,
        )
        observed = (
            binding.semantic_segment_id,
            binding.request_id,
            binding.program_id,
            binding.workflow_id,
            binding.workflow_epoch,
        )
        if observed != expected:
            raise ValueError("binding metadata differs from canonical SegmentMeta")
