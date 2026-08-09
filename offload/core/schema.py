"""Application-layer fusion schema for DAG/TTL KV offload policy."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from offload.core.types import KVBlockEntry, KVLocation, SegmentType


class WorkflowPhase(str, Enum):
    INIT = "init"
    ACTIVE = "active"
    TOOL_WAITING = "tool_waiting"
    SWITCHING = "switching"
    DONE = "done"


class ReuseScope(str, Enum):
    GLOBAL = "global"
    WORKFLOW_LOCAL = "workflow_local"
    BRANCH_LOCAL = "branch_local"


class CacheClass(str, Enum):
    CURRENT_WORKFLOW = "current_workflow"
    GLOBAL_CACHE = "global_cache"
    POST_WORKFLOW_COLD = "post_workflow_cold"
    RECLAIMABLE = "reclaimable"


class TTLState(str, Enum):
    TTL_PROTECTED = "ttl_protected"
    TTL_EXPIRED_GPU_KEPT = "ttl_expired_gpu_kept"
    OFFLOAD_ELIGIBLE = "offload_eligible"
    TTL_INVALID = "ttl_invalid"


class LifecycleState(str, Enum):
    GPU_ONLY = "gpu_only"
    DEMOTING = "demoting"
    GPU_AND_CPU = "gpu_and_cpu"
    CPU_ONLY = "cpu_only"
    PROMOTING = "promoting"
    UNREFERENCED = "unreferenced"
    FREED = "freed"


class PolicyIntentAction(str, Enum):
    KEEP_GPU_PROTECTED = "keep_gpu_protected"
    OFFLOAD_ELIGIBLE = "offload_eligible"
    OFFLOAD_REQUEST = "offload_request"
    PREFETCH_GPU = "prefetch_gpu"
    RECLAIMABLE = "reclaimable"
    RELEASE = "release"


SEGMENT_ACTION_TO_POLICY_INTENT = {
    "protect": PolicyIntentAction.KEEP_GPU_PROTECTED,
    "keep_gpu": PolicyIntentAction.KEEP_GPU_PROTECTED,
    "offload_eligible": PolicyIntentAction.OFFLOAD_ELIGIBLE,
    "offload_cpu": PolicyIntentAction.OFFLOAD_REQUEST,
    "mark_reclaimable": PolicyIntentAction.RECLAIMABLE,
    "release": PolicyIntentAction.RELEASE,
}


@dataclass(frozen=True)
class ToolRecord:
    node_id: str
    tool_name: str | None = None
    request_id: str | None = None
    started_at_ms: float | None = None
    finished_at_ms: float | None = None
    predicted_duration_ms: float | None = None
    actual_duration_ms: float | None = None


@dataclass
class ProgramState:
    """DAG execution state shared by TTL, next-use, and placement policy."""

    program_id: str
    workflow_phase: WorkflowPhase = WorkflowPhase.INIT
    active_node_id: str | None = None
    successors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    finished_nodes: set[str] = field(default_factory=set)
    branch_state: dict[str, str] = field(default_factory=dict)
    tool_records: list[ToolRecord] = field(default_factory=list)
    current_l0_hashes: set[str] = field(default_factory=set)
    ttl_epoch_map: dict[str, int] = field(default_factory=dict)

    def ttl_epoch_for(self, segment_id: str) -> int:
        return self.ttl_epoch_map.get(segment_id, 0)

    def bump_ttl_epoch(self, segment_id: str) -> int:
        next_epoch = self.ttl_epoch_for(segment_id) + 1
        self.ttl_epoch_map[segment_id] = next_epoch
        return next_epoch


@dataclass
class SegmentMeta:
    """Canonical application-layer metadata for one logical KV segment."""

    segment_id: str
    program_id: str
    request_id: str
    node_id: str | None
    task_tier: SegmentType
    workflow_active: bool = True
    reuse_scope: ReuseScope = ReuseScope.WORKFLOW_LOCAL
    cache_class: CacheClass = CacheClass.CURRENT_WORKFLOW
    fanout: int = 1
    recent_access_count: int = 0
    recently_active: bool = False
    content_hash: str | None = None
    token_range: tuple[int, int] | None = None
    logical_block_range: tuple[int, int] | None = None
    mixed_block_policy: str = "inherited_highest_priority"
    ttl_start_time: float | None = None
    ttl_duration: float | None = None
    ttl_deadline: float | None = None
    ttl_epoch: int = 0
    ttl_state: TTLState = TTLState.TTL_PROTECTED
    next_use_time: float | None = None
    next_use_uncertain: bool = False
    prefetch_start: float | None = None
    must_restore: bool = False
    location: KVLocation = KVLocation.GPU
    lifecycle_state: LifecycleState = LifecycleState.GPU_ONLY
    reclaimable: bool = False
    version: int = 0
    ref_count: int = 1

    @property
    def logical_block_ids(self) -> tuple[int, ...]:
        if self.logical_block_range is None:
            return ()
        start, end = self.logical_block_range
        return tuple(range(start, end))

    @classmethod
    def from_block_entry(
        cls,
        entry: KVBlockEntry,
        *,
        program_id: str,
        node_id: str | None = None,
        segment_id: str | None = None,
        token_range: tuple[int, int] | None = None,
        content_hash: str | None = None,
        ttl_epoch: int = 0,
    ) -> "SegmentMeta":
        block_id = entry.logical_block_id
        return cls(
            segment_id=segment_id or f"{entry.request_id}:{block_id}",
            program_id=program_id,
            request_id=entry.request_id,
            node_id=node_id,
            task_tier=entry.segment_type,
            content_hash=content_hash,
            token_range=token_range,
            logical_block_range=(block_id, block_id + 1),
            ttl_epoch=ttl_epoch,
            location=entry.location,
            lifecycle_state=lifecycle_state_from_location(entry.location),
            version=entry.version,
            ref_count=entry.ref_count,
        )


@dataclass(frozen=True)
class PolicyIntent:
    """Explainable application-layer policy intent before system arbitration."""

    action: PolicyIntentAction
    program_id: str
    request_id: str
    segment_id: str
    logical_block_ids: tuple[int, ...]
    task_tier: SegmentType
    priority: int
    reason: str
    ttl_epoch: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_policy_decision(
        cls,
        decision: Any,
        *,
        program_id: str,
        segment: SegmentMeta | None = None,
        segment_id: str | None = None,
        ttl_epoch: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> "PolicyIntent":
        raw_action = getattr(decision, "action")
        action_value = getattr(raw_action, "value", raw_action)
        try:
            intent_action = SEGMENT_ACTION_TO_POLICY_INTENT[str(action_value)]
        except KeyError as exc:
            raise ValueError(f"unsupported policy action: {action_value}") from exc

        logical_block_id = getattr(decision, "logical_block_id")
        return cls(
            action=intent_action,
            program_id=program_id,
            request_id=getattr(decision, "request_id"),
            segment_id=(
                segment.segment_id
                if segment is not None
                else segment_id or f"{getattr(decision, 'request_id')}:{logical_block_id}"
            ),
            logical_block_ids=(
                segment.logical_block_ids
                if segment is not None
                else (logical_block_id,)
            ),
            task_tier=getattr(decision, "segment_type"),
            priority=getattr(decision, "priority"),
            reason=getattr(decision, "reason"),
            ttl_epoch=segment.ttl_epoch if segment is not None else ttl_epoch,
            metadata=metadata or {},
        )


def lifecycle_state_from_location(location: KVLocation) -> LifecycleState:
    if location == KVLocation.GPU:
        return LifecycleState.GPU_ONLY
    if location == KVLocation.CPU:
        return LifecycleState.CPU_ONLY
    if location == KVLocation.D2H_COPYING:
        return LifecycleState.DEMOTING
    if location == KVLocation.H2D_COPYING:
        return LifecycleState.PROMOTING
    raise ValueError(f"unsupported KV location: {location}")
