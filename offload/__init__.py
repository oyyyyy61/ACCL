"""Public convenience API for the offload prototype.

These exports cover the legacy manager and application-integration paths. New
component-model code should import explicitly from :mod:`offload.core` or
:mod:`offload.runtime` to avoid similarly named objects from different paths.
"""

from offload.benchmarks.benchmark_layering import (
    AGENCYBENCH_L0_PREFIX,
    BenchmarkSegment,
    audit_agencybench_dag_input_fidelity,
    build_agencybench_segments,
    segment_types_for_blocks,
)
from offload.integrations.adapters import (
    SchemaAdapterResult,
    agencybench_program_id,
    build_agencybench_schema,
    program_state_from_agencybench_record,
    program_state_from_langgraph_state,
    segment_meta_from_agencybench_record,
    segment_meta_from_segments,
    stable_content_hash,
)
from offload.integrations.annotator import PromptAnnotation, PromptSegmentAnnotator
from offload.runtime.cpu_block_buffer import CPUBlock, CPUBlockBuffer, CPUBlockState
from offload.core.estimators import (
    NextUseEstimator,
    NextUseEstimatorConfig,
    TTLEstimator,
    TTLEstimatorConfig,
)
from offload.runtime.gpu_allocator import GPUBlockPayloadStore, InMemoryGPUBlockAllocator
from offload.core.lifecycle import (
    LifecycleDecision,
    LifecycleDecisionStatus,
    SystemAction,
    SystemLifecycleAdapter,
    SystemLifecycleConfig,
    SystemPressure,
)
from offload.runtime.location_table import KVLocationTable
from offload.runtime.manager import AgentKVOffloadManager
from offload.core.metadata_bridge import MetadataBridge, MetadataBridgeConfig
from offload.core.observer import DAGEvent, DAGExecutionObserver
from offload.core.placement import PlacementPolicyConfig, PlacementPolicyEngine
from offload.core.policy import (
    LayeredOffloadSelector,
    OffloadPolicyConfig,
    SegmentAction,
    SegmentDecision,
)
from offload.runtime.runtime_integration import (
    LifecycleActionExecutor,
    LifecycleExecutionResult,
    build_application_kv_metadata,
    merge_native_kv_metadata,
)
from offload.core.schema import (
    CacheClass,
    LifecycleState,
    PolicyIntent,
    PolicyIntentAction,
    ProgramState,
    ReuseScope,
    SegmentMeta,
    TTLState,
    ToolRecord,
    WorkflowPhase,
    lifecycle_state_from_location,
)
from offload.benchmarks.shared_prefix_eval import (
    SharedPrefixSavings,
    estimate_shared_prefix_savings,
)
from offload.benchmarks.shared_prefix_policy import (
    SharedPrefixDecision,
    SharedPrefixPolicy,
    SharedPrefixPolicyConfig,
)
from offload.integrations.token_mapping import (
    LogicalBlockSpan,
    SegmentTokenSpan,
    TokenBlockMapping,
    block_segment_types,
    load_tokenizer,
    map_segments_to_token_blocks,
)
from offload.runtime.transfer import ManualTransferEngine, TransferEngine, TransferHandle
from offload.core.types import (
    KVBlockEntry,
    KVLocation,
    LogicalBlockKey,
    RequestState,
    SegmentType,
)
from offload.runtime.vllm_adapter import SchedulerAdmission, VLLMOffloadAdapter
from offload.runtime.workflow_switch import (
    WorkflowSwitchConfig,
    WorkflowSwitchEvaluator,
    WorkflowSwitchResult,
)

__all__ = [
    "AgentKVOffloadManager",
    "AGENCYBENCH_L0_PREFIX",
    "agencybench_program_id",
    "audit_agencybench_dag_input_fidelity",
    "BenchmarkSegment",
    "build_application_kv_metadata",
    "build_agencybench_schema",
    "build_agencybench_segments",
    "CPUBlock",
    "CPUBlockBuffer",
    "CPUBlockState",
    "DAGEvent",
    "DAGExecutionObserver",
    "NextUseEstimator",
    "NextUseEstimatorConfig",
    "GPUBlockPayloadStore",
    "InMemoryGPUBlockAllocator",
    "KVBlockEntry",
    "KVLocation",
    "KVLocationTable",
    "LayeredOffloadSelector",
    "LifecycleActionExecutor",
    "LifecycleDecision",
    "LifecycleDecisionStatus",
    "LifecycleExecutionResult",
    "LifecycleState",
    "LogicalBlockSpan",
    "LogicalBlockKey",
    "ManualTransferEngine",
    "MetadataBridge",
    "MetadataBridgeConfig",
    "merge_native_kv_metadata",
    "OffloadPolicyConfig",
    "PolicyIntent",
    "PolicyIntentAction",
    "PlacementPolicyConfig",
    "PlacementPolicyEngine",
    "PromptAnnotation",
    "PromptSegmentAnnotator",
    "ProgramState",
    "program_state_from_agencybench_record",
    "program_state_from_langgraph_state",
    "RequestState",
    "ReuseScope",
    "CacheClass",
    "SchedulerAdmission",
    "SchemaAdapterResult",
    "SegmentAction",
    "SegmentDecision",
    "segment_meta_from_agencybench_record",
    "segment_meta_from_segments",
    "SegmentMeta",
    "SegmentTokenSpan",
    "SegmentType",
    "SharedPrefixDecision",
    "SharedPrefixPolicy",
    "SharedPrefixPolicyConfig",
    "SharedPrefixSavings",
    "stable_content_hash",
    "SystemAction",
    "SystemLifecycleAdapter",
    "SystemLifecycleConfig",
    "SystemPressure",
    "segment_types_for_blocks",
    "estimate_shared_prefix_savings",
    "TokenBlockMapping",
    "block_segment_types",
    "load_tokenizer",
    "map_segments_to_token_blocks",
    "lifecycle_state_from_location",
    "TTLState",
    "TTLEstimator",
    "TTLEstimatorConfig",
    "ToolRecord",
    "TransferEngine",
    "TransferHandle",
    "VLLMOffloadAdapter",
    "WorkflowPhase",
    "WorkflowSwitchConfig",
    "WorkflowSwitchEvaluator",
    "WorkflowSwitchResult",
]
