"""Frozen Qwen3 KV-tensor correctness run for the canonical M2 orchestrator."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import random
import sys
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from offload.benchmarks.measurement.control_abba import (
    fingerprint_environment,
    fingerprint_path,
    verify_provenance,
)
from offload.benchmarks.paths import DEFAULT_MODEL_PATH, DEFAULT_OUTPUT_ROOT
from offload.core.action_intent import ActionAckStatus, ActionType
from offload.core.identity import (
    CacheBlockKey,
    DeviceType,
    ExecutionBlockRef,
    KVLayoutDescriptor,
    ReplicaHandle,
)
from offload.core.policy_engine_v34 import PressureLevel, PressureSnapshot
from offload.core.segment_binding import (
    RetentionClass,
    ReuseScope,
    SegmentBinding,
    SegmentMeta,
    SourceType,
    TaskTier,
)
from offload.core.ttl_lease import LeaseReason, TTLLease
from offload.runtime.dag_lifecycle_orchestrator import DAGLifecycleOrchestrator
from offload.runtime.kv_block_bundle import KVBlockBundle, TensorRegion

SCHEMA_VERSION = "m2_live_orchestrator_protocol_v1"
RESULT_SCHEMA_VERSION = "m2_live_orchestrator_result_v1"
DEFAULT_MODEL = str(DEFAULT_MODEL_PATH)
DEFAULT_PROMPT = (
    "User: State two properties of a directed acyclic graph in one sentence.\n"
    "Assistant:"
)


@dataclass(frozen=True)
class CacheTensorSpec:
    layer_index: int
    tensor_name: str
    shape: tuple[int, ...]
    dtype: str
    offset_bytes: int
    length_bytes: int

    def to_json(self) -> dict[str, Any]:
        return {
            "layer_index": self.layer_index,
            "tensor_name": self.tensor_name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "offset_bytes": self.offset_bytes,
            "length_bytes": self.length_bytes,
        }

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> CacheTensorSpec:
        return cls(
            layer_index=int(payload["layer_index"]),
            tensor_name=str(payload["tensor_name"]),
            shape=tuple(int(item) for item in payload["shape"]),
            dtype=str(payload["dtype"]),
            offset_bytes=int(payload["offset_bytes"]),
            length_bytes=int(payload["length_bytes"]),
        )


def serialize_dynamic_cache(cache: Iterable[tuple[Any, ...]]):
    """Serialize a Transformers cache into one deterministic byte payload."""

    import torch

    payload_parts: list[bytes] = []
    specs: list[CacheTensorSpec] = []
    k_regions: list[TensorRegion] = []
    v_regions: list[TensorRegion] = []
    offset = 0
    for layer_index, layer in enumerate(cache):
        key_tensor, value_tensor = layer[0], layer[1]
        if key_tensor is None or value_tensor is None:
            raise RuntimeError(f"cache layer {layer_index} is uninitialized")
        for tensor_name, tensor, regions in (
            ("K", key_tensor, k_regions),
            ("V", value_tensor, v_regions),
        ):
            contiguous = tensor.detach().contiguous().cpu()
            raw = contiguous.view(torch.uint8).numpy().tobytes()
            spec = CacheTensorSpec(
                layer_index=layer_index,
                tensor_name=tensor_name,
                shape=tuple(contiguous.shape),
                dtype=str(contiguous.dtype).removeprefix("torch."),
                offset_bytes=offset,
                length_bytes=len(raw),
            )
            specs.append(spec)
            regions.append(
                TensorRegion(
                    layer_index=layer_index,
                    tensor_name=tensor_name,
                    offset_bytes=offset,
                    length_bytes=len(raw),
                )
            )
            payload_parts.append(raw)
            offset += len(raw)
    if not specs:
        raise RuntimeError("model returned an empty KV cache")
    return b"".join(payload_parts), tuple(specs), k_regions, v_regions


def restore_dynamic_cache(
    payload: bytes,
    specs: Iterable[CacheTensorSpec],
    *,
    device: str,
    config: Any | None = None,
):
    """Restore a byte-exact DynamicCache on the target device."""

    import torch
    from transformers import DynamicCache

    dtype_by_name = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    by_layer: dict[int, dict[str, Any]] = {}
    for spec in specs:
        try:
            dtype = dtype_by_name[spec.dtype]
        except KeyError as exc:
            raise ValueError(f"unsupported cache dtype: {spec.dtype}") from exc
        raw = bytearray(
            payload[spec.offset_bytes : spec.offset_bytes + spec.length_bytes]
        )
        tensor = torch.frombuffer(raw, dtype=torch.uint8).clone().view(dtype)
        tensor = tensor.reshape(spec.shape).to(device=device)
        by_layer.setdefault(spec.layer_index, {})[spec.tensor_name] = tensor
    expected_layers = list(range(max(by_layer) + 1))
    if sorted(by_layer) != expected_layers:
        raise RuntimeError("cache tensor specs do not form a dense layer sequence")
    ddp_cache_data = []
    for layer_index in expected_layers:
        layer = by_layer[layer_index]
        if set(layer) != {"K", "V"}:
            raise RuntimeError(f"cache layer {layer_index} lacks K or V")
        ddp_cache_data.append((layer["K"], layer["V"], None))
    return DynamicCache(ddp_cache_data=ddp_cache_data, config=config)


def _canonical_json(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _build_provenance(model: str) -> dict[str, Any]:
    package_root = Path(__file__).resolve().parents[1]
    records = {
        "runner_module": fingerprint_path(Path(__file__).resolve()),
        "offload_python_source": fingerprint_path(package_root, suffixes=(".py",)),
        "environment": fingerprint_environment(),
        "model": fingerprint_path(model),
        "tokenizer": fingerprint_path(model),
        "m1_acceptance": fingerprint_path(
            package_root / "experiments/results/m1_acceptance_20260724/SHA256SUMS"
        ),
    }
    return {
        "schema_version": "m2_live_orchestrator_provenance_v1",
        "records": records,
        "core_payloads_frozen": all(
            record["status"] in {"content_frozen", "identity_frozen"}
            for record in records.values()
        ),
    }


def prepare_protocol(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite protocol: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "configuration": {
            "model": str(Path(args.model).resolve()),
            "prompt": args.prompt,
            "continuation_tokens": args.continuation_tokens,
            "seed": args.seed,
            "device": "cuda:0",
            "dtype": "bfloat16",
            "attention_implementation": "eager",
            "bridge": "transformers_dynamic_cache_tensor_bytes",
        },
        "acceptance": {
            "token_ids_exact": True,
            "logits_exact": True,
            "payload_sha256_exact": True,
            "orchestrator_audit_passed": True,
            "all_final_live_counts_zero": True,
        },
        "provenance": _build_provenance(args.model),
    }
    payload["protocol_sha256"] = _sha256_bytes(_canonical_json(payload))
    _write_json(output, payload)
    print(
        json.dumps(
            {"protocol": str(output), "protocol_sha256": payload["protocol_sha256"]}
        )
    )
    return 0


def _validate_protocol(protocol: Mapping[str, Any]) -> None:
    if protocol.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported M2 live protocol schema")
    expected = protocol.get("protocol_sha256")
    unsigned = dict(protocol)
    unsigned.pop("protocol_sha256", None)
    observed = _sha256_bytes(_canonical_json(unsigned))
    if observed != expected:
        raise ValueError("protocol_sha256 mismatch")
    provenance_result = verify_provenance(protocol["provenance"])
    if not provenance_result["passed"]:
        raise RuntimeError(f"provenance mismatch: {provenance_result}")


def _segment(name: str, request_id: str, prefix_length: int) -> SegmentMeta:
    return SegmentMeta(
        segment_id=f"segment-{name}",
        semantic_segment_id="semantic-shared-prefix",
        program_id="m2-live-program",
        workflow_id="m2-live-workflow",
        workflow_epoch=1,
        request_id=request_id,
        node_id=f"node-{name}",
        source_type=SourceType.USER_INPUT,
        reuse_scope=ReuseScope.WORKFLOW_SHARED,
        token_range=(0, prefix_length),
        task_tier=TaskTier.L2,
        tier_reason="m2_live_equivalence",
        retention_class=RetentionClass.CURRENT_WORKFLOW,
        next_use_lower_bound=100.0,
        next_use_estimate=100.0,
        next_use_confidence=1.0,
        policy_input_version=1,
    )


def _binding(
    name: str,
    request_id: str,
    cache_block_key: CacheBlockKey,
) -> SegmentBinding:
    return SegmentBinding(
        binding_id=f"binding-{name}",
        segment_id=f"segment-{name}",
        semantic_segment_id="semantic-shared-prefix",
        request_id=request_id,
        program_id="m2-live-program",
        workflow_id="m2-live-workflow",
        workflow_epoch=1,
        execution_block_refs=[ExecutionBlockRef(f"sequence-{name}", 0, request_id)],
        cache_block_keys=[cache_block_key],
        created_at_mono=1.0,
    )


def _greedy_continue(
    model: Any,
    cache: Any,
    first_token: Any,
    *,
    prefix_length: int,
    continuation_tokens: int,
) -> tuple[list[int], list[Any]]:
    import torch

    token_ids = [int(first_token.item())]
    logits_by_step = []
    current = first_token.reshape(1, 1)
    current_length = prefix_length
    for _ in range(max(0, continuation_tokens - 1)):
        attention_mask = torch.ones(
            (1, current_length + 1),
            dtype=torch.long,
            device=current.device,
        )
        cache_position = torch.tensor(
            [current_length],
            dtype=torch.long,
            device=current.device,
        )
        with torch.inference_mode():
            output = model(
                input_ids=current,
                attention_mask=attention_mask,
                past_key_values=cache,
                cache_position=cache_position,
                use_cache=True,
                logits_to_keep=1,
            )
        step_logits = output.logits[:, -1, :].float().cpu()
        logits_by_step.append(step_logits)
        current = step_logits.argmax(dim=-1).to(device=current.device)
        token_ids.append(int(current.item()))
        cache = output.past_key_values
        current_length += 1
    return token_ids, logits_by_step


def _run_gpu(protocol: Mapping[str, Any]) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config = protocol["configuration"]
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model_path = str(config["model"])
    device = str(config["device"])

    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        attn_implementation=str(config["attention_implementation"]),
    )
    model.eval()
    torch.cuda.synchronize()
    model_load_seconds = time.perf_counter() - load_started

    encoded = tokenizer(
        str(config["prompt"]),
        return_tensors="pt",
        add_special_tokens=True,
    )
    input_ids = encoded.input_ids.to(device)
    attention_mask = encoded.attention_mask.to(device)
    prefix_length = int(input_ids.shape[1])
    continuation_tokens = int(config["continuation_tokens"])
    if continuation_tokens < 2:
        raise ValueError("continuation_tokens must be at least 2")

    with torch.inference_mode():
        prefix_output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            logits_to_keep=1,
        )
    first_token = prefix_output.logits[:, -1, :].argmax(dim=-1)

    torch.cuda.synchronize()
    serialize_started = time.perf_counter()
    payload, specs, k_regions, v_regions = serialize_dynamic_cache(
        prefix_output.past_key_values
    )
    torch.cuda.synchronize()
    tensor_d2h_seconds = time.perf_counter() - serialize_started
    payload_sha256 = _sha256_bytes(payload)

    baseline_tokens, baseline_logits = _greedy_continue(
        model,
        prefix_output.past_key_values,
        first_token,
        prefix_length=prefix_length,
        continuation_tokens=continuation_tokens,
    )
    del prefix_output
    gc.collect()
    torch.cuda.empty_cache()

    cache_block_key = CacheBlockKey(
        block_hash=payload_sha256,
        parent_block_hash=None,
        model_fingerprint=protocol["provenance"]["records"]["model"]["sha256"],
        tokenizer_fingerprint=protocol["provenance"]["records"]["tokenizer"]["sha256"],
        lora_or_adapter_fingerprint=None,
        block_size=prefix_length,
        kv_dtype="bfloat16",
    )
    first_segment = _segment("a", "request-a", prefix_length)
    second_segment = _segment("b", "request-b", prefix_length)
    first_binding = _binding("a", "request-a", cache_block_key)
    second_binding = _binding("b", "request-b", cache_block_key)

    layout = KVLayoutDescriptor(
        target_vllm_commit="transformers-bridge",
        model_id=model_path,
        tokenizer_id=model_path,
        attention_backend="eager",
        block_size=prefix_length,
        kv_cache_dtype="bfloat16",
        num_layers=len(k_regions),
        num_kv_heads=int(model.config.num_key_value_heads),
        head_size=int(model.config.head_dim),
        per_layer_shape=json.dumps(specs[0].shape),
        per_layer_stride="contiguous",
        bytes_per_block=len(payload),
    )
    bundle = KVBlockBundle(
        cache_block_key=cache_block_key,
        layout=layout,
        valid_token_count=prefix_length,
        sealed=True,
        content_version=1,
        k_tensor_regions_by_layer=k_regions,
        v_tensor_regions_by_layer=v_regions,
        total_bytes=len(payload),
        payload=payload,
    )

    orchestrator = DAGLifecycleOrchestrator()
    orchestrator.register_segment(first_segment)
    orchestrator.register_segment(second_segment)
    orchestrator.register_binding(first_binding)
    orchestrator.register_binding(second_binding)
    orchestrator.register_gpu_bundle(
        bundle,
        ReplicaHandle(DeviceType.GPU, 0, "transformers-prefix-cache", 1),
        now_mono=1.0,
    )
    orchestrator.mark_tool_waiting(first_binding.binding_id)
    orchestrator.mark_tool_waiting(second_binding.binding_id)
    orchestrator.add_lease(
        TTLLease(
            lease_id="lease-a",
            owner_request_id="request-a",
            binding_id=first_binding.binding_id,
            covered_cache_block_keys=[cache_block_key],
            workflow_id="m2-live-workflow",
            workflow_epoch=1,
            turn_id=1,
            start_time_mono=1.0,
            deadline_mono=10.0,
            reason=LeaseReason.TOOL_WAIT,
        )
    )
    pressure = PressureSnapshot(gpu=PressureLevel.MID)
    lease_blocked_actions = orchestrator.plan_actions(
        cache_block_key,
        now_mono=2.0,
        pressure=pressure,
    )
    if lease_blocked_actions:
        raise RuntimeError("active lease failed to block D2H")
    orchestrator.invalidate_lease("lease-a", now_mono=3.0)
    orchestrator.mark_retained_cache(first_binding.binding_id)
    orchestrator.mark_retained_cache(second_binding.binding_id)
    offload_actions = orchestrator.plan_actions(
        cache_block_key,
        now_mono=4.0,
        pressure=pressure,
    )
    if [intent.action for intent in offload_actions] != [ActionType.OFFLOAD_D2H]:
        raise RuntimeError("canonical policy failed to issue exactly one D2H")
    offload_ack = orchestrator.submit_action(offload_actions[0], now_mono=4.0)
    offload_completion = orchestrator.complete_action(
        offload_actions[0].intent_id,
        now_mono=4.1,
    )
    drop_ack = orchestrator.drop_gpu_copy(cache_block_key, now_mono=4.2)

    orchestrator.mark_required(first_binding.binding_id)
    orchestrator.mark_required(second_binding.binding_id)
    restore_actions = orchestrator.plan_actions(cache_block_key, now_mono=5.0)
    if [intent.action for intent in restore_actions] != [ActionType.RESTORE_H2D]:
        raise RuntimeError("canonical policy failed to issue exactly one H2D")
    restore_ack = orchestrator.submit_action(restore_actions[0], now_mono=5.0)
    restore_completion = orchestrator.complete_action(
        restore_actions[0].intent_id,
        now_mono=5.1,
    )
    if not orchestrator.ready_for_binding(first_binding.binding_id).runnable:
        raise RuntimeError("first shared owner did not become GPU ready")
    if not orchestrator.ready_for_binding(second_binding.binding_id).runnable:
        raise RuntimeError("second shared owner did not become GPU ready")

    first_release = orchestrator.release_binding(
        first_binding.binding_id,
        now_mono=6.0,
    )
    if not orchestrator.ready_for_binding(second_binding.binding_id).runnable:
        raise RuntimeError("releasing one owner invalidated the surviving owner")
    record = orchestrator.residency_table.get(cache_block_key)
    if record.gpu_replica is None:
        raise RuntimeError("restored GPU replica is absent")
    restored_payload = orchestrator.residency_table.read_gpu_payload(record.gpu_replica)

    torch.cuda.synchronize()
    restore_started = time.perf_counter()
    restored_cache = restore_dynamic_cache(
        restored_payload,
        specs,
        device=device,
        config=model.config,
    )
    torch.cuda.synchronize()
    tensor_h2d_seconds = time.perf_counter() - restore_started
    restored_tokens, restored_logits = _greedy_continue(
        model,
        restored_cache,
        first_token,
        prefix_length=prefix_length,
        continuation_tokens=continuation_tokens,
    )

    logits_exact = len(baseline_logits) == len(restored_logits)
    max_abs_logit_error = 0.0
    for baseline_step, restored_step in zip(
        baseline_logits,
        restored_logits,
        strict=True,
    ):
        max_abs_logit_error = max(
            max_abs_logit_error,
            float((baseline_step - restored_step).abs().max().item()),
        )
        logits_exact = logits_exact and torch.equal(baseline_step, restored_step)
    tokens_exact = baseline_tokens == restored_tokens
    payload_exact = _sha256_bytes(restored_payload) == payload_sha256

    second_release = orchestrator.release_binding(
        second_binding.binding_id,
        now_mono=7.0,
    )
    reclaimed = orchestrator.final_reclaim(cache_block_key, now_mono=7.1)
    duplicate_reclaim = orchestrator.final_reclaim(cache_block_key, now_mono=7.2)
    audit = orchestrator.audit()
    passed = bool(
        tokens_exact
        and logits_exact
        and max_abs_logit_error == 0.0
        and payload_exact
        and offload_ack.status == ActionAckStatus.ACCEPTED
        and restore_ack.status == ActionAckStatus.ACCEPTED
        and drop_ack.status == ActionAckStatus.ACCEPTED
        and audit.passed
        and audit.active_bindings == 0
        and audit.active_leases == 0
        and audit.execution_mappings == 0
        and reclaimed
        and not duplicate_reclaim
    )

    gpu_properties = torch.cuda.get_device_properties(0)
    result = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "passed" if passed else "failed",
        "passed": passed,
        "protocol_sha256": protocol["protocol_sha256"],
        "bridge_scope": "transformers_dynamic_cache_tensor_bytes",
        "vllm_live_connector_claim_eligible": False,
        "configuration": config,
        "hardware": {
            "gpu_name": gpu_properties.name,
            "gpu_total_memory_bytes": gpu_properties.total_memory,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "python_version": platform.python_version(),
        },
        "model": {
            "layers": int(model.config.num_hidden_layers),
            "kv_heads": int(model.config.num_key_value_heads),
            "head_dim": int(model.config.head_dim),
            "prefix_tokens": prefix_length,
            "continuation_tokens": continuation_tokens,
        },
        "kv_payload": {
            "bytes": len(payload),
            "sha256_before": payload_sha256,
            "sha256_after": _sha256_bytes(restored_payload),
            "tensor_specs": [spec.to_json() for spec in specs],
            "tensor_d2h_seconds": tensor_d2h_seconds,
            "tensor_h2d_seconds": tensor_h2d_seconds,
        },
        "output_equivalence": {
            "baseline_token_ids": baseline_tokens,
            "restored_token_ids": restored_tokens,
            "token_ids_exact": tokens_exact,
            "baseline_text": tokenizer.decode(baseline_tokens),
            "restored_text": tokenizer.decode(restored_tokens),
            "logit_steps_compared": len(baseline_logits),
            "logits_exact": logits_exact,
            "max_abs_logit_error": max_abs_logit_error,
        },
        "orchestrator": {
            "lease_blocked_action_count": len(lease_blocked_actions),
            "offload_action_count": len(offload_actions),
            "restore_action_count": len(restore_actions),
            "restore_execution_ref_count": len(restore_actions[0].execution_block_refs),
            "offload_completion": offload_completion.status.value,
            "restore_completion": restore_completion.status.value,
            "first_release": {
                "already_closed": first_release.already_closed,
                "remaining_active_bindings": first_release.remaining_active_bindings,
            },
            "second_release": {
                "already_closed": second_release.already_closed,
                "remaining_active_bindings": second_release.remaining_active_bindings,
            },
            "reclaimed": reclaimed,
            "duplicate_reclaim": duplicate_reclaim,
            "audit": {
                "passed": audit.passed,
                "active_bindings": audit.active_bindings,
                "active_leases": audit.active_leases,
                "execution_mappings": audit.execution_mappings,
                "orphan_lease_ids": list(audit.orphan_lease_ids),
                "orphan_execution_refs": [
                    repr(ref) for ref in audit.orphan_execution_refs
                ],
                "missing_execution_refs": [
                    repr(ref) for ref in audit.missing_execution_refs
                ],
                "stale_allocation_refs": [
                    repr(ref) for ref in audit.stale_allocation_refs
                ],
                "freed_blocks_with_live_owners": [
                    block.block_hash for block in audit.freed_blocks_with_live_owners
                ],
            },
        },
        "timing": {"model_load_seconds": model_load_seconds},
    }
    del restored_cache, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_protocol(args: argparse.Namespace) -> int:
    protocol_path = Path(args.protocol).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite result directory: {output_dir}")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _validate_protocol(protocol)
    output_dir.mkdir(parents=True)
    (output_dir / "protocol.json").write_bytes(protocol_path.read_bytes())
    result = _run_gpu(protocol)
    _write_json(output_dir / "result.json", result)
    manifest = {
        "schema_version": "m2_live_orchestrator_manifest_v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": result["status"],
        "passed": result["passed"],
        "protocol_sha256": _sha256_file(output_dir / "protocol.json"),
        "result_sha256": _sha256_file(output_dir / "result.json"),
        "policy_benefit_claim_eligible": False,
        "vllm_live_connector_claim_eligible": False,
    }
    _write_json(output_dir / "MANIFEST.json", manifest)
    files = sorted(path for path in output_dir.iterdir() if path.is_file())
    checksum_lines = [f"{_sha256_file(path)}  {path.name}\n" for path in files]
    (output_dir / "SHA256SUMS").write_text("".join(checksum_lines), encoding="utf-8")
    for path in output_dir.iterdir():
        if path.is_file():
            path.chmod(0o444)
    output_dir.chmod(0o555)
    print(json.dumps({"output_dir": str(output_dir), "passed": result["passed"]}))
    return 0 if result["passed"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument(
        "--output", default=str(DEFAULT_OUTPUT_ROOT / "m2_protocol.json")
    )
    prepare.add_argument("--model", default=DEFAULT_MODEL)
    prepare.add_argument("--prompt", default=DEFAULT_PROMPT)
    prepare.add_argument("--continuation-tokens", type=int, default=4)
    prepare.add_argument("--seed", type=int, default=20260724)
    prepare.set_defaults(func=prepare_protocol)
    run = subparsers.add_parser("run")
    run.add_argument("--protocol", required=True)
    run.add_argument(
        "--output-dir", default=str(DEFAULT_OUTPUT_ROOT / "m2_live_orchestrator")
    )
    run.set_defaults(func=run_protocol)
    return parser


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
