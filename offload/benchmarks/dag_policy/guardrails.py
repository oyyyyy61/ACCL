"""Output-equivalence and final-accuracy guardrails."""

from __future__ import annotations

import hashlib
from typing import Any


def output_digest_by_node(outputs_by_node: dict[str, str]) -> dict[str, str]:
    return {
        node_id: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for node_id, text in sorted(outputs_by_node.items())
    }


def build_output_consistency_guardrail(
    phases: list[dict[str, Any]],
    *,
    baseline_phase: str = "baseline_vllm",
    final_node_id: str = "reviewer",
) -> dict[str, Any]:
    phase_by_name = {phase.get("name"): phase for phase in phases}
    baseline = phase_by_name.get(baseline_phase)
    failures: list[str] = []
    if baseline is None:
        return {
            "baseline_phase": baseline_phase,
            "valid_output_consistency": False,
            "failures": ["baseline_phase_missing"],
            "phase_results": {},
        }

    baseline_digest = dict(baseline.get("output_digest_by_node") or {})
    if not baseline_digest:
        failures.append("baseline_output_digest_missing")

    phase_results: dict[str, dict[str, Any]] = {}
    final_phase_results: dict[str, dict[str, Any]] = {}
    final_failures: list[str] = []
    baseline_has_final = final_node_id in baseline_digest
    for phase in phases:
        name = str(phase.get("name"))
        if name == baseline_phase:
            continue
        digest = dict(phase.get("output_digest_by_node") or {})
        missing_nodes = sorted(set(baseline_digest) - set(digest))
        extra_nodes = sorted(set(digest) - set(baseline_digest))
        mismatched_nodes = sorted(
            node_id
            for node_id in set(baseline_digest) & set(digest)
            if baseline_digest[node_id] != digest[node_id]
        )
        passed = not missing_nodes and not extra_nodes and not mismatched_nodes
        if not passed:
            failures.append(f"{name}:output_digest_mismatch")
        phase_results[name] = {
            "passed": passed,
            "missing_nodes": missing_nodes,
            "extra_nodes": extra_nodes,
            "mismatched_nodes": mismatched_nodes,
            "matched_nodes": len(set(baseline_digest) & set(digest))
            - len(mismatched_nodes),
        }
        if baseline_has_final:
            final_missing = final_node_id not in digest
            final_mismatched = not final_missing and baseline_digest.get(
                final_node_id
            ) != digest.get(final_node_id)
            final_passed = not final_missing and not final_mismatched
            if not final_passed:
                final_failures.append(f"{name}:final_output_digest_mismatch")
            final_phase_results[name] = {
                "passed": final_passed,
                "final_node_id": final_node_id,
                "missing_final_node": final_missing,
                "mismatched_final_node": final_mismatched,
            }
        else:
            final_phase_results[name] = {
                "passed": passed,
                "final_node_id": final_node_id,
                "fallback": "baseline_final_node_missing",
                "missing_final_node": False,
                "mismatched_final_node": bool(mismatched_nodes),
            }
            if not passed:
                final_failures.append(f"{name}:final_output_digest_mismatch")

    return {
        "baseline_phase": baseline_phase,
        "valid_output_consistency": not failures,
        "valid_final_output_consistency": not final_failures,
        "final_node_id": final_node_id,
        "failures": failures,
        "final_output_failures": final_failures,
        "phase_results": phase_results,
        "final_phase_results": final_phase_results,
    }


def build_final_accuracy_guardrail(case: dict[str, Any]) -> dict[str, Any]:
    dag_audit = case.get("dag_input_fidelity_audit") or {}
    output_audit = case.get("output_consistency_guardrail") or {}
    baseline_phase = output_audit.get("baseline_phase", "baseline_vllm")
    failures: list[str] = []

    dag_valid = bool(dag_audit.get("valid_dag_input_fidelity"))
    output_valid = bool(output_audit.get("valid_output_consistency"))
    final_output_valid = bool(
        output_audit.get("valid_final_output_consistency", output_valid)
    )
    if not dag_valid:
        failures.append("dag_input_fidelity_failed")
    if not final_output_valid:
        failures.append("final_output_consistency_failed")
    original_vs_dag = case.get("original_vs_dag_output_guardrail") or {}
    adapter_output_valid = original_vs_dag.get("valid_original_dag_output_equivalence")
    if original_vs_dag and not adapter_output_valid:
        failures.append("original_dag_output_mismatch")

    phase_accuracy: dict[str, dict[str, Any]] = {}
    final_phase_results = output_audit.get("final_phase_results") or {}
    for phase_name, result in (output_audit.get("phase_results") or {}).items():
        final_result = final_phase_results.get(phase_name) or result
        passed = bool(final_result.get("passed"))
        phase_accuracy[phase_name] = {
            "equal_to_vanilla": passed,
            "acc_delta_vs_vanilla": 0.0 if passed else None,
            "matched_nodes": result.get("matched_nodes", 0),
            "missing_nodes": result.get("missing_nodes", []),
            "extra_nodes": result.get("extra_nodes", []),
            "mismatched_nodes": result.get("mismatched_nodes", []),
            "final_node_id": final_result.get(
                "final_node_id",
                output_audit.get("final_node_id"),
            ),
            "final_output_equal_to_vanilla": passed,
            "intermediate_output_equal_to_vanilla": bool(result.get("passed")),
        }

    valid = not failures
    return {
        "accuracy_reference": "vanilla_vllm_output_equivalence",
        "baseline_phase": baseline_phase,
        "absolute_accuracy_scored": False,
        "absolute_accuracy_reason": (
            "Agentrix local benchmark data has no unified gold-label evaluator "
            "for this DAG prompt path."
        ),
        "valid_final_accuracy_guardrail": valid,
        "relative_acc_preserved": valid,
        "acc_delta_vs_vanilla": 0.0 if valid else None,
        "dag_input_fidelity_valid": dag_valid,
        "output_consistency_valid": output_valid,
        "final_output_consistency_valid": final_output_valid,
        "adapter_output_equivalence_valid": adapter_output_valid,
        "adapter_output_equivalence_reference": original_vs_dag.get("comparison"),
        "phase_accuracy": phase_accuracy,
        "failures": failures,
    }
