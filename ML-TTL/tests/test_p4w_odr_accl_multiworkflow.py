from ml_ttl import p4w_odr_accl_multiworkflow as p4w


def _row(workflow_id, start, finish):
    return {
        "workflow_id": workflow_id,
        "submit_mono": start,
        "finish_mono": finish,
    }


def test_max_active_workflows_requires_temporal_overlap():
    assert p4w._max_active_workflows(
        [_row("one", 0.0, 2.0), _row("two", 1.0, 3.0)]
    ) == 2
    assert p4w._max_active_workflows(
        [_row("one", 0.0, 1.0), _row("two", 1.0, 2.0)]
    ) == 1


def test_retention_clear_checks_all_runtime_pointer_classes():
    clear = {
        "continuum_hard_retention_snapshot": {
            "active_retention_pointers": 0,
            "active_recovery_pointers": 0,
            "active_leases": 0,
            "terminal_event_reservations": 0,
            "active_soft_protections": 0,
        }
    }
    assert p4w._retention_is_clear(clear)
    clear["continuum_hard_retention_snapshot"]["active_leases"] = 1
    assert not p4w._retention_is_clear(clear)


def test_pressure_gate_requires_blocked_admission_flip():
    workflow_ids = ["one", "two"]
    workflows = [
        {"workflow_id": workflow_id, "final_report": "done"}
        for workflow_id in workflow_ids
    ]
    requests = []
    node_mix = {
        "write_research_brief": 1,
        "supervisor": 3,
        "researcher": 9,
        "compress_research": 3,
        "final_report_generation": 1,
    }
    for workflow_index, workflow_id in enumerate(workflow_ids):
        sequence = 0
        for node, count in node_mix.items():
            for _ in range(count):
                sequence += 1
                terminal = node in {"supervisor", "researcher"} and (
                    (node == "supervisor" and sequence == 4)
                    or (node == "researcher" and sequence in {7, 10, 13})
                )
                requests.append(
                    {
                        "workflow_id": workflow_id,
                        "node": node,
                        "request_id": f"r-{workflow_index}-{sequence}",
                        "trace_id": f"t-{workflow_index}-{sequence}",
                        "submit_mono": float(sequence + workflow_index),
                        "finish_mono": float(sequence + workflow_index + 4),
                        "prompt_tokens_local": 1,
                        "input_tokens": 1,
                        "state_result": (
                            {"status": "released"} if terminal else None
                        ),
                    }
                )
    snapshot = {
        "continuum_hard_scientific_status": {"valid": True},
        "continuum_hard_retention_snapshot": {},
        "continuum_hard_lease_events": [
            {"run_id": p4w.RUN_ID, "phase": p4w.PHASE}
        ],
        "continuum_hard_admission_observations": [
            {
                "actual_outcome": "kv_blocked",
                "probe": {
                    "request_id": "candidate",
                    "counterfactual": {"kv_admission_flip": True},
                },
            }
        ],
    }
    telemetry = {
        "max_active_leases_from_events": 5,
        "revocations_applied": 0,
        "subset_enumeration_incomplete": 0,
    }
    post_reset = {
        "used_blocks": 0,
        "continuum_hard_retention_snapshot": {},
    }

    decision = p4w.evaluate(
        workflows,
        requests,
        telemetry,
        [],
        snapshot,
        {"reset": True},
        post_reset,
    )

    assert decision["status"] == "GO_P4W_ACTION_QUALIFICATION"
    assert decision["pressure_request_ids"] == ["candidate"]
