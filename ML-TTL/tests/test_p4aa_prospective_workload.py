from collections import defaultdict

import pytest
from ml_ttl import p4aa_prospective_workload as p4aa
from ml_ttl import p4z_odr_topk_online_value as p4z


@pytest.fixture
def prospective_profile(monkeypatch):
    mutated_names = (
        "ARRIVAL_TRACE_PATH",
        "BASELINE_ARRIVAL_TRACE_SHA256",
        "BASELINE_BASELINE_ARM_KEYS",
        "BASELINE_BOOTSTRAP_SEED",
        "BASELINE_CANDIDATE_ARM_KEY",
        "BASELINE_COMPUTED_TOKEN_SUCCESS_DIRECTION",
        "BASELINE_MATRIX_CLAIM_BOUNDARY",
        "BASELINE_MATRIX_ID",
        "BASELINE_MATRIX_MODE_NAMES",
        "BASELINE_MATRIX_ORDERS",
        "BASELINE_MATRIX_SCHEMA",
        "BASELINE_PLANNED_REPEAT_COUNT",
        "BASELINE_SLO_REQUIRES_ARRIVAL_TRACE_MATCH",
        "DEVELOPMENT_ONLY_MODE_NAMES",
        "TASK_SPECS",
        "WORKLOAD_CONFIG_SOURCE_PATH",
        "WORKLOAD_PROFILE",
    )
    for name in mutated_names:
        monkeypatch.setattr(p4z, name, getattr(p4z, name))
    original_modes = dict(p4z.EXPERIMENT_MODES)
    monkeypatch.setattr(p4z, "_baseline_source_hashes", lambda: {"runner": "sha"})

    p4z.configure_workload_profile(p4aa.PROFILE_ID)
    try:
        yield
    finally:
        p4z.EXPERIMENT_MODES.clear()
        p4z.EXPERIMENT_MODES.update(original_modes)


def test_prospective_profile_has_three_workflows_in_two_open_loop_waves(
    prospective_profile,
):
    trace = p4z.load_arrival_trace()

    assert p4z.WORKLOAD_PROFILE == "p4aa-three-workflow-prospective-v1"
    assert p4z.TASK_SPECS == p4aa.TASK_SPECS
    assert len(p4z.TASK_SPECS) == 3
    assert all(len(task["candidate_phrases"]) == 3 for task in p4z.TASK_SPECS)
    assert trace["dispatch_mode"] == "open_loop"
    assert [row["task_id"] for row in trace["arrivals"]] == [
        task["task_id"] for task in p4z.TASK_SPECS
    ]
    assert [row["offset_ms"] for row in trace["arrivals"]] == [
        0.0,
        25_000.0,
        25_000.0,
    ]


def test_prospective_manifest_freezes_latin_square_and_adaptive_candidate(
    prospective_profile,
):
    trace = p4z.load_arrival_trace()
    manifest = p4z.baseline_matrix_manifest()
    modes = {p4aa.CANDIDATE_MODE, *p4aa.BASELINE_MODES}
    cells_by_repeat = defaultdict(list)
    modes_by_position = defaultdict(set)
    for cell in manifest["cells"]:
        cells_by_repeat[cell["repeat_block_id"]].append(cell)
        modes_by_position[cell["arm_position"]].add(cell["mode"])

    assert manifest["schema_version"] == p4aa.MATRIX_SCHEMA
    assert manifest["matrix_id"] == p4aa.MATRIX_ID
    assert manifest["workload_profile"] == p4aa.PROFILE_ID
    assert manifest["workflow_count_per_cell"] == 3
    assert manifest["planned_repeat_count"] == 3
    assert len(manifest["cells"]) == 9
    assert set(cells_by_repeat) == {"P1", "P2", "P3"}
    assert all(
        {cell["mode"] for cell in cells} == modes for cells in cells_by_repeat.values()
    )
    assert set(modes_by_position) == {1, 2, 3}
    assert all(position_modes == modes for position_modes in modes_by_position.values())

    assert manifest["candidate_arm_key"] == "accl_v5_adaptive_headroom_c768"
    assert manifest["baseline_arm_keys"] == [
        "fixed_observe_c768",
        "continuum_v6_c768",
    ]
    assert manifest["selector_score_frozen"] is True
    assert manifest["adaptive_headroom_budget"] == {
        "max_extra_leases_per_action": 1,
        "max_extra_reclaimable_blocks_per_action": 128,
        "arrived_extra_leases_allowed": False,
        "confirmed_pending_extra_leases_allowed": True,
    }
    assert manifest["computed_token_success_direction"] is None
    assert manifest["arrival_trace_sha256"] == trace["sha256"]

    order = p4aa.ORDERS["P1"]
    candidate_config = p4z._experiment_config(
        "http://127.0.0.1:8100",
        p4z.EXPERIMENT_MODES[p4aa.CANDIDATE_MODE],
        trace,
        repeat_block_id="P1",
        matrix_id=p4aa.MATRIX_ID,
        arm_position=1,
        order_id=">".join(order),
    )
    assert candidate_config["policy"] == "selective_episode_v5_adaptive_headroom"
    assert candidate_config["adaptive_headroom_max_extra_leases"] == 1
    assert candidate_config["adaptive_headroom_max_extra_blocks"] == 128
    assert len(candidate_config["tasks"]) == 3
    config_arrivals = candidate_config["arrival_trace"]["arrivals"]
    assert [row["offset_ms"] for row in config_arrivals] == [
        0.0,
        25_000.0,
        25_000.0,
    ]
