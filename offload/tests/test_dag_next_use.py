from offload.core.dag_next_use import DAGNextUseAnalyzer, DAGNode, apply_predictions_to_segments
from offload.core.identity import CacheBlockKey
from offload.core.segment_binding import ReuseScope, RetentionClass, SegmentMeta, SourceType, TaskTier


def key(name):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def segment(cache_key):
    return SegmentMeta(
        segment_id="seg",
        semantic_segment_id="semantic",
        program_id="program",
        workflow_id="workflow",
        workflow_epoch=1,
        request_id="req",
        node_id="n0",
        source_type=SourceType.SYSTEM_PROMPT,
        reuse_scope=ReuseScope.WORKFLOW_LOCAL,
        token_range=(0, 16),
        task_tier=TaskTier.L1,
        tier_reason="test",
        retention_class=RetentionClass.CURRENT_WORKFLOW,
    )


def test_dag_next_use_lower_bound_uses_earliest_reachable_required_node():
    shared = key("shared")
    nodes = [
        DAGNode("n0", 0.0, next_node_ids=("n1", "n2")),
        DAGNode("n1", 10.0, required_cache_block_keys=(shared,), branch_probability=0.25),
        DAGNode("n2", 4.0, required_cache_block_keys=(shared,), branch_probability=0.75),
    ]
    analyzer = DAGNextUseAnalyzer(nodes)

    prediction = analyzer.predict(shared, current_node_id="n0", now_mono=1.0)

    assert prediction.lower_bound_mono == 4.0
    assert prediction.estimate_mono == 5.5
    assert prediction.confidence == 1.0
    assert not prediction.has_unknown_next_use


def test_missing_future_use_with_unknown_flag_is_preserved():
    item = key("k")
    analyzer = DAGNextUseAnalyzer([DAGNode("n0", 0.0, next_node_ids=("end",)), DAGNode("end", 5.0)])

    prediction = analyzer.predict(item, current_node_id="n0", now_mono=1.0, unknown_next_use=True)

    assert prediction.lower_bound_mono is None
    assert prediction.estimate_mono is None
    assert prediction.has_unknown_next_use
    assert prediction.confidence == 0.0


def test_apply_predictions_updates_segment_policy_inputs():
    item = key("k")
    meta = segment(item)
    analyzer = DAGNextUseAnalyzer([DAGNode("n0", 0.0, next_node_ids=("n1",)), DAGNode("n1", 8.0, required_cache_block_keys=(item,))])
    prediction = analyzer.predict(item, current_node_id="n0", now_mono=1.0)

    apply_predictions_to_segments({item: prediction}, {item: meta})

    assert meta.next_use_lower_bound == 8.0
    assert meta.next_use_estimate == 8.0
    assert meta.next_use_confidence == 1.0
    assert meta.policy_input_version == 1
