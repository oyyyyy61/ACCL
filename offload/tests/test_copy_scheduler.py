from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.runtime.copy_scheduler import CopyScheduler
from offload.core.identity import CacheBlockKey


def key(name):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def intent(intent_id, action, priority, cache_key):
    return ActionIntent(intent_id, intent_id, 1, action, cache_key, 1, 1, 1, priority, None, "test", 1.0, 31.0)


def test_required_h2d_dispatches_before_background_d2h_even_when_enqueued_later():
    scheduler = CopyScheduler()
    background = intent("d2h", ActionType.OFFLOAD_D2H, ActionPriority.L2_D2H, key("bg"))
    required = intent("h2d", ActionType.RESTORE_H2D, ActionPriority.REQUIRED_NOW_H2D, key("need"))

    scheduler.enqueue(background)
    scheduler.enqueue(required)
    dispatched = scheduler.dispatch_next()

    assert dispatched.intent == required


def test_same_cache_block_has_single_inflight_mutation_until_completion():
    scheduler = CopyScheduler()
    block = key("shared")
    first = intent("h2d", ActionType.RESTORE_H2D, ActionPriority.REQUIRED_NOW_H2D, block)
    second = intent("d2h", ActionType.OFFLOAD_D2H, ActionPriority.L2_D2H, block)

    scheduler.enqueue(first)
    scheduler.enqueue(second)

    assert scheduler.dispatch_next().intent == first
    blocked = scheduler.dispatch_next()
    assert blocked.intent is None
    assert blocked.deferred_count == 1

    scheduler.complete("h2d")
    assert scheduler.dispatch_next().intent == second
