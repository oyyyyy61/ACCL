from offload.core.action_intent import ActionIntent, ActionPriority, ActionType
from offload.runtime.copy_scheduler import CopyScheduler
from offload.core.identity import CacheBlockKey


def key(name):
    return CacheBlockKey(name, None, "model", "tok", None, 16, "fp16")


def intent(intent_id, priority, cache_key):
    return ActionIntent(intent_id, intent_id, 1, ActionType.RESTORE_H2D, cache_key, 1, 1, 1, priority, 10.0, "test", 1.0, 31.0)


def test_required_h2d_dispatches_before_deadline_prefetch():
    scheduler = CopyScheduler()
    prefetch = intent("prefetch", ActionPriority.DEADLINE_PREFETCH_H2D, key("prefetch"))
    required = intent("required", ActionPriority.REQUIRED_NOW_H2D, key("required"))

    scheduler.enqueue(prefetch)
    scheduler.enqueue(required)

    assert scheduler.dispatch_next().intent == required


def test_deadline_prefetch_dispatches_before_ordinary_prefetch():
    scheduler = CopyScheduler()
    ordinary = intent("ordinary", ActionPriority.ORDINARY_PREFETCH_H2D, key("ordinary"))
    deadline = intent("deadline", ActionPriority.DEADLINE_PREFETCH_H2D, key("deadline"))

    scheduler.enqueue(ordinary)
    scheduler.enqueue(deadline)

    assert scheduler.dispatch_next().intent == deadline
