import unittest

from ml_ttl import e1t_online_load_canary as e1t
from ml_ttl import p4e_event_time_selective_canary as p4e
from ml_ttl.p4f_order_robustness_canary import (
    EXPECTED_SESSIONS,
    EXPECTED_WORKFLOW_RUNS,
    ORDER_DESIGN,
    evaluate,
    factorial_arm_order,
    factorial_workflow_order,
    p4e_factorial_runtime,
)


def _comparison(jct=10.0, throughput=5.0):
    return {
        "mean_jct_improvement_pct": jct,
        "throughput_change_pct": throughput,
    }


def _summary():
    order_cells = []
    for row in ORDER_DESIGN:
        order_cells.append(
            {
                **row,
                "comparisons": {"selective_vs_grace": _comparison()},
                "selective_action": {"events": 2},
            }
        )
    return {
        "mechanism": {
            "comparisons": {
                "selective_vs_grace": _comparison(12.0, 6.0),
                "selective_vs_short": _comparison(8.0, 4.0),
            }
        },
        "parent_mechanism_decision": {"integrity_passed": True},
        "order_cells": order_cells,
        "order_integrity": {"factorial": True},
    }


class P4fOrderRobustnessCanaryTests(unittest.TestCase):
    def test_factorial_orders_cross_both_factors(self):
        self.assertEqual(factorial_arm_order(0, 0), p4e.ARMS)
        self.assertEqual(factorial_arm_order(0, 1), tuple(reversed(p4e.ARMS)))
        self.assertEqual(factorial_arm_order(0, 2), p4e.ARMS)
        self.assertEqual(factorial_arm_order(0, 3), tuple(reversed(p4e.ARMS)))
        workflows = [{"workflow_id": str(index)} for index in range(6)]
        self.assertEqual(factorial_workflow_order(workflows, 0, 0), workflows)
        self.assertEqual(
            factorial_workflow_order(workflows, 0, 2),
            workflows[3:] + workflows[:3],
        )

    def test_runtime_override_restores_parent_module(self):
        saved = (
            p4e.RUN_ID,
            p4e.REPEATS,
            p4e.EXPECTED_SESSIONS,
            p4e.EXPECTED_WORKFLOW_RUNS,
            p4e._arm_order,
            e1t.workflow_order,
        )
        with p4e_factorial_runtime():
            self.assertEqual(p4e.REPEATS, 4)
            self.assertEqual(p4e.EXPECTED_SESSIONS, EXPECTED_SESSIONS)
            self.assertEqual(p4e.EXPECTED_WORKFLOW_RUNS, EXPECTED_WORKFLOW_RUNS)
            self.assertIs(e1t.workflow_order, factorial_workflow_order)
        self.assertEqual(
            (
                p4e.RUN_ID,
                p4e.REPEATS,
                p4e.EXPECTED_SESSIONS,
                p4e.EXPECTED_WORKFLOW_RUNS,
                p4e._arm_order,
                e1t.workflow_order,
            ),
            saved,
        )

    def test_gate_advances_when_all_order_cells_are_positive(self):
        decision = evaluate(_summary())
        self.assertEqual(decision["status"], "GO_ORDER_ROBUST")
        self.assertEqual(decision["next_gate"], "FRESH_WORKFLOW_PROSPECTIVE")

    def test_gate_holds_runtime_integrity_failure(self):
        summary = _summary()
        summary["order_integrity"]["factorial"] = False
        self.assertEqual(evaluate(summary)["status"], "HOLD_ORDER_RUNTIME_INTEGRITY")

    def test_gate_keeps_three_of_four_positive_as_sensitivity(self):
        summary = _summary()
        summary["order_cells"][0]["comparisons"]["selective_vs_grace"] = _comparison(
            -1.0, -1.0
        )
        self.assertEqual(evaluate(summary)["status"], "CONTINUE_ORDER_SENSITIVITY")


if __name__ == "__main__":
    unittest.main()
