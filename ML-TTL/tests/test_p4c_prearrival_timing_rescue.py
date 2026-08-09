import unittest

from ml_ttl.p4c_prearrival_timing_rescue import (
    evaluate,
    fixed_prearrival_ttls,
    pair_arm_names,
)


def _summary(
    *, failed_20: int, failed_250: int, token_recovery_fraction: float,
) -> dict:
    failure_reduction = failed_20 - failed_250
    return {
        "integrity": {
            "session_count": True,
            "workflow_run_count": True,
        },
        "cells": {
            "20": {"failed_renewal_edges": failed_20},
            "250": {"failed_renewal_edges": failed_250},
        },
        "comparison_250_vs_20": {
            "failure_reduction_fraction": failure_reduction / max(1, failed_20),
            "reference_anomaly_recovery_fraction": token_recovery_fraction,
        },
    }


class P4cPrearrivalTimingRescueTests(unittest.TestCase):
    def test_fixed_prearrival_ttls_preserve_oracle_source_set(self):
        self.assertEqual(
            fixed_prearrival_ttls(
                [20.0, 0.0, 10.0], ["reuse", "reuse", "drop"], 250.0
            ),
            [250.0, 0.0, 0.0],
        )

    def test_pair_order_is_ab_ba_with_unique_arm_names(self):
        self.assertEqual(
            pair_arm_names(0),
            ("prearrival_20_pair0", "prearrival_250_pair0"),
        )
        self.assertEqual(
            pair_arm_names(1),
            ("prearrival_250_pair1", "prearrival_20_pair1"),
        )

    def test_gate_advances_after_renewal_and_token_rescue(self):
        decision = evaluate(_summary(
            failed_20=5,
            failed_250=1,
            token_recovery_fraction=0.8,
        ))
        self.assertEqual(decision["status"], "GO_TIMING_RESCUED")
        self.assertEqual(decision["next_gate"], "CPU_CONFORMANCE")

    def test_gate_holds_when_arrival_semantics_remain_broken(self):
        decision = evaluate(_summary(
            failed_20=5,
            failed_250=3,
            token_recovery_fraction=0.8,
        ))
        self.assertEqual(decision["status"], "HOLD_ARRIVAL_EDGE_SEMANTICS")


if __name__ == "__main__":
    unittest.main()
