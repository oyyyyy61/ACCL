import unittest

from ml_ttl_probe import (
    ProbeConfig,
    ToolEvent,
    fit_survival_stump,
    run_probe,
    select_ecdf_ttl_ms,
)


class TTLMLValueProbeTest(unittest.TestCase):
    def test_ecdf_uses_paper_utility(self):
        history = (10.0, 10.0, 100.0)
        candidates = (0.0, 10.0, 100.0)

        ttl_ms = select_ecdf_ttl_ms(history, candidates, benefit_ms=30.0)

        self.assertEqual(ttl_ms, 10.0)

    def test_survival_stump_uses_predictive_task_feature(self):
        train = tuple(
            [ToolEvent(40.0, False), ToolEvent(50.0, False)] * 30
            + [ToolEvent(400.0, True), ToolEvent(500.0, True)] * 30
        )
        validation = tuple(
            [ToolEvent(40.0, False), ToolEvent(50.0, False)] * 10
            + [ToolEvent(400.0, True), ToolEvent(500.0, True)] * 10
        )
        candidates = (0.0, 40.0, 50.0, 400.0, 500.0)

        model = fit_survival_stump(
            train,
            validation,
            candidates,
            benefit_ms=200.0,
            min_validation_gain_ms=2.0,
        )

        self.assertTrue(model.use_split)
        self.assertGreater(model.ttl_ms(ToolEvent(1.0, False)), 0.0)
        self.assertEqual(model.ttl_ms(ToolEvent(1.0, True)), 0.0)

    def test_survival_stump_rejects_uninformative_feature(self):
        train = tuple(
            [
                ToolEvent(40.0, False),
                ToolEvent(40.0, True),
                ToolEvent(400.0, False),
                ToolEvent(400.0, True),
            ]
            * 30
        )
        validation = tuple(
            [
                ToolEvent(40.0, False),
                ToolEvent(40.0, True),
                ToolEvent(400.0, False),
                ToolEvent(400.0, True),
            ]
            * 10
        )
        candidates = (0.0, 40.0, 400.0)

        model = fit_survival_stump(
            train,
            validation,
            candidates,
            benefit_ms=200.0,
            min_validation_gain_ms=2.0,
        )

        self.assertFalse(model.use_split)
        self.assertEqual(model.ttl_ms(ToolEvent(1.0, False)), model.root_ttl_ms)
        self.assertEqual(model.ttl_ms(ToolEvent(1.0, True)), model.root_ttl_ms)

    def test_small_probe_is_reproducible(self):
        config = ProbeConfig(
            seeds=2,
            train_samples=100,
            validation_samples=50,
            test_samples=200,
            bootstrap_resamples=100,
        )

        first = run_probe(config)
        second = run_probe(config)

        self.assertEqual(first, second)
        self.assertTrue(first["paired_inputs_verified"])


if __name__ == "__main__":
    unittest.main()
