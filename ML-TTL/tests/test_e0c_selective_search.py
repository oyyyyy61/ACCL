import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ml_ttl.e0c_selective_search import (
    SearchEvent,
    _candidate_ttls,
    _selection_candidate,
    _select_ttl,
    analyze_events,
    apply_feature_availability,
    ensure_corpus,
    load_config,
    permute_scope_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "experiments" / "e0c" / "configs"


def _event(block: int, profile: str, duration: float, split: str) -> SearchEvent:
    index = ("small", "medium", "large").index(profile)
    departure = 1_000_000_000 + block * 1_000_000 + index * 10_000
    finish = departure + int(duration * 900_000)
    arrival = departure + int(duration * 1_000_000)
    return SearchEvent(
        event_id=f"block_{block:03d}:{profile}",
        block_id=f"block_{block:03d}",
        block_index=block,
        order_in_block=index,
        split=split,
        tool_name="search",
        true_scope=profile,
        observed_scope=profile,
        scope_files={"small": 1, "medium": 8, "large": 32}[profile],
        continuation_gap_ms=duration,
        tool_wall_ms=duration * 0.9,
        client_overhead_ms=duration * 0.1,
        departure_ns=departure,
        tool_finish_ns=finish,
        next_arrival_ns=arrival,
        match_count={"small": 1, "medium": 8, "large": 32}[profile] * 128,
        output_sha256=f"hash-{block}-{profile}",
    )


def _synthetic_events() -> tuple[SearchEvent, ...]:
    rows = []
    for block in range(12):
        split = "train" if block < 7 else "validation" if block < 9 else "test"
        jitter = (block % 3) * 0.05
        for profile, duration in (("small", 1.0), ("medium", 5.0), ("large", 20.0)):
            rows.append(_event(block, profile, duration + jitter, split))
    return tuple(rows)


class E0cConfigAndCorpusTests(unittest.TestCase):
    def test_frozen_configs_validate(self):
        for name in ("smoke.json", "main.json", "main_v2.json"):
            with self.subTest(name=name):
                config = load_config(CONFIG_DIR / name)
                self.assertEqual(config["schema_version"], "ml_ttl_e0c_config_v1")

    def test_corpus_generation_is_reverified(self):
        config = load_config(CONFIG_DIR / "smoke.json")
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(json.dumps(config))
            config["corpus"]["root"] = str(Path(directory) / "corpus")
            config["corpus"]["profiles"] = {"small": 1, "medium": 2, "large": 3}
            config["corpus"]["lines_per_file"] = 2
            first_root, first_manifest = ensure_corpus(config)
            second_root, second_manifest = ensure_corpus(config)

            self.assertEqual(first_root, second_root)
            self.assertEqual(first_manifest, second_manifest)
            self.assertEqual(first_manifest["file_count"], 6)


class E0cFeatureAndPolicyTests(unittest.TestCase):
    def test_availability_masks_are_nested_and_have_exact_endpoints(self):
        events = _synthetic_events()
        full = apply_feature_availability(events, 1.0, 17)
        half = apply_feature_availability(events, 0.5, 17)
        zero = apply_feature_availability(events, 0.0, 17)
        full_ids = {event.event_id for event in full if event.observed_scope != "unknown"}
        half_ids = {event.event_id for event in half if event.observed_scope != "unknown"}
        zero_ids = {event.event_id for event in zero if event.observed_scope != "unknown"}

        self.assertEqual(full_ids, {event.event_id for event in events})
        self.assertTrue(half_ids.issubset(full_ids))
        self.assertEqual(zero_ids, set())

    def test_block_permutation_preserves_missingness_labels_and_durations(self):
        available = apply_feature_availability(_synthetic_events(), 0.75, 29)
        permuted = permute_scope_labels(available, 31)

        for before, after in zip(available, permuted, strict=True):
            self.assertEqual(before.event_id, after.event_id)
            self.assertEqual(before.continuation_gap_ms, after.continuation_gap_ms)
            self.assertEqual(
                before.observed_scope == "unknown",
                after.observed_scope == "unknown",
            )
        self.assertEqual(
            sorted(event.observed_scope for event in available),
            sorted(event.observed_scope for event in permuted),
        )

    def test_ttl_selection_changes_when_scope_distributions_separate(self):
        candidates = _candidate_ttls((1.0, 1.1, 5.0, 5.1, 20.0, 20.1), (0.5, 1.0))
        pooled = _select_ttl((1.0, 5.0, 20.0), candidates, 10.0, 1.0)
        medium = _select_ttl((5.0, 5.1), candidates, 10.0, 1.0)

        self.assertNotEqual(pooled, medium)

    def test_zero_availability_forces_exact_fallback(self):
        config = load_config(CONFIG_DIR / "smoke.json")
        result = analyze_events(_synthetic_events(), config)
        zero_rows = [
            item for item in result["scenarios"] if item["keep_probability"] == 0.0
        ]

        self.assertTrue(zero_rows)
        for row in zero_rows:
            self.assertEqual(row["selected_scopes"], [])
            self.assertEqual(row["selective_gain_ms"], 0.0)
            self.assertTrue(row["unknown_exact_fallback"])

    def test_policy_statistic_uses_coverage_weighted_validation_gain(self):
        config = load_config(CONFIG_DIR / "smoke.json")
        config = json.loads(json.dumps(config))
        config["gate"]["selection_statistic"] = "coverage_weighted_policy_gain"
        events = _synthetic_events()
        candidates = _candidate_ttls(
            tuple(
                event.continuation_gap_ms
                for event in events
                if event.split == "train"
            ),
            (0.5, 1.0),
        )
        conditional = {"small": 1.1, "medium": 5.1, "large": 0.0}
        score, scopes = _selection_candidate(
            events,
            ("small", "medium", "large"),
            0.0,
            conditional,
            {"small": 1.0, "medium": 1.0, "large": 0.0},
            benefit_ms=10.0,
            pressure=1.0,
            config=config,
        )

        self.assertGreater(score, 0.0)
        self.assertEqual(scopes, ("small", "medium"))


if __name__ == "__main__":
    unittest.main()
