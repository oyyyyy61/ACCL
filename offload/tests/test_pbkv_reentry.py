from fractions import Fraction
from itertools import product

import pytest

from offload.benchmarks.measurement.pbkv_reentry import (
    AccessBranch,
    BlockScenario,
    evaluate_scenario,
    repeated_reuse_ranking_counterexample,
)


def _simulate_branch(waiters_by_step, *, discount, block_bytes):
    resident = False
    logical_accesses = 0
    pbkv_misses = Fraction()
    physical_reloads = 0
    discounted_reloads = Fraction()
    first_access = None
    for step, waiter_count in enumerate(waiters_by_step):
        logical_accesses += waiter_count
        pbkv_misses += discount**step * waiter_count
        if waiter_count and not resident:
            resident = True
            first_access = step
            physical_reloads += 1
            discounted_reloads += discount**step
    return {
        "first_access": first_access,
        "logical_accesses": logical_accesses,
        "pbkv_misses": pbkv_misses,
        "physical_reloads": physical_reloads,
        "physical_reload_bytes": physical_reloads * block_bytes,
        "discounted_reloads": discounted_reloads,
        "discounted_reload_bytes": discounted_reloads * block_bytes,
    }


def test_coalesces_simultaneous_waiters_and_persists_after_first_reload():
    scenario = BlockScenario(
        block_id="shared",
        block_bytes=1024,
        branches=(
            AccessBranch("early", Fraction(1, 2), (3, 1, 0)),
            AccessBranch("late", Fraction(1, 2), (0, 0, 2)),
        ),
    )

    cost = evaluate_scenario(scenario, discount=Fraction(1, 2))

    assert cost.pbkv_discounted_miss_count == 2
    assert cost.expected_logical_access_count == 3
    assert cost.expected_physical_reload_count == 1
    assert cost.expected_physical_reload_bytes == 1024
    assert cost.expected_discounted_physical_reload_count == Fraction(5, 8)
    assert [branch.physical_reload_count for branch in cost.branches] == [1, 1]
    assert [branch.first_access_step for branch in cost.branches] == [0, 2]


def test_repeated_reuse_is_a_strict_pbkv_ranking_counterexample():
    counterexample = repeated_reuse_ranking_counterexample(block_bytes=4096)
    repeated = counterexample.pbkv_preferred
    single = counterexample.readmission_preferred

    assert repeated.pbkv_discounted_miss_count == Fraction(57, 40)
    assert single.pbkv_discounted_miss_count == 1
    assert repeated.pbkv_discounted_miss_count > single.pbkv_discounted_miss_count

    assert repeated.expected_physical_reload_count == Fraction(3, 4)
    assert single.expected_physical_reload_count == 1
    assert repeated.expected_physical_reload_bytes == 3072
    assert single.expected_physical_reload_bytes == 4096
    assert (
        repeated.expected_discounted_physical_reload_count
        < single.expected_discounted_physical_reload_count
    )


def test_exhaustive_small_states_match_an_independent_state_machine():
    discount = Fraction(2, 3)
    block_bytes = 1536
    sequences = list(product(range(3), repeat=3))

    for first_sequence in sequences:
        for second_sequence in sequences:
            scenario = BlockScenario(
                block_id="exhaustive",
                block_bytes=block_bytes,
                branches=(
                    AccessBranch("left", Fraction(1, 3), first_sequence),
                    AccessBranch("right", Fraction(2, 3), second_sequence),
                ),
            )
            result = evaluate_scenario(scenario, discount=discount)
            expected = [
                _simulate_branch(
                    sequence,
                    discount=discount,
                    block_bytes=block_bytes,
                )
                for sequence in (first_sequence, second_sequence)
            ]

            for branch_cost, reference in zip(result.branches, expected, strict=True):
                assert branch_cost.first_access_step == reference["first_access"]
                assert branch_cost.logical_access_count == reference["logical_accesses"]
                assert (
                    branch_cost.pbkv_discounted_miss_count == reference["pbkv_misses"]
                )
                assert (
                    branch_cost.physical_reload_count == reference["physical_reloads"]
                )
                assert (
                    branch_cost.physical_reload_bytes
                    == reference["physical_reload_bytes"]
                )
                assert (
                    branch_cost.discounted_physical_reload_count
                    == reference["discounted_reloads"]
                )
                assert (
                    branch_cost.discounted_physical_reload_bytes
                    == reference["discounted_reload_bytes"]
                )

            probabilities = (Fraction(1, 3), Fraction(2, 3))
            assert result.pbkv_discounted_miss_count == sum(
                (
                    probability * reference["pbkv_misses"]
                    for probability, reference in zip(
                        probabilities, expected, strict=True
                    )
                ),
                Fraction(),
            )
            assert result.expected_physical_reload_count == sum(
                (
                    probability * reference["physical_reloads"]
                    for probability, reference in zip(
                        probabilities, expected, strict=True
                    )
                ),
                Fraction(),
            )


@pytest.mark.parametrize(
    ("branches", "message"),
    [
        ((), "at least one branch"),
        (
            (
                AccessBranch("left", Fraction(1, 3), (1,)),
                AccessBranch("right", Fraction(1, 3), (0,)),
            ),
            "sum exactly to one",
        ),
        (
            (
                AccessBranch("duplicate", Fraction(1, 2), (1,)),
                AccessBranch("duplicate", Fraction(1, 2), (0,)),
            ),
            "names must be unique",
        ),
    ],
)
def test_scenario_validation_is_fail_closed(branches, message):
    with pytest.raises(ValueError, match=message):
        BlockScenario("block", 1024, branches)


def test_rejects_inexact_probability_and_invalid_waiter_count():
    with pytest.raises(TypeError, match="int or Fraction"):
        AccessBranch("float", 0.5, (1,))
    with pytest.raises(ValueError, match="non-negative integers"):
        AccessBranch("negative", Fraction(1), (1, -1))
    scenario = BlockScenario.deterministic("block", 1024, (1,))
    with pytest.raises(TypeError, match="int or Fraction"):
        evaluate_scenario(scenario, discount=0.9)
