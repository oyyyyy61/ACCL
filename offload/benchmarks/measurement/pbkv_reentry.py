"""Exact finite-horizon oracle for PBKV's eviction-only abstraction.

The representation is deliberately small.  A branch is one mutually exclusive
future world, and ``waiters_by_step[t]`` is the number of logical consumers that
request the same physical block at step ``t``.  Consumers in one step share an
in-flight transfer.  After the first host hit, the block remains GPU-resident
for the rest of the horizon.

PBKV's Appendix G score counts every logical access as a discounted miss after
eviction.  The re-admission model counts one physical reload at the first
non-empty step and zero reloads thereafter.  The oracle uses ``Fraction``
throughout so finite scenarios have exact, reproducible answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


def _as_fraction(value: Fraction | int, *, field: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (Fraction, int)):
        raise TypeError(f"{field} must be an int or Fraction")
    return Fraction(value)


@dataclass(frozen=True)
class AccessBranch:
    """One mutually exclusive access outcome for a physical block.

    Args:
        name: Stable outcome identifier.
        probability: Exact outcome probability.
        waiters_by_step: Logical consumers at each discrete future step.  A
            value greater than one represents simultaneous, coalesced waiters.
    """

    name: str
    probability: Fraction
    waiters_by_step: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("branch name must be a non-empty string")
        probability = _as_fraction(self.probability, field="probability")
        if not 0 < probability <= 1:
            raise ValueError("branch probability must be in (0, 1]")
        waiters = tuple(self.waiters_by_step)
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in waiters
        ):
            raise ValueError("waiter counts must be non-negative integers")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "waiters_by_step", waiters)


@dataclass(frozen=True)
class BlockScenario:
    """A probability distribution over mutually exclusive access branches."""

    block_id: str
    block_bytes: int
    branches: tuple[AccessBranch, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id:
            raise ValueError("block_id must be a non-empty string")
        if (
            isinstance(self.block_bytes, bool)
            or not isinstance(self.block_bytes, int)
            or self.block_bytes <= 0
        ):
            raise ValueError("block_bytes must be a positive integer")
        branches = tuple(self.branches)
        if not branches:
            raise ValueError("a scenario requires at least one branch")
        names = [branch.name for branch in branches]
        if len(set(names)) != len(names):
            raise ValueError("branch names must be unique")
        if sum((branch.probability for branch in branches), Fraction()) != 1:
            raise ValueError("branch probabilities must sum exactly to one")
        object.__setattr__(self, "branches", branches)

    @classmethod
    def deterministic(
        cls,
        block_id: str,
        block_bytes: int,
        waiters_by_step: tuple[int, ...],
    ) -> BlockScenario:
        """Build a single-branch finite access sequence."""

        return cls(
            block_id=block_id,
            block_bytes=block_bytes,
            branches=(
                AccessBranch(
                    name="deterministic",
                    probability=Fraction(1),
                    waiters_by_step=waiters_by_step,
                ),
            ),
        )


@dataclass(frozen=True)
class BranchCost:
    """Exact cost of one realized branch."""

    branch_name: str
    probability: Fraction
    first_access_step: int | None
    logical_access_count: int
    pbkv_discounted_miss_count: Fraction
    physical_reload_count: int
    physical_reload_bytes: int
    discounted_physical_reload_count: Fraction
    discounted_physical_reload_bytes: Fraction


@dataclass(frozen=True)
class ScenarioCost:
    """Probability-weighted cost summary plus auditable branch details."""

    block_id: str
    block_bytes: int
    discount: Fraction
    branches: tuple[BranchCost, ...]
    expected_logical_access_count: Fraction
    pbkv_discounted_miss_count: Fraction
    expected_physical_reload_count: Fraction
    expected_physical_reload_bytes: Fraction
    expected_discounted_physical_reload_count: Fraction
    expected_discounted_physical_reload_bytes: Fraction


def evaluate_scenario(
    scenario: BlockScenario,
    *,
    discount: Fraction | int,
) -> ScenarioCost:
    """Evaluate eviction-only misses and persistent re-admission reloads.

    Args:
        scenario: Finite mutually exclusive branch distribution.
        discount: Per-step discount in ``(0, 1]``.  Step zero has weight one.

    Returns:
        Exact per-branch and probability-weighted costs.  Reload fields count
        physical H2D operations and bytes; logical simultaneous waiters do not
        multiply them.

    Raises:
        TypeError: If ``discount`` is not exact.
        ValueError: If ``discount`` is outside ``(0, 1]``.
    """

    gamma = _as_fraction(discount, field="discount")
    if not 0 < gamma <= 1:
        raise ValueError("discount must be in (0, 1]")

    branch_costs: list[BranchCost] = []
    expected_logical_accesses = Fraction()
    expected_pbkv_misses = Fraction()
    expected_reloads = Fraction()
    expected_reload_bytes = Fraction()
    expected_discounted_reloads = Fraction()
    expected_discounted_reload_bytes = Fraction()

    for branch in scenario.branches:
        first_access = next(
            (
                step
                for step, waiter_count in enumerate(branch.waiters_by_step)
                if waiter_count
            ),
            None,
        )
        logical_accesses = sum(branch.waiters_by_step)
        pbkv_misses = sum(
            (
                gamma**step * waiter_count
                for step, waiter_count in enumerate(branch.waiters_by_step)
            ),
            Fraction(),
        )
        reload_count = int(first_access is not None)
        reload_bytes = reload_count * scenario.block_bytes
        discounted_reloads = (
            gamma**first_access if first_access is not None else Fraction()
        )
        discounted_reload_bytes = discounted_reloads * scenario.block_bytes
        branch_cost = BranchCost(
            branch_name=branch.name,
            probability=branch.probability,
            first_access_step=first_access,
            logical_access_count=logical_accesses,
            pbkv_discounted_miss_count=pbkv_misses,
            physical_reload_count=reload_count,
            physical_reload_bytes=reload_bytes,
            discounted_physical_reload_count=discounted_reloads,
            discounted_physical_reload_bytes=discounted_reload_bytes,
        )
        branch_costs.append(branch_cost)

        probability = branch.probability
        expected_logical_accesses += probability * logical_accesses
        expected_pbkv_misses += probability * pbkv_misses
        expected_reloads += probability * reload_count
        expected_reload_bytes += probability * reload_bytes
        expected_discounted_reloads += probability * discounted_reloads
        expected_discounted_reload_bytes += probability * discounted_reload_bytes

    return ScenarioCost(
        block_id=scenario.block_id,
        block_bytes=scenario.block_bytes,
        discount=gamma,
        branches=tuple(branch_costs),
        expected_logical_access_count=expected_logical_accesses,
        pbkv_discounted_miss_count=expected_pbkv_misses,
        expected_physical_reload_count=expected_reloads,
        expected_physical_reload_bytes=expected_reload_bytes,
        expected_discounted_physical_reload_count=expected_discounted_reloads,
        expected_discounted_physical_reload_bytes=expected_discounted_reload_bytes,
    )


@dataclass(frozen=True)
class RankingCounterexample:
    """A strict inversion between PBKV score and physical reload value."""

    discount: Fraction
    pbkv_preferred: ScenarioCost
    readmission_preferred: ScenarioCost


def repeated_reuse_ranking_counterexample(
    *, block_bytes: int = 4096
) -> RankingCounterexample:
    """Return a fixed strict ranking inversion caused by first re-admission.

    Block ``repeated`` is accessed at steps zero and one with probability 3/4.
    Block ``single`` is accessed once at step zero with probability one.  At
    discount 9/10, PBKV scores them 57/40 and 1, while their expected physical
    reload counts are 3/4 and 1 respectively.
    """

    discount = Fraction(9, 10)
    repeated = BlockScenario(
        block_id="repeated",
        block_bytes=block_bytes,
        branches=(
            AccessBranch(
                name="reuse",
                probability=Fraction(3, 4),
                waiters_by_step=(1, 1),
            ),
            AccessBranch(
                name="no-access",
                probability=Fraction(1, 4),
                waiters_by_step=(0, 0),
            ),
        ),
    )
    single = BlockScenario.deterministic(
        block_id="single",
        block_bytes=block_bytes,
        waiters_by_step=(1, 0),
    )
    repeated_cost = evaluate_scenario(repeated, discount=discount)
    single_cost = evaluate_scenario(single, discount=discount)
    if not (
        repeated_cost.pbkv_discounted_miss_count
        > single_cost.pbkv_discounted_miss_count
        and repeated_cost.expected_physical_reload_bytes
        < single_cost.expected_physical_reload_bytes
    ):
        raise AssertionError("counterexample construction lost its strict inversion")
    return RankingCounterexample(
        discount=discount,
        pbkv_preferred=repeated_cost,
        readmission_preferred=single_cost,
    )
