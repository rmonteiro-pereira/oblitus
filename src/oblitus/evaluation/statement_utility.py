"""Measure retention of line shares and size ranks in a released ledger."""

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from scipy.stats import spearmanr


@dataclass(frozen=True, slots=True)
class StatementUtility:
    """Statement share and rank fidelity, known-line recovery and recognition by shape.

    The last three fields are None when they were not measured.
    """

    share_moved_less_than_5_percent: float | None = None
    share_moved_less_than_10_percent: float | None = None
    lines_compared_for_share: int = 0
    size_rank_correlation: float | None = None
    worst_known_line_recovered_share: float | None = None
    flagged_statements: int | None = None
    recognised_statements_share: float | None = None


def measure_statement_utility(
    original: dict[Any, float],
    released: dict[Any, float],
    roots: dict[Any, Any],
    groups: dict[Any, Any],
) -> StatementUtility:
    """Compare line shares against their tree's root and rank sizes within each statement."""
    movements = []
    sizes: dict[Any, list[tuple[float, float]]] = defaultdict(list)
    for key, root in roots.items():
        before = original[key]
        after = released[key]
        sizes[groups[key]].append((abs(before), abs(after)))
        if key == root or before == 0 or original[root] == 0 or released[root] == 0:
            continue
        before_share = before / original[root]
        after_share = after / released[root]
        if before_share != 0 and math.isfinite(before_share) and math.isfinite(after_share):
            movements.append(abs(after_share / before_share - 1))
    compared = len(movements)
    return StatementUtility(
        share_moved_less_than_5_percent=_share_below(movements, 0.05),
        share_moved_less_than_10_percent=_share_below(movements, 0.10),
        lines_compared_for_share=compared,
        size_rank_correlation=_weighted_rank_correlation(sizes),
    )


def _share_below(movements: list[float], threshold: float) -> float | None:
    return (
        sum(movement < threshold for movement in movements) / len(movements) if movements else None
    )


def _weighted_rank_correlation(sizes: dict[Any, list[tuple[float, float]]]) -> float | None:
    weighted = 0.0
    count = 0
    for pairs in sizes.values():
        before, after = zip(*pairs, strict=True)
        if len(set(before)) < 2 or len(set(after)) < 2:
            continue
        correlation = float(spearmanr(before, after).statistic)
        weighted += len(pairs) * correlation
        count += len(pairs)
    return weighted / count if count else None
