"""Measure recovery of complete statements from a single known line."""

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from decimal import Decimal
from typing import Any


def known_line_recovery(
    original: dict[Any, Any],
    released: dict[Any, float],
    groups: dict[Any, Any],
    equal_lines: dict[Any, Any],
) -> tuple[float, int]:
    """Return the worst recovered share of other lines and the flagged statement count.

    `equal_lines` gives the same label to lines whose amounts the public hierarchy makes equal
    apart from their sign.
    """
    statements: dict[Any, list[Any]] = defaultdict(list)
    for key, group in groups.items():
        statements[group].append(key)
    worst = 0.0
    flagged = 0
    for members in statements.values():
        if len(members) < 2:
            continue
        before = [float(original[key]) for key in members]
        after = [released[key] for key in members]
        precision = max(-int(Decimal(str(original[key])).as_tuple().exponent) for key in members)
        unit = 10.0 ** -min(2, max(0, precision))
        # A known zero gives no ratio, but it still gives away every line equal to it.
        largest_equal_set = max(Counter(equal_lines[key] for key in members).values())
        recovered = max(_recovered_by_ratio(before, after, unit), largest_equal_set - 1)
        share = recovered / (len(members) - 1)
        worst = max(worst, share)
        flagged += share >= 0.5
    return worst, flagged


def _recovered_by_ratio(before: list[float], after: list[float], unit: float) -> int:
    """Count the other lines that dividing by the worst known line's ratio recovers."""
    # Sizes relative to the largest amount keep extreme scales within the float range.
    largest_before = max(map(abs, before)) or 1.0
    largest_after = max(map(abs, after)) or 1.0
    before = [amount / largest_before for amount in before]
    after = [amount / largest_after for amount in after]
    unit /= largest_before
    # Inverse ratios make each target's recoverable estimates a single interval.
    anchors = sorted(
        original / released
        for original, released in zip(before, after, strict=True)
        if original != 0 and released != 0 and math.isfinite(original / released)
    )
    changes = [0] * (len(anchors) + 1)
    for original, released in zip(before, after, strict=True):
        start, stop = _recovering_anchors(original, released, unit, anchors)
        changes[start] += 1
        changes[stop] -= 1
    recovered = 0
    maximum = 0
    for change in changes[:-1]:
        recovered += change
        maximum = max(maximum, recovered - 1)
    return maximum


def _tolerance(amount: float, unit: float) -> float:
    """How close an estimate must come to give the amount away."""
    return max(abs(amount) * 0.01, unit / 2)


def _recovering_anchors(
    original: float, released: float, unit: float, anchors: list[float]
) -> tuple[int, int]:
    tolerance = _tolerance(original, unit)
    if released == 0:
        return (0, len(anchors)) if abs(original) <= tolerance else (0, 0)
    low, high = sorted(((original - tolerance) / released, (original + tolerance) / released))
    # An estimate at the tolerance counts, so floating-point error never hides a recovered line.
    if math.isfinite(low):
        low -= abs(low) * 1e-9
    if math.isfinite(high):
        high += abs(high) * 1e-9
    return bisect_left(anchors, low), bisect_right(anchors, high)
