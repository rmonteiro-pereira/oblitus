"""Measure recovery of complete statements from a single known line."""

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from decimal import Decimal
from typing import Any


def known_line_recovery(
    original: dict[Any, Any], released: dict[Any, float], groups: dict[Any, Any]
) -> tuple[float, int]:
    """Return the worst recovered share of other lines and the flagged statement count."""
    statements: dict[Any, list[Any]] = defaultdict(list)
    for key, group in groups.items():
        statements[group].append(key)
    worst = 0.0
    flagged = 0
    for members in statements.values():
        before = [float(original[key]) for key in members]
        after = [released[key] for key in members]
        precision = max(-int(Decimal(str(original[key])).as_tuple().exponent) for key in members)
        unit = 10.0 ** -min(2, max(0, precision))
        share = _worst_recovery(before, after, unit)
        worst = max(worst, share)
        flagged += share >= 0.5
    return worst, flagged


def _tolerance(amount: float, unit: float) -> float:
    """How close an estimate must come to give the amount away."""
    return max(abs(amount) * 0.01, unit / 2)


def _worst_recovery(before: list[float], after: list[float], unit: float) -> float:
    if len(before) < 2:
        return 0.0
    # Inverse ratios make each target's recoverable estimates a single interval.
    anchors = sorted(
        original / released
        for original, released in zip(before, after, strict=True)
        if original != 0 and released != 0 and math.isfinite(original / released)
    )
    if not anchors:
        # Without a ratio, equal releases in a public hierarchy still give equal zeros away.
        return 1.0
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
    return maximum / (len(before) - 1)


def _recovering_anchors(
    original: float, released: float, unit: float, anchors: list[float]
) -> tuple[int, int]:
    tolerance = _tolerance(original, unit)
    if released == 0:
        return (0, len(anchors)) if abs(original) <= tolerance else (0, 0)
    bounds = sorted(((original - tolerance) / released, (original + tolerance) / released))
    # An estimate at the tolerance counts, so floating-point error never hides a recovered line.
    slack = 1e-9 * max(abs(bounds[0]), abs(bounds[1]))
    return bisect_left(anchors, bounds[0] - slack), bisect_right(anchors, bounds[1] + slack)
