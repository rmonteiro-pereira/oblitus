"""Measure whether the proportions between ledger lines still name the statement they came from.

One secret factor hides the size of a statement and leaves its shape. Someone who holds the
statements of the candidate companies compares shapes, so the check does the same with the
originals, which are the closest candidates anyone could hold.
"""

from collections import defaultdict
from typing import Any

import numpy as np

# With fewer candidates, a wrong match says little about what a larger list would give.
MINIMUM_CANDIDATES = 20
# Comparing every pair is quadratic, so a longer file is measured on evenly spaced statements.
MAXIMUM_CANDIDATES = 1_000
# Two statements that share only a few lines can look alike by chance.
_MINIMUM_SHARED_SHARE = 0.5


def recognised_statements(
    original: dict[Any, float],
    released: dict[Any, float],
    codes: dict[Any, Any],
    groups: dict[Any, Any],
) -> float | None:
    """Return the share of released statements whose nearest original is their own.

    `codes` and `groups` give the public line code and the statement of each leaf row. The
    result is None when there are fewer than 20 statements to choose from.
    """
    statements: dict[Any, list[Any]] = defaultdict(list)
    for key, group in groups.items():
        statements[group].append(key)
    if len(statements) < MINIMUM_CANDIDATES:
        return None
    members = _evenly_spaced(list(statements.values()))
    columns = {code: index for index, code in enumerate(dict.fromkeys(codes.values()))}
    distances = _shape_distances(
        _log_amounts(released, members, codes, columns),
        _log_amounts(original, members, codes, columns),
    )
    comparable = np.isfinite(np.diag(distances))
    if comparable.sum() < MINIMUM_CANDIDATES:
        return None
    nearest = distances.argmin(axis=1) == np.arange(len(members))
    return float(nearest[comparable].mean())


def _evenly_spaced(statements: list[list[Any]]) -> list[list[Any]]:
    if len(statements) <= MAXIMUM_CANDIDATES:
        return statements
    positions = np.linspace(0, len(statements) - 1, MAXIMUM_CANDIDATES).astype(int)
    return [statements[position] for position in positions]


def _log_amounts(
    amounts: dict[Any, float],
    members: list[list[Any]],
    codes: dict[Any, Any],
    columns: dict[Any, int],
) -> np.ndarray:
    """One row per statement and one column per line code, empty where there is no amount."""
    logs = np.full((len(members), len(columns)), np.nan)
    for row, keys in enumerate(members):
        for key in keys:
            if amounts[key] != 0:
                logs[row, columns[codes[key]]] = np.log(abs(amounts[key]))
    return logs


def _shape_distances(released: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Variance of the log ratios over the shared lines, which a common factor cannot change."""
    released_present = np.isfinite(released).astype(float)
    original_present = np.isfinite(original).astype(float)
    # Centring first keeps the squares small enough for the subtraction below.
    released = np.nan_to_num(released - np.nanmean(released, axis=1, keepdims=True))
    original = np.nan_to_num(original - np.nanmean(original, axis=1, keepdims=True))
    shared = released_present @ original_present.T
    difference = released @ original_present.T - released_present @ original.T
    squares = (
        released**2 @ original_present.T
        - 2 * released @ original.T
        + released_present @ (original**2).T
    )
    enough = np.maximum(2, _MINIMUM_SHARED_SHARE * released_present.sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = squares / shared - (difference / shared) ** 2
    return np.where(shared >= enough, variance, np.inf)
