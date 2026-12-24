"""Find numbers a reader of the release can still see, directly or by averaging.

A released value within 1% of its original is as good as the original. Two checks look for it:
- each row on its own, for treatments that barely change most values;
- each person's rows together, since noise drawn for every row cancels in their average.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from oblitus.evaluation.aligned_sample import AlignedSample
from oblitus.plan import AnonymizationPlan, ColumnAction

# A released number this close to its original, in relative terms, is still the original to a
# reader. The column fails when at least half of its values are.
_CLOSE_VALUE = 0.01

# In a column that varies little, such as body temperature, everyone is within 1% of everyone
# else, so there the distance is also held to this share of the column's standard deviation.
_CLOSE_SHARE_OF_SPREAD = 0.05
_CLOSE_VALUES_LIMIT = 0.5

# Shuffled values belong to another row, and a randomized response may be a lie by design.
_TECHNIQUES_WITHOUT_A_CLOSE_VALUE = {"shuffle", "randomized_response"}

# Exact decimals are stored as objects, so the storage type alone does not say what is a number.
NUMBER_KINDS = {"integer", "floating", "mixed-integer-float", "decimal"}

# The labels `bin_numeric` writes, such as `[20, 30)`.
_BAND_LABEL = r"^\[(.+), (.+)[\])]$"

# Under this share, the averages that come close do so mostly by chance.
_WORTH_A_WARNING = 0.1

# The people with the most rows are judged on their own only when there are this many of them,
# so that chance alone does not fail a column.
_MIN_PEOPLE_JUDGED_APART = 20


def readable_columns(
    plan: AnonymizationPlan, sample: AlignedSample, people: AlignedSample
) -> list[str]:
    """Describe the treated columns whose numbers a reader still sees almost exactly.

    `sample` holds rows drawn one by one. `people` holds every row of the people drawn, which
    an average needs; it is only read when the plan has an entity column.
    """
    problems = []
    for action in plan.actions:
        # Rows share a quasi-identifier's value on purpose, and k-anonymity counts how many do.
        if (
            action.technique in _TECHNIQUES_WITHOUT_A_CLOSE_VALUE
            or action.column in plan.quasi_identifiers
        ):
            continue
        problem = _readable_rows(plan, action, sample) or _readable_averages(plan, action, people)
        if problem is not None:
            problems.append(problem)
    return problems


def _readable_rows(
    plan: AnonymizationPlan, action: ColumnAction, sample: AlignedSample
) -> str | None:
    values = _present_values(sample, action.column)
    if values.empty:
        return None
    readable = _is_close(values)
    if plan.entity_column is not None:
        # Without an entity column, repeats may be one person's monthly rows.
        people = sample.original[plan.entity_column].loc[values.index]
        holders = people.groupby(values["before"]).nunique()
        readable &= values["before"].map(holders) < plan.k_target
    share = float(readable.mean())
    if share < _CLOSE_VALUES_LIMIT:
        return None
    return (
        f"{action.column}: after {action.technique}, {share:.0%} of the values are still within "
        f"{_CLOSE_VALUE:.0%} of the original, so a reader sees them almost exactly; "
        "use wider bands or coarser rounding"
    )


def _readable_averages(
    plan: AnonymizationPlan, action: ColumnAction, sample: AlignedSample
) -> str | None:
    worst = _worst_averages(plan, action.column, sample)
    if worst is None or worst.share < _CLOSE_VALUES_LIMIT:
        return None
    return (
        f"{action.column}: averaging each person's rows after {action.technique} gives "
        f"{worst.describe()}; use gaussian_noise with by={plan.entity_column!r} or release one row "
        "per person"
    )


def averaging_warnings(
    plan: AnonymizationPlan, columns: Sequence[str], people: AlignedSample
) -> list[str]:
    """Say how much averaging gives away in `columns`, where that is below the limit.

    `columns` are the ones whose rows were changed independently, such as noise without `by`.
    """
    warnings = []
    for column in columns:
        worst = _worst_averages(plan, column, people)
        if worst is None or not _WORTH_A_WARNING <= worst.share < _CLOSE_VALUES_LIMIT:
            continue
        warnings.append(
            f"{column}: people have several rows, and averaging them gives {worst.describe()}; "
            f"more rows per person give away more. gaussian_noise with by={plan.entity_column!r} "
            "keeps noise in the average"
        )
    return warnings


@dataclass(frozen=True, slots=True)
class _ReadableAverages:
    """How many of the people with at least `minimum` rows have a readable average."""

    share: float
    people: int
    minimum: int

    def describe(self) -> str:
        return (
            f"{self.share:.0%} of the {self.people:,} people with {self.minimum} or more rows "
            f"within {_CLOSE_VALUE:.0%} of their true average"
        )


def _worst_averages(
    plan: AnonymizationPlan, column: str, sample: AlignedSample
) -> _ReadableAverages | None:
    """The group of people whose averages are most readable, or None when nobody repeats."""
    if plan.entity_column is None:
        return None
    values = _present_values(sample, column)
    by_person = values.groupby(sample.original[plan.entity_column].loc[values.index])
    averages = by_person.mean()
    # A reader averages the middles of the bands, where the errors of single rows cancel.
    middle = (averages["lowest"] + averages["highest"]) / 2
    averages = averages.assign(lowest=middle, highest=middle)
    rows = by_person.size()
    if rows.empty or rows.max() < 2:
        return None
    # A value many people have, such as an age, points at none of them.
    holders = averages["before"].map(averages["before"].value_counts())
    readable = _is_close(averages) & (holders < plan.k_target)
    groups = [
        _ReadableAverages(
            share=float(readable[rows >= minimum].mean()),
            people=int((rows >= minimum).sum()),
            minimum=minimum,
        )
        for minimum in _row_counts_to_judge(rows)
    ]
    return max(groups, key=lambda group: group.share)


def _row_counts_to_judge(rows: pd.Series) -> list[int]:
    """Minimum rows per person to judge: 2, 4, 8 and so on.

    An average over more rows is closer to the truth, so people with many rows must not hide
    among the ones with few.
    """
    minimums = [2]
    while int((rows >= minimums[-1] * 2).sum()) >= _MIN_PEOPLE_JUDGED_APART:
        minimums.append(minimums[-1] * 2)
    return minimums


def _present_values(sample: AlignedSample, column: str) -> pd.DataFrame:
    """The original number and the released range of each row that has both."""
    before = pd.to_numeric(sample.original[column], errors="coerce").astype(float)
    lowest, highest = _released_range(sample.released[column])
    values = pd.DataFrame({"before": before, "lowest": lowest, "highest": highest})
    return values.dropna()


def _is_close(values: pd.DataFrame) -> pd.Series:
    before = values["before"]
    below = (values["lowest"] - before).abs()
    above = (values["highest"] - before).abs()
    spread = float(before.std(ddof=0))
    tolerance = np.minimum(_CLOSE_VALUE * before.abs(), _CLOSE_SHARE_OF_SPREAD * spread)
    return (below <= tolerance) & (above <= tolerance)


def _released_range(released: pd.Series) -> tuple[pd.Series, pd.Series]:
    """The lowest and highest number each released cell can stand for; a band has two ends."""
    if pd.api.types.infer_dtype(released, skipna=True) in NUMBER_KINDS:
        number = pd.to_numeric(released, errors="coerce").astype(float)
        return number, number
    ends = released.astype("string").str.extract(_BAND_LABEL)
    number = pd.to_numeric(released.astype("string"), errors="coerce").astype(float)
    lowest = pd.to_numeric(ends[0], errors="coerce").astype(float).fillna(number)
    highest = pd.to_numeric(ends[1], errors="coerce").astype(float).fillna(number)
    return lowest, highest
