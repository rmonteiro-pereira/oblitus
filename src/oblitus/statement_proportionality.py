"""Detect a statement release that is its original amounts times one common factor.

Leaf noise that is negligible next to the secret scale leaves every released line at the same
multiple of its original. The scale then hides the size of the statement but not its shape:
anyone who knows one true line divides it out and recovers every other line. This check runs
on the released amounts, so it holds whatever settings produced them.
"""

import pandas as pd

from oblitus.plan import AnonymizationPlan

# Released amounts this close to one multiple of the originals count as proportional. Below
# it the remaining differences are rounding-sized for a recipient who knows one true line.
PROPORTIONAL_TOLERANCE = 0.01


def proportional_statements(
    plan: AnonymizationPlan, original: pd.DataFrame, released: pd.DataFrame
) -> list[str]:
    """Describe the problem when released statements are near multiples of their originals."""
    statement = plan.statement_totals
    if statement is None:
        return []
    before = pd.to_numeric(original[statement.amount], errors="coerce")
    after = pd.to_numeric(released[statement.amount], errors="coerce")
    groups = _statement_groups(original, statement.by)
    proportional = sum(
        _is_proportional(before[members], after[members])
        for members in groups.groupby(groups, dropna=False).groups.values()
    )
    if proportional == 0:
        return []
    return [
        f"{statement.amount}: in {proportional} statement(s) the released amounts are within "
        f"{PROPORTIONAL_TOLERANCE:.0%} of one multiple of the originals, so anyone who knows "
        "one true line can recover the others; raise relative_scale"
    ]


def _statement_groups(original: pd.DataFrame, by: str | None) -> pd.Series:
    if by is None:
        return pd.Series(0, index=original.index)
    return original[by]


def _is_proportional(before: pd.Series, after: pd.Series) -> bool:
    comparable = (before != 0) & before.notna() & after.notna()
    if comparable.sum() < 2:
        return False
    ratios = after[comparable] / before[comparable]
    typical = ratios.median()
    if typical == 0 or not pd.notna(typical):
        return False
    spread = ((ratios - typical).abs() / abs(typical)).max()
    return bool(spread <= PROPORTIONAL_TOLERANCE)
