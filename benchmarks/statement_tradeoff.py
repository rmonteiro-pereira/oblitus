"""Measure what a released income statement is still good for and what it still gives away.

Run `uv run python -m benchmarks.statement_tradeoff`. For several strengths of `relative_scale`
it releases invented statements through the library and prints one Markdown row per strength:

- use: how far the operating margin moved, whether profit and loss kept their side, and whether
  companies still rank the same by margin;
- disclosure: how often someone holding last year's statements recognises the company from the
  shape of its accounts alone, or of its section totals alone, and how many amounts someone who
  knows five lines gets within 10%. The last column is the library's own verdict on the statement
  of one company.

Every amount is invented, so the numbers show how the measures move, not the risk of a real
release.
"""

import math
from dataclasses import dataclass
from statistics import median

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from oblitus import AnonymizationPlan, Anonymizer, ProtectionLevel, StatementTotals

STRENGTHS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
COMPANIES = 60
REPEATS = 3
KNOWN_LINES = 5
CLOSE_ESTIMATE = 0.10
# Standard deviation of the change of each account since last year, in log units.
YEARLY_CHANGE = 0.15
# Standard deviation, in log units, of each account between companies. The smaller one stands for
# companies of one sector, whose accounts have nearly the same proportions.
DIFFERENT_COMPANIES = 0.65
SIMILAR_COMPANIES = 0.3

# Code, sign in the operating result, and typical amount of one account.
_SECTIONS = (("REV", 1, 9_000), ("SVC", 1, 5_000), ("OPS", -1, 8_000), ("ADM", -1, 4_500))
_SECTION_CODES = [code for code, _, _ in _SECTIONS]
_REVENUE_SECTIONS = ("REV", "SVC")
_RESULT = "NET"
_ACCOUNTS_PER_SECTION = 10


@dataclass(frozen=True, slots=True)
class Tradeoff:
    """Use and disclosure of the statements released with one noise strength."""

    relative_scale: float
    margin_error: float
    result_side_kept: float
    margin_rank_correlation: float
    recognised_by_accounts: float
    recognised_by_totals: float
    close_estimates: float
    level: ProtectionLevel


def invented_statements(
    companies: int,
    seed: int,
    yearly_change: float = YEARLY_CHANGE,
    company_spread: float = DIFFERENT_COMPANIES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the statements of this year and of last year, with the same companies and accounts."""
    rng = np.random.default_rng(seed)
    shape = (companies, len(_SECTIONS), _ACCOUNTS_PER_SECTION)
    typical = np.array([amount for _, _, amount in _SECTIONS])[None, :, None]
    this_year = typical * np.exp(rng.normal(0, company_spread, shape))
    last_year = this_year * np.exp(rng.normal(0, yearly_change, shape))
    return _statement_rows(this_year), _statement_rows(last_year)


def _statement_rows(leaves: np.ndarray) -> pd.DataFrame:
    rows = []
    for company, sections in enumerate(np.round(leaves, 2)):
        result = 0.0
        for (code, sign, _), amounts in zip(_SECTIONS, sections, strict=True):
            total = float(amounts.sum())
            result += sign * total
            rows.append((company, code, _RESULT, sign, total))
            for index, amount in enumerate(amounts, 1):
                rows.append((company, f"{code}{index:02}", code, 1, float(amount)))
        rows.append((company, _RESULT, None, 1, result))
    ledger = pd.DataFrame(rows, columns=["company", "line", "parent", "sign", "amount"])
    ledger["key"] = ledger["company"].astype(str) + "-" + ledger["line"]
    return ledger


def release_plan(relative_scale: float) -> AnonymizationPlan:
    """Publish the chart of accounts and replace the amounts, one secret scale per company."""
    public = ("key", "company", "line", "parent", "sign")
    return AnonymizationPlan(
        fidelity="statistical",
        actions=[],
        row_key="key",
        structure_columns=dict.fromkeys(public, "Invented code"),
        statement_totals=StatementTotals(
            amount="amount",
            line="line",
            parent="parent",
            sign="sign",
            by="company",
            relative_scale=relative_scale,
        ),
    )


def measure_tradeoff(
    relative_scale: float,
    *,
    companies: int = COMPANIES,
    seed: int = 0,
    yearly_change: float = YEARLY_CHANGE,
    company_spread: float = DIFFERENT_COMPANIES,
) -> Tradeoff:
    """Release the statements once and compare them with the originals."""
    original, last_year = invented_statements(companies, seed, yearly_change, company_spread)
    key = f"statement-tradeoff-{seed}".encode()
    anonymizer = Anonymizer(seed=seed, throwaway_key_source=lambda: key)
    result = anonymizer.apply(original, release_plan(relative_scale))
    # Many companies in one file are flagged for their codes, which says nothing about the amounts.
    alone = anonymizer.apply(original[original["company"] == 0], release_plan(relative_scale))
    known = _by_company(last_year)
    before = _by_company(original)
    after = _by_company(result.data)
    margins_before = _margins(before)
    margins_after = _margins(after)
    return Tradeoff(
        relative_scale=relative_scale,
        margin_error=float((margins_after - margins_before).abs().median()),
        result_side_kept=float(((margins_after > 0) == (margins_before > 0)).mean()),
        margin_rank_correlation=float(spearmanr(margins_before, margins_after).statistic),
        recognised_by_accounts=recognised_companies(_accounts(known), _accounts(after)),
        recognised_by_totals=recognised_companies(known[_SECTION_CODES], after[_SECTION_CODES]),
        close_estimates=close_estimates(before, after, seed),
        level=alone.protection.level,
    )


def _by_company(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger.pivot(index="company", columns="line", values="amount").sort_index()


def _margins(amounts: pd.DataFrame) -> pd.Series:
    return amounts[_RESULT] / amounts[list(_REVENUE_SECTIONS)].sum(axis=1)


def _accounts(amounts: pd.DataFrame) -> pd.DataFrame:
    totals = {_RESULT, *_SECTION_CODES}
    return amounts[[line for line in amounts.columns if line not in totals]]


def recognised_companies(known: pd.DataFrame, released: pd.DataFrame) -> float:
    """Share of released statements whose nearest known statement is the same company.

    Subtracting each statement's mean log amount cancels its secret scale, so only the
    proportions between accounts are compared. Guessing gets one company in `len(known)`.
    """
    known_shape = _shape(known)
    released_shape = _shape(released)
    distances = np.linalg.norm(released_shape[:, None, :] - known_shape[None, :, :], axis=2)
    return float((distances.argmin(axis=1) == np.arange(len(released_shape))).mean())


def _shape(amounts: pd.DataFrame) -> np.ndarray:
    # Additive noise can push a small account to zero or below, where a logarithm does not exist.
    logs = np.log(amounts.abs().clip(lower=1e-9).to_numpy())
    return logs - logs.mean(axis=1, keepdims=True)


def close_estimates(before: pd.DataFrame, after: pd.DataFrame, seed: int) -> float:
    """Share of the other accounts estimated within 10% by someone who knows five of them."""
    rng = np.random.default_rng(seed)
    hits = []
    for true, released in zip(
        _accounts(before).to_numpy(), _accounts(after).to_numpy(), strict=True
    ):
        known = np.zeros(len(true), dtype=bool)
        known[rng.choice(len(true), KNOWN_LINES, replace=False)] = True
        scale = np.median(released[known] / true[known])
        estimates = released[~known] / scale
        hits.append(np.abs(estimates / true[~known] - 1) <= CLOSE_ESTIMATE)
    return float(np.concatenate(hits).mean())


def average_tradeoff(relative_scale: float, company_spread: float) -> Tradeoff:
    """Average several invented sets, keeping the least protected verdict."""
    runs = [
        measure_tradeoff(relative_scale, seed=seed, company_spread=company_spread)
        for seed in range(REPEATS)
    ]
    return Tradeoff(
        relative_scale=relative_scale,
        margin_error=median(run.margin_error for run in runs),
        result_side_kept=math.fsum(run.result_side_kept for run in runs) / REPEATS,
        margin_rank_correlation=math.fsum(run.margin_rank_correlation for run in runs) / REPEATS,
        recognised_by_accounts=math.fsum(run.recognised_by_accounts for run in runs) / REPEATS,
        recognised_by_totals=math.fsum(run.recognised_by_totals for run in runs) / REPEATS,
        close_estimates=math.fsum(run.close_estimates for run in runs) / REPEATS,
        level=next(
            (run.level for run in runs if run.level is not ProtectionLevel.ANONYMIZED),
            ProtectionLevel.ANONYMIZED,
        ),
    )


def main() -> None:
    print("Companies with very different proportions\n")
    _print_table(DIFFERENT_COMPANIES)
    print("\nCompanies with similar proportions\n")
    _print_table(SIMILAR_COMPANIES)


def _print_table(company_spread: float) -> None:
    print(
        "| relative_scale | margin moved | side kept | margin rank "
        "| recognised by accounts | by totals | close | level |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for strength in STRENGTHS:
        row = average_tradeoff(strength, company_spread)
        print(
            f"| {row.relative_scale} | {row.margin_error * 100:.1f} pp "
            f"| {row.result_side_kept:.0%} | {row.margin_rank_correlation:.2f} "
            f"| {row.recognised_by_accounts:.0%} | {row.recognised_by_totals:.0%} "
            f"| {row.close_estimates:.0%} | {row.level} |"
        )


if __name__ == "__main__":
    main()
