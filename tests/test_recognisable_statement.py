from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from oblitus import AnonymizationPlan, Anonymizer, ColumnAction, ProtectionLevel

REASON = "the public columns say what each row is"


def _ledger(lines: int = 80) -> pd.DataFrame:
    """Invented accounts, long enough that the check for unique rows does not apply."""
    amounts = np.random.default_rng(1).lognormal(8, 1, lines).round(2)
    return pd.DataFrame({"line": [f"L{index:03}" for index in range(lines)], "amount": amounts})


def _release(ledger, technique, public, **params):
    plan = AnonymizationPlan(
        fidelity="statistical",
        actions=[ColumnAction(column="amount", technique=technique, params=params)],
        structure_columns=dict.fromkeys(public, "Public chart"),
    )
    return Anonymizer(seed=1).apply(ledger, plan).protection


@pytest.mark.parametrize(
    ("technique", "params"),
    [
        ("multiplicative_noise", {"relative_scale": 0.45}),
        ("gaussian_noise", {}),
        ("microaggregate", {}),
        ("round_numeric", {"base": 10}),
        ("normalize", {"method": "rank", "allow_shape_change": True}),
    ],
)
def test_a_statement_under_a_column_technique_is_at_risk(technique, params):
    protection = _release(_ledger(), technique, ["line"], **params)
    assert protection.level is ProtectionLevel.AT_RISK
    assert [problem for problem in protection.problems if REASON in problem]


def test_shuffled_amounts_say_nothing_about_their_line():
    assert not any(
        REASON in problem for problem in _release(_ledger(), "shuffle", ["line"]).problems
    )


def test_a_public_column_shared_by_rows_is_not_a_chart_of_accounts():
    people = _ledger().assign(month=["2026-01", "2026-02"] * 40).drop(columns="line")
    protection = _release(people, "multiplicative_noise", ["month"], relative_scale=0.45)
    assert not any(REASON in problem for problem in protection.problems)


def test_company_and_line_together_name_each_row():
    ledger = pd.concat([_ledger().assign(company=code) for code in ("A", "B")], ignore_index=True)
    protection = _release(ledger, "multiplicative_noise", ["company", "line"], relative_scale=0.45)
    assert any(REASON in problem for problem in protection.problems)
    protection = _release(ledger, "multiplicative_noise", ["line"], relative_scale=0.45)
    assert not any(REASON in problem for problem in protection.problems)


def test_separators_and_a_repeated_subtotal_do_not_hide_the_chart():
    ledger = _ledger()
    ledger.loc[[10, 20, 30], "line"] = None
    ledger.loc[79, "line"] = ledger.loc[78, "line"]
    protection = _release(ledger, "multiplicative_noise", ["line"], relative_scale=0.45)
    assert any(REASON in problem for problem in protection.problems)


@pytest.mark.parametrize(("repeated", "named"), [(8, True), (10, False)])
def test_codes_repeated_by_more_than_a_tenth_of_the_rows_do_not_name_them(repeated, named):
    ledger = _ledger()
    ledger.loc[: repeated - 1, "line"] = "same"
    protection = _release(ledger, "multiplicative_noise", ["line"], relative_scale=0.45)
    assert any(REASON in problem for problem in protection.problems) is named


def test_exact_decimal_amounts_are_numbers_too():
    ledger = _ledger()
    ledger["amount"] = [Decimal(f"{amount:.2f}") for amount in ledger["amount"]]
    protection = _release(ledger, "multiplicative_noise", ["line"], relative_scale=0.45)
    assert any(REASON in problem for problem in protection.problems)


def test_a_shifted_date_is_not_a_value_of_the_row():
    visits = _ledger().assign(day=pd.date_range("2026-01-01", periods=80)).drop(columns="amount")
    plan = AnonymizationPlan(
        fidelity="statistical",
        actions=[ColumnAction(column="day", technique="date_shift")],
        structure_columns={"line": "Public code"},
    )
    problems = Anonymizer(seed=1).apply(visits, plan).protection.problems
    assert not any(REASON in problem for problem in problems)
