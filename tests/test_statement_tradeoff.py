import numpy as np
import pandas as pd
import pytest

from benchmarks.statement_tradeoff import (
    DIFFERENT_COMPANIES,
    SIMILAR_COMPANIES,
    close_estimates,
    invented_statements,
    measure_tradeoff,
    recognised_companies,
)
from oblitus import ProtectionLevel


def test_invented_statements_add_up_and_repeat_for_the_same_seed():
    this_year, last_year = invented_statements(3, seed=7)
    pd.testing.assert_frame_equal(this_year, invented_statements(3, seed=7)[0])
    assert not np.allclose(this_year["amount"], last_year["amount"])
    for _, statement in this_year.groupby("company"):
        amounts = statement.set_index("line")["amount"]
        accounts = statement[statement["parent"] == "REV"]["amount"]
        assert len(accounts) == 10
        assert amounts["REV"] == pytest.approx(accounts.sum())
        result = amounts["REV"] + amounts["SVC"] - amounts["OPS"] - amounts["ADM"]
        assert amounts["NET"] == pytest.approx(result)


def test_recognition_ignores_the_secret_scale_and_needs_different_shapes():
    known = pd.DataFrame({"a": [1.0, 4.0, 2.0], "b": [2.0, 1.0, 2.0], "c": [4.0, 2.0, 1.0]})
    scaled = known.mul([1_000.0, 0.01, 7.0], axis=0)
    assert recognised_companies(known, scaled) == 1.0
    rotated = scaled.iloc[[1, 2, 0]].reset_index(drop=True)
    assert recognised_companies(known, rotated) == 0.0


def test_close_estimates_count_amounts_within_ten_percent_of_the_truth():
    lines = [f"REV{index:02}" for index in range(1, 11)]
    before = pd.DataFrame([np.arange(100.0, 110.0)], columns=lines)
    assert close_estimates(before, before * 50, seed=0) == 1.0
    alternating = before * np.where(np.arange(10) % 2, 50.0, 5_000.0)
    assert close_estimates(before, alternating, seed=0) < 0.6


def test_the_default_strength_hides_amounts_but_not_the_company():
    """The limit stated in docs/protection.md: the proportions between accounts name the company."""
    tradeoff = measure_tradeoff(0.5, companies=30, seed=3)
    assert tradeoff.level is ProtectionLevel.ANONYMIZED
    assert tradeoff.recognised_by_accounts > 0.9
    assert tradeoff.recognised_by_totals < 0.5
    assert tradeoff.close_estimates < 0.25


def test_similar_companies_are_harder_to_recognise_but_far_above_guessing():
    similar = measure_tradeoff(0.5, seed=3, company_spread=SIMILAR_COMPANIES)
    different = measure_tradeoff(0.5, seed=3, company_spread=DIFFERENT_COMPANIES)
    assert 10 / 60 < similar.recognised_by_accounts < different.recognised_by_accounts


def test_more_noise_costs_use_and_lowers_disclosure():
    weak = measure_tradeoff(0.05, companies=30, seed=3)
    strong = measure_tradeoff(1.0, companies=30, seed=3)
    assert weak.margin_error < 0.03 < strong.margin_error
    assert weak.margin_rank_correlation > strong.margin_rank_correlation
    assert weak.close_estimates > strong.close_estimates
    assert weak.recognised_by_totals > strong.recognised_by_totals
