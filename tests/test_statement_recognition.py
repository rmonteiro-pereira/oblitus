import numpy as np
import pytest

from benchmarks.statement_tradeoff import invented_statements, release_plan
from oblitus import Anonymizer, ProtectionLevel
from oblitus.evaluation.statement_recognition import MINIMUM_CANDIDATES, recognised_statements

LINES = 12


def _ledgers(count: int, seed: int = 0) -> tuple[dict, dict, dict]:
    """Amounts, line codes and statements of `count` invented ledgers with different shapes."""
    amounts = np.random.default_rng(seed).lognormal(8, 0.7, (count, LINES))
    keys = [(group, code) for group in range(count) for code in range(LINES)]
    return (
        {key: float(amounts[key]) for key in keys},
        {key: key[1] for key in keys},
        {key: key[0] for key in keys},
    )


def test_a_secret_factor_per_statement_does_not_hide_its_shape():
    original, codes, groups = _ledgers(25)
    factors = np.random.default_rng(1).uniform(0.01, 100, 25)
    released = {key: amount * factors[key[0]] for key, amount in original.items()}
    assert recognised_statements(original, released, codes, groups) == 1.0


def test_unrelated_amounts_are_recognised_no_more_than_by_chance():
    original, codes, groups = _ledgers(200)
    released, _, _ = _ledgers(200, seed=9)
    share = recognised_statements(original, released, codes, groups)
    assert share is not None
    assert share < 0.05


@pytest.mark.parametrize(
    ("count", "measured"), [(MINIMUM_CANDIDATES - 1, False), (MINIMUM_CANDIDATES, True)]
)
def test_too_few_statements_are_not_measured(count, measured):
    original, codes, groups = _ledgers(count)
    share = recognised_statements(original, original, codes, groups)
    assert (share is not None) is measured


def test_statements_without_a_shape_are_not_measured():
    original, codes, groups = _ledgers(30)
    one_line = {key: amount for key, amount in original.items() if key[1] == 0}
    kept_groups = {key: groups[key] for key in one_line}
    assert recognised_statements(one_line, one_line, codes, kept_groups) is None


def test_zeros_signs_and_missing_lines_do_not_hide_the_match():
    original, codes, groups = _ledgers(25)
    for group in range(25):
        original[group, group % LINES] = 0.0
        original[group, (group + 1) % LINES] *= -1
        dropped = (group, (group + 2) % LINES)
        del original[dropped], groups[dropped]
    released = {key: amount * 3 for key, amount in original.items()}
    assert recognised_statements(original, released, codes, groups) == 1.0


def test_a_longer_file_is_measured_on_a_sample():
    original, codes, groups = _ledgers(1_200)
    released = {key: amount * 7 for key, amount in original.items()}
    assert recognised_statements(original, released, codes, groups) == 1.0


def test_the_label_reports_the_measured_share():
    ledger, _ = invented_statements(30, seed=3)
    result = Anonymizer(seed=3, throwaway_key_source=lambda: b"key").apply(
        ledger, release_plan(0.5)
    )
    assert result.protection.level is ProtectionLevel.AT_RISK
    assert result.utility.statement_totals.recognised_statements_share == 1.0
    assert any("match 100% of the released statements" in p for p in result.protection.problems)


def test_strong_noise_leaves_no_recognition_problem():
    ledger, _ = invented_statements(30, seed=3)
    result = Anonymizer(seed=3, throwaway_key_source=lambda: b"key").apply(ledger, release_plan(10))
    assert result.utility.statement_totals.recognised_statements_share <= 0.1
    assert not any("proportions between lines" in p for p in result.protection.problems)
