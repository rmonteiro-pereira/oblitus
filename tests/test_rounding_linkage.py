import numpy as np
import pandas as pd
import pytest

from oblitus import AnonymizationPlan, Anonymizer, ColumnAction, ProtectionLevel

KEY = "readable-numbers-test-key-0123456789"


def _round(base: int, columns: tuple[str, ...] = ("salary",)):
    rng = np.random.default_rng(1)
    people = pd.DataFrame({name: rng.lognormal(8, 0.6, 2_000).round(2) for name in columns})
    actions = [
        ColumnAction(column=name, technique="round_numeric", params={"base": base})
        for name in columns
    ]
    plan = AnonymizationPlan(fidelity="statistical", actions=actions)
    return Anonymizer(seed=1).apply(people, plan).protection


@pytest.mark.parametrize("base", [1, 10])
def test_light_rounding_leads_back_to_the_record(base):
    protection = _round(base)
    assert protection.level is ProtectionLevel.AT_RISK
    assert any("salary" in issue and "nearest value" in issue for issue in protection.problems)


def _salaries() -> pd.Series:
    return pd.Series(np.random.default_rng(1).lognormal(8, 0.6, 2_000).round(2))


def _treat(people: pd.DataFrame, technique: str, secret_key: str | None = KEY, **params):
    action = ColumnAction(column="salary", technique=technique, params=params)
    plan = AnonymizationPlan(fidelity="statistical", actions=[action])
    return Anonymizer(secret_key=secret_key, seed=1).apply(people, plan).protection


def _treat_salaries(technique: str, **params):
    return _treat(pd.DataFrame({"salary": _salaries()}), technique, **params)


@pytest.mark.parametrize(
    ("technique", "params", "share"),
    [
        ("round_numeric", {"base": 100}, "61%"),
        ("top_bottom_code", {}, "98%"),
        ("top_bottom_code", {"lower_quantile": 0.1, "upper_quantile": 0.9}, "81%"),
        ("bin_numeric", {"bins": 300}, "81%"),
        ("microaggregate", {}, "97%"),
    ],
)
def test_values_a_reader_still_sees_are_not_anonymized(technique, params, share):
    protection = _treat_salaries(technique, **params)
    assert protection.level is ProtectionLevel.AT_RISK
    expected = f"salary: after {technique}, {share} of the values are still within 1%"
    assert any(problem.startswith(expected) for problem in protection.problems)


@pytest.mark.parametrize(
    ("technique", "params"),
    [("round_numeric", {"base": 250}), ("bin_numeric", {"bins": 5}), ("gaussian_noise", {})],
)
def test_values_a_reader_cannot_see_can_be_anonymized(technique, params):
    assert _treat_salaries(technique, **params).level is ProtectionLevel.ANONYMIZED


def test_salaries_stored_as_text_are_compared_too():
    people = pd.DataFrame({"salary": _salaries().astype(str)})
    assert _treat(people, "top_bottom_code").level is ProtectionLevel.AT_RISK


@pytest.mark.parametrize("people", [45, 2_000])
@pytest.mark.parametrize(
    ("technique", "params"), [("top_bottom_code", {}), ("round_numeric", {"base": 1})]
)
def test_monthly_rows_of_one_person_do_not_make_a_salary_common(people, technique, params):
    monthly = pd.DataFrame({"salary": np.repeat(_salaries().to_numpy()[:people], 12)})
    problems = _treat(monthly, technique, **params).problems
    assert any("of the values are still within 1%" in problem for problem in problems)


def test_noise_from_a_seed_alone_is_not_anonymized():
    people = pd.DataFrame({"salary": _salaries()})
    protection = _treat(people, "gaussian_noise", secret_key=None)
    assert protection.level is ProtectionLevel.AT_RISK
    assert "anyone who guesses the seed can undo it" in protection.problems[0]


def _treat_ages(people: pd.DataFrame, entity_column: str) -> list[str]:
    action = ColumnAction(column="age", technique="top_bottom_code")
    plan = AnonymizationPlan(fidelity="statistical", actions=[action], entity_column=entity_column)
    problems = Anonymizer(seed=1).apply(people, plan).protection.problems
    return [problem for problem in problems if "still within 1%" in problem]


def test_a_value_many_people_share_does_not_count_as_readable():
    ages = np.repeat(np.arange(20, 60), 50)
    people = pd.DataFrame({"person": np.arange(len(ages)), "age": ages})
    assert _treat_ages(people, entity_column="person") == []


def test_a_value_one_person_repeats_still_counts_as_readable():
    ages = np.repeat(np.arange(20, 60), 50)
    people = pd.DataFrame({"person": ages, "age": ages})
    assert len(_treat_ages(people, entity_column="person")) == 1


def test_values_that_moved_to_other_rows_do_not_count_as_readable():
    assert not any("still within" in problem for problem in _treat_salaries("shuffle").problems)


def test_a_quasi_identifier_is_left_to_the_count_of_rows_that_share_it():
    places = pd.DataFrame({"latitude": np.repeat([-23.51, -23.62, -22.91, -19.92], 50)})
    plan = AnonymizationPlan(
        fidelity="privacy",
        actions=[
            ColumnAction(column="latitude", technique="round_numeric", params={"decimals": 1})
        ],
        quasi_identifiers=["latitude"],
    )
    assert Anonymizer(seed=1).apply(places, plan).protection.level is ProtectionLevel.ANONYMIZED


def test_rounded_columns_are_also_checked_together():
    protection = _round(250, ("salary", "bonus"))
    assert protection.level is ProtectionLevel.AT_RISK
    assert not any(issue.startswith(("salary:", "bonus:")) for issue in protection.problems)
