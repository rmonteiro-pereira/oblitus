import numpy as np
import pandas as pd
import pytest

from oblitus import AnonymizationPlan, Anonymizer, ColumnAction, ProtectionLevel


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


def test_rounding_that_many_people_share_can_still_be_anonymized():
    assert _round(100).level is ProtectionLevel.ANONYMIZED


def test_rounded_columns_are_also_checked_together():
    protection = _round(100, ("salary", "bonus"))
    assert protection.level is ProtectionLevel.AT_RISK
    assert not any(issue.startswith(("salary:", "bonus:")) for issue in protection.problems)
