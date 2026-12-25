import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import oblitus.anonymizer
from oblitus import AnonymizationPlan, Anonymizer, ColumnAction, Fidelity, ProtectionLevel
from oblitus.engines import Engine
from oblitus.evaluation.aligned_sample import SampleAccumulator, align_sample
from oblitus.plan import JointMicroaggregation
from oblitus.table import ROW_KEY_COLUMN

KEY = "readable-averages-test-key-0123456789"
PEOPLE = 2_000


def _payroll(months: int | np.ndarray, *, people: int = PEOPLE) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    person = np.repeat(np.arange(people), months)
    usual = rng.lognormal(8, 0.6, people)[person]
    salary = (usual * rng.lognormal(0, 0.05, len(person))).round(2)
    return pd.DataFrame({"person": person, "salary": salary})


def _plan(technique: str = "gaussian_noise", *, entity: str | None = "person", **params):
    return AnonymizationPlan(
        fidelity="statistical",
        entity_column=entity,
        direct_identifiers=["person"],
        actions=[
            ColumnAction(column="person", technique="scramble_categories"),
            ColumnAction(column="salary", technique=technique, params=params),
        ],
    )


def _protection(table: pd.DataFrame, plan: AnonymizationPlan):
    return Anonymizer(secret_key=KEY).apply(table, plan).protection


def _average_problems(protection) -> list[str]:
    return [problem for problem in protection.problems if "averaging each person's rows" in problem]


def test_sixty_months_of_noise_per_row_average_back_to_the_salary():
    protection = _protection(_payroll(60), _plan())
    assert protection.level is ProtectionLevel.AT_RISK
    assert len(_average_problems(protection)) == 1


def test_twelve_months_of_light_noise_average_back_to_the_salary():
    protection = _protection(_payroll(12), _plan(relative_scale=0.05))
    assert len(_average_problems(protection)) == 1


@pytest.mark.parametrize("months", [12, 60])
def test_noise_shared_by_a_person_survives_the_average(months):
    protection = _protection(_payroll(months), _plan(by="person"))
    assert protection.level is ProtectionLevel.ANONYMIZED


@pytest.mark.parametrize("months", [12, 60])
def test_the_default_proposal_survives_the_average(months):
    table = _payroll(months).rename(columns={"person": "customer_id"})
    anonymizer = Anonymizer(secret_key=KEY)
    plan = anonymizer.propose(table, fidelity=Fidelity.STATISTICAL)

    assert plan.action_for("salary").params == {"by": "customer_id"}
    assert _average_problems(anonymizer.apply(table, plan).protection) == []


def test_a_few_people_with_many_rows_do_not_hide_among_the_others():
    months = np.ones(PEOPLE, dtype=int)
    months[:1_800] = 2
    months[1_900:] = 60
    [problem] = _average_problems(_protection(_payroll(months), _plan()))
    assert "of the 100 people" in problem


@pytest.mark.parametrize("months", [12, 60])
def test_without_a_person_column_the_release_says_it_was_not_checked(months):
    result = Anonymizer(secret_key=KEY).apply(_payroll(months), _plan(entity=None))
    assert any("names no entity_column" in caveat for caveat in result.protection.caveats)
    assert "warning: salary: the plan names no entity_column" in result.describe()


def test_noise_per_row_below_the_limit_warns_with_the_measured_share():
    result = Anonymizer(secret_key=KEY).apply(_payroll(12), _plan())
    assert result.protection.level is ProtectionLevel.ANONYMIZED
    warning = "warning: salary: people have several rows, and averaging them gives 36% of the 2,000"
    assert warning in result.describe()


def test_noise_shared_by_another_column_still_warns():
    table = _payroll(12).assign(row=lambda rows: np.arange(len(rows)).astype(str))
    plan = _plan(by="row")
    plan.actions.append(ColumnAction(column="row", technique="suppress"))
    result = Anonymizer(secret_key=KEY).apply(table, plan)
    assert "warning: salary: people have several rows" in result.describe()


def test_one_row_per_person_needs_no_warning():
    result = Anonymizer(secret_key=KEY).apply(_payroll(1), _plan())
    assert "warning:" not in result.describe()


def test_noise_shared_by_a_person_needs_no_warning():
    result = Anonymizer(secret_key=KEY).apply(_payroll(12), _plan(by="person"))
    assert "warning:" not in result.describe()


def test_a_value_many_people_share_does_not_count():
    ages = np.repeat(np.tile(np.arange(20, 60), 50), 12)
    table = pd.DataFrame({"person": np.repeat(np.arange(PEOPLE), 12), "salary": ages})
    assert _average_problems(_protection(table, _plan("top_bottom_code"))) == []


def test_one_known_row_narrows_the_others_only_a_little():
    table = _payroll(12).assign(row=lambda rows: np.arange(len(rows)))
    plan = _plan(by="person", preserve_variance=False).model_copy(
        update={"structure_columns": {"row": "row number"}}
    )
    released = Anonymizer(secret_key=KEY).apply(table, plan).data.sort_values("row")
    noise = (released["salary"].to_numpy() - table["salary"].to_numpy()).reshape(PEOPLE, 12)
    expected = 0.1 * table["salary"].std(ddof=0)

    assert np.std(noise) == pytest.approx(expected, rel=0.05)
    assert np.std(noise.mean(axis=1)) > 0.7 * expected
    # The best guess of the shared part is half of the known row's noise, which leaves the
    # square root of three quarters of the noise on every other row.
    left = noise[:, 1:] - noise[:, :1] / 2
    assert np.std(left) == pytest.approx(np.sqrt(0.75) * expected, rel=0.05)


@pytest.mark.parametrize(
    ("months", "params"),
    [(12, {"width": 200}), (60, {"width": 200}), (60, {"width": 500}), (12, {"bins": 20})],
)
def test_the_middles_of_narrow_bands_average_back_to_the_salary(months, params):
    assert (
        len(_average_problems(_protection(_payroll(months), _plan("bin_numeric", **params)))) == 1
    )


@pytest.mark.parametrize("months", [12, 60])
def test_quintile_bands_survive_the_average(months):
    protection = _protection(_payroll(months), _plan("bin_numeric", bins=5))
    assert _average_problems(protection) == []


def test_bands_below_the_limit_warn_with_the_measured_share():
    result = Anonymizer(secret_key=KEY).apply(_payroll(12), _plan("bin_numeric", width=500))
    assert "warning: salary: people have several rows" in result.describe()


def test_joint_microaggregation_is_checked_too():
    table = _payroll(12).assign(bonus=lambda rows: rows["salary"] * 0.3 + 100)
    plan = _plan().model_copy(
        update={
            "actions": [ColumnAction(column="person", technique="scramble_categories")],
            "joint_microaggregation": [
                JointMicroaggregation(columns=["salary", "bonus"], group_size=5)
            ],
        }
    )
    protection = _protection(table, plan)
    assert protection.level is ProtectionLevel.AT_RISK
    assert any("joint microaggregation" in problem for problem in protection.problems)


def test_bands_of_a_quasi_identifier_are_averaged_too():
    plan = _plan("bin_numeric", width=200).model_copy(update={"quasi_identifiers": ["salary"]})
    assert len(_average_problems(_protection(_payroll(12), plan))) == 1


def test_a_quasi_identifier_that_never_changes_is_left_to_k_anonymity():
    table = _payroll(1).loc[lambda rows: rows.index.repeat(12)]
    plan = _plan("bin_numeric", width=200).model_copy(update={"quasi_identifiers": ["salary"]})
    assert _average_problems(_protection(table, plan)) == []


def test_far_swaps_warn_with_the_measured_share():
    plan = _plan("rank_swap", max_distance_percent=20.0)
    result = Anonymizer(secret_key=KEY).apply(_payroll(60), plan)
    assert "warning: salary: people have several rows" in result.describe()


def test_bands_without_a_person_column_say_it_was_not_checked():
    result = Anonymizer(secret_key=KEY).apply(_payroll(12), _plan("bin_numeric", entity=None))
    assert "warning: salary: the plan names no entity_column" in result.describe()


def test_a_share_that_chance_explains_does_not_warn():
    plan = _plan(relative_scale=1.0)
    result = Anonymizer(secret_key=KEY).apply(_payroll(12), plan)
    assert "warning:" not in result.describe()


def test_a_row_without_a_person_still_gets_noise():
    table = _payroll(2).astype({"person": "Int64"})
    table.loc[0, "person"] = pd.NA
    released = Anonymizer(secret_key=KEY).apply(table, _plan(by="person")).data
    assert released["salary"].notna().all()


def test_a_large_table_is_judged_on_all_the_rows_of_the_people_drawn(monkeypatch):
    # Rows drawn one by one would leave about two of each person's sixty, too few to average.
    monkeypatch.setattr(oblitus.anonymizer, "MAX_SAMPLE_ROWS", 4_000)
    monkeypatch.setattr(
        oblitus.anonymizer,
        "align_sample",
        lambda *frames, **options: align_sample(*frames, max_rows=4_000, **options),
    )
    assert len(_average_problems(_protection(_payroll(60), _plan()))) == 1


def test_a_chunked_sample_by_person_matches_the_whole_table():
    table = pl.from_pandas(_payroll(6, people=200)).with_row_index(ROW_KEY_COLUMN)
    whole = align_sample(
        _narwhals(table), _narwhals(table), Engine.POLARS, key=b"k", max_rows=300, by="person"
    )
    chunks = SampleAccumulator(b"k", max_rows=300, by="person")
    for start in range(0, len(table), 100):
        chunk = _narwhals(table[start : start + 100])
        chunks.add(chunk, chunk)

    assert set(chunks.result().original["person"]) == set(whole.original["person"])
    assert (whole.original.groupby("person").size() == 6).all()


def _narwhals(table: pl.DataFrame):
    return nw.from_native(table, eager_only=True)


def _apply_file(tmp_path, anonymizer: Anonymizer):
    source = tmp_path / "payroll.parquet"
    _payroll(60).assign(row=lambda rows: np.arange(len(rows))).to_parquet(source)
    plan = AnonymizationPlan(
        fidelity="statistical",
        entity_column="person",
        direct_identifiers=["person"],
        row_key="row",
        shuffle_rows=False,
        actions=[
            ColumnAction(column="person", technique="suppress"),
            ColumnAction(column="row", technique="suppress"),
            ColumnAction(column="salary", technique="multiplicative_noise"),
        ],
    )
    return anonymizer.apply_file(source, tmp_path / "released.parquet", plan).protection


def test_a_file_released_in_chunks_is_checked_by_person(tmp_path):
    assert len(_average_problems(_apply_file(tmp_path, Anonymizer(secret_key=KEY)))) == 1


def test_a_file_released_in_chunks_reports_a_seed_without_a_key(tmp_path):
    protection = _apply_file(tmp_path, Anonymizer(seed=1))
    assert any("guesses the seed can undo it" in problem for problem in protection.problems)
