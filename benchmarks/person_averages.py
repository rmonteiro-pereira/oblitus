"""Measure how well averaging one person's released rows gives back their true average.

Run `uv run python -m benchmarks.person_averages`. It releases the invented monthly salaries of
2,000 people with every technique that returns bands or numbers in the original unit, and averages
each person's rows as a reader would. It prints one Markdown row per technique: the share of people
whose average comes within 1% of the true one, after 12 and after 60 months, with the label the
release got.

The salaries are invented, so the numbers compare techniques, not the risk of a real release.
"""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from oblitus import AnonymizationPlan, Anonymizer, ColumnAction
from oblitus.plan import JointMicroaggregation
from oblitus.protection import ProtectionLevel, release_warnings

PEOPLE = 2_000
MONTHS = (12, 60)
CLOSE_AVERAGE = 0.01
# Standard deviation, in log units, of salaries between people and between one person's months.
BETWEEN_PEOPLE = 0.6
BETWEEN_MONTHS = 0.05
JOINT = "joint_microaggregation"
_SECRET_KEY = "person-averages-benchmark-key-0123456789"
_WORKERS = 4


@dataclass(frozen=True, slots=True)
class Treatment:
    """One technique with its settings."""

    technique: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Averages:
    """What averaging gives back from one release, and how the library labelled it."""

    close_share: float
    label: str


TREATMENTS = (
    Treatment("gaussian_noise"),
    Treatment("gaussian_noise", {"by": "person"}),
    Treatment("multiplicative_noise"),
    Treatment("laplace_noise", {"lower": 0, "upper": 20_000}),
    Treatment("round_numeric", {"base": 100}),
    Treatment("round_numeric", {"base": 500}),
    Treatment("round_numeric", {"base": 1_000}),
    Treatment("bin_numeric", {"width": 200}),
    Treatment("bin_numeric", {"width": 500}),
    Treatment("bin_numeric", {"bins": 20}),
    Treatment("bin_numeric", {"bins": 5}),
    Treatment("microaggregate", {"group_size": 5}),
    Treatment("microaggregate", {"group_size": 500}),
    Treatment(JOINT, {"group_size": 5}),
    Treatment("top_bottom_code"),
    Treatment("top_bottom_code", {"lower_quantile": 0.1, "upper_quantile": 0.9}),
    Treatment("rank_swap", {"max_distance_percent": 5.0}),
    Treatment("rank_swap", {"max_distance_percent": 20.0}),
    Treatment("shuffle"),
)


def invented_payroll(months: int, *, people: int = PEOPLE, seed: int = 1) -> pd.DataFrame:
    """Monthly salaries that vary a little around each person's usual one, with a bonus."""
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(people), months)
    usual = rng.lognormal(8, BETWEEN_PEOPLE, people)[person]
    salary = (usual * rng.lognormal(0, BETWEEN_MONTHS, len(person))).round(2)
    return pd.DataFrame({"person": person, "salary": salary, "bonus": (salary * 0.3).round(2)})


def measure_averages(treatment: Treatment, months: int, *, people: int = PEOPLE) -> Averages:
    """Release the payroll and average each person's rows, bands by their middles."""
    payroll = invented_payroll(months, people=people)
    if treatment.technique != JOINT:
        payroll = payroll.drop(columns="bonus")
    release = Anonymizer(secret_key=_SECRET_KEY).apply(payroll, _plan(treatment))
    true = payroll["salary"].groupby(payroll["person"]).mean()
    released = _numbers(release.data["salary"]).groupby(payroll["person"]).mean()
    close = (released - true).abs() <= CLOSE_AVERAGE * true
    return Averages(close_share=float(close.mean()), label=_label(release.protection))


def _plan(treatment: Treatment) -> AnonymizationPlan:
    actions = [ColumnAction(column="person", technique="scramble_categories")]
    joint = []
    if treatment.technique == JOINT:
        joint = [JointMicroaggregation(columns=["salary", "bonus"], **treatment.params)]
    else:
        actions.append(
            ColumnAction(
                column="salary", technique=treatment.technique, params=dict(treatment.params)
            )
        )
    return AnonymizationPlan(
        fidelity="statistical",
        entity_column="person",
        direct_identifiers=["person"],
        actions=actions,
        joint_microaggregation=joint,
        # The rows stay in order only so that this script can compare them with the originals.
        shuffle_rows=False,
    )


def _numbers(released: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(released):
        return released.astype(float)
    ends = released.astype(str).str.extract(r"^\[(.+), (.+)[\])]$").astype(float)
    return ends.mean(axis=1)


def _label(protection: Any) -> str:
    if protection.level is ProtectionLevel.ANONYMIZED and release_warnings(protection):
        return "anonymized, with a warning"
    return protection.level.value


def main() -> None:
    cases = [(treatment, months) for treatment in TREATMENTS for months in MONTHS]
    with ProcessPoolExecutor(max_workers=_WORKERS) as pool:
        measured = list(pool.map(measure_averages, *zip(*cases, strict=True)))
    print("| Technique | 12 months | Label | 60 months | Label |")
    print("|---|---|---|---|---|")
    for position, treatment in enumerate(TREATMENTS):
        year, five_years = measured[position * 2 : position * 2 + 2]
        settings = ", ".join(f"{name}={value}" for name, value in treatment.params.items())
        name = f"`{treatment.technique}`" + (f", {settings}" if settings else "")
        print(
            f"| {name} | {year.close_share:.0%} | {year.label} "
            f"| {five_years.close_share:.0%} | {five_years.label} |"
        )


if __name__ == "__main__":
    main()
