import numpy as np
import pandas as pd
import pytest
from faker import Faker

from oblitus.surrogates import SurrogateFactory
from oblitus.table import Table
from oblitus.techniques import TechniqueContext

ROWS = 400


@pytest.fixture
def people() -> pd.DataFrame:
    """A customer table with direct identifiers, quasi-identifiers and a sensitive column."""
    rng = np.random.default_rng(7)
    faker = Faker("pt_BR")
    faker.seed_instance(7)
    ages = rng.integers(18, 80, ROWS)
    birth_dates = pd.Timestamp("2025-06-30") - pd.to_timedelta(ages * 365 + 100, unit="D")
    notes = [
        f"Ligar para {faker.email()} amanhã" if index % 3 == 0 else "sem observações"
        for index in range(ROWS)
    ]
    return pd.DataFrame(
        {
            "customer_id": np.arange(1, ROWS + 1),
            "full_name": [faker.name() for _ in range(ROWS)],
            "email": [faker.email() for _ in range(ROWS)],
            "cpf": [faker.cpf() for _ in range(ROWS)],
            "phone": [faker.cellphone_number() for _ in range(ROWS)],
            "birth_date": birth_dates,
            "age": ages,
            "cep": [faker.postcode() for _ in range(ROWS)],
            "city": rng.choice(["Rio de Janeiro", "São Paulo", "Recife", "Curitiba"], ROWS),
            "gender": rng.choice(["M", "F"], ROWS),
            "salary": (ages * 120 + rng.normal(0, 600, ROWS)).round(2),
            "diagnosis": rng.choice(["J45", "E11", "I10", "none"], ROWS),
            "notes": notes,
            "basket_value": rng.gamma(2.0, 80.0, ROWS).round(2),
        }
    )


@pytest.fixture
def context() -> TechniqueContext:
    return TechniqueContext(
        secret_key=b"test-key",
        surrogates=SurrogateFactory("en_US"),
        randomness_key=b"test-randomness-key",
    )


def run_on_series(function, values: pd.Series, context: TechniqueContext, **params) -> pd.Series:
    """Run a technique function on one pandas column and return the new column."""
    name = "value" if values.name is None else str(values.name)
    table = Table.from_native(values.rename(name).to_frame())
    table.replace(name, function(table, name, context, **params))
    return table.to_native()[name].rename(values.name)


@pytest.fixture
def run():
    """`run(technique_function, values, context, **params)` returns the new column."""
    return run_on_series


@pytest.fixture
def income_statement() -> pd.DataFrame:
    """Three levels of invented accounts with forty leaves and a signed operating result."""
    rng = np.random.default_rng(617)
    rows = []
    sections = {
        "REV": ("Goods revenue", 1, 9_000),
        "SVC": ("Service revenue", 1, 5_000),
        "OPS": ("Operating costs", -1, 3_000),
        "ADM": ("Administrative costs", -1, 1_500),
    }
    for code, (label, sign, median) in sections.items():
        amounts = np.round(rng.lognormal(np.log(median), 0.65, 10), 2)
        rows.append((code, label, "NET", sign, float(amounts.sum())))
        for index, amount in enumerate(amounts, 1):
            rows.append((f"{code}{index:02}", f"{label} account {index}", code, 1, amount))
    net = sum(row[3] * row[4] for row in rows if row[2] == "NET")
    rows.append(("NET", "Operating result", None, 1, net))
    return pd.DataFrame(rows, columns=["line", "label", "parent", "sign", "amount"])


@pytest.fixture
def statement_plan():
    """Publish the invented chart of accounts and replace only its amounts."""
    from oblitus import AnonymizationPlan, StatementTotals

    return AnonymizationPlan(
        fidelity="statistical",
        actions=[],
        row_key="line",
        structure_columns={
            "line": "Public chart code",
            "parent": "Public chart hierarchy",
            "label": "Public account label",
            "sign": "Public summation rule",
        },
        statement_totals=StatementTotals(
            amount="amount", line="line", parent="parent", sign="sign"
        ),
    )
