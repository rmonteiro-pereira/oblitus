import json
import math
from dataclasses import asdict
from decimal import Decimal

import pandas as pd
import pytest
from pydantic import ValidationError

from oblitus import AnonymizationPlan, Anonymizer, PlanError, ProtectionLevel, StatementTotals
from oblitus.cli import main
from oblitus.evaluation.statement_utility import measure_statement_utility
from oblitus.statement_totals import _draw_leaves

_TEST_KEY = b"test-statement-key"


def _anonymizer() -> Anonymizer:
    return Anonymizer(seed=4, throwaway_key_source=lambda: _TEST_KEY)


def test_public_structure_allows_a_noisy_statement_to_reach_anonymized(
    income_statement, statement_plan
):
    anonymizer = _anonymizer()
    without_structure = statement_plan.model_copy(update={"structure_columns": {}})
    risky = anonymizer.apply(income_statement, without_structure)
    assert risky.protection.level is ProtectionLevel.AT_RISK
    assert any("label is released unchanged" in problem for problem in risky.protection.problems)

    result = anonymizer.apply(income_statement, statement_plan)
    assert result.protection.level is ProtectionLevel.ANONYMIZED
    public = list(statement_plan.structure_columns)
    pd.testing.assert_frame_equal(
        result.data.set_index("line").sort_index()[public[1:]],
        income_statement.set_index("line").sort_index()[public[1:]],
    )


def test_statement_amounts_still_fail_the_nearest_value_check_with_tiny_noise(
    income_statement, statement_plan
):
    statement = statement_plan.statement_totals.model_copy(
        update={"relative_scale": 0.0000001, "absolute_scale": 0.0000001, "log_scale": 0.0000001}
    )
    plan = statement_plan.model_copy(update={"statement_totals": statement})
    result = _anonymizer().apply(income_statement, plan)
    assert result.protection.level is ProtectionLevel.AT_RISK
    assert any(
        "amount:" in issue and "nearest value" in issue for issue in result.protection.problems
    )


def test_statement_scale_is_fresh_even_with_the_same_seed_and_user_key(
    monkeypatch, income_statement, statement_plan
):
    def no_leaf_noise(first, second):
        return first * 0 + second * 0

    monkeypatch.setattr("oblitus.statement_totals.standard_normal", no_leaf_noise)
    anonymizer = Anonymizer(seed=4, secret_key=b"test-fixed-user-key")
    factors = []
    for _ in range(2):
        released = anonymizer.apply(income_statement, statement_plan).data.set_index("line")
        leaves = income_statement[~income_statement["line"].isin(income_statement["parent"])]
        ratios = released.loc[leaves["line"], "amount"].to_numpy() / leaves["amount"].to_numpy()
        assert ratios == pytest.approx([ratios[0]] * len(leaves))
        factors.append(ratios[0])
    assert factors[0] != factors[1]


def test_statement_groups_get_independent_scales_and_may_reuse_line_codes(
    monkeypatch, income_statement, statement_plan
):
    monkeypatch.setattr("oblitus.statement_totals.standard_normal", lambda first, second: first * 0)
    grouped = pd.concat(
        [income_statement.assign(entity=group) for group in ("one", "two")], ignore_index=True
    )
    grouped["key"] = grouped["entity"] + grouped["line"]
    statement = statement_plan.statement_totals.model_copy(update={"by": "entity"})
    plan = statement_plan.model_copy(update={"statement_totals": statement, "row_key": "key"})
    released = _anonymizer().apply(grouped, plan).data
    roots = released[released["line"] == "NET"].set_index("entity")
    assert roots.loc["one", "amount"] != roots.loc["two", "amount"]
    for (_, parent), children in released.dropna(subset=["parent"]).groupby(["entity", "parent"]):
        total = released[
            (released["entity"] == children["entity"].iloc[0]) & (released["line"] == parent)
        ]["amount"].item()
        assert total == pytest.approx((children["amount"] * children["sign"]).sum())


@pytest.mark.parametrize("decimal_amounts", [False, True])
def test_a_collision_with_any_original_total_redraws_the_whole_statement(
    monkeypatch, income_statement, statement_plan, decimal_amounts
):
    source = income_statement.copy()
    leaves = source[~source["line"].isin(source["parent"])].index
    noised_leaves = dict.fromkeys(leaves, 0.125)
    if decimal_amounts:
        source["amount"] = source["amount"].map(lambda amount: Decimal(f"{amount:.2f}"))
        source.loc[source["line"] == "REV", "amount"] = Decimal("1.10")
        noised_leaves[leaves[0]] = 1.1
    else:
        # The four equal subtotals cancel at NET. No leaf collides.
        source.loc[source["line"] == "NET", "amount"] = 0.0
    attempts = []

    def collide_once(table, spec, hierarchy, context, purpose):
        attempts.append(purpose)
        if len(attempts) == 1:
            return noised_leaves.copy()
        return _draw_leaves(table, spec, hierarchy, context, purpose)

    monkeypatch.setattr("oblitus.statement_totals._draw_leaves", collide_once)
    result = _anonymizer().apply(source, statement_plan)
    assert len(attempts) == 2
    assert set(result.data["amount"]).isdisjoint(source["amount"].astype(float))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("parent", "NEW", "parent ID does not exist"),
        ("parent", "REV01", "parent links contain a cycle"),
        ("sign", 0, "signs must be"),
        ("amount", float("inf"), "amounts must be present and finite"),
    ],
)
def test_invalid_ledger_data_is_refused(income_statement, statement_plan, column, value, message):
    income_statement.loc[0, column] = value
    with pytest.raises(PlanError, match=message):
        _anonymizer().apply(income_statement, statement_plan)


def test_statement_zero_leaves_receive_noise_and_original_totals_are_unused(
    income_statement, statement_plan
):
    income_statement.loc[income_statement["line"] == "REV01", "amount"] = 0
    changed = income_statement.copy()
    changed.loc[changed["line"] == "REV", "amount"] = 8e15
    original = _anonymizer().apply(income_statement, statement_plan).data.set_index("line")
    revised = _anonymizer().apply(changed, statement_plan).data.set_index("line")
    assert original["amount"].to_dict() == revised["amount"].to_dict()
    assert revised.loc["REV01", "amount"] != 0


def test_structure_columns_keep_their_identifier_and_inference_checks():
    frame = pd.DataFrame({"group": ["A"] * 10 + ["B"] * 10, "category": ["X"] * 10 + ["Y"] * 10})
    plan = AnonymizationPlan(
        fidelity="statistical",
        actions=[],
        structure_columns={"group": "Public group code"},
        quasi_identifiers=["group"],
        sensitive_attributes=["category"],
        k_target=11,
        t_target=0.1,
        enforce_k_anonymity=True,
    )
    result = _anonymizer().apply(frame, plan)
    assert result.privacy_after.k_anonymity == 20
    assert result.privacy_after.l_diversity == {"category": 1}
    assert result.privacy_after.t_closeness == {"category": 0.5}
    assert result.data["group"].value_counts().to_dict() == {"A": 10, "B": 10}
    assert any("guess this value" in issue for issue in result.protection.problems)
    direct_identifier = plan.model_copy(update={"direct_identifiers": ["group"]})
    assert (
        _anonymizer().apply(frame, direct_identifier).protection.level
        is ProtectionLevel.IDENTIFIABLE
    )


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"structure_columns": {"label": " "}}, "requires a column name and a reason"),
        ({"structure_columns": {"amount": "public"}}, "cannot be a structure column"),
        ({"protection": "pseudonymization"}, "requires anonymization"),
        (
            {"actions": [{"column": "label", "technique": "suppress"}]},
            "must be kept unchanged",
        ),
        (
            {"actions": [{"column": "amount", "technique": "round_numeric"}]},
            "cannot also be rewritten",
        ),
    ],
)
def test_plan_rejects_invalid_structure_and_protected_amount_options(
    statement_plan, fields, message
):
    with pytest.raises(ValidationError, match=message):
        AnonymizationPlan.model_validate(statement_plan.model_dump() | fields)


def test_statement_scale_ranges_must_be_finite():
    with pytest.raises(ValidationError, match="finite"):
        StatementTotals(amount="a", line="l", parent="p", absolute_scale=math.inf)


def test_statement_utility_compares_released_shares_and_absolute_size_ranks():
    original = {"root": 100, "a": 30, "b": -10}
    released = {"root": 200, "a": 62.0, "b": -21.5}
    roots = dict.fromkeys(original, "root")
    groups = dict.fromkeys(original, "same")
    utility = measure_statement_utility(original, released, roots, groups)
    assert asdict(utility) == {
        "share_moved_less_than_5_percent": 0.5,
        "share_moved_less_than_10_percent": 1.0,
        "lines_compared_for_share": 2,
        "size_rank_correlation": 1.0,
    }


def test_cli_reports_share_movements_and_size_ranks_and_refuses_chunked_statements(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("oblitus.anonymizer.secrets.token_bytes", lambda _length: _TEST_KEY)
    source = "examples/income_statement.csv"
    output = tmp_path / "release.csv"
    report = tmp_path / "report.json"
    command = [source, "--plan", "examples/plans/income_statement.json", "-o", str(output)]
    assert main(["--seed", "4", "apply", *command, "--report", str(report)]) == 0
    result = json.loads(report.read_text())
    metrics = result["utility"]["statement_totals"]
    assert metrics["lines_compared_for_share"] == 44
    assert (
        0
        <= metrics["share_moved_less_than_5_percent"]
        <= metrics["share_moved_less_than_10_percent"]
    )
    assert -1 <= metrics["size_rank_correlation"] <= 1
    assert result["protection"]["level"] == "anonymized"
    assert main(["apply", *command, "--chunk-rows", "10"]) == 2
