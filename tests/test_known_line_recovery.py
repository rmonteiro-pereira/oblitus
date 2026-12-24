"""Complete statements resist recovery from a recipient's known line."""

import pandas as pd
import pytest

from oblitus import AnonymizationPlan, Anonymizer, ProtectionLevel, StatementTotals


def _plan(*, grouped=False):
    structure = {"line": "Public line code", "parent": "Public hierarchy"}
    if grouped:
        structure["group"] = "Public statement group"
    return AnonymizationPlan(
        fidelity="statistical",
        actions=[],
        shuffle_rows=False,
        structure_columns=structure,
        statement_totals=StatementTotals(
            amount="amount", line="line", parent="parent", by="group" if grouped else None
        ),
    )


def _roots(amounts):
    return pd.DataFrame(
        {"line": [str(index) for index in range(len(amounts))], "parent": None, "amount": amounts}
    )


def _draw(monkeypatch, amounts):
    def draw(table, spec, hierarchy, context, purpose):
        return dict(zip(hierarchy.lines, amounts, strict=True))

    monkeypatch.setattr("oblitus.statement_totals._draw_leaves", draw)


def test_cent_rounding_recovers_small_lines_despite_a_ratio_outlier(monkeypatch):
    amounts = [value / 100 for value in range(10, 30)]
    _draw(monkeypatch, [1.012, *[amount * 10 for amount in amounts[1:]]])
    result = Anonymizer(seed=4).apply(_roots(amounts), _plan())
    assert result.protection.level is ProtectionLevel.AT_RISK
    assert any("worst recovered share 100.0%" in issue for issue in result.protection.problems)
    assert result.utility.statement_totals.flagged_statements == 1


def test_a_small_statement_is_checked_even_above_the_sample_cap(monkeypatch):
    from oblitus.evaluation.aligned_sample import align_sample

    def one_row(original, released, engine, *, key):
        return align_sample(original, released, engine, key=key, max_rows=1)

    monkeypatch.setattr("oblitus.anonymizer.align_sample", one_row)
    source = _roots([100.0, 200.0, 300.0, 400.0, -100.0, -100.0])
    source["group"] = ["large"] * 4 + ["small"] * 2
    source.loc[5, "parent"] = "4"
    # The parent is recomputed from its only child, regardless of the proposed draw.
    _draw(monkeypatch, [1100.0, 3300.0, 7000.0, 13000.0, -730.0, -730.0])
    result = Anonymizer(seed=4).apply(source, _plan(grouped=True))
    assert result.protection.level is ProtectionLevel.AT_RISK
    assert any("one true line" in issue for issue in result.protection.problems)
    assert result.utility.statement_totals.flagged_statements == 1


def test_a_zero_root_is_counted_as_an_unrecovered_other_line(monkeypatch):
    _draw(monkeypatch, [300.0, 600.0, 90.0])
    result = Anonymizer(seed=4).apply(_roots([100, 200, 0]), _plan())
    assert any("worst recovered share 50.0%" in issue for issue in result.protection.problems)
    assert result.utility.statement_totals.worst_known_line_recovered_share == 0.5


@pytest.mark.parametrize("through", ["apply", "apply_many"])
def test_a_plain_string_protection_uses_a_fresh_key(monkeypatch, through):
    monkeypatch.setattr("oblitus.statement_totals.standard_normal", lambda first, second: first * 0)
    plan = _plan()
    plan.protection = "anonymization"
    anonymizer = Anonymizer(seed=4, secret_key=b"synthetic-fixed-key")
    source = _roots([100, 200, 300])

    def apply():
        if through == "apply":
            return anonymizer.apply(source, plan)
        return anonymizer.apply_many({"ledger": source}, {"ledger": plan})["ledger"]

    first = apply()
    second = apply()
    assert first.data["amount"].tolist() != second.data["amount"].tolist()
    assert first.plan.protection.value == "anonymization"


def test_well_perturbed_lines_have_no_recovery_problem(monkeypatch):
    _draw(monkeypatch, [1000.0, 3300.0, 7000.0, 13000.0, 23000.0, 39000.0])
    result = Anonymizer(seed=4).apply(_roots([100, 200, 300, 400, 500, 600]), _plan())
    assert result.utility.statement_totals.flagged_statements == 0
    assert not any("one true line" in issue for issue in result.protection.problems)


def test_l_diversity_groups_by_the_joint_vector_and_the_listed_band():
    from oblitus.plan import JointMicroaggregation

    source = pd.DataFrame(
        {
            "height": [10.0] * 10 + [100.0] * 10,
            "weight": [20.0] * 10 + [200.0] * 10,
            "band": ["a"] * 5 + ["b"] * 5 + ["a"] * 5 + ["b"] * 5,
            "diagnosis": ["x"] * 5 + ["y"] * 5 + ["y"] * 5 + ["x"] * 5,
        }
    )
    plan = AnonymizationPlan(
        fidelity="statistical",
        actions=[],
        quasi_identifiers=["band"],
        sensitive_attributes=["diagnosis"],
        joint_microaggregation=[JointMicroaggregation(columns=["height", "weight"], group_size=5)],
        enforce_l_diversity=True,
        l_target=2,
    )
    result = Anonymizer(seed=4).apply(source, plan)
    assert result.data["band"].isna().all()
    assert result.privacy_after.l_diversity == {"diagnosis": 2}
    assert result.data[["height", "weight"]].notna().all().all()


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ([100, -200, 0], [300.0, -600.0, 0.1], 1.0),
        ([100, -200, 0], [300.0, 600.0, 90.0], 0.0),
        ([0, 0], [7.0, 7.0], 0.0),
        ([2, 3, 5], [0.0, 0.0, 0.0], 0.0),
        ([1e308, 2], [1e-308, 1.0], 0.0),
        ([1e308, 1e307], [1e-300, 1e-301], 1.0),
        ([0.005, 0.015], [0.050, 0.147], 1.0),
        ([1e308, 0.01], [5e307, 3.0], 0.0),
        ([100, 200, 0], [300.0, 600.0, 0.9], 1.0),
        ([100.00, 200.25, 0], [300.0, 600.75, 0.9], 0.5),
        ([-100, -100], [-730.0, -730.0], 1.0),
    ],
)
def test_recovery_counts_signed_values_zeros_and_the_original_unit(before, after, expected):
    from oblitus.statement_proportionality import known_line_recovery

    original = dict(enumerate(before))
    share, flagged = known_line_recovery(
        original, dict(enumerate(after)), dict.fromkeys(original, 0), {key: key for key in original}
    )
    assert share == expected
    assert flagged == (expected >= 0.5)


def _ledger(rows):
    return pd.DataFrame(rows, columns=["line", "parent", "amount"])


@pytest.mark.parametrize(
    ("rows", "leaves", "share"),
    [
        # One known zero gives away both totals above it, although the other leaf has a ratio.
        (
            [
                ("total", None, 100),
                ("upper", "total", 0),
                ("lower", "upper", 0),
                ("zero", "lower", 0),
                ("other", "total", 100),
            ],
            {3: 10.0, 4: 200.0},
            0.5,
        ),
        ([("total", None, 0), ("zero", "total", 0)], {1: 7.0}, 1.0),
    ],
)
def test_a_known_zero_gives_away_the_totals_above_it(monkeypatch, rows, leaves, share):
    def draw(table, spec, hierarchy, context, purpose):
        leaf_keys = [key for key in hierarchy.lines if key not in hierarchy.children]
        return dict(zip(leaf_keys, leaves.values(), strict=True))

    monkeypatch.setattr("oblitus.statement_totals._draw_leaves", draw)
    result = Anonymizer(seed=4).apply(_ledger(rows), _plan())
    assert result.utility.statement_totals.worst_known_line_recovered_share == share
    assert result.protection.level is ProtectionLevel.AT_RISK
    assert any("one true line" in issue for issue in result.protection.problems)


def test_a_statement_whose_recovery_was_not_measured_is_a_problem():
    from oblitus.evaluation.statement_utility import StatementUtility
    from oblitus.protection import _statement_problems

    for unmeasured in (None, StatementUtility()):
        assert _statement_problems(_plan(), unmeasured) == [
            "amount: recovery from a known line was not measured"
        ]


def test_an_estimate_at_the_tolerance_counts_as_recovered():
    from oblitus.statement_proportionality import known_line_recovery

    original = dict(enumerate([-2.8, 15.4, -5.5, -2.4]))
    released = dict(enumerate([5.6, -31.0, 10.9, 4.7]))
    share, flagged = known_line_recovery(
        original, released, dict.fromkeys(original, 0), {key: key for key in original}
    )
    assert share == 1.0
    assert flagged == 1


def test_interval_counts_match_direct_known_line_attacks():
    import random

    from oblitus.statement_proportionality import _recovered_by_ratio, _tolerance

    generator = random.Random(19)
    for _ in range(100):
        before = [generator.randint(-300, 300) / 1000 for _ in range(25)]
        after = [amount * generator.uniform(8, 12) for amount in before]
        expected = max(
            sum(
                abs(released * before[index] / after[index] - original)
                <= _tolerance(original, 0.01)
                for other, (original, released) in enumerate(zip(before, after, strict=True))
                if other != index
            )
            for index in range(len(before))
            if before[index] != 0 and after[index] != 0
        )
        assert _recovered_by_ratio(before, after, 0.01) == expected
