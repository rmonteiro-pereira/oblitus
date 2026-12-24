"""Decide whether an output is anonymized, pseudonymized or still identifiable.

The checks follow the three criteria of the EDPB's 2026 anonymisation guidelines:
- no record isolation: every quasi-identifier group holds at least k rows, and no
  row is unique across its discrete columns other than the sensitive attributes,
  whose spread l-diversity measures;
- no linkage: no keyed, consistent or reversible technique, and noisy numbers do
  not lead back to their records by nearest value;
- no inference: each group holds at least l distinct sensitive values, no group's sensitive
  distribution lies farther than the plan's t-closeness target (when one is set) from the
  whole table's, no group lets a sensitive value be guessed with high confidence and well
  above its base rate, and no sensitive number left in its original units lets one contributor's
  size be read off a segment it dominates.
Record isolation and fingerprints are counted on the whole released table. The checks that
compare each released value with its original run on an aligned in-memory sample of at
most `MAX_SAMPLE_ROWS` rows.
They are necessary, not sufficient. Whether outside data an attacker holds allows
linkage, and who will receive the output, can only be judged in context; the
caveats say so.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

import narwhals as nw
import numpy as np
import pandas as pd

from oblitus.detection.named_entities import NamedEntityBackend, load_named_entity_backend
from oblitus.detection.patterns import TEXT_RECOGNIZERS
from oblitus.detection.text_entities import holds_entities
from oblitus.engines import WorkingFrame, first_row
from oblitus.evaluation import PrivacyReport
from oblitus.evaluation.aligned_sample import AlignedSample
from oblitus.evaluation.disclosure import joint_linkage_rate, linkage_rate
from oblitus.evaluation.dominance import dominant_segments, keeps_original_units
from oblitus.evaluation.inference import confident_inferences
from oblitus.evaluation.privacy import GROUP_SIZE, group_sizes
from oblitus.evaluation.statement_utility import StatementUtility
from oblitus.identifying_columns import entity_key_columns, fingerprint_columns
from oblitus.plan import AnonymizationPlan, ColumnAction, Protection
from oblitus.techniques import Technique, TechniqueFamily
from oblitus.techniques.rescaling import SHAPE_KEEPING_METHODS

# A column with at most this many distinct values counts as discrete for the
# whole-record uniqueness check; continuous columns make every row unique trivially.
DISCRETE_LIMIT = 50

# A noisy column fails the linkage check when nearest-value matching re-links more
# than one record in k_target: worse odds than k-anonymity already accepts.
_LINKAGE_TOLERANCE = 1e-9

_PERTURBING_FAMILIES = {TechniqueFamily.NOISE, TechniqueFamily.PERTURBATION}

# Shuffling gives each row the value of another, so a line no longer says anything about itself.
_TECHNIQUES_THAT_MOVE_VALUES = {"shuffle"}
_TECHNIQUES_THAT_KEEP_PROPORTIONS = {"normalize", "round_numeric"}

# Exact decimals are stored as objects, so the storage type alone does not say what is a number.
_NUMBER_KINDS = {"integer", "floating", "mixed-integer-float", "decimal"}

# Public columns still name the rows of a table when a few of them repeat a code.
_REPEATED_ROWS_LIMIT = 0.1

# Share of a direct identifier's cells that may coincide with the original by chance,
# such as a random fake email that happens to exist.
_SURVIVING_LIMIT = 0.01

# A released number this close to its original, in relative terms, is still the original to a
# reader. The column fails when at least half of its values are.
_CLOSE_VALUE = 0.01

# In a column that varies little, such as body temperature, everyone is within 1% of everyone
# else, so there the distance is also held to this share of the column's standard deviation.
_CLOSE_SHARE_OF_SPREAD = 0.05
_CLOSE_VALUES_LIMIT = 0.5

# Shuffled values belong to another row, and a randomized response may be a lie by design.
_TECHNIQUES_WITHOUT_A_CLOSE_VALUE = {"shuffle", "randomized_response"}

# The labels `bin_numeric` writes, such as `[20, 30)`.
_BAND_LABEL = r"^\[(.+), (.+)[\])]$"

_CAVEATS = (
    "Columns the detector did not flag were not treated; review the scan.",
    "Free text can hold names and other details the detector does not recognize.",
    "Only the listed quasi-identifiers were counted; others, or outside data an "
    "attacker holds, can still single people out.",
    "These automated checks passed; a contextual assessment of who receives the data "
    "and what they could combine it with is still required.",
)


class ProtectionLevel(StrEnum):
    """What an output turned out to be.

    `anonymized`: no link to people and every check passed. `at_risk`: no link to
    people, but some records can still be singled out or their sensitive values
    inferred. `pseudonymized`: identifiers replaced, but the key holder can re-link
    them. `identifiable`: a direct identifier was left as it was.
    """

    ANONYMIZED = "anonymized"
    AT_RISK = "at_risk"
    PSEUDONYMIZED = "pseudonymized"
    IDENTIFIABLE = "identifiable"


@dataclass(frozen=True, slots=True)
class ProtectionAssessment:
    """The level reached, whether it meets the plan's target, and why not."""

    level: ProtectionLevel
    target: Protection
    reached: bool
    problems: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)


def with_added_exposures(
    assessment: ProtectionAssessment, exposures: list[str]
) -> ProtectionAssessment:
    """The assessment after more record-isolation or inference problems were found.

    A release that was `anonymized` becomes `at_risk`, and loses the caveats that only
    belong to an anonymized release. Other levels keep their level and gain the problems.
    """
    if not exposures:
        return assessment
    level = assessment.level
    if level is ProtectionLevel.ANONYMIZED:
        level = ProtectionLevel.AT_RISK
    if assessment.target is Protection.ANONYMIZATION:
        reached = level is ProtectionLevel.ANONYMIZED
    else:
        reached = level is not ProtectionLevel.IDENTIFIABLE
    caveats = [c for c in assessment.caveats if c not in _CAVEATS]
    return ProtectionAssessment(
        level=level,
        target=assessment.target,
        reached=reached,
        problems=[*assessment.problems, *exposures],
        caveats=caveats,
    )


def linking_actions(plan: AnonymizationPlan, techniques: Mapping[str, Technique]) -> list[str]:
    """Return a description of every action whose output can be tied back to a person."""
    return [
        f"{action.column} uses {action.technique}, which keeps a link to the person"
        for action in plan.actions
        if techniques[action.technique].keeps_link(action.params)
    ]


def assess_protection(
    plan: AnonymizationPlan,
    techniques: Mapping[str, Technique],
    privacy: PrivacyReport,
    sample: AlignedSample,
    released_table: WorkingFrame,
    statement: StatementUtility | None = None,
    *,
    noise_is_public: bool = False,
) -> ProtectionAssessment:
    """Return the protection level an applied plan reached.

    `released_table` is the whole released table, for the checks that count rows.
    `sample` holds the same rows of the original and the released table, for the checks
    that compare values. `noise_is_public` says the random draws came from a seed alone,
    which anyone can try.
    """
    original = sample.original
    released = sample.released
    untreated = _untreated_identifiers(plan, techniques, original, released)
    links = linking_actions(plan, techniques)
    exposures = (
        _exposures(plan, privacy)
        + _isolated_records(plan, released_table)
        + _confident_inferences(plan, released_table)
        + fingerprint_columns(plan, techniques, released_table)
        + entity_key_columns(plan, released_table)
        + _free_text_leftovers(plan)
        + _affine_rescalings(plan)
        + _independent_draws(plan)
        + _relinkable_columns(plan, techniques, original, released)
        + _jointly_relinkable_columns(plan, techniques, original, released)
        + _barely_changed_columns(plan, original, released)
        + (_removable_noise(plan, techniques) if noise_is_public else [])
        + _magnitude_disclosures(plan, original, released)
        + _statement_problems(plan, statement)
        + _recognisable_statement(plan, techniques, original, released)
    )

    if untreated:
        level = ProtectionLevel.IDENTIFIABLE
    elif links:
        level = ProtectionLevel.PSEUDONYMIZED
    elif exposures:
        level = ProtectionLevel.AT_RISK
    else:
        level = ProtectionLevel.ANONYMIZED

    if plan.protection is Protection.ANONYMIZATION:
        reached = level is ProtectionLevel.ANONYMIZED
    else:
        reached = level is not ProtectionLevel.IDENTIFIABLE
    caveats = list(_CAVEATS) if level is ProtectionLevel.ANONYMIZED else []
    caveats += _rescaling_caveats(plan)
    if plan.statement_totals is not None:
        caveats.append(
            "Public account labels link the same lines across releases. Known real amounts "
            "and relative shares can help estimate original totals."
        )
    return ProtectionAssessment(
        level=level,
        target=plan.protection,
        reached=reached,
        problems=untreated + links + exposures,
        caveats=caveats,
    )


def _untreated_identifiers(
    plan: AnonymizationPlan,
    techniques: Mapping[str, Technique],
    original: pd.DataFrame,
    released: pd.DataFrame,
) -> list[str]:
    problems = []
    for column in plan.direct_identifiers:
        action = plan.action_for(column)
        if action is None or not _replaces(action, techniques):
            problems.append(f"{column} is a direct identifier its technique does not replace")
            continue
        if action.technique == "redact_entities":
            backend = _entity_backend(action)
            remaining = _share_still_holding_entities(released[column], backend)
            if remaining > _SURVIVING_LIMIT:
                problems.append(
                    f"{column}: {remaining:.0%} of texts still hold recognizable personal data"
                )
            continue
        surviving = _surviving_share(original[column], released[column])
        if surviving > _SURVIVING_LIMIT:
            problems.append(f"{column}: {surviving:.0%} of identifier values survive unchanged")
    return problems


def _entity_backend(action: ColumnAction) -> NamedEntityBackend | None:
    entity_model = action.params.get("entity_model")
    if entity_model is None:
        return None
    return load_named_entity_backend(entity_model)


def _share_still_holding_entities(texts: pd.Series, backend: NamedEntityBackend | None) -> float:
    present = texts.dropna().astype(str)
    if present.empty:
        return 0.0
    holding = present.map(lambda text: holds_entities(text, TEXT_RECOGNIZERS, backend))
    return float(holding.mean())


def _replaces(action: ColumnAction, techniques: Mapping[str, Technique]) -> bool:
    if action.technique == "redact_entities":
        # Free text is cleaned by labelling what it contains; the check on the
        # released text catches a run limited to some categories.
        return True
    return techniques[action.technique].replaces_identifiers


def _surviving_share(before: pd.Series, after: pd.Series) -> float:
    present = before.notna() & after.notna()
    if not present.any():
        return 0.0
    same = before[present].astype(str) == after[present].astype(str)
    return float(same.mean())


def _counted_noun(entity_column: str | None) -> str:
    """What a count of people is a count of: rows, or distinct values of the entity column."""
    return "rows" if entity_column is None else f"distinct {entity_column} values"


def _exposures(plan: AnonymizationPlan, privacy: PrivacyReport) -> list[str]:
    problems = []
    if privacy.k_anonymity < plan.k_target:
        counted = _counted_noun(plan.entity_column if privacy.counts_entities else None)
        problems.append(
            f"{privacy.rows_below_target} {counted} sit in quasi-identifier groups smaller than "
            f"{plan.k_target} (k-anonymity is {privacy.k_anonymity})"
        )
    for attribute, diversity in privacy.l_diversity.items():
        if diversity < plan.l_target:
            problems.append(
                f"some groups hold only {diversity} distinct value(s) of {attribute}, "
                f"below the l-diversity target of {plan.l_target}"
            )
    if plan.t_target is not None:
        for attribute, distance in privacy.t_closeness.items():
            if distance > plan.t_target:
                problems.append(
                    f"some groups differ from the whole table in {attribute} by {distance:.2f}, "
                    f"above the t-closeness target of {plan.t_target:g}"
                )
    return problems


def _confident_inferences(plan: AnonymizationPlan, released: WorkingFrame) -> list[str]:
    if plan.protection is not Protection.ANONYMIZATION:
        return []
    findings = confident_inferences(
        released,
        plan.released_quasi_identifiers,
        plan.sensitive_attributes,
        confidence=plan.inference_confidence,
        gain=plan.inference_gain,
        discrete_limit=DISCRETE_LIMIT,
        entity_column=plan.entity_column,
    )
    return [
        f"{finding.attribute}: in {_describe_group(finding.group)} "
        f"({finding.group_rows} rows), {finding.group_share:.0%} have {finding.value!r}, "
        f"against {finding.table_share:.0%} in the whole table; {finding.exposed_groups} "
        "group(s) let an attacker guess this value with high confidence. Set t_target, "
        "generalize the quasi-identifiers further, or merge these groups"
        for finding in findings
    ]


def _describe_group(group: Mapping[str, object]) -> str:
    return ", ".join(f"{column} = {value!r}" for column, value in group.items())


def _magnitude_disclosures(
    plan: AnonymizationPlan, original: pd.DataFrame, released: pd.DataFrame
) -> list[str]:
    contributors = _contributors(plan, original)
    groupings = [
        column
        for column in plan.quasi_identifiers
        if released[column].nunique(dropna=False) <= DISCRETE_LIMIT
    ]
    problems = []
    for attribute in plan.sensitive_attributes:
        if not pd.api.types.is_numeric_dtype(original[attribute]):
            continue
        if not keeps_original_units(original[attribute], released[attribute]):
            continue
        for grouping in groupings:
            for segment in dominant_segments(
                original[attribute],
                released[grouping],
                contributors,
                group_column=grouping,
            ):
                problems.append(
                    f"{attribute} keeps its original units, and in {grouping} = "
                    f"{segment.group!r} one contributor holds {segment.largest_share:.0%} "
                    f"of the total ({segment.rule}); normalize it or merge segments"
                )
    return problems


def _contributors(plan: AnonymizationPlan, original: pd.DataFrame) -> pd.Series:
    if plan.entity_column is not None:
        return original[plan.entity_column]
    return pd.Series(original.index, index=original.index)


def _affinely_rescaled_columns(plan: AnonymizationPlan) -> list[str]:
    # The method and the grouping decide the arithmetic; allow_shape_change only permits it.
    return [
        action.column
        for action in plan.actions
        if action.technique == "normalize"
        and action.params.get("method", "robust") in SHAPE_KEEPING_METHODS
        and action.params.get("by") is None
    ]


def _affine_rescalings(plan: AnonymizationPlan) -> list[str]:
    # Shift and scale are two unknowns. Two true values, or one true value and the true total,
    # solve them and give back every record, so no anonymization claim survives that.
    affine = _affinely_rescaled_columns(plan)
    if not affine or plan.protection is not Protection.ANONYMIZATION:
        return []
    return [
        f"{', '.join(affine)} were only shifted and scaled: anyone who knows two true values, "
        "or one true value and the true total, can undo the scale and recover every record; "
        "use normalize grouped by the entity with allow_shape_change, or rank"
    ]


def _rescaling_caveats(plan: AnonymizationPlan) -> list[str]:
    affine = _affinely_rescaled_columns(plan)
    if not affine or plan.protection is Protection.ANONYMIZATION:
        return []
    return [
        f"{', '.join(affine)} were shifted and scaled: anyone who knows the true value of "
        "two records can undo the scale. Group by entity with allow_shape_change to "
        "remove that risk."
    ]


def _isolated_records(plan: AnonymizationPlan, released: WorkingFrame) -> list[str]:
    names = released.collect_schema().names()
    removed = {*plan.direct_identifiers, *plan.sensitive_attributes, *plan.structure_columns}
    if plan.statement_totals is not None:
        removed.add(plan.statement_totals.amount)
    entity = plan.entity_column if plan.entity_column in names else None
    candidates = [column for column in names if column not in removed and column != entity]
    row_count = first_row(released.select(nw.len().alias("rows")))["rows"]
    if not candidates or row_count == 0:
        return []
    distinct = first_row(released.select(*[nw.col(c).n_unique().alias(c) for c in candidates]))
    discrete = [column for column in candidates if distinct[column] <= DISCRETE_LIMIT]
    microaggregated = [
        column
        for step in plan.joint_microaggregation
        for column in step.columns
        if column in candidates
    ]
    # Microaggregated columns have many distinct values by nature, yet each record's vector over
    # them must still be shared, so they count whatever their number of distinct values.
    quasi = [column for column in plan.quasi_identifiers if column not in plan.structure_columns]
    columns = list(dict.fromkeys([*quasi, *discrete, *microaggregated]))
    columns = [column for column in columns if column in names]
    if not columns:
        return []
    sizes = nw.col(GROUP_SIZE)
    singles = nw.when(sizes == 1).then(1).otherwise(0).sum().alias("unique_rows")
    singled_out = group_sizes(released, columns, entity).select(singles)
    unique_rows = int(first_row(singled_out)["unique_rows"])
    if unique_rows == 0:
        return []
    counted = _counted_noun(entity)
    return [
        f"{unique_rows} {counted} are unique across their discrete columns "
        f"({', '.join(columns)}), so they can be singled out"
    ]


def _relinkable_columns(
    plan: AnonymizationPlan,
    techniques: Mapping[str, Technique],
    original: pd.DataFrame,
    released: pd.DataFrame,
) -> list[str]:
    problems = []
    for column in _perturbed_columns(plan, techniques):
        before = pd.to_numeric(original[column], errors="coerce")
        after = pd.to_numeric(released[column], errors="coerce")
        both = before.notna() & after.notna()
        if both.sum() < 2:
            continue
        rate = linkage_rate(before[both].to_numpy(), after[both].to_numpy())
        limit = 1 / plan.k_target
        if rate > limit + _LINKAGE_TOLERANCE:
            problems.append(
                f"{column}: {rate:.0%} of {int(both.sum()):,} compared values "
                f"lead back to their record by nearest value, more than 1 in {plan.k_target}; "
                "add noise or generalize"
            )
    return problems


def _barely_changed_columns(
    plan: AnonymizationPlan, original: pd.DataFrame, released: pd.DataFrame
) -> list[str]:
    problems = []
    for action in plan.actions:
        column = action.column
        # Rows share a quasi-identifier's value on purpose, and k-anonymity counts how many do.
        if (
            action.technique in _TECHNIQUES_WITHOUT_A_CLOSE_VALUE
            or column in plan.quasi_identifiers
        ):
            continue
        close = _close_value_share(plan, original, column, released[column])
        if close >= _CLOSE_VALUES_LIMIT:
            problems.append(
                f"{column}: after {action.technique}, {close:.0%} of the values are still within "
                f"{_CLOSE_VALUE:.0%} of the original, so a reader sees them almost exactly; "
                "use wider bands or coarser rounding"
            )
    return problems


def _close_value_share(
    plan: AnonymizationPlan, original: pd.DataFrame, column: str, released: pd.Series
) -> float:
    """Share of the present values released almost exactly, not counting ones many people share."""
    before = pd.to_numeric(original[column], errors="coerce").astype(float)
    lowest, highest = _released_range(released)
    present = before.notna() & lowest.notna() & highest.notna()
    if not present.any():
        return 0.0
    farthest = np.maximum((lowest - before).abs(), (highest - before).abs())
    spread = float(before[present].std(ddof=0))
    tolerance = np.minimum(_CLOSE_VALUE * before.abs(), _CLOSE_SHARE_OF_SPREAD * spread)
    close = farthest <= tolerance
    return float((close & ~_shared_by_many(plan, original, before))[present].mean())


def _shared_by_many(
    plan: AnonymizationPlan, original: pd.DataFrame, values: pd.Series
) -> pd.Series:
    """Which rows hold a value that enough different people have, so it points at nobody."""
    if plan.entity_column is None and values.nunique() > DISCRETE_LIMIT:
        # Without an entity column, repeats may be one person's monthly rows. Only a column with
        # few distinct values, such as an age, is common enough to be sure.
        return pd.Series(False, index=values.index)
    people = _contributors(plan, original).groupby(values).nunique()
    return values.map(people) >= plan.k_target


def _released_range(released: pd.Series) -> tuple[pd.Series, pd.Series]:
    """The lowest and highest number each released cell can stand for; a band has two ends."""
    if pd.api.types.infer_dtype(released, skipna=True) in _NUMBER_KINDS:
        number = pd.to_numeric(released, errors="coerce").astype(float)
        return number, number
    ends = released.astype("string").str.extract(_BAND_LABEL)
    number = pd.to_numeric(released.astype("string"), errors="coerce").astype(float)
    lowest = pd.to_numeric(ends[0], errors="coerce").astype(float).fillna(number)
    highest = pd.to_numeric(ends[1], errors="coerce").astype(float).fillna(number)
    return lowest, highest


def _removable_noise(plan: AnonymizationPlan, techniques: Mapping[str, Technique]) -> list[str]:
    return [
        f"{action.column}: {action.technique} was drawn from a seed without a secret key, so "
        "anyone who guesses the seed can undo it; set a secret key or leave the seed out"
        for action in plan.actions
        if techniques[action.technique].family in _PERTURBING_FAMILIES
    ]


def _perturbed_columns(plan: AnonymizationPlan, techniques: Mapping[str, Technique]) -> list[str]:
    columns = [
        action.column
        for action in plan.actions
        # A lightly rounded value is still the nearest one to its original.
        if techniques[action.technique].family in _PERTURBING_FAMILIES
        or action.technique == "round_numeric"
    ]
    if plan.statement_totals is not None:
        columns.append(plan.statement_totals.amount)
    return columns


def _jointly_relinkable_columns(
    plan: AnonymizationPlan,
    techniques: Mapping[str, Technique],
    original: pd.DataFrame,
    released: pd.DataFrame,
) -> list[str]:
    """Check the perturbed numeric columns together, as one vector per record.

    Each column can pass the check on its own while the three or four of them, taken as a
    point in space, still lead to a single record. An attacker holding the originals matches
    each released vector to its nearest original vector.
    """
    columns = [
        column
        for column in _perturbed_columns(plan, techniques)
        if pd.api.types.is_numeric_dtype(original[column])
        and pd.api.types.is_numeric_dtype(released[column])
    ]
    if len(columns) < 2:
        return []
    before = original[columns].apply(pd.to_numeric, errors="coerce")
    after = released[columns].apply(pd.to_numeric, errors="coerce")
    both = before.notna().all(axis=1) & after.notna().all(axis=1)
    if both.sum() < 2:
        return []
    rate = joint_linkage_rate(before[both].to_numpy(), after[both].to_numpy())
    if rate <= 1 / plan.k_target + _LINKAGE_TOLERANCE:
        return []
    return [
        f"{', '.join(columns)}: {rate:.0%} of records lead back to their original by nearest "
        f"standardized vector over these columns together, more than 1 in {plan.k_target}; "
        "add noise, generalize, or perturb fewer of them"
    ]


def _free_text_leftovers(plan: AnonymizationPlan) -> list[str]:
    # Patterns cannot find a name written into a sentence, and a model can miss one, so a
    # cleaned text column is never proven free of personal data.
    problems = []
    for action in plan.actions:
        if action.technique != "redact_entities":
            continue
        if action.params.get("entity_model") is None:
            problems.append(
                f"{action.column}: redact_entities labels emails, document numbers and phones, "
                "but names and other free-text details may remain, and no list finds every "
                "name; drop the column (suppress) or review its text before release"
            )
        else:
            problems.append(
                f"{action.column}: redact_entities also uses a model for names and addresses, "
                "but a model can miss some; drop the column (suppress) or review its text "
                "before release"
            )
    return problems


def _independent_draws(plan: AnonymizationPlan) -> list[str]:
    # One person's rows each get their own draw, and a majority vote over them recovers
    # the true value.
    if plan.entity_column is None:
        return []
    return [
        f"{action.column}: randomized_response draws again for every row of an entity, so "
        f"averaging a person's rows recovers the true value; set by={plan.entity_column!r}"
        for action in plan.actions
        if action.technique == "randomized_response" and "by" not in action.params
    ]


def _recognisable_statement(
    plan: AnonymizationPlan,
    techniques: Mapping[str, Technique],
    original: pd.DataFrame,
    released: pd.DataFrame,
) -> list[str]:
    # A secret factor cancels from every ratio, and no measure of one release can show what an
    # outsider holds, so this applies whatever the noise.
    if plan.statement_totals is not None:
        return [
            f"{plan.statement_totals.amount}: the proportions between lines can reveal the company "
            "to someone who holds another of its statements; publish fewer lines, or synthetic "
            "statements"
        ]
    if not _public_columns_name_the_rows(plan, released):
        return []
    return [
        f"{column}: the public columns say what each row is, so the proportions between its values "
        "can reveal whose they are to someone who holds a similar table, such as another statement "
        "of the same company; publish fewer rows, or synthetic data"
        for column in _values_kept_on_their_row(plan, techniques, original)
    ]


def _public_columns_name_the_rows(plan: AnonymizationPlan, released: pd.DataFrame) -> bool:
    """Whether the public columns say what nearly every row is, as a chart of accounts does."""
    public = [column for column in plan.structure_columns if column in released.columns]
    if not public:
        return False
    # Separator lines have no code, and a subtotal may repeat one.
    named = released[public].dropna(how="all")
    repeated = named.duplicated(keep=False)
    return len(named) > 1 and bool(repeated.mean() <= _REPEATED_ROWS_LIMIT)


def _values_kept_on_their_row(
    plan: AnonymizationPlan, techniques: Mapping[str, Technique], original: pd.DataFrame
) -> list[str]:
    """Numeric columns whose released value still follows the value of the same row."""
    return [
        action.column
        for action in plan.actions
        if action.technique not in _TECHNIQUES_THAT_MOVE_VALUES
        and (
            techniques[action.technique].family in _PERTURBING_FAMILIES
            or action.technique in _TECHNIQUES_THAT_KEEP_PROPORTIONS
        )
        and pd.api.types.infer_dtype(original[action.column], skipna=True) in _NUMBER_KINDS
    ]


def _statement_problems(plan: AnonymizationPlan, statement: StatementUtility | None) -> list[str]:
    if plan.statement_totals is None:
        return []
    if (
        statement is None
        or statement.flagged_statements is None
        or statement.worst_known_line_recovered_share is None
    ):
        return [f"{plan.statement_totals.amount}: recovery from a known line was not measured"]
    if not statement.flagged_statements:
        return []
    return [
        f"{plan.statement_totals.amount}: in {statement.flagged_statements} statement(s) "
        "one true line can recover at least half the other lines within 1% or half a "
        f"monetary unit: worst recovered share {statement.worst_known_line_recovered_share:.1%}; "
        "raise relative_scale or absolute_scale"
    ]
