"""Release hierarchical ledger amounts using a fresh scale and consistent signed totals."""

import math
from collections import defaultdict
from dataclasses import dataclass, replace
from graphlib import CycleError, TopologicalSorter
from typing import Any

import narwhals as nw

from oblitus.engines import add_keyed_uniforms, collect
from oblitus.errors import PlanError
from oblitus.evaluation.statement_recognition import recognised_statements
from oblitus.evaluation.statement_utility import StatementUtility, measure_statement_utility
from oblitus.plan import StatementTotals
from oblitus.statement_proportionality import known_line_recovery
from oblitus.table import Table
from oblitus.techniques.context import TechniqueContext
from oblitus.techniques.numeric_expressions import as_number, standard_normal

_ROW = "__da_statement_row"
_SEED = "__da_statement_seed"
_GROUP = "__da_statement_group"
_LINE = "__da_statement_line"
_PARENT = "__da_statement_parent"
_SIGN = "__da_statement_sign"
_VALUE = "__da_statement_value"
_UNIFORMS = tuple(f"__da_statement_uniform_{index}" for index in range(4))
_MAX_DRAWS = 16


@dataclass(frozen=True, slots=True)
class _Line:
    identity: Any
    group: Any
    code: Any
    parent: Any
    sign: int
    amount: Any

    @property
    def key(self) -> tuple[Any, Any]:
        return self.group, self.code


@dataclass(frozen=True, slots=True)
class _Hierarchy:
    lines: dict[Any, _Line]
    children: dict[Any, list[Any]]
    order: list[Any]
    roots: dict[Any, Any]


def release_statement(
    table: Table, spec: StatementTotals, context: TechniqueContext, *, scope: str = ""
) -> StatementUtility:
    """Replace the ledger amount column and measure its relative fidelity."""
    if not table.dtype(spec.amount).is_numeric():
        raise PlanError(f"statement_totals needs a numeric amount column {spec.amount!r}")
    hierarchy = _read_hierarchy(table, spec)
    if not hierarchy.lines:
        table.replace(spec.amount, as_number(spec.amount))
        return StatementUtility(
            worst_known_line_recovered_share=0.0,
            flagged_statements=0,
            recognised_statements_share=0.0,
        )
    # Check equality at the released precision so a decimal and its float cannot match on disk.
    original = {key: float(line.amount) for key, line in hierarchy.lines.items()}
    original_amounts = set(original.values())
    for attempt in range(_MAX_DRAWS):
        purpose = f"statement:{scope!r}:{attempt}"
        values = _draw_leaves(table, spec, hierarchy, context, purpose)
        try:
            _sum_totals(hierarchy, values)
        except (OverflowError, ValueError):
            continue
        if not all(math.isfinite(value) for value in values.values()):
            continue
        if original_amounts.isdisjoint(values.values()):
            output = table.lookup(table.row_identity, values, nw.Float64)
            table.replace(spec.amount, output)
            groups = {key: line.group for key, line in hierarchy.lines.items()}
            recovery, flagged = known_line_recovery(
                {key: line.amount for key, line in hierarchy.lines.items()},
                values,
                groups,
                _equal_lines(hierarchy),
            )
            return replace(
                measure_statement_utility(original, values, hierarchy.roots, groups),
                worst_known_line_recovered_share=recovery,
                flagged_statements=flagged,
                recognised_statements_share=_recognised_by_leaves(hierarchy, original, values),
            )
    raise PlanError(
        f"{spec.amount}: could not draw finite statement amounts different from all original values"
    )


def _recognised_by_leaves(
    hierarchy: _Hierarchy, original: dict[Any, float], released: dict[Any, float]
) -> float | None:
    """Compare leaves only: totals repeat what their children already say."""
    leaves = {key: line for key, line in hierarchy.lines.items() if key not in hierarchy.children}
    return recognised_statements(
        original,
        released,
        {key: line.code for key, line in leaves.items()},
        {key: line.group for key, line in leaves.items()},
    )


def _equal_lines(hierarchy: _Hierarchy) -> dict[Any, Any]:
    """Label each line with the topmost line it must equal: a total with one child equals it."""
    labels = {key: key for key in hierarchy.lines}
    for key in reversed(hierarchy.order):
        children = hierarchy.children.get(key, [])
        if len(children) == 1:
            labels[children[0]] = labels[key]
    return labels


def _read_hierarchy(table: Table, spec: StatementTotals) -> _Hierarchy:
    group = nw.col(spec.by) if spec.by is not None else nw.lit(0)
    sign = nw.col(spec.sign) if spec.sign is not None else nw.lit(1)
    selected = table.frame.select(
        nw.col(table.row_identity).alias(_ROW),
        group.alias(_GROUP),
        nw.col(spec.line).alias(_LINE),
        nw.col(spec.parent).alias(_PARENT),
        sign.alias(_SIGN),
        nw.col(spec.amount).alias(_VALUE),
    )
    lines: dict[Any, _Line] = {}
    identities: dict[tuple[Any, Any], Any] = {}
    for row in collect(selected).iter_rows():
        line = _Line(*row)
        _validate_line(line, spec)
        if line.key in identities:
            raise PlanError(f"{spec.line}: statement line IDs must be unique within each statement")
        lines[line.identity] = line
        identities[line.key] = line.identity
    return _build_hierarchy(lines, identities, spec)


def _validate_line(line: _Line, spec: StatementTotals) -> None:
    if type(line.code) not in (int, str):
        raise PlanError(f"{spec.line}: statement line IDs must be present integers or strings")
    if type(line.group) not in (int, str):
        raise PlanError(f"{spec.by}: statement groups must be present integers or strings")
    if line.parent is not None and not _valid_parent(line.parent, line.code):
        raise PlanError(f"{spec.parent}: parent IDs must use the same type as line IDs")
    if line.sign not in (-1, 1):
        raise PlanError(f"{spec.sign}: statement signs must be +1 or -1")
    if line.amount is None or not math.isfinite(line.amount):
        raise PlanError(f"{spec.amount}: statement amounts must be present and finite")


def _valid_parent(parent: Any, code: Any) -> bool:
    # pandas represents a nullable integer column as floats unless given a nullable dtype.
    if type(code) is int and type(parent) is float:
        return parent.is_integer() and abs(parent) < 2**53
    return type(parent) is type(code)


def _build_hierarchy(
    lines: dict[Any, _Line], identities: dict[tuple[Any, Any], Any], spec: StatementTotals
) -> _Hierarchy:
    children: dict[Any, list[Any]] = defaultdict(list)
    parents: dict[Any, Any] = {}
    for line in lines.values():
        if line.parent is None:
            continue
        parent_key = (line.group, line.parent)
        if parent_key not in identities:
            raise PlanError(f"{spec.parent}: a parent ID does not exist in the same statement")
        parent = identities[parent_key]
        children[parent].append(line.identity)
        parents[line.identity] = parent
    try:
        order = list(
            TopologicalSorter({key: children.get(key, ()) for key in lines}).static_order()
        )
    except CycleError as error:
        raise PlanError(f"{spec.parent}: statement parent links contain a cycle") from error

    roots: dict[Any, Any] = {}
    for key in reversed(order):
        roots[key] = roots[parents[key]] if key in parents else key
    return _Hierarchy(lines, dict(children), order, roots)


def _draw_leaves(
    table: Table,
    spec: StatementTotals,
    hierarchy: _Hierarchy,
    context: TechniqueContext,
    purpose: str,
) -> dict[Any, float]:
    row_identity = table.row_identity
    leaves = table.frame
    if hierarchy.children:
        leaves = leaves.filter(~nw.col(row_identity).is_in(list(hierarchy.children)))
    leaves = leaves.select(
        nw.col(row_identity).alias(_ROW),
        nw.col(table.original_column(table.row_key)).alias(_SEED),
        as_number(spec.amount).alias(_VALUE),
    )
    noisy = add_keyed_uniforms(
        leaves,
        table.engine,
        key=context.choice_key(spec.amount, f"{purpose}:leaf"),
        source=_SEED,
        names=_UNIFORMS,
    )
    relative_first, relative_second, absolute_first, absolute_second = map(nw.col, _UNIFORMS)
    log_noise = standard_normal(relative_first, relative_second) * spec.relative_scale
    absolute_noise = standard_normal(absolute_first, absolute_second) * spec.absolute_scale
    value = nw.col(_VALUE) * log_noise.exp() + absolute_noise
    selected = noisy.select(nw.col(_ROW), value.alias(_VALUE))
    amounts = dict(collect(selected).iter_rows())
    return _scale_leaves(amounts, hierarchy, spec, context, purpose)


def _scale_leaves(
    amounts: dict[Any, float],
    hierarchy: _Hierarchy,
    spec: StatementTotals,
    context: TechniqueContext,
    purpose: str,
) -> dict[Any, float]:
    # Applying the factor here keeps both its value and its seed out of SQL query logs.
    groups = {hierarchy.lines[key].group for key in amounts}
    scales = {}
    for group in groups:
        stream = f"{purpose}:scale"
        if spec.by is not None:
            stream = f"{stream}:{group!r}"
        unit = context.generator(spec.amount, stream).random()
        scales[group] = math.exp((2 * unit - 1) * spec.log_scale)
    return {key: amount * scales[hierarchy.lines[key].group] for key, amount in amounts.items()}


def _sum_totals(hierarchy: _Hierarchy, values: dict[Any, float]) -> None:
    for key in hierarchy.order:
        if key in hierarchy.children:
            values[key] = math.fsum(
                hierarchy.lines[child].sign * values[child] for child in hierarchy.children[key]
            )
