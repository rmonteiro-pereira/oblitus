# Recompute statement totals from released leaves

## Decision

Use a table-level anonymization option for a rooted forest of ledger lines. Validate the
parent links and calculate totals in dependency order. Draw one scale per table or
statement group and independent noise for each leaf. A collision with any original amount
rejects the entire draw, including its derived totals.

## Alternatives

- A column technique could perturb and scale amounts independently. Totals would need a separate
  pass and the two settings could get out of sync.
- Perturbing all amounts together and reconciling them against the hierarchy would let the
  original totals influence the published amounts. Bottom-up summation makes each original
  total irrelevant to the result except when checking for accidental equality.

## Checks on the release

Leaf noise that is negligible next to the scale leaves every line at one multiple of its
original, so the secret scale alone would hide nothing from someone who knows one line. The
protection check evaluates every complete statement while original and released amounts are
aligned, without sampling. For each usable known line (nonzero original and release), it
estimates every other original by dividing out that line's released-to-original ratio.
Recovery means a signed error within 1% or within half the statement's monetary unit. The unit
follows the original decimal precision, never finer than cents; integer amounts use unit 1.
A total with a single child equals it apart from its sign, so a known line also recovers every
line that such links make equal to it, even when its amount is zero and gives no ratio.
The worst known line determines the share, excluding itself. Any statement with at least
half of its other lines recovered is reported as a problem. In particular, a total
and its only matching leaf always fail this check.

Each target line defines an interval of inverse ratios that recover it. Sorting the known
inverse ratios and accumulating interval counts finds the worst anchor in O(n log n) time
and O(n) memory per statement, including negative values and estimates exactly at the tolerance. The report
includes the worst recovered share and number of flagged statements, without original
amounts or ratios.

The plan also requires `relative_scale` of at least `0.001`. Statement invariants (anonymization
only, a throwaway key) are checked again when a plan runs, because the plan model can be edited
after loading. Execution uses the validated copy, including normalized enum values assigned as
strings.

A second problem is reported for every statement, whatever its noise: the secret scale cancels
from the proportions between lines, so someone who holds another statement of the same company can
recognise it. Measuring that on the release itself was considered and rejected. Matching each
released statement to its own original misses companies with several periods, a few distinctive
companies among many alike, small lines drowned in absolute noise, and charts that differ between
companies. A low number would then promise more than it proves.

## The default strength

`relative_scale` stays at `0.5`. No strength up to `0.5` hides which company a full statement
belongs to, so the default is chosen for what it does change: how many amounts someone who knows
five lines gets within 10%, against how far the operating margin moves. Averages of six sets of 60
invented companies whose proportions differ a lot (`benchmarks/statement_tradeoff.py`):

| `relative_scale` | Amounts within 10% | Margin moved (median) | Profit or loss changed side |
|---|---|---|---|
| 0.1 | 62% | 2.6 pp | 4% |
| 0.2 | 34% | 5.3 pp | 9% |
| 0.3 | 23% | 8.1 pp | 16% |
| 0.5 | 14% | 13.7 pp | 21% |
| 1.0 | 7% | 27.8 pp | 31% |

Someone who does not choose a strength has not said that the margin matters, and the option exists
to hide amounts, so the default keeps them hidden. `0.2` suits a reader who needs the margin and
accepts that about a third of the amounts can be estimated. Making the choice mandatory was
rejected: it would break existing plans and would not make any strength safe.

## Consequences

The ledger columns needed for the hierarchy and collision check are collected into memory.
Narwhals expressions apply the leaf noise on each engine, and the released amounts are
joined back by row identity. Applying the scale in memory keeps the factor and the key used
to draw it out of the database query. The step needs the whole file because a child or an
original amount can occur in any chunk. Relative shares may still disclose information when
a recipient knows a true line amount.
