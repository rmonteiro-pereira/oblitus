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

## Consequences

The ledger columns needed for the hierarchy and collision check are collected into memory.
Narwhals expressions apply the leaf noise on each engine, and the released amounts are
joined back by row identity. Applying the scale in memory keeps the factor and the key used
to draw it out of the database query. The step needs the whole file because a child or an
original amount can occur in any chunk. Relative shares may still disclose information when
a recipient knows a true line amount.
