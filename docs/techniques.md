# Techniques

`oblitus techniques` prints this list from the code.

| Technique | Family | Reversible | Keeps a link | Effect on statistics | Column kinds | Parameters | What it does |
|---|---|---|---|---|---|---|---|
| `keep` | keep | no | no | preserves relationships | any | — | Leave unchanged. |
| `redact` | masking | no | no | distorts | any | `replacement` | Replace with a constant. |
| `suppress` | masking | no | no | distorts | any | — | Replace with missing. |
| `partial_mask` | masking | no | no | distorts | category, integer, text | `keep_first`, `keep_last`, `mask_char` | Hide all but the first or last characters, keeping separators. |
| `redact_entities` | masking | no | no | distorts | category, text | `categories` | Replace emails, documents and phones inside free text with labels. Text is normalized first (zero-width characters, look-alike letters and digits, `[at]` and `[dot]`, document numbers split by spaces or punctuation, phones split by number words). Names stay. |
| `keyed_hash` | pseudonymization | no | yes | preserves relationships | any | `length`, `prefix`, `algorithm` | Replace with a keyed HMAC digest (SHA-2, SHA-3 or BLAKE2); consistent per key. `length` is 16 to 128 hex characters. |
| `tokenize` | pseudonymization | yes, with the vault | yes | preserves relationships | any | `prefix`, `length`, `preserve_format`, `namespace` | Replace with a random token from `os.urandom`; the token and value pairs live in a vault you pass to `apply` and `reveal`. Equal values get equal tokens from one vault. `preserve_format` keeps length, digits, letters and separators (`length` is then ignored). |
| `scramble_categories` | pseudonymization | no | only with `keyed: true` | preserves relationships | any | `prefix`, `min_count`, `min_entities`, `by`, `keyed` | Replace labels with opaque codes in random order; labels with fewer than `min_count` rows, or held by fewer than `min_entities` distinct values of the `by` column, become `<prefix>-OTHER`, which grows with the smallest segments until it meets the same minimums (blank if it cannot). |
| `scramble_characters` | pseudonymization | no | yes | preserves relationships | category, integer, text | — | Replace digits with digits and letters with letters, keeping the format. Uses FF1 per character class, so distinct values stay distinct; runs shorter than 6 digits or 5 letters fall back to a keyed hash. |
| `surrogate` | pseudonymization | no | yes, unless `consistent: false` | preserves relationships | category, integer, text | `category`, `unique`, `consistent` | Replace with a realistic fake; consistent per value, or random per cell. A fake never equals a real value of the column. |
| `argon2_hash` | pseudonymization | no | yes | preserves relationships | any | `time_cost`, `memory_cost`, `parallelism`, `hash_length`, `deterministic` | Replace with a slow, memory-hard Argon2id hash; a keyed salt keeps joins. |
| `bcrypt_hash` | pseudonymization | no | yes | preserves relationships | any | `rounds`, `deterministic` | Replace with a slow bcrypt hash; a keyed salt keeps joins. |
| `encrypt` | encryption | yes | yes | preserves relationships | any | `deterministic` | Reversible AES-SIV token (deterministic) or AES-GCM token (randomized). |
| `format_preserving_encrypt` | encryption | yes | yes | preserves relationships | category, integer, text | `alphabet`, `tweak` | Reversible NIST FF1 encryption that keeps length, format and separators. |
| `bin_numeric` | generalization | no | no | distorts | float, integer | `bins`, `width`, `strategy` | Replace numbers with interval labels. |
| `round_numeric` | generalization | no | no | preserves distribution | float, integer | `decimals`, `base` | Round to decimals or to a multiple of a base. |
| `truncate_date` | generalization | no | no | distorts | datetime | `unit` | Cut dates to the start of their year, month, week or day. |
| `truncate_string` | generalization | no | no | distorts | category, integer, text | `keep`, `pad_char` | Keep only the first characters, such as a postal code's region. |
| `generalize_hierarchy` | generalization | no | no | distorts | boolean, category, integer, text | `hierarchy`, `level` | Replace each value with its stand-in at a level of a hierarchy, such as a postal code's region. See [Generalization hierarchies](#generalization-hierarchies). |
| `top_bottom_code` | generalization | no | no | distorts | float, integer | `lower_quantile`, `upper_quantile`, `lower`, `upper` | Clip outliers to quantile or fixed limits; the mean and spread shrink with the tails (clipping a lognormal at its 1% and 99% quantiles lowered the mean by 5% and the standard deviation by 24%). |
| `suppress_rare` | generalization | no | no | distorts | boolean, category, integer, text | `min_count`, `replacement` | Replace categories seen fewer than a minimum number of times. |
| `gaussian_noise` | noise | no | no | preserves distribution | float, integer | `relative_scale`, `scale`, `preserve_variance`, `by` | Add normal noise, rescaled to keep the mean and standard deviation. With `by`, half of the variance is shared by the rows of one entity, so averaging them does not remove the noise. |
| `laplace_noise` | noise | no | no | distorts | float, integer | `epsilon`, `lower`, `upper` | Clip and add Laplace noise; local differential privacy with fixed bounds. `lower` and `upper` are required. |
| `normalize` | rescaling | no | no | preserves shape | float, integer | `method`, `by`, `order_by`, `allow_shape_change` | Recentre and rescale to hide level and units. `robust` (default), `zscore` and `minmax` keep the shape; `index`, `rank`, `log_ratio`, `growth` and any `by` need `allow_shape_change`. |
| `multiplicative_noise` | noise | no | no | distorts | float, integer | `relative_scale` | Multiply by a random factor near 1; suits amounts, but widens the spread (a relative scale of 0.5 raised the standard deviation of a lognormal by 19%) and weakens correlations with other columns. |
| `date_shift` | noise | no | no | preserves distribution | datetime | `max_days`, `by`, `stream` | Move each date by a random number of days; with `by`, every row of one entity moves by the same offset. Offsets are keyed on the column's name, or on `stream` when given, so date columns of different names or tables share offsets per entity. Intervals within an entity are exact, but weekdays, months and years no longer line up with the calendar: a weekday or a December share read from the release is noise. |
| `shuffle` | perturbation | no | no | preserves distribution | any | — | Reorder values among rows; exact distribution, no link to other columns. |
| `rank_swap` | perturbation | no | no | preserves distribution | datetime, float, integer | `max_distance_percent` | Swap values with near neighbours in rank; exact distribution. |
| `microaggregate` | perturbation | no | no | preserves distribution | float, integer | `group_size` | Replace values with the mean of groups of at least k; exact mean, so someone who knows the other values of a group can subtract them to get the last one. |
| `randomized_response` | perturbation | no | no | distorts | boolean, category | `keep_probability`, `by` | Randomly replace some categories; deniable, local differential privacy. With `by`, all rows of one entity share one draw, so averaging them reveals nothing. Each value is kept with probability `keep_probability` (p) and otherwise replaced by one of the k categories at random, so the released shares are pulled toward 1/k. Estimate a true share as (released share − (1 − p) / k) / p; associations with other columns shrink by a factor p. |

Numeric techniques compute in 64-bit floating point, so integers above 2^53 (about
9 × 10^15) lose precision when a numeric technique transforms them. Use a key technique
such as `keyed_hash` for very large identifiers. Columns no action changes, and row keys,
come back exactly. For pandas tables, untouched columns come back as the user's own
columns, with their dtype and index.

What the effects mean:

- **preserves relationships**: distinct counts, joins and links to other columns survive.
- **preserves distribution**: the column's own distribution survives, exactly or
  approximately, but links to other columns may weaken.
- **preserves shape**: the values are shifted and scaled, so the distribution's shape,
  the ranking and the correlations survive, but the units and level do not.
- **distorts**: the distribution changes, and analysis has to account for it.

**Keeps a link** means the output can be tied back to the person by the key holder, or by
anyone testing a guess against a published hash. Anonymization plans refuse those
techniques.

## Generalization hierarchies

A hierarchy says how a value becomes coarser, level by level. Level 0 is the value, level 1 the
first stand-in, and the level after the last one is `*`. Write it in one of three forms:

```json
{"levels": [{"Santos": "Baixada", "Bauru": "Interior"}, {"Santos": "SP", "Bauru": "SP"}]}
{"prefix_lengths": [5, 3], "digits_only": true}
{"preset": "cep"}
```

- `levels` holds one mapping per level, each from the original value to its stand-in at that
  level. A value a mapping does not list stays as it is at that level.
- `prefix_lengths` keeps the first characters and stars the rest, from specific to general and
  strictly decreasing. `digits_only` drops separators first.
- `{"preset": "cep"}` is the Brazilian postal code form of the second: `01310-100` becomes
  `01310***`, `013*****`, `01******` and `0*******` by keeping 5, 3, 2 and 1 digits. It needs
  no external data, so it names a delivery area and a region by prefix, not a city or a state.

The `generalize_hierarchy` technique applies one level to a column:
`{"technique": "generalize_hierarchy", "params": {"hierarchy": {"preset": "cep"}, "level": 2}}`.
The plan's `hierarchies` field maps a column to the same definition, for Mondrian to describe a
group of categories (see [protection.md](protection.md#mondrian-generalization)).

## Joint microaggregation

`microaggregate` protects one column at a time. A record's vector over several columns can
still be rare, so the plan's `joint_microaggregation` list groups records by their distance
over several numeric columns at once (the MDAV method) and gives each column its group's mean.
It is a plan step, because a technique sees one column. See
[protection.md](protection.md#joint-microaggregation).

## Hierarchical statements

Use `statement_totals` to publish a ledger with recomputed subtotals and a fresh secret scale.
Run the example from the repository root. It contains invented amounts and an operating
result that adds revenue and subtracts costs.

```bash
oblitus apply examples/income_statement.csv --plan examples/plans/income_statement.json \
  -o released.csv --report report.json
```

In `released.csv`, each total equals the signed sum of its immediate children, up to
floating-point precision. Inspect the printed protection level and the JSON report before
sharing the release. Review the public chart columns and the
[limits of the checks](protection.md#what-the-checks-cannot-catch).

| Setting under `statement_totals` | Meaning |
|---|---|
| `amount` | Column of finite numeric input amounts. The release uses Float64 amounts. |
| `line`, `parent` | One unique line code per statement and its parent code. Use integer or text codes and leave the parent blank for a root. Several roots are allowed. |
| `sign` | Optional column with `1` or `-1` on each row. A root's sign is ignored. Omitting the column adds the amounts as written, including negative amounts. |
| `by` | Optional integer or text group column. Each group has its own hierarchy and secret factor. A row key, when required, must still be unique across the entire input. |
| `relative_scale` | Standard deviation of normal noise in the log of each leaf's multiplicative factor. Default `0.5`, at least `0.001`: with less, every line is its original times the secret factor and one known line gives the rest away. The report lists a problem when one known line recovers at least half the other lines of its statement; see [protection](protection.md). |
| `absolute_scale` | Standard deviation of additive leaf noise in the input units. Default `1.0`. It also perturbs zero leaves and may change signs near zero. |
| `log_scale` | The secret factor is drawn uniformly in log units from `-log_scale` to `+log_scale`, then exponentiated. Default `4.0`. |

The plan draws and discards the factor under the anonymization run's throwaway key. It
replaces the whole amount column, redrawing if any output would equal any original amount.
It requires the whole table, and it runs on pandas, Polars, DuckDB and Spark.

`oblitus apply` and `apply-many` read the `line`, `parent` and `by` columns of a CSV file as
text, so codes such as `001` keep their leading zeros and a root's blank parent stays blank.
With the Python API, pass those columns as text too.

The internal report's `utility.statement_totals` section shows the fraction of comparable
non-root lines whose share of their root total changed by strictly less than 5% and 10%
relative to their original share. Lines with zero original shares or zero root totals are
skipped. `size_rank_correlation` is Spearman correlation on absolute amounts, including totals,
averaged over statements by line count. Statistics with no comparable lines are `null`.
`worst_known_line_recovered_share` is the largest share of a statement's other lines that one
known line recovers, and `flagged_statements` counts the statements where it is at least half.

No statement is labelled `anonymized`, because its proportions can reveal the company. The command
above writes the release, reports `at_risk` and exits with code 3.

### Use against disclosure

`uv run python -m benchmarks.statement_tradeoff` releases invented statements at several
strengths and measures both sides. With 60 companies, 40 accounts each, and accounts that changed
by about 15% since last year, for companies whose proportions differ a lot:

| `relative_scale` | Operating margin moved (median) | Profit or loss kept its side | Company recognised from its accounts | Company recognised from the four section totals | Other amounts within 10%, knowing five |
|---|---|---|---|---|---|
| 0.05 | 1.3 pp | 99% | 100% | 74% | 92% |
| 0.1 | 2.8 pp | 96% | 100% | 67% | 62% |
| 0.2 | 5.4 pp | 91% | 100% | 46% | 34% |
| 0.3 | 8.1 pp | 84% | 100% | 33% | 23% |
| 0.5 | 12.7 pp | 79% | 100% | 19% | 14% |
| 1.0 | 26.0 pp | 69% | 88% | 9% | 7% |

- **How different the companies are matters.** With similar proportions, as in one sector, the
  default recognises 75% of the companies from their accounts and 8% from the totals, and `1.0`
  recognises 27% and 6%.
- **No strength is good at both.** Noise that keeps the margin useful leaves most companies
  recognisable to someone who holds last year's statements. At the default, one statement in five
  changes from profit to loss or back.
- **Publish fewer lines.** Apply the technique to the whole statement first, then drop the accounts
  and publish the section totals. The margin stays as it is in the table and the company is much
  harder to recognise. Applying it to a file that has only the totals moves the margin much more,
  because each total then takes the noise of one line instead of averaging many.
- **Choose the strength for the reader.** Keep the default to hide amounts. Use `0.2` when the
  margin matters more: it moves about 5 points instead of 13, and about a third of the amounts can
  be estimated within 10%. The reasons are in the
  [decision record](adr/0003-statement-totals.md#the-default-strength).
- **For a demonstration, prefer invented statements.** Use [synthetic data](synthesis.md) when
  the reader needs a plausible statement rather than facts about a real company.

Guessing recognises 2% of 60 companies. The amounts are invented, so the table shows how the
measures move, not the risk of a real release.

## One-way or reversible

- **One-way** (`redact`, `keyed_hash`, `argon2_hash`, `bcrypt_hash`, `surrogate`, ...):
  nobody can recover the value.
  - Pick Argon2id or bcrypt when values are easy to guess, such as document numbers. Their
    cost slows a brute-force search even for someone who holds the key.
  - They run once per distinct value. On one modern CPU core a value costs 10 to 20 ms with
    the Argon2id defaults, and 40 to 60 ms with bcrypt at 10 rounds.
- **Reversible** (`encrypt`, `format_preserving_encrypt`, `tokenize`): `reveal` recovers the value.
  - Use it when an authorized team must get back to the person, for example to act on a
    fraud alert.
  - Deterministic `encrypt` and FF1 give equal outputs for equal inputs, so joins survive.
    `encrypt` with `"deterministic": false` gives a different token every time.
  - FF1 needs at least 6 digits, or 4 characters with the `alphanumeric` alphabet.

## Tokenization and its vault

`tokenize` swaps each value for a random token and records the pair in a vault:

```python
from oblitus import Anonymizer, MemoryVault, SqliteVault

with SqliteVault("tokens.sqlite") as vault:
    released = anonymizer.apply(customers, plan, vault=vault).data
    original = anonymizer.reveal(released, plan, vault=vault)
```

- **Tokens carry no information.** They come from `os.urandom`, not from the key or a seed, so
  nobody can compute or guess them. Two runs with new vaults give unrelated tokens. Only the
  vault turns a token back into a value, and a token the vault does not hold makes `reveal`
  fail.
- **The vault is as sensitive as the original data.** Whoever reads it can reveal every
  token. Store it apart from the released table, restrict who may read it, and back it up like
  the source data. `SqliteVault` creates its file readable by its owner only. The library
  never stores a vault in a plan: you pass the object to `apply` and `reveal`, so a plan stays
  plain JSON.
- **Same value, same token.** One vault gives equal values equal tokens, across columns, runs
  and tables, so joins survive. Give columns `namespace` values to keep the same value in two
  columns from sharing a token. Vaults implement the small `TokenVault` interface (`token_for`,
  `add`, `value_for`); pass your own to keep tokens in another store.
- **It is pseudonymization.** The vault links tokens to people, so an anonymization plan
  refuses `tokenize`. Deleting the vault removes the link, and the released table alone then
  holds random strings.
- **Format.** `preserve_format` keeps length and character classes, which leaks the length of
  each value and gives short values few possible tokens. Deterministic `encrypt` leaks the
  length too: its token grows with the value. A column with more distinct values
  than tokens fails with an error. Revealed values come back as text.

`laplace_noise` satisfies ε-local differential privacy only with `lower` and `upper` fixed
in advance, without looking at the data, so both are required. Taking them from the
column's minimum and maximum would leak those two numbers.

## Your own techniques

1. Write a function `(table, column, context, **params)` that returns a Narwhals
   expression for the column's new values, such as
   `nw.col(column).str.to_uppercase()`. Build it from expressions, and it runs on pandas,
   Polars and DuckDB alike. `Table` (in `oblitus.table`) provides:
   - statistics;
   - keyed random numbers per row (`table.uniforms(context.stream_key(column, "mine"))`);
   - lookups of values computed in Python (`value_mapping.lookup_distinct`).
2. Wrap it in a `Technique`. If it is reversible, set `inverse=`. A technique that needs a
   vault reads it from `context.vault`. If its output can be tied
   back to a person, set `linkable=True`.
   A technique that reads the whole column (statistics, distinct values, ranks) sets
   `whole_column_reason=` with a short phrase, so `oblitus apply --chunk-rows` refuses it. Leave
   it unset only when each row's result depends on that row alone.
3. Pass it as `Anonymizer(extra_techniques=[...])`. Plans can then name it.
