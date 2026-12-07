# The question grammar

`sagrada-distill ask <record> "<question>"` parses one natural question into
a small IR `{op, key, t}` and answers it off the record (default), the
trained mind (`--mind`, as-of only), or a graded live model (`--witness`).

## Forms

| op | surface forms |
|---|---|
| `asof` | `what was KEY on 2024-03-01` · `KEY as of March 2024` · `KEY at <sha>` · `KEY at HEAD~3` · `what was KEY 6 months ago` |
| `succ_next` | `what replaced KEY` · `what came after KEY` |
| `succ_prev` | `what did KEY replace` · `what came before KEY` |
| `history` | `when did KEY change` · `history of KEY` |
| `status` | `is KEY current` · `check KEY` |
| `zombies` | `any zombies?` |

## Dates — exact and replayable

| form | resolves to |
|---|---|
| `2024-03-01`, `2024-03-01T12:30:00Z` | that instant (bare dates read as UTC) |
| `March 2024` / `mar 2024` | the 1st of the month, UTC |
| `2024` | Jan 1, UTC |
| `6 months ago`, `10 days ago` | relative to the record's **HEAD commit date** — never the wall clock, so a replay answers identically |
| `1712345678` | epoch seconds |
| a commit sha / `HEAD~N` | that commit's time, via `git show -s --format=%ct` |

## Key resolution (a fixed ladder — never a guess)

1. exact match on the field name, or on `entity/field`;
2. prefix-inferred: `dep:` dependencies · `cfg:` config · `env:` env ·
   `rule:` agent rules;
3. unique substring of `entity/field`.

Ambiguity prints every candidate and exits 2; an unknown key lists what the
record does know and exits 1. The tool never silently picks for you.

## The unchanged-fields disclosure

A field that never changed has no history to ask about:

- **transform** records it (its single opening segment is in
  `timelines.json`), and `ask` will answer `status` / `asof` for it — but
  there is nothing to catch, so it never appears in `catches.json`.
- **grade** generates NO questions for fields with fewer than 2 dated
  changes, so they contribute nothing to any score — the mind is graded
  only on history that exists. The per-cell `n` / `n_total` /
  `unanswerable` counts in `report.json` disclose exactly how many
  questions each cell had.

This is deliberate: a score padded with unaskable questions would flatter
every arm equally and mean nothing.
