# The `.crux` record — schema `crux/v0`

One `transform` of one repo HEAD emits one record directory. It is the kit's
on-disk unit: the claim-stream corpus, the timelines and catches derived from
it, and a signed receipt binding the whole state.

```
<name>.crux/
├── manifest.json        schema "crux/v0" · kit version · source repo HEAD+date
│                        · event/segment/catch counts · state_root · per-file
│                        sha256 of everything under the byte-stability contract
├── events/              the claim-stream corpus: one <file>.jsonl per tracked
│   ├── *.jsonl          source file (meta line + change-event rows; the meta
│   └── CORPUS_MANIFEST  line records the comparison key, norm_key:
│                        repo|frozen) — byte-compatible with the flat corpus
│                        every other verb consumes
├── timelines.json       per file: {field: [segments]} + dead keys (sorted) +
│                        restoration indices — the kit loader's fold, honoring
│                        each file's recorded comparison key
├── catches.json         zombies (died and came back — via supersession OR
│                        outright removal), restorations, dead values;
│                        each with commit sha + date evidence
├── receipts/            ONE signed ER1 transform receipt over the state_root
│   └── crux-transform-<head8>.er1.json
├── mind/                hook — `distill <record>` writes weights + manifest
│                        here (OUTSIDE the byte-stability contract)
└── report/              hook — `grade <record>` writes its output here
                         (OUTSIDE the byte-stability contract)
```

Produce / consume (all verbs accept the record; it resolves to `events/`):

```
sagrada-distill transform /path/to/repo    # -> results/<repo>.crux
sagrada-distill distill  <name>.crux       # -> <name>.crux/mind
sagrada-distill ask      <name>.crux "what was dep:requests on 2024-03-01"
sagrada-distill grade    <name>.crux       # -> <name>.crux/report
```

`--legacy-corpus` emits the flat corpus (jsonl + CORPUS_MANIFEST at the top
level, no record wrapper).

## The byte-stability contract

**Everything except `mind/` and `report/` is a pure function of the source
repo HEAD.** Two transforms of the same HEAD are byte-identical — the receipt
included, because its `created_at` is pinned to the HEAD *commit* date (never
the wall clock) and its key is the ephemeral demo key derived from a public
phrase. Asserted in CI: `tests/test_crux_artifact.py::
test_transform_is_byte_deterministic` runs transform twice and diffs every
file, and the golden-vector test pins the fixture record's hashes forever.

`mind/` is **explicitly outside the contract**: training is only reproducible
seed-for-seed on one device class (the kit defaults to CPU for exactly that),
and weights are never attested. **Receipts attest inputs + configuration —
the rule records and the transform that produced them — never weights.** A
checkpoint binds itself to its corpus by `corpus_manifest_sha256` in
`mind/manifest.json`; the corpus binds itself to the repo through this record.

The `state_root` is a sha256 over the canonical rule records: one ACTIVE
record per (file, field) holding the current value, one SUPERSEDED record per
dead key, sorted by `belief_id` (the frozen receipt schema's field name for a
rule record's id). The signing key derives from a public phrase
(`key_tier: "ephemeral"`) — it proves tamper-evidence and reproducibility,
**not identity**.

## Offline verification (no network, no extra install)

1. **Receipt** — either frozen reference verifier recomputes the signature,
   action binding, state_root, and verdict:
   `python -m sagrada_distill.er1_verify <name>.crux/receipts/*.er1.json`
   (or `node er1_verify.mjs …` — the file ships inside the package). Prints
   `VERIFIED ✓` / `FAILED ✗`.
2. **Manifest** — recompute every sha256 in `manifest.json`'s `files` map and
   compare; recompute `state_root` over the receipt's records and compare
   with `manifest.json`. One call does both and fails loud on drift:
   `python -c "from sagrada_distill import crux; crux.verify_artifact('<name>.crux')"`.
3. **Corpus** — `events/CORPUS_MANIFEST.json` binds every corpus file by
   sha256; every loader in the kit checks it before reading.

Tamper a byte anywhere under the contract and step 1 or 2 fails; retrain the
mind all you like and nothing fails — that is the point.
