# Receipts — offline replay

Every attested output of this kit carries a signed ER1 receipt:

- `transform` signs the record's rule state (`state_root`) —
  `receipts/crux-transform-<head8>.er1.json`;
- `grade` signs the card rows + the exact bytes of `report.json` /
  `card.html`, **chained** to the transform receipt (same chain root,
  previous-hash link, sequence +1) — `receipts/crux-grade-*.er1.json`.

## What a receipt is

Canonical JSON (RFC 8785) + SHA-256 + an Ed25519 signature. The receipt
embeds the full rule snapshot it attests (the on-wire array is named
`beliefs[]` — the frozen schema's field name for the rule records), the
action binding, the state roots, and the chain block. `receipt_id` and
`created_at` are signed metadata but excluded from the verified claim — a
verifier re-runs the predicate over the recorded rules + action, not over
the timestamp.

`created_at` is pinned to the source repo's HEAD **commit** date, which is
why two transforms of the same commit produce byte-identical receipts.

## Verify — two languages, zero trust in us

Both reference verifiers ship inside the package, self-contained:

```bash
# Python (stdlib + cryptography)
python -m sagrada_distill.er1_verify your-repo.crux/receipts/*.er1.json

# JavaScript (node >= 18, no npm installs)
node "$(python -c 'import sagrada_distill, pathlib; print(pathlib.Path(sagrada_distill.__file__).parent / "er1_verify.mjs")')" \
    your-repo.crux/receipts/*.er1.json
```

Each recomputes the signature, the action binding, the state root, and the
verdict from the receipt's own recorded snapshot. Tamper a single byte —
in the receipt, in `report.json`, in `card.html` — and verification fails.

`sagrada-distill grade <record> --verify` runs the whole replay in one
command: manifest shas, state_root, report/card hashes vs the signed
values, the chain link, and every receipt through BOTH verifiers.

## Golden vectors

`sagrada_distill/golden_vectors.json` is the frozen conformance suite for
the receipt format. A verifier in any language that reproduces those
vectors byte-for-byte is conformant — writing one is the single most
valuable contribution (see CONTRIBUTING.md). The kit's own golden record
test (`tests/golden/fixture_crux.json`) additionally pins a full
transform's hashes: the fixture repo builds with byte-stable commit SHAs,
so the same record must reproduce on any machine, forever.

## The key honesty

The signing key is derived from a **public phrase** (`key_tier:
"ephemeral"`). Anyone can re-derive it; that is the point. It proves
**tamper-evidence and reproducibility** — the bytes you verified are the
bytes that were produced — never **identity**. No root of trust is
claimed, and none should be inferred.
