# Honesty — what is exact, and what is a trained model

This kit contains two different kinds of thing, and the line between them
is the product.

## Exact (the record)

`transform` output — `events/`, `timelines.json`, `catches.json`,
`manifest.json`, `receipts/` — is a **pure function of your repo's HEAD
commit**. No model, no network, no clock, no randomness. Two transforms of
the same commit are byte-identical, receipt included. Every catch cites
the commits and dates that prove it; every answer in `ask`'s record mode
cites its segment. If nothing in your history ever died, the output is the
honest zero, not a manufactured finding.

The same holds for grading MACHINERY: question generation is seeded and
replayable; scoring is closed-form; the report bytes are stable given the
same record + seeds; receipts attest the exact bytes.

## A trained model (the mind)

`distill` output — `mind/` — is a small neural model trained on questions
generated from your record. It is:

- **useful**: it answers closed-book, from weights, with calibrated
  confidences you can inspect;
- **measurable**: `grade` scores it against the floors on held-out
  questions, and the receipt attests the measurement;
- **NOT exact**: training is only reproducible seed-for-seed on one device
  class (hence CPU by default), and the weights are never attested.

**The mind is outside the byte-stability contract.** `manifest.json`
excludes `mind/` and `report/` from its hash map on purpose. Receipts
attest inputs and configuration — never weights. If anyone (including us)
shows you a receipt and implies it certifies a model's answers, the
correct response is: it doesn't, and it can't.

## The floors are the point

`grade` never scores the mind in a vacuum. It fits a family of **the
strongest simple readers** we could build — nearest-neighbor lookups over
train questions, last-value-before-t, an interval bracket whose confidence
hedges exactly where your history was volatile, majority votes, an order
closure, and surface readers that just compare embedded numbers and years.

Mind and floors answer the same questions and are scored by the same
code on the same answerable subset with the same denominators. The report
card names the best floor per row and prints the delta. When a floor wins,
the card says the floor wins.

Why so adversarial? Because "a model learned your history" is only worth
saying if it beats what a lookup table already knows. The floors are the
null hypothesis, kept sharp on purpose.

## The empty slot

The report card carries one deliberately empty row: **"vs frontier model —
measurement in progress."** It will hold a measured comparison between the
distilled mind and a large model reading the identical history in its
context window. Until that measurement lands (see BENCHMARKS.md), the slot
stays empty. Nothing in this kit claims that number early, and no wording
here should be read as implying it.
