# Sagrada Distill

[![PyPI](https://img.shields.io/badge/PyPI-sagrada--distill_0.2.0-EB0F10?style=flat-square)](https://pypi.org/project/sagrada-distill/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-111111?style=flat-square)](LICENSE)
[![Format: .crux v2](https://img.shields.io/badge/Format-.crux_v2-111111?style=flat-square)](https://cruxfile.org/)
[![Telemetry: Zero](https://img.shields.io/badge/Telemetry-Zero_Egress-111111?style=flat-square)](#the-honesty-section)

**Turn your repo's git history into a record that answers questions a snapshot can't — then distill a small mind that holds that history in weights.**

Your repo's history is full of quiet reversals: a dependency pinned back to a version you already retired, a config value that came back after you removed it, an agent rule you retracted that crept back in. A snapshot can't see any of that — it only exists *across* versions. Sagrada Distill reads the history, writes it down exactly, and catches what died and came back.

## Try it (under 5 minutes, no key, no model)

```bash
pipx install sagrada-distill
cd your-repo
sagrada-distill transform .
```

It walks the git history of your lockfiles, manifests, config, and agent-rule files and prints the catches:

```
  ✗ CAUGHT [DEAD VALUE CAME BACK]  requirements.txt · alpha
      '1.1'
      retracted 2022-01-01 @9f31c2ab (superseded by '1.2') · re-added 2022-06-01 @d47a01ce

  THE BRAID — top 3 trajectories (zombies > restorations > changes)

  requirements.txt · alpha — 1 zombie · 5 segments
      2021-01-01  '1.0'
      2021-06-01  '1.1'
      2022-01-01  '1.2'
      2022-06-01  '1.1' [RESTORED]
      2023-01-01  '1.3'

CRUX your-repo: 41 change events · 3 CAUGHT (1 came back · 2 dead)
state_root sha256:4b1b02e6a3f0aa… · receipts/crux-transform-1a2b3c4d.er1.json
```

No repo handy, or a clean history? See it fire on a planted sample:

```bash
sagrada-distill transform --demo
```

Everything ran on your machine, offline. If nothing in your history ever died, it says so — the honest zero — instead of inventing findings.

## What just happened

`transform` wrote a `<repo>.crux/` record: every value your tracked files ever held, folded into per-field timelines, with a catch ledger (`catches.json`), the timelines themselves (`timelines.json`), and a signed receipt over the whole state. The record is **byte-stable**: two transforms of the same commit produce byte-identical output, receipt included — so anyone can recompute it and check yours. Format: [docs/CRUX_FORMAT.md](docs/CRUX_FORMAT.md).

## Ask it questions

```bash
sagrada-distill ask your-repo.crux "what was dep:requests on 2023-03-01"
sagrada-distill ask your-repo.crux "what replaced rule:deploy_target"
sagrada-distill ask your-repo.crux "is numpy current"
sagrada-distill ask your-repo.crux "any zombies?"
```

Answers come straight off the record — cited with the commit and date, disclosing when a value is dead today or is a revival of something older. Full grammar: [docs/QUERIES.md](docs/QUERIES.md).

Have a model answer the same question, and grade it against the record:

```bash
export OPENROUTER_API_KEY=sk-...   # your key, read at call time, never logged
sagrada-distill ask your-repo.crux --witness openai/gpt-4o-mini "what was dep:requests on 2023-03-01"
```

```
  WITNESS openai/gpt-4o-mini
  said: 2.31
  ✗ CONTRADICTS THE RECORD
      the record: as of 2023-03-01, requirements.txt · requests = '2.28.2' (held from 2022-11-04 @c91e02aa until 2023-06-15)
```

## Distill the mind

```bash
pip install "sagrada-distill[mind]"     # torch, CPU by default
sagrada-distill distill your-repo.crux  # -> your-repo.crux/mind/
sagrada-distill ask your-repo.crux --mind "what was dep:requests on 2023-03-01"
```

`distill` trains a small model (~a few hundred K parameters) on questions generated from your record, so it answers **closed-book, from weights** — no lookup at ask time. Training is seeded and CPU-default, so a checkpoint reloads exactly on another machine.

## Grade it — honestly

```bash
sagrada-distill grade your-repo.crux --seeds 1 --seeds 2 --seeds 3
sagrada-distill grade your-repo.crux --verify   # offline replay, no training
```

`grade` scores the mind against a family of **floors** — the strongest simple readers we could build (nearest-neighbor lookups, interval brackets, majority votes, surface-number readers). Mind and floors answer the *same* questions and are scored by the *same* code. The report card has four rows — memory, timeline sense, zombie resistance, calibration — each showing the mind, the best floor **by name**, and the delta. A signed receipt attests the exact report bytes, chained to the transform receipt; `--verify` replays the whole thing offline and fails loud on a single flipped byte.

## The honesty section

- **The record is exact; the mind is a model.** Everything under `events/`, `timelines.json`, `catches.json`, and the receipts is a pure function of your repo's commit — recomputable, byte-for-byte. The mind (`mind/`) is a trained model: useful, measurable, and *explicitly outside* that byte-stability contract. Receipts attest inputs and configuration, never weights. The full line is drawn in [docs/HONESTY.md](docs/HONESTY.md).
- **Floors first.** If a lookup table beats the mind on your repo, the report card says so, with the floor named. We publish the readers we couldn't beat, not just the ones we could.
- **Measured against context-window LLMs and named floors.** Both the 20-episode head-to-head (`exp-p2.crux`) and the 160-query hybrid-router benchmark (`exp-p2b-router.crux`) report every cell alongside `Floor-BM25`, `Floor-LastValue`, and `Floor-OrderClosure` — including the timeline cell where `Floor-OrderClosure` beats unrouted 7B readers ([BENCHMARKS.md](BENCHMARKS.md)).
- **Receipts are tamper-evidence, not identity.** The signing key derives from a public phrase, and both reference verifiers (Python + JavaScript) recompute every verdict offline: [docs/RECEIPTS.md](docs/RECEIPTS.md).
- **Nothing leaves your machine** except the single `--witness` request you explicitly make with your own key.

## Install matrix

| you want | install |
|---|---|
| transform + ask + receipts (no model) | `pipx install sagrada-distill` |
| distill + grade (the mind) | `pip install "sagrada-distill[mind]"` |
| the witness mode | nothing extra — stdlib + your `OPENROUTER_API_KEY` |

Python 3.11+. Base dependencies: `typer`, `cryptography`. Runs fully offline except `--witness`.

## GitHub Action

Compile a byte-stable `.crux.tar.gz` history record in CI (and optionally attach it to GitHub Releases):

```yaml
- uses: actions/checkout@v4
  with:
    fetch-depth: 0
- uses: Cruxia-Labs/sagrada-distill@main
```

## License

Apache-2.0.

---

**Cruxia-Labs Ecosystem:** [`cruxia`](https://github.com/Cruxia-Labs/cruxia) · [`onesesh`](https://github.com/Cruxia-Labs/onesesh) · [`collexiv-capsules`](https://github.com/Cruxia-Labs/collexiv-capsules) · [`er1-spec`](https://github.com/Cruxia-Labs/er1-spec) · [`sagrada-linter`](https://github.com/Cruxia-Labs/sagrada-linter) · [`sagrada-mcp`](https://github.com/Cruxia-Labs/sagrada-mcp) · [`campanile`](https://github.com/Cruxia-Labs/campanile) · [`buto`](https://github.com/Cruxia-Labs/buto)
