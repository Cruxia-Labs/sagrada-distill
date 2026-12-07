# Contributing

Thanks for helping repo history become something you can ask questions of.

## The fastest ways to help

- **Report a miss or a misfire.** If `transform` called something a zombie
  that wasn't (or missed one that was), open an issue with a minimal repo
  history and what you expected. Real cases are how the fold gets better
  without sacrificing exactness.
- **Add a parser.** `sagrada_distill/sources.py` maps file basenames to
  `text -> {field: value}` parsers (lockfiles, manifests, config,
  agent-rule files). New ecosystems (Gemfile.lock, go.sum, composer.lock,
  …) are welcome — a parser plus a test with a tiny fixture history.
- **Harden the question grammar.** `ask` refuses to guess; if a natural
  form should parse and doesn't, file it with the exact sentence.

## Write an independent receipt verifier (the high-value one)

The receipt format is an **open format**, and it earns the word "format"
only when a party other than us recomputes the same verdicts. This repo
ships two reference verifiers (Python + JavaScript) and a frozen
conformance suite (`sagrada_distill/golden_vectors.json`). A verifier in
another language that passes those vectors byte-for-byte is the single
most valuable contribution.

## Ground rules

- **Exactness first.** The record path (transform/ask record mode) must
  stay a pure function of the repo HEAD: no models, no clocks, no
  randomness, no network. Anything fuzzy lives on the mind side and is
  measured, not asserted.
- **Floors stay strong.** If you find a simple reader that beats the
  shipped floors, PR it INTO the floor family — the mind only gets credit
  for beating the best.
- **CI runs a scrub gate** (`scripts/scrub_gate.py`) and a golden-vector
  byte test; both must stay green.

Run the tests: `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q`
(torch-dependent tests skip unless the `[mind]` extra is installed).
