# Security

## Reporting

Email **mars@cruxia.ai**. Please include a minimal reproduction. You will
get an acknowledgment within a few days; coordinated disclosure preferred.

## Scope and guarantees

- **Offline by design.** `transform`, `ask` (record and `--mind` modes),
  `distill`, and `grade` make no network calls. The ONLY network path is
  `ask --witness MODEL`, which sends one explicit HTTPS request to
  OpenRouter with the key from `OPENROUTER_API_KEY` — read at call time,
  used for that request, never stored, never logged.
- **Untrusted input.** Repo file contents are treated as data everywhere.
  Values serialized into a witness prompt are sanitized (one line, capped)
  so a hostile field value cannot fabricate an `ANSWER:` line for the
  grader; the grader itself is a pure function of (prose, candidates).
- **Receipts are tamper-evidence, not identity.** The signing key derives
  from a public phrase (`key_tier: "ephemeral"`). Do not build trust
  decisions on the signature identifying anyone; verify the recomputation
  instead (docs/RECEIPTS.md).
- **`git` subprocesses** run against the repo path you pass, with
  read-only commands (`log`, `show`, `cat-file`, `ls-files`). The `--demo`
  fixture builds its throwaway repo in a temp dir with repo-location env
  vars scrubbed so it can never touch an enclosing repo.

## Not in scope

- Torch/model supply chain (install the `[mind]` extra from sources you
  trust).
- The truthfulness of a repo's own history: the record certifies what the
  bytes say happened, not that what happened was wise.
