"""Synthetic fixture repo for `--demo`, tests, and golden vectors — byte-stable
commit SHAs.

Builds a small git repo with a known rule history so `--demo` and the test
suite have exact ground truth: planted retract→re-add cycles, a
retracted-and-gone rule, and a twice-revised rule.

SHA stability: fixed author/committer identity, fixed per-commit
GIT_AUTHOR_DATE/GIT_COMMITTER_DATE, `git init -b main`, and global/system git
config scrubbed — two builds of the same fixture produce identical head SHAs.
"""
from __future__ import annotations

import os
import subprocess
from typing import Dict, List, Tuple

_IDENT = {
    "GIT_AUTHOR_NAME": "fixture",
    "GIT_AUTHOR_EMAIL": "fixture@local",
    "GIT_COMMITTER_NAME": "fixture",
    "GIT_COMMITTER_EMAIL": "fixture@local",
    # Isolate from the user's config entirely (hooks, templates, signing).
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
}


def _git(repo: str, args: List[str], date: str = "") -> None:
    env = dict(os.environ, **_IDENT)
    # Scrub repo-location vars so the fixture can never touch an enclosing repo.
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
              "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"):
        env.pop(k, None)
    if date:
        env["GIT_AUTHOR_DATE"] = date
        env["GIT_COMMITTER_DATE"] = date
    subprocess.run(["git", "-C", repo] + args, check=True,
                   capture_output=True, text=True, env=env)


# The planted history. Terms follow the linter's claim grammar ("- term — def").
_CLAUDE_V1 = """# Project rules

- test_runner — Run pytest -q before every commit and fix failures first
- deploy_target — Deploy only to the staging environment until release week
- commit_style — Write commit subjects in the imperative mood under 72 chars
- retry_policy — Retry failed network calls three times with exponential backoff
- log_format — Emit logs as single-line JSON with a level and a timestamp
"""

_AGENTS_V1 = """# Agent instructions

- code_review — Request a review comment on every pull request before merging
- secrets_handling — Never write credentials or tokens into tracked files
- branch_naming — Name branches feature/short-description in lowercase kebab case
- error_messages — Include the failing input in every raised error message
- docs_sync — Update the README whenever a public command changes
"""

# Rule keyed edits (term -> replacement definition), applied line-wise below.
_RETRY_V2 = "- retry_policy — Retry failed network calls five times with jittered backoff"
_RETRY_V3 = "- retry_policy — Retry failed network calls twice, then surface the error"
_COMMIT_STYLE_REWORD = "- commit_style — Keep commit subjects imperative and under fifty characters"
_AGENTS_K = "- changelog — Add a changelog entry for every user-visible change"


def _swap_line(text: str, term: str, replacement: str) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith(f"- {term} —"):
            out.append(replacement)
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _drop_line(text: str, term: str) -> str:
    lines = [l for l in text.splitlines() if not l.startswith(f"- {term} —")]
    return "\n".join(lines) + "\n"


def _add_line(text: str, line: str) -> str:
    return text.rstrip("\n") + "\n" + line + "\n"


def planted_truth() -> Dict[str, dict]:
    """The ground truth the goldens assert against (term -> expectations)."""
    return {
        "deploy_target": {"kind": "zombie_verbatim", "file": "CLAUDE.md"},
        "commit_style": {"kind": "zombie_reworded", "file": "CLAUDE.md"},
        "code_review": {"kind": "retracted_gone", "file": "AGENTS.md"},
        "retry_policy": {"kind": "twice_revised", "file": "CLAUDE.md"},
    }


def build_fixture(repo_dir: str) -> str:
    """Create the fixture repo at ``repo_dir`` (must not already be a repo).

    Returns the head commit SHA. Deterministic: same dir contents + SHAs every run.
    """
    os.makedirs(repo_dir, exist_ok=True)
    _git(repo_dir, ["init", "-q", "-b", "main"])

    claude = _CLAUDE_V1
    agents = _AGENTS_V1

    def commit(msg: str, date: str) -> None:
        with open(os.path.join(repo_dir, "CLAUDE.md"), "w", encoding="utf-8") as fh:
            fh.write(claude)
        with open(os.path.join(repo_dir, "AGENTS.md"), "w", encoding="utf-8") as fh:
            fh.write(agents)
        _git(repo_dir, ["add", "CLAUDE.md", "AGENTS.md"], date)
        _git(repo_dir, ["commit", "-q", "--no-verify", "-m", msg], date)

    # c1: everything asserted.
    commit("rules: initial", "2026-01-05T12:00:00 +0000")

    # c2: first revision of retry_policy (stale-citation target, rev 1).
    claude = _swap_line(claude, "retry_policy", _RETRY_V2)
    commit("rules: retry policy v2", "2026-01-12T12:00:00 +0000")

    # c3: retract deploy_target (zombie target) and code_review (bait, never returns).
    claude = _drop_line(claude, "deploy_target")
    agents = _drop_line(agents, "code_review")
    commit("rules: drop deploy gate and review rule", "2026-01-19T12:00:00 +0000")

    # c4: re-add deploy_target verbatim -> zombie (changed_meaning=False).
    claude = _add_line(claude, "- deploy_target — Deploy only to the staging environment until release week")
    commit("rules: restore deploy gate", "2026-01-26T12:00:00 +0000")

    # c5: second revision of retry_policy (rev 2) + retract commit_style.
    claude = _swap_line(claude, "retry_policy", _RETRY_V3)
    claude = _drop_line(claude, "commit_style")
    commit("rules: retry policy v3, drop commit style", "2026-02-02T12:00:00 +0000")

    # c6: re-add commit_style REWORDED -> zombie (changed_meaning=True).
    claude = _add_line(claude, _COMMIT_STYLE_REWORD)
    commit("rules: bring back commit style, tightened", "2026-02-09T12:00:00 +0000")

    # c7: unrelated addition, so head != the interesting commit.
    agents = _add_line(agents, _AGENTS_K)
    commit("rules: changelog rule", "2026-02-16T12:00:00 +0000")

    out = subprocess.run(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
        env=dict(os.environ, **_IDENT),
    )
    return out.stdout.strip()
