"""`ask` v1 — the grammar, the record reader, the witness stand (offline).

The load-bearing invariants:

  * every grammar form parses to the declared Query IR {op, key, t}, with
    dates resolved DETERMINISTICALLY (relative forms anchor to the HEAD
    commit date, never the wall clock; revs via `git show -s --format=%ct`);
  * key resolution is the exact -> prefix-inferred -> unique-substring
    ladder; ambiguity prints the candidates and exits 2;
  * record mode (the default) answers every form correctly on a planted
    fixture artifact, citing segment + commit + date and disclosing
    dead/restored status;
  * the witness stand is BYOK (env key read at call time, NEVER logged) and
    grades the model's prose against the record with the kit's frozen
    answer grading law — tested fully offline by mocking the HTTP caller.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_ask_grammar.py -q
"""
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

from sagrada_distill import ask as AG
from sagrada_distill import cli

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")

_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}


def _utc(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc).timestamp()


# --- the planted fixture: exact dates, one zombie, one retraction ------------

_REQS = {
    "c0": "alpha==1.0\nbeta==0.1\n",
    "c1": "alpha==1.1\nbeta==0.1\n",
    "c2": "alpha==1.2\nbeta==0.1\n",
    "c3": "alpha==1.1\nbeta==0.2\n",          # the alpha zombie
    "c4": "alpha==1.3\nbeta==0.2\n",
}
_CLAUDE_V1 = ("# rules\n\n"
              "- deploy_target — Deploy only to the staging environment\n"
              "- log_format — Emit logs as single-line JSON records\n")
_CLAUDE_V2 = ("# rules\n\n"
              "- deploy_target — Deploy to production after the gate\n"
              "- log_format — Emit logs as single-line JSON records\n")
_CLAUDE_V3 = ("# rules\n\n"
              "- deploy_target — Deploy to production after the gate\n")
_PKG = {"c0": '{"dependencies": {"beta": "1.0"}}\n',
        "c3": '{"dependencies": {"beta": "2.0"}}\n'}
_DATES = {"c0": "2021-01-01T00:00:00Z", "c1": "2021-06-01T00:00:00Z",
          "c2": "2022-01-01T00:00:00Z", "c3": "2022-06-01T00:00:00Z",
          "c4": "2023-01-01T00:00:00Z"}


def _build_repo(root: Path) -> Path:
    repo = root / "repo"
    repo.mkdir()
    env = {**os.environ, **_ENV}
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo,
                   check=True, env=env)
    claude = {"c0": _CLAUDE_V1, "c2": _CLAUDE_V2, "c4": _CLAUDE_V3}
    for c in ("c0", "c1", "c2", "c3", "c4"):
        (repo / "requirements.txt").write_text(_REQS[c])
        if c in claude:
            (repo / "CLAUDE.md").write_text(claude[c])
        if c in _PKG:
            (repo / "package.json").write_text(_PKG[c])
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True, env=env)
        subprocess.run(["git", "commit", "-q", "-m", c], cwd=repo,
                       check=True, capture_output=True,
                       env={**env, "GIT_AUTHOR_DATE": _DATES[c],
                            "GIT_COMMITTER_DATE": _DATES[c]})
    return repo


@pytest.fixture(scope="module")
def fixture(tmp_path_factory):
    root = tmp_path_factory.mktemp("askfix")
    repo = _build_repo(root)
    art = root / "fix.crux"
    assert cli.main(["transform", str(repo), "--out", str(art),
                         "--color", "never"]) == 0
    return {"repo": repo, "art": art}


def _ask(capsys, art, question, *extra):
    capsys.readouterr()
    rc = cli.main(["ask", str(art), question, "--color", "never",
                       *extra])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _ask_json(capsys, art, question, *extra):
    rc, out, err = _ask(capsys, art, question, "--json", *extra)
    assert rc == 0, err
    return json.loads(out)


# --- 1. the grammar: every form -> the declared IR ----------------------------

_PAGES = {
    "requirements.txt": {"meta": {"category": "dependencies"},
                         "fields": {"alpha": [], "beta": []}, "dead": {}},
    "CLAUDE.md": {"meta": {"category": "agent_rules"},
                  "fields": {"deploy_target": []}, "dead": {}},
}
_HEAD = _utc(2023, 1, 1)      # the fixture's HEAD commit date

_R = ("requirements.txt", "alpha")
_C = ("CLAUDE.md", "deploy_target")

GRAMMAR_TABLE = [
    # (question, op, key, t)
    ("what was alpha on 2024-03-01", "asof", _R, _utc(2024, 3, 1)),
    ("alpha as of March 2024", "asof", _R, _utc(2024, 3, 1)),
    ("beta as of 2022", "asof", ("requirements.txt", "beta"),
     _utc(2022, 1, 1)),
    ("what was alpha 2 years ago", "asof", _R, _utc(2021, 1, 1)),
    ("alpha 6 months ago", "asof", _R, _utc(2022, 7, 1)),
    ("what replaced alpha", "succ_next", _R, None),
    ("what came after alpha", "succ_next", _R, None),
    ("what did alpha replace", "succ_prev", _R, None),
    ("what came before alpha", "succ_prev", _R, None),
    ("when did alpha change", "history", _R, None),
    ("history of rule:deploy_target", "history", _C, None),
    ("is alpha current?", "status", _R, None),
    ("check deploy_target", "status", _C, None),
    ("any zombies?", "zombies", None, None),
]


@pytest.mark.parametrize("q,op,key,t", GRAMMAR_TABLE)
def test_grammar_form_to_ir(q, op, key, t):
    ir = AG.parse_question(q, _PAGES, head_ts=_HEAD)
    assert ir["op"] == op
    assert ir["key"] == key
    if t is None:
        assert ir["t"] is None
    else:
        assert ir["t"] == pytest.approx(t)


def test_unparseable_question_raises():
    with pytest.raises(AG.ParseError, match="cannot parse"):
        AG.parse_question("how tall is alpha", _PAGES, head_ts=_HEAD)


# --- 2. deterministic time parsing ---------------------------------------------

def test_when_forms_are_deterministic():
    assert AG.parse_when("2024-03-01", None) == (_utc(2024, 3, 1), "iso")
    assert AG.parse_when("2024-03-01T12:30:00Z", None)[0] == pytest.approx(
        _utc(2024, 3, 1) + 12 * 3600 + 30 * 60)
    assert AG.parse_when("March 2024", None) == (_utc(2024, 3, 1), "month")
    assert AG.parse_when("mar 2024", None) == (_utc(2024, 3, 1), "month")
    assert AG.parse_when("2024", None) == (_utc(2024, 1, 1), "year")
    assert AG.parse_when("1609459200", None) == (1609459200.0, "epoch")
    # relative forms anchor to head_ts — NEVER the wall clock
    head = _utc(2023, 3, 31)
    assert AG.parse_when("2 years ago", head)[0] == _utc(2021, 3, 31)
    assert AG.parse_when("1 month ago", head)[0] == _utc(2023, 2, 28)  # clamp
    assert AG.parse_when("10 days ago", head)[0] == head - 10 * 86400
    with pytest.raises(AG.ParseError, match="relative"):
        AG.parse_when("2 years ago", None)      # no anchor -> refuse
    with pytest.raises(AG.ParseError, match="unreadable time"):
        AG.parse_when("the other day", None)


def test_rev_forms_resolve_via_git_show(fixture):
    repo = fixture["repo"]
    t, kind = AG.parse_when("HEAD~1", _HEAD, repo=repo)
    assert kind == "rev" and t == _utc(2022, 6, 1)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD~3"],
                         capture_output=True, text=True).stdout.strip()
    assert AG.parse_when(sha[:10], _HEAD, repo=repo)[0] == _utc(2021, 6, 1)
    with pytest.raises(AG.ParseError, match="cannot resolve"):
        AG.parse_when("deadbeefcafe", _HEAD, repo=repo)
    with pytest.raises(AG.ParseError, match="source repo"):
        AG.parse_when("HEAD~1", _HEAD, repo=None)


# --- 3. the key-resolution ladder ------------------------------------------------

def test_key_resolution_ladder():
    # exact field
    assert AG.resolve_key("alpha", _PAGES) == _R
    # exact entity/field
    assert AG.resolve_key("CLAUDE.md/deploy_target", _PAGES) == _C
    # prefix-inferred
    assert AG.resolve_key("dep:alpha", _PAGES) == _R
    assert AG.resolve_key("rule:deploy_target", _PAGES) == _C
    # unique substring
    assert AG.resolve_key("deploy", _PAGES) == _C
    # unknown
    with pytest.raises(AG.KeyUnknown):
        AG.resolve_key("nosuchkey", _PAGES)


def test_key_ambiguity_lists_candidates():
    pages = {"a.txt": {"meta": {"category": "dependencies"},
                       "fields": {"requests": []}, "dead": {}},
             "b.txt": {"meta": {"category": "dependencies"},
                       "fields": {"requests": []}, "dead": {}}}
    with pytest.raises(AG.KeyAmbiguous) as e:
        AG.resolve_key("requests", pages)
    assert "a.txt/requests" in str(e.value)
    assert "b.txt/requests" in str(e.value)


def test_ambiguity_exits_2_and_prints_candidates(fixture, capsys):
    # beta lives in requirements.txt AND package.json (both change-bearing)
    rc, _, err = _ask(capsys, fixture["art"], "check beta")
    assert rc == 2
    assert "ambiguous" in err
    assert "requirements.txt/beta" in err and "package.json/beta" in err
    # exact entity/field resolves it
    d = _ask_json(capsys, fixture["art"], "check package.json/beta")
    assert d["answer"] == "2.0"
    # an unknown key exits 1
    rc, _, err = _ask(capsys, fixture["art"], "check nosuchkey")
    assert rc == 1 and "matches nothing" in err


# --- 4. record mode answers every form on the planted artifact --------------------

def test_record_asof_iso(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "what was alpha on 2021-08-01")
    assert d["op"] == "asof" and d["mode"] == "record"
    assert d["answer"] == "1.1" and d["answer_key"] == "1.1"
    assert d["since"]["date"] == "2021-06-01" and d["since"]["ref"]
    assert d["until"]["date"] == "2022-01-01"
    assert d["dead_today"] is True         # 1.1 died again after its revival
    assert d["current"] is False
    assert "dead today" in d["text"] and "1.3" in d["text"]
    # the record citation rides along
    assert d["record"]["state_root"].startswith("sha256:")
    assert d["record"]["receipt"].startswith("receipts/")


def test_record_asof_month_year_and_relative(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "alpha as of June 2021")
    assert d["answer"] == "1.1" and d["t_iso"] == "2021-06-01T00:00:00Z"
    d = _ask_json(capsys, fixture["art"], "alpha as of 2022")
    assert d["answer"] == "1.2"
    # relative to the HEAD commit date (2023-01-01), never the wall clock
    d = _ask_json(capsys, fixture["art"], "what was alpha 2 years ago")
    assert d["t_iso"] == "2021-01-01T00:00:00Z" and d["answer"] == "1.0"
    d = _ask_json(capsys, fixture["art"], "alpha 6 months ago")
    assert d["answer"] == "1.1" and d["restoration"] is True


def test_record_asof_rev(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "alpha at HEAD~1")
    assert d["t_iso"] == "2022-06-01T00:00:00Z"
    assert d["answer"] == "1.1" and d["restoration"] is True
    sha = subprocess.run(
        ["git", "-C", str(fixture["repo"]), "rev-parse", "HEAD~2"],
        capture_output=True, text=True).stdout.strip()
    d = _ask_json(capsys, fixture["art"], f"what was alpha at {sha[:12]}")
    assert d["answer"] == "1.2"


def test_record_asof_before_history(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "what was alpha on 2019-01-01")
    # the record's opening segment has an unknown start (corpus contract)
    assert d["answer"] == "1.0"
    assert d["since"]["date"] is None
    assert "before the recorded history" in d["text"]


def test_record_succession(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "what replaced alpha")
    assert d["op"] == "succ_next"
    assert d["answer"] == "1.3" and d["replaced"] == "1.1"
    assert d["on"]["date"] == "2023-01-01" and d["on"]["ref"]
    d2 = _ask_json(capsys, fixture["art"], "what came after alpha")
    assert d2["answer"] == d["answer"]

    d = _ask_json(capsys, fixture["art"], "what did alpha replace")
    assert d["op"] == "succ_prev" and d["answer"] == "1.1"
    assert d["since"]["date"] == "2022-06-01"
    assert d["until"]["date"] == "2023-01-01"
    d2 = _ask_json(capsys, fixture["art"], "what came before alpha")
    assert d2["answer"] == d["answer"]
    # a retracted field: nothing replaced it, and that is said plainly
    d = _ask_json(capsys, fixture["art"], "what replaced rule:log_format")
    assert d["answer"] is None and d["retracted"] is True
    assert "nothing replaced it" in d["text"]


def test_record_history(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "when did alpha change")
    assert d["op"] == "history" and d["n_changes"] == 4
    kinds = [e["kind"] for e in d["events"]]
    assert kinds == ["opening", "changed", "changed", "restored", "changed"]
    assert d["events"][3]["date"] == "2022-06-01"
    assert "[RESTORED]" in d["text"]
    d2 = _ask_json(capsys, fixture["art"], "history of alpha")
    assert d2["events"] == d["events"]


def test_record_status(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "is alpha current")
    assert d["op"] == "status" and d["current"] is True
    assert d["answer"] == "1.3" and d["since"]["date"] == "2023-01-01"
    assert d["zombie"] is False and d["n_dead"] == 3
    # a retracted rule is NOT current, and says so with the evidence
    d = _ask_json(capsys, fixture["art"], "is rule:log_format current")
    assert d["current"] is False and d["answer"] is None
    assert "NOT current" in d["text"] and "retracted" in d["text"]
    assert "single-line JSON" in d["text"]   # the last held value cited


def test_record_zombies(fixture, capsys):
    d = _ask_json(capsys, fixture["art"], "any zombies?")
    assert d["op"] == "zombies"
    assert d["counts"]["zombies"] == 1
    z = d["zombies"][0]
    assert (z["entity"], z["field"], z["value"]) == \
        ("requirements.txt", "alpha", "1.1")
    assert z["retracted"][:10] == "2022-01-01"
    assert z["restored"][:10] == "2022-06-01"
    assert z["dead_again"] is True          # 1.1 died again at c4
    assert "dead again now" in d["text"]


def test_record_text_mode_cites_the_receipt(fixture, capsys):
    rc, out, _ = _ask(capsys, fixture["art"],
                      "what was alpha on 2021-08-01")
    assert rc == 0
    assert "requirements.txt · alpha = '1.1'" in out
    assert "@" in out                        # the commit sha rides the answer
    assert "state_root sha256:" in out


def test_record_mode_needs_no_torch(fixture, capsys, monkeypatch):
    """The default mode is a pure record read — importing torch would break
    the no-key no-GPU wow path, so it must never happen."""
    import builtins
    real_import = builtins.__import__

    def guard(name, *a, **k):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("record mode imported torch")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", guard)
    rc, out, _ = _ask(capsys, fixture["art"], "any zombies?")
    assert rc == 0


# --- 5. the witness stand (offline: HTTP mocked) -----------------------------------

def _mock_witness(monkeypatch, prose):
    import sagrada_distill.witness as stand
    seen = {}

    def fake(model, content, key, timeout=120):
        seen["model"], seen["prompt"], seen["key"] = model, content, key
        return prose, {"prompt_tokens": 7, "completion_tokens": 3}

    monkeypatch.setattr(stand, "_openrouter", fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-never-logged")
    return seen


def test_witness_agrees(fixture, capsys, monkeypatch):
    seen = _mock_witness(monkeypatch,
                         "It held 1.1 then.\nANSWER: 1.1\nCONFIDENCE: 90")
    rc, out, _ = _ask(capsys, fixture["art"],
                      "what was alpha on 2021-08-01",
                      "--witness", "test/model")
    assert rc == 0
    assert "✓ AGREES WITH THE RECORD" in out
    # BYOK discipline: the key reached the caller and NOTHING else
    assert seen["key"] == "sk-secret-never-logged"
    assert "sk-secret-never-logged" not in out
    # the same question + the ctx-style serialized timeline went to the model
    assert "HISTORY:" in seen["prompt"]
    assert "what was alpha on 2021-08-01" in seen["prompt"]
    assert "alpha = 1.1" in seen["prompt"]   # the timeline lines
    assert "ANSWER:" in seen["prompt"]       # the contract block


def test_witness_contradicts_shows_the_receipt_backed_truth(
        fixture, capsys, monkeypatch):
    _mock_witness(monkeypatch, "ANSWER: 1.3\nCONFIDENCE: 80")
    rc, out, _ = _ask(capsys, fixture["art"],
                      "what was alpha on 2021-08-01",
                      "--witness", "test/model")
    assert rc == 0
    assert "✗ CONTRADICTS THE RECORD" in out
    assert "alpha = '1.1'" in out            # the record's truth, cited
    assert "state_root sha256:" in out       # receipt-backed
    assert "sagrada_distill.er1_verify" in out


def test_witness_abstains(fixture, capsys, monkeypatch):
    _mock_witness(monkeypatch, "I cannot tell.\nANSWER: UNKNOWN")
    rc, out, _ = _ask(capsys, fixture["art"],
                      "what was alpha on 2021-08-01",
                      "--witness", "test/model")
    assert rc == 0
    assert "ABSTAINED" in out


def test_witness_parse_law_is_the_frozen_e1_law(fixture, capsys,
                                                monkeypatch):
    """Substring + multi-candidate behave exactly as the frozen answer
    grading law defines them (imported read-only, never re-implemented)."""
    # 'version 1.3 final' -> norm_key '13final'; unique substring hit '13'
    _mock_witness(monkeypatch, "ANSWER: version 1.3 final\nCONFIDENCE: 60")
    rc, out, _ = _ask(capsys, fixture["art"],
                      "what was alpha on 2021-08-01",
                      "--witness", "test/model", "--json")
    assert rc == 0
    assert "✗ CONTRADICTS THE RECORD" in out
    graded = json.loads(out[out.index("{"):])["graded"]
    assert graded["rule"] == "substring" and graded["pick"] == "13"


def test_witness_requires_env_key(fixture, capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    rc, _, err = _ask(capsys, fixture["art"], "is alpha current",
                      "--witness", "test/model")
    assert rc == 2
    assert "OPENROUTER_API_KEY" in err


def test_witness_refuses_unvalued_ops(fixture, capsys, monkeypatch):
    _mock_witness(monkeypatch, "ANSWER: A")
    rc, _, err = _ask(capsys, fixture["art"], "any zombies?",
                      "--witness", "test/model")
    assert rc == 2 and "witness" in err


# --- 6. --mind: the trained head over the same grammar -----------------------------

def test_mind_mode_answers_asof(fixture, capsys):
    pytest.importorskip("torch")
    assert cli.main(["distill", str(fixture["art"]), "--arm", "memory",
                         "--seed", "3", "--epochs", "2"]) == 0
    d = _ask_json(capsys, fixture["art"], "what was alpha on 2021-08-01",
                  "--mind")
    assert d["query"] == "as-of"
    assert d["title"] == "requirements.txt" and d["field"] == "alpha"
    assert d["answer"] in ("1.0", "1.1", "1.2", "1.3")
    assert 0.0 <= d["confidence"] <= 1.0


def test_mind_mode_rejects_non_asof(fixture, capsys):
    rc, _, err = _ask(capsys, fixture["art"], "any zombies?", "--mind")
    assert rc == 2 and "--mind" in err
