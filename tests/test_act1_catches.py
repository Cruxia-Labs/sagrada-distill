"""Act-1 terminal output + card (M-catches) — no model, no key, no torch.

`transform` must END with the three blocks: the zombie ledger (✗ CAUGHT
blocks with retract/re-add evidence), the braid (top-K trajectories,
[RESTORED] flagged), and ONE honest summary line — red when catches exist,
the honest zero when they don't. The card is a single self-contained HTML
file: no scripts, no external fetches. --demo plants the sample fixture
and labels everything DEMO.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_act1_catches.py -q
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from sagrada_distill import cli
from sagrada_distill.fixture import build_fixture

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")


def _transform(repo, out, *extra):
    return cli.main(["transform", str(repo), "--out", str(out),
                         "--color", "never", *extra])


def test_act1_blocks_on_the_fixture(tmp_path, capsys):
    repo = tmp_path / "repo"
    build_fixture(str(repo))
    assert _transform(repo, tmp_path / "a.crux") == 0
    out = capsys.readouterr().out

    # 1. the zombie ledger: the planted retract→re-add, with both dates
    assert "✗ CAUGHT [DEAD VALUE CAME BACK]  CLAUDE.md · deploy_target" in out
    assert "retracted 2026-01-19 @" in out
    assert "re-added 2026-01-26 @" in out
    assert "✗ CAUGHT [DEAD VALUE]  AGENTS.md · code_review" in out
    # a retraction later followed by a different value is disclosed as such
    assert "the field now says" in out          # commit_style reworded
    # 2. the braid: date-annotated chains, the re-add flagged
    assert "THE BRAID — top 3 trajectories" in out
    assert "[RESTORED]" in out
    assert "(retracted)" in out                 # the gap segment renders
    assert "(opening)" in out
    # 3. one honest line, LAST content before the dim receipt footer
    assert re.search(r"CRUX repo: 7 change events · 5 CAUGHT "
                     r"\(1 came back · 4 dead\)", out)
    assert "state_root sha256:" in out
    # --color never => no ANSI anywhere
    assert "\033[" not in out


def test_act1_honest_zero(tmp_path, capsys):
    repo = tmp_path / "r"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, env=env)
    (repo / "requirements.txt").write_text("requests==2.31\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env)
    subprocess.run(["git", "commit", "-q", "-m", "c0"], cwd=repo, check=True,
                   capture_output=True, env=env)
    assert _transform(repo, tmp_path / "z.crux") == 0
    out = capsys.readouterr().out
    assert "✗ CAUGHT" not in out
    assert "0 CAUGHT" in out and "honest zero" in out


def test_ansi_color_when_forced(tmp_path, capsys):
    repo = tmp_path / "repo"
    build_fixture(str(repo))
    assert cli.main(["transform", str(repo), "--out",
                         str(tmp_path / "c.crux"), "--color", "always"]) == 0
    out = capsys.readouterr().out
    assert "\033[31m✗ CAUGHT\033[0m" in out      # exhibit's _red idiom
    assert "\033[31m [RESTORED]\033[0m" in out
    assert "\033[2m" in out                       # _dim detail lines


def test_html_card_is_self_contained(tmp_path, capsys):
    repo = tmp_path / "repo"
    build_fixture(str(repo))
    art = tmp_path / "h.crux"
    assert _transform(repo, art, "--html") == 0
    capsys.readouterr()
    card = (art / "report" / "act1.html").read_text()
    low = card.lower()
    assert "<script" not in low
    assert "http://" not in low and "https://" not in low
    assert 'src="' not in low and "@import" not in low
    assert "✗ 5 CAUGHT" in card
    assert "deploy_target" in card
    assert "[RESTORED]" in card
    assert "state_root" in card
    assert "DEMO" not in card
    # mind/report are outside the contract: the card never breaks verification
    from sagrada_distill import crux
    crux.verify_artifact(art)


def test_demo_flag_needs_no_repo(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["transform", "--demo", "--html",
                         "--color", "never",
                         "--out", str(tmp_path / "d.crux")]) == 0
    out = capsys.readouterr().out
    assert "DEMO — synthetic fixture history" in out
    assert "CRUX demo-fixture:" in out
    assert "✗ CAUGHT" in out
    card = (tmp_path / "d.crux" / "report" / "act1.html").read_text()
    assert ">DEMO<" in card


def test_transform_without_repo_or_demo_errors(capsys):
    assert cli.main(["transform", "--color", "never"]) == 2
    assert "needs a REPO path (or --demo)" in capsys.readouterr().err


def test_top_k_caps_the_braid(tmp_path, capsys):
    repo = tmp_path / "repo"
    build_fixture(str(repo))
    assert _transform(repo, tmp_path / "k.crux", "--top-k", "1") == 0
    out = capsys.readouterr().out
    assert "THE BRAID — top 1 trajectories" in out
    braid = out.split("THE BRAID")[1]
    assert len(re.findall(r"^  CLAUDE\.md · ", braid, re.M)) == 1
