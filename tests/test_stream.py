"""The claim-stream substrate + git sources (offline, no torch).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_stream.py -q
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from sagrada_distill import cli, corpus as corpus_mod, verbs
from sagrada_distill.stream import (
    ClaimStream, norm_key, norm_key_repo, normalize)


# --- N1/N2 normalization ----------------------------------------------------

def test_normalize_strips_and_folds():
    assert normalize("  <br/> JavaScript  ") == "JavaScript"
    assert normalize("") is None
    assert normalize(None) is None
    # cosmetic: display differs, key equal
    assert norm_key("Javascript") == norm_key("JavaScript")


def test_key_preserves_plus_and_hash():
    # C and C++ must NOT collide
    assert norm_key("C") != norm_key("C++")
    assert norm_key("C#") != norm_key("C")
    assert norm_key("C++") != norm_key("C#")


def test_plain_key_collapses_version_separators():
    # DOCUMENTS the collision the plain N2 key has by design (prose-ish
    # values): version separators drop, so these all collide.
    assert norm_key("1.2.3") == norm_key("1.23") == norm_key("12.3") == "123"


def test_repo_key_separates_versions():
    # the fix: the repo comparison key KEEPS ". - / : _", so distinct
    # pinned versions stay distinct claim surfaces.
    assert norm_key_repo("1.2.3") != norm_key_repo("1.23")
    assert norm_key_repo("1.2.3") != norm_key_repo("12.3")
    assert norm_key_repo("1.2.3") == "1.2.3"
    # path- and time-shaped values keep their structure too
    assert norm_key_repo("a/b/c") == "a/b/c"
    assert norm_key_repo("2021-01-02") == "2021-01-02"
    # still folds cosmetic case + semver range operators
    assert norm_key_repo("1.2.3") == norm_key_repo("^1.2.3") == norm_key_repo("~1.2.3")
    # and still keeps the +/# distinction
    assert norm_key_repo("C") != norm_key_repo("C++")


def test_repo_key_rescues_zombie_grain():
    """Outcome-changing proof: a dependency 1.2.3 -> 1.23 -> 1.2.3 is a real
    downgrade+restoration (1.23 becomes a dead zombie pin). Under the plain
    key all three fold to "123" -> ONE segment, restoration erased. Under
    the repo key the grain survives."""
    snaps = [
        (0, "2021-01-01T00:00:00Z", "c0", {"pkg": "1.2.3"}),
        (1, "2021-06-01T00:00:00Z", "c1", {"pkg": "1.23"}),   # bump
        (2, "2022-01-01T00:00:00Z", "c2", {"pkg": "1.2.3"}),  # revert -> restore
    ]
    # plain key: collision hides the churn entirely
    plain = ClaimStream.from_snapshots("r", "dependencies", snaps)
    assert len(plain.substantive("pkg")) == 0        # looks like no change
    assert plain.dead["pkg"] == set()                # no zombie detected

    # repo key: the downgrade + restoration are recovered
    repo = ClaimStream.from_snapshots("r", "dependencies", snaps,
                                      key_fn=norm_key_repo)
    assert repo.current_value("pkg") == "1.2.3"
    assert norm_key_repo("1.23") in repo.dead["pkg"]   # the zombie pin
    assert len(repo.restorations("pkg")) == 1


# --- from_events + timelines ------------------------------------------------

def _rows(field, seq):
    """seq = [(idx, ts, old, new)] -> corpus-style rows."""
    return [{"title": "E", "field": field, "idx": i, "ts": ts,
             "revid": f"r{i}", "old": o, "new": n} for (i, ts, o, n) in seq]


def test_from_events_folds_cosmetic_churn():
    rows = _rows("engine", [
        (1, "2020-01-01T00:00:00Z", "Blink", "WebKit"),
        (2, "2020-06-01T00:00:00Z", "WebKit", "webkit"),   # cosmetic
    ])
    s = ClaimStream.from_events("E", "software", rows)
    segs = s.fields["engine"]
    assert [seg["key"] for seg in segs] == [norm_key("Blink"), norm_key("WebKit")]
    assert segs[-1]["cosmetic_churn"] == 1
    assert segs[-1]["value"] == "webkit"   # display follows the surface


def test_restoration_and_dead():
    rows = _rows("leader", [
        (1, "2019-01-01T00:00:00Z", "Alice", "Bob"),
        (2, "2020-01-01T00:00:00Z", "Bob", "Alice"),      # restoration of Alice
    ])
    s = ClaimStream.from_events("E", "country", rows)
    segs = s.fields["leader"]
    assert segs[-1]["value"] == "Alice"
    assert segs[-1]["restoration"] is True
    # Bob is dead (superseded, not current); Alice is current
    assert norm_key("Bob") in s.dead["leader"]
    assert norm_key("Alice") not in s.dead["leader"]


def test_from_events_matches_corpus_fold():
    """The stream substrate and the corpus loader's plain fold agree on
    every semantic field (the loader adds no `ref`/`opening` keys)."""
    events = []
    for i, (o, n) in enumerate([("Alpha", "Beta"), ("Beta", "beta"),
                                ("beta", "Gamma"), ("Gamma", "Alpha")],
                               start=1):
        events.append({"title": "E", "field": "status", "idx": i,
                       "ts": f"20{20 + i:02d}-01-01T00:00:00Z",
                       "revid": f"r{i}", "old": o, "new": n})

    def project(segs):
        return [(s["start_idx"], s["start_ts"], s["value"], s["key"],
                 s["cosmetic_churn"], s.get("restoration")) for s in segs]

    ref = {}
    for f, segs in corpus_mod.timelines(events).items():
        segs, dead = corpus_mod.annotate(segs)
        ref[f] = (project(segs), dead)

    s = ClaimStream.from_events("E", "contested", events)
    for f, (ref_segs, ref_dead) in ref.items():
        assert project(s.fields[f]) == ref_segs, f"timeline drift on {f}"
        assert s.dead[f] == ref_dead, f"dead-key drift on {f}"


# --- from_snapshots (git-native path) ---------------------------------------

def test_from_snapshots_opening_and_downgrade():
    snaps = [
        (0, "2021-01-01T00:00:00Z", "c0", {"requests": "2.0"}),
        (1, "2021-06-01T00:00:00Z", "c1", {"requests": "2.1"}),
        (2, "2022-01-01T00:00:00Z", "c2", {"requests": "2.0"}),   # downgrade
    ]
    s = ClaimStream.from_snapshots("repo", "dependencies", snaps)
    segs = s.fields["requests"]
    # opening segment carries the REAL first version idx/ts (not None)
    assert segs[0]["start_idx"] == 0
    assert segs[0]["start_ts"] == "2021-01-01T00:00:00Z"
    assert [seg["value"] for seg in segs] == ["2.0", "2.1", "2.0"]
    # the downgrade back to 2.0 is a restoration; 2.1 is now dead
    assert segs[-1]["restoration"] is True
    assert norm_key("2.1") in s.dead["requests"]
    # derived events round-trip to corpus rows
    rows = s.to_rows()
    assert rows[0]["old"] == "2.0" and rows[0]["new"] == "2.1"
    assert rows[0]["title"] == "repo" and rows[0]["revid"] == "c1"


def test_to_page_feeds_gen_page():
    """Interop: a stream's page dict is accepted by the question generator
    without modification."""
    from sagrada_distill.queries import gen_page
    snaps = []
    vals = ["1.0", "1.1", "1.2", "1.1", "2.0", "2.1"]
    for i, v in enumerate(vals):
        snaps.append((i, f"20{18 + i}-03-01T00:00:00Z", f"c{i}",
                      {"version": v, "channel": "stable" if i % 2 else "beta"}))
    s = ClaimStream.from_snapshots("proj", "config", snaps)
    page = s.to_page()
    assert set(page) == {"meta", "fields", "dead"}
    for segs in page["fields"].values():
        for seg in segs:
            assert {"start_idx", "start_ts", "value", "key",
                    "cosmetic_churn", "restoration"} <= set(seg)
    qs = gen_page("proj", page, seed=99)
    assert isinstance(qs, list) and qs


# --- git source adapter -----------------------------------------------------

def _run(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t",
                        "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})


def _commit(cwd, path, content, msg, date="2021-01-01T00:00:00"):
    (Path(cwd) / path).write_text(content)
    _run(cwd, "git", "add", path)
    _run(cwd, "git", "commit", "-m", msg, "--date", date)


def test_git_repo_streams_dependencies(tmp_path):
    if subprocess.run(["git", "--version"], capture_output=True).returncode:
        pytest.skip("git not available")
    from sagrada_distill.sources import git_repo_streams

    repo = tmp_path / "r"
    repo.mkdir()
    _run(repo, "git", "init", "-q")
    _commit(repo, "requirements.txt", "requests==2.0\nnumpy==1.24\n", "v0")
    _commit(repo, "requirements.txt", "requests==2.1\nnumpy==1.24\n", "bump requests")
    _commit(repo, "requirements.txt", "requests==2.0\nnumpy==1.24\n", "revert requests")

    streams = git_repo_streams(str(repo))
    assert len(streams) == 1
    s = streams[0]
    assert s.category == "dependencies"
    # numpy never changed -> single opening segment, no dead keys
    assert len(s.substantive("numpy")) == 0
    assert s.dead["numpy"] == set()
    # requests: bumped then reverted -> restoration, 2.1 dead, current 2.0.
    # The git source layer uses the repo comparison key (norm_key_repo).
    assert s.current_value("requests") == "2.0"
    assert norm_key_repo("2.1") in s.dead["requests"]
    assert len(s.restorations("requests")) == 1


def test_parsers_lockfiles_and_toml_manifests():
    from sagrada_distill.sources import (
        _toml_package_array, parse_cargo_toml, parse_package_lock,
        parse_pyproject, parse_yarn_lock)

    # package-lock v2/v3: `packages` map, nested installs stay distinct
    v3 = json.dumps({"lockfileVersion": 3, "packages": {
        "": {"name": "root", "version": "0.0.1"},
        "node_modules/react": {"version": "18.2.0"},
        "node_modules/a/node_modules/react": {"version": "17.0.2"}}})
    got = parse_package_lock(v3)
    assert got["react"] == "18.2.0"
    assert got["a/node_modules/react"] == "17.0.2"
    # v1: recursive dependencies tree
    v1 = json.dumps({"lockfileVersion": 1, "dependencies": {
        "left-pad": {"version": "1.3.0",
                     "dependencies": {"x": {"version": "0.1.0"}}}}})
    got = parse_package_lock(v1)
    assert got["left-pad"] == "1.3.0" and got["left-pad/node_modules/x"] == "0.1.0"

    # poetry.lock / uv.lock / Cargo.lock share the [[package]] array shape;
    # a duplicate crate at two versions folds to a sorted set value
    lock = ('[[package]]\nname = "serde"\nversion = "1.0.0"\n'
            '[[package]]\nname = "syn"\nversion = "1.0.99"\n'
            '[[package]]\nname = "syn"\nversion = "2.0.0"\n')
    got = _toml_package_array(lock)
    assert got["serde"] == "1.0.0" and got["syn"] == "1.0.99, 2.0.0"
    assert _toml_package_array("not = toml [") == {}

    # yarn.lock classic + berry
    yarn = ('# yarn lockfile v1\n\n'
            '"@babel/core@^7.0.0", "@babel/core@^7.1.0":\n'
            '  version "7.12.3"\n\n'
            'lodash@^4.17.0:\n  version "4.17.21"\n')
    got = parse_yarn_lock(yarn)
    assert got["@babel/core"] == "7.12.3" and got["lodash"] == "4.17.21"
    berry = '"chalk@npm:^5.0.0":\n  version: 5.3.0\n'
    assert parse_yarn_lock(berry)["chalk"] == "5.3.0"

    # pyproject: PEP 621 + optional groups + poetry tables
    py = ('[project]\ndependencies = ["requests>=2.31", "flask"]\n'
          '[project.optional-dependencies]\ndev = ["pytest==8.0.0"]\n'
          '[tool.poetry.dependencies]\nnumpy = "^1.26"\n'
          '[tool.poetry.group.docs.dependencies]\n'
          'sphinx = { version = "7.0" }\n')
    got = parse_pyproject(py)
    assert got == {"requests": "2.31", "dev:pytest": "8.0.0",
                   "numpy": "^1.26", "docs:sphinx": "7.0"}

    # Cargo.toml: scope prefixes; path-only deps skipped
    cargo = ('[dependencies]\nserde = "1.0"\n'
             'tokio = { version = "1.38", features = ["full"] }\n'
             'local = { path = "../local" }\n'
             '[dev-dependencies]\nproptest = "1.4"\n'
             '[workspace.dependencies]\nanyhow = "1.0"\n')
    got = parse_cargo_toml(cargo)
    assert got == {"serde": "1.0", "tokio": "1.38", "dev:proptest": "1.4",
                   "workspace:anyhow": "1.0"}


def test_batched_walk_matches_plain_walker(tmp_path):
    """The 2-subprocess batched walker returns byte-identical versions to
    the per-commit `git show` walker it replaces."""
    if subprocess.run(["git", "--version"], capture_output=True).returncode:
        pytest.skip("git not available")
    from sagrada_distill.gitwalk import walk_file_history
    from sagrada_distill.sources import _walk_history_batched

    repo = tmp_path / "r"
    repo.mkdir()
    _run(repo, "git", "init", "-q")
    _commit(repo, "requirements.txt", "a==1\n", "v0")
    _commit(repo, "requirements.txt", "a==2\nb==1\n", "v1")
    _commit(repo, "other.txt", "x\n", "unrelated")
    _commit(repo, "requirements.txt", "a==1\nb==1\n", "v2")

    assert (_walk_history_batched(str(repo), "requirements.txt")
            == walk_file_history(str(repo), "requirements.txt"))
    assert _walk_history_batched(str(repo), "no_such_file.txt") == []


def test_git_repo_streams_discovers_subdir_lockfiles(tmp_path):
    if subprocess.run(["git", "--version"], capture_output=True).returncode:
        pytest.skip("git not available")
    from sagrada_distill.sources import git_repo_streams

    repo = tmp_path / "r"
    (repo / "pkg").mkdir(parents=True)
    _run(repo, "git", "init", "-q")
    _commit(repo, "pkg/requirements.txt", "requests==2.0\n", "v0")
    _commit(repo, "pkg/requirements.txt", "requests==2.1\n", "v1")

    streams = git_repo_streams(str(repo))
    assert [s.entity for s in streams] == ["pkg/requirements.txt"]
    assert streams[0].current_value("requests") == "2.1"


def test_kit_loader_preserves_repo_grain_end_to_end(tmp_path):
    """THE round-trip regression: a pin 1.2.3 -> 1.23 -> 1.2.3 folds to one
    "123" segment under the PLAIN fold, so the kit's own loader must honor
    the corpus meta's `norm_key: repo` and rebuild the zombie/restoration
    grain `transform` detected — otherwise distill/ask train on an erased
    timeline."""
    if subprocess.run(["git", "--version"], capture_output=True).returncode:
        pytest.skip("git not available")

    repo = tmp_path / "r"
    repo.mkdir()
    _run(repo, "git", "init", "-q")

    def _dated_commit(content, msg, date):
        (repo / "requirements.txt").write_text(content)
        _run(repo, "git", "add", "requirements.txt")
        subprocess.run(["git", "commit", "-m", msg], cwd=repo, check=True,
                       capture_output=True,
                       env={**os.environ, "GIT_AUTHOR_NAME": "t",
                            "GIT_AUTHOR_EMAIL": "t@t",
                            "GIT_COMMITTER_NAME": "t",
                            "GIT_COMMITTER_EMAIL": "t@t",
                            "GIT_AUTHOR_DATE": date,
                            "GIT_COMMITTER_DATE": date})

    # distinct committer dates: as-of banding needs a real time span
    _dated_commit("pkg==1.2.3\n", "v0", "2021-01-01T00:00:00Z")
    _dated_commit("pkg==1.23\n", "bump", "2021-06-01T00:00:00Z")
    _dated_commit("pkg==1.2.3\n", "revert", "2022-01-01T00:00:00Z")

    out = tmp_path / "corpus"
    assert cli.main(["transform", str(repo), "--out", str(out),
                     "--legacy-corpus", "--color", "never"]) == 0

    # the meta line records which comparison key wrote the corpus
    meta = json.loads(open(out / "requirements.txt.jsonl").readline())
    assert meta["norm_key"] == "repo"

    # plain fold: grain erased — documents WHY the kit loader exists
    plain = corpus_mod.load_corpus(str(out), check_manifest=True)
    assert len(plain["requirements.txt"]["fields"]["pkg"]) == 1
    assert plain["requirements.txt"]["dead"]["pkg"] == set()

    # kit loader: zombie + restoration survive the round trip
    pages = verbs._load_pages(out, check_manifest=True)
    segs = pages["requirements.txt"]["fields"]["pkg"]
    assert [s["key"] for s in segs] == ["1.2.3", "1.23", "1.2.3"]
    assert segs[-1]["restoration"] is True
    assert pages["requirements.txt"]["dead"]["pkg"] == {"1.23"}

    # and the question generator consumes the rebuilt page unchanged
    from sagrada_distill.queries import gen_page
    qs = gen_page("requirements.txt", pages["requirements.txt"], seed=99)
    assert isinstance(qs, list)
