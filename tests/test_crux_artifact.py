"""The `.crux` artifact (schema crux/v0) — layout, determinism, receipts.

The load-bearing invariant is the DETERMINISM CONTRACT: everything in the
artifact except mind/ and report/ is a pure function of the source repo HEAD,
so two transforms of the same HEAD are byte-identical — asserted here by
running transform twice and diffing every file. The planted fixture repo
(byte-stable commit SHAs, retract→re-add history) is the ground
truth: its planted zombies must land in catches.json with the right dates.

Torch-free: `transform` never imports torch, so these run on any env.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_crux_artifact.py -q
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sagrada_distill import cli, crux, verbs
from sagrada_distill.fixture import build_fixture

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")


@pytest.fixture(scope="module")
def fixture_repo(tmp_path_factory):
    repo = tmp_path_factory.mktemp("fx") / "repo"
    build_fixture(str(repo))
    return repo


@pytest.fixture(scope="module")
def artifact(fixture_repo, tmp_path_factory):
    out = tmp_path_factory.mktemp("art") / "fixture.crux"
    assert cli.main(["transform", str(fixture_repo),
                         "--out", str(out)]) == 0
    return out


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_layout_and_manifest(artifact):
    man = json.loads((artifact / "manifest.json").read_text())
    assert man["schema"] == "crux/v0"
    assert man["kit_version"] == f"sagrada-distill/{verbs.DISTILL_REV}"
    assert man["source"]["head"] and man["source"]["head_date"]
    assert man["state_root"].startswith("sha256:")
    # the corpus lives under events/, drift-guarded by its own manifest
    assert (artifact / "events" / "CORPUS_MANIFEST.json").exists()
    assert list((artifact / "events").glob("*.jsonl"))
    assert (artifact / "timelines.json").exists()
    assert (artifact / "catches.json").exists()
    assert (artifact / man["receipt"]).exists()
    # the hooks exist and stay OUTSIDE the determinism contract
    assert (artifact / "mind").is_dir() and (artifact / "report").is_dir()
    assert not any(k.startswith(("mind/", "report/")) for k in man["files"])
    # counts are consistent with catches.json
    catches = json.loads((artifact / "catches.json").read_text())
    for k, v in catches["counts"].items():
        assert man["counts"][k] == v
    # full offline recompute: every sha256 + the state_root vs the receipt
    crux.verify_artifact(artifact)


def test_manifest_hashes_fail_loud_on_drift(artifact, tmp_path):
    tampered = tmp_path / "t.crux"
    shutil.copytree(artifact, tampered)
    p = tampered / "catches.json"
    p.write_text(p.read_text().replace("zombies", "zombiez", 1))
    with pytest.raises(RuntimeError, match="crux drift"):
        crux.verify_artifact(tampered)


def test_transform_is_byte_deterministic(fixture_repo, artifact, tmp_path):
    """Two transforms of the same HEAD -> byte-identical artifacts (the
    receipt included: its created_at is the HEAD commit date, its key the
    deterministic ephemeral key)."""
    again = tmp_path / "again.crux"
    assert cli.main(["transform", str(fixture_repo),
                         "--out", str(again)]) == 0
    a, b = _tree(artifact), _tree(again)
    assert sorted(a) == sorted(b)
    diff = [k for k in a if a[k] != b[k]]
    assert diff == []


def test_catches_carry_the_planted_evidence(artifact):
    """The fixture plants deploy_target retract (c3, 2026-01-19) → verbatim
    re-add (c4, 2026-01-26): a zombie with both dates. code_review is
    retracted and never returns: a dead value with its retract date."""
    catches = json.loads((artifact / "catches.json").read_text())

    z = [c for c in catches["zombies"]
         if c["entity"] == "CLAUDE.md" and c["field"] == "deploy_target"]
    assert len(z) == 1
    assert z[0]["retracted"]["ts"][:10] == "2026-01-19"
    assert z[0]["restored"]["ts"][:10] == "2026-01-26"
    assert z[0]["retracted"]["ref"] and z[0]["restored"]["ref"]
    assert z[0]["dead_again"] is False

    d = [c for c in catches["dead"]
         if c["entity"] == "AGENTS.md" and c["field"] == "code_review"]
    assert len(d) == 1
    assert d[0]["retracted"]["ts"][:10] == "2026-01-19"
    assert d[0]["came_back"] is False
    # retry_policy was revised twice -> two dead values on one field
    rp = [c for c in catches["dead"] if c["field"] == "retry_policy"]
    assert len(rp) == 2

    # the deploy_target zombie is exactly one catch, not two
    n_distinct = len({(c["entity"], c["field"], c["key"])
                      for c in catches["zombies"] + catches["dead"]})
    assert catches["counts"]["catches"] == n_distinct


def test_timelines_match_kit_fold(artifact):
    tl = json.loads((artifact / "timelines.json").read_text())
    pages = verbs._load_pages(artifact / "events", check_manifest=True)
    assert sorted(tl["pages"]) == sorted(pages)
    page = tl["pages"]["CLAUDE.md"]
    assert page["norm_key"] == "repo"
    # retract -> re-add renders as value / GAP / value (N3: blanking is a
    # real event); the gap keeps it a zombie without making it an N4
    # restoration (no substantive different value in between)
    segs = page["fields"]["deploy_target"]
    assert segs == pages["CLAUDE.md"]["fields"]["deploy_target"]
    assert [s["key"] is None for s in segs] == [False, True, False]
    assert segs[0]["key"] == segs[2]["key"]
    assert not any(s.get("restoration") for s in segs)
    assert "deploy_target" not in page["restorations"]
    # dead lists are sorted for byte-stable JSON
    assert page["dead"]["retry_policy"] == sorted(page["dead"]["retry_policy"])


def test_receipt_verifies_under_the_frozen_er1_verifier(artifact):
    man = json.loads((artifact / "manifest.json").read_text())
    receipt_path = artifact / man["receipt"]
    import sagrada_distill
    verifier = Path(
        sagrada_distill.__file__).resolve().parent / "er1_verify.py"
    out = subprocess.run([sys.executable, str(verifier), str(receipt_path)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "VERIFIED" in out.stdout
    # and the receipt's state_root is the manifest's
    receipt = json.loads(receipt_path.read_text())
    assert receipt["pre_state_root"] == man["state_root"]
    assert receipt["key_tier"] == "ephemeral"


def test_verbs_resolve_the_artifact(artifact):
    """Every other verb accepts the artifact: it resolves to events/."""
    assert crux.is_artifact(artifact)
    assert crux.resolve_corpus(artifact) == artifact / "events"
    assert crux.resolve_corpus(artifact / "events") == artifact / "events"
    # the kit loader reads the artifact's corpus under the drift guard
    pages = verbs._load_pages(crux.resolve_corpus(artifact),
                                check_manifest=True)
    assert "CLAUDE.md" in pages


def test_distill_defaults_into_the_mind_hook(tmp_path):
    torch = pytest.importorskip("torch")  # noqa: F841
    import os

    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

    def commit(content, msg, date):
        (repo / "requirements.txt").write_text(content)
        subprocess.run(["git", "add", "requirements.txt"], cwd=repo,
                       check=True, env=env)
        subprocess.run(["git", "commit", "-q", "-m", msg], cwd=repo,
                       check=True, capture_output=True,
                       env={**env, "GIT_AUTHOR_DATE": date,
                            "GIT_COMMITTER_DATE": date})

    commit("alpha==1.0\nbeta==0.1\n", "c0", "2020-01-01T00:00:00Z")
    commit("alpha==1.1\nbeta==0.1\n", "c1", "2020-06-01T00:00:00Z")
    commit("alpha==1.2\nbeta==0.2\n", "c2", "2021-01-01T00:00:00Z")
    commit("alpha==1.1\nbeta==0.3\n", "c3", "2021-06-01T00:00:00Z")   # zombie
    commit("alpha==1.3\nbeta==0.3\n", "c4", "2022-01-01T00:00:00Z")

    art = tmp_path / "r.crux"
    assert cli.main(["transform", str(repo), "--out", str(art)]) == 0
    catches = json.loads((art / "catches.json").read_text())
    assert catches["counts"]["zombies"] == 1          # the alpha 1.1 re-pin
    assert catches["counts"]["restorations"] == 1     # …is an N4 restoration
    # with no --out, a .crux corpus distills into its own mind/ hook
    assert cli.main(["distill", str(art), "--arm", "memory",
                         "--seed", "3", "--epochs", "1"]) == 0
    assert (art / "mind" / "student.pt").exists()
    man = json.loads((art / "mind" / "manifest.json").read_text())
    assert Path(man["corpus"]) == (art / "events").resolve()
    # mind/ stays outside the determinism contract: the artifact manifest
    # still verifies bit-for-bit after distill wrote weights
    crux.verify_artifact(art)


def test_legacy_corpus_flag_keeps_flat_shape(fixture_repo, tmp_path):
    out = tmp_path / "flat"
    assert cli.main(["transform", str(fixture_repo), "--out", str(out),
                         "--legacy-corpus"]) == 0
    assert (out / "CORPUS_MANIFEST.json").exists()
    assert list(out.glob("*.jsonl"))
    assert not (out / "manifest.json").exists()
    assert not (out / "events").exists()
    assert not crux.is_artifact(out)
