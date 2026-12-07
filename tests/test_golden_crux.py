"""The golden .crux vector — the byte-stability contract, pinned forever.

The fixture repo builds with byte-stable commit SHAs (fixed identity +
dates), so its transform must reproduce the SAME record — state_root,
every per-file sha256, the receipt bytes — on any machine, any OS, any
run. The committed golden (tests/golden/fixture_crux.json) pins that. The
receipt is then pushed through BOTH reference verifiers (cross-language).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_golden_crux.py -q
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import sagrada_distill
from sagrada_distill import cli
from sagrada_distill.fixture import build_fixture

GOLDEN = Path(__file__).resolve().parent / "golden" / "fixture_crux.json"
PKG = Path(sagrada_distill.__file__).resolve().parent

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    root = tmp_path_factory.mktemp("golden")
    repo = root / "fixture"
    build_fixture(str(repo))
    art = root / "fixture.crux"
    assert cli.main(["transform", str(repo), "--out", str(art),
                     "--color", "never"]) == 0
    return art


def golden_view(art: Path) -> dict:
    """Everything machine-independent in the record: schema, state_root,
    counts, the full per-file sha256 map, and the receipt's own sha256
    (`source.repo` is an absolute path, so it is excluded)."""
    man = json.loads((art / "manifest.json").read_text())
    receipt_bytes = (art / man["receipt"]).read_bytes()
    return {"schema": man["schema"], "kit_version": man["kit_version"],
            "name": man["name"], "head": man["source"]["head"],
            "head_date": man["source"]["head_date"],
            "state_root": man["state_root"], "counts": man["counts"],
            "receipt": man["receipt"],
            "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
            "files": man["files"]}


def test_fixture_transform_matches_the_committed_golden(artifact):
    got = golden_view(artifact)
    want = json.loads(GOLDEN.read_text())
    assert got == want, (
        "the fixture record drifted from the committed golden — if the "
        "change is intentional, regenerate tests/golden/fixture_crux.json "
        "and say so loudly in the changelog")


def test_receipt_verifies_in_python(artifact):
    man = json.loads((artifact / "manifest.json").read_text())
    r = subprocess.run(
        [sys.executable, str(PKG / "er1_verify.py"),
         str(artifact / man["receipt"])],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "VERIFIED" in r.stdout


def test_receipt_verifies_in_javascript(artifact):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not on PATH")
    man = json.loads((artifact / "manifest.json").read_text())
    r = subprocess.run(
        [node, str(PKG / "er1_verify.mjs"), str(artifact / man["receipt"])],
        capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "VERIFIED" in r.stdout
