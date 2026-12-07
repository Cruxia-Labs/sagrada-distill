"""`grade` — report.json + card.html + the chained summary receipt +
`--verify` (M-verbs).

The load-bearing invariants:

  * grade lands the four report-card rows (memory / timeline sense /
    zombie resistance / calibration), the mind-vs-best-floor deltas, and
    the EMPTY clearly-labeled "vs frontier model" slot;
  * report.json is BYTE-STABLE given the same artifact + seed (created_at
    pinned to the HEAD commit date, crux.py's discipline) — asserted by
    re-running grade and diffing bytes;
  * the summary receipt is signed, attests the exact report/card bytes,
    CHAINS from the artifact's transform receipt (same root, sequence 1),
    and verifies under the frozen er1-spec verifiers;
  * `grade --verify` replays everything offline and fails loud on a
    single tampered byte in report.json or card.html.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_grade_report.py -q
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sagrada_distill import cli, crux, verbs      # noqa: E402
from sagrada_distill import report as report_card  # noqa: E402
from tests.test_ask_grammar import _build_repo     # noqa: E402

import sagrada_distill
ER1_VERIFY = Path(
    sagrada_distill.__file__).resolve().parent / "er1_verify.py"

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")

_GRADE = ["--arm", "memory", "--seeds", "1", "--seeds", "2",
          "--epochs", "2", "--color", "never"]


@pytest.fixture(scope="module")
def graded(tmp_path_factory):
    root = tmp_path_factory.mktemp("gradefix")
    repo = _build_repo(root)
    art = root / "fix.crux"
    assert cli.main(["transform", str(repo), "--out", str(art),
                         "--color", "never"]) == 0
    assert cli.main(["grade", str(art), *_GRADE]) == 0
    return art


def _receipt_path(art: Path) -> Path:
    recs = sorted(art.glob("receipts/crux-grade-*.er1.json"))
    assert len(recs) == 1
    return recs[0]


# --- the report document -------------------------------------------------------

def test_report_shape(graded):
    rep = json.loads((graded / "report" / "report.json").read_text())
    assert rep["schema"] == "crux-report/v0"
    assert rep["kit_version"] == f"sagrada-distill/{verbs.DISTILL_REV}"
    # created_at is the HEAD commit date, never the wall clock
    man = json.loads((graded / "manifest.json").read_text())
    assert rep["created_at"] == man["source"]["head_date"]
    assert rep["source"]["state_root"] == man["state_root"]
    # arms / cells / floors / deltas all present
    mind = rep["arms"]["mind"]
    assert mind["arm"] == "memory" and mind["label"]
    assert set(mind["per_seed"]) == {"1", "2"}
    assert rep["floors"] and rep["best_floor"]
    assert rep["deltas"]                     # mind-vs-best-floor per metric
    for cell, mets in rep["deltas"].items():
        for met, d in mets.items():
            assert d["delta"] == pytest.approx(
                round(d["mind"] - d["floor"], 4))


def test_card_rows_and_frontier_slot(graded):
    rep = json.loads((graded / "report" / "report.json").read_text())
    rows = rep["card"]["rows"]
    assert [r["id"] for r in rows] == \
        ["memory", "order", "zombie", "calibration"]
    directions = {r["id"]: r["direction"] for r in rows}
    assert directions == {"memory": "higher", "order": "higher",
                          "zombie": "lower", "calibration": "lower"}
    for r in rows:
        assert r["verdict"] in ("mind", "floor", "tie", "n/a")
        if r["mind"] is not None and r["floor"] is not None:
            assert r["delta"] == pytest.approx(
                round(r["mind"] - r["floor"], 4))
    # the frontier slot is present, labeled, and EMPTY
    fr = rep["card"]["frontier"]
    assert fr["label"] == "vs frontier model"
    assert fr["status"] == "measurement in progress"
    assert fr["value"] is None


def test_card_html_is_the_exhibit_idiom(graded):
    card = (graded / "report" / "card.html").read_text()
    assert "--sage:#4A7C59" in card          # the vendored _CARD_CSS palette
    for label in ("Memory — as-of recall", "Timeline sense",
                  "Zombie resistance", "Calibration"):
        assert label in card
    assert "measurement in progress" in card and "empty by design" in card
    assert "<script" not in card             # self-contained, no scripts
    assert "http" not in card.split("</style>")[1]  # no external fetches


def test_row_verdict_directions():
    assert report_card._row_verdict(0.9, 0.8, "higher") == "mind"
    assert report_card._row_verdict(0.7, 0.8, "higher") == "floor"
    assert report_card._row_verdict(0.1, 0.2, "lower") == "mind"
    assert report_card._row_verdict(0.3, 0.2, "lower") == "floor"
    assert report_card._row_verdict(0.5, 0.5, "lower") == "tie"
    assert report_card._row_verdict(None, 0.2, "lower") == "n/a"


# --- the receipt ----------------------------------------------------------------

def test_receipt_signs_the_exact_bytes_and_chains(graded):
    import hashlib

    rec = json.loads(_receipt_path(graded).read_text())
    vals = {b["belief_id"]: b["value"] for b in rec["beliefs"]}
    rsha = hashlib.sha256(
        (graded / "report" / "report.json").read_bytes()).hexdigest()
    csha = hashlib.sha256(
        (graded / "report" / "card.html").read_bytes()).hexdigest()
    assert vals["report:report.json"] == f"sha256:{rsha}"
    assert vals["report:card.html"] == f"sha256:{csha}"
    # one belief per card row rides in the receipt
    assert {f"card:{i}" for i in
            ("memory", "order", "zombie", "calibration")} <= set(vals)
    # chained from the transform receipt: same root, its hash, sequence 1
    from sagrada_distill import receipt as R
    man = json.loads((graded / "manifest.json").read_text())
    tr = json.loads((graded / man["receipt"]).read_text())
    assert rec["chain"]["chain_root_hash"] == \
        tr["chain"]["chain_root_hash"]
    assert rec["chain"]["prev_receipt_hash"] == R.receipt_hash(tr)
    assert rec["chain"]["sequence_number"] == \
        tr["chain"]["sequence_number"] + 1
    assert rec["created_at"] == man["source"]["head_date"]
    assert rec["key_tier"] == "ephemeral"    # demo key, honestly labeled


def test_receipt_verifies_under_the_frozen_verifier(graded):
    out = subprocess.run(
        [sys.executable, str(ER1_VERIFY), str(_receipt_path(graded))],
        capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "VERIFIED" in out.stdout


# --- determinism ------------------------------------------------------------------

def test_report_and_receipt_are_byte_stable(graded):
    """Same artifact + same seeds -> the SAME report.json / card.html /
    receipt bytes (the determinism the receipt's pinned created_at buys)."""
    before = {p.name: p.read_bytes() for p in
              [(graded / "report" / "report.json"),
               (graded / "report" / "card.html"),
               _receipt_path(graded)]}
    assert cli.main(["grade", str(graded), *_GRADE]) == 0
    after = {p.name: p.read_bytes() for p in
             [(graded / "report" / "report.json"),
              (graded / "report" / "card.html"),
              _receipt_path(graded)]}
    assert before == after


def test_grade_leaves_the_artifact_contract_intact(graded):
    # report/ and receipts/crux-grade-* are outside/extra to the manifest's
    # hash closure — the transform attestation still recomputes exactly
    crux.verify_artifact(graded)


# --- --verify: the offline replay ---------------------------------------------------

def test_verify_passes_offline(graded, capsys):
    assert cli.main(["grade", str(graded), "--verify",
                         "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "VERIFIED" in out
    assert "er1_verify.py" in out            # both verifiers reported
    assert "chain: grade receipt extends the transform receipt" in out


def test_verify_detects_report_tamper(graded, capsys):
    rpath = graded / "report" / "report.json"
    orig = rpath.read_bytes()
    try:
        rep = json.loads(orig)
        rep["card"]["rows"][0]["mind"] = 0.9999
        rpath.write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
        assert cli.main(["grade", str(graded), "--verify",
                             "--color", "never"]) == 1
        out = capsys.readouterr().out
        assert "not attested" in out
    finally:
        rpath.write_bytes(orig)


def test_verify_detects_card_tamper(graded, capsys):
    cpath = graded / "report" / "card.html"
    orig = cpath.read_bytes()
    try:
        cpath.write_bytes(orig.replace(b"report card", b"report card!", 1))
        assert cli.main(["grade", str(graded), "--verify",
                             "--color", "never"]) == 1
        out = capsys.readouterr().out
        assert "✗ card.html" in out
    finally:
        cpath.write_bytes(orig)


def test_verify_detects_receipt_tamper(graded, capsys):
    rpath = _receipt_path(graded)
    orig = rpath.read_bytes()
    try:
        rec = json.loads(orig)
        rec["beliefs"][0]["value"] = "tampered"
        rpath.write_text(json.dumps(rec, sort_keys=True,
                                    separators=(",", ":")))
        assert cli.main(["grade", str(graded), "--verify",
                             "--color", "never"]) == 1
    finally:
        rpath.write_bytes(orig)


# --- a flat (non-artifact) corpus still grades + verifies ---------------------------

def test_grade_flat_corpus(tmp_path):
    repo = _build_repo(tmp_path)
    flat = tmp_path / "flat"
    assert cli.main(["transform", str(repo), "--out", str(flat),
                         "--legacy-corpus", "--color", "never"]) == 0
    out = tmp_path / "rep"
    assert cli.main(["grade", str(flat), "--out", str(out),
                         *_GRADE]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert rep["source"] is None
    assert rep["created_at"] == report_card.EPOCH0   # pinned, no wall clock
    recs = sorted((out / "receipts").glob("crux-grade-*.er1.json"))
    assert len(recs) == 1
    rec = json.loads(recs[0].read_text())
    assert rec["chain"]["sequence_number"] == 0      # a fresh chain
    assert cli.main(["grade", str(flat), "--verify", "--out", str(out),
                         "--color", "never"]) == 0
