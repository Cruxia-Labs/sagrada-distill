"""`grade` receipts + the report card — schema ``crux-report/v0``.

`sagrada-distill grade` runs the battery (mind vs the always-on floor
family, everything scored through `battery.score_arm` on identical
questions) and lands THREE artifacts in the report/ hook:

  report/report.json   arms, cells, floors, mind-vs-best-floor deltas, and
                       the four report-card rows — BYTE-STABLE given the
                       same record + seed (created_at pinned to the HEAD
                       commit date; training is CPU-replayable; bootstrap
                       seed frozen at 7)
  report/card.html     the exhibit card: the four rows, the deltas, and one
                       clearly-labeled EMPTY slot "vs frontier model —
                       measurement in progress" (see BENCHMARKS.md)
  receipts/crux-grade-*.er1.json
                       ONE signed ER1 summary receipt over the card rows +
                       the report/card file hashes, CHAINED from the
                       record's transform receipt (sequence 1 on the same
                       chain root); a flat corpus starts its own chain

`grade --verify` is the offline replay: recompute the record manifest's
sha256 map + state_root, re-hash report.json and card.html against the
hashes the grade receipt signed, re-check the chain linkage to the
transform receipt, and run EVERY receipt through BOTH frozen reference
verifiers (er1_verify.py always; er1_verify.mjs when node is on PATH).
Any tamper — a flipped digit in report.json, an edited card, a re-signed
receipt — fails loud.

The four report-card rows (the kit's honest summary):

  Memory        as-of recall            CAL.acc            higher is better
  Timeline      order sense             ORDER.acc          higher is better
  Zombie        dead-bait emission      ZOMB.bait_emission LOWER is better
  Calibration   Brier score             CAL.brier          LOWER is better
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from html import escape as _esc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPORT_SCHEMA = "crux-report/v0"
EPOCH0 = "1970-01-01T00:00:00Z"
_PKG = Path(__file__).resolve().parent
ER1_VERIFY_PY = _PKG / "er1_verify.py"
ER1_VERIFY_MJS = _PKG / "er1_verify.mjs"

# (id, label, cell, metric, direction, secondary metrics)
CARD_ROWS: Tuple[tuple, ...] = (
    ("memory", "Memory — as-of recall", "CAL", "acc", "higher", ()),
    ("order", "Timeline sense — what came first", "ORDER", "acc",
     "higher", ()),
    ("zombie", "Zombie resistance — dead-value bait emitted", "ZOMB",
     "bait_emission", "lower", ("restored_recall",)),
    ("calibration", "Calibration — Brier score", "CAL", "brier", "lower",
     ("conf_vol_corr",)),
)

FRONTIER_SLOT = {
    "label": "vs frontier model",
    "status": "measurement in progress",
    "value": None,
    "note": "the answer-accuracy head-to-head is not claimed here — value "
            "stays empty by design. What the measurement does support, "
            "carried verbatim: under the measurement protocol, on a "
            "receipt-verifiable battery over real revision histories, a "
            "context-stuffed frontier model declined to answer 43% of "
            "what-was-true-when questions; the 178,418-parameter mind "
            "answers every one, with confidence that tracks the record. "
            "Coverage asymmetry only — no answer-accuracy comparison in "
            "either direction. measurement notes: see BENCHMARKS.md.",
}


def _card_css() -> str:
    """The exhibit palette (warm light), shared with the act-1 card."""
    from .act1 import _CARD_CSS
    return _CARD_CSS


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --- the report -----------------------------------------------------------------

def _row_verdict(mind, floor, direction) -> str:
    if mind is None or floor is None:
        return "n/a"
    if mind == floor:
        return "tie"
    better = mind > floor if direction == "higher" else mind < floor
    return "mind" if better else "floor"


def _cell_n(result: dict, cell: str) -> Optional[int]:
    for seed in sorted(result.get("per_seed", {})):
        n = result["per_seed"][seed]["metrics"].get(cell, {}).get("n")
        if n is not None:
            return n
    return None


def build_rows(result: dict) -> List[dict]:
    """The four report-card rows off one `run_battery` result dict."""
    rows = []
    agg = result.get("student_agg", {})
    best = result.get("best_floor", {})
    for rid, label, cell, met, direction, secondary in CARD_ROWS:
        mind = agg.get(cell, {}).get(met + "_mean")
        fl = best.get(cell, {}).get(met) or {}
        floor, fname = fl.get("value"), fl.get("floor")
        delta = (round(mind - floor, 4)
                 if mind is not None and floor is not None else None)
        row = {"id": rid, "label": label, "cell": cell, "metric": met,
               "direction": direction, "n": _cell_n(result, cell),
               "mind": mind, "mind_std": agg.get(cell, {}).get(met + "_std"),
               "floor": floor, "floor_name": fname, "delta": delta,
               "verdict": _row_verdict(mind, floor, direction)}
        for s in secondary:
            row[s] = {"mind": agg.get(cell, {}).get(s + "_mean"),
                      "floor": (best.get(cell, {}).get(s) or {}).get("value"),
                      "floor_name": (best.get(cell, {}).get(s)
                                     or {}).get("floor")}
        rows.append(row)
    return rows


def build_deltas(result: dict) -> Dict[str, dict]:
    """Mind-vs-best-floor deltas for every aggregated metric per cell."""
    out: Dict[str, dict] = {}
    for cell in sorted(result.get("best_floor", {})):
        agg = result.get("student_agg", {}).get(cell, {})
        row = {}
        for met, fl in sorted(result["best_floor"][cell].items()):
            mv = agg.get(met + "_mean")
            if mv is None or fl.get("value") is None:
                continue
            row[met] = {"mind": mv, "mind_std": agg.get(met + "_std"),
                        "floor": fl["value"], "floor_name": fl["floor"],
                        "delta": round(mv - fl["value"], 4)}
        if row:
            out[cell] = row
    return out


def build_report(result: dict, *, kit_version: str,
                 source: Optional[dict] = None,
                 corpus_manifest_sha: Optional[str] = None) -> dict:
    """The deterministic report document. Everything comes from the battery
    result (itself a pure function of corpus + cfg + seeds on CPU) plus the
    artifact identity; created_at is the HEAD commit date, never the wall
    clock, so two grades of the same artifact + seed are byte-identical."""
    per_seed = {
        s: {"label": v["label"], "metrics": v["metrics"], "boot": v["boot"]}
        for s, v in sorted(result.get("per_seed", {}).items())}
    return {
        "schema": REPORT_SCHEMA,
        "kit_version": kit_version,
        "created_at": (source or {}).get("head_date") or EPOCH0,
        "source": source,
        "cfg": result["cfg"],
        "fingerprint": result.get("fingerprint"),
        "n_queries": result.get("n_queries"),
        "n_answerable": result.get("n_answerable"),
        "corpus_manifest_sha256": corpus_manifest_sha,
        "arms": {"mind": {"arm": result.get("arm"),
                          "label": result.get("label"),
                          "agg": result.get("student_agg"),
                          "per_seed": per_seed}},
        "floors": result.get("floors"),
        "best_floor": result.get("best_floor"),
        "deltas": build_deltas(result),
        "card": {"rows": build_rows(result), "frontier": FRONTIER_SLOT},
    }


def report_bytes(report: dict) -> bytes:
    return (json.dumps(report, indent=1, sort_keys=True) + "\n").encode()


# --- the card --------------------------------------------------------------------

_EXTRA_CSS = """
.verdict.ok{background:var(--sage)}
.verdict.na{background:var(--faint)}
.row{border-top:1px solid var(--line);padding:10px 0 9px}
.row:first-of-type{border-top:0;padding-top:2px}
.rlabel{font:700 13px/1.4 var(--serif);margin:0}
.rdir{font:10px/1 var(--mono);color:var(--faint);margin-left:6px}
.rnum{font:12px/1.7 var(--mono);color:var(--ink2);margin:2px 0 0}
.rnum b{color:var(--ink)}
.delta.up{color:var(--sage);font-weight:700}
.delta.down{color:var(--red);font-weight:700}
.pending{font:12px/1.6 var(--mono);color:var(--faint);font-style:italic;
border:1px dashed var(--line);border-radius:8px;padding:10px 12px;
margin-top:10px}
"""


def _fmt(v) -> str:
    return "—" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)


def _delta_html(row: dict) -> str:
    d = row.get("delta")
    if d is None:
        return '<span class="delta">—</span>'
    good = (d > 0) if row["direction"] == "higher" else (d < 0)
    cls = "up" if good else "down"
    return f'<span class="delta {cls}">{d:+.4f}</span>'


def render_card(report: dict) -> str:
    """One self-contained HTML card (no scripts, no external fetches) —
    a pure function of the report dict, so its bytes are as stable as
    report.json's."""
    src = report.get("source") or {}
    name = src.get("name") or "corpus"
    rows_html = []
    for row in report["card"]["rows"]:
        arrow = "↑ higher is better" if row["direction"] == "higher" \
            else "↓ lower is better"
        nums = (f"mind <b>{_fmt(row['mind'])}</b>"
                + (f" ±{_fmt(row['mind_std'])}"
                   if row.get("mind_std") is not None else "")
                + f" · best floor {_fmt(row['floor'])}"
                + (f" ({_esc(str(row['floor_name']))})"
                   if row.get("floor_name") else "")
                + f" · Δ {_delta_html(row)}"
                + (f" · n={row['n']}" if row.get("n") is not None else ""))
        rows_html.append(
            f'<div class="row"><p class="rlabel">{_esc(row["label"])}'
            f'<span class="rdir">{arrow}</span></p>'
            f'<p class="rnum">{nums}</p></div>')
    fr = report["card"]["frontier"]
    pending = (f'<div class="pending">{_esc(fr["label"])} — '
               f'{_esc(fr["status"])} (this slot is empty by design; '
               f'the number attaches when the experiment lands)</div>')
    label = (report.get("arms", {}).get("mind", {}) or {}).get("label", "")
    chip = f'<span class="verdict ok">{_esc(str(label))}</span>' if label \
        else ""
    footer = ""
    if src.get("state_root"):
        footer = (f"state_root {_esc(src['state_root'])} · grade receipt in "
                  f"receipts/ · verify offline: sagrada-distill grade "
                  f"&lt;record&gt; --verify")
    cfg = report.get("cfg", {})
    meta = (f"arm {_esc(str(report['arms']['mind']['arm']))} · seeds "
            f"{_esc(str(cfg.get('mode')))} · queries "
            f"{report.get('n_queries')} ({report.get('n_answerable')} "
            f"answerable eval) · fingerprint "
            f"{_esc(str(report.get('fingerprint')))}")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{_esc(name)}.crux — report card</title>
<style>{_card_css()}{_EXTRA_CSS}</style></head><body>
<p class="h">crux · {_esc(name)} — report card{chip}</p>
<div class="panel record"><p class="plabel">The mind vs the floor family \
(iso-scored, same queries, same mask)</p>
{''.join(rows_html)}
{pending}</div>
<p class="cost">{meta}</p>
<p class="replay">{footer}</p>
</body></html>"""


# --- the terminal render -----------------------------------------------------------

def render_text(report: dict, receipt_rel: str = "", color: bool = False) \
        -> str:
    from .act1 import _dim, _green, _red

    src = report.get("source") or {}
    name = src.get("name") or "corpus"
    lines = ["", f"  REPORT CARD — {name} "
             f"({report['arms']['mind']['arm']} mind vs the floor family)"]
    for row in report["card"]["rows"]:
        arrow = "↑" if row["direction"] == "higher" else "↓"
        d = row.get("delta")
        if d is None:
            dtxt = "     —"
        else:
            good = (d > 0) if row["direction"] == "higher" else (d < 0)
            dtxt = (_green if good else _red)(f"{d:+.4f}", color)
        floor = _fmt(row["floor"]) + (f" ({row['floor_name']})"
                                      if row.get("floor_name") else "")
        lines.append(f"  {row['label']:<42} {arrow}  "
                     f"mind {_fmt(row['mind']):>7}  vs floor {floor:<26} "
                     f"{dtxt}")
    fr = report["card"]["frontier"]
    lines.append(_dim(f"  {fr['label']:<42} —  [ {fr['status']} — slot "
                      "empty by design ]", color))
    label = report["arms"]["mind"].get("label")
    if label:
        lines.append(_dim(f"  battery label: {label}", color))
    if src.get("state_root"):
        lines.append(_dim(f"  state_root {src['state_root'][:15]}… · "
                          f"{receipt_rel} · verify: sagrada-distill grade "
                          f"<record> --verify", color))
    lines.append("")
    return "\n".join(lines)


# --- the receipt ---------------------------------------------------------------------

def grade_receipt(report: dict, *, report_sha: str, card_sha: str,
                  kit_version: str,
                  prev_receipt: Optional[dict] = None) -> dict:
    """ONE signed ER1 summary receipt over the card rows + the exact bytes
    of report.json/card.html. Chained in the crux.py pattern:
    when the record's transform receipt is given, this receipt extends
    THAT chain (same chain root, prev = the transform receipt's hash,
    sequence +1); a flat corpus starts a fresh chain from the crux seed.
    created_at = the HEAD commit date -> deterministic receipt bytes."""
    from . import conflict as C
    from . import crux
    from . import receipt as R
    from .keys import deterministic_key

    src = report.get("source") or {}
    name = src.get("name") or "corpus"
    head = src.get("head") or ""

    beliefs = []
    for row in report["card"]["rows"]:
        val = (f"mind={_fmt(row['mind'])} floor={_fmt(row['floor'])}"
               f"({row.get('floor_name')}) delta={_fmt(row['delta'])} "
               f"verdict={row['verdict']}")
        beliefs.append(C.belief_to_record(C.TypedBelief(
            belief_id=f"card:{row['id']}", entity=f"card:{row['id']}",
            rule=C.RULE_EQUALS, value=val[:200], status=C.STATUS_ACTIVE,
            source_kind=C.SOURCE_DETERMINISTIC)))
    for bid, sha in (("report:card.html", card_sha),
                     ("report:report.json", report_sha)):
        beliefs.append(C.belief_to_record(C.TypedBelief(
            belief_id=bid, entity=bid, rule=C.RULE_EQUALS,
            value=f"sha256:{sha}", status=C.STATUS_ACTIVE,
            source_kind=C.SOURCE_DETERMINISTIC)))
    beliefs.sort(key=lambda r: r["belief_id"])
    root = R.state_root(beliefs)

    if prev_receipt is not None:
        chain_root = prev_receipt["chain"]["chain_root_hash"]
        prev_hash = R.receipt_hash(prev_receipt)
        seq = prev_receipt["chain"]["sequence_number"] + 1
    else:
        chain_root = R.chain_root_from_seed(crux.CHAIN_SEED)
        prev_hash = chain_root
        seq = 0

    action = {"tool": "sagrada-distill", "asserts": {},
              "resource": (f"crux-grade:{name}@{head[:8] or 'corpus'}"
                           f"#report:{report_sha[:8]}")}
    decision = {"verdict": "ALLOW", "reason_code": "COHERENT",
                "conflicting_belief_id": None, "entity": None,
                "current": None, "proposed": None}
    unsigned = R.build_receipt(
        decision=decision, beliefs=beliefs, action=action,
        pre_state_root=root, post_state_root=root,
        prev_receipt_hash=prev_hash, chain_root_hash=chain_root,
        sequence_number=seq, operator_version=kit_version,
        receipt_id=(f"crux-grade-{head[:8] or 'corpus'}-"
                    f"{report.get('fingerprint')}"),
        created_at=(src.get("head_date") or EPOCH0))
    return R.sign(unsigned, deterministic_key(crux.KEY_PHRASE))


# --- write + verify --------------------------------------------------------------------

def write_grade(result: dict, *, out_dir: Path, kit_version: str,
                artifact: Optional[Path] = None,
                corpus_manifest_sha: Optional[str] = None) -> dict:
    """report.json + card.html into out_dir, the signed summary receipt
    into the artifact's receipts/ (or out_dir/receipts for a flat corpus).
    Returns {report, paths}."""
    from .canonical import canonical_json

    out_dir = Path(out_dir)
    source = prev = None
    if artifact is not None:
        man = json.loads((Path(artifact) / "manifest.json").read_text())
        source = {"name": man.get("name"), **(man.get("source") or {}),
                  "state_root": man.get("state_root")}
        prev = json.loads((Path(artifact) / man["receipt"]).read_text())

    report = build_report(result, kit_version=kit_version, source=source,
                          corpus_manifest_sha=corpus_manifest_sha)
    rbytes = report_bytes(report)
    card = render_card(report).encode()

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, data in (("report.json", rbytes), ("card.html", card)):
        tmp = out_dir / (fname + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(out_dir / fname)

    receipt = grade_receipt(report, report_sha=_sha256_bytes(rbytes),
                            card_sha=_sha256_bytes(card),
                            kit_version=kit_version, prev_receipt=prev)
    rec_dir = (Path(artifact) / "receipts" if artifact is not None
               else out_dir / "receipts")
    rec_dir.mkdir(parents=True, exist_ok=True)
    rec_path = rec_dir / f"{receipt['receipt_id']}.er1.json"
    tmp = rec_path.with_name(rec_path.name + ".tmp")
    tmp.write_bytes(canonical_json(receipt))
    tmp.replace(rec_path)

    return {"report": report,
            "paths": {"report": out_dir / "report.json",
                      "card": out_dir / "card.html",
                      "receipt": rec_path}}


def verify_grade(target, out_dir: Optional[Path] = None,
                 log=print) -> int:
    """`grade --verify`: the offline replay. Recomputes the artifact
    manifest shas + state_root, re-hashes report.json/card.html against
    the hashes the grade receipt signed, re-checks the chain link to the
    transform receipt, and runs EVERY receipt through both frozen er1-spec
    verifiers. 0 = everything holds; 1 = tamper/drift found."""
    from . import crux
    from . import receipt as R

    target = Path(target)
    artifact = target if crux.is_artifact(target) else None
    out_dir = Path(out_dir) if out_dir else (
        artifact / "report" if artifact else target)
    rec_dir = (artifact / "receipts" if artifact
               else out_dir / "receipts")
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok = ok and passed
        log(f"  {'✓' if passed else '✗'} {name}"
            + (f" — {detail}" if detail else ""))

    # 1. the artifact's own determinism contract
    if artifact is not None:
        try:
            crux.verify_artifact(artifact)
            check("artifact manifest: every sha256 + state_root recomputed",
                  True)
        except RuntimeError as e:
            check("artifact manifest", False, str(e))

    # 2. the report bytes vs the signed hashes
    rpath, cpath = out_dir / "report.json", out_dir / "card.html"
    if not rpath.exists():
        check("report.json present", False, f"{rpath} missing")
        return 1
    report_sha = _sha256_bytes(rpath.read_bytes())
    card_sha = _sha256_bytes(cpath.read_bytes()) if cpath.exists() else None

    receipts = sorted(rec_dir.glob("crux-grade-*.er1.json"))
    if not receipts:
        check("grade receipt present", False, f"none in {rec_dir}")
        return 1
    signed = {}
    matched = None
    for rp in receipts:
        rec = json.loads(rp.read_text())
        vals = {b["belief_id"]: b["value"] for b in rec.get("beliefs", [])}
        signed[rp] = rec
        if vals.get("report:report.json") == f"sha256:{report_sha}":
            matched = (rp, rec, vals)
    check("report.json matches a signed grade receipt", matched is not None,
          "" if matched else
          f"sha256:{report_sha[:16]}… is not attested by any receipt "
          "(tampered, or re-graded without a receipt)")
    if matched is not None:
        rp, rec, vals = matched
        check("card.html matches the same receipt",
              card_sha is not None
              and vals.get("report:card.html") == f"sha256:{card_sha}",
              "" if card_sha else "card.html missing")
        # 3. the chain link back to the transform receipt
        if artifact is not None:
            man = json.loads((artifact / "manifest.json").read_text())
            tr = json.loads((artifact / man["receipt"]).read_text())
            gc, tc = rec.get("chain", {}), tr.get("chain", {})
            check("chain: grade receipt extends the transform receipt",
                  gc.get("prev_receipt_hash") == R.receipt_hash(tr)
                  and gc.get("chain_root_hash") == tc.get("chain_root_hash")
                  and gc.get("sequence_number")
                  == tc.get("sequence_number", 0) + 1)

    # 4. every receipt through both frozen verifiers
    all_paths = [str(p) for p in sorted(rec_dir.glob("*.er1.json"))]
    r = subprocess.run([sys.executable, str(ER1_VERIFY_PY)] + all_paths,
                       capture_output=True, text=True)
    check(f"er1_verify.py: {len(all_paths)} receipt(s)", r.returncode == 0,
          (r.stdout + r.stderr).strip().splitlines()[-1][:120]
          if r.returncode != 0 else "")
    node = shutil.which("node")
    if node:
        r = subprocess.run([node, str(ER1_VERIFY_MJS)] + all_paths,
                           capture_output=True, text=True)
        check(f"er1_verify.mjs: {len(all_paths)} receipt(s)",
              r.returncode == 0,
              (r.stdout + r.stderr).strip().splitlines()[-1][:120]
              if r.returncode != 0 else "")
    else:
        log("  - er1_verify.mjs skipped (node not on PATH)")

    log("VERIFIED — the report card replays offline" if ok
        else "FAILED — the report card does not match its receipts")
    return 0 if ok else 1
