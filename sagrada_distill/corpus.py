"""Corpus files on disk — load rows, fold timelines, guard against drift.

A corpus is a directory of `<entity>.jsonl` files (one meta line + one row
per change event) plus a `CORPUS_MANIFEST.json` binding every file by
sha256. `timelines()` is the plain fold (comparison key = `stream.norm_key`);
the kit loader (`verbs._load_pages`) honors each file's RECORDED key instead
— use that when reading a corpus `transform` wrote.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .stream import annotate, norm_key, normalize  # noqa: F401  (annotate re-exported)


def load_page(path):
    """-> (meta, events) with events sorted by idx."""
    meta, events = None, []
    for line in open(path):
        r = json.loads(line)
        if r.get("_meta"):
            meta = r
        else:
            events.append(r)
    events.sort(key=lambda e: e["idx"])
    return meta, events


def timelines(events):
    """-> {field: [segment]}, segment = dict(start_idx, start_ts, value,
    key, cosmetic_churn). Events whose keys don't change fold into the
    open segment as cosmetic churn (N2); key changes open a new segment."""
    out = {}
    for e in events:
        f = e["field"]
        segs = out.setdefault(f, [])
        if not segs:
            # the stream's first event: its OLD value opens the timeline
            segs.append({"start_idx": None, "start_ts": None,
                         "value": normalize(e["old"]),
                         "key": norm_key(e["old"]), "cosmetic_churn": 0})
        cur = segs[-1]
        k_new = norm_key(e["new"])
        if k_new == cur["key"]:
            cur["cosmetic_churn"] += 1
            cur["value"] = normalize(e["new"])   # display follows surface
            continue
        segs.append({"start_idx": e["idx"], "start_ts": e["ts"],
                     "value": normalize(e["new"]), "key": k_new,
                     "cosmetic_churn": 0})
    return out


def verify_manifest(corpus_dir):
    """Replay on a drifted corpus must fail LOUD. Checks the exact file set
    AND every SHA-256 against CORPUS_MANIFEST.json. No manifest -> error too
    (an unbound corpus is not a corpus)."""
    d = Path(corpus_dir)
    man_path = d / "CORPUS_MANIFEST.json"
    if not man_path.exists():
        raise RuntimeError(f"no CORPUS_MANIFEST.json in {d}")
    man = json.loads(man_path.read_text())["files"]
    files = {p.name for p in d.glob("*.jsonl")}
    missing, extra = set(man) - files, files - set(man)
    if missing or extra:
        raise RuntimeError(
            f"corpus drift: missing={sorted(missing)} extra={sorted(extra)}")
    for name, h in sorted(man.items()):
        got = hashlib.sha256((d / name).read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"corpus drift: {name} sha256 mismatch")


def load_corpus(corpus_dir, check_manifest=True):
    """-> {title: {"meta":…, "fields": {field: segs}, "dead": {field: set}}}
    under the PLAIN fold. Prefer `verbs._load_pages` for corpora written by
    `transform` (it honors the recorded comparison key)."""
    if check_manifest:
        verify_manifest(corpus_dir)
    out = {}
    for p in sorted(Path(corpus_dir).glob("*.jsonl")):
        meta, events = load_page(p)
        if meta is None:
            continue
        fields, dead = {}, {}
        for f, segs in timelines(events).items():
            segs, dk = annotate(segs)
            fields[f], dead[f] = segs, dk
        out[meta["title"]] = {"meta": meta, "fields": fields, "dead": dead}
    return out
