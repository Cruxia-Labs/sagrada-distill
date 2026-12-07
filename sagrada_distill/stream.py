"""Source-agnostic claim streams — the value history of one entity, per field.

A ClaimStream holds a set of per-FIELD value timelines: every *persistent*
value change, exactly the grain the kit trains and grades on. Any versioned
source with (entity, field, value)-over-time feeds the same machinery:

  - a git repo's dependency manifests   (field = package, value = version)
  - structured config across commits    (field = config key, value)
  - agent-rule / CLAUDE.md files        (field = rule term, value = rule)

Two construction paths, one timeline representation:

  * `from_events(entity, category, rows)` — pre-diffed change events
    `{title, idx, ts, revid, field, old, new}`; the opening segment has an
    unknown start (`start_idx=None`).
  * `from_snapshots(entity, category, snapshots)` — full `{field: value}`
    per version (the git-native path); the opening segment carries the
    first version's REAL idx/ts.

Both yield the same segment-dict shape and the same `to_page()` output.

Normalization rules (declared, minimal — every rule is reviewable):

  N1  whitespace collapsed, HTML tags -> separators, surrounding punct trimmed
  N2  comparison key = casefold + drop non-alphanumerics EXCEPT '+'/'#'
      (so "C" and "C++" don't collide); equal keys == same claim surface,
      an event that only changes display is cosmetic churn
  N3  empty/None opens a GAP segment (blanking is a real event, never a
      restoration target)
  N4  restoration = a substantive key seen earlier with a different
      substantive segment in between; dead key = a key whose last segment
      is not the current one
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as _dc_field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

_TAG = re.compile(r"<[^>]{1,80}>")
_WS = re.compile(r"\s+")
_KEY = re.compile(r"[^0-9a-z+#]+")
# N2-repo: repo/manifest values carry meaning in their SEPARATORS — a pinned
# version, a config path, a timestamp. So the repo key KEEPS ". - / : _" that
# the plain N2 key (prose-ish values) discards. Without it, "1.2.3", "1.23",
# and "12.3" all fold to "123", so a real version bump/downgrade reads as
# cosmetic churn and the zombie/restoration grain the repo corpus exists to
# measure is erased. Only the git source layer (`sources.py`) opts into
# `norm_key_repo`.
_KEY_REPO = re.compile(r"[^0-9a-z+#./:_-]+")


# --- N1/N2 normalization -----------------------------------------------------

def normalize(v) -> Optional[str]:
    """N1: display-form cleanup. None stays None."""
    if v is None:
        return None
    v = _TAG.sub(" ", str(v))
    v = _WS.sub(" ", v).strip(" .,;:|-–—")
    return v or None


def norm_key(v) -> Optional[str]:
    """N2: comparison key. None -> None (gap marker)."""
    v = normalize(v)
    if v is None:
        return None
    k = _KEY.sub("", v.casefold())
    return k or None


def norm_key_repo(v) -> Optional[str]:
    """N2 variant for repo/manifest sources: keep version/path/time separators
    (". - / : _") so distinct pinned versions stay distinct claim surfaces.
    Semver range operators (^, ~) still drop, so "^1.2.3" and "1.2.3" fold —
    an operator change without a version change is cosmetic. None -> None."""
    v = normalize(v)
    if v is None:
        return None
    k = _KEY_REPO.sub("", v.casefold())
    return k or None


# Named key functions. The name is persisted in the corpus meta line
# ("norm_key") so a LOADER can rebuild timelines with the same key the
# writer used — without it, a repo corpus reloaded through the plain fold
# silently re-collides "1.2.3"/"1.23" and erases the zombie/restoration
# grain `transform` detected.
KEY_FNS: Dict[str, object] = {"frozen": norm_key, "repo": norm_key_repo}


def key_fn_name(fn) -> str:
    for name, f in KEY_FNS.items():
        if f is fn:
            return name
    return "custom"


# --- event grain ------------------------------------------------------------

@dataclass(frozen=True)
class ClaimEvent:
    """One persistent value change of `field` for `entity`.

    Field names mirror the corpus row shape so `to_row()` round-trips into
    the corpus loader / query pipeline: `entity`~title, `ref`~revid.
    """
    entity: str
    field: str
    idx: int
    ts: Optional[str]         # ISO-8601 timestamp of the change (or None)
    ref: Optional[str]        # source-native reference (commit sha / revid)
    old: Optional[str]
    new: Optional[str]

    def to_row(self) -> dict:
        """Corpus row form (feeds the corpus loader / queries unchanged)."""
        return {"title": self.entity, "idx": self.idx, "ts": self.ts,
                "revid": self.ref, "field": self.field,
                "old": self.old, "new": self.new}


# A source snapshot: one version's full field->value picture.
#   (idx, ts_iso, ref, {field: value})
Snapshot = Tuple[int, Optional[str], Optional[str], Dict[str, object]]


def _new_segment(idx, ts, ref, raw, opening=False, key_fn=norm_key) -> dict:
    return {"start_idx": idx, "start_ts": ts, "ref": ref,
            "value": normalize(raw), "key": key_fn(raw),
            "cosmetic_churn": 0, "opening": opening}


def _fold(segs: List[dict], idx, ts, ref, raw, key_fn=norm_key) -> None:
    """Advance a field's segment list by one observed value (N2/N3 semantics).

    A key that matches the open segment is cosmetic churn (display follows the
    surface); a changed key opens a new segment. Shared by both paths. `key_fn`
    selects the comparison key (the plain `norm_key`, or
    `norm_key_repo` for the separator-significant repo path).
    """
    k_new = key_fn(raw)
    cur = segs[-1]
    if k_new == cur["key"]:
        cur["cosmetic_churn"] += 1
        cur["value"] = normalize(raw)
        return
    segs.append({"start_idx": idx, "start_ts": ts, "ref": ref,
                 "value": normalize(raw), "key": k_new, "cosmetic_churn": 0,
                 "opening": False})


def annotate(segs: List[dict]) -> Tuple[List[dict], set]:
    """N4 per field: mark restorations in-place; return (segs, dead_keys).

    Gap segments (key None) are neither restoration targets nor dead.
    """
    seen_at: Dict[str, int] = {}
    for i, s in enumerate(segs):
        k = s["key"]
        s["restoration"] = bool(
            k is not None and k in seen_at
            and any(t["key"] != k and t["key"] is not None
                    for t in segs[seen_at[k] + 1:i]))
        if k is not None:
            seen_at[k] = i
    current = segs[-1]["key"] if segs else None
    dead = {s["key"] for s in segs
            if s["key"] is not None and s["key"] != current}
    return segs, dead


# --- the stream object ------------------------------------------------------

@dataclass
class ClaimStream:
    """Belief biography of one entity as per-field annotated timelines."""
    entity: str
    category: str
    fields: Dict[str, List[dict]] = _dc_field(default_factory=dict)
    dead: Dict[str, set] = _dc_field(default_factory=dict)
    events: List[ClaimEvent] = _dc_field(default_factory=list)
    key_name: str = "frozen"   # which N2 comparison key built the timelines

    # -- constructors --

    @classmethod
    def from_events(cls, entity: str, category: str,
                    rows: Iterable[dict], key_fn=norm_key) -> "ClaimStream":
        """Build from pre-diffed change events. The opening segment's
        start is unknown (`start_idx=None`) — the corpus contract, so parity
        with `corpus.timelines` holds exactly. `key_fn` defaults to the
        plain `norm_key`; pass `norm_key_repo` for separator-significant
        repo sources."""
        rows = sorted((ClaimEvent(entity, r["field"], r["idx"], r.get("ts"),
                                  r.get("revid") or r.get("ref"),
                                  r.get("old"), r.get("new"))
                       for r in rows), key=lambda e: e.idx)
        tl: Dict[str, List[dict]] = {}
        for e in rows:
            segs = tl.setdefault(e.field, [])
            if not segs:
                # first event's OLD value opens the timeline, start unknown
                segs.append({"start_idx": None, "start_ts": None, "ref": None,
                             "value": normalize(e.old), "key": key_fn(e.old),
                             "cosmetic_churn": 0, "opening": True})
            _fold(segs, e.idx, e.ts, e.ref, e.new, key_fn)
        return cls._finish(entity, category, tl, list(rows), key_fn)

    @classmethod
    def from_snapshots(cls, entity: str, category: str,
                       snapshots: Iterable[Snapshot],
                       key_fn=norm_key) -> "ClaimStream":
        """Build from full per-version `{field: value}` snapshots (git-native).

        The opening segment carries the first version's real idx/ts. Events
        are derived (old->new at each key change) for row export. `key_fn`
        defaults to the plain `norm_key`; the git source layer passes
        `norm_key_repo` so version separators are preserved.

        A field PRESENT in an earlier snapshot and ABSENT from a later one is
        a retraction: it folds a GAP segment (N3 — blanking is a real event).
        Without this, a rule/pin that is deleted and later re-added (the
        classic zombie pattern) reads as one uninterrupted segment and the
        dead-then-readded grain is invisible. Absence BEFORE a field's first
        appearance is not a gap (unknown is not blanked).
        """
        snaps = list(snapshots)
        tl: Dict[str, List[dict]] = {}
        seen: set = set()
        for idx, ts, ref, values in snaps:
            for f, raw in values.items():
                segs = tl.setdefault(f, [])
                if not segs:
                    segs.append(_new_segment(idx, ts, ref, raw, opening=True,
                                             key_fn=key_fn))
                else:
                    _fold(segs, idx, ts, ref, raw, key_fn)
            seen.update(values)
            for f in sorted(seen - set(values)):        # retracted this version
                segs = tl[f]
                if segs[-1]["key"] is not None:         # open value -> gap
                    _fold(segs, idx, ts, ref, None, key_fn)
        events: List[ClaimEvent] = []
        for f, segs in tl.items():
            for a, b in zip(segs, segs[1:]):
                events.append(ClaimEvent(entity, f, b["start_idx"],
                                         b["start_ts"], b["ref"],
                                         a["value"], b["value"]))
        events.sort(key=lambda e: (e.idx if e.idx is not None else -1))
        return cls._finish(entity, category, tl, events, key_fn)

    @classmethod
    def _finish(cls, entity, category, tl, events, key_fn=norm_key) -> "ClaimStream":
        fields, dead = {}, {}
        for f, segs in tl.items():
            segs, dk = annotate(segs)
            fields[f], dead[f] = segs, dk
        return cls(entity=entity, category=category, fields=fields,
                   dead=dead, events=events, key_name=key_fn_name(key_fn))

    # -- interop --

    def to_page(self, extra_meta: Optional[dict] = None) -> dict:
        """The `{meta, fields, dead}` page dict the corpus loader yields,
        so `queries.gen_page(entity, page, seed)` consumes it directly."""
        per_field = {f: len([s for s in segs if not s.get("opening")])
                     for f, segs in self.fields.items()}
        meta = {"title": self.entity, "category": self.category,
                "n_revs": None, "events": sum(per_field.values()),
                "fields_live": sorted(self.fields), "per_field": per_field}
        if extra_meta:
            meta.update(extra_meta)
        return {"meta": meta, "fields": self.fields, "dead": self.dead}

    def to_rows(self) -> List[dict]:
        """Corpus rows (meta line + one per event), ready to persist as a
        corpus `<entity>.jsonl`."""
        return [e.to_row() for e in self.events]

    def write_jsonl(self, path) -> int:
        """Persist as a corpus file: `_meta` line then event rows."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = self.to_rows()
        meta = {"_meta": True, "title": self.entity, "category": self.category,
                "events": len(rows), "fields_live": sorted(self.fields),
                "norm_key": self.key_name}
        with open(p, "w") as fh:
            fh.write(json.dumps(meta) + "\n")
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        return len(rows)

    # -- convenience --

    def substantive(self, field: str) -> List[dict]:
        """Segments that record a real CHANGE (the opening/initial value is
        excluded on both construction paths)."""
        return [s for s in self.fields.get(field, []) if not s.get("opening")]

    def current_value(self, field: str) -> Optional[str]:
        segs = self.fields.get(field)
        return segs[-1]["value"] if segs else None

    def restorations(self, field: str) -> List[dict]:
        return [s for s in self.fields.get(field, []) if s.get("restoration")]
