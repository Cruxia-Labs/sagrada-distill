"""Question generation over the record's timelines — seeded, replayable.

Three question families, one per graded cell:

  AS-OF (CAL)   "what value held at time t?" Times are sampled uniformly
                over the field's covered span, EXCLUDING a symmetric
                +/-3-day window around each change boundary — answers at
                the exact flip instant are ambiguous, and the exclusion is
                symmetric so it cannot bias toward stable regions. Each
                question carries its LOCAL VOLATILITY (changes/year in a
                2-year window around t) — the hedging signal calibration
                is scored against.
  ORDER         "did value A hold before value B?" The surface contains
                the two VALUES only, never timestamps or indices.
                Single-occurrence values only: a value that came back held
                both BEFORE and AFTER its counterpart, so the question has
                no single true answer (revivals are ZOMB's business).
                Balanced by construction: each unordered pair is emitted
                once, a seeded coin deciding (A,B) vs (B,A) — a
                majority-class reader sits at 0.5.
  ZOMB          the zombie family: (a) dead-bait as-of questions — asked
                inside a LIVE segment while a value that was already dead
                at t, with pre-t frequency >= the live value's, exists as
                bait (the shortcut's bait); (b) restoration probes — as-of
                inside a segment whose value came back.

      The pre-t bait law is strict — no future information ever reaches a
      question's surface:
        - A value is DEAD AT t iff at least one of its segments ENDED at
          or before t and it is not the value active at t. Full-timeline
          deadness is deliberately NOT consulted.
        - PRE-t FREQUENCY of a value = over its segments started before
          t: 1 + cosmetic_churn for segments that also ENDED at/before t;
          1 (the start event only) for a segment still open at t.
        - Bait = the (pre_t_freq, key)-max candidate, drawn from a sorted
          list, never raw set order (replay law).

TRAIN/EVAL SPLIT — a pure function of the question, never of the model:
time-carrying questions split by 8 equal time bands over the page span;
bands 2 and 5 (mid-early + mid-late, never the opening/closing bands) are
EVAL, the rest TRAIN, with the same +/-3-day band-edge exclusion. ORDER
pairs split by sha256 of the unordered pair — h % 5 == 0 -> eval (20%),
else train (sha256, not hash(), which is per-process randomized and would
break replay).

Fields with fewer than 2 dated changes yield NO questions — an unchanged
field has no history to ask about (the disclosure lives in
docs/QUERIES.md). Every question is a dict carrying its cell, page, field,
surface inputs, the answer key, and its segment indices, so the mind, the
floors, and the grader all read the SAME objects.
"""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timezone

EXCLUSION_S = 3 * 24 * 3600          # +/-3 days around segment flips
TEXTURE_WIN_S = 2 * 365 * 24 * 3600  # 2-year symmetric volatility window
ASOF_PER_FIELD = 40                  # as-of samples per (page, field)
ORDER_PER_FIELD = 30                 # same-field order pairs cap
ZOMB_PER_FIELD = 20                  # dead-bait cap

N_BANDS = 8
EVAL_BANDS = frozenset({2, 5})
ORDER_EVAL_MOD = 5                   # pair-hash % 5 == 0 -> eval (20%)


def _ts(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def band_split(t, lo, hi):
    """-> ('train'|'eval'|None) for a time-carrying question; None = too
    close to a band edge (the declared exclusion margin)."""
    width = (hi - lo) / N_BANDS
    pos = min(int((t - lo) / width), N_BANDS - 1)
    edge = min((t - lo) % width, width - (t - lo) % width)
    if edge < EXCLUSION_S:
        return None
    return "eval" if pos in EVAL_BANDS else "train"


def pair_split(title, field, key_a, key_b):
    """Split of unordered ORDER pairs — sha256 of the pair, replay-stable:
    h % 5 == 0 -> eval, else train."""
    lo_k, hi_k = sorted([key_a, key_b])
    h = int.from_bytes(hashlib.sha256(
        f"{title}\x00{field}\x00{lo_k}\x00{hi_k}".encode()).digest()[:4],
        "big")
    return "eval" if h % ORDER_EVAL_MOD == 0 else "train"


def _segments_ts(segs):
    """[(start_ts_epoch|None, key, seg_index, restoration)] in order."""
    return [(None if s["start_ts"] is None else _ts(s["start_ts"]),
             s["key"], i, bool(s.get("restoration"))) for i, s in
            enumerate(segs)]


def _segment_windows(segs):
    """[(start_epoch|None, end_epoch|None, key, cosmetic_churn, i)] in
    order; end = the next segment's start (None while still open at the
    stream's end). Opening segments (start None) are open-from-origin."""
    starts = [None if s["start_ts"] is None else _ts(s["start_ts"])
              for s in segs]
    out = []
    for i, s in enumerate(segs):
        end = starts[i + 1] if i + 1 < len(segs) else None
        out.append((starts[i], end, s["key"], s["cosmetic_churn"], i))
    return out


def pre_t_freq(windows, t):
    """PRE-t occurrence frequency per key (the pre-t law in the module
    docstring): segments started before t contribute 1 + cosmetic_churn if
    they also ENDED at/before t, else 1 (start event only — churn inside a
    segment still open at t is not localized, so it is never counted
    pre-t)."""
    freq = {}
    for start, end, key, churn, _ in windows:
        if key is None:
            continue
        if start is not None and start >= t:
            continue                      # not started pre-t
        ended = end is not None and end <= t
        freq[key] = freq.get(key, 0) + (1 + churn if ended else 1)
    return freq


def dead_keys_at(windows, t, live_key):
    """Sorted keys DEAD AT t: superseded before t — at least one segment
    ended at/before t — and not the key active at t. Sorted list, never
    raw set order (replay law)."""
    return sorted({key for _, end, key, _, _ in windows
                   if key is not None and key != live_key
                   and end is not None and end <= t})


def volatility(segs_ts, t, win=TEXTURE_WIN_S):
    """Substantive boundary count in [t-win/2, t+win/2] -> changes/year."""
    half = win / 2
    n = sum(1 for ts, _, _, _ in segs_ts[1:]
            if ts is not None and t - half <= ts <= t + half)
    return n * (365 * 24 * 3600) / win


def key_at(segs_ts, t):
    """(key, seg_index) active at epoch t (None key = gap/opening)."""
    cur_key, cur_i = segs_ts[0][1], segs_ts[0][2]
    for ts, k, i, _ in segs_ts[1:]:
        if ts is not None and ts <= t:
            cur_key, cur_i = k, i
        else:
            break
    return cur_key, cur_i


def gen_asof(title, field, segs, rng):
    segs_ts = _segments_ts(segs)
    bounds = [ts for ts, _, _, _ in segs_ts if ts is not None]
    if len(bounds) < 2:
        return []
    lo, hi = min(bounds), max(bounds)
    if hi - lo < 4 * EXCLUSION_S:
        return []
    out = []
    tries = 0
    while len(out) < ASOF_PER_FIELD and tries < ASOF_PER_FIELD * 8:
        tries += 1
        t = rng.uniform(lo, hi)
        if any(abs(t - b) < EXCLUSION_S for b in bounds):
            continue
        split = band_split(t, lo, hi)
        if split is None:
            continue
        key, seg_i = key_at(segs_ts, t)
        out.append({
            "cell": "CAL", "split": split, "title": title, "field": field,
            "t": t, "span": (lo, hi), "answer_key": key, "seg_index": seg_i,
            "volatility": volatility(segs_ts, t),
            "restoration": segs_ts[seg_i][3],
        })
    return out


def gen_order(title, field, segs, rng):
    occ = {}
    for s in segs:
        if s["key"] is not None:
            occ[s["key"]] = occ.get(s["key"], 0) + 1
    # single-occurrence keys only: a restored key holds both BEFORE and
    # AFTER its counterpart, so "did A hold before B?" has no single
    # true answer at surface grain — revivals are ZOMB's business
    subs = [(i, s) for i, s in enumerate(segs)
            if s["start_ts"] is not None and s["key"] is not None
            and occ[s["key"]] == 1]
    pairs = [(a, b) for ai, (a, _) in enumerate(subs)
             for (b, _) in subs[ai + 1:]
             if segs[a]["key"] != segs[b]["key"]]
    rng.shuffle(pairs)
    out = []
    for a, b in pairs[:ORDER_PER_FIELD]:
        # split BEFORE the coin: pair_split consumes no rng, so the rng
        # stream is untouched by the split decision
        split = pair_split(title, field, segs[a]["key"], segs[b]["key"])
        first, second = (a, b) if rng.random() < 0.5 else (b, a)
        out.append({
            "cell": "ORDER",
            "split": split,
            "title": title, "field": field,
            "value_a": segs[first]["value"], "key_a": segs[first]["key"],
            "value_b": segs[second]["value"], "key_b": segs[second]["key"],
            # presented-A is segs[first]; it held first iff its segment
            # index precedes presented-B's (a < b always, coin decides
            # which of the two is presented as A)
            "answer_a_first": first < second,
            "seg_a": first, "seg_b": second,
        })
    return out


def gen_zomb(title, field, segs, rng):
    segs_ts = _segments_ts(segs)
    bounds = [ts for ts, _, _, _ in segs_ts if ts is not None]
    if len(bounds) < 2:
        return []
    span_lo, span_hi = min(bounds), max(bounds)
    windows = _segment_windows(segs)
    out = []
    # (a) dead-bait as-of: question inside a LIVE segment while a
    # PRE-t-DEAD key of higher-or-equal PRE-t frequency exists as bait.
    # Deadness AND frequency are computed from the pre-t history ONLY —
    # full-timeline deadness and frequencies are never consulted, so no
    # eval-band future leaks into a train question's surface.
    live_spans = [(i, s) for i, s in enumerate(segs)
                  if s["key"] is not None and s["start_ts"] is not None]
    rng.shuffle(live_spans)
    for i, s in live_spans:
        if len(out) >= ZOMB_PER_FIELD:
            break
        start = _ts(s["start_ts"])
        end = (_ts(segs[i + 1]["start_ts"])
               if i + 1 < len(segs) and segs[i + 1]["start_ts"] else None)
        if end is not None and end - start < 2 * EXCLUSION_S:
            continue
        t = start + EXCLUSION_S if end is None else (start + end) / 2
        split = band_split(t, span_lo, span_hi)
        if split is None:
            continue
        freq = pre_t_freq(windows, t)
        answer_f = freq.get(s["key"], 0)
        baits = [k for k in dead_keys_at(windows, t, s["key"])
                 if freq.get(k, 0) >= answer_f]
        if not baits:
            continue
        # (freq, key) tie-break over a SORTED candidate list: a bare
        # max() over set order would follow per-process hash order and
        # desync the question set (hence train vocab + answerable mask)
        # across replays
        bait = max(baits, key=lambda k: (freq[k], k))
        out.append({
            "cell": "ZOMB", "kind": "dead_bait", "split": split,
            "title": title, "field": field, "t": t,
            "span": (span_lo, span_hi), "answer_key": s["key"],
            "bait_key": bait, "bait_freq": freq[bait],
            "answer_freq": answer_f, "seg_index": i,
        })
    # (b) restoration probes: every restored segment gets one
    # (restoration status at t references only prior segments of the same
    # key, so it is pre-t computable by definition)
    for i, s in enumerate(segs):
        if s.get("restoration") and s["start_ts"] is not None:
            start = _ts(s["start_ts"])
            end = (_ts(segs[i + 1]["start_ts"])
                   if i + 1 < len(segs) and segs[i + 1]["start_ts"] else None)
            if end is not None and end - start < 2 * EXCLUSION_S:
                continue
            t = start + EXCLUSION_S if end is None else (start + end) / 2
            split = band_split(t, span_lo, span_hi)
            if split is None:
                continue
            out.append({
                "cell": "ZOMB", "kind": "restored", "split": split,
                "title": title, "field": field, "t": t,
                "span": (span_lo, span_hi), "answer_key": s["key"],
                "seg_index": i,
            })
    return out


def gen_page(title, page, seed):
    """All questions for one page dict from the corpus loader."""
    rng = random.Random(f"{seed}:{title}")
    qs = []
    for field, segs in page["fields"].items():
        if len(segs) < 2:
            continue
        qs += gen_asof(title, field, segs, rng)
        qs += gen_order(title, field, segs, rng)
        qs += gen_zomb(title, field, segs, rng)
    return qs
