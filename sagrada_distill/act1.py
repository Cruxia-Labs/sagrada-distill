"""Act 1 — what `transform` shows, before any model exists (no key, no torch).

Three blocks (ANSI: _red/_green/_dim; the card: the warm-light _CARD_CSS
palette):

  1. the ZOMBIE LEDGER — one ✗ CAUGHT block per catch: dead-then-readded
     values with retract/re-add dates + shas, then dead values with the
     evidence of what superseded them;
  2. the BRAID — the top-K (default 3) trajectories, ranked zombies >
     restorations > segment count: each key's date-annotated segment chain,
     re-adds flagged [RESTORED];
  3. ONE honest summary line — N events, N catches, or the honest zero.

`--html` renders the same three blocks as a single self-contained card (no
scripts, no external fetches). `--demo` runs it on the planted fixture repo
(retract→re-add history) and labels everything DEMO.
"""
from __future__ import annotations

import html as _html
from typing import Dict, List, Optional

MAX_LEDGER_BLOCKS = 30
MAX_BRAID_SEGMENTS = 10

_KIND_ZOMBIE = "DEAD VALUE CAME BACK"
_KIND_DEAD = "DEAD VALUE"


# --- ANSI idiom ----------------------------------------------------------------

def _red(s: str, color: bool) -> str:
    return f"\033[31m{s}\033[0m" if color else s


def _green(s: str, color: bool) -> str:
    return f"\033[32m{s}\033[0m" if color else s


def _dim(s: str, color: bool) -> str:
    return f"\033[2m{s}\033[0m" if color else s


# --- shared shaping ------------------------------------------------------------

def _day(ev: Optional[dict]) -> str:
    return ((ev or {}).get("ts") or "????-??-??")[:10]


def _sha8(ev: Optional[dict]) -> str:
    ref = (ev or {}).get("ref")
    return f" @{ref[:8]}" if ref else ""


def _q(v, n: int = 60) -> str:
    if v is None:
        return "(retracted)"
    s = str(v)
    return "'" + (s[: n - 1] + "…" if len(s) > n else s) + "'"


def _zombie_evidence(z: dict) -> str:
    death = ("removed" if z.get("superseded_by") is None
             else f"superseded by {_q(z['superseded_by'], 40)}")
    line = (f"retracted {_day(z['retracted'])}{_sha8(z['retracted'])} "
            f"({death}) · re-added {_day(z['restored'])}"
            f"{_sha8(z['restored'])}")
    if z.get("n_revivals", 1) > 1:
        line += f" · came back ×{z['n_revivals']}"
    if z.get("dead_again"):
        line += " · dead again now"
    return line


def _dead_evidence(d: dict) -> str:
    if d.get("superseded_by") is not None:
        return (f"retired {_day(d['retracted'])}{_sha8(d['retracted'])} · "
                f"superseded by {_q(d['superseded_by'], 48)}")
    line = f"removed {_day(d['retracted'])}{_sha8(d['retracted'])}"
    cur = d.get("current")
    if cur is not None and cur != d.get("value"):
        line += f" · the field now says {_q(cur, 44)}"
    else:
        line += " (nothing replaced it)"
    return line


def _ledger_entries(catches: dict) -> List[dict]:
    """One entry per catch: zombies first, then dead values that are not
    already shown as zombies (a zombie that died again is one block)."""
    entries = [{"kind": _KIND_ZOMBIE, "entity": z["entity"],
                "field": z["field"], "value": z["value"],
                "evidence": _zombie_evidence(z)}
               for z in catches["zombies"]]
    zk = {(z["entity"], z["field"], z["key"]) for z in catches["zombies"]}
    entries += [{"kind": _KIND_DEAD, "entity": d["entity"],
                 "field": d["field"], "value": d["value"],
                 "evidence": _dead_evidence(d)}
                for d in catches["dead"]
                if (d["entity"], d["field"], d["key"]) not in zk]
    return entries


def _braid_pick(pages: Dict[str, dict], catches: dict, top_k: int) -> List[tuple]:
    """(entity, field) ranked zombies > restorations > segment count."""
    n_z: Dict[tuple, int] = {}
    for z in catches["zombies"]:
        n_z[(z["entity"], z["field"])] = n_z.get(
            (z["entity"], z["field"]), 0) + 1
    n_r: Dict[tuple, int] = {}
    for r in catches["restorations"]:
        n_r[(r["entity"], r["field"])] = n_r.get(
            (r["entity"], r["field"]), 0) + 1
    cands = []
    for entity in sorted(pages):
        for field in sorted(pages[entity]["fields"]):
            segs = pages[entity]["fields"][field]
            if len(segs) < 2:
                continue
            key = (entity, field)
            cands.append((-n_z.get(key, 0), -n_r.get(key, 0), -len(segs),
                          entity, field))
    cands.sort()
    return [(e, f, -z, -r, -n) for z, r, n, e, f in cands[:top_k]]


def _braid_rows(segs: List[dict]) -> List[tuple]:
    """(date, value_repr, restored) per segment — [RESTORED] marks ANY re-add
    of a key seen earlier in the chain (N4 restorations AND gap-mediated
    re-adds)."""
    rows = []
    seen = set()
    for s in segs:
        k = s["key"]
        restored = k is not None and k in seen
        if k is not None:
            seen.add(k)
        ts = (s.get("start_ts") or "(opening)")[:10]
        rows.append((ts, _q(s["value"], 64), restored))
    return rows


def _honest_summary(name: str, n_events: int, counts: dict) -> tuple:
    """(text, caught?) — the one-line summary, red when catches exist."""
    if counts["catches"]:
        return (f"CRUX {name}: {n_events} change events · "
                f"{counts['catches']} CAUGHT "
                f"({counts['zombies']} came back · {counts['dead']} dead)",
                True)
    return (f"CRUX {name}: {n_events} change events · 0 CAUGHT — "
            f"nothing in this history died (honest zero)", False)


# --- the terminal rendering ------------------------------------------------------

def render(name: str, pages: Dict[str, dict], catches: dict, *,
           n_events: int, state_root: str = "", receipt_rel: str = "",
           artifact: str = "", top_k: int = 3, color: bool = False,
           demo: bool = False, max_catches: int = MAX_LEDGER_BLOCKS) -> str:
    lines: List[str] = [""]
    if demo:
        lines.append(_dim("  DEMO — synthetic fixture history (planted "
                          "retract→re-add cycles); point transform at your "
                          "own repo next", color))
        lines.append("")

    # 1. the zombie ledger
    entries = _ledger_entries(catches)
    cap = max_catches if max_catches > 0 else len(entries)
    for e in entries[:cap]:
        lines.append(f"  {_red('✗ CAUGHT', color)} [{e['kind']}]  "
                     f"{e['entity']} · {e['field']}")
        lines.append(_dim(f"      {_q(e['value'], 68)}", color))
        lines.append(_dim(f"      {e['evidence']}", color))
        lines.append("")
    if len(entries) > cap:
        lines.append(_dim(f"  … and {len(entries) - cap} more "
                          f"catches (catches.json lists every one)", color))
        lines.append("")

    # 2. the braid
    picks = _braid_pick(pages, catches, top_k)
    if picks:
        lines.append(f"  THE BRAID — top {len(picks)} trajectories "
                     f"(zombies > restorations > changes)")
        lines.append("")
        for entity, field, z, r, n in picks:
            badge = " · ".join(
                ([f"{z} zombie{'s' if z != 1 else ''}"] if z else [])
                + ([f"{r} restoration{'s' if r != 1 else ''}"] if r else [])
                + [f"{n} segments"])
            lines.append(f"  {entity} · {field} — {badge}")
            rows = _braid_rows(pages[entity]["fields"][field])
            if len(rows) > MAX_BRAID_SEGMENTS:
                lines.append(_dim(
                    f"      … {len(rows) - MAX_BRAID_SEGMENTS + 1} earlier "
                    f"segments", color))
                rows = rows[-(MAX_BRAID_SEGMENTS - 1):]
            for ts, val, restored in rows:
                lines.append(f"      {ts:10}  {val}"
                             + (_red(" [RESTORED]", color) if restored else ""))
            lines.append("")

    # 3. one honest line, then the dim receipt footer
    text, caught = _honest_summary(name, n_events, catches["counts"])
    lines.append(_red(text, color) if caught else _green(text, color))
    if state_root:
        lines.append(_dim(f"state_root {state_root[:15]}… · {receipt_rel} · "
                          f"verify offline: python -m sagrada_distill.er1_verify "
                          f"{artifact}/{receipt_rel}", color))
    return "\n".join(lines)


# --- the card --------------------------------------------------------------------

_EXTRA_CSS = """
.verdict.ok{background:var(--sage)}
.verdict.demo{background:var(--terra)}
.catch{border-top:1px solid var(--line);padding:9px 0 8px}
.catch:first-of-type{border-top:0;padding-top:2px}
.cterm{font:700 13px/1.4 var(--mono);margin:0}
.ckind{font:700 10px/1 var(--mono);letter-spacing:.08em;color:var(--red);
margin-left:6px}
.cval{font-size:14px;line-height:1.45;margin:3px 0 2px}
.cev{font:11px/1.5 var(--mono);color:var(--ink2);margin:0}
.braid{font:12px/1.7 var(--mono);white-space:pre-wrap;margin:0;
word-break:break-word}
.bhead{font:700 12px/1.6 var(--mono);margin:10px 0 2px}
.bhead:first-of-type{margin-top:0}
.rest{color:var(--red);font-weight:700}
.gap{color:var(--faint);font-style:italic}
"""


def render_html(name: str, pages: Dict[str, dict], catches: dict, *,
                n_events: int, state_root: str = "", receipt_rel: str = "",
                top_k: int = 3, demo: bool = False,
                max_catches: int = MAX_LEDGER_BLOCKS) -> str:
    esc = _html.escape
    counts = catches["counts"]
    chip = (f'<span class="verdict">✗ {counts["catches"]} CAUGHT</span>'
            if counts["catches"] else
            '<span class="verdict ok">0 CAUGHT · honest zero</span>')
    if demo:
        chip += '<span class="verdict demo">DEMO</span>'

    # 1. the zombie ledger
    entries = _ledger_entries(catches)
    cap = max_catches if max_catches > 0 else len(entries)
    rows = []
    for e in entries[:cap]:
        rows.append(
            f'<div class="catch"><p class="cterm">✗ {esc(e["entity"])} · '
            f'{esc(e["field"])}<span class="ckind">{esc(e["kind"])}</span></p>'
            f'<p class="cval">{esc(_q(e["value"], 90))}</p>'
            f'<p class="cev">{esc(e["evidence"])}</p></div>')
    if len(entries) > cap:
        rows.append(f'<div class="catch"><p class="cev">… and '
                    f'{len(entries) - cap} more catches — '
                    f'catches.json lists every one</p></div>')
    ledger = "".join(rows) or '<p class="cev">no catches in this history</p>'

    # 2. the braid
    braids = []
    for entity, field, z, r, n in _braid_pick(pages, catches, top_k):
        badge = " · ".join(
            ([f"{z} zombie{'s' if z != 1 else ''}"] if z else [])
            + ([f"{r} restoration{'s' if r != 1 else ''}"] if r else [])
            + [f"{n} segments"])
        chain = []
        for ts, val, restored in _braid_rows(pages[entity]["fields"][field]):
            v = (f'<span class="gap">{esc(val)}</span>'
                 if val == "(retracted)" else esc(val))
            chain.append(f"{esc(ts):>10}  {v}"
                         + (' <span class="rest">[RESTORED]</span>'
                            if restored else ""))
        braids.append(f'<p class="bhead">{esc(entity)} · {esc(field)} — '
                      f'{esc(badge)}</p><p class="braid">'
                      + "\n".join(chain) + "</p>")
    braid = "".join(braids) or '<p class="cev">no multi-segment trajectories yet</p>'

    # 3. the honest line + replay footer
    text, _caught = _honest_summary(name, n_events, counts)
    footer = f"state_root {esc(state_root)}"
    if receipt_rel:
        footer += (f" · {esc(receipt_rel)} · verify offline: "
                   f"python -m sagrada_distill.er1_verify &lt;record&gt;/"
                   f"{esc(receipt_rel)}")

    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>{esc(name)}.crux — act 1</title>
<style>{_CARD_CSS}{_EXTRA_CSS}</style></head><body>
<p class="h">crux · {esc(name)} — the zombie ledger{chip}</p>
<div class="panel record"><p class="plabel">✗ Caught — what died in your history</p>
{ledger}</div>
<div class="panel said"><p class="plabel">The braid — top trajectories</p>
{braid}</div>
<p class="cost">{esc(text)}</p>
<p class="replay">{footer}</p>
</body></html>"""


# --- the warm-light exhibit palette (vendored) ----------------------------------

_CARD_CSS = """
:root{--bg:#FAFAF8;--card:#FFFFFF;--ink:#1A1A1A;--ink2:#666666;--faint:#999999;
--sage:#4A7C59;--terra:#C97D3A;--red:#B4432F;--line:rgba(0,0,0,.08);
--mono:ui-monospace,SFMono-Regular,Menlo,monospace;
--serif:Charter,Georgia,'Times New Roman',serif}
body{background:var(--bg);color:var(--ink);font-family:var(--serif);
margin:0;padding:28px;max-width:680px}
.h{font:700 12px/1 var(--mono);letter-spacing:.12em;text-transform:uppercase;
color:var(--faint);margin:0 0 14px}
.verdict{display:inline-block;font:700 11px/1 var(--mono);letter-spacing:.1em;
color:#fff;background:var(--red);border-radius:6px;padding:5px 9px;margin-left:8px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:16px 18px;margin:0 0 12px}
.said{border-top:3px solid var(--faint)}
.record{border-top:3px solid var(--terra)}
.plabel{font:700 10px/1 var(--mono);letter-spacing:.1em;text-transform:uppercase;
color:var(--faint);margin:0 0 8px}
.prose{font-size:16px;line-height:1.55;margin:0;white-space:pre-wrap}
.chips{margin-top:10px}
.chip{display:inline-block;font:11px/1 var(--mono);color:var(--ink2);
background:var(--bg);border:1px solid var(--line);border-radius:6px;
padding:4px 7px;margin-right:6px}
.diverge{color:var(--red);font-size:14px;margin:2px 0 12px;font-style:italic}
.cost{font-size:14px;color:var(--ink2);margin:0 0 4px}
.anchor{font-size:12px;color:var(--faint);margin:0 0 14px}
.replay{font:11px/1.6 var(--mono);color:var(--ink2);border-top:1px solid var(--line);
padding-top:10px;word-break:break-all}
"""
