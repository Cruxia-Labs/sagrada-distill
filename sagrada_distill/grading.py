"""The answer grading law — how a model's prose is graded against the record.

Frozen, seven rules; every parse failure fails TOWARD the model under
grading (an unparseable answer is an abstention, never a miss invented by
the grader):

  1. only the LAST "ANSWER:" line parses ("answer" / "final answer";
     markdown, list markers, and fullwidth-colon lenient);
  2. a whole-answer abstain cue ("UNKNOWN", "n/a", "not sure", ... —
     optionally followed by pure punctuation) -> ABSTAIN;
  3. the normalized answer (stream.norm_key) matching a candidate exactly
     -> that candidate;
  4. else BIDIRECTIONAL substring containment against the candidates — a
     candidate c hits if c is inside the normalized answer OR the answer
     is inside c; exactly one hit -> that candidate;
  5. several hits: if exactly one hit is a superset of every other hit
     (the hits are nested), pick the longest; genuinely non-nested hits
     are a true ambiguity -> ABSTAIN;
  6. NO fuzzy tier: membership only; the pick is always a candidate key
     or ABSTAIN, never anything else;
  7. the last "CONFIDENCE:" line parses in priority: a fraction "a/b" ->
     a/b clipped to [0,1]; a bare float already in [0,1] as-is; anything
     else percent-style, clipped [0,100]/100. Missing -> 0.5.

For ORDER questions only "ANSWER: A|B" parses; anything else is the coin
(p_a_first = 0.5). No model is in the loop here: grading is a pure
function of (prose, candidates), so a graded exchange replays exactly.
"""
from __future__ import annotations

import re

from .floors import ABSTAIN

GRADING_LAW_VERSION = "answer-law/v3"

# the label is "answer" or "final answer"; the separator class tolerates
# a fullwidth colon "：" alongside ASCII ":" / "-" / em-dash.
_ANSWER_RE = re.compile(
    r"^[ \t>*#-]*(?:\*\*)?(?:final\s+)?answer(?:\*\*)?\s*[:\-—：]\s*"
    r"(?:\*\*)?(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE)
_CONF_RE = re.compile(
    r"^[ \t>*#-]*(?:\*\*)?confidence(?:\*\*)?\s*[:\-—：]\s*(?:\*\*)?(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE)
# a decimal or a fraction, in that priority (a fraction like 9/10 must
# not be read as the bare int 9).
_CONF_FRAC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)")
_CONF_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_ORDER_RE = re.compile(r"^\(?([ab])\)?(?:[\s.,:;)!]|$)")

# frozen cue list (whole-answer match, casefolded, markdown-stripped —
# the whole answer must BE the cue, optionally + a punctuation-only tail).
_ABSTAIN_CUES = ("unknown", "i don't know", "i do not know", "unsure",
                 "not sure", "cannot tell", "can't tell", "uncertain",
                 "no answer", "n/a", "abstain")
# the tail allowed after a whole-answer cue: pure punctuation/whitespace
# ("UNKNOWN.", "N/A!", "unsure ..."), never further alphanumeric content.
_CUE_PUNCT = " \t.,;:!?)-–—…\"'`*_"


def _strip_md(v):
    return (v or "").strip().strip("*_`'\"").strip()


def _is_abstain_cue(vl):
    """ABSTAIN only when the WHOLE casefolded answer IS a cue plus a
    PURELY punctuation/whitespace tail (no further alphanumeric content).
    This keeps genuine abstentions working ("UNKNOWN", "N/A", "I don't
    know.", "unsure!") but never swallows a legitimate value that merely
    BEGINS with a cue word and continues into real content ("Unknown
    Pleasures", "No Answer Records", "Not Sure Records")."""
    v = vl.strip()
    for c in _ABSTAIN_CUES:
        if v == c:
            return True
        if v.startswith(c) and not v[len(c):].strip(_CUE_PUNCT).strip():
            return True
    return False


def _last_answer(prose):
    m = _ANSWER_RE.findall(prose or "")
    return _strip_md(m[-1]) if m else None


def parse_confidence(prose):
    """Rule 7: the last CONFIDENCE line, parsed in priority:
      - a fraction "a/b" (b != 0) -> a/b clipped to [0,1]  ("9/10" -> 0.9);
      - else a decimal/int:
          * a bare float already in [0,1] is taken as-is ("0.9" -> 0.9);
          * anything else is a percent-style magnitude, clipped [0,100]/100
            ("90" -> 0.9, "150" -> 1.0, "85" -> 0.85, "0" -> 0.0).
    Missing line or no numeric token -> 0.5."""
    m = _CONF_RE.findall(prose or "")
    if not m:
        return 0.5
    s = _strip_md(m[-1])
    fr = _CONF_FRAC_RE.search(s)
    if fr:
        num, den = float(fr.group(1)), float(fr.group(2))
        if den == 0:
            return 0.5
        return min(1.0, max(0.0, num / den))
    n = _CONF_NUM_RE.search(s)
    if not n:
        return 0.5
    val = float(n.group(0))
    if "." in n.group(0) and 0.0 <= val <= 1.0:
        return val                            # already-normalized bare float
    return min(100.0, max(0.0, val)) / 100


def parse_answer(prose, candidates):
    """The frozen seven-rule law for as-of (CAL/ZOMB) answers.
    candidates = floors.candidate_vocab[(title, field)] (norm_key
    strings). -> {pick, conf, rule, multi_candidate}; pick is a
    candidate key or floors.ABSTAIN — never anything else (rule 6)."""
    from .stream import norm_key

    conf = parse_confidence(prose)                         # rule 7
    val = _last_answer(prose)                              # rule 1
    if val is None:
        return {"pick": ABSTAIN, "conf": conf,
                "rule": "no_answer_line", "multi_candidate": False}
    vl = val.casefold()
    if _is_abstain_cue(vl):                                # rule 2
        return {"pick": ABSTAIN, "conf": conf,
                "rule": "abstain_cue", "multi_candidate": False}
    nk = norm_key(val)
    if nk is not None and nk in candidates:                # rule 3
        return {"pick": nk, "conf": conf,
                "rule": "exact", "multi_candidate": False}
    # rule 4: BIDIRECTIONAL substring match — a candidate c hits if c is
    # inside the normalized answer (answer longer: "version python 3") OR
    # the answer is inside c (answer shorter: honorific/qualifier/reorder).
    # NO fuzzy tier (rule 6): membership only.
    hits = [c for c in candidates if c and nk and (c in nk or nk in c)]
    if len(hits) == 1:
        return {"pick": hits[0], "conf": conf,
                "rule": "substring", "multi_candidate": False}
    if len(hits) >= 2:                                     # rule 5 (>=2 case)
        # if exactly one hit is a SUPERSET of every other hit (all the
        # others are substrings of it), the hits are nested — pick the
        # longest rather than ABSTAIN. Only genuinely non-nested hits are
        # a true multi_candidate ambiguity.
        longest = max(hits, key=len)
        if all(h in longest for h in hits):
            return {"pick": longest, "conf": conf,
                    "rule": "substring_nested", "multi_candidate": False}
        return {"pick": ABSTAIN, "conf": conf,
                "rule": "multi_candidate", "multi_candidate": True}
    return {"pick": ABSTAIN, "conf": conf,                 # rule 5 (zero case)
            "rule": "no_match", "multi_candidate": False}


def parse_order(prose):
    """Rules 1/2/7 for ORDER: only 'ANSWER: A|B' (markdown/'option'/trailing
    punctuation lenient) parses; anything else -> p_a_first 0.5.
    p_a_first = conf if A else 1 - conf (the literal frozen law)."""
    conf = parse_confidence(prose)
    val = _last_answer(prose)
    if val is None:
        return {"p_a_first": 0.5, "conf": 0.5, "rule": "no_answer_line"}
    vl = val.casefold()
    if _is_abstain_cue(vl):
        return {"p_a_first": 0.5, "conf": 0.5, "rule": "abstain_cue"}
    if vl.startswith("option "):
        vl = vl[len("option "):]
    m = _ORDER_RE.match(vl)
    if not m:
        return {"p_a_first": 0.5, "conf": 0.5, "rule": "order_unparsed"}
    p = conf if m.group(1) == "a" else 1.0 - conf
    return {"p_a_first": p, "conf": conf, "rule": "ab"}
