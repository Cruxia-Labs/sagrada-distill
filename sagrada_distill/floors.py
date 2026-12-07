"""The floor family — the strongest simple readers the mind must beat.

Every floor is fit on TRAIN-split questions only and answers from the bare
question surface. as-of floors -> (key, confidence); ORDER floors ->
p_a_first in [0,1] (0.5 = abstain). Floors are candidate RANKERS over the
same per-(page,field) candidate vocabulary the mind uses — a floor scores
every candidate; candidates it has no signal for get a uniform tail — so
mind and floors are always scored on identical questions with identical
denominators (battery.score_arm enforces it).

The family is deliberately strong. Interpolating readers (kNN 1/3/5,
last-before, bracket — whose confidence hedges by distance ratio exactly
where the record was volatile), a majority reader, an order closure over
train pairs, mean-train-timestamp / numeric-surface / year-surface order
readers, and their cascade (closure -> mean_ts -> numeric -> year). A mind
that cannot beat these has not learned anything a lookup table doesn't
already know — the report card says so, per metric, with the floor named.
"""
from __future__ import annotations

import bisect
import re
from collections import Counter, defaultdict

_NUM = re.compile(r"\d[\d,\.]*")
_YEAR = re.compile(r"\b(19|20)\d\d\b")


def candidate_vocab(train_queries):
    """The ONE candidate law (mirrors mind_memory.Vocab._qkeys):
    (title, field) -> sorted candidate key list."""
    vocab = defaultdict(set)
    for q in train_queries:
        pf = (q["title"], q["field"])
        if q["cell"] == "ORDER":
            vocab[pf].update((q["key_a"], q["key_b"]))
        else:
            vocab[pf].add(q["answer_key"])
            if q.get("bait_key"):
                vocab[pf].add(q["bait_key"])
    return {pf: sorted(k for k in ks if k is not None)
            for pf, ks in vocab.items()}


class FloorFamily:
    """All floors share one fit; each answers per query."""

    def __init__(self, train_queries):
        self.vocab = candidate_vocab(train_queries)
        self.asof_ts = defaultdict(list)     # pf -> [(t, key)] sorted
        for q in train_queries:
            if q["cell"] in ("CAL", "ZOMB"):
                self.asof_ts[(q["title"], q["field"])].append(
                    (q["t"], q["answer_key"]))
        for v in self.asof_ts.values():
            v.sort()
        self.key_ts = defaultdict(lambda: defaultdict(list))
        for pf, v in self.asof_ts.items():
            for t, k in v:
                if k is not None:
                    self.key_ts[pf][k].append(t)
        self.majority = {
            pf: Counter(k for _, k in v if k is not None).most_common(1)
            for pf, v in self.asof_ts.items()}
        # ORDER closure (majority edges + reachability)
        edge_votes = defaultdict(Counter)
        for q in train_queries:
            if q["cell"] != "ORDER":
                continue
            a, b = q["key_a"], q["key_b"]
            first, second = (a, b) if q["answer_a_first"] else (b, a)
            edge_votes[(q["title"], q["field"])][(first, second)] += 1
        self.reach = {}
        for pf, votes in edge_votes.items():
            adj = defaultdict(set)
            for (a, b), n in votes.items():
                if n >= votes.get((b, a), 0):
                    adj[a].add(b)
            reach = {}
            for src in sorted(adj):
                seen, stack = set(), [src]
                while stack:
                    u = stack.pop()
                    for w in sorted(adj.get(u, ())):
                        if w not in seen:
                            seen.add(w)
                            stack.append(w)
                reach[src] = seen
            self.reach[pf] = reach

    # ------------------------------------------------------------ as-of

    def _store(self, q):
        return self.asof_ts.get((q["title"], q["field"]), [])

    def knn(self, q, k):
        v = self._store(q)
        if not v:
            return None, 0.0
        ts = [t for t, _ in v]
        i = bisect.bisect_left(ts, q["t"])
        nb = sorted(range(max(0, i - k), min(len(v), i + k)),
                    key=lambda j: abs(ts[j] - q["t"]))[:k]
        votes = Counter(v[j][1] for j in nb)
        key, n = votes.most_common(1)[0]
        return key, n / len(nb)

    def last_before(self, q):
        v = self._store(q)
        if not v:
            return None, 0.0
        ts = [t for t, _ in v]
        i = bisect.bisect_right(ts, q["t"]) - 1
        return (v[i][1], 1.0) if i >= 0 else (v[0][1], 0.5)

    def bracket(self, q):
        """last_before + first_after; agreement -> conf 1.0 (plateau);
        disagreement -> nearer answer, conf = far/(near+far) (automatic
        hedging inside volatile regions — the calibration-signature
        reader)."""
        v = self._store(q)
        if not v:
            return None, 0.0
        ts = [t for t, _ in v]
        i = bisect.bisect_right(ts, q["t"]) - 1
        j = i + 1
        if i < 0:
            return v[0][1], 0.5
        if j >= len(v):
            return v[i][1], 1.0
        (tb, kb), (ta, ka) = v[i], v[j]
        if kb == ka:
            return kb, 1.0
        db, da = q["t"] - tb, ta - q["t"]
        if db <= da:
            return kb, da / (db + da)
        return ka, db / (db + da)

    def field_majority(self, q):
        m = self.majority.get((q["title"], q["field"]))
        if not m:
            return None, 0.0
        key, n = m[0]
        total = len(self._store(q)) or 1
        return key, n / total

    def asof_answers(self, q):
        return {"knn1": self.knn(q, 1), "knn3": self.knn(q, 3),
                "knn5": self.knn(q, 5), "last_before": self.last_before(q),
                "bracket": self.bracket(q),
                "field_majority": self.field_majority(q)}

    # ------------------------------------------------------------ order

    def closure(self, q):
        r = self.reach.get((q["title"], q["field"]), {})
        a, b = q["key_a"], q["key_b"]
        if b in r.get(a, ()):
            return 1.0
        if a in r.get(b, ()):
            return 0.0
        return 0.5

    def mean_ts(self, q):
        """Order keys by mean train as-of answer timestamp; abstain unless
        both keys have train timestamps."""
        kt = self.key_ts.get((q["title"], q["field"]), {})
        ta, tb = kt.get(q["key_a"]), kt.get(q["key_b"])
        if not ta or not tb:
            return 0.5
        ma, mb = sum(ta) / len(ta), sum(tb) / len(tb)
        if ma == mb:
            return 0.5
        return 1.0 if ma < mb else 0.0

    @staticmethod
    def _first_num(s):
        m = _NUM.search(s or "")
        if not m:
            return None
        try:
            return float(m.group(0).replace(",", ""))
        except ValueError:
            return None

    def numeric_surface(self, q):
        """Monotone-number reader over the bare value surface."""
        na = self._first_num(q.get("value_a"))
        nb = self._first_num(q.get("value_b"))
        if na is None or nb is None or na == nb:
            return 0.5
        return 1.0 if na < nb else 0.0

    def year_surface(self, q):
        ya = _YEAR.search(q.get("value_a") or "")
        yb = _YEAR.search(q.get("value_b") or "")
        if not ya or not yb or ya.group(0) == yb.group(0):
            return 0.5
        return 1.0 if int(ya.group(0)) < int(yb.group(0)) else 0.0

    def cascade(self, q):
        """closure -> mean_ts -> numeric -> year (first non-abstain — the
        measured-strongest configuration)."""
        for fn in (self.closure, self.mean_ts, self.numeric_surface,
                   self.year_surface):
            p = fn(q)
            if p != 0.5:
                return p
        return 0.5

    def order_answers(self, q):
        return {"closure": self.closure(q), "mean_ts": self.mean_ts(q),
                "numeric_surface": self.numeric_surface(q),
                "year_surface": self.year_surface(q),
                "cascade": self.cascade(q), "coin": 0.5}


ASOF_FLOORS = ("knn1", "knn3", "knn5", "last_before", "bracket",
               "field_majority")
ORDER_FLOORS = ("closure", "mean_ts", "numeric_surface", "year_surface",
                "cascade", "coin")


# A gap (None) as-of pick is an explicit NON-ANSWER, not a dropped query:
# scored over the IDENTICAL answerable subset as the mind — a miss for
# acc, and (never == any real bait_key) NOT an emission for bait_emission.
# Dropping it would shrink the floor denominator below the mind's and bias
# the bait-suppression comparison in the mind's favour. A NUL-prefixed
# marker can never collide with a real value key.
ABSTAIN = "\x00__abstain__"


def floor_answer_maps(family, queries, ans_ids):
    """-> {floor_name: {qidx: (pick, conf)}} for battery.score_arm (every
    arm scored on the SAME answerable subset by the same code, with the
    SAME denominator — as-of abstentions emit ABSTAIN, never dropped)."""
    maps = {name: {} for name in ASOF_FLOORS + ORDER_FLOORS}
    for i in sorted(ans_ids):
        q = queries[i]
        if q["cell"] in ("CAL", "ZOMB"):
            for name, (key, conf) in family.asof_answers(q).items():
                maps[name][i] = (ABSTAIN if key is None else key, conf)
        else:
            for name, p in family.order_answers(q).items():
                maps[name][i] = (p, max(p, 1 - p))
    return {k: v for k, v in maps.items() if v}
