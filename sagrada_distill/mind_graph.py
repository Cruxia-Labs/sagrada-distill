"""The graph mind — the default `distill` recipe.

Same claim grain as the memory mind, one difference: during TRAINING a
per-(page,field) relation-typed graph over the candidate keys shapes the
key representations via message passing — structure-shaped supervision
produces temporal texture in the weights. Edges, all derived from TRAIN
questions only:

  succession  train as-of answers sorted by t; consecutive DISTINCT
              answer keys -> directed a->b
  order       each train ORDER pair -> directed first->second
  bait        dead-bait train questions -> bait->answer (suppression)

Message passing: ROUNDS rounds of a small relation-typed GNN — per
(relation, direction) linear + mean aggregation over incoming edges +
residual + LayerNorm (weight-tied across rounds), d = D_EMB — starting
from learned base key embeddings -> STRUCTURED key embeddings. Heads
reuse the memory mind's MLP head shapes over [pf, structured_key,
time_feats] / [pf, emb_a, emb_b]. The graph exists ONLY inside the
forward pass over trained parameters; eval is closed-book on exactly
the floors' question surface (eval_student is imported, not redefined).

Iso-information: nodes are the train-seen candidate keys (Vocab), edges
come from the same train questions every arm reads — no extra supervision
enters. Replayable: seeded init/shuffle, sorted edge sets, no hash().
"""
from __future__ import annotations

import random
from collections import defaultdict

import torch
import torch.nn as nn

from .mind_memory import (
    BATCH, D_EMB, DEV, EPOCHS, LR, MemoryStudent, Vocab, eval_student,
    student_cfg as base_student_cfg, time_feats)

__all__ = ["GraphStudent", "build_edges", "train_graph_student",
           "train_student", "eval_student", "student_cfg", "time_feats",
           "Vocab", "DEV"]

ROUNDS = 3
RELATIONS = ("succession", "order", "bait")
DIRECTIONS = ("fwd", "rev")                       # rev = inverse edges
PARAM_CAP = 600_000


# ------------------------------------------------------------------ edges

def build_edges(vocab, train_queries):
    """pf_id -> {relation: sorted [(src_local, dst_local)]}, TRAIN only.
    Sets deduplicate repeated edges; sorted() before tensorization keeps
    every downstream float sum order-stable (no unsorted-set iteration)."""
    raw = defaultdict(lambda: {r: set() for r in RELATIONS})
    asof_by_pf = defaultdict(list)
    for q in train_queries:
        pf_id = vocab.pf_id(q)
        if pf_id is None:
            continue
        if q["cell"] == "ORDER":
            a = vocab.key_id(pf_id, q["key_a"])
            b = vocab.key_id(pf_id, q["key_b"])
            if a is None or b is None or a == b:
                continue
            first, second = (a, b) if q["answer_a_first"] else (b, a)
            raw[pf_id]["order"].add((first, second))
        else:
            ans = vocab.key_id(pf_id, q["answer_key"])
            if ans is None:
                continue
            asof_by_pf[pf_id].append((q["t"], ans))
            if q.get("kind") == "dead_bait":
                bait = vocab.key_id(pf_id, q.get("bait_key"))
                if bait is not None and bait != ans:
                    raw[pf_id]["bait"].add((bait, ans))
    for pf_id, items in asof_by_pf.items():
        items.sort()                               # (t, local_id): total order
        for (_, a), (_, b) in zip(items, items[1:]):
            if a != b:
                raw[pf_id]["succession"].add((a, b))
    return {pf: {r: sorted(es) for r, es in rels.items()}
            for pf, rels in sorted(raw.items())}


class GraphStudent(MemoryStudent):
    """Memory-mind embeddings + heads; key embeddings are structured by
    ROUNDS of relation-typed message passing before either head reads
    them. Overrides asof_scores/order_logit so eval_student (and the
    battery scorer) work unchanged."""

    def __init__(self, vocab, seed, edges):
        super().__init__(vocab, seed)              # seeds torch RNG too
        self.n_keys = {pf: max(len(kd), 1) for pf, kd in vocab.keys.items()}
        self.rel = nn.ModuleDict({
            f"{r}_{d}": nn.Linear(D_EMB, D_EMB)
            for r in RELATIONS for d in DIRECTIONS})
        self.ln = nn.LayerNorm(D_EMB)              # tied across rounds
        # per-pf tensorized message plan: (src, dst, in_degree>=1)
        self._plan = {}
        for pf_id, rels in edges.items():
            n = self.n_keys[pf_id]
            plan = {}
            for r in RELATIONS:
                pairs = rels[r]
                for d in DIRECTIONS:
                    es = pairs if d == "fwd" else [(b, a) for a, b in pairs]
                    if not es:
                        continue
                    src = torch.tensor([e[0] for e in es], device=DEV)
                    dst = torch.tensor([e[1] for e in es], device=DEV)
                    deg = torch.zeros(n, device=DEV).index_add_(
                        0, dst, torch.ones(len(es), device=DEV)).clamp(min=1)
                    plan[f"{r}_{d}"] = (src, dst, deg)
            self._plan[pf_id] = plan

    def structured(self, pf_id):
        """(n_keys, D_EMB) structured embeddings for one (page,field)."""
        n = self.n_keys[pf_id]
        off = self.key_offset[pf_id]
        h = self.key_emb(torch.arange(off, off + n, device=DEV))
        plan = self._plan.get(pf_id, {})
        for _ in range(ROUNDS):
            m = torch.zeros_like(h)
            for r in RELATIONS:                    # fixed relation order
                for d in DIRECTIONS:
                    p = plan.get(f"{r}_{d}")
                    if p is None:
                        continue
                    src, dst, deg = p
                    agg = torch.zeros_like(h).index_add_(
                        0, dst, self.rel[f"{r}_{d}"](h[src]))
                    m = m + agg / deg.unsqueeze(1)
            h = self.ln(h + m)
        return h

    def asof_scores(self, pf_id, tf, cand_ids):
        ks = self.structured(pf_id)[torch.tensor(cand_ids, device=DEV)]
        pf = self.pf_emb(torch.tensor([pf_id], device=DEV))
        tfe = torch.tensor([tf], dtype=torch.float32, device=DEV)
        x = torch.cat([pf.expand(len(cand_ids), -1), ks,
                       tfe.expand(len(cand_ids), -1)], dim=1)
        return self.asof(x).squeeze(-1)

    def order_logit(self, pf_id, a_id, b_id):
        h = self.structured(pf_id)
        pf = self.pf_emb(torch.tensor([pf_id], device=DEV))
        return self.order(torch.cat(
            [pf, h[a_id:a_id + 1], h[b_id:b_id + 1]], dim=1)).squeeze()


# --------------------------------------------------------------- training

def train_graph_student(queries, seed, epochs=EPOCHS, lr=LR, log=print):
    """Same train-question losses and per-(page,field) batching as
    mind_memory.train_student; the only delta is that key embeddings pass
    through the graph before the heads."""
    train = [q for q in queries if q["split"] == "train"]
    vocab = Vocab(train)
    edges = build_edges(vocab, train)
    model = GraphStudent(vocab, seed, edges).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = random.Random(seed)

    asof_by_pf, order_by_pf = {}, {}
    n_asof = n_order = 0
    for q in train:
        pf_id = vocab.pf_id(q)
        if pf_id is None:
            continue
        if q["cell"] == "ORDER":
            a = vocab.key_id(pf_id, q["key_a"])
            b = vocab.key_id(pf_id, q["key_b"])
            if a is not None and b is not None:
                order_by_pf.setdefault(pf_id, []).append(
                    (a, b, float(q["answer_a_first"])))
                n_order += 1
        else:
            ans = vocab.key_id(pf_id, q["answer_key"])
            if ans is None or len(vocab.keys[pf_id]) < 2:
                continue
            lo, hi = q["span"]
            asof_by_pf.setdefault(pf_id, []).append(
                (time_feats(q["t"], lo, hi), ans))
            n_asof += 1

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    for ep in range(epochs):
        tot = n = 0.0
        for pf_id, items in sorted(asof_by_pf.items()):
            rng.shuffle(items)
            n_cand = len(vocab.keys[pf_id])
            for k in range(0, len(items), BATCH):
                chunk = items[k:k + BATCH]
                B = len(chunk)
                tf = torch.tensor([c[0] for c in chunk],
                                  dtype=torch.float32, device=DEV)
                ans = torch.tensor([c[1] for c in chunk], device=DEV)
                pf = model.pf_emb(torch.tensor([pf_id], device=DEV))
                ks = model.structured(pf_id)       # graph forward, w/ grad
                x = torch.cat([
                    pf.expand(B * n_cand, -1),
                    ks.unsqueeze(0).expand(B, -1, -1).reshape(B * n_cand, -1),
                    tf.unsqueeze(1).expand(-1, n_cand, -1).reshape(
                        B * n_cand, -1)], dim=1)
                scores = model.asof(x).view(B, n_cand)
                loss = ce(scores, ans)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * B
                n += B
        for pf_id, items in sorted(order_by_pf.items()):
            rng.shuffle(items)
            for k in range(0, len(items), BATCH):
                chunk = items[k:k + BATCH]
                B = len(chunk)
                pf = model.pf_emb(torch.tensor([pf_id], device=DEV))
                h = model.structured(pf_id)
                a = h[torch.tensor([c[0] for c in chunk], device=DEV)]
                b = h[torch.tensor([c[1] for c in chunk], device=DEV)]
                y = torch.tensor([c[2] for c in chunk],
                                 dtype=torch.float32, device=DEV)
                logits = model.order(torch.cat(
                    [pf.expand(B, -1), a, b], dim=1)).squeeze(-1)
                loss = bce(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * B
                n += B
        if ep % 5 == 0 or ep == epochs - 1:
            log(f"  ep{ep}: loss {tot / max(n, 1):.4f} "
                f"({n_asof} asof, {n_order} order)")
    return model, vocab, edges


def graph_student_cfg(seed, epochs, lr, model, edges):
    """The FULL architecture-defining config in every output."""
    cfg = base_student_cfg(seed, epochs)
    cfg["lr"] = lr                                 # may override base LR
    cfg["arch"] = "graph_student"
    cfg["n_params"] = sum(p.numel() for p in model.parameters())
    cfg["graph_cfg"] = {
        "rounds": ROUNDS, "relations": list(RELATIONS),
        "inverse_messages": True, "tied_rounds": True, "d": D_EMB,
        "aggregation": "mean", "norm": "residual+layernorm",
        "edge_counts": {r: sum(len(rels[r]) for rels in edges.values())
                        for r in RELATIONS}}
    return cfg


# -------------------- drop-in battery arm interface (module API parity) --
# The battery drives a mind module through: train_student(queries, seed,
# epochs, log) -> (model, vocab); eval_student(model, vocab, queries) ->
# (metrics, recs); student_cfg(seed, epochs) -> cfg; module.DEV.
# eval_student and DEV are already imported above; these two shims complete
# the surface so this module is a drop-in arm scored through the IDENTICAL
# battery path (score_arm / shared answerable ids) as the memory mind.
_TRAINED: dict = {}   # seed -> (model, edges), read by student_cfg post-train


def train_student(queries, seed, epochs=EPOCHS, log=print):
    model, vocab, edges = train_graph_student(
        queries, seed, epochs=epochs, lr=LR, log=log)
    _TRAINED[seed] = (model, edges)
    return model, vocab


def student_cfg(seed, epochs):
    """Static architecture descriptor — stable at any (untrained) seed, so
    the run fingerprint is well-defined at seed 0 and arch='graph_student'
    forks the fingerprint / checkpoint namespace off the memory arm.
    Enriched with measured n_params + edge_counts once the seed has trained."""
    model, edges = _TRAINED.get(seed, (None, None))
    if model is not None:
        return graph_student_cfg(seed, epochs, LR, model, edges)
    cfg = base_student_cfg(seed, epochs)
    cfg["lr"] = LR
    cfg["arch"] = "graph_student"
    cfg["graph_cfg"] = {
        "rounds": ROUNDS, "relations": list(RELATIONS),
        "inverse_messages": True, "tied_rounds": True, "d": D_EMB,
        "aggregation": "mean", "norm": "residual+layernorm"}
    return cfg
