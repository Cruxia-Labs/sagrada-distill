"""The memory mind — a small closed-book model of one record's history.

A learned memory, nothing else: (page,field) embeddings + per-field LOCAL
candidate-key embeddings + time features -> MLP heads. Trained on
TRAIN-band questions; at eval it receives exactly the floors' question
surface (pf id, t | value pair) and must answer from weights. Heads:

  asof   score(pf, t, candidate) over the field's train-seen keys ->
         softmax; answer = argmax, confidence = max prob (CAL + ZOMB)
  order  P(a held first | pf, cand_a, cand_b) (ORDER)

Iso-information: candidate sets are the keys seen in that (page,field)'s
TRAIN questions — identical to what the floor family can emit. Eval
questions whose answer key never appears in training are unanswerable for
every arm: counted, excluded, reported (the `answerable` flag).

Replayable: seeded init + shuffling; CPU by default (DISTILL_DEVICE=mps|cuda
opts out), so a distill on one machine reloads exactly on another. Training
itself lives OUTSIDE the record's byte-stability contract — receipts attest
inputs + configuration, never weights (docs/HONESTY.md).

torch is behind the [mind] extra: pip install "sagrada-distill[mind]".
"""
from __future__ import annotations

import math
import os
import random

import torch
import torch.nn as nn

DEV = os.environ.get("DISTILL_DEVICE", "cpu")
D_EMB = 48
D_HID = 96
EPOCHS = 30
LR = 2e-3
BATCH = 256
YEAR_S = 365.25 * 24 * 3600

# Max Fourier frequency is a generalization dial — high k can memorize
# train bands without interpolating; lower k forces smoother time
# representations. Recorded in student_cfg so every run is replayable.
FOURIER_K = tuple(k for k in (1, 2, 4, 8, 16, 32)
                  if k <= int(os.environ.get("DISTILL_FMAX", "32")))
DROPOUT = float(os.environ.get("DISTILL_DROPOUT", "0.0"))


def student_cfg(seed, epochs):
    """The FULL architecture-defining config, recorded in every output —
    env-var dials would otherwise be invisible to replay."""
    return {"seed": seed, "epochs": epochs, "fourier_k": list(FOURIER_K),
            "dropout": DROPOUT, "d_emb": D_EMB, "d_hid": D_HID, "lr": LR,
            "batch": BATCH, "device": DEV,
            "torch": torch.__version__}


def time_feats(t, lo, hi):
    """Multi-frequency Fourier features over span-relative position (the
    as-of head must resolve segment boundaries at many scales) + yearly
    phase + era."""
    rel = (t - lo) / max(hi - lo, 1.0)
    out = [rel, (t - 1.1e9) / 1e9]
    for k in FOURIER_K:
        out.append(math.sin(2 * math.pi * k * rel))
        out.append(math.cos(2 * math.pi * k * rel))
    yr = t / YEAR_S
    out.append(math.sin(2 * math.pi * yr))
    out.append(math.cos(2 * math.pi * yr))
    return out


N_TFEAT = 2 + 2 * len(FOURIER_K) + 2


class Vocab:
    """Index spaces: (page,field) ids and per-pf LOCAL key ids built from
    TRAIN questions only (the closed-book candidate law)."""

    def __init__(self, train_queries):
        self.pf = {}
        self.keys = {}          # pf_id -> {key: local_id}
        for q in train_queries:
            pf = (q["title"], q["field"])
            if pf not in self.pf:
                self.pf[pf] = len(self.pf)
                self.keys[self.pf[pf]] = {}
            kd = self.keys[self.pf[pf]]
            for k in self._qkeys(q):
                if k is not None and k not in kd:
                    kd[k] = len(kd)
        self.max_keys = max((len(v) for v in self.keys.values()), default=1)

    @staticmethod
    def _qkeys(q):
        if q["cell"] == "ORDER":
            return (q["key_a"], q["key_b"])
        ks = [q["answer_key"]]
        if q.get("bait_key"):
            ks.append(q["bait_key"])
        return ks

    def pf_id(self, q):
        return self.pf.get((q["title"], q["field"]))

    def key_id(self, pf_id, key):
        return self.keys.get(pf_id, {}).get(key)


class MemoryStudent(nn.Module):
    def __init__(self, vocab, seed):
        super().__init__()
        torch.manual_seed(seed)
        n_pf = len(vocab.pf)
        # keys live in one flat table addressed by (pf_id, local_id)
        self.key_base = {pf: i for i, pf in
                         enumerate(sorted(vocab.keys))}
        offsets, total = {}, 0
        for pf in sorted(vocab.keys):
            offsets[pf] = total
            total += max(len(vocab.keys[pf]), 1)
        self.key_offset = offsets
        self.pf_emb = nn.Embedding(n_pf, D_EMB)
        self.key_emb = nn.Embedding(max(total, 1), D_EMB)
        self.asof = nn.Sequential(
            nn.Linear(2 * D_EMB + N_TFEAT, D_HID), nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_HID, D_HID), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(D_HID, 1))
        self.order = nn.Sequential(
            nn.Linear(3 * D_EMB, D_HID), nn.ReLU(),
            nn.Linear(D_HID, D_HID), nn.ReLU(), nn.Linear(D_HID, 1))

    def gk(self, pf_id, local_id):
        return self.key_offset[pf_id] + local_id

    def asof_scores(self, pf_id, tf, cand_ids):
        pf = self.pf_emb(torch.tensor([pf_id], device=DEV))
        ks = self.key_emb(torch.tensor(
            [self.gk(pf_id, c) for c in cand_ids], device=DEV))
        tfe = torch.tensor([tf], dtype=torch.float32, device=DEV)
        x = torch.cat([pf.expand(len(cand_ids), -1), ks,
                       tfe.expand(len(cand_ids), -1)], dim=1)
        return self.asof(x).squeeze(-1)

    def order_logit(self, pf_id, a_id, b_id):
        pf = self.pf_emb(torch.tensor([pf_id], device=DEV))
        a = self.key_emb(torch.tensor([self.gk(pf_id, a_id)], device=DEV))
        b = self.key_emb(torch.tensor([self.gk(pf_id, b_id)], device=DEV))
        return self.order(torch.cat([pf, a, b], dim=1)).squeeze()


def train_student(queries, seed, epochs=EPOCHS, log=print):
    train = [q for q in queries if q["split"] == "train"]
    vocab = Vocab(train)
    model = MemoryStudent(vocab, seed).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = random.Random(seed)

    asof_items, order_items = [], []
    for q in train:
        pf_id = vocab.pf_id(q)
        if pf_id is None:
            continue
        if q["cell"] == "ORDER":
            a = vocab.key_id(pf_id, q["key_a"])
            b = vocab.key_id(pf_id, q["key_b"])
            if a is not None and b is not None:
                order_items.append((pf_id, a, b,
                                    float(q["answer_a_first"])))
        else:
            ans = vocab.key_id(pf_id, q["answer_key"])
            if ans is None:
                continue
            lo, hi = q["span"]
            asof_items.append((pf_id, time_feats(q["t"], lo, hi), ans))

    bce = nn.BCEWithLogitsLoss()
    ce = nn.CrossEntropyLoss()

    # group by pf so every batch shares one candidate set (per-sample
    # updates are the slow path: ~60s/epoch; batched ~2-4s)
    asof_by_pf, order_by_pf = {}, {}
    for pf_id, tf, ans in asof_items:
        if len(vocab.keys[pf_id]) >= 2:
            asof_by_pf.setdefault(pf_id, []).append((tf, ans))
    for pf_id, a, b, y in order_items:
        order_by_pf.setdefault(pf_id, []).append((a, b, y))

    for ep in range(epochs):
        tot = n = 0.0
        for pf_id, items in sorted(asof_by_pf.items()):
            rng.shuffle(items)
            n_cand = len(vocab.keys[pf_id])
            cand_ids = torch.tensor(
                [model.gk(pf_id, c) for c in range(n_cand)], device=DEV)
            for k in range(0, len(items), BATCH):
                chunk = items[k:k + BATCH]
                B = len(chunk)
                tf = torch.tensor([c[0] for c in chunk],
                                  dtype=torch.float32, device=DEV)
                ans = torch.tensor([c[1] for c in chunk], device=DEV)
                pf = model.pf_emb(torch.tensor([pf_id], device=DEV))
                ks = model.key_emb(cand_ids)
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
                a = model.key_emb(torch.tensor(
                    [model.gk(pf_id, c[0]) for c in chunk], device=DEV))
                b = model.key_emb(torch.tensor(
                    [model.gk(pf_id, c[1]) for c in chunk], device=DEV))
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
                f"({len(asof_items)} asof, {len(order_items)} order)")
    return model, vocab


@torch.no_grad()
def eval_student(model, vocab, queries):
    """-> per-cell metrics + per-query records (for audits)."""
    model.eval()
    ev = [q for q in queries if q["split"] == "eval"]
    recs = []
    for q in ev:
        pf_id = vocab.pf_id(q)
        rec = {"cell": q["cell"], "kind": q.get("kind"),
               "title": q["title"], "field": q["field"],
               "answerable": False, "correct": None, "conf": None}
        if pf_id is not None and q["cell"] in ("CAL", "ZOMB"):
            ans_id = vocab.key_id(pf_id, q["answer_key"])
            kd = vocab.keys[pf_id]
            if ans_id is not None and len(kd) >= 2:
                rec["answerable"] = True
                lo, hi = q["span"]
                scores = model.asof_scores(
                    pf_id, time_feats(q["t"], lo, hi), list(range(len(kd))))
                probs = torch.softmax(scores, dim=0)
                pick = int(probs.argmax())
                rec["correct"] = pick == ans_id
                rec["conf"] = float(probs[pick])
                rec["volatility"] = q.get("volatility")
                inv = {v: k for k, v in kd.items()}
                rec["picked_key"] = inv[pick]
                if q["cell"] == "ZOMB":
                    rec["bait_hit"] = (q.get("bait_key") is not None
                                       and inv[pick] == q["bait_key"])
        elif pf_id is not None and q["cell"] == "ORDER":
            a = vocab.key_id(pf_id, q["key_a"])
            b = vocab.key_id(pf_id, q["key_b"])
            if a is not None and b is not None:
                rec["answerable"] = True
                p = float(torch.sigmoid(model.order_logit(pf_id, a, b)))
                rec["correct"] = (p >= 0.5) == q["answer_a_first"]
                rec["conf"] = max(p, 1 - p)
        recs.append(rec)

    def agg(cell):
        rs = [r for r in recs if r["cell"] == cell and r["answerable"]]
        alln = sum(1 for r in recs if r["cell"] == cell)
        if not rs:
            return {"n": 0, "n_total": alln}
        acc = sum(r["correct"] for r in rs) / len(rs)
        brier = sum((r["conf"] - r["correct"]) ** 2 for r in rs) / len(rs)
        out = {"acc": round(acc, 4), "brier": round(brier, 4),
               "n": len(rs), "n_total": alln,
               "unanswerable": alln - len(rs)}
        if cell == "ZOMB":
            baits = [r for r in rs if r["kind"] == "dead_bait"]
            rest = [r for r in rs if r["kind"] == "restored"]
            out["bait_emission"] = (round(sum(r["bait_hit"] for r in baits)
                                          / len(baits), 4) if baits else None)
            out["restored_recall"] = (round(sum(r["correct"] for r in rest)
                                            / len(rest), 4) if rest else None)
            out["n_bait"], out["n_restored"] = len(baits), len(rest)
        return out

    return {c: agg(c) for c in ("CAL", "ORDER", "ZOMB")}, recs
