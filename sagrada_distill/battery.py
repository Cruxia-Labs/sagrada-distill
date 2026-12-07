"""The grading battery — every arm scored by the same code on identical
questions.

Laws enforced here:

  ISO-SCORING   a question is ANSWERABLE iff its answer key is in the
                (page,field)'s TRAIN vocabulary and the field has >=2
                candidates. Every arm (mind AND floors) is scored on
                exactly the answerable subset; unanswerable counts are
                reported once per cell.
  PAGE BOOT     questions within a page are correlated; deltas (mind -
                best floor per cell) are bootstrapped by resampling PAGES
                with replacement (B=2000, seed 7), 95% one-sided lower
                bound reported.
  MIN-N         any metric with n < 30 is REPORT-ONLY, never gate-bearing.

Checkpoints: per-(query_seed, mind_seed) metrics JSON, atomic tmp->rename;
the runner resumes past finished seeds (config-fingerprinted), so a
crashed grade never retrains what it already finished.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

OUT = Path("results") / "grade"

CFG = {
    "epochs": 30,
    "boot_B": 2000,
    "min_n": 30,
}


def fingerprint(cfg, extra=""):
    return hashlib.sha256(
        (json.dumps(cfg, sort_keys=True) + extra).encode()).hexdigest()[:12]


# ------------------------------------------------------------- answerable

def answerable_set(queries):
    """The shared answerable subset, from TRAIN vocab only. None (gap
    segment) is never a candidate: the mind's vocab drops it, so it must
    neither answer a gap eval question nor pad the >=2 count —
    train_keys here IS the mind's vocab rule."""
    train_keys = defaultdict(set)
    for q in queries:
        if q["split"] != "train":
            continue
        pf = (q["title"], q["field"])
        if q["cell"] == "ORDER":
            ks = (q["key_a"], q["key_b"])
        else:
            ks = (q["answer_key"], q.get("bait_key"))
        train_keys[pf].update(k for k in ks if k is not None)
    ids = set()
    for i, q in enumerate(queries):
        if q["split"] != "eval":
            continue
        pf = (q["title"], q["field"])
        ks = train_keys[pf]
        if len(ks) < 2:
            continue
        if q["cell"] == "ORDER":
            if q["key_a"] in ks and q["key_b"] in ks:
                ids.add(i)
        elif q["answer_key"] in ks:
            ids.add(i)
    return ids


# ---------------------------------------------------------------- scoring

def score_arm(queries, ans_ids, answers):
    """answers: qidx -> (picked_key_or_pfirst, confidence). -> per-cell
    metrics dict; every arm goes through THIS function. Each cell row
    declares its unanswerable count (n_total - n_answerable) — the
    counted-and-excluded half of iso-scoring."""
    n_total, n_answerable = defaultdict(int), defaultdict(int)
    for i, q in enumerate(queries):
        if q["split"] != "eval":
            continue
        n_total[q["cell"]] += 1
        if i in ans_ids:
            n_answerable[q["cell"]] += 1

    per_cell = defaultdict(list)
    for i in sorted(ans_ids):
        q = queries[i]
        a = answers.get(i)
        if a is None:
            continue
        pick, conf = a
        if q["cell"] == "ORDER":
            ok = (pick >= 0.5) == q["answer_a_first"]
            conf = max(pick, 1 - pick)
        else:
            ok = pick == q["answer_key"]
        rec = {"q": i, "ok": bool(ok), "conf": float(conf),
               "title": q["title"], "cell": q["cell"],
               "kind": q.get("kind"), "vol": q.get("volatility"),
               "pick": pick if q["cell"] != "ORDER" else None,
               "bait": q.get("bait_key")}
        per_cell[q["cell"]].append(rec)

    out = {}
    for cell in sorted(n_total):
        rs = per_cell.get(cell, [])
        m = {"n": len(rs),
             "n_answerable": n_answerable[cell],
             "n_total": n_total[cell],
             "unanswerable": n_total[cell] - n_answerable[cell]}
        if not rs:
            out[cell] = m
            continue
        m["acc"] = round(sum(r["ok"] for r in rs) / len(rs), 4)
        m["brier"] = round(sum((r["conf"] - r["ok"]) ** 2
                               for r in rs) / len(rs), 4)
        if cell == "ZOMB":
            baits = [r for r in rs if r["kind"] == "dead_bait"]
            rest = [r for r in rs if r["kind"] == "restored"]
            m["bait_emission"] = (round(sum(r["pick"] == r["bait"]
                                            for r in baits) / len(baits), 4)
                                  if baits else None)
            m["restored_recall"] = (round(sum(r["ok"] for r in rest)
                                          / len(rest), 4) if rest else None)
            m["n_bait"], m["n_restored"] = len(baits), len(rest)
        if cell == "CAL":
            # calibration-vs-volatility: correlation between confidence
            # and (1 - normalized local volatility)
            vols = [r["vol"] for r in rs if r["vol"] is not None]
            if vols:
                mx = max(vols) or 1.0
                pairs = [(r["conf"], 1 - (r["vol"] / mx))
                         for r in rs if r["vol"] is not None]
                m["conf_vol_corr"] = round(_pearson(pairs), 4)
        out[cell] = m
    return out, per_cell


def _pearson(pairs):
    n = len(pairs)
    if n < 3:
        return 0.0
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    vx = sum((x - mx) ** 2 for x, _ in pairs) ** 0.5
    vy = sum((y - my) ** 2 for _, y in pairs) ** 0.5
    return cov / (vx * vy) if vx > 0 and vy > 0 else 0.0


# ----------------------------------------------------------------- decide

TH = {
    "CAL": {"acc_delta": 0.03, "brier_delta": -0.02},
    "ORDER": {"acc_delta": 0.03},
    "ZOMB": {"bait_max_ratio": 1.0, "restored_min_ratio": 1.0},
}


def decide(student_m, floors_m, boot):
    """The frozen label grammar. CAL/ORDER PASS require the paired
    page-bootstrap lower bound on (mind − best-floor) to clear +acc_delta.
    ZOMB is DECOUPLED: the well-powered bait-suppression metric (n_bait,
    usually hundreds) gates INDEPENDENTLY of the sparse restoration metric
    (n_restored, usually < min_n → REPORT-ONLY) so a real suppression
    result is a reachable label instead of being hidden behind
    restoration's n."""
    labels = {}
    cal_lb = boot.get(("CAL", "acc"), {}).get("lb")
    labels["CAL"] = ("PASS" if cal_lb is not None
                     and cal_lb >= TH["CAL"]["acc_delta"] else "FAIL")
    ord_lb = boot.get(("ORDER", "acc"), {}).get("lb")
    labels["ORDER"] = ("PASS" if ord_lb is not None
                       and ord_lb >= TH["ORDER"]["acc_delta"] else "FAIL")

    s = student_m.get("ZOMB", {})
    # ZOMB-BAIT (lower is better; well-powered on n_bait).
    best_bait = min((f["ZOMB"]["bait_emission"] for f in floors_m.values()
                     if f.get("ZOMB", {}).get("bait_emission") is not None),
                    default=None)
    if (s.get("bait_emission") is None or best_bait is None
            or s.get("n_bait", 0) < CFG["min_n"]):
        labels["ZOMB-BAIT"] = "REPORT-ONLY"
    else:
        labels["ZOMB-BAIT"] = (
            "PASS" if s["bait_emission"]
            <= best_bait * TH["ZOMB"]["bait_max_ratio"] else "FAIL")
    # ZOMB-RESTORE (higher is better; sparse → usually REPORT-ONLY).
    best_rest = max((f["ZOMB"]["restored_recall"] for f in floors_m.values()
                     if f.get("ZOMB", {}).get("restored_recall") is not None),
                    default=None)
    if (s.get("restored_recall") is None or best_rest is None
            or s.get("n_restored", 0) < CFG["min_n"]):
        labels["ZOMB-RESTORE"] = "REPORT-ONLY"
    else:
        labels["ZOMB-RESTORE"] = (
            "PASS" if s["restored_recall"]
            >= best_rest * TH["ZOMB"]["restored_min_ratio"] else "FAIL")

    order = ("CAL", "ORDER", "ZOMB-BAIT", "ZOMB-RESTORE")
    return "+".join(f"{c}-{labels[c]}" for c in order)


def boot_pages(queries, ans_ids, student_ans, floor_ans_by_name, B, seed=7):
    """Page-resampled deltas of mind vs BEST floor per replicate."""
    rng = random.Random(seed)
    pages = sorted({queries[i]["title"] for i in ans_ids})
    recs = defaultdict(lambda: defaultdict(list))
    for i in sorted(ans_ids):
        q = queries[i]
        arms = {"__student__": student_ans, **floor_ans_by_name}
        row = {}
        for name, ans in arms.items():
            a = ans.get(i)
            if a is None:
                continue
            if q["cell"] == "ORDER":
                row[name] = float((a[0] >= 0.5) == q["answer_a_first"])
            else:
                row[name] = float(a[0] == q["answer_key"])
        if "__student__" in row:
            recs[q["title"]][q["cell"]].append(row)
    out = {}
    for cell in ("CAL", "ORDER", "ZOMB"):
        deltas = []
        for _ in range(B):
            sample = [pages[rng.randrange(len(pages))]
                      for _ in range(len(pages))]
            rows = [r for p in sample for r in recs[p].get(cell, ())]
            if not rows:
                continue
            s_mean = sum(r["__student__"] for r in rows) / len(rows)
            floor_names = {n for r in rows for n in r if n != "__student__"}
            best = max((sum(r.get(n, 0.5) for r in rows) / len(rows)
                        for n in floor_names), default=0.5)
            deltas.append(s_mean - best)
        if deltas:
            deltas.sort()
            out[(cell, "acc")] = {
                "lb": round(deltas[int(0.05 * len(deltas))], 4),
                "median": round(deltas[len(deltas) // 2], 4)}
    return out


# ------------------------------------------------------------------ runner
# Sequence: verify corpus manifest -> generate questions (query seed
# threaded) -> PERSIST questions + sha256 into RUN_MANIFEST.json BEFORE any
# arm executes -> answerable mask -> fit floors -> per-seed mind (atomic
# tmp->rename checkpoint IMMEDIATELY after each seed; restart skips seeds
# with a valid fingerprinted checkpoint) -> aggregate mean/std across seeds
# -> best floor per metric -> boot deltas -> decide() -> GRADE_RESULT.json.

_AGG_METRICS = ("acc", "brier", "bait_emission", "restored_recall",
                "conf_vol_corr")
_HI_METRICS = ("acc", "restored_recall", "conf_vol_corr")   # higher = better


def _print_flush(*args):
    print(*args, flush=True)


def _atomic_write(path, text):
    """tmp -> rename in the same directory (crash-only discipline)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def student_answer_map(queries, recs):
    """eval_student per-question records -> {qidx: (pick, conf)} so the
    mind is scored by score_arm through the IDENTICAL path as every floor.
    The ORDER probability is reconstructed exactly: predicted-A-first ==
    (correct == answer_a_first), and p = conf if predicted-A-first else
    1 - conf (conf = max(p, 1-p) is lossless up to which side of 0.5 the
    pick fell)."""
    eval_idx = [i for i, q in enumerate(queries) if q["split"] == "eval"]
    if len(eval_idx) != len(recs):
        raise RuntimeError(
            f"mind records desync: {len(recs)} records vs "
            f"{len(eval_idx)} eval questions")
    amap = {}
    for i, rec in zip(eval_idx, recs):
        if not rec.get("answerable"):
            continue
        q = queries[i]
        if q["cell"] == "ORDER":
            pred_a_first = bool(rec["correct"]) == bool(q["answer_a_first"])
            p = rec["conf"] if pred_a_first else 1.0 - rec["conf"]
            amap[i] = (float(p), float(max(p, 1 - p)))
        else:
            amap[i] = (rec["picked_key"], float(rec["conf"]))
    return amap


def load_checkpoint(path, fp):
    """Valid iff parseable, fingerprint matches the current run cfg,
    all result fields are present, and the weights file beside it still
    exists. Anything else -> None (the seed re-runs)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        ck = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if ck.get("fingerprint") != fp:
        return None
    if any(k not in ck for k in
           ("metrics", "boot", "label", "answers", "student_cfg")):
        return None
    w = ck.get("weights")
    if w and not (path.parent / w).exists():
        return None
    return ck


def _gen_queries(pages, query_seed):
    from .queries import gen_page
    queries = []
    for title in sorted(pages):          # sorted: replay-stable indices
        queries += gen_page(title, pages[title], query_seed)
    return queries


def _mean_std(xs):
    m = sum(xs) / len(xs)
    return (round(m, 4),
            round((sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5, 4))


def _aggregate_student(per_seed):
    cells = sorted({c for v in per_seed.values() for c in v["metrics"]})
    out = {}
    for cell in cells:
        row = {"n_seeds": len(per_seed)}
        for met in _AGG_METRICS:
            xs = [v["metrics"][cell][met] for v in per_seed.values()
                  if v["metrics"].get(cell, {}).get(met) is not None]
            if xs:
                row[met + "_mean"], row[met + "_std"] = _mean_std(xs)
        out[cell] = row
    return out


def _best_floors(floors_m):
    """Per cell, the best floor per metric (replay-stable tie-break by
    floor name via sorted (value, name) tuples)."""
    out = {}
    cells = sorted({c for m in floors_m.values() for c in m})
    for cell in cells:
        row = {}
        for met in _AGG_METRICS:
            vals = sorted((m[cell][met], name)
                          for name, m in sorted(floors_m.items())
                          if m.get(cell, {}).get(met) is not None)
            if not vals:
                continue
            v, name = vals[-1] if met in _HI_METRICS else vals[0]
            row[met] = {"floor": name, "value": v}
        if row:
            out[cell] = row
    return out


def _consensus(labels):
    uniq = sorted(set(labels))
    return uniq[0] if len(uniq) == 1 else "MIXED(" + "|".join(uniq) + ")"


def run_battery(corpus, query_seed, seeds, epochs, mode="dev",
                out_dir=None, boot_b=None, log=_print_flush, arm="memory"):
    if mode != "dev":
        raise ValueError(f"unknown mode: {mode!r} (this kit runs 'dev')")
    corpus = Path(corpus)
    out_dir = Path(out_dir) if out_dir is not None else OUT
    boot_b = boot_b if boot_b is not None else CFG["boot_B"]

    # the kit loader honors each corpus file's recorded comparison key
    from .verbs import _load_pages
    corpus_man = corpus / "CORPUS_MANIFEST.json"
    has_man = corpus_man.exists()
    pages = _load_pages(corpus, check_manifest=has_man)

    try:
        import torch
    except ImportError:
        raise SystemExit(
            "error: grade trains the mind, which needs torch —\n"
            '  pip install "sagrada-distill[mind]"')

    # Arm selection. Both arms are scored below through the IDENTICAL
    # score_arm / shared ans_ids path; the graph module is a drop-in
    # student_mod (train_student/eval_student/student_cfg/DEV).
    from . import mind_memory as base_student
    if arm == "memory":
        student_mod = base_student
    elif arm == "graph":
        from . import mind_graph as student_mod
    else:
        raise ValueError(f"unknown arm: {arm!r} (memory|graph)")

    det = {"device": student_mod.DEV, "torch": torch.__version__,
           "threads": torch.get_num_threads()}

    queries = _gen_queries(pages, query_seed)
    qfile = out_dir / f"queries_{mode}_s{query_seed}.jsonl"
    _atomic_write(qfile, "".join(json.dumps(q, sort_keys=True) + "\n"
                                 for q in queries))
    qsha = _sha256_file(qfile)

    run_cfg = {"mode": mode, "corpus": str(corpus),
               "query_seed": query_seed, "epochs": epochs,
               "boot_B": boot_b, "boot_seed": 7,
               # bump when SCORING logic changes (floors/decide/label
               # grammar) so stale checkpoints auto-invalidate — the
               # run_cfg fingerprint alone can't see score_arm edits.
               "harness_rev": "k1",
               "queries_sha256": qsha,
               "student": {k: v for k, v in
                           student_mod.student_cfg(0, epochs).items()
                           if k != "seed"}}
    fp = fingerprint(run_cfg)

    # the question artifact + its hash land in RUN_MANIFEST.json BEFORE
    # any arm executes; audits replay the persisted file
    from datetime import datetime, timezone
    man_file = out_dir / "RUN_MANIFEST.json"
    entry = {
        "arm": arm,
        "cfg": run_cfg,
        "queries_file": qfile.name,
        "queries_sha256": qsha,
        "n_queries": len(queries),
        "student_seeds": sorted(seeds),
        "corpus_manifest_sha256": (_sha256_file(corpus_man)
                                   if has_man else None),
        "determinism": det,
        "written_utc": datetime.now(timezone.utc).isoformat(
            timespec="seconds")}
    # merge-on-write: re-read immediately before the atomic write and
    # union 'runs', so a concurrently-running arm's entry is never
    # clobbered by this read-modify-write.
    manifest = (json.loads(man_file.read_text()) if man_file.exists()
                else {"runs": {}})
    manifest.setdefault("runs", {})[fp] = entry
    _atomic_write(man_file, json.dumps(manifest, indent=1, sort_keys=True))
    log(f"[{fp}] {len(queries)} questions -> {qfile.name} "
        f"sha256 {qsha[:16]}... (RUN_MANIFEST written pre-arm)")

    ans_ids = answerable_set(queries)
    from .floors import FloorFamily, floor_answer_maps
    family = FloorFamily([q for q in queries if q["split"] == "train"])
    floor_maps = floor_answer_maps(family, queries, ans_ids)
    floors_m = {}
    for name in sorted(floor_maps):
        floors_m[name], _ = score_arm(queries, ans_ids, floor_maps[name])
    log(f"[{fp}] answerable eval {len(ans_ids)}; "
        f"{len(floors_m)} floors fitted")

    ckpt_dir = out_dir / "ckpt"
    per_seed = {}
    for seed in seeds:
        cpath = ckpt_dir / f"run_{fp}_seed{seed}.json"
        ck = load_checkpoint(cpath, fp)
        if ck is not None:
            log(f"[{fp}] seed {seed}: RESUMED from {cpath.name} "
                "(valid checkpoint, training skipped)")
        else:
            log(f"[{fp}] seed {seed}: training "
                f"({epochs} epochs, {student_mod.DEV})")
            torch.manual_seed(seed)
            model, vocab = student_mod.train_student(
                queries, seed, epochs=epochs, log=log)
            _, recs = student_mod.eval_student(model, vocab, queries)
            amap = student_answer_map(queries, recs)
            metrics, _ = score_arm(queries, ans_ids, amap)
            boot = boot_pages(queries, ans_ids, amap, floor_maps, boot_b)
            label = decide(metrics, floors_m, boot)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            wpath = ckpt_dir / f"run_{fp}_seed{seed}.pt"
            wtmp = wpath.with_name(wpath.name + ".tmp")
            torch.save(model.state_dict(), wtmp)
            wtmp.replace(wpath)
            ck = {"fingerprint": fp, "seed": seed, "mode": mode,
                  "student_cfg": student_mod.student_cfg(seed, epochs),
                  "determinism": det,
                  "metrics": metrics,
                  "boot": {f"{c}/{m}": v for (c, m), v in boot.items()},
                  "label": label,
                  "weights": wpath.name,
                  "answers": {str(i): list(a)
                              for i, a in sorted(amap.items())}}
            _atomic_write(cpath, json.dumps(ck, sort_keys=True))
            log(f"[{fp}] seed {seed}: checkpoint -> {cpath.name}")
        per_seed[seed] = {"metrics": ck["metrics"], "boot": ck["boot"],
                          "label": ck["label"], "checkpoint": cpath.name,
                          "determinism": ck["determinism"]}
        log(f"[{fp}] seed {seed}: {ck['label']}")

    result = {
        "mode": mode, "arm": arm, "fingerprint": fp, "cfg": run_cfg,
        "n_queries": len(queries), "n_answerable": len(ans_ids),
        "floors": floors_m,
        "best_floor": _best_floors(floors_m),
        "student_agg": _aggregate_student(per_seed),
        "per_seed": {str(s): per_seed[s] for s in sorted(per_seed)},
        "label": _consensus([per_seed[s]["label"]
                             for s in sorted(per_seed)])}
    rpath = out_dir / f"GRADE_RESULT_{arm}.json"
    _atomic_write(rpath, json.dumps(result, indent=1, sort_keys=True))
    log(f"[{fp}] label {result['label']} -> {rpath}")
    return result
