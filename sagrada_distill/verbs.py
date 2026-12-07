"""The four verbs — transform / distill / ask / grade (the CLI's engine).

  transform  REPO   -> a `.crux` record     (exact, offline; git only)
  distill    CORPUS -> a trained + persisted mind checkpoint
  ask        TARGET "Q" -> the record's answer (default; no torch), the
             trained head's (--mind), or a graded witness (--witness
             MODEL, BYOK live-catch) — grammar in ask.py
  grade      CORPUS -> the full battery, then report/report.json +
             report/card.html (four rows: memory, timeline sense, zombie
             resistance, calibration; the frontier slot wired EMPTY) +
             a signed ER1 summary receipt chained from the transform
             receipt; `grade --verify` replays everything offline

`transform` turns a repo's dependency manifests / config / agent-rule
files into a `<name>.crux/` record (schema crux/v0 — see crux.py +
docs/CRUX_FORMAT.md): the claim-stream corpus under `events/` is the SAME
corpus every other verb consumes (with a CORPUS_MANIFEST.json), so `grade`
is a thin wrapper over the one battery — no re-scoring, no second code
path. Around it the record carries timelines.json, catches.json, a signed
ER1 transform receipt over the state_root, and the mind//report/ hooks.
`--legacy-corpus` keeps the flat corpus layout. Every other verb accepts
either shape (a record resolves to its events/ corpus).

`distill` / `ask` are the finer-grained split of what `grade` does
end-to-end: `distill` trains ONE mind (via the identical `train_student`
the battery drives) and persists the SAME `state_dict` the battery
checkpoints, beside a self-describing manifest; `ask` reloads that mind —
rebuilding the vocab and graph edges from the referenced corpus, then
loading the weights — and answers a single closed-book query from the
trained heads.

Usage (the `sagrada-distill` CLI in cli.py fronts these):
  sagrada-distill transform /path/to/repo --out results/myrepo.crux
  sagrada-distill distill  results/myrepo.crux
  sagrada-distill ask results/myrepo.crux "what was dep:requests on 2022-06-01"
  sagrada-distill grade results/myrepo.crux --seeds 1 --seeds 2
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# bump when the checkpoint format or the persisted training path changes, so a
# stale checkpoint fails loud on reload instead of silently mis-answering.
DISTILL_REV = "d1"


def _require_torch():
    """torch is behind the [mind] extra — lazy import with the install hint."""
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "error: this path trains or loads the mind, which needs torch —\n"
            '  pip install "sagrada-distill[mind]"')
    return torch


def _print(*a):
    print(*a, flush=True)


def _atomic_json(path: Path, obj) -> None:
    """tmp -> rename in the same dir (crash-only discipline, mirrors the
    battery's _atomic_write)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def _write_manifest(corpus_dir: Path) -> dict:
    """Bind the corpus with a CORPUS_MANIFEST.json (sha256 per file) — the
    exact shape `corpus.verify_manifest` checks, so every loader in the kit
    reads under one drift guard."""
    files = {}
    for p in sorted(corpus_dir.glob("*.jsonl")):
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    man = {"files": files}
    (corpus_dir / "CORPUS_MANIFEST.json").write_text(
        json.dumps(man, indent=2, sort_keys=True) + "\n")
    return man


def _student_module(arm: str):
    """The mind module (drop-in: train_student / eval_student / student_cfg /
    DEV), scored through the identical battery path — same selection as
    `battery.run_battery`."""
    from . import mind_memory as base
    if arm == "memory":
        return base
    if arm == "graph":
        from . import mind_graph as graph
        return graph
    raise ValueError(f"unknown arm: {arm!r} (memory|graph)")


def _set_device(device: str) -> None:
    """Default is CPU (exact distill -> reload fidelity on any machine);
    --device mps/cuda opts back in. eval_student/time_feats read the BASE
    module's DEV while the graph forward reads its own binding — patch
    both."""
    from . import mind_memory as base
    base.DEV = device
    try:
        from . import mind_graph as graph
        graph.DEV = device
    except ImportError:                      # torch-less envs: memory arm only
        pass


def _load_pages(corpus: Path, check_manifest: bool) -> dict:
    """Corpus pages with each file's RECORDED comparison key honored.

    The plain corpus fold collapses separator-significant repo values
    ("1.2.3"/"1.23"/"12.3" all -> "123") — erasing exactly the zombie/
    restoration grain `transform` detected. So: files whose meta line says
    `norm_key: "repo"` are rebuilt through the same ClaimStream substrate
    that wrote them; unmarked / plain-key files take the byte-identical
    plain fold, so any corpus loads exactly as it was written."""
    from . import corpus as CS
    from .stream import KEY_FNS, ClaimStream
    if check_manifest:
        CS.verify_manifest(corpus)
    pages = {}
    for p in sorted(Path(corpus).glob("*.jsonl")):
        meta, events = CS.load_page(p)
        if meta is None:
            continue
        key_name = meta.get("norm_key", "frozen")
        key_fn = KEY_FNS.get(key_name)
        if key_fn is None:
            raise SystemExit(
                f"error: {p.name} was written with unknown comparison key "
                f"{key_name!r}; this loader knows {sorted(KEY_FNS)}")
        if key_name != "frozen":
            s = ClaimStream.from_events(meta["title"],
                                        meta.get("category", "config"),
                                        events, key_fn=key_fn)
            pages[meta["title"]] = {"meta": meta, "fields": s.fields,
                                    "dead": s.dead}
        else:
            fields, dead = {}, {}
            for f, segs in CS.timelines(events).items():
                segs, dk = CS.annotate(segs)
                fields[f], dead[f] = segs, dk
            pages[meta["title"]] = {"meta": meta, "fields": fields,
                                    "dead": dead}
    return pages


def _corpus_queries(corpus: Path, query_seed: int):
    """The seeded, replayable question set for a corpus (train/eval split
    included). Returns (queries, pages, has_manifest)."""
    from .queries import gen_page
    has_man = (corpus / "CORPUS_MANIFEST.json").exists()
    pages = _load_pages(corpus, check_manifest=has_man)
    queries = []
    for title in sorted(pages):                      # sorted: replay-stable
        queries += gen_page(title, pages[title], query_seed)
    return queries, pages, has_man


def _parse_time(s: str) -> float:
    """Epoch seconds (float) or an ISO date/datetime; bare dates are read as
    UTC so they line up with the corpus's UTC event timestamps."""
    try:
        return float(s)
    except ValueError:
        pass
    from datetime import datetime, timezone
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


# ---------------------------------------------------------------- transform

def cmd_transform(args) -> int:
    import os

    from . import act1, crux
    from .sources import git_repo_streams

    demo = args.demo
    if demo:
        # Act-1 on a shallow repo is an honest zero; --demo plants the
        # sample fixture (byte-stable retract→re-add history) so the
        # output demonstrates itself — clearly labeled DEMO throughout.
        import tempfile

        from .fixture import build_fixture
        repo = Path(tempfile.mkdtemp(prefix="crux-demo-")) / "fixture"
        build_fixture(str(repo))
        name = "demo-fixture"
    else:
        if not args.repo:
            print("error: transform needs a REPO path (or --demo)",
                  file=sys.stderr)
            return 2
        repo = Path(args.repo)
        if not (repo / ".git").exists():
            print(f"error: {repo} is not a git repository "
                  f"(try --demo to see act-1 on a sample repo)",
                  file=sys.stderr)
            return 2
        name = repo.resolve().name
    color = (args.color == "always"
             or (args.color == "auto" and sys.stdout.isatty()
                 and not os.environ.get("NO_COLOR")))
    legacy = args.legacy_corpus
    if args.out:
        out = Path(args.out)
    else:
        out = Path("results") / ("distill_corpus" if legacy else f"{name}.crux")
    if legacy:
        events_dir = out
        events_dir.mkdir(parents=True, exist_ok=True)
    else:
        events_dir = crux.fresh_artifact(out)

    files = args.files.split(",") if args.files else None
    streams = git_repo_streams(str(repo), files=files)
    if not streams:
        print("no change-bearing versioned files found "
              "(looked for dependency manifests, config, agent-rule files)",
              file=sys.stderr)
        return 1

    total_events = 0
    for s in streams:
        # one file -> one entity; sanitize the name into a jsonl basename
        base = s.entity.replace("/", "_").replace(" ", "_")
        n = s.write_jsonl(events_dir / f"{base}.jsonl")
        total_events += n
        n_fields = len(s.fields)
        n_dead = sum(len(d) for d in s.dead.values())
        n_rest = sum(len(s.restorations(f)) for f in s.fields)
        print(f"  {s.entity}: {n_fields} fields, {n} change events, "
              f"{n_dead} dead values, {n_rest} restorations "
              f"[{s.category}]")

    man = _write_manifest(events_dir)
    # timelines + catches always come from the KIT loader's fold (honors
    # each file's recorded norm_key), never the raw in-memory streams — what
    # you see is exactly what distill/ask will train on.
    pages = _load_pages(events_dir, check_manifest=True)
    catches = crux.collect_catches(pages)
    if legacy:
        manifest = None
        print(f"\ntransformed {len(streams)} stream(s), {total_events} change "
              f"events -> {out} ({len(man['files'])} files + manifest)")
    else:
        # crux/v0 artifact: timelines + catches, then the signed transform
        # receipt over the belief state_root, then the manifest LAST.
        manifest = crux.write_artifact(
            out, name=name, repo=repo, pages=pages, catches=catches,
            n_streams=len(streams), n_events=total_events,
            kit_version=f"sagrada-distill/{DISTILL_REV}")
        print(f"\ntransformed {len(streams)} stream(s), {total_events} change "
              f"events -> {out} (crux/v0: {len(manifest['files'])} attested "
              f"files, state_root {manifest['state_root'][:15]}…)")

    if args.html:
        card = act1.render_html(
            name, pages, catches, n_events=total_events,
            state_root=manifest["state_root"] if manifest else "",
            receipt_rel=manifest["receipt"] if manifest else "",
            top_k=args.top_k, demo=demo, max_catches=args.max_catches)
        hpath = (out / "act1.html") if legacy else (out / "report" / "act1.html")
        hpath.parent.mkdir(parents=True, exist_ok=True)
        hpath.write_text(card)
        print(f"card: {hpath}")
    print(f"next: sagrada-distill distill {out}")

    # Act-1: the zombie ledger, the braid, one honest line (no model, no key)
    print(act1.render(
        name, pages, catches, n_events=total_events,
        state_root=manifest["state_root"] if manifest else "",
        receipt_rel=manifest["receipt"] if manifest else "",
        artifact=str(out), top_k=args.top_k, color=color, demo=demo,
        max_catches=args.max_catches))
    return 0


# ------------------------------------------------------------------- grade

def cmd_grade(args) -> int:
    import os

    from . import crux
    from . import report as report_card

    target = Path(args.corpus)
    if not target.exists():
        print(f"error: corpus dir {target} does not exist", file=sys.stderr)
        return 2
    # a .crux artifact grades its events/ corpus and reports into report/
    artifact = target if crux.is_artifact(target) else None
    out = Path(args.out) if args.out else (
        artifact / "report" if artifact else None)

    # --verify: the offline replay — no battery, no torch, no network.
    if args.verify:
        if out is None:
            from .battery import OUT as out
        return report_card.verify_grade(artifact or target, out_dir=out)

    from .battery import _sha256_file, run_battery
    corpus = crux.resolve_corpus(target)
    _set_device(args.device)
    result = run_battery(corpus, query_seed=args.query_seed,
                         seeds=args.seeds, epochs=args.epochs, mode="dev",
                         arm=args.arm,
                         out_dir=str(out) if out is not None else None)
    if out is None:
        from .battery import OUT as out

    # report.json + card.html + the signed, chained summary receipt.
    cm = corpus / "CORPUS_MANIFEST.json"
    wrote = report_card.write_grade(
        result, out_dir=out, kit_version=f"sagrada-distill/{DISTILL_REV}",
        artifact=artifact,
        corpus_manifest_sha=_sha256_file(cm) if cm.exists() else None)
    color = (args.color == "always"
             or (args.color == "auto" and sys.stdout.isatty()
                 and not os.environ.get("NO_COLOR")))
    rec = wrote["paths"]["receipt"]
    try:
        rec_rel = str(rec.relative_to(artifact)) if artifact else str(rec)
    except ValueError:
        rec_rel = str(rec)
    print(report_card.render_text(wrote["report"], receipt_rel=rec_rel,
                                  color=color))
    print(f"report:  {wrote['paths']['report']}")
    print(f"card:    {wrote['paths']['card']}")
    print(f"receipt: {rec}")
    print(f"verify offline: sagrada-distill grade {target} --verify")
    return 0


# ----------------------------------------------------------------- distill

def cmd_distill(args) -> int:
    torch = _require_torch()

    from . import crux
    from .battery import _sha256_file

    corpus = Path(args.corpus)
    if not corpus.exists():
        print(f"error: corpus dir {corpus} does not exist", file=sys.stderr)
        return 2
    # a .crux artifact distills its events/ corpus into its mind/ hook
    if args.out:
        out = Path(args.out)
    elif crux.is_artifact(corpus):
        out = corpus / "mind"
    else:
        out = Path("results/distill_student")
    corpus = crux.resolve_corpus(corpus)
    _set_device(args.device)
    student = _student_module(args.arm)
    queries, pages, has_man = _corpus_queries(corpus, args.query_seed)
    n_train = sum(1 for q in queries if q["split"] == "train")
    if n_train == 0:
        print("error: corpus produced no trainable claim queries "
              "(fields need >=2 dated segments)", file=sys.stderr)
        return 1

    out.mkdir(parents=True, exist_ok=True)
    print(f"distilling {args.arm} student on {len(pages)} page(s), "
          f"{n_train} train queries "
          f"(seed {args.seed}, {args.epochs} epochs, {student.DEV})")
    torch.manual_seed(args.seed)
    model, vocab = student.train_student(
        queries, args.seed, epochs=args.epochs, log=_print)

    # Persist the SAME state_dict the battery checkpoints (atomic).
    wtmp = out / "student.pt.tmp"
    torch.save(model.state_dict(), wtmp)
    wtmp.replace(out / "student.pt")

    manifest = {
        "distill_rev": DISTILL_REV,
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "query_seed": args.query_seed,
        "split_mode": "dev",
        "corpus": str(corpus.resolve()),
        "corpus_manifest_sha256": (
            _sha256_file(corpus / "CORPUS_MANIFEST.json") if has_man else None),
        "student_cfg": student.student_cfg(args.seed, args.epochs),
        "weights": "student.pt",
        "n_pages": len(pages),
        "n_queries": len(queries),
        "n_train": n_train,
        "n_pf": len(vocab.pf),
        "vocab_keys": sum(len(k) for k in vocab.keys.values()),
    }
    _atomic_json(out / "manifest.json", manifest)

    print(f"\ndistilled -> {out}  ({manifest['n_pf']} (page,field) memories, "
          f"{manifest['vocab_keys']} distinct values)")
    print(f"next: sagrada-distill ask {out} "
          f"--title '<page>' --field '<field>' --at <YYYY-MM-DD>")
    return 0


# --------------------------------------------------------------------- ask
#
# THREE MODES over one question grammar (ask.py):
#   record (default)  exact read of the .crux timelines — no torch, no
#                     key; cites segment + commit + date, discloses
#                     dead/restored status.
#   --mind            the trained head (the checkpoint path).
#   --witness MODEL   BYOK live-catch: same question + the serialized
#                     timeline to the user's model (key from env, never
#                     logged), graded against the record by the kit's
#                     answer grading law, rendered as an exhibit block.
# The legacy explicit flags (--title/--field/--at/--key-a/--key-b) keep
# their exact behavior (trained-head path on a checkpoint).

def _rebuild(ckpt: Path, device: str = "cpu"):
    """Reload a distilled mind: rebuild vocab (+graph edges) exactly from
    the referenced corpus, construct the model, load the persisted weights.
    Fails loud if the corpus is missing or has drifted (sha mismatch) or the
    weights no longer match the reconstructed shapes."""
    torch = _require_torch()

    from .mind_memory import Vocab

    _set_device(device)
    man = json.loads((ckpt / "manifest.json").read_text())
    if man.get("distill_rev") != DISTILL_REV:
        raise SystemExit(
            f"error: checkpoint distill_rev {man.get('distill_rev')!r} != "
            f"{DISTILL_REV!r}; re-distill this corpus")
    from . import crux
    corpus = crux.resolve_corpus(Path(man["corpus"]))
    if not corpus.exists():
        raise SystemExit(
            f"error: checkpoint's corpus {corpus} is missing (ask reloads the "
            "closed-book vocab from it)")
    student = _student_module(man["arm"])
    queries, pages, has_man = _corpus_queries(corpus, man["query_seed"])
    if man.get("corpus_manifest_sha256") and has_man:
        from .battery import _sha256_file
        cur = _sha256_file(corpus / "CORPUS_MANIFEST.json")
        if cur != man["corpus_manifest_sha256"]:
            raise SystemExit(
                "error: corpus changed since distillation (CORPUS_MANIFEST "
                "sha mismatch); re-distill")

    train = [q for q in queries if q["split"] == "train"]
    vocab = Vocab(train)
    seed = man["seed"]
    if man["arm"] == "graph":
        from .mind_graph import GraphStudent, build_edges
        model = GraphStudent(vocab, seed, build_edges(vocab, train))
    else:
        from .mind_memory import MemoryStudent
        model = MemoryStudent(vocab, seed)
    model = model.to(student.DEV)
    state = torch.load(ckpt / man["weights"], map_location=student.DEV)
    model.load_state_dict(state)          # loud on any shape/key mismatch
    model.eval()
    return model, vocab, pages, man


def _ask_head(ckpt: Path, title, field, at, key_a, key_b, device) -> int:
    """The trained-head path (the explicit-flags `ask`): reload the
    distilled mind and answer one explicit closed-book query."""
    torch = _require_torch()

    from .mind_memory import time_feats
    from .queries import _segments_ts

    if not (ckpt / "manifest.json").exists():
        print(f"error: {ckpt} is not a distill checkpoint (no manifest.json)"
              " — run `distill` first", file=sys.stderr)
        return 2
    model, vocab, pages, man = _rebuild(ckpt, device=device)

    pf_id = vocab.pf.get((title, field))
    if pf_id is None:
        fields = sorted({f for (_, f) in vocab.pf if _ == title})
        if fields:
            print(f"'{title}' has no learned field '{field}'. "
                  f"known fields: {fields}", file=sys.stderr)
        else:
            titles = sorted({t for (t, _) in vocab.pf})
            print(f"'{title}' is not in this student's learned history. "
                  f"known entities: {titles[:20]}"
                  f"{' ...' if len(titles) > 20 else ''}", file=sys.stderr)
        return 1
    kd = vocab.keys[pf_id]
    inv = {v: k for k, v in kd.items()}

    # ORDER query: did value A hold before value B?
    if key_a is not None or key_b is not None:
        if key_a is None or key_b is None:
            print("error: an order query needs both --key-a and --key-b",
                  file=sys.stderr)
            return 2
        a = vocab.key_id(pf_id, key_a)
        b = vocab.key_id(pf_id, key_b)
        missing = [k for k, v in ((key_a, a), (key_b, b))
                   if v is None]
        if missing:
            print(f"error: value(s) not in learned history for "
                  f"'{title}'/'{field}': {missing}", file=sys.stderr)
            return 1
        with torch.no_grad():
            p = float(torch.sigmoid(model.order_logit(pf_id, a, b)))
        first = key_a if p >= 0.5 else key_b
        print(json.dumps({
            "query": "order", "title": title, "field": field,
            "key_a": key_a, "key_b": key_b,
            "held_first": first, "p_a_first": round(p, 4),
            "confidence": round(max(p, 1 - p), 4)}, indent=1))
        return 0

    # AS-OF query: what value held at time t?
    if at is None:
        print("error: an as-of query needs --at (ISO date or epoch seconds), "
              "or use --key-a/--key-b for an order query", file=sys.stderr)
        return 2
    t = _parse_time(at)
    segs = pages[title]["fields"][field]
    bounds = [ts for ts, _, _, _ in _segments_ts(segs) if ts is not None]
    if len(bounds) < 2:
        print(f"error: '{title}'/'{field}' has too few dated "
              "segments to answer an as-of query", file=sys.stderr)
        return 1
    lo, hi = min(bounds), max(bounds)
    with torch.no_grad():
        scores = model.asof_scores(
            pf_id, time_feats(t, lo, hi), list(range(len(kd))))
        probs = torch.softmax(scores, dim=0)
        pick = int(probs.argmax())
    print(json.dumps({
        "query": "as-of", "title": title, "field": field,
        "at": at, "answer": inv[pick],
        "confidence": round(float(probs[pick]), 4)}, indent=1))
    return 0


def _resolve_ckpt(target: Path) -> Path:
    """A .crux record's trained head lives in its mind/ hook; anything
    else is taken as the checkpoint dir itself."""
    from . import crux
    return target / "mind" if crux.is_artifact(target) else target


def cmd_ask(args) -> int:
    import os

    from . import ask as AG
    from .act1 import _dim

    target = Path(args.target)

    # Legacy explicit query -> the trained head, byte-identical behavior.
    if args.title is not None or args.field is not None:
        if not (args.title and args.field):
            print("error: --title and --field go together", file=sys.stderr)
            return 2
        return _ask_head(_resolve_ckpt(target), args.title, args.field,
                         args.at, args.key_a, args.key_b, args.device)

    question = " ".join(args.question).strip()
    if not question:
        print("error: ask needs a question, e.g. "
              "'what was dep:requests on 2024-03-01' "
              "(or the explicit --title/--field flags)", file=sys.stderr)
        return 2

    try:
        rec = AG.load_record(target)
        ir = AG.parse_question(question, rec["pages"],
                               head_ts=rec["head_ts"], repo=rec["repo"])
    except AG.AskError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code

    color = (args.color == "always"
             or (args.color == "auto" and sys.stdout.isatty()
                 and not os.environ.get("NO_COLOR")))

    # --witness MODEL: BYOK live-catch, graded by the kit's answer law.
    if args.witness:
        if ir["op"] not in ("asof", "succ_next", "succ_prev", "status"):
            print("error: --witness grades value questions (as-of, "
                  "succession, status); history/zombies read straight off "
                  "the record", file=sys.stderr)
            return 2
        try:
            ans = AG.answer_record(ir, rec["pages"], rec["catches"],
                                   rec["manifest"])
            prompt = AG.witness_prompt(question, rec["pages"], *ir["key"])
            called = AG.witness_call(args.witness, prompt)
            graded = AG.grade_witness(called["prose"], ans, rec["pages"])
        except AG.AskError as e:
            print(f"error: {e}", file=sys.stderr)
            return e.exit_code
        print(AG.render_witness(question, args.witness, graded, ans,
                                called["prose"], color=color))
        if args.json:
            print(json.dumps(
                {"question": question, "graded": graded, "record": ans,
                 "prose_sha256": called["prose_sha256"],
                 "model": called["model"], "usage": called["usage"]},
                indent=1, sort_keys=True, default=sorted))
        return 0

    # --mind: the trained head answers the parsed as-of question.
    if args.mind:
        if ir["op"] != "asof":
            print("error: --mind answers as-of questions; succession/"
                  "history/status/zombies are record reads (drop --mind)",
                  file=sys.stderr)
            return 2
        title, field = ir["key"]
        return _ask_head(_resolve_ckpt(target), title, field,
                         str(ir["t"]), None, None, args.device)

    # record (default): the deterministic attested read.
    ans = AG.answer_record(ir, rec["pages"], rec["catches"],
                           rec["manifest"])
    if args.json:
        print(json.dumps(ans, indent=1, sort_keys=True, default=sorted))
        return 0
    print(ans["text"])
    recd = ans.get("record") or {}
    if recd.get("state_root"):
        print(_dim(f"record: {recd.get('artifact')} · state_root "
                   f"{recd['state_root'][:15]}… · {recd.get('receipt')}",
                   color))
    return 0
