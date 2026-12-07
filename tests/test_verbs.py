"""The distill/ask verbs on a locally built corpus (torch: the [mind] extra).

The load-bearing invariant is RELOAD FIDELITY: `ask` reconstructs the
closed-book vocab (and graph edges) exactly from the referenced corpus and
loads the persisted weights, so a reloaded mind must map keys to
embeddings IDENTICALLY to a clean retrain — otherwise shapes could match
while answers silently corrupt. CPU keeps training replayable so the
comparison is exact.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_verbs.py -q
"""
import json
import shutil

import pytest

torch = pytest.importorskip("torch")

from sagrada_distill import cli, verbs                      # noqa: E402
from tests.test_ask_grammar import _build_repo              # noqa: E402

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None, reason="git not available")


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("verbsfix")
    repo = _build_repo(root)
    flat = root / "corpus"
    assert cli.main(["transform", str(repo), "--out", str(flat),
                     "--legacy-corpus", "--color", "never"]) == 0
    return flat


def _answerable_picks(recs):
    return [(r["title"], r["field"], r["cell"], r.get("picked_key"),
             r.get("correct")) for r in recs if r["answerable"]]


@pytest.mark.parametrize("arm", ["memory", "graph"])
def test_distill_then_reload_is_faithful(tmp_path, corpus, arm):
    out = tmp_path / f"{arm}_student"
    rc = cli.main(["distill", str(corpus), "--out", str(out),
                   "--arm", arm, "--seed", "7", "--epochs", "2",
                   "--query-seed", "99"])
    assert rc == 0
    assert (out / "student.pt").exists()
    man = json.loads((out / "manifest.json").read_text())
    assert man["arm"] == arm and man["seed"] == 7 and man["n_train"] > 0
    assert man["distill_rev"] == verbs.DISTILL_REV

    # Reference: an independent clean retrain with the same seed/epochs on
    # the same replayable questions — CPU makes it bit-stable, so its eval
    # is the ground truth the reloaded mind must match.
    student = verbs._student_module(arm)
    queries, _pages, _ = verbs._corpus_queries(corpus, 99)
    torch.manual_seed(7)
    ref_model, ref_vocab = student.train_student(queries, 7, epochs=2)
    _, ref_recs = student.eval_student(ref_model, ref_vocab, queries)

    model2, vocab2, _pages2, _man2 = verbs._rebuild(out)
    _, recs2 = student.eval_student(model2, vocab2, queries)

    assert _answerable_picks(ref_recs) == _answerable_picks(recs2)
    assert vocab2.pf == ref_vocab.pf          # identical index space


def test_ask_asof_and_order_return_answers(tmp_path, corpus, capsys):
    out = tmp_path / "s"
    assert cli.main(["distill", str(corpus), "--out", str(out),
                     "--arm", "memory", "--seed", "3", "--epochs", "2"]) == 0
    # pick a real (title, field) with >=2 candidate values from the vocab
    _m, vocab, _pages, _man = verbs._rebuild(out)
    pf_pair = next((tf, pfid) for tf, pfid in vocab.pf.items()
                   if len(vocab.keys[pfid]) >= 2)
    (title, field), pfid = pf_pair
    keys = list(vocab.keys[pfid])[:2]

    capsys.readouterr()
    assert cli.main(["ask", str(out), "--title", title, "--field", field,
                     "--at", "2010-01-01"]) == 0
    asof = json.loads(capsys.readouterr().out)
    assert asof["query"] == "as-of" and asof["answer"] in vocab.keys[pfid]
    assert 0.0 <= asof["confidence"] <= 1.0

    assert cli.main(["ask", str(out), "--title", title, "--field", field,
                     "--key-a", keys[0], "--key-b", keys[1]]) == 0
    order = json.loads(capsys.readouterr().out)
    assert order["query"] == "order"
    assert order["held_first"] in (keys[0], keys[1])
    assert 0.0 <= order["p_a_first"] <= 1.0


def test_ask_rejects_unknown_and_malformed(tmp_path, corpus):
    out = tmp_path / "s"
    assert cli.main(["distill", str(corpus), "--out", str(out),
                     "--arm", "memory", "--seed", "3", "--epochs", "1"]) == 0
    # unknown entity -> 1 (not in learned history)
    assert cli.main(["ask", str(out), "--title", "__nope__",
                     "--field", "version", "--at", "2010-01-01"]) == 1
    # as-of with no --at and no keys -> 2 (malformed)
    _m, vocab, _p, _mn = verbs._rebuild(out)
    (title, field), _pfid = next(iter(vocab.pf.items()))
    assert cli.main(["ask", str(out), "--title", title,
                     "--field", field]) == 2
