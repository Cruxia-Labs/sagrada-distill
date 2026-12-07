"""sagrada-distill — turn your repo's history into a record, then a mind.

  transform  git repo -> a `<repo>.crux` record: every value your tracked
             files ever held, what died, and what came back — exact,
             offline, no model, no key.
  distill    record -> a small trained mind that answers from weights
             (needs the [mind] extra: pip install "sagrada-distill[mind]").
  ask        one question -> the record's cited answer (default), the
             mind's (--mind), or a live model graded against the record
             (--witness MODEL, your own key, never logged).
  grade      record -> the mind vs the strongest simple readers, four
             honest rows + a signed receipt; --verify replays it offline.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import List, Optional

import typer

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
    help=__doc__,
)

_COLOR = typer.Option("auto", "--color", help="auto | always | never")


@app.command(help="git repo -> a .crux record (exact, offline; git only).")
def transform(
    repo: Optional[str] = typer.Argument(None, help="path to a git repo"),
    out: Optional[str] = typer.Option(
        None, "--out", help="record dir (default: results/<repo>.crux)"),
    legacy_corpus: bool = typer.Option(
        False, "--legacy-corpus",
        help="emit the flat corpus layout (no record wrapper)"),
    files: Optional[str] = typer.Option(
        None, "--files",
        help="comma-separated repo-relative files to scan "
             "(default: the built-in parser set)"),
    demo: bool = typer.Option(
        False, "--demo",
        help="run on a planted sample history (labeled DEMO)"),
    html: bool = typer.Option(
        False, "--html",
        help="also write the catch card (<record>/report/act1.html)"),
    top_k: int = typer.Option(3, "--top-k",
                              help="braid trajectories to show"),
    max_catches: int = typer.Option(
        30, "--max-catches", help="ledger blocks to show (0 = all)"),
    color: str = _COLOR,
):
    from .verbs import cmd_transform
    raise typer.Exit(cmd_transform(SimpleNamespace(
        repo=repo, out=out, legacy_corpus=legacy_corpus, files=files,
        demo=demo, html=html, top_k=top_k, max_catches=max_catches,
        color=color)))


@app.command(help="corpus/record -> a trained + persisted mind "
                  '(pip install "sagrada-distill[mind]").')
def distill(
    corpus: str = typer.Argument(..., help=".crux record or corpus dir"),
    out: Optional[str] = typer.Option(
        None, "--out",
        help="checkpoint dir (default: <record>/mind, or "
             "results/distill_student for a flat corpus)"),
    arm: str = typer.Option("graph", "--arm", help="graph | memory"),
    seed: int = typer.Option(1, "--seed"),
    epochs: int = typer.Option(30, "--epochs"),
    query_seed: int = typer.Option(99, "--query-seed"),
    device: str = typer.Option(
        "cpu", "--device",
        help="cpu (default) keeps distill -> reload exact; mps | cuda"),
):
    from .verbs import cmd_distill
    raise typer.Exit(cmd_distill(SimpleNamespace(
        corpus=corpus, out=out, arm=arm, seed=seed, epochs=epochs,
        query_seed=query_seed, device=device)))


@app.command(help="a question -> the record's answer (default), the trained "
                  "head's (--mind), or a graded witness (--witness MODEL).")
def ask(
    target: str = typer.Argument(
        ..., help=".crux record, corpus dir, or distill checkpoint"),
    question: Optional[List[str]] = typer.Argument(
        None,
        help='e.g. "what was dep:requests on 2024-03-01" — '
             "the full grammar is in docs/QUERIES.md"),
    mind: bool = typer.Option(
        False, "--mind", help="answer with the trained head (as-of only)"),
    witness: Optional[str] = typer.Option(
        None, "--witness", metavar="MODEL",
        help="live-catch: pose the question to MODEL via OpenRouter "
             "(OPENROUTER_API_KEY from env, never logged) and grade it "
             "against the record"),
    json_out: bool = typer.Option(
        False, "--json", help="print the full structured answer"),
    color: str = _COLOR,
    title: Optional[str] = typer.Option(
        None, "--title", help="explicit query: entity/page (with --field)"),
    field: Optional[str] = typer.Option(
        None, "--field", help="explicit query: the field"),
    at: Optional[str] = typer.Option(
        None, "--at", help="as-of time: ISO date/datetime or epoch seconds"),
    key_a: Optional[str] = typer.Option(
        None, "--key-a", help="order query: first value"),
    key_b: Optional[str] = typer.Option(
        None, "--key-b", help="order query: second value"),
    device: str = typer.Option("cpu", "--device", help="cpu | mps | cuda"),
):
    from .verbs import cmd_ask
    raise typer.Exit(cmd_ask(SimpleNamespace(
        target=target, question=list(question or []), mind=mind,
        witness=witness, json=json_out, color=color, title=title,
        field=field, at=at, key_a=key_a, key_b=key_b, device=device)))


@app.command(help="corpus/record -> mind-vs-floors report card + signed "
                  "receipt (--verify replays it offline).")
def grade(
    corpus: str = typer.Argument(..., help=".crux record or corpus dir"),
    query_seed: int = typer.Option(99, "--query-seed"),
    seeds: Optional[List[int]] = typer.Option(
        None, "--seeds", help="mind seeds (default: 1 2 3)"),
    epochs: int = typer.Option(30, "--epochs"),
    arm: str = typer.Option("graph", "--arm", help="graph | memory"),
    out: Optional[str] = typer.Option(None, "--out"),
    device: str = typer.Option("cpu", "--device", help="cpu | mps | cuda"),
    verify: bool = typer.Option(
        False, "--verify",
        help="offline replay: recompute manifest shas + report/card hashes "
             "+ verify every receipt (both reference verifiers); no "
             "training run"),
    color: str = _COLOR,
):
    from .verbs import cmd_grade
    raise typer.Exit(cmd_grade(SimpleNamespace(
        corpus=corpus, query_seed=query_seed,
        seeds=list(seeds) if seeds else [1, 2, 3], epochs=epochs, arm=arm,
        out=out, device=device, verify=verify, color=color)))


def main(argv: Optional[List[str]] = None) -> int:
    """Programmatic entry: run the CLI on argv, return the exit code
    (the test suite drives the kit through this)."""
    import click

    cmd = typer.main.get_command(app)
    try:
        rv = cmd.main(args=list(argv) if argv is not None else None,
                      prog_name="sagrada-distill", standalone_mode=False)
    except click.exceptions.Exit as e:
        return int(e.exit_code or 0)
    except click.ClickException as e:
        e.show()
        return 2
    except SystemExit as e:                      # raised by torch-hint paths
        code = e.code
        if isinstance(code, int):
            return code
        if code:
            print(code, file=sys.stderr)
            return 2
        return 0
    return int(rv) if isinstance(rv, int) else 0


def run() -> None:
    raise SystemExit(main(sys.argv[1:]))


if __name__ == "__main__":
    run()
