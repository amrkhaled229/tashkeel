"""Command line: one command per step or experiment (``uv run tashkeel --help``)."""

from __future__ import annotations

import time
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from tashkeel.config import DATA_DIR, RAW_DIR, RESULTS_DIR, load_data_config
from tashkeel.data.dedupe import TrainIndex
from tashkeel.data.download import download
from tashkeel.data.loaders import load_split, read_predictions
from tashkeel.metrics import format_fadel_table, parse_line, score_corpus
from tashkeel.models.baselines import Diacritizer, MostFrequentWord, NoDiacritics
from tashkeel.reports.tables import update_readme
from tashkeel.results import provenance, write_json, write_result

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect the datasets.")
app.add_typer(data_app, name="data")

PREDICTIONS_DIR = DATA_DIR / "interim" / "predictions"  # git-ignored: holds text
TRAIN_SPLIT = "fadel_train"


class Subset(StrEnum):
    eval = "eval"
    all = "all"


class Baseline(StrEnum):
    r0 = "r0"
    r1 = "r1"


BASELINE_LABELS = {
    "r0_no_diacritics": "R0 · no diacritics",
    "r1_most_frequent_word": "R1 · most frequent form per word",
}


@data_app.command("download")
def data_download(
    subset: Annotated[
        Subset, typer.Option(help="eval: test sets only; all: plus training data")
    ] = Subset.all,
) -> None:
    """Fetch every file at its pinned commit and verify its SHA-256."""
    subsets = {"eval"} if subset is Subset.eval else {"eval", "train"}
    for r in download(load_data_config(), RAW_DIR, subsets):
        typer.echo(f"{r.status:10s} {r.source}/{r.path}  {r.sha256[:12]}")


@data_app.command("stats")
def data_stats() -> None:
    """Size and diacritic density of every split (writes results/data/stats.json)."""
    cfg = load_data_config()
    rows = []
    for name in cfg.splits:
        split = load_split(name, cfg)
        words = [word for line in split.gold for word in parse_line(line) if word]
        positions = [p for word in words for p in word]
        rows.append(
            {
                "split": name,
                "style": split.style,
                "lines": len(split),
                "words": len(words),  # words with at least one Arabic letter
                "letters": len(positions),
                "pct_letters_marked": round(
                    100 * sum(p.klass != 0 for p in positions) / max(1, len(positions)), 2
                ),
                "sha256": split.sha256,
            }
        )
        typer.echo(
            f"{name:14s} {split.style:4s} {rows[-1]['lines']:>7,} lines "
            f"{rows[-1]['words']:>10,} words  {rows[-1]['pct_letters_marked']:5.1f}% marked"
        )
    write_json(RESULTS_DIR / "data" / "stats.json", rows)


@data_app.command("dedupe")
def data_dedupe(
    ngram: Annotated[int, typer.Option(help="word n-gram size")] = 8,
) -> None:
    """Overlap of each test set with the training data (writes results/data/dedupe.json)."""
    cfg = load_data_config()
    index = TrainIndex(load_split(TRAIN_SPLIT, cfg).gold, n=ngram)
    reports = []
    for name in cfg.test_sets:
        rep = index.overlap(name, load_split(name, cfg).gold).as_dict()
        reports.append(rep)
        typer.echo(
            f"{name:14s} exact duplicates {rep['exact_duplicate_lines']:>5}  "
            f"lines sharing an n-gram {rep['pct_lines_sharing_an_ngram']:5.1f}%  "
            f"{ngram}-grams in train {rep['pct_ngrams_in_train']:5.1f}%"
        )
    write_json(RESULTS_DIR / "data" / "dedupe.json", reports)


def _baseline(system: Baseline) -> tuple[Diacritizer, dict[str, str]]:
    if system is Baseline.r0:
        return NoDiacritics(), {}
    train = load_split(TRAIN_SPLIT)
    return MostFrequentWord().fit(train.gold), {TRAIN_SPLIT: train.sha256}


@app.command()
def baseline(
    system: Annotated[Baseline, typer.Argument(help="r0: no diacritics; r1: most frequent")],
    test_set: Annotated[
        list[str] | None, typer.Option("--test-set", help="default: every test set")
    ] = None,
) -> None:
    """Run a trivial baseline on the test sets and write results/<test_set>/<system>.json."""
    cfg = load_data_config()
    model, data_sha = _baseline(system)
    for name in test_set or cfg.test_sets:
        split = load_split(name, cfg)
        start = time.perf_counter()
        preds = model.predict(split.inputs)
        seconds = time.perf_counter() - start
        pred_path = PREDICTIONS_DIR / name / f"{model.name}.txt"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        pred_path.write_text("\n".join(preds) + "\n", encoding="utf-8")
        report = score_corpus(split.gold, preds, split.inputs)
        meta = provenance(
            {**data_sha, name: split.sha256},
            {"system": system.value, "train_split": TRAIN_SPLIT if data_sha else None},
        )
        meta["predict_seconds"] = round(seconds, 3)
        path = write_result(
            system=model.name,
            label=BASELINE_LABELS[model.name],
            test_set=name,
            style=split.style,
            report=report,
            meta=meta,
        )
        head = report.headline()
        typer.echo(
            f"{name:14s} {model.name:24s} DER {head['der_ce']:6.2f}  WER {head['wer_ce']:6.2f}  "
            f"kept {report.exact_preserved:5.1f}%  -> {path.relative_to(RESULTS_DIR.parent)}"
        )


@app.command()
def score(
    gold: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    pred: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    source: Annotated[
        Path | None, typer.Option(exists=True, dir_okay=False, help="undiacritized input")
    ] = None,
) -> None:
    """Score any prediction file against a gold file (one line per line)."""
    sources = read_predictions(source) if source else None
    report = score_corpus(read_predictions(gold), read_predictions(pred), sources)
    typer.echo(format_fadel_table(report))
    typer.echo(
        f"letters preserved {report.letters_preserved:.2f}%  "
        f"exact text preserved {report.exact_preserved:.2f}%  "
        f"words altered {report.words_altered:.2f}%"
    )


@app.command()
def tables(
    check: Annotated[bool, typer.Option(help="fail if README.md is out of date")] = False,
) -> None:
    """Regenerate the README results section from results/."""
    if check:
        if not update_readme(check=True):
            typer.echo("README.md results are stale: run `uv run tashkeel tables`", err=True)
            raise typer.Exit(1)
        typer.echo("README.md results are up to date")
        return
    update_readme()
    typer.echo("README.md results updated")
