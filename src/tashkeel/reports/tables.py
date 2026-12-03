"""Render the README results section from ``results/``.

The section sits between two markers in README.md and is rewritten in place;
``check`` reports whether the README is stale (CI runs it).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tashkeel.config import REPO_ROOT, RESULTS_DIR, DataConfig, load_data_config
from tashkeel.results import load_results

START = "<!-- results:start -->"
END = "<!-- results:end -->"
README = REPO_ROOT / "README.md"

TEST_SET_TITLES = {
    "fadel_test": "Fadel/Tashkeela test set (Classical Arabic)",
    "wikinews2014": "WikiNews-2014 (Modern Standard Arabic)",
}


def _f(x: float) -> str:
    return f"{x:.2f}"


def _results_table(test_set: str, results: list[dict[str, Any]]) -> list[str]:
    n = results[0]["n_lines"]
    lines = [
        f"**{TEST_SET_TITLES.get(test_set, test_set)}**, {n:,} lines",
        "",
        "| System | DER | WER | DER no CE | WER no CE | Text kept |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        der, wer = r["der"], r["wer"]
        lines.append(
            f"| {r['label']} | {_f(der['ce_incl'])} | {_f(wer['ce_incl'])} | "
            f"{_f(der['noce_incl'])} | {_f(wer['noce_incl'])} | "
            f"{r['preservation']['exact_preserved']:.1f}% |"
        )
    return [*lines, ""]


def _data_table(results_dir: Path) -> list[str]:
    stats_path = results_dir / "data" / "stats.json"
    dedupe_path = results_dir / "data" / "dedupe.json"
    if not stats_path.exists():
        return []
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    overlap = (
        {d["test_set"]: d for d in json.loads(dedupe_path.read_text(encoding="utf-8"))}
        if dedupe_path.exists()
        else {}
    )
    lines = [
        "**Data**",
        "",
        "| Split | Style | Lines | Words | Letters with a diacritic | "
        "Lines sharing an 8-gram with train |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for s in stats:
        o = overlap.get(s["split"])
        shared = f"{o['pct_lines_sharing_an_ngram']:.1f}%" if o else "—"
        lines.append(
            f"| {s['split']} | {s['style']} | {s['lines']:,} | {s['words']:,} | "
            f"{s['pct_letters_marked']:.1f}% | {shared} |"
        )
    return [*lines, ""]


def render(cfg: DataConfig | None = None, results_dir: Path = RESULTS_DIR) -> str:
    cfg = cfg or load_data_config()
    body: list[str] = []
    for test_set in cfg.test_sets:
        results = load_results(test_set, results_dir)
        if results:
            body += _results_table(test_set, results)
    if not body:
        body = ["No results yet.", ""]
    body += [
        "DER and WER are percentages (lower is better), counted on Arabic letters with",
        "Fadel et al.'s metric, including letters whose correct diacritic is none.",
        '"No CE" leaves out the case ending (the last letter of each word). Outputs',
        "that change the text are scored strictly: changed or missing words count as",
        'all wrong. "Text kept" is the share of output lines that equal the input once',
        "diacritics are removed.",
        "",
        *_data_table(results_dir),
    ]
    return "\n".join(body).rstrip() + "\n"


def _replace(readme: str, section: str) -> str:
    try:
        head, rest = readme.split(START, 1)
        _, tail = rest.split(END, 1)
    except ValueError:
        raise ValueError(f"README.md must contain {START} and {END}") from None
    return f"{head}{START}\n{section}{END}{tail}"


def update_readme(path: Path = README, *, check: bool = False) -> bool:
    """Rewrite the README section. With ``check``, only report whether it is current."""
    current = path.read_text(encoding="utf-8")
    updated = _replace(current, render())
    if check:
        return updated == current
    if updated != current:
        path.write_text(updated, encoding="utf-8")
    return True
