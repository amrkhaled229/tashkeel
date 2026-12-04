"""Versioned result files: ``results/<test_set>/<system>.json`` plus a per-line CSV.

The JSON holds corpus metrics and the provenance needed to reproduce them; the CSV
holds per-line error counts keyed by line number (no text), for bootstrap CIs and
error analysis. README tables are generated from these files only.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tashkeel.config import REPO_ROOT, RESULTS_DIR
from tashkeel.metrics import VARIANTS, Report

SCHEMA_VERSION = 1


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def provenance(data_sha256: dict[str, str], config: dict[str, Any]) -> dict[str, Any]:
    # Dirty = code or config differs from the commit, including new files not yet
    # committed. Generated files (results/, README tables) are left out so that
    # rerunning an experiment does not mark its own results dirty.
    status = _git("status", "--porcelain", "--", ".", ":!results", ":!README.md")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "data_sha256": data_sha256,
        "config": config,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def _r(x: float) -> float:
    return round(x, 4)


def write_result(
    *,
    system: str,
    label: str,
    test_set: str,
    style: str,
    report: Report,
    meta: dict[str, Any],
    results_dir: Path = RESULTS_DIR,
) -> Path:
    out_dir = results_dir / test_set
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": SCHEMA_VERSION,
        "system": system,
        "label": label,
        "test_set": test_set,
        "style": style,
        "n_lines": report.n_lines,
        "der": {k: _r(v) for k, v in report.der.items()},
        "wer": {k: _r(v) for k, v in report.wer.items()},
        "preservation": {
            "letters_preserved": _r(report.letters_preserved),
            "exact_preserved": _r(report.exact_preserved),
            "words_altered": _r(report.words_altered),
        },
        "meta": meta,
    }
    path = out_dir / f"{system}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_lines(out_dir / f"{system}.lines.csv", report)
    return path


def _write_lines(path: Path, report: Report) -> None:
    names = [v.name for v in VARIANTS]
    header = [
        "line",
        "words",
        "words_altered",
        "letters_preserved",
        "exact_preserved",
        *(f"der_err_{n}" for n in names),
        *(f"der_tot_{n}" for n in names),
        *(f"wer_err_{n}" for n in names),
        *(f"wer_tot_{n}" for n in names),
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        for i, s in enumerate(report.lines):
            writer.writerow(
                [
                    i,
                    s.words,
                    s.words_altered,
                    int(s.letters_preserved),
                    int(s.exact_preserved),
                    *s.der_err,
                    *s.der_tot,
                    *s.wer_err,
                    *s.wer_tot,
                ]
            )


def load_results(test_set: str, results_dir: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    """All result files of a test set, in system-name order (the ladder order)."""
    folder = results_dir / test_set
    if not folder.is_dir():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
