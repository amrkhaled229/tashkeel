"""Our scorers against the DER/WER tables Fadel et al. published for existing systems.

The expected numbers are read from ``der_wer_statistics.txt`` in Fadel's repository
(downloaded and checksummed with the data), so nothing here is typed in by hand.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tashkeel.metrics import VARIANTS, score_corpus
from tashkeel.metrics import fadel_reference as ref

pytestmark = pytest.mark.data

SYSTEMS = {
    # system: gold file (Shakkala was scored on its own split of the test set)
    "shakkala": "existing_systems/shakkala/split_test.txt",
    "mishkal": "dataset/test.txt",
    "farasa": "dataset/test.txt",
    "madamira": "dataset/test.txt",
}
_ROW = re.compile(r"\|\s+%\s+\|" + r"\s+([\d.]+)\s+\|" * 4)


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _published(base: Path, system: str) -> tuple[list[float], list[float]]:
    text = (base / f"existing_systems/{system}/der_wer_statistics.txt").read_text()
    der, wer = (list(map(float, m.groups())) for m in _ROW.finditer(text))
    return der, wer


def _load(raw_dir: Path, system: str) -> tuple[list[str], list[str], list[float], list[float]]:
    base = raw_dir / "fadel"
    gold = _lines(base / SYSTEMS[system])
    pred = _lines(base / f"existing_systems/{system}/fixed_output.txt")
    return gold, pred, *_published(base, system)


@pytest.mark.parametrize("system", ["shakkala", "farasa", "madamira"])
def test_reference_port_reproduces_published_table(raw_dir: Path, system: str) -> None:
    gold, pred, der, wer = _load(raw_dir, system)
    assert ref.table(gold, pred) == (der, wer)


def test_reference_port_reproduces_mishkal_wer(raw_dir: Path) -> None:
    gold, pred, _, wer = _load(raw_dir, "mishkal")
    assert ref.table(gold, pred)[1] == wer


def test_strict_scorer_reproduces_shakkala_exactly(raw_dir: Path) -> None:
    """Shakkala keeps every letter, so strict scoring must equal Fadel's script."""
    gold, pred, der, wer = _load(raw_dir, "shakkala")
    report = score_corpus(gold, pred)
    assert report.letters_preserved == 100.0
    assert [round(report.der[v.name], 2) for v in VARIANTS] == der
    assert [round(report.wer[v.name], 2) for v in VARIANTS] == wer


def test_strict_scorer_is_close_to_mishkal_der(raw_dir: Path) -> None:
    """Mishkal drops "و" in 14 lines; its published DER is not exactly reproducible."""
    gold, pred, der, _ = _load(raw_dir, "mishkal")
    report = score_corpus(gold, pred)
    assert [report.der[v.name] for v in VARIANTS] == pytest.approx(der, abs=0.035)
