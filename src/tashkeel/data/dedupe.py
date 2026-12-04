"""Overlap between training data and test sets (exact lines and word 8-grams).

Comparison is on undiacritized, cleaned text, so the same sentence with different
diacritics still counts as overlap.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

from tashkeel.arabic import strip_diacritics
from tashkeel.metrics.fadel import clear_line

NGRAM = 8


def _norm(line: str) -> str:
    return strip_diacritics(clear_line(line))


def _ngrams(words: Sequence[str], n: int) -> Iterable[int]:
    for i in range(len(words) - n + 1):
        yield hash(" ".join(words[i : i + n]))


@dataclass(frozen=True, slots=True)
class OverlapReport:
    test_set: str
    test_lines: int
    exact_duplicate_lines: int
    lines_sharing_an_ngram: int
    test_ngrams: int
    test_ngrams_in_train: int
    ngram: int = NGRAM

    def as_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["pct_lines_sharing_an_ngram"] = round(
            100 * self.lines_sharing_an_ngram / max(1, self.test_lines), 2
        )
        out["pct_ngrams_in_train"] = round(
            100 * self.test_ngrams_in_train / max(1, self.test_ngrams), 2
        )
        return out


class TrainIndex:
    def __init__(self, train_lines: Iterable[str], n: int = NGRAM) -> None:
        self.n = n
        self.lines: set[str] = set()
        self.ngrams: set[int] = set()
        for line in train_lines:
            norm = _norm(line)
            self.lines.add(norm)
            self.ngrams.update(_ngrams(norm.split(), n))

    def overlap(self, name: str, test_lines: Sequence[str]) -> OverlapReport:
        exact = shared = total = hits = 0
        for line in test_lines:
            norm = _norm(line)
            exact += norm in self.lines
            grams = list(_ngrams(norm.split(), self.n))
            found = sum(g in self.ngrams for g in grams)
            total += len(grams)
            hits += found
            shared += found > 0
        return OverlapReport(name, len(test_lines), exact, shared, total, hits, self.n)
