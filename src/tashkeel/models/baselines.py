"""Trivial baselines.

R0 returns the input with no diacritics. R1 gives every word the diacritized form it
had most often in the training data, and leaves unseen words bare.

Both keep the input text exactly: only diacritics are added, never letters, spaces or
punctuation.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Protocol

from tashkeel.arabic import ARABIC_LETTERS, DIACRITICS, strip_diacritics

_TOKENS = re.compile(r"(\s+)")


class Diacritizer(Protocol):
    name: str

    def predict(self, lines: Sequence[str]) -> list[str]: ...


def _core_span(token: str) -> tuple[int, int] | None:
    """Start and end of the token's Arabic part: first letter to last letter plus marks."""
    starts = [i for i, ch in enumerate(token) if ch in ARABIC_LETTERS]
    if not starts:
        return None
    end = starts[-1] + 1
    while end < len(token) and token[end] in DIACRITICS:
        end += 1
    return starts[0], end


class NoDiacritics:
    """R0: the floor. DER equals the share of letters that carry a diacritic."""

    name = "r0_no_diacritics"

    def predict(self, lines: Sequence[str]) -> list[str]:
        return [strip_diacritics(line) for line in lines]


class MostFrequentWord:
    """R1: most frequent diacritized form of each word in the training data."""

    name = "r1_most_frequent_word"

    def __init__(self) -> None:
        self.table: dict[str, str] = {}

    def fit(self, gold_lines: Iterable[str]) -> MostFrequentWord:
        counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        for line in gold_lines:
            for token in line.split():
                span = _core_span(token)
                if span is None:
                    continue
                core = token[span[0] : span[1]]
                counts[strip_diacritics(core)][core] += 1
        # Ties go to the form seen first, so the table is deterministic.
        self.table = {key: forms.most_common(1)[0][0] for key, forms in counts.items()}
        return self

    def _word(self, token: str) -> str:
        token = strip_diacritics(token)
        span = _core_span(token)
        if span is None:
            return token
        start, end = span
        core = token[start:end]
        return token[:start] + self.table.get(core, core) + token[end:]

    def predict(self, lines: Sequence[str]) -> list[str]:
        return ["".join(self._word(part) for part in _TOKENS.split(line)) for line in lines]
