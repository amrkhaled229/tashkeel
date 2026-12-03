"""Exact port of the text handling in Fadel et al.'s ``helpers/diacritization_stat.py``.

Source: https://github.com/AliOsm/arabic-text-diacritization/blob/e083579/helpers/diacritization_stat.py

``clear_line`` and the class rules are reproduced as written. Per-letter classes are
computed once per word, which gives the same result as the original per-line scan
because after ``clear_line`` a line holds only letters, diacritics and single spaces.
"""

from __future__ import annotations

from dataclasses import dataclass

from tashkeel.arabic import ARABIC_LETTERS, DIACRITICS, diacritic_class

_KEEP = ARABIC_LETTERS | DIACRITICS | {" "}


@dataclass(frozen=True, slots=True)
class Position:
    """One counted position: an Arabic letter and the class of the marks after it."""

    letter: str
    klass: int
    case_ending: bool  # True for the last letter of a word


Word = tuple[Position, ...]


def clear_line(line: str) -> str:
    """Fadel's ``clear_line``.

    Every character that is not an Arabic letter, a diacritic or a space becomes a
    space, whitespace is collapsed, then diacritics that follow a space (or open the
    line) are dropped. The drop runs twice, as in the original.
    """
    line = " ".join("".join(ch if ch in _KEEP else " " for ch in line).split())
    for _ in range(2):
        line = "".join(
            ch
            for i, ch in enumerate(line)
            if ch not in DIACRITICS or (i > 0 and line[i - 1] != " ")
        )
    return line


def parse_word(token: str) -> Word:
    """Split one cleaned token into positions. Marks not after a letter are ignored."""
    letters: list[str] = []
    marks: list[str] = []
    for ch in token:
        if ch in ARABIC_LETTERS:
            letters.append(ch)
            marks.append("")
        elif ch in DIACRITICS and letters:
            marks[-1] += ch
    last = len(letters) - 1
    return tuple(
        Position(letter, diacritic_class(m), i == last)
        for i, (letter, m) in enumerate(zip(letters, marks, strict=True))
    )


def parse_line(line: str, *, clean: bool = True) -> list[Word]:
    """Clean a line (unless already clean) and split it into words of positions."""
    if clean:
        line = clear_line(line)
    return [parse_word(token) for token in line.split(" ") if token]


def skeleton(word: Word) -> str:
    """The word's letters without diacritics."""
    return "".join(p.letter for p in word)
