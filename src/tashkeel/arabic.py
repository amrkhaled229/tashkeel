"""Arabic character inventory shared by metrics, models and baselines.

The letter set, the diacritic set and the class order replicate the constants of
Fadel et al. (2019), ``helpers/constants/*.pickle`` at commit e083579 of
https://github.com/AliOsm/arabic-text-diacritization, so that our DER/WER are
directly comparable with the published numbers on that benchmark.
"""

from __future__ import annotations

import re

FATHA = "َ"
FATHATAN = "ً"
DAMMA = "ُ"
DAMMATAN = "ٌ"
KASRA = "ِ"
KASRATAN = "ٍ"
SUKUN = "ْ"
SHADDA = "ّ"
TATWEEL = "ـ"

#: The 36 letters Fadel's metric counts: U+0621-U+063A and U+0641-U+064A.
ARABIC_LETTERS: frozenset[str] = frozenset(
    chr(cp) for cp in (*range(0x0621, 0x063B), *range(0x0641, 0x064B))
)

#: The 8 diacritic marks (Fadel's DIACRITICS_LIST).
DIACRITICS: frozenset[str] = frozenset(
    (FATHA, FATHATAN, KASRA, KASRATAN, DAMMA, DAMMATAN, SUKUN, SHADDA)
)

#: Diacritic classes in Fadel's CLASSES_LIST order. Class id = index + 1; 0 = no diacritic.
CLASSES: tuple[str, ...] = (
    FATHA,
    FATHATAN,
    DAMMA,
    DAMMATAN,
    KASRA,
    KASRATAN,
    SUKUN,
    SHADDA,
    SHADDA + FATHA,
    SHADDA + FATHATAN,
    SHADDA + DAMMA,
    SHADDA + DAMMATAN,
    SHADDA + KASRA,
    SHADDA + KASRATAN,
)
NO_DIACRITIC = 0
NUM_CLASSES = len(CLASSES) + 1  # 15, including "no diacritic"

CLASS_NAMES: tuple[str, ...] = (
    "none",
    "fatha",
    "fathatan",
    "damma",
    "dammatan",
    "kasra",
    "kasratan",
    "sukun",
    "shadda",
    "shadda+fatha",
    "shadda+fathatan",
    "shadda+damma",
    "shadda+dammatan",
    "shadda+kasra",
    "shadda+kasratan",
)

_CLASS_ID: dict[str, int] = {marks: i + 1 for i, marks in enumerate(CLASSES)}
_STRIP_TABLE = str.maketrans("", "", "".join(sorted(DIACRITICS)))
_WHITESPACE = re.compile(r"\s+")


def diacritic_class(marks: str) -> int:
    """Map the run of diacritics that follows a letter to a class id (Fadel's rules).

    Only the first two marks count. A pair is looked up as written, then reversed
    (so fatha+shadda equals shadda+fatha); an invalid pair falls back to its first mark.
    """
    if not marks:
        return NO_DIACRITIC
    if len(marks) == 1:
        return _CLASS_ID[marks]
    pair = marks[:2]
    return _CLASS_ID.get(pair) or _CLASS_ID.get(pair[::-1]) or _CLASS_ID[marks[0]]


def class_marks(class_id: int) -> str:
    """Inverse of :func:`diacritic_class` for canonical marks (shadda first)."""
    return "" if class_id == NO_DIACRITIC else CLASSES[class_id - 1]


def strip_diacritics(text: str) -> str:
    """Remove the 8 diacritic marks and nothing else (Fadel's ``remove_diacritics``)."""
    return text.translate(_STRIP_TABLE)


def canonicalize(text: str) -> str:
    """Light clean-up applied to every system output before scoring.

    Removes tatweel (which would otherwise split words when scoring) and collapses
    whitespace. It deliberately does *not* apply Unicode normalization, because NFC
    reorders stacked diacritics and would change which mark counts as "first".
    """
    return _WHITESPACE.sub(" ", text.replace(TATWEEL, "")).strip()


def is_arabic_letter(ch: str) -> bool:
    return ch in ARABIC_LETTERS
