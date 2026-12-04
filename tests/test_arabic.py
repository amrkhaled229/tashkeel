from __future__ import annotations

import pytest

from tashkeel.arabic import (
    ARABIC_LETTERS,
    CLASS_NAMES,
    DAMMA,
    DIACRITICS,
    FATHA,
    KASRA,
    NO_DIACRITIC,
    NUM_CLASSES,
    SHADDA,
    SUKUN,
    TATWEEL,
    canonicalize,
    class_marks,
    diacritic_class,
    strip_diacritics,
)


def test_inventory_sizes() -> None:
    assert len(ARABIC_LETTERS) == 36
    assert len(DIACRITICS) == 8
    assert NUM_CLASSES == len(CLASS_NAMES) == 15
    assert TATWEEL not in ARABIC_LETTERS
    assert "ى" in ARABIC_LETTERS
    assert "ة" in ARABIC_LETTERS


@pytest.mark.parametrize(
    ("marks", "name"),
    [
        ("", "none"),
        (FATHA, "fatha"),
        (SUKUN, "sukun"),
        (SHADDA, "shadda"),
        (SHADDA + FATHA, "shadda+fatha"),
        (FATHA + SHADDA, "shadda+fatha"),  # order of a valid pair does not matter
        (DAMMA + KASRA, "damma"),  # invalid pair: first mark wins
        (SHADDA + KASRA + SUKUN, "shadda+kasra"),  # only the first two marks count
        (FATHA + SHADDA + DAMMA, "shadda+fatha"),
    ],
)
def test_diacritic_class(marks: str, name: str) -> None:
    assert CLASS_NAMES[diacritic_class(marks)] == name


def test_class_marks_round_trip() -> None:
    assert class_marks(NO_DIACRITIC) == ""
    for class_id in range(1, NUM_CLASSES):
        assert diacritic_class(class_marks(class_id)) == class_id


def test_strip_diacritics_removes_only_the_eight_marks() -> None:
    assert strip_diacritics("قَالَ: «الْوَلَدُ» 12!") == "قال: «الولد» 12!"
    assert strip_diacritics("كـتاب") == "كـتاب"  # tatweel is not a diacritic


def test_canonicalize() -> None:
    assert canonicalize("  كـــتاب \t الولد\n") == "كتاب الولد"
    # No Unicode normalization: stacked marks keep their order.
    assert canonicalize("بَّ") == "بَّ"
