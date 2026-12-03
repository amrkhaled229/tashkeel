"""Hand-computed examples for Fadel's DER/WER, checked on both scorers."""

from __future__ import annotations

import pytest

from tashkeel.arabic import CLASS_NAMES
from tashkeel.metrics import clear_line, format_fadel_table, parse_line, score_corpus
from tashkeel.metrics import fadel_reference as ref

# DER and WER in Fadel's column order: CE incl, no-CE incl, CE excl, no-CE excl.
CASES = [
    pytest.param(
        # كَتَبَ (3 letters) + وَلَدٌ (3 letters). Errors: ت (kasra for fatha) and the
        # case ending of وَلَد (damma for dammatan).
        "كَتَبَ وَلَدٌ",
        "كَتِبَ وَلَدُ",
        [33.33, 25.0, 33.33, 25.0],
        [100.0, 50.0, 100.0, 50.0],
        id="two-words",
    ),
    pytest.param(
        # 8 letters, two with gold "no diacritic" (the alifs). Errors: the case ending
        # of قَالَ, and the sukun of الْ. Without CE: 1/6. Excluding none: 2/6 and 1/4.
        "قَالَ الْوَلَدُ",
        "قَالِ الوَلَدُ",
        [25.0, 16.67, 33.33, 25.0],
        [100.0, 50.0, 100.0, 50.0],
        id="no-diacritic-positions",
    ),
    pytest.param(
        # Undiacritized output: every diacritized gold position is wrong.
        "عَلِمَ",
        "علم",
        [100.0, 100.0, 100.0, 100.0],
        [100.0, 100.0, 100.0, 100.0],
        id="no-output-diacritics",
    ),
    pytest.param(
        # Punctuation, digits and Latin text are not counted; shadda order is free.
        "«مُدَرِّسٌ» 3 abc!",
        "مُدَرّسٌ، ٣ xyz",
        [25.0, 33.33, 25.0, 33.33],
        [100.0, 100.0, 100.0, 100.0],
        id="noise-and-shadda",
    ),
    pytest.param(
        "مُدَرِّسٌ",
        "مُدَرِّسٌ",
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        id="perfect",
    ),
]


@pytest.mark.parametrize(("gold", "pred", "der", "wer"), CASES)
def test_known_examples(gold: str, pred: str, der: list[float], wer: list[float]) -> None:
    report = score_corpus([gold], [pred])
    assert [round(v, 2) for v in report.der.values()] == der
    assert [round(v, 2) for v in report.wer.values()] == wer
    assert ref.table([gold], [pred]) == (der, wer)


def test_shadda_mark_order_is_equivalent() -> None:
    assert score_corpus(["شَدَّ"], ["شَدَّ"]).der["ce_incl"] == 0.0


def test_clear_line() -> None:
    assert clear_line("  قَالَ:  «نَعَمْ»\n") == "قَالَ نَعَمْ"
    assert clear_line("abc 123") == ""
    # Marks that open a token are dropped; the original drops twice.
    assert clear_line("َك") == "ك"
    assert clear_line("ك ًٌٍ") == "ك ٍ"


def test_parse_line_positions() -> None:
    (word,) = parse_line("الْكِتَابُ")
    assert [p.letter for p in word] == list("الكتاب")
    assert [CLASS_NAMES[p.klass] for p in word] == [
        "none",
        "sukun",
        "kasra",
        "fatha",
        "none",
        "damma",
    ]
    assert [p.case_ending for p in word] == [False] * 5 + [True]


def test_format_fadel_table() -> None:
    table = format_fadel_table(score_corpus(["كَتَبَ وَلَدٌ"], ["كَتِبَ وَلَدُ"]))
    assert "| DER  | 33.33 | 25.00 | 33.33 | 25.00 |" in table
    assert "| WER  | 100.00 | 50.00 | 100.00 | 50.00 |" in table
