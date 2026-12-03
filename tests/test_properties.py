"""Property tests: invariants of the scorer on random diacritized text."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tashkeel.arabic import DIACRITICS, NO_DIACRITIC, strip_diacritics
from tashkeel.metrics import fadel_reference as ref
from tashkeel.metrics import parse_line, score_corpus

LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهويءآأؤإئةى"
MARKS = sorted(DIACRITICS)
NOISE = [" ", "  ", "، ", ". ", " 12 ", " «", "» ", " abc ", "؟ ", "\t"]

letters = st.lists(st.sampled_from(LETTERS), min_size=1, max_size=8)
marks = st.lists(st.sampled_from(MARKS), max_size=3).map("".join)


@st.composite
def diacritized_lines(draw: st.DrawFn) -> tuple[str, str]:
    """A gold line and a prediction with the same letters but random marks."""
    gold: list[str] = []
    pred: list[str] = []
    for i in range(draw(st.integers(min_value=1, max_value=6))):
        if i:
            sep = draw(st.sampled_from(NOISE))
            gold.append(sep)
            pred.append(sep)
        for letter in draw(letters):
            gold.append(letter + draw(marks))
            pred.append(letter + draw(marks))
    return "".join(gold), "".join(pred)


@settings(max_examples=300, deadline=None)
@given(diacritized_lines())
def test_strict_equals_reference_when_letters_are_kept(pair: tuple[str, str]) -> None:
    gold, pred = pair
    report = score_corpus([gold], [pred])
    der, wer = ref.table([gold], [pred])
    assert report.letters_preserved == 100.0
    assert [round(v, 2) for v in report.der.values()] == pytest.approx(der, abs=0.011)
    assert [round(v, 2) for v in report.wer.values()] == pytest.approx(wer, abs=0.011)


@settings(max_examples=200, deadline=None)
@given(diacritized_lines())
def test_gold_against_itself_is_perfect(pair: tuple[str, str]) -> None:
    gold, _ = pair
    report = score_corpus([gold], [gold])
    assert all(v == 0.0 for v in report.der.values())
    assert all(v == 0.0 for v in report.wer.values())
    assert report.exact_preserved == 100.0


@settings(max_examples=200, deadline=None)
@given(diacritized_lines())
def test_no_diacritics_der_is_share_of_marked_letters(pair: tuple[str, str]) -> None:
    gold, _ = pair
    positions = [p for word in parse_line(gold) for p in word]
    marked = sum(p.klass != NO_DIACRITIC for p in positions)
    report = score_corpus([gold], [strip_diacritics(gold)])
    assert report.der["ce_incl"] == pytest.approx(100 * marked / len(positions))
    assert report.exact_preserved == 100.0
