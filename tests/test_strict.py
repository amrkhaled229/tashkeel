"""Strict scoring when an output changes, drops or inserts words."""

from __future__ import annotations

import pytest

from tashkeel.metrics import score_corpus, score_line

GOLD = "كَتَبَ الْوَلَدُ الدَّرْسَ"  # 3 + 5 + 5 = 13 letters


def test_missing_word_counts_all_wrong() -> None:
    report = score_corpus([GOLD], ["كَتَبَ الدَّرْسَ"])
    assert report.der["ce_incl"] == pytest.approx(100 * 5 / 13)
    assert report.wer["ce_incl"] == pytest.approx(100 / 3)
    assert report.letters_preserved == 0.0
    assert report.words_altered == pytest.approx(100 / 3)


def test_inserted_word_is_ignored_but_not_preserved() -> None:
    report = score_corpus([GOLD], ["كَتَبَ زَيْدٌ الْوَلَدُ الدَّرْسَ"])
    assert report.der["ce_incl"] == 0.0
    assert report.wer["ce_incl"] == 0.0
    assert report.letters_preserved == 0.0
    assert report.exact_preserved == 0.0
    assert report.words_altered == 0.0


def test_changed_letter_makes_the_whole_word_wrong() -> None:
    # كَتَمَ has the same marks on ك and ت, but the word changed: all 3 positions wrong.
    report = score_corpus(["كَتَبَ"], ["كَتَمَ"])
    assert report.der["ce_incl"] == 100.0
    assert report.words_altered == 100.0


def test_alignment_recovers_after_a_dropped_word() -> None:
    gold = "قَالَ " + GOLD
    pred = "قَالَ الْوَلَدُ الدَّرْسَ"  # drops كَتَبَ; the rest is perfect
    report = score_corpus([gold], [pred])
    assert report.der["ce_incl"] == pytest.approx(100 * 3 / 16)
    assert report.wer["ce_incl"] == 25.0


def test_preservation_uses_the_source_text() -> None:
    source = "قال: الولد."
    exact = score_line("قَالَ: الْوَلَدُ.", "قَالَ: الْوَلَدُ.", source)
    assert exact.letters_preserved
    assert exact.exact_preserved
    # Same letters, different punctuation: letters kept, exact text not.
    loose = score_line("قَالَ: الْوَلَدُ.", "قَالَ الْوَلَدُ", source)
    assert loose.letters_preserved
    assert not loose.exact_preserved


def test_tatweel_in_output_is_tolerated() -> None:
    line = score_line("كَتَبَ", "كَـتَبَ")
    assert line.letters_preserved
    assert line.der_err == [0, 0, 0, 0]


def test_line_count_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="2 gold lines but 1 predictions"):
        score_corpus(["أ", "ب"], ["أ"])
