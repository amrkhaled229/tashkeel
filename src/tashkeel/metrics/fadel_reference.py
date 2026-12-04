"""Line-for-line port of Fadel et al.'s ``calculate_der`` / ``calculate_wer``.

Source: https://github.com/AliOsm/arabic-text-diacritization/blob/e083579/helpers/diacritization_stat.py

Used only to check our scoring against the published tables. The original asserts
that lines and words have equal letter counts; here a mismatch truncates, as ``zip``
does, instead of stopping the run.

With the repository's output files this port reproduces every published DER and WER
for Shakkala, Farasa and MADAMIRA, and Mishkal's WER. Mishkal's published DER cannot
be reproduced exactly: its output drops the conjunction "و" from number words in 14
test lines, which the original script cannot score without failing its assert
(truncating gives 16.49 vs the published 16.09; our strict scorer gives 16.11).
Headline numbers never use this module.
"""

from __future__ import annotations

from collections.abc import Sequence

from tashkeel.arabic import ARABIC_LETTERS, DIACRITICS, diacritic_class
from tashkeel.metrics.fadel import clear_line

_EXCLUDED = -1


def _classes(text: str, case_ending: bool) -> list[int]:
    """Fadel's ``get_diacritics_classes`` (style "Fadel") on already-cleaned text."""
    out: list[int] = []
    n = len(text)
    for idx, ch in enumerate(text):
        if ch not in ARABIC_LETTERS:
            continue
        j = idx + 1
        while j < n and text[j] in DIACRITICS:
            j += 1
        if not case_ending and (j >= n or text[j].isspace()):
            out.append(_EXCLUDED)
            continue
        out.append(diacritic_class(text[idx + 1 : j]))
    return out


def der(golds: Sequence[str], preds: Sequence[str], case_ending: bool, no_diacritic: bool) -> float:
    equal = not_equal = 0
    for gold, pred in zip(golds, preds, strict=True):
        g_cls = _classes(clear_line(gold), case_ending)
        p_cls = _classes(clear_line(pred), case_ending)
        for g, p in zip(g_cls, p_cls, strict=False):
            if not no_diacritic and g == 0:
                continue
            if g == _EXCLUDED and p == _EXCLUDED:
                continue
            equal += g == p
            not_equal += g != p
    return round(not_equal / max(1, equal + not_equal) * 100, 2)


def wer(golds: Sequence[str], preds: Sequence[str], case_ending: bool, no_diacritic: bool) -> float:
    equal = not_equal = 0
    for gold, pred in zip(golds, preds, strict=True):
        for g_word, p_word in zip(clear_line(gold).split(), clear_line(pred).split(), strict=False):
            g_cls = _classes(g_word, case_ending)
            p_cls = _classes(p_word, case_ending)
            if not g_cls:
                continue
            equal_classes = 0
            for g, p in zip(g_cls, p_cls, strict=False):
                if not no_diacritic and g == 0:
                    equal_classes += 1
                    continue
                equal_classes += g == p
            equal += equal_classes == len(g_cls)
            not_equal += equal_classes != len(g_cls)
    return round(not_equal / max(1, equal + not_equal) * 100, 2)


def table(golds: Sequence[str], preds: Sequence[str]) -> tuple[list[float], list[float]]:
    """DER and WER in Fadel's column order (CE incl, no-CE incl, CE excl, no-CE excl)."""
    order = [(True, True), (False, True), (True, False), (False, False)]
    return (
        [der(golds, preds, ce, nd) for ce, nd in order],
        [wer(golds, preds, ce, nd) for ce, nd in order],
    )
