"""DER, WER and text preservation for a whole test set.

Scoring is strict: words are aligned on their undiacritized forms with
:mod:`difflib`. A gold word with no identical predicted word counts every position
as wrong and the word as wrong; inserted words are ignored. When an output keeps the
input's letters, the result equals Fadel et al.'s script exactly (checked in
``tests/test_reproduce_fadel.py`` against :mod:`tashkeel.metrics.fadel_reference`).

Four variants are reported, in Fadel's column order: with/without case ending,
each including/excluding positions whose gold class is "no diacritic".
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, field

from tashkeel.arabic import NO_DIACRITIC, canonicalize, strip_diacritics
from tashkeel.metrics.fadel import Word, parse_line, skeleton


@dataclass(frozen=True, slots=True)
class Variant:
    case_ending: bool
    include_none: bool

    @property
    def name(self) -> str:
        return f"{'ce' if self.case_ending else 'noce'}_{'incl' if self.include_none else 'excl'}"


#: Fadel's column order.
VARIANTS: tuple[Variant, ...] = (
    Variant(case_ending=True, include_none=True),
    Variant(case_ending=False, include_none=True),
    Variant(case_ending=True, include_none=False),
    Variant(case_ending=False, include_none=False),
)


@dataclass(slots=True)
class LineScore:
    """Error counts for one line, one entry per variant in :data:`VARIANTS` order."""

    der_err: list[int] = field(default_factory=lambda: [0] * len(VARIANTS))
    der_tot: list[int] = field(default_factory=lambda: [0] * len(VARIANTS))
    wer_err: list[int] = field(default_factory=lambda: [0] * len(VARIANTS))
    wer_tot: list[int] = field(default_factory=lambda: [0] * len(VARIANTS))
    letters_preserved: bool = True
    exact_preserved: bool = True
    words: int = 0
    words_altered: int = 0


def _align(gold: list[Word], pred: list[Word]) -> list[Word | None]:
    """For each gold word, the predicted word with identical letters, or None."""
    gold_keys = [skeleton(w) for w in gold]
    pred_keys = [skeleton(w) for w in pred]
    if gold_keys == pred_keys:
        return list(pred)
    mapping: list[Word | None] = [None] * len(gold)
    matcher = difflib.SequenceMatcher(a=gold_keys, b=pred_keys, autojunk=False)
    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = pred[j1 + k]
    return mapping


def score_line(gold: str, pred: str, source: str | None = None) -> LineScore:
    """Score one output line against its gold line.

    ``source`` is the undiacritized text the system received; it defaults to the gold
    line with its diacritics removed.
    """
    gold_words = parse_line(gold)
    pred_words = parse_line(canonicalize(pred))
    aligned = _align(gold_words, pred_words)

    score = LineScore()
    score.letters_preserved = [skeleton(w) for w in gold_words] == [skeleton(w) for w in pred_words]
    if source is None:
        source = strip_diacritics(gold)
    score.exact_preserved = canonicalize(strip_diacritics(pred)) == canonicalize(source)

    for gw, pw in zip(gold_words, aligned, strict=True):
        if not gw:
            continue
        score.words += 1
        if pw is None:
            score.words_altered += 1
        for v_idx, variant in enumerate(VARIANTS):
            word_ok = pw is not None
            for i, g in enumerate(gw):
                skipped_ce = not variant.case_ending and g.case_ending
                skipped_none = not variant.include_none and g.klass == NO_DIACRITIC
                if skipped_ce or skipped_none:
                    continue  # skipped for DER, counted as correct for WER
                correct = pw is not None and pw[i].klass == g.klass
                score.der_tot[v_idx] += 1
                score.der_err[v_idx] += not correct
                word_ok = word_ok and correct
            score.wer_tot[v_idx] += 1
            score.wer_err[v_idx] += not word_ok
    return score


@dataclass(slots=True)
class Report:
    """Corpus-level scores. Rates are percentages, as in the papers."""

    n_lines: int
    der: dict[str, float]
    wer: dict[str, float]
    letters_preserved: float
    exact_preserved: float
    words_altered: float
    lines: list[LineScore]

    def headline(self) -> dict[str, float]:
        """The four headline numbers (including "no diacritic" positions)."""
        return {
            "der_ce": self.der["ce_incl"],
            "wer_ce": self.wer["ce_incl"],
            "der_noce": self.der["noce_incl"],
            "wer_noce": self.wer["noce_incl"],
        }


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den if den else 0.0


def score_corpus(
    golds: Sequence[str],
    preds: Sequence[str],
    sources: Sequence[str] | None = None,
) -> Report:
    if len(golds) != len(preds):
        raise ValueError(f"{len(golds)} gold lines but {len(preds)} predictions")
    if sources is not None and len(sources) != len(golds):
        raise ValueError(f"{len(golds)} gold lines but {len(sources)} source lines")
    lines = [
        score_line(g, p, None if sources is None else sources[i])
        for i, (g, p) in enumerate(zip(golds, preds, strict=True))
    ]
    der: dict[str, float] = {}
    wer: dict[str, float] = {}
    for v_idx, variant in enumerate(VARIANTS):
        der[variant.name] = _pct(
            sum(s.der_err[v_idx] for s in lines), sum(s.der_tot[v_idx] for s in lines)
        )
        wer[variant.name] = _pct(
            sum(s.wer_err[v_idx] for s in lines), sum(s.wer_tot[v_idx] for s in lines)
        )
    n = len(lines)
    return Report(
        n_lines=n,
        der=der,
        wer=wer,
        letters_preserved=_pct(sum(s.letters_preserved for s in lines), n),
        exact_preserved=_pct(sum(s.exact_preserved for s in lines), n),
        words_altered=_pct(sum(s.words_altered for s in lines), sum(s.words for s in lines)),
        lines=lines,
    )


def format_fadel_table(report: Report) -> str:
    """Render DER and WER the way Fadel's script prints them (rounded to 2 decimals)."""
    names = [v.name for v in VARIANTS]
    header = "|      | CE incl | no-CE incl | CE excl | no-CE excl |"
    rule = "|------|---------|------------|---------|------------|"
    rows = [
        f"| {metric} | " + " | ".join(f"{values[n]:.2f}" for n in names) + " |"
        for metric, values in (("DER ", report.der), ("WER ", report.wer))
    ]
    return "\n".join([header, rule, *rows])
