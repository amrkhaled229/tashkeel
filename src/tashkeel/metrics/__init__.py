"""Diacritization metrics: Fadel-compatible DER/WER plus text preservation."""

from tashkeel.metrics.fadel import Position, Word, clear_line, parse_line, skeleton
from tashkeel.metrics.scoring import (
    VARIANTS,
    LineScore,
    Report,
    Variant,
    format_fadel_table,
    score_corpus,
    score_line,
)

__all__ = [
    "VARIANTS",
    "LineScore",
    "Position",
    "Report",
    "Variant",
    "Word",
    "clear_line",
    "format_fadel_table",
    "parse_line",
    "score_corpus",
    "score_line",
    "skeleton",
]
