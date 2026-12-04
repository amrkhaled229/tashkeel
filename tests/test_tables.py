from __future__ import annotations

from pathlib import Path

import pytest

from tashkeel.config import load_data_config
from tashkeel.metrics import score_corpus
from tashkeel.reports import tables
from tashkeel.results import load_results, provenance, write_result


def test_results_round_trip_and_render(tmp_path: Path) -> None:
    report = score_corpus(["كَتَبَ وَلَدٌ"], ["كَتِبَ وَلَدُ"])
    write_result(
        system="r9_example",
        label="R9 · example",
        test_set="fadel_test",
        style="CA",
        report=report,
        meta=provenance({}, {}),
        results_dir=tmp_path,
    )
    (loaded,) = load_results("fadel_test", tmp_path)
    assert loaded["der"]["ce_incl"] == 33.3333
    assert (tmp_path / "fadel_test" / "r9_example.lines.csv").read_text().count("\n") == 2

    section = tables.render(load_data_config(), tmp_path)
    assert "| R9 · example | 33.33 | 100.00 | 25.00 | 50.00 | 100.0% |" in section


def test_readme_section_is_replaced_between_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{tables.START}\nold\n{tables.END}\noutro\n", encoding="utf-8")
    monkeypatch.setattr(tables, "render", lambda: "new\n")
    assert not tables.update_readme(readme, check=True)
    tables.update_readme(readme)
    assert readme.read_text() == f"intro\n{tables.START}\nnew\n{tables.END}\noutro\n"
    assert tables.update_readme(readme, check=True)


def test_missing_markers_raise(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text("no markers\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain"):
        tables.update_readme(readme)
