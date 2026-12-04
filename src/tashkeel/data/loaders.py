"""Load named splits as gold (diacritized) lines plus the undiacritized model inputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tashkeel.arabic import strip_diacritics
from tashkeel.config import RAW_DIR, DataConfig, load_data_config
from tashkeel.data.download import ChecksumError, sha256_of


class MissingDataError(FileNotFoundError):
    pass


@dataclass(frozen=True, slots=True)
class Split:
    name: str
    style: str  # "CA" or "MSA"
    gold: tuple[str, ...]  # diacritized reference lines
    sha256: str

    @property
    def inputs(self) -> tuple[str, ...]:
        """What a system receives: the gold lines with the 8 diacritics removed."""
        return tuple(strip_diacritics(line) for line in self.gold)

    def __len__(self) -> int:
        return len(self.gold)


def _read_lines(path: Path) -> list[str]:
    # Strip only the line terminator; inner spacing is part of the benchmark.
    return path.read_text(encoding="utf-8").splitlines()


def _clean(name: str, lines: list[str]) -> list[str]:
    if name.startswith("wikinews"):
        # WikiNews files start each topic with a "# <topic>" header line, which is
        # not part of the articles (7 headers in WikiNews-2014).
        return [line for line in lines if not line.startswith("#")]
    return lines


def load_split(
    name: str,
    cfg: DataConfig | None = None,
    raw_dir: Path = RAW_DIR,
    verify: bool = True,
) -> Split:
    cfg = cfg or load_data_config()
    if name not in cfg.splits:
        raise KeyError(f"unknown split {name!r}; known: {sorted(cfg.splits)}")
    path = cfg.split_path(name, raw_dir)
    if not path.exists():
        raise MissingDataError(f"{path} is missing; run `uv run tashkeel data download`")
    actual = sha256_of(path)
    expected = cfg.split_sha256(name)
    if verify and expected and expected != actual:
        raise ChecksumError(f"{path}: expected sha256 {expected}, got {actual}")
    lines = _clean(name, _read_lines(path))
    return Split(name=name, style=cfg.splits[name].style, gold=tuple(lines), sha256=actual)


def read_predictions(path: Path) -> list[str]:
    return _read_lines(path)
