"""Typed access to the YAML configs in ``configs/``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

# Editable installs resolve to the repo; elsewhere (e.g. Kaggle) set TASHKEEL_ROOT.
REPO_ROOT = Path(os.environ.get("TASHKEEL_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = REPO_ROOT / "results"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FileSpec(_Strict):
    sha256: str | None = None
    subset: Literal["train", "eval"] = "eval"


class Source(_Strict):
    repo: str
    commit: str
    terms: str
    cite: str
    files: dict[str, FileSpec]


class Split(_Strict):
    source: str
    path: str
    style: Literal["CA", "MSA", "DA"]


class DataConfig(_Strict):
    sources: dict[str, Source]
    splits: dict[str, Split]
    test_sets: list[str]

    def split_path(self, split: str, raw_dir: Path = RAW_DIR) -> Path:
        spec = self.splits[split]
        return raw_dir / spec.source / spec.path

    def split_sha256(self, split: str) -> str | None:
        spec = self.splits[split]
        return self.sources[spec.source].files[spec.path].sha256


def load_data_config(path: Path = CONFIG_DIR / "data.yaml") -> DataConfig:
    with path.open(encoding="utf-8") as fh:
        return DataConfig.model_validate(yaml.safe_load(fh))
