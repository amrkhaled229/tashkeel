"""Shared fixtures. Tests marked ``data`` skip when the datasets are not downloaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from tashkeel.config import RAW_DIR, DataConfig, load_data_config


@pytest.fixture(scope="session")
def data_cfg() -> DataConfig:
    return load_data_config()


@pytest.fixture(scope="session")
def raw_dir(data_cfg: DataConfig) -> Path:
    missing = [
        f"{name}/{path}"
        for name, source in data_cfg.sources.items()
        for path, spec in source.files.items()
        if spec.subset == "eval" and not (RAW_DIR / name / path).exists()
    ]
    if missing:
        pytest.skip(f"datasets not downloaded ({len(missing)} files); run `make data`")
    return RAW_DIR
