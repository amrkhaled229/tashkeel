"""Download datasets from their original repositories at pinned commits.

Files are written under ``data/raw/<source>/<path>`` (git-ignored) and verified
against the SHA-256 recorded in ``configs/data.yaml``. Downloaded files are treated
as data only: they are read as UTF-8 text and never executed or unpickled.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tashkeel.config import DataConfig, FileSpec

RAW_URL = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
_TIMEOUT_S = 60


class ChecksumError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FileResult:
    source: str
    path: str
    local: Path
    sha256: str
    status: str  # "downloaded", "cached" or "unpinned"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tashkeel-data-downloader"})
    with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response, tmp.open("wb") as fh:
        while chunk := response.read(1 << 20):
            fh.write(chunk)
    tmp.replace(dest)


def _check(spec: FileSpec, local: Path, actual: str) -> str:
    if spec.sha256 in (None, "TODO"):
        return "unpinned"
    if actual != spec.sha256:
        raise ChecksumError(f"{local}: expected sha256 {spec.sha256}, got {actual}")
    return "ok"


def download(cfg: DataConfig, raw_dir: Path, subsets: set[str]) -> list[FileResult]:
    """Download every file whose subset is in ``subsets``; skip valid cached copies."""
    results: list[FileResult] = []
    for name, source in cfg.sources.items():
        for path, spec in source.files.items():
            if spec.subset not in subsets:
                continue
            local = raw_dir / name / path
            status = "cached"
            if not local.exists() or (
                spec.sha256 not in (None, "TODO") and sha256_of(local) != spec.sha256
            ):
                url = RAW_URL.format(repo=source.repo, commit=source.commit, path=path)
                _fetch(url, local)
                status = "downloaded"
            actual = sha256_of(local)
            if _check(spec, local, actual) == "unpinned":
                status = "unpinned"
            results.append(FileResult(name, path, local, actual, status))
    return results
