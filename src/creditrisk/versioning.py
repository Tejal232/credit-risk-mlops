"""DVC-based data versioning helpers.

Working already:
- sha256_file: content hash used for manifest checks and registry artifact ids.
- checksum_manifest: build/compare a {path: hash} manifest deterministically.

What to implement (week 1):
- dvc_init_local_remote / dvc_add(path): wrap `dvc` CLI via subprocess so a
  dataset snapshot = (git commit, dvc rev, manifest). Keep the CLI boundary
  here so nothing else in the codebase shells out.
- current_dvc_rev(): parse `dvc data status --json` output for MLflow logging.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

CHUNK = 1 << 20  # 1 MiB streaming chunks; loan CSVs are multi-GB.


def sha256_file(path: Path) -> str:
    """Hex sha256 of one file, streamed (does not load the file into RAM)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def checksum_manifest(root: Path, suffixes: tuple[str, ...] = (".csv", ".parquet")) -> dict[str, str]:
    """Sorted manifest {relative_posix_path: sha256} over `root`.

    Sorted order makes two manifests comparable with == and diffable in logs.
    Empty directories yield {}; missing root raises FileNotFoundError.
    """
    if not root.exists():
        raise FileNotFoundError(f"no such data root: {root}")
    entries: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in suffixes:
            entries[p.relative_to(root).as_posix()] = sha256_file(p)
    return entries


def manifest_diff(before: dict[str, str], after: dict[str, str]) -> dict[str, list[str]]:
    """Classify changes between two manifests: added / removed / modified."""
    return {
        "added": sorted(set(after) - set(before)),
        "removed": sorted(set(before) - set(after)),
        "modified": sorted(k for k in set(before) & set(after) if before[k] != after[k]),
    }
