"""Parquet storage with a JSON provenance sidecar next to every dataset."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(parquet_path: Path) -> Path:
    return parquet_path.with_suffix(parquet_path.suffix + ".meta.json")


def save_dataset(
    df: pd.DataFrame, path: Path, metadata: dict[str, Any] | None = None
) -> Path:
    """Write ``df`` to Parquet and a sidecar file with rows, columns, hash and timestamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")

    record = {
        "file": path.name,
        "rows": len(df),
        "columns": [str(c) for c in df.columns],
        "index_start": str(df.index.min()) if len(df) else None,
        "index_end": str(df.index.max()) if len(df) else None,
        "sha256": _sha256(path),
        "written_at_utc": datetime.now(UTC).isoformat(),
        **(metadata or {}),
    }
    sidecar_path(path).write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_dataset(path: Path, verify: bool = True) -> pd.DataFrame:
    """Read a Parquet dataset. With ``verify`` the stored SHA-256 must match the file."""
    path = Path(path)
    if verify and sidecar_path(path).exists():
        expected = json.loads(sidecar_path(path).read_text(encoding="utf-8"))["sha256"]
        if _sha256(path) != expected:
            raise ValueError(f"Checksum mismatch for {path}: file changed after it was written")
    return pd.read_parquet(path, engine="pyarrow")
