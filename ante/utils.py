"""Small helpers shared by the pipeline and the report generators."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["jsonable", "sha256_file", "utc_ns"]


def utc_ns(values) -> np.ndarray:
    """Timezone-aware timestamps as int64 nanoseconds since the epoch (UTC).

    Raises on naive or null timestamps, which would otherwise sort or compare silently wrong.
    """
    index = pd.DatetimeIndex(values)
    if index.size == 0:
        return np.zeros(0, dtype="int64")
    if index.tz is None:
        raise ValueError("Timestamps must be timezone-aware UTC")
    if index.isna().any():
        raise ValueError("Timestamps must not be null")
    return index.tz_convert("UTC").as_unit("ns").asi8


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    """SHA-256 of a file, read in blocks (safe for large Parquet files)."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(obj):
    """`obj` with NumPy and pandas scalars made JSON-safe; non-finite floats become null."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj
