"""Helpers shared by the report generators: Markdown assembly, formatting, and private output."""

from __future__ import annotations

from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

from ante.config import PROJ_ROOT
from ante.ml_release import git_state
from ante.snapshots import write_private_text

__all__ = [
    "Markdown",
    "jsonable",
    "md_table",
    "package_versions",
    "pct",
    "private_dir",
    "provenance",
    "relative_link",
    "sha256_file",
    "write_private_json",
    "write_private_text",
    "write_public_text",
]

PUBLIC_MODE = 0o644  # reports and figures hold aggregates only
N_BOOT = 2000  # account resamples for every bootstrap interval in the reports


# --------------------------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------------------------


def pct(x: float | None, digits: int = 1) -> str:
    """A share as a percentage, or `n/a` when it is missing."""
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


def md_table(frame: pd.DataFrame, align: str | None = None) -> str:
    """A Markdown table of `frame`'s columns and rows.

    `align` holds one letter per column (`l` or `r`). By default, numeric columns are
    right-aligned and the others left-aligned.
    """
    cols = list(frame.columns)
    if align is None:
        align = "".join("r" if pd.api.types.is_numeric_dtype(frame[c]) else "l" for c in cols)
    if len(align) != len(cols):
        raise ValueError(f"align has {len(align)} letters for {len(cols)} columns")

    def cell(v) -> str:
        return str(v).replace("|", "\\|")  # a bare pipe would split the cell

    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(map(cell, cols)) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(False)]
    return "\n".join(lines)


def relative_link(target: Path, report: Path) -> str:
    """`target` as a link relative to the folder of the report that links to it."""
    return Path(os.path.relpath(Path(target).resolve(), Path(report).resolve().parent)).as_posix()


class Markdown:
    """A Markdown document built block by block, with one blank line between blocks."""

    def __init__(self) -> None:
        self._blocks: list[str] = []

    def heading(self, text: str, level: int = 2) -> None:
        self._blocks.append(f"{'#' * level} {text}")

    def paragraph(self, *parts: str) -> None:
        """One paragraph; the parts are joined with no separator."""
        self._blocks.append("".join(parts))

    def bullets(self, items) -> None:
        self._blocks.append("\n".join(f"- {item}" for item in items))

    def table(self, frame: pd.DataFrame, align: str | None = None) -> None:
        self._blocks.append(md_table(frame, align))

    def image(self, alt: str, link: str) -> None:
        self._blocks.append(f"![{alt}]({link})")

    def raw(self, text: str) -> None:
        self._blocks.append(text)

    def text(self) -> str:
        return "\n\n".join(self._blocks) + "\n"


# --------------------------------------------------------------------------------------------
# Output and provenance
# --------------------------------------------------------------------------------------------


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


def sha256_file(path: Path, block: int = 1 << 24) -> str:
    """SHA-256 of a file, read in blocks (safe for large Parquet files)."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def private_dir(path: Path) -> Path:
    """Create `path` (mode 700) for outputs that may hold row-level data."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_private_json(path: Path, payload) -> None:
    """Write `payload` as JSON with mode 600 (non-finite floats become null)."""
    write_private_text(path, json.dumps(jsonable(payload), indent=2, allow_nan=False) + "\n")


def write_public_text(path: Path, text: str) -> None:
    """Write an aggregate-only report with mode 644."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.chmod(path, PUBLIC_MODE)


def package_versions(names) -> dict:
    """Python, platform, and the installed version of each package in `names`."""
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def provenance(code_files, packages=()) -> dict:
    """Git state, the SHA-256 of each code file (relative to the project root), and packages."""
    return {
        "git": git_state(PROJ_ROOT),
        "sha256": {str(f): sha256_file(PROJ_ROOT / f) for f in code_files},
        "packages": package_versions(packages),
    }
