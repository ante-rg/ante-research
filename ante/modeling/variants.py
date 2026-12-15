"""Input columns of the descriptive model variants.

`docs/model-variants.md` defines the variants. Each is a subset of the registered input columns,
in snapshot order, and changes nothing else about the two learned models.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ante.modeling import models as lm

F0_PREFIXES = ("feat__act__", "feat__f0__")  # the activity columns go with F0
F1_PREFIX = "feat__f1__"
# The hypotheses that are Supported (exploratory) on Training.
HYPOTHESES = ("H1", "H2", "H3", "H5")


@dataclass(frozen=True)
class Variant:
    """One variant: its id, its name in the report, and its registered number of columns."""

    key: str
    label: str
    n_columns: int


VARIANTS = (
    Variant("no_history", "No history length", 2134),
    Variant("f0", "F0 only", 1012),
    Variant("f1", "F1 only", 2580),
    Variant("hypothesis", "Hypothesis only", 1165),
)


def hypothesis_columns(feature_sets: Mapping, candidates: Sequence[str]) -> list[str]:
    """The union of the hypotheses' column sets, in `candidates` order.

    `feature_sets` is the parsed `docs/exploratory-hypothesis-tests-feature-sets.json`. Its
    sets must match their own counts, must not overlap, and must all be candidates.
    """
    sets = feature_sets["hypotheses"]
    if set(sets) != set(HYPOTHESES):
        raise ValueError(f"Expected the column sets of {HYPOTHESES}, got {sorted(sets)}")
    union: set[str] = set()
    for name in HYPOTHESES:
        columns = set(sets[name]["columns"])
        if not len(columns) == len(sets[name]["columns"]) == sets[name]["count"]:
            raise ValueError(f"{name}: the column list has duplicates or differs from its count")
        if union & columns:
            raise ValueError(f"{name} shares columns with another hypothesis")
        union |= columns
    if len(union) != feature_sets["total_distinct"]:
        raise ValueError("The union of the column sets differs from its recorded count")
    if unknown := union - set(candidates):
        raise ValueError(f"Columns that are not registered inputs: {sorted(unknown)[:5]}")
    return [c for c in candidates if c in union]


def variant_columns(key: str, candidates: Sequence[str], feature_sets: Mapping) -> list[str]:
    """One variant's input columns: a subset of `candidates`, in the same order."""
    if key == "no_history":
        columns = [c for c in candidates if lm.chg_group(c) == "other"]
    elif key == "f0":
        columns = [c for c in candidates if c.startswith(F0_PREFIXES)]
    elif key == "f1":
        columns = [c for c in candidates if c.startswith(F1_PREFIX)]
    elif key == "hypothesis":
        columns = hypothesis_columns(feature_sets, candidates)
    else:
        raise KeyError(f"Unknown variant {key!r}")
    return lm.check_feature_columns(columns, candidates)


def resolve_variants(candidates: Sequence[str], feature_sets: Mapping) -> dict[str, list[str]]:
    """Every variant's input columns, checked against the registered counts."""
    resolved = {}
    for variant in VARIANTS:
        columns = variant_columns(variant.key, candidates, feature_sets)
        if len(columns) != variant.n_columns:
            raise ValueError(
                f"{variant.label}: {len(columns)} columns, but {variant.n_columns} are registered"
            )
        resolved[variant.key] = columns
    return resolved
