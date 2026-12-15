"""Tests of the variants' column sets. Column names only; the real sets hold no player data."""

from copy import deepcopy
import json

import pytest

from ante.config import PROCESSED_DATA_DIR
from ante.modeling import models as lm
from ante.modeling import variants
from ante.modeling.train_variants import FEATURE_SETS

COLUMNS = [
    "feat__act__deposit_eur_7d",
    "feat__f0__deposit_count__last",
    "feat__f0__deposit_count__chg_7d",
    "feat__f0__deposit_count__chg_few_ref_7d",
    "feat__f1__REAL_loss_deposit_links__max_30d",
    "feat__f1__REAL_loss_deposit_links__chg_30d",
]


def feature_sets(**sets) -> dict:
    sets = {h: sets.get(h, []) for h in variants.HYPOTHESES}
    return {
        "hypotheses": {h: {"columns": c, "count": len(c)} for h, c in sets.items()},
        "total_distinct": sum(map(len, sets.values())),
    }


SETS = feature_sets(H1=[COLUMNS[5]], H2=[COLUMNS[1], COLUMNS[0]])


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("no_history", [0, 1, 4]),
        ("f0", [0, 1, 2, 3]),
        ("f1", [4, 5]),
        ("hypothesis", [0, 1, 5]),  # in snapshot order, not in the order of the sets
    ],
)
def test_variant_columns(key, expected):
    assert variants.variant_columns(key, COLUMNS, SETS) == [COLUMNS[i] for i in expected]


def test_unknown_variant_and_forbidden_column_are_refused():
    with pytest.raises(KeyError):
        variants.variant_columns("other", COLUMNS, SETS)
    with pytest.raises(lm.ForbiddenColumnError):
        variants.variant_columns("f0", [*COLUMNS, "feat__f0__net_id"], SETS)


def test_hypothesis_sets_are_validated():
    with pytest.raises(ValueError, match="shares columns"):
        variants.hypothesis_columns(feature_sets(H1=COLUMNS[:2], H2=COLUMNS[1:3]), COLUMNS)
    with pytest.raises(ValueError, match="not registered inputs"):
        variants.hypothesis_columns(feature_sets(H1=["feat__f1__new__last"]), COLUMNS)
    wrong_count, wrong_total, missing = deepcopy(SETS), deepcopy(SETS), deepcopy(SETS)
    wrong_count["hypotheses"]["H1"]["count"] = 2
    wrong_total["total_distinct"] = 4
    del missing["hypotheses"]["H5"]
    for sets, message in ((wrong_count, "count"), (wrong_total, "union"), (missing, "Expected")):
        with pytest.raises(ValueError, match=message):
            variants.hypothesis_columns(sets, COLUMNS)


def test_resolve_refuses_unregistered_counts():
    with pytest.raises(ValueError, match="are registered"):
        variants.resolve_variants(COLUMNS, SETS)


SIDECAR = PROCESSED_DATA_DIR / "snapshots_train_r7d.json"


@pytest.mark.skipif(not SIDECAR.exists(), reason="no snapshot sidecar")
def test_registered_sets():
    candidates = lm.sidecar_feature_columns(json.loads(SIDECAR.read_text()))
    sets = variants.resolve_variants(candidates, json.loads(FEATURE_SETS[0].read_text()))
    assert set(candidates) - set(sets["no_history"]) == {c for c in candidates if "__chg_" in c}
    assert sorted(sets["f0"] + sets["f1"]) == sorted(candidates)
    position = {c: i for i, c in enumerate(candidates)}
    for columns in sets.values():
        assert [position[c] for c in columns] == sorted(position[c] for c in columns)
