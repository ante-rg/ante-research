"""Tests for the reasons behind a score, on synthetic data only."""

import re

import numpy as np
import pytest

from ante import reasons as R

STATS = ["last", "mean_7d", "max_14d", "chg_30d", "chg_few_ref_7d", "ndef_14d"]
DIRECTIONS_VALUES = [5.0, -5.0, 0.0, float("nan"), 1.0]
REF = R.Reference(median=1.0, below=0.4, above=0.4)
REF_Q = R.Reference(median=1.0, below=0.4, above=0.4, low=0.2, high=4.0)

# Forbidden concepts as whole words; "average" must not match "age".
FORBIDDEN_WORDS = re.compile(
    r"\b(project|brand|operator|casino|net_id|currency|currencies|date|calendar|week|weekly"
    r"|month|year|tenure|age|aged|account|registration|signup|sign-up|new player|first session"
    r"|first event|since first|old|identifier|split|self-exclu\w*|label)\b",
    flags=re.IGNORECASE,
)


def all_template_columns() -> list[str]:
    cols = []
    for base in R.TEMPLATES:
        for fund in ("REAL_", "BONUS_", ""):
            for stat in STATS:
                cols.append(f"feat__f1__{fund}{base}__{stat}")
    cols += [
        "feat__act__hours_since_last_session",
        "feat__act__deposit_eur_7d",
        "feat__act__n_rounds_30d",
        "feat__act__n_sessions_14d",
    ]
    return cols


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "feat__f0__REAL_mean_stake_eur__mean_30d",
            ("f0", "REAL", "mean_stake_eur", "mean", 30),
        ),
        (
            "feat__f0__deposit_count__chg_few_ref_7d",
            ("f0", None, "deposit_count", "chg_few_ref", 7),
        ),
        ("feat__f1__BONUS_loss_runs__last", ("f1", "BONUS", "loss_runs", "last", None)),
        ("feat__f1__MIXED_win_triggers__ndef_14d", ("f1", "MIXED", "win_triggers", "ndef", 14)),
        ("feat__act__deposit_eur_14d", ("act", None, "deposit_eur", "act", 14)),
        (
            "feat__act__hours_since_last_session",
            ("act", None, "hours_since_last_session", "act", None),
        ),
    ],
)
def test_parse_input(name, expected):
    c = R.parse_input(name)
    assert (c.group, c.funding, c.base, c.stat, c.window) == expected


def test_stat_kind_and_family():
    assert R.parse_input("feat__f0__x__chg_7d").stat_kind == "chg"
    assert R.parse_input("feat__f0__x__chg_few_ref_7d").stat_kind == "chg_few_ref"
    assert R.parse_input("feat__f0__x__max_7d").stat_kind == "level"
    assert R.parse_input("feat__act__n_rounds_7d").family == "Activity"


def test_every_template_formats_and_avoids_forbidden_concepts():
    for name in all_template_columns():
        col = R.parse_input(name)
        for value in [*DIRECTIONS_VALUES, 9.0, 0.1]:
            for ref in (REF, REF_Q):
                code, text = R.reason_text(col, value, ref)
                assert "{" not in text and "}" not in text, text
                # "weekly scoring time" names when the score is computed, not a calendar week.
                checked = text.replace(R.AT_SCORING_TIME, "")
                assert not FORBIDDEN_WORDS.search(checked), text
                assert "most players" not in text and "No measurable" not in text
                assert "real-money money" not in text and "Less losses" not in text
                assert code.startswith(name.removeprefix("feat__") + ":")
                assert text[0].isupper()


def test_chg_few_ref_states_the_count_of_earlier_sessions():
    col = R.parse_input("feat__f0__REAL_std_stake_sample_eur__chg_few_ref_30d")
    _, text = R.reason_text(col, 1.0)
    assert text == (
        "Fewer than 5 earlier sessions where the variation in real-money stake sizes could be"
        " measured, to compare with (before the last 30 days)"
    )
    _, text0 = R.reason_text(col, 0.0)
    assert text0.startswith("At least 5 earlier sessions where the variation")
    assert R.MIN_REFERENCE_SESSIONS == 5


def test_min_reference_sessions_matches_the_snapshot_config():
    from ante.snapshots import SnapshotConfig

    assert SnapshotConfig().min_reference_sessions == R.MIN_REFERENCE_SESSIONS


def test_null_change_does_not_claim_the_value_was_unmeasured():
    # A null chg can mean only the earlier baseline is missing; the deposits were measured.
    col = R.parse_input("feat__f0__deposit_count__chg_30d")
    code, text = R.reason_text(col, float("nan"))
    assert code.endswith(":null")
    assert text == (
        "No comparison with this player's earlier sessions for the deposits"
        " (per session, last 30 days)"
    )
    col = R.parse_input("feat__f0__REAL_mean_stake_eur__chg_7d")
    assert "No real-money rounds" not in R.reason_text(col, float("nan"))[1]


def test_missing_stakes_read_as_no_rounds_played():
    for stat in ("mean_30d", "last", "max_7d"):
        col = R.parse_input(f"feat__f0__REAL_mean_stake_eur__{stat}")
        assert R.reason_text(col, float("nan"), REF)[1].startswith("No real-money rounds played (")
    col = R.parse_input("feat__f0__REAL_mean_stake_eur__mean_30d")
    assert R.reason_text(col, float("nan"), REF)[1] == "No real-money rounds played (last 30 days)"


def test_directions():
    level = R.parse_input("feat__f0__deposit_count__mean_7d")
    assert R.direction(level, 3.0, REF) == "high"
    assert R.direction(level, 0.5, REF) == "low"
    assert R.direction(level, float("nan"), REF) == "null"
    # At the median the value is typical, whichever side has more Training mass.
    assert R.direction(level, 1.0, R.Reference(1.0, 0.0, 0.6)) == "typical"
    assert R.direction(level, 1.0, R.Reference(1.0, 0.6, 0.0)) == "typical"
    chg = R.parse_input("feat__f0__deposit_count__chg_7d")
    assert R.direction(chg, 0.2, REF) == "high"
    assert R.direction(chg, -0.2, REF) == "low"
    assert R.direction(chg, 0.0, REF) == "same"


def test_sentences():
    col = R.parse_input("feat__f0__deposit_count__chg_7d")
    assert R.reason_text(col, 2.0)[1] == (
        "More deposits than in this player's earlier sessions (per session, last 7 days)"
    )
    col = R.parse_input("feat__f0__REAL_mean_stake_eur__mean_30d")
    assert R.reason_text(col, 2.0, REF_Q)[1] == (
        "Higher average real-money stake than typical (average per session, last 30 days)"
    )
    assert R.reason_text(col, 9.0, REF_Q)[1] == (
        "Much higher average real-money stake than typical (average per session, last 30 days)"
    )
    assert R.reason_text(col, 1.0, REF_Q)[1] == (
        "Typical average real-money stake for players (average per session, last 30 days)"
    )
    col = R.parse_input("feat__act__hours_since_last_session")
    assert R.reason_text(col, 0.1, REF_Q)[1] == (
        "Much shorter time since the last session than typical (at the weekly scoring time)"
    )
    col = R.parse_input("feat__f1__REAL_deposit_after_loss_mean_observed_loss_eur__max_14d")
    assert R.reason_text(col, 0.5, REF_Q)[1] == (
        "Smaller amount lost on real-money rounds before a deposit than typical"
        " (highest session, last 14 days)"
    )
    col = R.parse_input("feat__f1__REAL_loss_deposit_links__ndef_14d")
    assert R.reason_text(col, 3.0, REF_Q)[1] == (
        "More sessions where the deposits during a real-money losing run could be measured than"
        " typical (last 14 days)"
    )
    assert R.reason_text(col, 1.0, REF_Q)[1].startswith("Typical number of sessions where")
    col = R.parse_input("feat__f1__REAL_observed_run_losses_eur__mean_7d")
    assert R.reason_text(col, 0.5, REF_Q)[1].startswith("Less money lost on real-money losing")


def test_much_only_beyond_the_reference_percentiles():
    col = R.parse_input("feat__f0__deposit_count__mean_7d")
    assert R.reason_text(col, 3.0, REF_Q)[1].startswith("More deposits than typical")
    assert R.reason_text(col, 5.0, REF_Q)[1].startswith("Many more deposits")
    assert R.reason_text(col, 0.5, REF_Q)[1].startswith("Fewer deposits")
    assert R.reason_text(col, 0.1, REF_Q)[1].startswith("Far fewer deposits")
    # Without known percentiles, never "much".
    assert R.reason_text(col, 50.0, REF)[1].startswith("More deposits")


def test_fallback_for_unknown_base():
    col = R.parse_input("feat__f1__REAL_some_new_feature_seconds__max_14d")
    code, text = R.reason_text(col, 3.0, REF)
    assert text == "Unusual some new feature (seconds) (highest session, last 14 days)"
    assert col.base not in R.TEMPLATES
    assert code == "f1__REAL_some_new_feature_seconds__max_14d:high"


def test_reference_table():
    x = np.array([[0, np.nan], [0, 1], [0, 2], [5, np.nan]], dtype="float32")
    refs = R.reference_table(x, ["a", "b"])
    assert refs["a"].median == 0.0 and refs["a"].below == 0.0 and refs["a"].above == 0.25
    assert refs["b"].median == 1.5 and refs["b"].below == 0.5 and refs["b"].above == 0.5


@pytest.fixture(scope="module")
def boosters():
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5)).astype("float32")
    x[rng.random(x.shape) < 0.1] = np.nan
    y = (np.nan_to_num(x[:, 0]) + 0.5 * np.nan_to_num(x[:, 1]) + rng.normal(size=400) > 1).astype(
        int
    )
    out = []
    for seed in (11, 22):
        params = {"objective": "binary", "verbosity": -1, "seed": seed, "num_leaves": 7}
        out.append(lgb.train(params, lgb.Dataset(x, y), num_boost_round=15))
    return out, x


def test_seed_contributions_add_up(boosters):
    models, x = boosters
    values, error = R.seed_contributions(models[0], x)
    assert values.shape == x.shape
    assert error < 1e-6
    # What is left after the contributions is the same expected value for every row.
    rest = models[0].predict(x, raw_score=True) - values.sum(axis=1)
    np.testing.assert_allclose(rest, rest[0], atol=1e-6)


def test_mean_contributions_is_mean_of_seeds(boosters):
    models, x = boosters
    phi, error = R.mean_contributions(models, x)
    np.testing.assert_allclose(phi, np.mean([R.seed_contributions(b, x)[0] for b in models], 0))
    assert error < 1e-6
    with pytest.raises(ValueError, match="inputs"):
        R.seed_contributions(models[0], x[:, :4])
    with pytest.raises(ValueError, match="No boosters"):
        R.mean_contributions([], x)


def test_row_reasons_top_positive_only():
    cols = [
        "feat__f0__deposit_count__mean_7d",
        "feat__f0__REAL_mean_stake_eur__max_30d",
        "feat__act__deposit_eur_7d",
        "feat__f1__REAL_loss_runs__chg_14d",
    ]
    phi = np.array([[0.3, 0.1, 0.5, 0.2], [-0.1, 0.4, -0.2, -0.3], [-1, -1, -1, -1.0]])
    x = np.array([[2, 1, 300, 1], [0, 9, 0, 0], [0, 0, 0, 0]], dtype="float64")
    raw = R.row_reasons(phi, x, cols, {c: REF for c in cols}, floor=0.0)
    assert [len(r) for r in raw] == [3, 1, 0]
    assert [r["weight"] for r in raw[0]] == [0.5, 0.3, 0.2]
    assert raw[0][0]["code"] == "act__deposit_eur_7d:high"
    assert set(raw[0][0]) == {"code", "text", "weight"}


def test_display_floor():
    cols = [
        "feat__f0__deposit_count__mean_7d",
        "feat__f0__REAL_mean_stake_eur__max_30d",
        "feat__act__deposit_eur_7d",
    ]
    phi = np.array([[0.3, 0.049, 0.05], [0.04, 0.01, 0.02], [-1, -1, -1.0], [0.2, 0.1, 0.06]])
    x = np.ones_like(phi)
    out = R.row_reasons(phi, x, cols, {c: REF for c in cols})
    assert R.DISPLAY_FLOOR == 0.05
    assert [r["weight"] for r in out[0]] == [0.3, 0.05]  # 0.049 is below the floor
    assert out[1] == [] and out[2] == []
    assert len(out[3]) == 3


def test_top_positive_is_stable_on_ties():
    order, positive = R.top_positive(np.array([[0.1, 0.1, 0.1, 0.0]]))
    assert order.tolist() == [[0, 1, 2]] and positive.all()


def test_row_reasons_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        R.row_reasons(np.zeros((2, 3)), np.zeros((2, 2)), ["a", "b"])
