"""Tests for the cohort report on small synthetic data, with the disclosure paths checked
against an independent recovery attempt (exact rank tests or brute-force enumeration)."""

import json

import numpy as np
import pandas as pd
import pytest

from ante.cohort import present_part_small
from ante.disclosure import K_MIN, SUPPRESSED, small_label
from ante.reports import cohort as R

DAY = pd.Timedelta(days=1)
START = pd.Timestamp("2024-01-01T00:00:00Z")  # a Monday


# --------------------------------------------------------------------------------------------
# Independent recovery checks
# --------------------------------------------------------------------------------------------


def recoverable(published: np.ndarray, target: np.ndarray) -> bool:
    """True when `target` lies in the row space of `published` (exact rank test)."""
    published = np.atleast_2d(np.asarray(published, dtype=float))
    if published.size == 0:
        return not np.any(target)
    rank = np.linalg.matrix_rank(published)
    return np.linalg.matrix_rank(np.vstack([published, target])) == rank


def test_private_share_and_present_part_small():
    pid = np.repeat(np.arange(20), 3)
    mask = np.zeros(60, dtype=bool)
    mask[:6] = True  # 2 accounts
    assert np.isnan(R.private_share(mask, pid))
    mask[:30] = True  # 10 accounts on each side
    assert R.private_share(mask, pid) == pytest.approx(0.5)

    x = np.full((60, 2), np.nan)
    x[:6, 0] = 1.0  # non-null on 2 accounts
    x[:, 1] = 1.0
    assert present_part_small(x, pid).tolist() == [True, False]


# --------------------------------------------------------------------------------------------
# Synthetic snapshot rows
# --------------------------------------------------------------------------------------------


def synthetic_rows(seed: int = 0, n_never: int = 140, n_se: int = 30, weeks: int = 60):
    """Snapshot ids, flags, and labels, plus Common sessions, for a weekly cohort."""
    rng = np.random.default_rng(seed)
    cutoffs = pd.date_range(START, periods=weeks, freq="7D")
    data_end = cutoffs[-1] + 7 * DAY
    rows, sessions = [], []
    for a in range(n_never + n_se):
        pid = f"p{a:04d}"
        first = int(rng.integers(0, weeks - 8))
        active = cutoffs[first : first + int(rng.integers(2, 12))]
        activation = None
        if a >= n_never:  # SE: activation a few days after a late eligible cutoff
            activation = active[-1] + pd.Timedelta(hours=float(rng.uniform(2, 24 * 20)))
        sessions.append((pid, active[0] - 40 * DAY, active[0] - 39 * DAY))
        for c in active:
            end = c - pd.Timedelta(hours=float(rng.uniform(2, 150)))
            sessions.append((pid, end - pd.Timedelta(hours=1), end))
            lead = np.nan if activation is None else (activation - c) / DAY
            row = {"player_id": pid, "cutoff": c, "net_id": None, "days_to_first_se": lead}
            for h in (7, 14, 30):
                done = c + h * DAY <= data_end
                row[f"followup_complete_{h}d"] = done
                pos = activation is not None and activation <= c + h * DAY
                row[f"y_{h}"] = (1 if pos else 0) if done else None
            rows.append(row)
    frame = pd.DataFrame(rows)
    for h in (7, 14, 30):
        frame[f"y_{h}"] = frame[f"y_{h}"].astype("Int8")
    sess = pd.DataFrame(sessions, columns=["player_id", "start_utc", "last_activity_utc"])
    return frame, sess


CONFIG = {
    "cadence": "weekly",
    "closure_delay": "0 days 01:00:00",
    "recency_days": 7,
    "lookback_days": [7, 14, 30],
    "horizon_days": [7, 14, 30],
    "data_end": "2026-11-01T00:00:00+00:00",
    "reference_sessions": 20,
    "min_reference_sessions": 5,
}


def feature_frame(rows: pd.DataFrame, sess: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Feature columns in the snapshot layout, with a few planted coverage patterns."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    ends = sess.rename(columns={"last_activity_utc": "end_utc"})[["player_id", "end_utc"]]
    feats = {
        "feat__act__hours_since_last_session": rng.uniform(1.5, 160, n),
    }
    for w in CONFIG["lookback_days"]:
        feats[f"feat__act__n_sessions_{w}d"] = rng.integers(1, 4, n).astype(float)
        feats[f"feat__act__n_rounds_{w}d"] = rng.integers(1, 400, n).astype(float)
        feats[f"feat__act__deposit_eur_{w}d"] = np.round(rng.uniform(0, 900, n), 2)
    for base, conditional in (("f0__stake", False), ("f1__REAL_loss", True)):
        values = rng.normal(size=n)
        if conditional:
            values[rng.random(n) < 0.4] = np.nan
        feats[f"feat__{base}__last"] = values
        for w in CONFIG["lookback_days"]:
            hist = R.sessions_ended_by(rows, ends, pd.Timedelta(days=w))
            few = (hist < CONFIG["min_reference_sessions"]).astype(float)
            feats[f"feat__{base}__mean_{w}d"] = values + rng.normal(scale=0.1, size=n)
            feats[f"feat__{base}__max_{w}d"] = values + 1
            feats[f"feat__{base}__chg_{w}d"] = np.where(few == 1, np.nan, rng.normal(size=n))
            feats[f"feat__{base}__chg_few_ref_{w}d"] = few
            if conditional:
                feats[f"feat__{base}__ndef_{w}d"] = rng.integers(0, 3, n).astype(float)
    # A column observed on two accounts only, and one null on two accounts only.
    rare = np.full(n, np.nan)
    rare[rows["player_id"].isin(["p0000", "p0001"]).to_numpy()] = 1.0
    feats["feat__f1__rare__last"] = rare
    almost = rng.normal(size=n)
    almost[rows["player_id"].isin(["p0002", "p0003"]).to_numpy()] = np.nan
    feats["feat__f1__almost__last"] = almost
    feats["feat__f1__never__last"] = np.full(n, np.nan)
    return pd.DataFrame(feats)


def write_snapshot(tmp_path, seed: int = 0, n_se: int = 30):
    rows, sess = synthetic_rows(seed, n_se=n_se)
    feats = feature_frame(rows, sess, seed)
    table = pd.concat([rows, feats], axis=1)
    path = tmp_path / "data" / "snapshots_train_r7d.parquet"
    path.parent.mkdir(parents=True)
    table.to_parquet(path, index=False)
    meta = {
        "partition": "train",
        "rows": len(table),
        "accounts": int(table["player_id"].nunique()),
        "config": CONFIG,
        "provenance": {
            "build_finished_utc": "2026-01-01T00:00:00+00:00",
            "code": {
                "git": {"commit": "abc", "dirty": False},
                "sha256": {"snapshots.py": "s"},
            },
            "inputs": {"common_manifest_sha256": "m", "final_index_sha256": "f"},
        },
        "id_columns": ["player_id", "cutoff", "net_id"],
        "followup_columns": [f"followup_complete_{h}d" for h in (7, 14, 30)],
        "label_columns": ["days_to_first_se", "y_7", "y_14", "y_30"],
        "feature_columns": list(feats.columns),
        "conditional_base_features": ["f1__REAL_loss", "f1__almost", "f1__never", "f1__rare"],
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path, sess, meta


@pytest.fixture
def snapshot(tmp_path):
    return write_snapshot(tmp_path)


def test_load_base_derives_status_and_rejects_duplicate_rows(snapshot, tmp_path):
    path, _, meta = snapshot
    base = R.load_base(path, meta)
    se = base.groupby("player_id")["days_to_first_se"].agg(lambda s: s.notna().any())
    assert (base.groupby("player_id")["se_account"].first() == se).all()
    assert base["y_30"].dtype == bool

    table = pd.read_parquet(path)
    dup = pd.concat([table, table.iloc[:1]], ignore_index=True)
    dup_path = tmp_path / "dup.parquet"
    dup.to_parquet(dup_path, index=False)
    with pytest.raises(ValueError, match="more than one row"):
        R.load_base(dup_path, meta | {"rows": len(dup)})


# --------------------------------------------------------------------------------------------
# Calendar counts: no hidden cell recoverable from what the report publishes
# --------------------------------------------------------------------------------------------


def parse(cell: str) -> int | None:
    return None if cell in (small_label(), SUPPRESSED) else int(cell.replace(",", ""))


def published_status_rows(base, cal, bursts):
    """Everything the report publishes about rows by week and SE status, as atom vectors.

    Atoms are (week, status), in the order the test builds them itself.
    """
    weeks = cal.weeks
    n = 2 * len(weeks)
    se = base["se_account"].to_numpy(dtype=int)
    atom = weeks.get_indexer(base["cutoff"]) * 2 + se
    week_q = weeks.tz_localize(None).to_period("Q")

    def vec(week_mask, statuses):
        v = np.zeros(n)
        for w in np.flatnonzero(week_mask):
            for s in statuses:
                v[2 * w + s] = 1
        return v

    rows = []
    for w in range(len(weeks)):  # weekly figure
        for s in (0, 1):
            if not cal.week_hidden.iloc[w, s]:
                rows.append(vec(np.arange(len(weeks)) == w, [s]))
    table = cal.quarter_table.set_index("Quarter of cutoff")
    for q in cal.quarters:  # quarterly table
        in_q = week_q == q
        cells = {"Rows": [0, 1], "Non-SE rows": [0], "SE rows": [1]}
        for col, statuses in cells.items():
            if parse(table.loc[str(q), col]) is not None:
                rows.append(vec(in_q, statuses))
        if parse(table.loc[str(q), "Rows with 30-day follow-up"]) is not None:
            rows.append(vec(in_q & (weeks <= cal.last_full), [0, 1]))
    for y in cal.years:  # yearly SE line
        in_y = week_q.year == y
        if cal.year_se[y] is not None:
            rows.append(vec(in_y, [1]))
        if cal.year_rows[y] is not None:
            rows.append(vec(in_y, [0, 1]))
    every = np.ones(len(weeks), dtype=bool)
    rows += [vec(every, [0]), vec(every, [1])]  # totals in the text
    for c in bursts:  # burst table rows
        rows.append(vec(weeks == c, [0, 1]))
    accounts = [base.loc[atom == a, "player_id"].nunique() for a in range(n)]
    return np.array(rows), np.array(accounts)


def calendar_base(seed=0):
    rows, _sess = synthetic_rows(seed, n_never=160, n_se=25)
    for col in ("y_30", "y_7"):
        rows[col] = rows[col].eq(1).fillna(False).astype(bool)
    rows["followup_complete_30d"] = rows["followup_complete_30d"].astype(bool)
    se_ids = rows.loc[rows["days_to_first_se"].notna(), "player_id"].unique()
    rows["se_account"] = rows["player_id"].isin(se_ids)
    naive = rows["cutoff"].dt.tz_localize(None)
    rows["month"] = naive.dt.to_period("M")
    rows["quarter"] = naive.dt.to_period("Q")
    return rows


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_calendar_counts_leave_no_small_week_recoverable(seed):
    base = calendar_base(seed)
    per_week = base.groupby("cutoff").size()
    bursts = pd.DatetimeIndex(per_week.nlargest(2).index)
    cal = R.calendar_counts(base, bursts)
    published, accounts = published_status_rows(base, cal, bursts)
    keep = accounts > 0
    published = published[:, keep]

    small = np.flatnonzero((accounts[keep] > 0) & (accounts[keep] < K_MIN))
    assert len(small), "the synthetic data should have small weekly cells"
    for a in small:
        target = np.zeros(keep.sum())
        target[a] = 1
        assert not recoverable(published, target)
    # Every small cell is hidden, in the figure and the table alike.
    hidden = cal.week_hidden.to_numpy()
    counts = cal.week_counts.to_numpy()
    assert hidden[(counts > 0) & (counts < K_MIN)].all()


def test_calendar_quarter_rows_relation_is_protected():
    base = calendar_base(0)
    cal = R.calendar_counts(base, pd.DatetimeIndex([]))
    table = cal.quarter_table
    for _, row in table.iterrows():
        cells = [parse(row[c]) for c in ("Rows", "Non-SE rows", "SE rows")]
        assert sum(c is None for c in cells) != 1, "one hidden cell of Rows = Non-SE + SE"


def test_label_system_months_and_quarters():
    base = calendar_base(1)
    cal = R.calendar_counts(base, pd.DatetimeIndex([]))
    months, hidden = cal.months, cal.month_hidden.to_numpy()
    pos = base[base["y_30"]]
    acc = pos.groupby("month")["player_id"].nunique().reindex(months, fill_value=0)
    assert hidden[(acc > 0) & (acc < K_MIN)].all()
    table = cal.quarter_table.set_index("Quarter of cutoff")
    q_of = months.asfreq("Q")
    for q in cal.quarters:
        shown = parse(table.loc[str(q), "y_30 = 1 rows"])
        in_q = hidden[q_of == q]
        if shown is not None:
            assert in_q.sum() != 1, "a quarter total with one hidden month gives it away"


# --------------------------------------------------------------------------------------------
# Catchable cases
# --------------------------------------------------------------------------------------------


def case_rows(leads_by_case: list[list[float]], incomplete: set[int] = frozenset()):
    """Rows of SE accounts with the given leads (days before activation)."""
    rows = []
    for i, leads in enumerate(leads_by_case):
        for lead in leads:
            rows.append(
                {
                    "player_id": f"c{i:03d}",
                    "days_to_first_se": lead,
                    "followup_complete_30d": i not in incomplete,
                }
            )
    return pd.DataFrame(rows)


def test_case_counts_hide_small_bins_and_their_cumulative_neighbors():
    rng = np.random.default_rng(0)
    leads = []
    for low, high, n in (
        (0.5, 6.5, 40),
        (7.5, 13, 20),
        (14.5, 20, 2),
        (21.5, 27, 15),
        (28.5, 30, 8),
    ):
        leads += [[float(rng.uniform(low, high))] for _ in range(n)]
    c = R.case_counts(case_rows(leads))
    assert "bin [14, 21)" not in c.published
    assert {"A", "B"} <= c.published

    # Rebuild what the reader sees from the published numbers only.
    bins = np.array([40, 20, 2, 15, 8])
    names = [f"bin {label}" for label in c.lead_labels]
    rows = [np.ones(5), np.r_[0, 1, 1, 1, 1]]
    rows += [np.eye(5)[i] for i, n in enumerate(names) if n in c.published]
    rows += [
        (np.arange(5) >= i).astype(float)
        for i in range(2, 5)
        if R.cumulative_name(i) in c.published
    ]
    rows.append(np.ones(5))  # one counted cutoff each: the y_30 total is the case count
    assert not recoverable(np.array(rows), np.eye(5)[2])
    assert c.values["A"] == bins.sum()


def test_case_counts_guard_without_follow_up_differences():
    # Two cases are catchable only without the follow-up requirement: A_nf - A would be 2.
    leads = [[3.0]] * 20 + [[10.0]] * 20 + [[2.0], [12.0]]
    c = R.case_counts(case_rows(leads, incomplete={40, 41}))
    published = c.published
    assert not ({"A", "A_nf"} <= published and {"B", "B_nf"} <= published)
    assert not {"A", "A_nf"} <= published


def test_lead_labels_and_bins():
    assert R.lead_labels() == ["(0, 7)", "[7, 14)", "[14, 21)", "[21, 28)", "[28, 30]"]
    assert R.lead_bin(np.array([0.1, 6.99, 7.0, 27.9, 28.0, 30.0])).tolist() == [
        0,
        0,
        1,
        3,
        4,
        4,
    ]
    assert R.session_labels()[:5] == ["1", "2", "3", "4", "5"]
    assert R.session_labels()[-1] == "31+"


def test_session_bins_complement_the_small_bin():
    sessions = np.r_[np.ones(300), np.full(100, 2.0), np.full(3, 40.0)]
    pid = np.arange(len(sessions)).astype(str)
    bins = R.session_bins(sessions, pid)
    assert bins.hidden[-1] and bins.hidden.sum() == 2
    with pytest.raises(ValueError):
        R.session_bins(np.r_[sessions, 0.0], np.r_[pid, "x"])


# --------------------------------------------------------------------------------------------
# Burst weeks, coverage, and wording helpers
# --------------------------------------------------------------------------------------------


def test_burst_weeks_use_calendar_weeks():
    cutoffs = pd.date_range(START, periods=14, freq="7D")
    counts = {0: 300, 1: 300, 2: 100, 6: 250, 8: 100, 9: 100, 10: 100, 11: 300, 12: 300}
    counts |= {13: 300}  # weeks 3, 4, 5, and 7 have no eligible rows
    rows = [
        {"player_id": f"a{j}", "cutoff": cutoffs[i]} for i, n in counts.items() for j in range(n)
    ]
    base = pd.DataFrame(rows)
    table = R.burst_weeks(base, np.ones(len(base))).table
    # Over calendar weeks the empty weeks count as zero: the median around week 6 is 100. Over
    # the observed cutoffs only, it would be 175, and week 6 would not be a burst.
    assert cutoffs[6] in table.index
    assert table.loc[cutoffs[6], "ratio"] == pytest.approx(2.5)


def test_coverage_table_uses_masked_null_shares():
    cols = pd.DataFrame(
        {
            "column": ["a", "b", "c"],
            "group": ["f0"] * 3,
            "stat": ["last"] * 3,
            "window": [np.nan] * 3,
            "null_share": [0.1, np.nan, 0.3],
            "all_null": [False] * 3,
            "constant": [False] * 3,
        }
    )
    cov = R.coverage_table(cols).iloc[0]
    assert cov["withheld"] == 1 and cov["max_null"] == pytest.approx(0.3)
    labels, values = R.heatmap_values(cols, [7])
    assert labels == ["F0 no window"] and values[0, 0] == pytest.approx(0.2)


def test_year_line_reports_suppressed_years_and_trend():
    cal = R.CalendarCounts(
        quarters=[],
        quarter_table=pd.DataFrame(),
        weeks=pd.DatetimeIndex([]),
        week_counts=pd.DataFrame(),
        week_hidden=pd.DataFrame(),
        months=pd.period_range("2024-01", periods=1, freq="M"),
        month_counts=pd.Series(dtype=int),
        month_hidden=pd.Series(dtype=bool),
        years=[2023, 2024, 2025],
        year_se={2023: None, 2024: 50, 2025: 30},
        year_rows={2023: None, 2024: 500, 2025: 600},
        last_full=None,
    )
    text, falling = R.year_line(cal)
    assert text.startswith("2023 suppressed") and falling


def test_display_path(tmp_path):
    assert R.display_path(R.PROJ_ROOT / "data" / "x.parquet") == "data/x.parquet"
    assert R.display_path(tmp_path / "x") == str(tmp_path / "x")


# --------------------------------------------------------------------------------------------
# End to end on synthetic files
# --------------------------------------------------------------------------------------------


def test_main_writes_masked_outputs(snapshot, tmp_path, monkeypatch):
    path, sess, _meta = snapshot
    monkeypatch.setattr(R, "read_common", lambda *args, **kwargs: sess.copy())
    out = tmp_path / "out"
    report = out / "nested" / "report.md"
    columns_csv = out / "csv" / "columns.csv"
    figures = out / "figs"
    R.main(snapshots=path, report=report, columns_csv=columns_csv, figures_dir=figures)

    text = report.read_text()
    for name in (
        "cohort-rows-per-week",
        "cohort-null-share",
        "cohort-lead-and-sessions",
        "cohort-proxy-screen",
    ):
        assert (figures / f"{name}.png").is_file()
        assert f"](../figs/{name}.png)" in text
    assert "`../csv/columns.csv`" in text
    assert "\u2014" not in text  # no em dash
    assert all(len(line) for line in text.split("\n\n"))
    assert "\n\n\n" not in text

    csv = pd.read_csv(columns_csv).set_index("column")
    assert np.isnan(csv.loc["feat__f1__rare__last", "null_share"])
    assert np.isnan(csv.loc["feat__f1__almost__last", "null_share"])
    assert np.isnan(csv.loc["feat__f1__rare__last", "rho_tenure"])
    assert not np.isnan(csv.loc["feat__f0__stake__last", "null_share"])
    # The flags were planted to equal the history indicator.
    assert "the flag is exactly" in text


@pytest.mark.parametrize("seed", [1, 2])
def test_main_runs_on_other_cohorts(tmp_path, monkeypatch, seed):
    path, sess, _ = write_snapshot(tmp_path, seed)
    monkeypatch.setattr(R, "read_common", lambda *args, **kwargs: sess.copy())
    R.main(
        snapshots=path,
        report=tmp_path / "r.md",
        columns_csv=tmp_path / "c.csv",
        figures_dir=tmp_path / "f",
    )
    assert (tmp_path / "r.md").read_text().startswith("# Training cohort")


def test_main_without_se_accounts(tmp_path, monkeypatch):
    path, sess, _ = write_snapshot(tmp_path, n_se=0)
    monkeypatch.setattr(R, "read_common", lambda *args, **kwargs: sess.copy())
    R.main(
        snapshots=path,
        report=tmp_path / "r.md",
        columns_csv=tmp_path / "c.csv",
        figures_dir=tmp_path / "f",
    )
    text = (tmp_path / "r.md").read_text()
    assert "Catchable (A), with complete 30-day follow-up: **0** cases" in text
