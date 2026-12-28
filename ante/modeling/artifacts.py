"""Build the `artifacts/<model_version>/` folder that ante-app loads.

The format is the contract in ante-docs `app/architecture.md`, section 4. The folder holds
weekly scores with reasons, sessions, daily activity, marker-rule flags, and a model card.

Only Validation accounts are allowed. Training accounts were used to fit the model, and whether
an Internal Test account is in a weekly queue reveals its self-exclusion, which must stay unread
until the final evaluation.

The folder is written next to a release archive and its checksum:

    models/artifacts/<model_version>/
    models/artifacts/<archive name>.zip
    models/artifacts/<archive name>.zip.sha256
"""

from __future__ import annotations

from collections.abc import Mapping
import hmac
import json
from pathlib import Path
import secrets
import shutil
from typing import Annotated
import zipfile

from loguru import logger
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer

from ante.baselines import MARKERS, marker_rule_table, read_marker_units
from ante.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJECT_MAP_FILE
from ante.ml_release import open_feature_release, read_common_shard, shards
from ante.modeling.models import lgbm_predict, load_booster, read_matrix
from ante.reasons import mean_contributions, reference_table, row_reasons
from ante.snapshots import NS_PER_DAY, NS_PER_HOUR
from ante.utils import sha256_file, utc_ns

app = typer.Typer(add_completion=False)

ALLOWED_PARTITIONS = ("validation",)
DAY_ZERO = pd.Timestamp("2021-11-01", tz="UTC")
CHASE_SECONDS = 2 * 60 * 60
CHASE_DEPOSITS = 3
MIN_MARKERS = 2  # the marker rule's operating point
FUNDINGS = ("REAL", "BONUS", "MIXED")
F0_REPRESENTATION = "F0/session-aggregates-v1"

RULE_TEXTS = {
    "deposit_after_loss": "Deposited right after a real-money loss in the last 7 days",
    "stake_increase": (
        "Raised the average real-money stake by at least 25% between two sessions "
        "in the last 7 days"
    ),
    "long_session": "Had a session of 90 minutes or longer in the last 7 days",
}

_S, _I, _F, _B = pa.string(), pa.int32(), pa.float64(), pa.bool_()
SCHEMAS: dict[str, pa.Schema] = {
    "players": pa.schema(
        [
            ("player_id", _S),
            ("operator_code", _S),
            ("first_day", _I),
            ("last_day", _I),
            ("session_count", _I),
            ("deposit_count", _I),
        ]
    ),
    "weekly_scores": pa.schema([("player_id", _S), ("day", _I), ("score", _F), ("reasons", _S)]),
    "daily_activity": pa.schema(
        [
            ("player_id", _S),
            ("day", _I),
            ("deposits_n", _I),
            ("deposits_eur", _F),
            ("sessions_n", _I),
            ("play_minutes", _F),
            ("net_result_eur", _F),
            ("chase_sessions_n", _I),
        ]
    ),
    "sessions": pa.schema(
        [
            ("player_id", _S),
            ("session_no", _I),
            ("day", _I),
            ("duration_s", _I),
            ("deposits_n", _I),
            ("deposits_eur", _F),
            ("net_result_eur", _F),
            ("is_chase", _B),
        ]
    ),
    "rule_flags": pa.schema([("player_id", _S), ("day", _I), ("rule_id", _S), ("rule_text", _S)]),
    "review_sample": pa.schema(
        [("player_id", _S), ("source", _S), ("position", _I), ("as_of_day", _I)]
    ),
}


# --------------------------------------------------------------------------------------------
# Pure transformations
# --------------------------------------------------------------------------------------------


def pseudonyms(research_keys, key: bytes) -> dict[str, str]:
    """`R` and 16 hexadecimal characters of a keyed hash, the same for an account every time."""
    out = {
        k: "R" + hmac.new(key, f"ante-app/{k}".encode(), "sha256").hexdigest()[:16]
        for k in sorted(set(research_keys))
    }
    if len(set(out.values())) != len(out):
        raise ValueError("Two accounts share a pseudonym; use a longer hash")
    return out


def brand_codes(net_ids) -> dict[int, str]:
    """`P1` to `P5`, in ascending order of the numeric brand ID."""
    ids = sorted({int(n) for n in net_ids})
    if len(ids) != 5:
        raise ValueError(f"Expected 5 brands, found {len(ids)}")
    return {n: f"P{i}" for i, n in enumerate(ids, start=1)}


def session_day(end_utc) -> np.ndarray:
    """Whole UTC days from day zero to a session's end plus 1 hour."""
    return (utc_ns(end_utc) + NS_PER_HOUR - DAY_ZERO.value) // NS_PER_DAY


def cutoff_day(cutoff) -> np.ndarray:
    """Whole days from day zero to a Monday cutoff."""
    delta = utc_ns(cutoff) - DAY_ZERO.value
    if (delta % (7 * NS_PER_DAY)).any():
        raise ValueError("Every cutoff must be a Monday at 00:00 UTC")
    return delta // NS_PER_DAY


def sessions_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """Contract sessions from `player_id`, `session_ordinal`, `last_activity_utc`, `duration_ns`,
    `deposit_count`, `deposit_cents`, and `net_cents`."""
    s = sessions.sort_values(["player_id", "session_ordinal"], kind="stable")
    if not s.groupby("player_id")["last_activity_utc"].is_monotonic_increasing.all():
        raise ValueError("Session order does not follow time")
    duration = s["duration_ns"] // 1_000_000_000
    chase = (
        (duration >= CHASE_SECONDS) & (s["deposit_count"] >= CHASE_DEPOSITS) & (s["net_cents"] < 0)
    )
    return pd.DataFrame(
        {
            "player_id": s["player_id"],
            "session_no": s.groupby("player_id").cumcount() + 1,
            "day": session_day(s["last_activity_utc"]),
            "duration_s": duration,
            "deposits_n": s["deposit_count"],
            "deposits_eur": s["deposit_cents"] / 100,
            "net_result_eur": s["net_cents"] / 100,
            "is_chase": chase,
        }
    ).reset_index(drop=True)


def activity_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """One row per player and day with a session."""
    out = sessions.groupby(["player_id", "day"], as_index=False).agg(
        deposits_n=("deposits_n", "sum"),
        deposits_eur=("deposits_eur", "sum"),
        sessions_n=("session_no", "size"),
        play_minutes=("duration_s", "sum"),
        net_result_eur=("net_result_eur", "sum"),
        chase_sessions_n=("is_chase", "sum"),
    )
    out["play_minutes"] = out["play_minutes"] / 60
    for column in ("deposits_eur", "net_result_eur"):
        out[column] = out[column].round(2)
    return out


def players_table(sessions: pd.DataFrame, brand: Mapping[str, str]) -> pd.DataFrame:
    out = sessions.groupby("player_id", as_index=False).agg(
        first_day=("day", "min"),
        last_day=("day", "max"),
        session_count=("session_no", "size"),
        deposit_count=("deposits_n", "sum"),
    )
    out["operator_code"] = out["player_id"].map(brand)
    if out["operator_code"].isna().any():
        raise ValueError("Some accounts have no brand")
    return out


def rule_flags_table(rows: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """One row per fired marker, at cutoffs where at least two markers fired.

    `rows` has `player_id` and `day`; `table` is the aligned `marker_rule_table`.
    """
    flagged = table["score"].to_numpy() >= MIN_MARKERS
    parts = []
    for m in MARKERS:
        hit = rows.loc[flagged & table[f"{m.short}_fired"].to_numpy(), ["player_id", "day"]]
        parts.append(hit.assign(rule_id=f"marker_{m.short}", rule_text=RULE_TEXTS[m.short]))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["player_id", "day", "rule_id"], ignore_index=True)


def metric_rows(results: Mapping[str, Mapping], evaluated_on: str) -> list[dict]:
    """Model-card metric rows from evaluation results keyed `p05/A`, `p05/median_lead_days`, etc."""
    out = []
    for method, metrics in results.items():
        for key, capacity in (("p05", 0.05), ("p20", 0.2)):
            for endpoint, lead in (("A", 0), ("B", 7)):
                m = metrics[f"{key}/{endpoint}"]
                bounds = [m["ci_low"], m["ci_high"]]
                if any(b is None for b in bounds):
                    low = high = None
                else:
                    low, high = (round(min(max(b, 0.0), 1.0), 4) for b in bounds)
                median = metrics[f"{key}/median_lead_days"]["estimate"] if lead == 0 else None
                out.append(
                    {
                        "window_days": 30,
                        "min_lead_days": lead,
                        "capacity": capacity,
                        "split": "all",
                        "method": method,
                        "evaluated_on": evaluated_on,
                        "early_recall": round(m["estimate"], 4),
                        "early_recall_low": low,
                        "early_recall_high": high,
                        "median_lead_days": None if median is None else round(median, 1),
                    }
                )
    return out


def model_card(model_version: str, trained_at: str, default_day: int, metrics: list[dict]) -> dict:
    return {
        "model_version": model_version,
        "synthetic": False,
        "trained_at": trained_at,
        "dataset_version": "v4 export (2026-11-23), Validation accounts",
        "feature_set_version": "F0/session-aggregates-v1, F1/session-behavior-game-aware-v1",
        "day_zero": DAY_ZERO.strftime("%Y-%m-%d"),
        "default_day": default_day,
        "summary": (
            "A preliminary LightGBM model that ranks players for a weekly review. Each Monday, "
            "it scores the players who were active in the past week, from what they did before "
            "that Monday. A higher score means that the player's activity looks more like that "
            "of players who excluded themselves within the next 30 days. The score only orders "
            "the queue. It is not a diagnosis, and not a real-world probability."
        ),
        "label_definition": (
            "The player's first recorded self-exclusion, set by the player, within 30 days "
            "after the weekly cutoff. Self-exclusion is a partial and biased proxy for harm."
        ),
        "intended_use": (
            "Ordering a weekly review queue, where a person looks at each case and decides what "
            "to do. Not for diagnosing gambling problems, automated actions, marketing, credit, "
            "or any decision about a player without human review."
        ),
        "data_protection": (
            "Accounts have pseudonyms, and brands have codes. Activity is kept by UTC date, "
            "without exact times. Pseudonymized data is still personal data, so no one may try "
            "to identify a player."
        ),
        "ethical_risks": (
            "A false alarm can lead to unwelcome contact or stigma, and a miss can give false "
            "reassurance. The reasons describe what raised the score, not why a person gambles."
        ),
        "limits": [
            (
                "Preliminary: the final model has not been selected, and the final evaluation on "
                "unseen accounts has not been run."
            ),
            (
                "These are Validation accounts, which were also used to choose the model's settings, "
                "so the queue can look better here than it would on new players."
            ),
            (
                "The model does not clearly catch more self-exclusions than a simple rule that "
                "counts three warning signs."
            ),
            (
                "The model partly recognizes who self-excludes, not when. This may come from how "
                "the sample was drawn."
            ),
            (
                "Many self-exclusions can't be flagged in advance, because the player has no "
                "completed activity in a week before them."
            ),
            (
                "Weekly queues are small, and some brands have only a few players or none in a "
                "week. The bands round up, so the high band often holds more than 5% of a queue. "
                "The evaluation metrics use exactly 5% and 20%, so they don't describe the bands."
            ),
            "Self-excluded players are overrepresented in the data, by design.",
            "Some inputs indirectly show how long a player has been active.",
            (
                "A reason about missing play, such as no real-money rounds, describes what the "
                "model used. It is not a warning sign by itself. Weak reasons are left out, so a "
                "player can have fewer than three, or none."
            ),
            "Days follow UTC, because the players' local time is unknown.",
            "Activity windows on screen start 1 hour earlier than the model's.",
            "One operator group: the model has not been tested on other operators.",
        ],
        "metrics": metrics,
    }


# --------------------------------------------------------------------------------------------
# Reading inputs
# --------------------------------------------------------------------------------------------


def _cents(column: pa.ChunkedArray) -> np.ndarray:
    """Exact cents of a two-decimal column; a null (no such rounds) counts as zero."""
    return np.array(
        [0 if v is None else int(v.scaleb(2)) for v in column.to_pylist()], dtype="int64"
    )


def read_sessions(partition: str) -> pd.DataFrame:
    """Common sessions with exact EUR cents of deposits and net results from F0."""
    columns = [
        "player_id",
        "session_id",
        "session_ordinal",
        "last_activity_utc",
        "duration_ns",
        "deposit_count",
    ]
    reader = open_feature_release(partition).read_features(
        "F0", F0_REPRESENTATION, "state", partition
    )
    frames = []
    for shard in shards(partition):
        batch = next(reader)
        if batch.shard != shard:
            raise ValueError(f"Release shard {batch.shard} does not match Common {shard}")
        money = batch.keys.select(["player_id", "session_id"]).to_pandas()
        money["deposit_cents"] = _cents(batch.values["deposit_amount_eur"])
        money["net_cents"] = sum(
            _cents(batch.values[f"{f}_net_gambling_result_eur"]) for f in FUNDINGS
        )
        money["f0_deposit_count"] = batch.values["deposit_count"].to_numpy()
        common = read_common_shard(partition, shard, "sessions", columns)
        merged = common.merge(money, on=["player_id", "session_id"], validate="1:1")
        if len(merged) != len(common) or len(merged) != len(money):
            raise ValueError(f"Sessions and session features differ in {shard}")
        frames.append(merged)
    out = pd.concat(frames, ignore_index=True)
    if (out["deposit_count"] != out["f0_deposit_count"]).any():
        raise ValueError("Deposit counts differ between Common and F0")
    return out


def load_or_create_key(path: Path) -> bytes:
    """The pseudonym key. Losing it means that new folders can't reuse the same player IDs."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_bytes(secrets.token_bytes(32))
        logger.warning(f"Created a new pseudonym key at {path}; keep a copy")
    key = path.read_bytes()
    if len(key) < 32:
        raise ValueError(f"The pseudonym key at {path} is too short")
    return key


def scored_rows(run_dir: Path, setting: str, partition: str, snapshot_dir: Path):
    """Saved scores with reasons, after checking that the model files reproduce them exactly."""
    columns = json.loads((run_dir / "kept_columns.json").read_text())["kept"]
    saved = pd.read_parquet(run_dir / "scores" / f"{partition}_lgbm.parquet")
    snapshot = snapshot_dir / f"snapshots_{partition}_r7d.parquet"
    rows = pd.read_parquet(snapshot, columns=["player_id", "cutoff"])
    if not rows.reset_index(drop=True).equals(saved[["player_id", "cutoff"]]):
        raise ValueError("Saved scores and snapshot rows differ")

    files = sorted((run_dir / "lgbm").glob(f"{setting}_seed*.txt"))
    if len(files) != 3:
        raise ValueError(f"Expected 3 seed models for {setting}, found {len(files)}")
    boosters = [load_booster(f) for f in files]
    if any(b.feature_name() != columns for b in boosters):
        raise ValueError("Model inputs differ from the kept columns")

    x = read_matrix(snapshot, columns, dtype="float32")
    score = np.mean([lgbm_predict(b, x) for b in boosters], axis=0)
    if not np.array_equal(score, saved["score"].to_numpy()):
        raise ValueError("The model files do not reproduce the saved scores")
    logger.info(f"The model files reproduce all {len(score)} saved scores exactly")

    phi, error = mean_contributions(boosters, x)
    logger.info(f"Contributions add up to the raw scores (max error {error:.1e})")
    used = np.flatnonzero((phi > 0).any(axis=0))
    training = read_matrix(
        snapshot_dir / "snapshots_train_r7d.parquet", [columns[j] for j in used], dtype="float32"
    )
    references = reference_table(training, [columns[j] for j in used])
    rows["score"] = score
    rows["reasons"] = [
        json.dumps(r, ensure_ascii=False) for r in row_reasons(phi, x, columns, references)
    ]
    return rows, files


# --------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------


def write_table(frame: pd.DataFrame, name: str, folder: Path) -> None:
    schema = SCHEMAS[name]
    table = pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False)
    for field in schema:
        if table[field.name].null_count:
            raise ValueError(f"{name}.{field.name} has nulls")
    table = table.replace_schema_metadata(None)
    with pq.ParquetWriter(folder / f"{name}.parquet", table.schema) as writer:
        if len(table):  # the app's reader can't read a row group without rows
            writer.write_table(table)


def write_archive(folder: Path, archive: Path) -> str:
    """A zip with the folder at its root, identical for identical contents."""
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(str(Path(folder.name) / path.relative_to(folder)))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    digest = sha256_file(archive)
    archive.with_name(archive.name + ".sha256").write_text(f"{digest}  {archive.name}\n")
    return digest


@app.command()
def main(
    model_version: Annotated[str, typer.Option(help="Name of the folder")] = "lgbm-f0f1-v1",
    run_dir: Annotated[Path, typer.Option(help="Training run with the model files")] = (
        MODELS_DIR / "core-20261215T013113Z"
    ),
    setting: Annotated[str, typer.Option(help="LightGBM setting")] = "lgbm_nl15_lr0.03_mcs100",
    partition: Annotated[str, typer.Option(help="Only Validation is allowed")] = "validation",
    snapshot_dir: Annotated[
        Path, typer.Option(help="Folder with the snapshots_<partition>_r7d tables")
    ] = PROCESSED_DATA_DIR,
    project_map: Annotated[
        Path, typer.Option(help="player_id -> net_id mapping (CSV)")
    ] = PROJECT_MAP_FILE,
    evaluation: Annotated[
        Path, typer.Option(help="Cross-validation results on Training (JSON)")
    ] = PROCESSED_DATA_DIR / "h6_comparison.json",
    with_metrics: Annotated[
        bool, typer.Option(help="Fill the card's metrics (the loader must support the fields)")
    ] = False,
    output_dir: Annotated[Path, typer.Option(help="Where to write")] = MODELS_DIR / "artifacts",
    key_file: Annotated[Path, typer.Option(help="Key behind the player IDs")] = (
        MODELS_DIR / "artifacts" / ".pseudonym_secret"
    ),
) -> None:
    """Build the artifacts folder, its release archive, and the archive's checksum."""
    if partition not in ALLOWED_PARTITIONS:
        raise typer.BadParameter(f"{partition!r} accounts must not be in an artifacts folder")

    raw = read_sessions(partition)
    rows, model_files = scored_rows(run_dir, setting, partition, snapshot_dir)
    units, _ = read_marker_units(partition)
    markers = marker_rule_table(rows, units)

    ids = pseudonyms(raw["player_id"], load_or_create_key(key_file))
    brands = pd.read_csv(project_map, dtype={"player_id": str})
    codes = brand_codes(brands["net_id"])
    brand = {ids[p]: codes[n] for p, n in zip(brands["player_id"], brands["net_id"]) if p in ids}
    raw["player_id"] = raw["player_id"].map(ids)
    rows["player_id"] = rows["player_id"].map(ids)
    rows["day"] = cutoff_day(rows["cutoff"])

    sessions = sessions_table(raw)
    tables = {
        "players": players_table(sessions, brand),
        "weekly_scores": rows.sort_values(["day", "player_id"]),
        "daily_activity": activity_table(sessions),
        "sessions": sessions,
        "rule_flags": rule_flags_table(rows, markers),
        "review_sample": pd.DataFrame(columns=SCHEMAS["review_sample"].names),
    }
    metrics = []
    if with_metrics:
        results = json.loads(evaluation.read_text())
        metrics = metric_rows(
            {"model": results["lgbm"], "rules": results["marker_rule"]}, "training_cv"
        )
    trained_at = json.loads((run_dir / "config.json").read_text())["finished_utc"]
    card = model_card(model_version, trained_at, int(rows["day"].max()), metrics)

    folder = output_dir / model_version
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "model").mkdir(parents=True)
    for name, frame in tables.items():
        write_table(frame, name, folder)
        logger.info(f"{name}: {len(frame)} rows")
    (folder / "model_card.json").write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n")
    for path in model_files:
        shutil.copyfile(path, folder / "model" / path.name)

    archive = output_dir / f"artifacts-{model_version}.zip"
    digest = write_archive(folder, archive)
    logger.success(f"Wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB, sha256 {digest})")


if __name__ == "__main__":
    app()
