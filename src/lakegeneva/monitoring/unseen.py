"""The weekly score of the champion on days it never saw (MS3 editorial point B2).

At each retrain, before the gate can give the alias to a new version, the champion of
the week before is scored on new days: from the second day after its last training row
(the run parameter last_row) on. It did not learn from these labels, so this is a test on
new days, which the gate cannot give: G2 compares the procedure on the same old
validation days every week. Why the second day and not the first: see first_new_day()
below.

The result is logged on the weekly winter_policy run (track.py), next to the new
version: the champion's MAE, persistence's MAE and the target baseline's MAE on exactly
the same days, their difference and the ratio (below 1 = better than persistence).

What this number is and is not:
- It is the model's skill on new days, with the forecast made again from today's table.
  On an evening when BAFU was late, the forecast that was really served used fewer
  readings. What users got is measured separately (monitoring/served.py).
- It looks back. v9 was promoted on 21.12.2026, so its score on 20.12 says how good it
  would have been; v8 served that day.
- It decides nothing. A few days a week are far too few for a decision, and a rule
  would have to be fixed first. A ratio above 1 only prints a warning.
- It is no gate check, although MS3 review B suggested one for later: "the previous
  champion must not be worse than persistence over the last four weeks". A "no" of the
  gate would keep the old champion, and that is the model with the bad score. And four
  weeks are too short: on the validation year the winter policy is 6.5 % better than
  persistence (274 forecasts), but it is worse in 58 of the 247 windows of 28 days
  (calculated on 22.12.2026). The loss in winter is checked by the gate itself (G6).

Run by hand, read-only (writes nothing to MLflow; needs the feature table, `dvc pull`):
    uv run python -m lakegeneva.monitoring.unseen               # the champion
    uv run python -m lakegeneva.monitoring.unseen --version 9   # any version, also later
"""
# Designed on 21.12.2026 and checked by two reviews the same evening: inside the weekly
# training run, not in a job of its own. When the week check skips the training (the
# champion was promoted this week), it has no new days anyway, and a second, empty
# monitoring run on the same Monday is avoided.

import argparse  # reads the options --version and --features
import math  # math.isfinite: a real number

import numpy as np  # np.isfinite on many numbers at once
import pandas as pd  # the feature table

from lakegeneva.common import baselines, feature_store, features, forecasting  # persistence and the target baseline; the table; the label; the forecast step
from lakegeneva.training import train  # model_rows: the rows with all features and a label

# The status of a weekly score, also written as the MLflow tag "monitoring".
OK = "ok"
NO_CHAMPION = "no previous champion"
FAILED = "failed"


def first_new_day(last_row: str) -> pd.Timestamp:
    """The first day that counts for a model that learned up to the row `last_row`: two days later."""
    # The label of a row is the mean of the NEXT day, also of its hours after 18:00. A
    # model that learned the row of 18.12 therefore knows the mean of the whole 19.12.
    # At 18:00 on 19.12 nobody could know that, so its forecast of that evening would
    # not be a fair one: the first fair day is 20.12. The same rule (a forecast made on the
    # evening of D learns only from rows up to D-2) stands in the walk-forward test
    # (train.known_at_18) and in the live forecast (predict.publish). Until 22.12.2026
    # the score started one day too early (found in a review on 22.12.2026, before the
    # first weekly score was logged). The price: the day in between (19.12 here) is in
    # no weekly score. The report of the served forecasts (served.py) has every day.
    return pd.Timestamp(last_row) + pd.Timedelta(days=2)


def unseen_rows(table: pd.DataFrame, last_row: str) -> tuple[pd.DataFrame, list[pd.Timestamp], list[pd.Timestamp]]:
    """The rows from first_new_day(last_row) on with all features and a label; the days with a label but not all features; the days without a label."""
    # A day twice in the table is stopped here, on the WHOLE table. score() below checks
    # only the rows it gets: if the copy of a day lacks its label or a feature, model_rows
    # drops the copy, and the broken table would pass unseen (review of 21.12.2026).
    if not table.index.is_unique:
        raise ValueError("a day is in the feature table more than once")
    first = first_new_day(last_row)
    after = table[table.index >= first]
    # The same rows a model learns from (train.model_rows): all ten features and a label.
    # So the champion, persistence and the target baseline are scored on exactly the
    # same days, and persistence never gets a day the model could not answer.
    rows = train.model_rows(after)
    # A day with a label but without all features cannot be scored. It is not dropped
    # silently: it is counted, so a broken feature shows up in the numbers.
    labelled = after.index[after[features.LABEL].notna()]
    # A day that should have a label by now but has none: its next day had too few
    # readings (fewer than 120 of 144, features.MIN_READINGS_LABEL), e.g. 16.12.2026, or
    # the day is not in the table at all. Counted too (review of 21.12.2026: unavailable
    # labels are reported, never skipped silently).
    # Which days SHOULD have a label comes from the issue day D of the table, never from
    # the newest label (second review of 21.12.2026: if the last labels of the week were
    # missing, the newest label was older and they were not counted at all). The label of
    # a row is the mean of the next day, so it exists after 23:50 of that next day
    # (features.label_ready). A table built on the evening of D therefore has the labels
    # up to the row of D-2; the row of D-1 needs all of day D. (A table built after
    # midnight can already have the row of D-1 too: then it is scored, but it is not
    # demanded, so a normal evening table never shows a false missing label.)
    issue = features.issue_day(table)
    due = (
        pd.date_range(first, issue - pd.Timedelta(days=2), freq="D")
        if issue is not None
        else pd.DatetimeIndex([])
    )
    no_label = due.difference(labelled)
    return rows, list(labelled.difference(rows.index)), list(no_label)


def ratio(mae_model: float | None, mae_persistence: float | None) -> float | None:
    """The model's MAE divided by persistence's: below 1 is better. None (undefined) without days or if persistence made no error."""
    # Persistence with an MAE of 0 means that the water did not change at all on these
    # days (or a test table): a ratio would be a division by 0 (reviews of 21.12.2026).
    if mae_model is None or mae_persistence is None or mae_persistence == 0:
        return None
    return mae_model / mae_persistence


def score(model: forecasting.TablePredictor | forecasting.RegisteredPredictor, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The model, persistence and the target baseline on the same rows: one line per day, and the summary."""
    # Checked before any MAE (review of 21.12.2026): a day twice would count twice, and a
    # forecast that is not a number would make a mean that skips it look better.
    if not rows.index.is_unique:
        raise ValueError("a day is in the rows more than once")
    if len(rows):
        forecast = forecasting.temperature_for_rows(model, rows)
    else:
        forecast = pd.Series(dtype=float, index=rows.index, name="forecast")
    if not forecast.index.equals(rows.index):
        raise ValueError("the forecast is not on the same days as the rows")
    per_day = pd.DataFrame(
        {
            "label": rows[features.LABEL],
            "champion": forecast,
            "persistence": baselines.persistence(rows),
            "target_baseline": baselines.target_baseline(rows),
        }
    )
    if not np.isfinite(per_day.to_numpy(dtype=float)).all():
        raise ValueError("a forecast or a label is not a number")
    for name in ("champion", "persistence", "target_baseline"):
        per_day[f"error_{name}"] = (per_day[name] - per_day["label"]).abs()

    def mae(name: str) -> float | None:
        return float(per_day[f"error_{name}"].mean()) if len(per_day) else None

    champion, persistence = mae("champion"), mae("persistence")
    summary = {
        "days": len(per_day),
        "first": per_day.index.min().date().isoformat() if len(per_day) else "none",
        "last": per_day.index.max().date().isoformat() if len(per_day) else "none",
        "mae_champion": champion,
        "mae_persistence": persistence,
        "mae_target_baseline": mae("target_baseline"),
        "diff_vs_persistence": champion - persistence if len(per_day) else None,
        "ratio_vs_persistence": ratio(champion, persistence),
    }
    return per_day, summary


def monitor(champion: dict | None, problem: str | None, table: pd.DataFrame) -> dict:
    """The weekly score of the champion that track.py read at the start of a retrain. Never raises.

    champion: track.champion_info() (its "version", "model" and run "params"), or None if
    it is confirmed that there is no champion yet. problem: the error text if reading
    the champion failed (then champion is None too).
    """
    result = {"status": FAILED, "version": "unknown", "last_row": "unknown", "summary": {}, "per_day": None, "error": None}
    if problem is not None:
        result["error"] = f"the champion could not be read: {problem}"
        return result
    if champion is None:
        # The very first version (an empty registry): normal, not an error.
        return result | {"status": NO_CHAMPION, "version": "none", "last_row": "none", "summary": {"days": 0}}
    result["version"] = str(champion["version"])
    try:
        last_row = champion["params"].get("last_row")
        if not last_row:
            raise ValueError(f"version {champion['version']} has no run parameter last_row")
        result["last_row"] = str(last_row)
        rows, missing, no_label = unseen_rows(table, last_row)
        per_day, summary = score(champion["model"], rows)
    except Exception as error:
        # Anything here must not stop the training: it is logged as "failed", and
        # train.py turns the run red at the very end, after the gate (fail-open).
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    summary["missing_feature_days"] = len(missing)
    summary["no_label_days"] = len(no_label)
    return result | {"status": OK, "summary": summary, "per_day": per_day}


def text(result: dict) -> str:
    """One line for the log of a run."""
    if result["status"] == NO_CHAMPION:
        return "no previous champion: nothing to score yet"
    if result["status"] == FAILED:
        return f"FAILED for v{result['version']}: {result['error']}"
    summary = result["summary"]
    head = f"v{result['version']} (learned up to {result['last_row']})"
    if summary["days"] == 0:
        return f"{head}: no new day with a label and all features yet"
    rate = summary["ratio_vs_persistence"]
    return (
        f"{head} on {summary['days']} new days ({summary['first']} to {summary['last']}): MAE "
        f"{summary['mae_champion']:.4f}, persistence {summary['mae_persistence']:.4f}, target baseline "
        f"{summary['mae_target_baseline']:.4f}; ratio {'undefined' if rate is None else f'{rate:.3f}'}"
        f" (not scored: {summary['missing_feature_days']} days without all features, {summary['no_label_days']} without a label)"
    )


def worse_than_persistence(result: dict) -> bool:
    """True if the champion's MAE was above persistence's on its new days (only a warning, never a decision)."""
    rate = result["summary"].get("ratio_vs_persistence")
    return result["status"] == OK and rate is not None and math.isfinite(rate) and rate > 1


def main() -> None:
    # Command-line options; __doc__ (the text at the top) becomes the --help text.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="the model version to score (default: the champion)")
    parser.add_argument("--features", default=str(feature_store.FEATURES_FILE), help="the checked-out feature table (after dvc pull)")
    args = parser.parse_args()

    # Imported here, not at the top: track.py imports this file (a circle otherwise).
    from lakegeneva.training import track

    table, data = feature_store.load_features(path=args.features)
    # Refused, not only warned (as agreed on 21.12.2026): a score on a table that no
    # data version can give back could not be checked or made again later.
    if not feature_store.is_proven(data):
        raise SystemExit(f"the table is not a proven data version (DVC match {data['data_matches_dvc']}); run dvc pull first")
    print(f"data: tag {data['data_tag']}, commit {data['data_commit'][:7]}, DVC match {data['data_matches_dvc']}")
    champion = track.champion_info(args.version)
    result = monitor(champion, None, table)
    print(text(result))
    if result["per_day"] is not None and len(result["per_day"]):
        print(result["per_day"].round(3).to_string())
    # A score that failed ends with an error code, so a script or a person sees it.
    if result["status"] == FAILED:
        raise SystemExit(1)


# Runs main() only when the file is started as a script, not when it is imported.
if __name__ == "__main__":
    main()
