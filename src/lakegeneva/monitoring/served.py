"""What the served forecasts were worth, and whether they came on time (MS3 editorial points B2 and A1).

Accuracy (B2): for each target day T, the forecast that was really published on the
evening before (forecasts/<T-1>.json in the bucket) against the real mean of T (the
label of row T-1 in the feature table). It is compared with the persistence written
into the SAME file at the same time, so both had exactly the same information.

Punctuality (A1): for each evening S, was its forecast file stored before midnight
Swiss time (the bucket's creation time, predict.on_time)? And who published it: the
Cloud Scheduler, GitHub's own schedule (the fallback) or a person?

Nothing is filled in: a day without a published forecast counts as "no forecast", a day
whose real mean should be in the table but is not counts as "no label", a day that is not
over yet is "waiting", and all of them are shown.

After every run of the evening job, the report is stored in the bucket for the web page
(monitoring/report.json, the job "forecast" in .github/workflows/feature-pipeline.yml).

    uv run python -m lakegeneva.monitoring.served             # read-only: prints the report
    uv run python -m lakegeneva.monitoring.served --publish   # also stores it for the web page
"""
# The windows below were fixed on 21.12.2026 (agreed with two AI reviews that evening,
# committed at 23:56). No real mean of their target days existed then. One result was
# already known: the forecast of the first evening had come on time, at 20:15. They are
# the numbers of docs/ms4_summary.pdf.

import argparse  # reads the options --store, --features and --publish
import datetime as dt  # the dates and the clock
import json  # the report as text
import math  # math.isfinite: a real number

import pandas as pd  # the feature table

from lakegeneva.common import feature_store, features  # the table; the label and the issue day
from lakegeneva.features import check_fresh  # service_day: the evening the clock is in
from lakegeneva.inference import predict  # the forecast files, their checks and the promise
from lakegeneva.monitoring import unseen  # ratio(): the same rule as the weekly score

# The first forecast that was published (E1, 19.12.2026, for 20.12). Windows never start
# earlier: before it there was no service, so the days are not "missing".
FIRST_SERVED_EVENING = dt.date(2026, 12, 19)
FIRST_SERVED_TARGET_DAY = FIRST_SERVED_EVENING + dt.timedelta(days=1)
# The fixed windows of the MS4 summary: 14 target days from the first forecast of v9
# and of the Cloud Scheduler (published on 21.12 at 20:15 by the scheduler), and the 14
# evenings that publish them. The labels are all in the table from the evening of 05.01.
SUMMARY_TARGET_DAYS = (dt.date(2026, 12, 22), dt.date(2027, 1, 4))
SUMMARY_EVENINGS = (dt.date(2026, 12, 21), dt.date(2027, 1, 3))
# The live window: the newest 14 target days that can have a label.
ROLLING_DAYS = 14
# How many days of real means the report carries, for the chart of the web page.
MEASURED_DAYS = 30

# The report for the web page: one file in the bucket, replaced by every run. Not
# create-only like the forecasts, because it holds nothing of its own: it can be made
# again at any time from the forecast files (which never change) and the feature table.
REPORT_FILE = "monitoring/report.json"
# The layout of the report. The web page checks it, so a later change of the layout shows
# a clear message there instead of wrong numbers.
REPORT_VERSION = 1

# The status of one day or one evening.
SCORED, NO_FORECAST, NO_LABEL, BROKEN = "scored", "no forecast", "no label", "broken file"
# A published forecast whose day is not over yet (or its real mean comes with the next
# evening's data). Not the same as "no label", where the real mean should be there and is
# not: the first live report of 22.12.2026 called the running day "no label", which
# looked like missing data.
WAITING = "waiting for the real mean"
ON_TIME, LATE, MISSING, NOT_DUE = "on time", "late", "missing", "not due yet"


def days(first: dt.date, last: dt.date) -> list[dt.date]:
    """Every calendar day from first to last, both included."""
    return [first + dt.timedelta(days=n) for n in range((last - first).days + 1)]


def source(record: dict) -> str:
    """Who started the run that published a forecast: from the file, or from its trigger in older files."""
    run = record.get("run") if isinstance(record.get("run"), dict) else {}
    if run.get("source"):
        return str(run["source"])
    # The files before 20.12.2026 (A1 commit 1) have no "source", only the trigger
    # (review of 21.12.2026: the first file, of 19.12, is one of them).
    return {"schedule": "github-schedule", "workflow_dispatch": "manual"}.get(run.get("trigger"), "unknown")


def read_forecast(store: predict.Store, evening: dt.date) -> tuple[str, dict | None]:
    """The forecast file of an evening: ("ok", record), (NO_FORECAST, None) or (BROKEN, None)."""
    name = predict.file_name(evening)
    if not store.exists(name):
        return NO_FORECAST, None
    # The same check as the inference job uses for a file that is already there: the
    # right days, real numbers, a model version and a proven data version.
    try:
        return "ok", predict.check_published(store.read(name), evening)
    except predict.ForecastError:
        return BROKEN, None


def accuracy(
    store: predict.Store, table: pd.DataFrame, first: dt.date, last: dt.date, now: dt.datetime
) -> tuple[pd.DataFrame, dict]:
    """The served forecasts for the target days first..last against the real means: one line per day, and the summary."""
    # A day twice in the table would give two labels for one forecast: stopped, like a
    # day twice in the weekly score (second review of 21.12.2026: it was counted as
    # "no label"). astype(float): a label stored as float32 or as a whole number is a
    # real label too, not a missing one.
    if not table.index.is_unique:
        raise ValueError("a day is in the feature table more than once")
    labels = table[features.LABEL].astype(float)
    # The newest target day whose real mean must be in this table: the day before the
    # issue day D, because D itself is not over at 18:00. The same rule as in the weekly
    # score (unseen.unseen_rows). None: no complete day at all, so nothing is due.
    issue = features.issue_day(table)
    newest_due = issue.date() - dt.timedelta(days=1) if issue is not None else None
    lines = []
    for target in days(first, last):
        evening = target - dt.timedelta(days=1)
        status, record = read_forecast(store, evening)
        # The label of the row of the evening (the issue day) is the mean of the target day.
        label = labels.get(pd.Timestamp(evening))
        line = {"target_day": target.isoformat(), "evening": evening.isoformat(), "status": status}
        # A forecast whose evening has not reached its promise yet is not missing: it
        # can still come (the summary window reaches into January).
        if status == NO_FORECAST and now < predict.promised_by(evening):
            line["status"] = NOT_DUE
        if record is not None:
            line |= {
                "forecast": record["forecast_degC"],
                "persistence": record["persistence_degC"],
                "target_baseline": record["target_baseline_degC"],
                "model_version": record["model"]["version"],
                "part": record["model"]["part"],
            }
            has_label = label is not None and math.isfinite(label)
            is_due = newest_due is not None and target <= newest_due
            # A label that is there is used, also if it came early (a rebuild after midnight).
            line["status"] = SCORED if has_label else NO_LABEL if is_due else WAITING
            if has_label:
                line["label"] = float(label)
        lines.append(line)
    per_day = pd.DataFrame(lines)
    scored = per_day[per_day["status"] == SCORED] if len(per_day) else per_day

    def mae(column: str) -> float | None:
        return float((scored[column] - scored["label"]).abs().mean()) if len(scored) else None

    served, persistence = mae("forecast"), mae("persistence")
    counts = per_day["status"].value_counts().to_dict() if len(per_day) else {}
    summary = {
        "first": first.isoformat(),
        "last": last.isoformat(),
        "days": len(per_day),
        "scored": int(counts.get(SCORED, 0)),
        "no_forecast": int(counts.get(NO_FORECAST, 0)),
        "no_label": int(counts.get(NO_LABEL, 0)),
        "waiting": int(counts.get(WAITING, 0)),
        "broken": int(counts.get(BROKEN, 0)),
        "not_due": int(counts.get(NOT_DUE, 0)),
        "mae_served": served,
        "mae_persistence": persistence,
        "mae_target_baseline": mae("target_baseline"),
        "diff_vs_persistence": served - persistence if len(scored) else None,
        "ratio_vs_persistence": unseen.ratio(served, persistence),
        "model_versions": sorted(scored["model_version"].unique().tolist()) if len(scored) else [],
    }
    return per_day, summary


def punctuality(store: predict.Store, first: dt.date, last: dt.date, now: dt.datetime) -> tuple[pd.DataFrame, dict]:
    """For each evening first..last: on time, late, missing or not due yet, and who published it."""
    lines = []
    for evening in days(first, last):
        status, record = read_forecast(store, evening)
        line = {"evening": evening.isoformat(), "published_at_utc": None, "source": None}
        if status == NO_FORECAST:
            # Not published (yet): "missing" only once the promise has passed.
            line["status"] = NOT_DUE if now < predict.promised_by(evening) else MISSING
        elif status == BROKEN:
            line["status"] = BROKEN
        else:
            # The publication time is the bucket's creation time, not a time in the file.
            stored = store.created(predict.file_name(evening))
            line |= {
                "status": ON_TIME if predict.on_time(stored, evening) else LATE,
                "published_at_utc": stored.astimezone(dt.UTC).isoformat(timespec="seconds"),
                "source": source(record),
            }
        lines.append(line)
    per_evening = pd.DataFrame(lines)
    counts = per_evening["status"].value_counts().to_dict() if len(per_evening) else {}
    on_time = per_evening[per_evening["status"] == ON_TIME] if len(per_evening) else per_evening
    summary = {
        "first": first.isoformat(),
        "last": last.isoformat(),
        # The evenings whose result is known: published (on time or late), or missing
        # after midnight. "On time: N of counted" is the A1 number.
        "counted": int(len(per_evening) - counts.get(NOT_DUE, 0)),
        "on_time": int(counts.get(ON_TIME, 0)),
        "late": int(counts.get(LATE, 0)),
        "missing": int(counts.get(MISSING, 0)),
        "broken": int(counts.get(BROKEN, 0)),
        # A forecast that the GitHub fallback or a person published is on time too, but
        # it is shown, so a failing scheduler is not hidden.
        "on_time_by_source": on_time["source"].value_counts().to_dict() if len(on_time) else {},
    }
    return per_evening, summary


def rolling_end(table: pd.DataFrame) -> dt.date | None:
    """The newest target day that can have a label in this table: the end of the live window."""
    # Not "the newest row minus one": after a rebuild after midnight (the morning
    # catch-up), the table has a half-empty row for the new day, and the window would
    # jump by a day (review of 21.12.2026). So: the later of the newest labelled target
    # day and the target day before the issue day's own. A label that does not come
    # (BAFU stopped) still shows as "no label" inside the window.
    candidates = []
    labelled = table.index[table[features.LABEL].notna()]
    if len(labelled):
        candidates.append(labelled.max().date() + dt.timedelta(days=1))
    issue = features.issue_day(table)
    if issue is not None:
        candidates.append(issue.date() - dt.timedelta(days=1))
    return max(candidates) if candidates else None


def rolling_window(table: pd.DataFrame) -> tuple[dt.date, dt.date] | None:
    """The live window: the ROLLING_DAYS target days up to rolling_end, never before the first forecast."""
    end = rolling_end(table)
    if end is None or end < FIRST_SERVED_TARGET_DAY:
        return None
    return max(end - dt.timedelta(days=ROLLING_DAYS - 1), FIRST_SERVED_TARGET_DAY), end


def is_stale(table: pd.DataFrame, now: dt.datetime) -> bool:
    """True if the table is more than one evening behind the clock (then the live window stops moving)."""
    # Normal: right after the evening's build the issue day is this evening; before the
    # build it is yesterday. Older means the feature pipeline did not run or failed.
    issue = features.issue_day(table)
    return issue is None or issue.date() < check_fresh.service_day(now) - dt.timedelta(days=1)


def records(frame: pd.DataFrame) -> list[dict]:
    """The lines of a table as plain dicts for JSON: a missing number becomes null (JSON has no NaN)."""
    return frame.astype(object).where(frame.notna(), None).to_dict(orient="records")


def measured(table: pd.DataFrame, last_days: int = MEASURED_DAYS) -> list[dict]:
    """The real mean water temperature of the newest days, for the chart: [{"day": ..., "mean": ...}]."""
    labels = table[features.LABEL].astype(float).dropna().sort_index().tail(last_days)
    # The label of row D is the mean of D+1, so each value moves to the day it was measured.
    return [{"day": (row.date() + dt.timedelta(days=1)).isoformat(), "mean": float(mean)} for row, mean in labels.items()]


def report(store: predict.Store, table: pd.DataFrame, now: dt.datetime, data: dict | None = None) -> dict:
    """Everything the web page shows: the live window, the fixed summary windows, and how fresh it is."""
    # The newest evening: the one the clock is in (from 19:00 UTC), shown as "not due
    # yet" until it is published or its midnight has passed.
    newest_evening = check_fresh.service_day(now)
    issue = features.issue_day(table)
    result = {
        "report_version": REPORT_VERSION,
        "made_at_utc": now.astimezone(dt.UTC).isoformat(timespec="seconds"),
        # The data version the real means come from, so every number can be made again.
        "data": {key: (data or {}).get(key, "unknown") for key in ("data_tag", "data_commit")},
        "table_issue_day": issue.date().isoformat() if issue is not None else None,
        "stale": is_stale(table, now),
    }
    window = rolling_window(table)
    if window is not None:
        per_day, summary = accuracy(store, table, *window, now)
        result["rolling_accuracy"] = {"summary": summary, "days": records(per_day)}
    # The live punctuality: the newest 14 evenings.
    if newest_evening >= FIRST_SERVED_EVENING:
        first = max(newest_evening - dt.timedelta(days=ROLLING_DAYS - 1), FIRST_SERVED_EVENING)
        per_evening, summary = punctuality(store, first, newest_evening, now)
        result["rolling_punctuality"] = {"summary": summary, "evenings": records(per_evening)}
    result["summary_accuracy"] = accuracy(store, table, *SUMMARY_TARGET_DAYS, now)[1]
    result["summary_punctuality"] = punctuality(store, *SUMMARY_EVENINGS, now)[1]
    result["measured"] = measured(table)
    return result


def store_report(result: dict, bucket: object | None = None) -> str:
    """Put the report into the bucket, in place of the one before. Returns where it is."""
    # allow_nan=False: a NaN is not valid JSON and would break the web page. It stops
    # here, before the upload, and the page keeps the report of the run before.
    text = json.dumps(result, indent=1, allow_nan=False) + "\n"
    # The same bucket and the same key as the forecasts. The bucket replaces a file in one
    # step: a reader gets the whole old report or the whole new one, never a half.
    if bucket is None:
        bucket = predict.BucketStore().bucket
    bucket.blob(REPORT_FILE).upload_from_string(text, content_type="application/json")
    return f"gs://{predict.BUCKET}/{REPORT_FILE}"


def main() -> None:
    # Command-line options; __doc__ (the text at the top) becomes the --help text.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", help="a local folder with the forecast files instead of the bucket")
    parser.add_argument("--features", default=str(feature_store.FEATURES_FILE), help="the checked-out feature table (after dvc pull)")
    parser.add_argument("--publish", action="store_true", help="store the report in the bucket for the web page")
    args = parser.parse_args()
    # A report made from test files must never reach the public page.
    if args.publish and args.store:
        parser.error("--publish works only with the forecasts of the bucket, not with --store")
    store = predict.LocalStore(args.store) if args.store else predict.BucketStore()
    table, data = feature_store.load_features(path=args.features)
    # Refused, like in unseen.py (agreed on 21.12.2026): the numbers of docs/ms4_summary.pdf
    # come from this command, and numbers from a table that no data version gives back
    # could not be checked by anyone.
    if not feature_store.is_proven(data):
        raise SystemExit(f"the table is not a proven data version (DVC match {data['data_matches_dvc']}); run dvc pull first")
    print(f"data: tag {data['data_tag']}, commit {data['data_commit'][:7]}, DVC match {data['data_matches_dvc']}")
    result = report(store, table, predict.now(), data)
    print(json.dumps(result, indent=1, allow_nan=False))
    if args.publish:
        print(f"stored for the web page: {store_report(result)}")


# Runs main() only when the file is started as a script, not when it is imported.
if __name__ == "__main__":
    main()
