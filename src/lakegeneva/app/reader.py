"""What the web page reads: the published forecasts and the monitoring report, from the bucket.

The page makes no forecast, and the mean errors come from the report. The inference job
writes the forecasts (inference/predict.py), the monitoring job writes the report
(monitoring/served.py), and the page shows what is in these files. So it can never show
another forecast or mean error than the published one. Only the absolute errors of the
single days are calculated on the page (page.py), from the numbers in the report.

    forecasts/<S>.json       one file per evening S, created once, never changed
    monitoring/report.json   the newest report, replaced after every evening run
"""
# Why this file does not simply import predict.py and served.py: they need MLflow and
# scikit-learn (6 seconds to load, measured on 22.12.2026). A visitor would wait for
# that each time Cloud Run starts the page again after a quiet hour. The few names and
# version numbers below are therefore written a second time, and
# tests/test_app_reader.py checks that they are equal to the ones of the pipelines.

import datetime as dt  # the dates and the clock
import json  # the files are JSON
import math  # math.isfinite: a real number
import os  # the environment variable for test files
from pathlib import Path  # a local folder instead of the bucket
from typing import NamedTuple, Protocol  # small fixed records; what a place with files must be able to do
from zoneinfo import ZoneInfo  # the Swiss clock: which day is "tomorrow"

BUCKET = "lake-geneva-temp-data"
FORECASTS = "forecasts"
REPORT = "monitoring/report.json"
# The layouts this page understands (SCHEMA_VERSION in predict.py, REPORT_VERSION in served.py).
FORECAST_VERSION = 1
REPORT_VERSION = 1
# The Swiss calendar day, like everywhere in this project.
TIMEZONE = ZoneInfo("Europe/Zurich")
# A folder with the same two paths as the bucket: for the tests, CI and work without a key.
FOLDER_VARIABLE = "LAKEGENEVA_APP_DATA"
# How many forecasts the page reads: enough for every day of the chart (page.CHART_DAYS).
MAX_FORECASTS = 31
# The report is written after every evening run (20:12 to 23:42) and after the morning
# run (06:17), so the longest normal gap is about 14 hours. Older than a day: something stopped.
REPORT_MAX_AGE = dt.timedelta(hours=24)


class Forecast(NamedTuple):
    """One published forecast, as the page needs it."""

    target_day: dt.date
    forecast: float
    last_reading: float
    model_version: str
    part: str
    data_tag: str
    published: dt.datetime


class Report(NamedTuple):
    """The monitoring report, with everything the page shows from it."""

    made: dt.datetime
    newest_data: str  # the issue day of the newest feature table
    stale: bool  # the table is more than one evening behind
    means: dict[dt.date, float]  # the measured mean of each day
    days: list[dict]  # the live window: target_day, status, model_version, forecast, persistence, label
    scored: int  # how many of these days have a measured mean
    mae_model: float | None  # None: no day is scored yet
    mae_persistence: float | None
    first_evening: dt.date | None  # the first evening of the punctuality count
    counted: int  # the evenings whose result is known
    on_time: int
    by_scheduler: int  # how many of the on-time forecasts the Cloud Scheduler published


class Files(Protocol):
    """A place with the files: the bucket, or a local folder."""

    def names(self, folder: str) -> list[tuple[str, dt.datetime]]: ...

    def read(self, name: str) -> str | None: ...


class Folder:
    """The files in a local folder (tests, CI, work without a key)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def names(self, folder: str) -> list[tuple[str, dt.datetime]]:
        """The JSON files of a folder and when each was written."""
        found = sorted((self.path / folder).glob("*.json"))
        return [(f"{folder}/{file.name}", dt.datetime.fromtimestamp(file.stat().st_mtime, dt.UTC)) for file in found]

    def read(self, name: str) -> str | None:
        """The text of a file, or None if there is no such file."""
        file = self.path / name
        return file.read_text(encoding="utf-8") if file.exists() else None


class Bucket:
    """The files in the project's bucket. The page has only the right to read it."""

    def __init__(self) -> None:
        # Imported here: with a local folder nobody needs Google's package or a key.
        from google.cloud import storage

        # On Cloud Run the key-less identity of the service; on a laptop the key file
        # named in GOOGLE_APPLICATION_CREDENTIALS.
        self.bucket = storage.Client().bucket(BUCKET)

    def names(self, folder: str) -> list[tuple[str, dt.datetime]]:
        """The JSON files of a folder and the bucket's creation time of each (the publication time)."""
        # Only .json, like Folder.names: "Create folder" in Google's web console leaves an
        # empty object named "forecasts/", and the page would call it a forecast that
        # cannot be read (review of 22.12.2026).
        blobs = self.bucket.list_blobs(prefix=f"{folder}/")
        return [(blob.name, blob.time_created) for blob in blobs if blob.name.endswith(".json")]

    def read(self, name: str) -> str | None:
        """The text of a file, or None if there is no such file."""
        from google.cloud.exceptions import NotFound

        try:
            return self.bucket.blob(name).download_as_text(encoding="utf-8")
        except NotFound:
            return None


def open_files() -> Files:
    """The local folder named in LAKEGENEVA_APP_DATA, otherwise the bucket."""
    folder = os.environ.get(FOLDER_VARIABLE)
    return Folder(folder) if folder else Bucket()


def now() -> dt.datetime:
    """The time now, in Swiss time (a function, so the tests can set another time)."""
    return dt.datetime.now(TIMEZONE)


def number(value: object) -> float | None:
    """A number of a file: null stays None ("no value yet"); anything that is not a real number is a ValueError."""
    if value is None:
        return None
    # float("8.5") would work, but a number written as text means that the file is not
    # what the pipelines write. True is a number for Python (1), not for us.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{value!r} is not a number")
    return float(value)


def temperature(value: object) -> float:
    """A number that must be there: null is a ValueError too."""
    result = number(value)
    if result is None:
        raise ValueError("a temperature is missing")
    return result


def count(value: object) -> int:
    """A number of days or evenings: a whole number from 0, nothing else."""
    # Not int(value): it would turn true into 1, "3" into 3 and 2.7 into 2 without a word,
    # and the page would show a number that nobody wrote (review of 22.12.2026).
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{value!r} is not a count")
    return value


def check_layout(version: object, expected: int) -> None:
    """Stops with a ValueError unless the file has the layout this page understands."""
    # `is True` is asked separately: in Python True == 1, so "schema_version": true would
    # pass as layout 1 (the same check as in predict.py; review of 22.12.2026).
    if isinstance(version, bool) or version != expected:
        raise ValueError(f"layout {version!r}, expected {expected}")


def data_name(data: dict) -> str:
    """The name of a data version: its tag, or the short number of its commit if it has no tag."""
    # A second version of the same day keeps its commit but gets no tag (tag_data.py). Then
    # the file says "none", and "data version none" on the page would help nobody (deep
    # review of 22.12.2026).
    tag = str(data["data_tag"])
    return f"commit {str(data['data_commit'])[:7]}" if tag == "none" else tag


def parse_forecast(text: str | None, published: dt.datetime) -> Forecast:
    """The forecast file as a Forecast. Raises ValueError if the page cannot trust it."""
    # KeyError and TypeError (a missing or wrong field) become ValueError, so the caller
    # has to know only one kind of problem.
    try:
        record = json.loads(text or "")
        check_layout(record["schema_version"], FORECAST_VERSION)
        return Forecast(
            target_day=dt.date.fromisoformat(record["target_day"]),
            forecast=temperature(record["forecast_degC"]),
            # "Persistence" is the last reading before 18:00: the simple forecast to beat.
            last_reading=temperature(record["persistence_degC"]),
            model_version=str(record["model"]["version"]),
            part=str(record["model"]["part"]),
            data_tag=data_name(record["data"]),
            published=published,
        )
    except (KeyError, TypeError, AttributeError) as problem:
        raise ValueError(f"{type(problem).__name__}: {problem}") from problem


def read_forecasts(files: Files) -> tuple[list[Forecast], list[str]]:
    """The newest published forecasts, oldest first, and the names of files that cannot be read."""
    # The file names are dates (2026-12-21.json), so the order of the names is the order of the days.
    newest = sorted(files.names(FORECASTS))[-MAX_FORECASTS:]
    forecasts, broken = [], []
    for name, published in newest:
        try:
            forecasts.append(parse_forecast(files.read(name), published))
        except ValueError as problem:
            # One broken file must not take the page down, but it is not hidden either.
            print(f"cannot read {name}: {problem}", flush=True)
            broken.append(name)
    return forecasts, broken


def parse_report(text: str) -> Report:
    """The report file as a Report. Raises ValueError if anything the page shows is missing or wrong."""
    # Everything is checked HERE, before the page draws the first tile. A first version
    # checked only the version number: a report without its time then stopped the page in
    # the middle with an error message (review of 22.12.2026).
    try:
        record = json.loads(text)
        check_layout(record["report_version"], REPORT_VERSION)
        made = dt.datetime.fromisoformat(record["made_at_utc"])
        if made.tzinfo is None:
            raise ValueError("the time of the report has no time zone")
        if not isinstance(record["stale"], bool):
            raise ValueError(f"stale is {record['stale']!r}")
        # The two live windows are missing on purpose while there is nothing to count
        # (served.report): then there are no days, no errors and 0 evenings.
        accuracy = record.get("rolling_accuracy") or {"summary": {"scored": 0, "mae_served": None, "mae_persistence": None}, "days": []}
        punctuality = record.get("rolling_punctuality") or {"summary": {"first": None, "counted": 0, "on_time": 0, "on_time_by_source": {}}}
        scores, evenings = accuracy["summary"], punctuality["summary"]
        return Report(
            made=made,
            newest_data=str(record["table_issue_day"]),
            stale=record["stale"],
            means={dt.date.fromisoformat(point["day"]): temperature(point["mean"]) for point in record["measured"]},
            days=[
                {"target_day": dt.date.fromisoformat(day["target_day"]), "status": str(day["status"])}
                # A day without a forecast or without a real mean has null here (or, if no
                # day of the window has one, no field at all): both mean "no value".
                | {"model_version": None if day.get("model_version") is None else str(day["model_version"])}
                | {name: number(day.get(name)) for name in ("forecast", "persistence", "label")}
                for day in accuracy["days"]
            ],
            scored=count(scores["scored"]),
            mae_model=number(scores["mae_served"]),
            mae_persistence=number(scores["mae_persistence"]),
            first_evening=dt.date.fromisoformat(evenings["first"]) if evenings["first"] else None,
            counted=count(evenings["counted"]),
            on_time=count(evenings["on_time"]),
            by_scheduler=count(evenings["on_time_by_source"].get("cloud-scheduler", 0)),
        )
    except (KeyError, TypeError, AttributeError) as problem:
        raise ValueError(f"{type(problem).__name__}: {problem}") from problem


def read_report(files: Files) -> Report | None:
    """The newest monitoring report, or None if there is none or this page cannot read it."""
    text = files.read(REPORT)
    if text is None:
        return None
    try:
        return parse_report(text)
    except ValueError as problem:
        # The reason goes to the log of Cloud Run; the page says that there is no report.
        print(f"cannot read {REPORT}: {problem}", flush=True)
        return None


def report_age(report: Report, time: dt.datetime) -> dt.timedelta:
    """How old the report is."""
    return time - report.made
