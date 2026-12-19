"""Inference pipeline: tomorrow's forecast with the champion, published once (MS3 editorial point E1).

Every evening, after the feature pipeline has stored the new data version (job
"forecast" in .github/workflows/feature-pipeline.yml), this script:

  1. takes the service evening S (the evening this run is for; given by the workflow,
     or from the clock) and stops if the forecast of S is already published, after
     checking that the published file is sound,
  2. reads the feature table of the checked-out data version and requires that DVC
     proves it,
  3. requires the row of S itself (issue day D = S): on a delayed evening (D = S-1) the
     inputs for tomorrow are not there yet, so nothing is published,
  4. loads the champion from the MLflow registry by its version number,
  5. forecasts tomorrow's mean (S+1) with the same function as the walk-forward test
     and the gate (forecasting.temperature_for_rows),
  6. writes one file into the bucket, gs://lake-geneva-temp-data/forecasts/<S>.json,
     that can be created but never replaced. The bucket's own creation time of the
     file is the publication time.

    python -m lakegeneva.inference.predict                        # into the bucket
    python -m lakegeneva.inference.predict --store forecasts      # into a local folder (a test run)
    python -m lakegeneva.inference.predict --last-chance          # the catch-up run: a delayed evening is an error
    python -m lakegeneva.inference.predict --service-day 2026-12-20  # the evening decided by the workflow
"""
# Why the bucket and not a file in Git: the course rule "no data, model files or
# mlruns/ in git" (Repository Guide), and the plan since MS1 (docs/architecture.png:
# "writes predictions to GCS"). The UI and the monitoring read the files from there.
#
# Why one file per evening, create-only: a published forecast is what was served. It
# must never change afterwards, also not by a second run of the same evening or by a
# new champion. The bucket refuses to create a file that already exists
# (if_generation_match=0), so even two runs at the same moment cannot both write.
#
# The publication time is the time the BUCKET gives the file when it is created
# (timeCreated), not a time this code writes into the file: the code cannot know when
# its upload arrives, and loading the champion can take a while. A clock time taken
# at the start of the run counted a forecast that arrived at 00:00:20 as published at
# 23:59:55 (review of 19.12.2026). The file keeps "made_at_utc" (when the forecast was
# made, just before the upload) only as a note.

import argparse  # reads the options --store, --last-chance and --service-day
import datetime as dt  # the clock and the dates
import json  # the forecast file
import math  # math.isfinite: the forecast is a real number
import os  # the facts of the GitHub run (environment variables)
import sys  # sys.exit: the exit code that turns the job red or green
from collections.abc import Callable  # type hint: the functions that load the champion and read the clock
from pathlib import Path  # the local folder of a test run
from typing import Protocol  # type hint: what a store must be able to do
from zoneinfo import ZoneInfo  # the Swiss clock: when the forecast day is over

import pandas as pd  # the feature table

from lakegeneva.common import baselines, feature_store, features, forecasting, winter_policy  # shared definitions
from lakegeneva.features import check_fresh  # the issue-day rule of the feature pipeline
from lakegeneva.training import track, train  # the registered model's name and alias; the winter part's name

# The bucket of the project (the same as the DVC remote in .dvc/config) and the folder
# inside it. DVC keeps its own files under dvc/, so forecasts/ never mixes with them.
BUCKET = "lake-geneva-temp-data"
PREFIX = "forecasts"
# The layout of a forecast file. A reader (UI, monitoring) can check it, and a later
# change of the layout gets a new number instead of silently new meanings.
SCHEMA_VERSION = 1


class ForecastError(Exception):
    """The forecast must not be published: the job turns red, nothing is written."""


class Store(Protocol):
    """Where the forecasts are kept: the bucket, or a local folder for test runs."""

    def exists(self, day: dt.date) -> bool: ...

    def read(self, day: dt.date) -> str: ...

    def create(self, day: dt.date, text: str) -> dt.datetime | None: ...

    def where(self, day: dt.date) -> str: ...


def file_name(day: dt.date) -> str:
    """The name of the forecast file of issue day `day`: 2026-12-20.json."""
    return f"{day.isoformat()}.json"


class LocalStore:
    """Forecast files in a local folder (test runs and the tests). Create-only, like the bucket."""

    def __init__(self, folder: Path | str) -> None:
        self.folder = Path(folder)

    def where(self, day: dt.date) -> str:
        return str(self.folder / file_name(day))

    def exists(self, day: dt.date) -> bool:
        return (self.folder / file_name(day)).exists()

    def read(self, day: dt.date) -> str:
        return (self.folder / file_name(day)).read_text(encoding="utf-8")

    def create(self, day: dt.date, text: str) -> dt.datetime | None:
        """Write the file only if it does not exist yet. Returns its creation time, or None if it existed (unchanged)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / file_name(day)
        try:
            # Mode "x": create, or fail if the file exists. Never "w", which overwrites.
            with open(path, "x", encoding="utf-8", newline="\n") as file:
                file.write(text)
        except FileExistsError:
            return None
        # The time the file system gives the written file (the local "bucket time").
        return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC)


class BucketStore:
    """Forecast files in the project's bucket on Google Cloud Storage. Create-only."""

    def __init__(self, bucket: str = BUCKET, prefix: str = PREFIX, client: object | None = None) -> None:
        # Imported here: only this store needs the package, a local test run does not.
        from google.cloud import storage

        # The key comes from GOOGLE_APPLICATION_CREDENTIALS (the same service account as
        # DVC; in GitHub the secret GCP_SA_KEY, written to a temp file by the workflow).
        self.bucket = (client or storage.Client()).bucket(bucket)
        self.name = bucket
        self.prefix = prefix

    def path(self, day: dt.date) -> str:
        return f"{self.prefix}/{file_name(day)}"

    def where(self, day: dt.date) -> str:
        return f"gs://{self.name}/{self.path(day)}"

    def exists(self, day: dt.date) -> bool:
        return self.bucket.blob(self.path(day)).exists()

    def read(self, day: dt.date) -> str:
        return self.bucket.blob(self.path(day)).download_as_text(encoding="utf-8")

    def create(self, day: dt.date, text: str) -> dt.datetime | None:
        """Upload the file only if no file of that name exists. Returns the bucket's creation time, or None if it existed."""
        from google.api_core.exceptions import PreconditionFailed

        blob = self.bucket.blob(self.path(day))
        try:
            # if_generation_match=0: "only if there is no object with this name yet". The
            # bucket itself checks it, in the same step as the upload, so two runs at the
            # same moment cannot both write (Google Cloud Storage request preconditions).
            blob.upload_from_string(text, content_type="application/json", if_generation_match=0)
        except PreconditionFailed:
            return None
        # The bucket's answer to the upload holds the object's facts, timeCreated among
        # them. If it does not, they are asked for once more.
        if blob.time_created is None:
            blob.reload()
        return blob.time_created


def now() -> dt.datetime:
    """The time now, in UTC (a function, so the tests can set another time)."""
    return dt.datetime.now(dt.UTC)


def load_champion(name: str = track.MODEL_NAME, alias: str = track.CHAMPION) -> dict:
    """The champion: its model, version number, run and last training row, read from the MLflow registry."""
    import mlflow
    import mlflow.pyfunc  # loads any version: a scikit-learn pipeline (v1-v8) or the winter policy

    client = mlflow.MlflowClient()
    # First the version the alias points to, then that version by its NUMBER. With
    # "@champion" a move of the alias in between could load another version than the
    # one written into the forecast file (the same lesson as track.champion_info).
    version = client.get_model_version_by_alias(name, alias)
    run = client.get_run(version.run_id)
    return {
        "name": name,
        "version": str(version.version),
        "run_id": version.run_id,
        # The newest row the model learned from (logged by track.log_run for every run).
        "last_row": run.data.params.get("last_row"),
        "model": mlflow.pyfunc.load_model(f"models:/{name}/{version.version}"),
    }


def answering_part(model: forecasting.RegisteredPredictor, issue_day: dt.date) -> str:
    """Which model answered: "full", or the winter part ("water_only") of the winter policy."""
    # From the model itself, not from the calendar: versions 1-8 are the full model
    # alone and answer in December too (a review on 19.12.2026 asked for this).
    if winter_policy.MONTH_COLUMN not in forecasting.input_columns(model):
        return "full"
    # The winter policy keeps its own months (model_config), so the answer follows the
    # version that answered, also if the months of the code change later.
    months = model.unwrap_python_model().winter_months
    month = winter_policy.forecast_month(pd.DatetimeIndex([pd.Timestamp(issue_day)]))
    return train.WINTER_FEATURE_SET if winter_policy.in_winter(month, months)[0] else "full"


def end_of_day(day: dt.date) -> dt.datetime:
    """Midnight at the end of `day`, Swiss time: from then on the day is over."""
    return dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0, 0), tzinfo=ZoneInfo(features.TIMEZONE))


def run_facts() -> dict:
    """The facts of the GitHub run that publishes (MS3 editorial point A1: start times and triggers)."""
    # GitHub sets GITHUB_EVENT_NAME, GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT itself; the
    # workflow adds the start of the job and the cron line of a scheduled run. On a
    # laptop they are missing: then the file says so.
    return {
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "not on GitHub"),
        "schedule": os.environ.get("FORECAST_SCHEDULE") or "none",
        "github_run_id": os.environ.get("GITHUB_RUN_ID", "none"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "none"),
        "job_started_at_utc": os.environ.get("JOB_STARTED_AT", "unknown"),
    }


def check_published(text: str, service: dt.date) -> dict:
    """The forecast file of S that is already there: it must be a sound forecast of S, or ForecastError."""
    # "A file exists" is not enough to call the evening done: an empty or broken file
    # would hide a missing forecast behind a green job (review of 19.12.2026). The
    # file is never changed here (create-only): a broken one needs a person.
    def broken(reason: str) -> ForecastError:
        return ForecastError(f"the forecast file of {service:%d.%m.%Y} exists but is not a sound forecast ({reason}); it is kept unchanged")

    try:
        record = json.loads(text)
    except ValueError as problem:
        raise broken(f"not JSON: {problem}") from problem
    if not isinstance(record, dict):
        raise broken("not a JSON object")
    # Each check below is exact about the TYPE too. In Python True == 1, so a plain
    # "== 1" would let "schema_version": true pass (found in the review of 19.12.2026).
    version = record.get("schema_version")
    if isinstance(version, bool) or version != SCHEMA_VERSION:
        raise broken(f"schema_version {version!r}, expected {SCHEMA_VERSION}")
    if record.get("issue_day") != service.isoformat() or record.get("target_day") != (service + dt.timedelta(days=1)).isoformat():
        raise broken(f"issue day {record.get('issue_day')!r}, target day {record.get('target_day')!r}")
    # The three numbers the monitoring (MS3 editorial point B2) compares: the forecast and
    # the two free forecasts frozen with it. Each a real, finite number, not true/false.
    for key in ("forecast_degC", "persistence_degC", "target_baseline_degC"):
        value = record.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            raise broken(f"{key} {value!r}")
    # The model that answered: its name, its version NUMBER (a text of digits, as the
    # registry gives it) and which part answered.
    model = record.get("model")
    if not isinstance(model, dict):
        raise broken("no model")
    name, number, part = model.get("name"), model.get("version"), model.get("part")
    if not (isinstance(name, str) and name and isinstance(number, str) and number.isdigit()):
        raise broken(f"model {name!r} version {number!r}")
    if part not in ("full", train.WINTER_FEATURE_SET):
        raise broken(f"model part {part!r}")
    # The data version: written only when DVC proves it (step 2 of publish), so a file
    # with "unknown" data was not written by this code.
    data = record.get("data")
    facts = ("data_md5", "data_commit", "data_tag", "data_matches_dvc")
    if not (isinstance(data, dict) and all(isinstance(data.get(key), str) for key in facts)):
        raise broken("no data version")
    if not feature_store.is_proven(data) or data["data_md5"] in ("", "unknown", "not a DVC version"):
        raise broken(f"data version not proven ({data['data_md5']!r}, DVC match {data['data_matches_dvc']!r})")
    return record


def publish(
    store: Store,
    table: pd.DataFrame,
    data: dict,
    time: dt.datetime,
    last_chance: bool = False,
    champion: Callable[[], dict] = load_champion,
    facts: dict | None = None,
    service: dt.date | None = None,
    clock: Callable[[], dt.datetime] | None = None,
) -> tuple[str, str]:
    """Publish the forecast of the service evening, once. Returns (outcome, text).

    outcome: "published", "already" (a sound file for S exists, nothing changed) or
    "pending" (a delayed evening: no inputs for tomorrow yet, nothing written). Raises
    ForecastError when the forecast must not be published (the job turns red).
    time: the clock at the start of the run (it names the service evening if `service`
    is not given). service: the evening the workflow decided in its first job.
    last_chance: True in the catch-up run (03:00 UTC): a still delayed evening is then
    an error, so a missing forecast is never quiet. clock: read again just before the
    upload, for made_at_utc (default: now()).
    """
    # 1. The service evening S. The workflow decides it once, in its job "ready", and
    #    hands it over: a run that started at 18:59 UTC and reached this job at 19:01
    #    would otherwise check one evening and forecast the next, and the first one
    #    would be missed (review of 19.12.2026). Without it (a manual run), the clock
    #    names it: the evening of the newest scheduled start of the daily job (19:00
    #    UTC), whatever time GitHub really started the run. The forecast of S is for S+1.
    service = service or check_fresh.service_day(time)
    target = service + dt.timedelta(days=1)
    # Published once: a sound file for S means this evening is done. Only the file of S
    # counts. Asking "is the newest issue day published?" instead would see YESTERDAY's
    # file on a delayed evening and stop green, while tonight's forecast was never made
    # (found in the reviews of 19.12.2026).
    if store.exists(service):
        check_published(store.read(service), service)
        return "already", f"the forecast of {service:%d.%m.%Y} is already published: {store.where(service)}"
    # 2. Only a data version that DVC proves and a commit or tag gives back, like a
    #    registered model (track.py): every forecast names exactly the data it used.
    if not feature_store.is_proven(data):
        raise ForecastError(
            f"data version not proven (DVC match: {data.get('data_matches_dvc')}, "
            f"commit: {data.get('data_commit')}, tag: {data.get('data_tag')})"
        )
    # 3. The row of S itself, with every feature: the same rule as the freshness check of
    #    the feature pipeline. D = S-1 ("delayed") only forecasts S, which is already
    #    today: nothing is published, and the catch-up run tries again.
    passed, delayed, text = check_fresh.check_issue_day(table, service)
    if not passed:
        raise ForecastError(text)
    if delayed:
        if last_chance:
            raise ForecastError(f"still delayed in the catch-up run, so no forecast of {target:%d.%m.%Y}: {text}")
        return "pending", text
    # 4. The champion, by its version number.
    model = champion()
    # A model for issue day D may only have learned from rows up to D-2: the label of
    # D-1 is the mean of D, which is not over at 18:00 (train.known_at_18). A champion
    # trained later (for example a retry on Monday after the 06:00 retrain, for
    # Sunday's issue day) would know more than the forecast may (review of 19.12.2026).
    last_row = model.get("last_row")
    if not last_row:
        raise ForecastError(f"the champion v{model['version']} does not name its last training row")
    if pd.Timestamp(last_row).date() > service - dt.timedelta(days=2):
        raise ForecastError(
            f"the champion v{model['version']} learned from rows up to {last_row}, after "
            f"{service - dt.timedelta(days=2):%d.%m.%Y} (two days before the issue day {service:%d.%m.%Y})"
        )
    # 5. The forecast: the last reading plus the change the model predicts, with the
    #    function that the walk-forward test and the gate use (no training-serving skew).
    row = table.loc[[pd.Timestamp(service)]]
    forecast = float(forecasting.temperature_for_rows(model["model"], row).iloc[0])
    if not math.isfinite(forecast):
        raise ForecastError(f"the forecast is not a number ({forecast})")
    # The clock again, now that the champion is loaded and the forecast made: the
    # upload follows right after. A forecast for a day that is already over is not a
    # forecast (with a service evening from the workflow, a very late run could reach it).
    made = (clock or now)()
    if made >= end_of_day(target):
        raise ForecastError(f"{target:%d.%m.%Y} is already over")
    record = {
        "schema_version": SCHEMA_VERSION,
        "issue_day": service.isoformat(),
        "target_day": target.isoformat(),
        "forecast_degC": forecast,
        # The two free forecasts, frozen NOW: if BAFU corrects a reading later, the
        # comparison of this forecast stays the same (a review on 19.12.2026 asked for it).
        "persistence_degC": float(baselines.persistence(row).iloc[0]),
        "target_baseline_degC": float(baselines.target_baseline(row).iloc[0]),
        "model": {
            "name": model["name"],
            "version": model["version"],
            "run_id": model["run_id"],
            "last_training_row": str(last_row),
            "part": answering_part(model["model"], service),
        },
        "data": {key: data.get(key) for key in ("data_md5", "data_commit", "data_tag", "data_matches_dvc", "features_md5")},
        # The inputs as the model got them, so anyone can check the forecast again. And
        # how many 10-minute readings before 18:00 the row had: BAFU sometimes publishes
        # some of them late, so a later run can see more of them (DATACARD.md: one day
        # went from 102 to 108). A late forecast is honest, but it can differ.
        "inputs": {column: float(row[column].iloc[0]) for column in features.FEATURES},
        "readings_before_cutoff": check_fresh.readings_before_cutoff(table, service),
        "code_commit": track.git_commit(),
        # When the forecast was made (a note). The PUBLICATION time is the bucket's
        # creation time of this file (see the top of this file).
        "made_at_utc": made.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "run": facts if facts is not None else run_facts(),
    }
    # 6. Create the file, never replace it. None: the file appeared during this run, and
    #    it stays (after the same soundness check as above). Mostly another run was
    #    faster; it can also be this run's own upload, when the bucket library tried
    #    again because the answer to the first try was lost (a create-only upload is
    #    tried again, and the bucket then refuses the second try).
    created = store.create(service, json.dumps(record, indent=2) + "\n")
    if created is None:
        check_published(store.read(service), service)
        return "already", (
            f"another run (or a retried upload of this run) published the forecast of {service:%d.%m.%Y} first: "
            f"{store.where(service)}"
        )
    return "published", (
        f"forecast for {target:%d.%m.%Y}: {forecast:.2f} degC (persistence {record['persistence_degC']:.2f}), "
        f"{model['name']} v{model['version']} ({record['model']['part']}), data {data.get('data_tag')}; "
        f"published {created.astimezone(dt.UTC).isoformat(timespec='seconds')} (storage time): {store.where(service)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", help="a local folder instead of the bucket (a test run)")
    parser.add_argument("--last-chance", action="store_true", help="the catch-up run: a delayed evening is an error")
    # type=dt.date.fromisoformat turns "2026-12-20" into a date object.
    parser.add_argument(
        "--service-day", type=dt.date.fromisoformat, help="the service evening S, YYYY-MM-DD (default: from the clock)"
    )
    args = parser.parse_args()
    store = LocalStore(args.store) if args.store else BucketStore()
    # The checked-out data version (dvc pull in the workflow), with its proof.
    table, data = feature_store.load_features()
    try:
        outcome, text = publish(
            store, table, data, now(), last_chance=args.last_chance, champion=load_champion, service=args.service_day
        )
    except ForecastError as problem:
        # Red job: GitHub sends an email. "::error" puts the text in the run summary.
        print(f"::error title=No forecast published::{problem}")
        sys.exit(1)
    if outcome == "pending":
        # Green, with a warning in the run summary: the catch-up run tries again.
        print(f"::warning title=Forecast pending::{text}")
    else:
        print(text)


if __name__ == "__main__":
    main()
