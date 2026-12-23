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
     and the gate (forecasting.temperature_for_rows), and stops if the forecast is not
     plausible (outside 0 to 35 degC, or more than settings.MAX_CHANGE away from the last
     reading),
  6. writes one file into the bucket, gs://lake-geneva-temp-data/forecasts/<S>.json,
     that can be created but never replaced. The bucket's own creation time of the
     file is the publication time; the promise is "before midnight" (PROMISE below),
  7. leaves one attempt file under attempts/<S>/ for EVERY run, also one that
     publishes nothing: who started it, when, what happened (MS3 editorial point A1).

    python -m lakegeneva.inference.predict                        # into the bucket
    python -m lakegeneva.inference.predict --store test_run       # into test_run/forecasts and test_run/attempts
    python -m lakegeneva.inference.predict --store test_run --allow-unproven  # the same without the bucket key (README, "How to run")
    python -m lakegeneva.inference.predict --last-chance          # the catch-up run: a delayed evening is an error
    python -m lakegeneva.inference.predict --service-day 2026-12-20  # the evening decided by the workflow
"""
# Why the bucket and not a file in Git: the course rule "no data, model files or
# mlruns/ in git" (Repository Guide), and the plan since MS1 (the picture in
# docs/proposal.pdf: "writes predictions to GCS"). The UI and the monitoring read the
# files from there.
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

import argparse  # reads the options --store, --allow-unproven, --last-chance and --service-day
import datetime as dt  # the clock and the dates
import json  # the forecast file
import math  # math.isfinite: the forecast is a real number
import os  # the facts of the GitHub run (environment variables)
import sys  # sys.exit: the exit code that turns the job red or green
from collections.abc import Callable  # type hint: the functions that load the champion and read the clock
from pathlib import Path  # the local folder of a test run
from typing import NamedTuple, Protocol  # the result of publish; what a store must be able to do
from zoneinfo import ZoneInfo  # the Swiss clock: when the forecast day is over

import pandas as pd  # the feature table

from lakegeneva.common import baselines, feature_store, features, forecasting, winter_policy  # shared definitions
from lakegeneva.common.settings import MAX_CHANGE  # the limit of gate check G4, here for every single forecast
from lakegeneva.features import check_fresh  # the issue-day rule of the feature pipeline
from lakegeneva.training import track, train  # the registered model's name and alias; the winter part's name

# The bucket of the project (the same as the DVC remote in .dvc/config) and the folder
# inside it. DVC keeps its own files under dvc/, so forecasts/ never mixes with them.
BUCKET = "lake-geneva-temp-data"
PREFIX = "forecasts"
# The layout of a forecast file. A reader (UI, monitoring) can check it, and a later
# change of the layout gets a new number instead of silently new meanings.
SCHEMA_VERSION = 1
# Every run of this script leaves one small attempt file under attempts/<S>/ (MS3
# editorial point A1: "log start times"): who started the run, when, what happened and
# how many readings there were. A run that publishes nothing (pending, already, error)
# leaves one too, so a late or missing forecast shows WHY. Create-only, like forecasts.
ATTEMPTS_PREFIX = "attempts"
ATTEMPT_SCHEMA_VERSION = 1
# The promised publication time (MS3 editorial point A1), fixed on 20.12.2026 before any
# evening was counted: the forecast for tomorrow is in the bucket before midnight, Swiss
# time, at the end of the issue evening S. Measured with the bucket's own creation time
# of the forecast file. A later forecast (still before the forecast day is over) is
# "late"; no file at all is "missing".
PROMISE = "before midnight, Swiss time, at the end of the issue evening"


class ForecastError(Exception):
    """The forecast must not be published: the job turns red, nothing is written."""


class Result(NamedTuple):
    """What publish did. outcome: "published", "already" or "pending"; text: for the log;
    stored_at: the bucket's creation time of the forecast file of S, whether THIS run
    stored it ("published") or an earlier one ("already"); None while there is none."""

    outcome: str
    text: str
    stored_at: dt.datetime | None = None


class Store(Protocol):
    """Where files are kept: the bucket, or a local folder for test runs. Files are named
    like "2026-12-20.json" (a forecast) or "2026-12-20/20261220T191702Z_123_1.json" (an attempt)."""

    def exists(self, name: str) -> bool: ...

    def read(self, name: str) -> str: ...

    def create(self, name: str, text: str) -> dt.datetime | None: ...

    def created(self, name: str) -> dt.datetime | None: ...

    def where(self, name: str) -> str: ...


def file_name(day: dt.date) -> str:
    """The name of the forecast file of issue day `day`: 2026-12-20.json."""
    return f"{day.isoformat()}.json"


class LocalStore:
    """Files in a local folder (test runs and the tests). Create-only, like the bucket."""

    def __init__(self, folder: Path | str) -> None:
        self.folder = Path(folder)

    def where(self, name: str) -> str:
        return str(self.folder / name)

    def exists(self, name: str) -> bool:
        return (self.folder / name).exists()

    def read(self, name: str) -> str:
        return (self.folder / name).read_text(encoding="utf-8")

    def create(self, name: str, text: str) -> dt.datetime | None:
        """Write the file only if it does not exist yet. Returns its creation time, or None if it existed (unchanged)."""
        path = self.folder / name
        # An attempt file sits in a sub-folder per evening: create that folder too.
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Mode "x": create, or fail if the file exists. Never "w", which overwrites.
            with open(path, "x", encoding="utf-8", newline="\n") as file:
                file.write(text)
        except FileExistsError:
            return None
        # The time the file system gives the written file (the local "bucket time").
        return self.created(name)

    def created(self, name: str) -> dt.datetime | None:
        """When the file was written (None: there is no such file)."""
        path = self.folder / name
        return dt.datetime.fromtimestamp(path.stat().st_mtime, dt.UTC) if path.exists() else None


class BucketStore:
    """Files in the project's bucket on Google Cloud Storage, under one prefix. Create-only."""

    def __init__(self, bucket: str = BUCKET, prefix: str = PREFIX, client: object | None = None) -> None:
        # Imported here: only this store needs the package, a local test run does not.
        from google.cloud import storage

        # The key comes from GOOGLE_APPLICATION_CREDENTIALS (the same service account as
        # DVC; in GitHub the secret GCP_SA_KEY, written to a temp file by the workflow).
        self.bucket = (client or storage.Client()).bucket(bucket)
        self.name = bucket
        self.prefix = prefix

    def path(self, name: str) -> str:
        return f"{self.prefix}/{name}"

    def where(self, name: str) -> str:
        return f"gs://{self.name}/{self.path(name)}"

    def exists(self, name: str) -> bool:
        return self.bucket.blob(self.path(name)).exists()

    def read(self, name: str) -> str:
        return self.bucket.blob(self.path(name)).download_as_text(encoding="utf-8")

    def create(self, name: str, text: str) -> dt.datetime | None:
        """Upload the file only if no file of that name exists. Returns the bucket's creation time, or None if it existed."""
        from google.api_core.exceptions import PreconditionFailed

        blob = self.bucket.blob(self.path(name))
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

    def created(self, name: str) -> dt.datetime | None:
        """The bucket's creation time of an existing file (None: there is no such file)."""
        blob = self.bucket.get_blob(self.path(name))
        return blob.time_created if blob is not None else None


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


def promised_by(service: dt.date) -> dt.datetime:
    """The latest publication time the promise allows for the forecast of evening S: midnight at its end, Swiss time."""
    return end_of_day(service)


def on_time(published: dt.datetime, service: dt.date) -> bool:
    """Was the forecast of S published as promised (PROMISE)? `published`: the bucket's creation time."""
    return published < promised_by(service)


def run_facts() -> dict:
    """The facts of the GitHub run that publishes (MS3 editorial point A1: start times and triggers)."""
    # GitHub sets GITHUB_EVENT_NAME, GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT itself; the
    # workflow adds the rest. On a laptop they are missing: then the file says so.
    # Four separate times, so a late forecast shows where the time went (review of
    # 20.12.2026): when the scheduler asked GitHub (requested), when GitHub created the
    # run (created), when this job started, and - in the forecast file's storage facts -
    # when the bucket stored the forecast.
    return {
        "trigger": os.environ.get("GITHUB_EVENT_NAME", "not on GitHub"),
        # Who started the run: "cloud-scheduler", "github-schedule" or "manual".
        "source": os.environ.get("RUN_SOURCE") or "unknown",
        "schedule": os.environ.get("FORECAST_SCHEDULE") or "none",
        "github_run_id": os.environ.get("GITHUB_RUN_ID", "none"),
        "github_run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "none"),
        "requested_at_utc": os.environ.get("REQUESTED_AT") or "none",
        "run_created_at_utc": os.environ.get("RUN_CREATED_AT") or "unknown",
        "job_started_at_utc": os.environ.get("JOB_STARTED_AT", "unknown"),
    }


def check_published(text: str, service: dt.date, allow_unproven: bool = False) -> dict:
    """The forecast file of S that is already there: it must be a sound forecast of S, or ForecastError.

    allow_unproven: only for the files of a local test run (see publish).
    """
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
    proven = feature_store.is_proven(data) and data["data_md5"] not in ("", "unknown", "not a DVC version")
    if not (proven or allow_unproven):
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
    allow_unproven: bool = False,
) -> Result:
    """Publish the forecast of the service evening, once. Returns a Result (outcome, text, published_at).

    outcome: "published", "already" (a sound file for S exists, nothing changed) or
    "pending" (a delayed evening: no inputs for tomorrow yet, nothing written). Raises
    ForecastError when the forecast must not be published (the job turns red).
    time: the clock at the start of the run (it names the service evening if `service`
    is not given). service: the evening the workflow decided in its first job.
    last_chance: True in the morning catch-up run: a still delayed evening is then
    an error, so a missing forecast is never quiet. clock: read again just before the
    upload, for made_at_utc (default: now()). allow_unproven: only for a test run into
    a local folder: also use a table that DVC does not prove (see main).
    """
    # main() refuses allow_unproven for the bucket already. This second check stands in the
    # function that writes, so that no other caller can get round the first one (review of
    # 23.12.2026: a direct call reached a fake bucket).
    if allow_unproven and not isinstance(store, LocalStore):
        raise ValueError("allow_unproven works only with a local folder, never with the bucket")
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
    name = file_name(service)
    if store.exists(name):
        check_published(store.read(name), service, allow_unproven)
        # Its storage time goes into this run's attempt file too: then every attempt
        # carries the real publication time (review of 20.12.2026).
        return Result(
            "already", f"the forecast of {service:%d.%m.%Y} is already published: {store.where(name)}", store.created(name)
        )
    # 2. Only a data version that DVC proves and a commit or tag gives back, like a
    #    registered model (track.py): every forecast names exactly the data it used.
    if not (feature_store.is_proven(data) or allow_unproven):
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
        return Result("pending", text)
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
    # A forecast that is not plausible is not published, because the file could never be
    # replaced (deep reviews of 22.12.2026: a test model that was 100 degC too high got
    # its forecast stored). Two limits:
    # (a) 0 to 35 degC, the limits of the water readings (features.PLAUSIBLE_WATER). Without
    #     them, a broken model could publish -0.40 degC in winter or 36 degC in summer: both
    #     can be near enough to the last reading for (b) (review of 23.12.2026).
    # (b) Not more than MAX_CHANGE away from the last reading, the limit of gate check G4.
    #     G4 looks at the newest 7 days, once, before a promotion. This check looks at every
    #     forecast, so also after a promotion by hand, and in March, when the summer part of
    #     the winter policy answers for the first time.
    # (b) is a safety limit for the model, not a law of nature: on 4 of the 677 test days the
    # lake itself changed more (8.29 degC on 06.07.2025). The model never comes near it: the
    # largest change it forecast in the walk-forward test is 0.92 degC (697 days from
    # 21.01.2025 on).
    persistence = float(baselines.persistence(row).iloc[0])
    low, high = features.PLAUSIBLE_WATER["water_temp_c"]
    if not low <= forecast <= high or abs(forecast - persistence) > MAX_CHANGE:
        raise ForecastError(
            f"the champion v{model['version']} forecasts {forecast:.2f} degC (last reading: {persistence:.2f} degC). That is "
            f"outside {low} to {high} degC or more than {MAX_CHANGE:.2f} degC away from the last reading, so it is not published. "
            f"If the model is broken, bring an older version back with the workflow 'Promote by hand'"
        )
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
        "persistence_degC": persistence,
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
    created = store.create(name, json.dumps(record, indent=2) + "\n")
    if created is None:
        check_published(store.read(name), service, allow_unproven)
        # With a lost answer to this run's own upload, the file IS this run's forecast:
        # its storage time is kept, so the evidence of the publication is not lost
        # (review of 20.12.2026; the report reads the forecast files' own times anyway).
        return Result(
            "already",
            f"another run (or a retried upload of this run) published the forecast of {service:%d.%m.%Y} first: "
            f"{store.where(name)}",
            store.created(name),
        )
    promise = "on time" if on_time(created, service) else "LATE (promise: " + PROMISE + ")"
    return Result(
        "published",
        f"forecast for {target:%d.%m.%Y}: {forecast:.2f} degC (persistence {record['persistence_degC']:.2f}), "
        f"{model['name']} v{model['version']} ({record['model']['part']}), data {data.get('data_tag')}; "
        f"published {created.astimezone(dt.UTC).isoformat(timespec='seconds')} (storage time), {promise}: "
        f"{store.where(name)}",
        created,
    )


def attempt_name(service: dt.date, logged: dt.datetime, facts: dict) -> str:
    """The name of an attempt file: one per run, in a folder per evening, in the order of the runs."""
    # The time first, so the files of one evening are listed in the order of the runs.
    # The GitHub run number and its attempt (a re-run of the same run is attempt 2) make
    # the name unique; a laptop run uses its process number instead.
    run = facts.get("github_run_id", "none")
    who = f"local-{os.getpid()}" if run == "none" else f"{run}_{facts.get('github_run_attempt', 'none')}"
    return f"{service.isoformat()}/{logged.astimezone(dt.UTC):%Y%m%dT%H%M%SZ}_{who}.json"


def live_readings() -> int | None:
    """The readings before 18:00 that BAFU itself had for S when the job "ready" asked it (None: not asked)."""
    # Set by the workflow from the job "ready". It is not the count in the stored table:
    # when "ready" decides that BAFU is not ready yet, the table is not rebuilt, so only
    # this number shows how far BAFU was (review of 20.12.2026).
    value = os.environ.get("BAFU_READINGS", "")
    return int(value) if value.isdigit() else None


def attempt_record(
    service: dt.date,
    result: Result,
    started: dt.datetime,
    last_chance: bool,
    readings: int | None,
    facts: dict,
    logged: dt.datetime,
) -> dict:
    """The attempt file of one run: what it tried for evening S, when, and what happened."""
    stored = result.stored_at
    return {
        "schema_version": ATTEMPT_SCHEMA_VERSION,
        "service_day": service.isoformat(),
        "target_day": (service + dt.timedelta(days=1)).isoformat(),
        # published / already / pending / error, and the reason in words.
        "outcome": result.outcome,
        "text": result.text,
        "last_chance": last_chance,
        "promise": PROMISE,
        "promised_by_utc": promised_by(service).astimezone(dt.UTC).isoformat(timespec="seconds"),
        # The bucket's creation time of the forecast file of S as this run found or made
        # it ("outcome" says which), and whether that kept the promise. None: no file yet.
        "forecast_stored_at_utc": stored.astimezone(dt.UTC).isoformat(timespec="seconds") if stored else None,
        "on_time": on_time(stored, service) if stored else None,
        # Two counts of the readings of S before 18:00: in the table this run used, and at
        # BAFU itself when the job "ready" asked (None if this run did not read them).
        "readings_stored_table": readings,
        "readings_bafu_live": live_readings(),
        "started_at_utc": started.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "logged_at_utc": logged.astimezone(dt.UTC).isoformat(timespec="seconds"),
        "code_commit": track.git_commit(),
        "run": facts,
    }


def write_attempt(store: Store, name: str, record: dict) -> None:
    """Store the attempt file. A failure only warns: the forecast itself matters more than its log."""
    try:
        if store.create(name, json.dumps(record, indent=2) + "\n") is None:
            print(f"::warning title=Attempt not logged::{store.where(name)} exists already")
    except Exception as problem:  # any failure of the log must not hide the outcome of the forecast itself
        print(f"::warning title=Attempt not logged::{type(problem).__name__}: {problem}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", help="a local folder instead of the bucket (a test run)")
    parser.add_argument(
        "--allow-unproven",
        action="store_true",
        help="only with --store: also use a table that DVC does not prove (rebuilt without the bucket key)",
    )
    parser.add_argument("--last-chance", action="store_true", help="the catch-up run: a delayed evening is an error")
    # type=dt.date.fromisoformat turns "2026-12-20" into a date object.
    parser.add_argument(
        "--service-day", type=dt.date.fromisoformat, help="the service evening S, YYYY-MM-DD (default: from the clock)"
    )
    args = parser.parse_args()
    # Somebody without the bucket key can rebuild the feature table and load the champion
    # (both are public), but DVC cannot prove a rebuilt table. Before, this script stopped
    # there, so nobody else could try it (deep review of 23.12.2026). The exception is for
    # a local folder only, and the file then says "unknown" as its data version: a forecast
    # in the bucket always names a proven one.
    if args.allow_unproven and not args.store:
        parser.error("--allow-unproven works only with --store, never for the bucket")
    started = now()
    # The evening is named here (not only inside publish), so that also a run that fails
    # before publish leaves its attempt file in the folder of the right evening.
    service = args.service_day or check_fresh.service_day(started)
    facts = run_facts()
    if args.store:
        # A test run: the same two folders as in the bucket, inside the given folder.
        forecasts, attempts = LocalStore(Path(args.store) / PREFIX), LocalStore(Path(args.store) / ATTEMPTS_PREFIX)
    else:
        forecasts, attempts = BucketStore(), BucketStore(prefix=ATTEMPTS_PREFIX)
    readings = None

    def log(result: Result) -> None:
        # One clock reading for both, so the file name and "logged_at_utc" always agree.
        logged = now()
        record = attempt_record(service, result, started, args.last_chance, readings, facts, logged)
        write_attempt(attempts, attempt_name(service, logged, facts), record)

    try:
        # The checked-out data version (dvc pull in the workflow), with its proof.
        table, data = feature_store.load_features()
        readings = check_fresh.readings_before_cutoff(table, service)
        result = publish(
            forecasts,
            table,
            data,
            started,
            last_chance=args.last_chance,
            champion=load_champion,
            facts=facts,
            service=service,
            allow_unproven=args.allow_unproven,
        )
    except ForecastError as problem:
        log(Result("error", str(problem)))
        # The job turns red. "::error" puts the text in the run summary.
        print(f"::error title=No forecast published::{problem}")
        sys.exit(1)
    except Exception as problem:
        # Anything else (DagsHub does not answer, the bucket cannot be reached ...) is
        # logged as an error too, then raised again, so the job turns red with the full
        # traceback (review of 20.12.2026: not only ForecastError).
        log(Result("error", f"{type(problem).__name__}: {problem}"))
        raise
    log(result)
    if result.outcome == "pending":
        # Green, with a warning in the run summary: a later try or the catch-up run tries again.
        print(f"::warning title=Forecast pending::{result.text}")
    elif result.outcome == "published" and not on_time(result.stored_at, service):
        # Green too, because there is a forecast. But if the scheduler in Google Cloud stops,
        # GitHub's own late timetable still publishes, and before, only a line in the log said
        # that the promise was broken (deep review of 23.12.2026).
        print(f"::warning title=Forecast late::{result.text}")
    else:
        print(result.text)


if __name__ == "__main__":
    main()
