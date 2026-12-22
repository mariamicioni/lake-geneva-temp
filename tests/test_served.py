"""Tests for the served forecasts' accuracy and punctuality (monitoring/served.py). Files stay in tmp_path."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import json
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from lakegeneva.common import feature_store, features
from lakegeneva.inference import predict
from lakegeneva.monitoring import served

SWISS = ZoneInfo("Europe/Zurich")
# A proven data version, as in a published file.
PROVEN = {"data_md5": "ab12cd.dir", "data_commit": "a" * 40, "data_tag": "data-2026-12-21", "data_matches_dvc": "yes"}


class Stored(predict.LocalStore):
    """A folder whose files get the bucket times the test gives them (a plain folder gives the time of writing)."""

    def __init__(self, folder) -> None:
        super().__init__(folder)
        self.times: dict = {}

    def put(self, evening: str, stored: dt.datetime, **changes: object) -> None:
        """A sound forecast file of `evening`, stored by the bucket at `stored`."""
        day = dt.date.fromisoformat(evening)
        record = {
            "schema_version": 1,
            "issue_day": evening,
            "target_day": (day + dt.timedelta(days=1)).isoformat(),
            "forecast_degC": 8.5,
            "persistence_degC": 8.6,
            "target_baseline_degC": 8.62,
            "model": {"name": "lake-geneva-temp", "version": "9", "part": "water_only"},
            "data": PROVEN,
            "run": {"trigger": "workflow_dispatch", "source": "cloud-scheduler"},
        } | changes
        name = predict.file_name(day)
        (self.folder / name).write_text(json.dumps(record), encoding="utf-8")
        self.times[name] = stored

    def created(self, name: str) -> dt.datetime | None:
        return self.times.get(name) if self.exists(name) else None


def swiss(day: str, hour: int, minute: int = 0) -> dt.datetime:
    """A Swiss clock time."""
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(hour, minute), tzinfo=SWISS)


def table(labels: dict, first: str = "2026-12-15", last: str = "2026-12-24", issue: str | None = None) -> pd.DataFrame:
    """A feature table with only what the monitoring reads: the label of each row and the readings before 18:00."""
    index = pd.date_range(first, last, freq="D", name="date")
    frame = pd.DataFrame({features.LABEL: np.nan, "n_readings_d0": 108}, index=index)
    for day, label in labels.items():
        frame.loc[day, features.LABEL] = label
    if issue is not None:  # the newest complete day; later rows are half-empty
        frame.loc[frame.index > pd.Timestamp(issue), "n_readings_d0"] = 20
    return frame


def test_the_windows_are_the_ones_fixed_on_21_12_2026():
    assert served.SUMMARY_TARGET_DAYS == (dt.date(2026, 12, 22), dt.date(2027, 1, 4))
    assert served.SUMMARY_EVENINGS == (dt.date(2026, 12, 21), dt.date(2027, 1, 3))
    assert served.ROLLING_DAYS == 14
    assert served.FIRST_SERVED_TARGET_DAY == dt.date(2026, 12, 20)
    # 14 of each, and each evening publishes the forecast of the next target day.
    assert len(served.days(*served.SUMMARY_TARGET_DAYS)) == len(served.days(*served.SUMMARY_EVENINGS)) == 14
    assert [e + dt.timedelta(days=1) for e in served.days(*served.SUMMARY_EVENINGS)] == served.days(*served.SUMMARY_TARGET_DAYS)


def test_a_served_forecast_is_scored_against_the_real_mean_and_its_own_persistence(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-20", swiss("2026-12-20", 20, 15), forecast_degC=8.5, persistence_degC=8.6)
    store.put("2026-12-21", swiss("2026-12-21", 20, 15), forecast_degC=8.0, persistence_degC=8.3)
    # The label of row 20.12 is the mean of 21.12 (the target day of the evening of 20.12).
    labels = table({"2026-12-20": 8.4, "2026-12-21": 8.2})

    per_day, summary = served.accuracy(store, labels, dt.date(2026, 12, 21), dt.date(2026, 12, 22), swiss("2026-12-24", 12))

    assert per_day["status"].tolist() == [served.SCORED, served.SCORED]
    # Served: |8.5 - 8.4| and |8.0 - 8.2|; persistence from the same files: |8.6 - 8.4| and |8.3 - 8.2|.
    assert summary["mae_served"] == pytest.approx(0.15)
    assert summary["mae_persistence"] == pytest.approx(0.15)
    assert summary["ratio_vs_persistence"] == pytest.approx(1.0)
    assert summary["model_versions"] == ["9"]


def test_a_missing_forecast_counts_and_is_never_filled_in(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-20", swiss("2026-12-20", 20, 15))
    labels = table({"2026-12-20": 8.4, "2026-12-21": 8.2})

    per_day, summary = served.accuracy(store, labels, dt.date(2026, 12, 21), dt.date(2026, 12, 22), swiss("2026-12-24", 12))

    assert per_day["status"].tolist() == [served.SCORED, served.NO_FORECAST]
    assert (summary["days"], summary["scored"], summary["no_forecast"]) == (2, 1, 1)
    # The MAE is on the scored day only: |8.5 - 8.4|.
    assert summary["mae_served"] == pytest.approx(0.1)


def test_a_forecast_that_is_not_due_yet_is_not_missing(tmp_path):
    store = Stored(tmp_path)
    labels = table({})

    _, summary = served.accuracy(store, labels, dt.date(2026, 12, 22), dt.date(2026, 12, 23), swiss("2026-12-21", 23, 30))

    # The evening of 21.12 can still publish until midnight, the one of 22.12 later.
    assert (summary["not_due"], summary["no_forecast"]) == (2, 0)


@pytest.mark.parametrize(
    ("issue", "expected"),
    [
        # The table of the evening of 21.12: 22.12 has not even started (the first live
        # report, 22.12.2026, called this "no label", as if data were missing).
        ("2026-12-21", served.WAITING),
        # The table of the evening of 22.12: the day is not over yet.
        ("2026-12-22", served.WAITING),
        # The table of the evening of 23.12 must have the mean of 22.12. It has none, so
        # BAFU sent too few readings: a real gap.
        ("2026-12-23", served.NO_LABEL),
    ],
)
def test_a_day_that_is_not_over_waits_and_only_a_due_label_is_missing(tmp_path, issue, expected):
    store = Stored(tmp_path)
    store.put("2026-12-21", swiss("2026-12-21", 20, 15))

    labels = table({}, last="2026-12-24", issue=issue)
    per_day, summary = served.accuracy(store, labels, dt.date(2026, 12, 22), dt.date(2026, 12, 22), swiss("2026-12-23", 21))

    # The forecast is shown either way, and it is never scored without a real mean.
    assert per_day.loc[0, "status"] == expected
    assert per_day.loc[0, "forecast"] == 8.5
    assert (summary["scored"], summary["mae_served"]) == (0, None)
    assert (summary["waiting"], summary["no_label"]) == ((1, 0) if expected == served.WAITING else (0, 1))


def test_a_label_that_came_early_is_scored_not_waiting(tmp_path):
    # A rebuild after midnight can already have the mean of the day that just ended.
    store = Stored(tmp_path)
    store.put("2026-12-21", swiss("2026-12-21", 20, 15), forecast_degC=8.5)
    labels = table({"2026-12-21": 8.4}, last="2026-12-23", issue="2026-12-22")

    per_day, summary = served.accuracy(store, labels, dt.date(2026, 12, 22), dt.date(2026, 12, 22), swiss("2026-12-23", 0, 30))

    assert per_day["status"].tolist() == [served.SCORED]
    assert summary["mae_served"] == pytest.approx(0.1)


def test_a_broken_file_is_shown_and_not_scored(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-20", swiss("2026-12-20", 20, 15), forecast_degC="NaN")

    _, summary = served.accuracy(store, table({"2026-12-20": 8.4}), dt.date(2026, 12, 21), dt.date(2026, 12, 21), swiss("2026-12-24", 12))

    assert (summary["broken"], summary["scored"]) == (1, 0)


def test_punctuality_is_on_time_late_missing_or_not_due_by_the_bucket_time(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-19", swiss("2026-12-19", 20, 15))  # on time
    store.put("2026-12-20", swiss("2026-12-21", 0, 30), run={"trigger": "schedule"})  # after midnight: late
    # 21.12: nothing, and its midnight has passed: missing. 22.12: nothing yet, but before its midnight.
    per_evening, summary = served.punctuality(store, dt.date(2026, 12, 19), dt.date(2026, 12, 22), swiss("2026-12-22", 21))

    assert per_evening["status"].tolist() == [served.ON_TIME, served.LATE, served.MISSING, served.NOT_DUE]
    assert per_evening["source"].tolist()[:2] == ["cloud-scheduler", "github-schedule"]
    assert summary["counted"] == 3 and summary["on_time"] == 1 and summary["late"] == 1 and summary["missing"] == 1
    assert summary["on_time_by_source"] == {"cloud-scheduler": 1}


def test_the_promise_is_midnight_swiss_time_also_one_second_before(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-19", swiss("2026-12-19", 23, 59) + dt.timedelta(seconds=59))
    store.put("2026-12-20", swiss("2026-12-21", 0, 0))

    per_evening, _ = served.punctuality(store, dt.date(2026, 12, 19), dt.date(2026, 12, 20), swiss("2026-12-22", 12))

    assert per_evening["status"].tolist() == [served.ON_TIME, served.LATE]


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        ({"source": "cloud-scheduler", "trigger": "workflow_dispatch"}, "cloud-scheduler"),
        ({"trigger": "schedule"}, "github-schedule"),
        ({"trigger": "workflow_dispatch"}, "manual"),  # the first file, of 19.12.2026
        ({"trigger": "not on GitHub"}, "unknown"),
        (None, "unknown"),
    ],
)
def test_the_source_of_an_older_file_comes_from_its_trigger(run, expected):
    assert served.source({} if run is None else {"run": run}) == expected


def test_the_live_window_ends_at_the_newest_target_day_that_can_have_a_label():
    # After the evening build of 23.12: issue day 23.12, labels up to row 21.12 (mean of 22.12).
    evening = table({"2026-12-20": 8.4, "2026-12-21": 8.2}, last="2026-12-23")
    assert served.rolling_end(evening) == dt.date(2026, 12, 22)
    # After a rebuild at 06:17 on 24.12: a half-empty row for 24.12, and the label of 22.12 is in.
    morning = table({"2026-12-20": 8.4, "2026-12-21": 8.2, "2026-12-22": 8.3}, last="2026-12-24", issue="2026-12-23")
    assert served.rolling_end(morning) == dt.date(2026, 12, 23)
    # The same morning, but 23.12 had too few readings: no label, the window does not jump.
    no_label = table({"2026-12-20": 8.4, "2026-12-21": 8.2}, last="2026-12-24", issue="2026-12-23")
    assert served.rolling_end(no_label) == dt.date(2026, 12, 22)
    # Nothing complete and no label: no window at all.
    empty = table({}, issue="2026-12-01")
    assert served.rolling_end(empty) is None and served.rolling_window(empty) is None


def test_the_live_window_is_14_days_but_never_starts_before_the_first_forecast():
    early = table({"2026-12-20": 8.4}, first="2026-12-01", last="2026-12-22")
    assert served.rolling_window(early) == (dt.date(2026, 12, 20), dt.date(2026, 12, 21))
    later = table({"2027-01-08": 8.0}, first="2026-12-01", last="2027-01-10")
    assert served.rolling_window(later) == (dt.date(2026, 12, 27), dt.date(2027, 1, 9))


def test_a_table_more_than_one_evening_behind_is_stale():
    labels = table({}, last="2026-12-23")  # issue day 23.12
    assert not served.is_stale(labels, swiss("2026-12-23", 21))  # right after the build
    assert not served.is_stale(labels, swiss("2026-12-24", 20, 30))  # before the build of 24.12
    assert served.is_stale(labels, swiss("2026-12-25", 20, 30))  # the build of 24.12 did not come
    assert served.is_stale(table({}, issue="2026-12-01", first="2026-12-02"), swiss("2026-12-23", 21))  # no issue day


def test_the_report_has_everything_the_ui_needs_as_plain_json(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-19", swiss("2026-12-19", 20, 59), run={"trigger": "workflow_dispatch"})
    store.put("2026-12-20", swiss("2026-12-20", 23, 13), run={"trigger": "schedule", "source": "github-schedule"})
    store.put("2026-12-21", swiss("2026-12-21", 20, 15))
    labels = table({"2026-12-19": 8.64}, last="2026-12-21")

    result = served.report(store, labels, swiss("2026-12-21", 22, 0))

    assert result["table_issue_day"] == "2026-12-21" and result["stale"] is False
    assert result["rolling_accuracy"]["summary"]["scored"] == 1  # target day 20.12
    assert result["rolling_punctuality"]["summary"]["on_time"] == 3
    assert result["summary_punctuality"]["on_time_by_source"] == {"cloud-scheduler": 1}
    # Target day 22.12 has its forecast and waits for its real mean; nothing is missing.
    window = result["summary_accuracy"]
    assert (window["not_due"], window["waiting"], window["no_label"]) == (13, 1, 0)
    # Every day has exactly one status: the counts add up to the window.
    assert sum(window[key] for key in ("scored", "no_forecast", "no_label", "waiting", "broken", "not_due")) == window["days"] == 14
    assert result["report_version"] == served.REPORT_VERSION
    # Plain JSON: no NaN anywhere (json.dumps refuses it with allow_nan=False).
    json.dumps(result, allow_nan=False)


def test_a_day_without_a_forecast_is_null_in_the_report_not_nan(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-19", swiss("2026-12-19", 20, 15))  # for 20.12
    # The evening of 20.12 published nothing: target day 21.12 has no forecast numbers.
    labels = table({"2026-12-19": 8.64, "2026-12-20": 8.5}, last="2026-12-22")

    result = served.report(store, labels, swiss("2026-12-22", 22, 0))

    days = {day["target_day"]: day for day in result["rolling_accuracy"]["days"]}
    assert days["2026-12-21"]["status"] == served.NO_FORECAST
    assert days["2026-12-21"]["forecast"] is None  # null in JSON, not NaN
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_a_label_stored_as_float32_or_a_whole_number_is_a_label(tmp_path, dtype):
    store = Stored(tmp_path)
    store.put("2026-12-20", swiss("2026-12-20", 20, 15), forecast_degC=8.5)
    labels = table({"2026-12-20": 9.0})
    labels = labels.dropna(subset=[features.LABEL]).astype({features.LABEL: dtype})

    per_day, summary = served.accuracy(store, labels, dt.date(2026, 12, 21), dt.date(2026, 12, 21), swiss("2026-12-24", 12))

    assert per_day["status"].tolist() == [served.SCORED]
    assert summary["mae_served"] == pytest.approx(0.5)


def test_a_day_twice_in_the_table_stops_the_report(tmp_path):
    store = Stored(tmp_path)
    store.put("2026-12-20", swiss("2026-12-20", 20, 15))
    labels = table({"2026-12-20": 8.4})
    twice = pd.concat([labels, labels.loc[["2026-12-20"]]])

    with pytest.raises(ValueError, match="more than once"):
        served.accuracy(store, twice, dt.date(2026, 12, 21), dt.date(2026, 12, 21), swiss("2026-12-24", 12))


def test_the_real_means_stand_at_the_day_they_were_measured_newest_30_only():
    # The label of row D is the mean of D+1: the chart must show it at D+1, not at D.
    labels = {day.date().isoformat(): 8.0 + n / 10 for n, day in enumerate(pd.date_range("2026-11-01", "2026-12-20"))}
    frame = table(labels, first="2026-11-01", last="2026-12-22")
    frame.loc["2026-12-15", features.LABEL] = np.nan  # a day without a real mean is left out, not filled in

    means = served.measured(frame)

    assert len(means) == served.MEASURED_DAYS == 30
    assert means[-1] == {"day": "2026-12-21", "mean": pytest.approx(labels["2026-12-20"])}
    assert "2026-12-16" not in [point["day"] for point in means]
    assert [point["day"] for point in means] == sorted(point["day"] for point in means)


class FakeBucket:
    """Remembers what is uploaded, like the bucket (a second upload replaces the first)."""

    def __init__(self) -> None:
        self.files: dict = {}

    def blob(self, name: str) -> "FakeBucket.Blob":
        return FakeBucket.Blob(self, name)

    class Blob:
        def __init__(self, bucket: "FakeBucket", name: str) -> None:
            self.bucket, self.name = bucket, name

        # No **kwargs: an option such as if_generation_match=0 (create-only, as for the
        # forecasts) would stop the second report of an evening, so it must not be sent.
        def upload_from_string(self, text: str, content_type: str) -> None:
            self.bucket.files[self.name] = (text, content_type)


def test_the_report_replaces_the_one_before():
    bucket = FakeBucket()

    served.store_report({"made_at_utc": "first"}, bucket)
    where = served.store_report({"made_at_utc": "second"}, bucket)

    assert where == "gs://lake-geneva-temp-data/monitoring/report.json"
    assert list(bucket.files) == ["monitoring/report.json"]
    text, content_type = bucket.files["monitoring/report.json"]
    assert json.loads(text) == {"made_at_utc": "second"} and content_type == "application/json"


def test_a_report_with_a_nan_is_never_uploaded():
    # The page keeps the last sound report instead of getting one it cannot read.
    bucket = FakeBucket()
    with pytest.raises(ValueError):
        served.store_report({"mae_served": float("nan")}, bucket)
    assert bucket.files == {}


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Runs served.main() as from the command line, with a fake bucket and a fake table; gives the bucket."""

    def run(*arguments: str, data: dict = PROVEN) -> FakeBucket:
        store, bucket = Stored(tmp_path), FakeBucket()
        store.bucket = bucket  # where store_report() uploads to
        store.put("2026-12-21", swiss("2026-12-21", 20, 15))
        monkeypatch.setattr(sys, "argv", ["served", *arguments])
        monkeypatch.setattr(predict, "BucketStore", lambda: store)
        monkeypatch.setattr(predict, "now", lambda: swiss("2026-12-21", 22))
        monkeypatch.setattr(feature_store, "load_features", lambda path: (table({}, last="2026-12-21"), data))
        run.bucket = bucket
        served.main()
        return bucket

    return run


def test_without_publish_the_command_only_prints(run_main, capsys):
    assert run_main().files == {}
    assert '"summary_accuracy"' in capsys.readouterr().out


def test_with_publish_the_report_goes_to_the_bucket_with_its_data_version(run_main):
    text, _ = run_main("--publish").files["monitoring/report.json"]
    assert json.loads(text)["data"] == {"data_tag": PROVEN["data_tag"], "data_commit": PROVEN["data_commit"]}


@pytest.mark.parametrize("arguments", [(), ("--publish",)])
def test_a_table_that_dvc_does_not_prove_gives_no_numbers_at_all(run_main, capsys, arguments):
    # The numbers of docs/ms4_summary.pdf come from this command.
    with pytest.raises(SystemExit, match="not a proven data version"):
        run_main(*arguments, data=PROVEN | {"data_matches_dvc": "no"})
    assert run_main.bucket.files == {}
    assert "summary_accuracy" not in capsys.readouterr().out


def test_a_report_from_test_files_cannot_be_published(run_main, tmp_path):
    with pytest.raises(SystemExit) as stopped:
        run_main("--publish", "--store", str(tmp_path))
    assert stopped.value.code == 2  # argparse: wrong use of the command
    assert run_main.bucket.files == {}
