"""Tests for what the web page reads (app/reader.py): the files the pipelines really write, and broken ones."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pytest

from lakegeneva.app import reader
from lakegeneva.common import features
from lakegeneva.inference import predict
from lakegeneva.monitoring import served
from lakegeneva.training import train
from tests.test_predict import PROVEN, evening, lake

STORED = dt.datetime(2026, 12, 21, 19, 15, 13, tzinfo=dt.UTC)


def published_file(day: str) -> str:
    """The text of a forecast file, written by the real inference job (predict.publish) with a fake model."""
    written = {}

    class Memory(predict.LocalStore):
        def exists(self, name):
            return False

        def create(self, name, text):
            written[name] = text
            return STORED

    class NoChange:
        feature_names_in_ = features.FEATURES

        def predict(self, x):
            return [0.25] * len(x)

    champion = {"name": "lake-geneva-temp", "version": "9", "run_id": "r", "last_row": "2024-01-01", "model": NoChange()}
    predict.publish(Memory("."), lake(day), PROVEN, evening(day), champion=lambda: champion, clock=lambda: evening(day))
    return written[f"{day}.json"]


def test_the_names_and_layouts_are_the_ones_of_the_pipelines():
    # Written twice on purpose (see the top of app/reader.py), so checked here: a change in
    # a pipeline that the page does not follow turns this test red, not the public page.
    assert reader.BUCKET == predict.BUCKET
    assert reader.FORECASTS == predict.PREFIX
    assert reader.FORECAST_VERSION == predict.SCHEMA_VERSION
    assert reader.REPORT == served.REPORT_FILE
    assert reader.REPORT_VERSION == served.REPORT_VERSION
    assert str(reader.TIMEZONE) == features.TIMEZONE


def test_the_page_reads_the_file_that_the_inference_job_writes():
    text = published_file("2024-12-21")

    forecast = reader.parse_forecast(text, STORED)

    record = json.loads(text)
    assert forecast.target_day == dt.date(2024, 12, 22)
    assert forecast.forecast == record["forecast_degC"] == pytest.approx(record["persistence_degC"] + 0.25)
    assert forecast.last_reading == record["persistence_degC"]
    assert (forecast.model_version, forecast.part, forecast.data_tag) == ("9", "full", PROVEN["data_tag"])
    assert forecast.published == STORED


def test_a_data_version_without_a_tag_is_named_by_its_commit():
    record = json.loads(published_file("2024-12-21"))
    record["data"] |= {"data_tag": "none", "data_commit": "3a941d4b82e8d0a7aacc83b15e9bc5b598843fcf"}
    assert reader.parse_forecast(json.dumps(record), STORED).data_tag == "commit 3a941d4"


def test_the_page_starts_without_the_packages_of_the_pipelines():
    # The image of the page has no MLflow and no scikit-learn. A new process, because in
    # this one the other tests have loaded both already.
    code = "import sys; from lakegeneva.app import reader; print([m for m in ('mlflow', 'sklearn', 'pandas') if m in sys.modules])"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": 2},  # a later layout: the numbers could mean something else
        {"schema_version": True},  # True == 1 in Python (review of 22.12.2026)
        {"forecast_degC": "8.5"},  # a number written as text
        {"forecast_degC": True},
        {"forecast_degC": float("nan")},
        {"forecast_degC": "warm"},
        {"persistence_degC": None},
        {"target_day": "soon"},
        {"model": None},
        {"data": {}},
    ],
)
def test_a_file_with_a_wrong_field_is_refused(change):
    record = json.loads(published_file("2024-12-21")) | change
    with pytest.raises(ValueError):
        reader.parse_forecast(json.dumps(record), STORED)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", None])
def test_a_file_that_is_no_forecast_is_refused(text):
    with pytest.raises(ValueError):
        reader.parse_forecast(text, STORED)


def folder(path, evenings: list[str]) -> reader.Folder:
    """A local folder with one sound forecast file per evening."""
    (path / "forecasts").mkdir()
    sound = json.loads(published_file("2024-12-21"))
    for day in evenings:
        target = dt.date.fromisoformat(day) + dt.timedelta(days=1)
        (path / "forecasts" / f"{day}.json").write_text(json.dumps(sound | {"issue_day": day, "target_day": target.isoformat()}))
    return reader.Folder(path)


def test_the_forecasts_come_oldest_first_and_only_the_newest_31(tmp_path):
    first = dt.date(2026, 12, 19)
    files = folder(tmp_path, [(first + dt.timedelta(days=n)).isoformat() for n in range(40)])

    forecasts, broken = reader.read_forecasts(files)

    # 40 evenings from 19.12: the last one is 27.01, for 28.01.
    assert len(forecasts) == reader.MAX_FORECASTS == 31 and broken == []
    assert forecasts[-1].target_day == dt.date(2027, 1, 28)
    assert [f.target_day for f in forecasts] == sorted(f.target_day for f in forecasts)


def test_one_broken_file_is_named_and_the_others_are_shown(tmp_path, capsys):
    files = folder(tmp_path, ["2026-12-19", "2026-12-20", "2026-12-21"])
    (tmp_path / "forecasts" / "2026-12-20.json").write_text("{")

    forecasts, broken = reader.read_forecasts(files)

    assert [f.target_day.day for f in forecasts] == [20, 22]
    assert broken == ["forecasts/2026-12-20.json"]
    assert "2026-12-20.json" in capsys.readouterr().out  # in the log of Cloud Run


def test_a_missing_or_unknown_report_is_none(tmp_path):
    files = reader.Folder(tmp_path)
    assert reader.read_report(files) is None
    (tmp_path / "monitoring").mkdir()
    report = tmp_path / "monitoring" / "report.json"
    whole = example_report()
    for text in ("{", "[]", "{}", json.dumps(whole | {"report_version": 2}), json.dumps(whole | {"report_version": True})):
        report.write_text(text)
        assert reader.read_report(files) is None, text
    # The right version number alone is not a report (review of 22.12.2026: this very file
    # passed the check and then stopped the page with an error).
    report.write_text('{"report_version": 1}')
    assert reader.read_report(files) is None


def example_report() -> dict:
    """The report of the example files, as the real monitoring job wrote it on 22.12.2026."""
    path = Path(__file__).parent / "fixtures" / "app" / "monitoring" / "report.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_page_reads_the_report_that_the_monitoring_job_writes():
    report = reader.parse_report(json.dumps(example_report()))

    assert report.made == dt.datetime(2026, 12, 22, 7, 27, 26, tzinfo=dt.UTC)
    assert (report.newest_data, report.stale, report.scored) == ("2026-12-21", False, 1)
    assert (round(report.mae_model, 3), round(report.mae_persistence, 3)) == (0.257, 0.078)
    assert (report.first_evening, report.on_time, report.counted, report.by_scheduler) == (dt.date(2026, 12, 19), 3, 3, 1)
    assert len(report.means) == 30 and report.means[dt.date(2026, 12, 20)] == pytest.approx(8.642, abs=0.001)
    assert [day["target_day"] for day in report.days] == [dt.date(2026, 12, 20)]


# Every field the page uses, one after the other: missing, or with a wrong value.
FIELDS = [
    ("made_at_utc",), ("table_issue_day",), ("stale",), ("measured",), ("measured", 0, "day"), ("measured", 0, "mean"),
    ("rolling_accuracy", "summary"), ("rolling_accuracy", "days"), ("rolling_accuracy", "summary", "scored"),
    ("rolling_accuracy", "summary", "mae_served"), ("rolling_accuracy", "summary", "mae_persistence"),
    ("rolling_accuracy", "days", 0, "target_day"), ("rolling_accuracy", "days", 0, "status"),
    ("rolling_punctuality", "summary"), ("rolling_punctuality", "summary", "first"), ("rolling_punctuality", "summary", "counted"),
    ("rolling_punctuality", "summary", "on_time"), ("rolling_punctuality", "summary", "on_time_by_source"),
]


@pytest.mark.parametrize("field", FIELDS, ids=lambda field: ".".join(map(str, field)))
def test_a_report_without_a_field_that_the_page_shows_is_refused(field):
    record = example_report()
    place = record
    for key in field[:-1]:
        place = place[key]
    del place[field[-1]]
    with pytest.raises(ValueError):
        reader.parse_report(json.dumps(record))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (("made_at_utc",), "yesterday"),
        (("made_at_utc",), "2026-12-22T07:27:26"),  # without a time zone its age is unknown
        (("stale",), "no"),
        (("measured", 0, "mean"), None),
        (("measured", 0, "mean"), float("nan")),
        (("rolling_accuracy", "summary", "mae_served"), "0.2"),
        (("rolling_accuracy", "summary", "mae_served"), float("nan")),
        (("rolling_accuracy", "days", 0, "forecast"), "warm"),
        (("rolling_accuracy", "days", 0, "label"), True),
        (("rolling_punctuality", "summary", "on_time_by_source"), 3),
    ],
)
def test_a_report_with_a_wrong_value_is_refused(field, value):
    record = example_report()
    place = record
    for key in field[:-1]:
        place = place[key]
    place[field[-1]] = value
    with pytest.raises(ValueError):
        reader.parse_report(json.dumps(record))


@pytest.mark.parametrize("wrong", [True, "3", 2.7, -1, None])
@pytest.mark.parametrize(
    "field",
    [
        ("rolling_accuracy", "summary", "scored"),
        ("rolling_punctuality", "summary", "counted"),
        ("rolling_punctuality", "summary", "on_time"),
        ("rolling_punctuality", "summary", "on_time_by_source", "cloud-scheduler"),
    ],
    ids=lambda field: field[-1],
)
def test_a_count_is_a_whole_number_and_nothing_else(field, wrong):
    # int() turns true into 1, "3" into 3 and 2.7 into 2 without a word (review of 22.12.2026).
    record = example_report()
    place = record
    for key in field[:-1]:
        place = place[key]
    place[field[-1]] = wrong
    with pytest.raises(ValueError):
        reader.parse_report(json.dumps(record))


def test_a_report_without_any_counted_day_yet_is_a_normal_report():
    # served.report() leaves the two live windows out while there is nothing to count.
    record = example_report()
    del record["rolling_accuracy"], record["rolling_punctuality"]
    report = reader.parse_report(json.dumps(record))
    assert (report.days, report.scored, report.mae_model, report.first_evening, report.counted) == ([], 0, None, None, 0)


def test_the_age_of_a_report_counts_real_time_not_clock_faces():
    # Made at 20:15 UTC = 21:15 Swiss time; read at 22:15 Swiss time: one hour old.
    report = reader.parse_report(json.dumps(example_report() | {"made_at_utc": "2026-12-21T20:15:00+00:00"}))
    time = dt.datetime(2026, 12, 21, 22, 15, tzinfo=reader.TIMEZONE)
    assert reader.report_age(report, time) == dt.timedelta(hours=1)


def test_the_folder_variable_decides_where_the_files_are(tmp_path, monkeypatch):
    monkeypatch.setenv(reader.FOLDER_VARIABLE, str(tmp_path))
    assert isinstance(reader.open_files(), reader.Folder)
    monkeypatch.delenv(reader.FOLDER_VARIABLE)
    monkeypatch.setattr(reader, "Bucket", lambda: "the bucket")
    assert reader.open_files() == "the bucket"


def test_the_bucket_gives_the_publication_time_and_none_for_a_missing_file(monkeypatch):
    from google.cloud import storage
    from google.cloud.exceptions import NotFound

    class Blob:
        def __init__(self, name):
            self.name, self.time_created = name, STORED

        def download_as_text(self, encoding):
            if self.name == reader.REPORT:
                raise NotFound("no such object")
            return "text"

    class FakeBucket:
        def list_blobs(self, prefix):
            assert prefix == "forecasts/"  # with the slash: not another folder that starts like it
            # "forecasts/" is the empty object of a folder made in Google's web console.
            return [Blob("forecasts/"), Blob("forecasts/2026-12-21.json")]

        def blob(self, name):
            return Blob(name)

    class FakeClient:
        def bucket(self, name):
            assert name == "lake-geneva-temp-data"
            return FakeBucket()

    monkeypatch.setattr(storage, "Client", FakeClient)
    bucket = reader.Bucket()
    assert bucket.names("forecasts") == [("forecasts/2026-12-21.json", STORED)]
    assert bucket.read("forecasts/2026-12-21.json") == "text"
    assert bucket.read(reader.REPORT) is None


def test_every_part_of_the_model_has_plain_words_on_the_page():
    from lakegeneva.app import page

    assert set(page.PARTS) == {"full", train.WINTER_FEATURE_SET}
