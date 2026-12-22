"""Tests for the web page (app/page.py): Streamlit runs the whole page without a browser (AppTest)."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from lakegeneva.app import page, reader
from lakegeneva.common import features
from lakegeneva.inference import predict
from lakegeneva.monitoring import served

PAGE = Path(page.__file__)
SWISS = reader.TIMEZONE
EXAMPLE = Path(__file__).parent / "fixtures" / "app"


def write_forecast(folder: Path, day: str, stored: dt.datetime, forecast: float = 8.46, last: float = 8.62) -> None:
    """A forecast file of evening `day`, stored at `stored` (the time of the file, like the bucket's time)."""
    path = folder / "forecasts" / f"{day}.json"
    path.parent.mkdir(exist_ok=True)
    record = {
        "schema_version": 1,
        "issue_day": day,
        "target_day": (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat(),
        "forecast_degC": forecast,
        "persistence_degC": last,
        "target_baseline_degC": last,
        "model": {"name": "lake-geneva-temp", "version": "9", "part": "water_only"},
        "data": {"data_md5": "ab.dir", "data_commit": "a" * 40, "data_tag": f"data-{day}", "data_matches_dvc": "yes"},
        "run": {"source": "cloud-scheduler"},
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    os.utime(path, (stored.timestamp(), stored.timestamp()))


def write_report(folder: Path, made: dt.datetime, labels: dict[str, float], issue: str) -> dict:
    """The report that the real monitoring job makes from these files and these measured means."""
    index = pd.date_range("2026-12-01", issue, freq="D", name="date")
    table = pd.DataFrame({features.LABEL: float("nan"), "n_readings_d0": 108}, index=index)
    for day, label in labels.items():
        table.loc[day, features.LABEL] = label
    result = served.report(predict.LocalStore(folder / "forecasts"), table, made)
    (folder / "monitoring").mkdir(exist_ok=True)
    (folder / "monitoring" / "report.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    return result


@pytest.fixture
def evening(tmp_path, monkeypatch):
    """The files as they are on the evening of 21.12.2026 after the job; opens the page at a given time."""
    write_forecast(tmp_path, "2026-12-19", dt.datetime(2026, 12, 19, 20, 59, tzinfo=SWISS), forecast=8.40, last=8.70)
    write_forecast(tmp_path, "2026-12-20", dt.datetime(2026, 12, 20, 23, 13, tzinfo=SWISS), forecast=8.20, last=8.60)
    write_forecast(tmp_path, "2026-12-21", dt.datetime(2026, 12, 21, 20, 15, tzinfo=SWISS))
    # The measured mean of 19.12 (row 18.12) and of 20.12 (row 19.12).
    write_report(tmp_path, dt.datetime(2026, 12, 21, 20, 16, tzinfo=SWISS), {"2026-12-18": 8.69, "2026-12-19": 8.64}, "2026-12-21")
    monkeypatch.setenv(reader.FOLDER_VARIABLE, str(tmp_path))

    def open_page(time: dt.datetime = dt.datetime(2026, 12, 21, 21, 0, tzinfo=SWISS)) -> AppTest:
        st.cache_data.clear()  # each test reads its own files, not the ones of the test before
        monkeypatch.setattr(reader, "now", lambda: time)
        app = AppTest.from_file(str(PAGE), default_timeout=60).run()
        assert not app.exception, app.exception
        return app

    open_page.folder = tmp_path
    return open_page


def texts(elements: object) -> str:
    """All texts of one kind of element on the page, as one text."""
    return "\n".join(str(element.value) for element in elements)


def metrics(app: AppTest) -> dict:
    return {metric.label: metric.value for metric in app.metric}


def test_the_headline_is_the_newest_forecast_for_tomorrow(evening):
    app = evening()

    headline = app.metric[0]
    assert headline.label == "Tomorrow, Tuesday, 22 December 2026"
    assert headline.value == "8.5 °C"  # 8.46
    assert headline.delta == "-0.2 °C from the last reading"
    assert "The last reading before 18:00 was 8.6 °C" in texts(app.caption)
    # The publication time is the time the file was stored, in Swiss time.
    assert "Published on 21.12.2026 at 20:15 Swiss time by model version 9 (winter part, water only)" in texts(app.caption)
    assert not app.error and not app.warning


def test_after_midnight_the_same_forecast_is_for_today(evening):
    # At 09:00 on 22.12 the newest forecast is for the running day. The page must not say "tomorrow".
    app = evening(dt.datetime(2026, 12, 22, 9, 0, tzinfo=SWISS))

    assert app.metric[0].label == "Today, Tuesday, 22 December 2026"
    assert "The forecast for tomorrow comes this evening" in texts(app.info)
    assert not app.warning


def test_an_old_forecast_is_never_shown_as_a_current_one(evening):
    # Two evenings without a new forecast.
    app = evening(dt.datetime(2026, 12, 23, 9, 0, tzinfo=SWISS))

    assert app.metric[0].label == "Tuesday, 22 December 2026"
    assert "There is no newer forecast" in texts(app.warning)
    # The report is older than a day too, and the page says so.
    assert "not up to date (last report: 21.12.2026 at 20:16" in texts(app.warning)


def test_the_errors_and_the_punctuality_come_from_the_report(evening):
    app = evening()

    shown = metrics(app)
    # Target day 20.12: |8.40 - 8.64| and |8.70 - 8.64|. A bad day is shown like a good one.
    assert shown["Mean error of the forecasts"] == "0.24 °C"
    assert shown["Mean error of persistence"] == "0.06 °C"
    # The tile names its window: these three evenings start before the scheduler ran, so the
    # number is not the promise count A1 (review of 22.12.2026).
    assert shown["On time since 19.12.2026"] == "3 of 3"
    assert "The scheduler in Google Cloud (running since 21.12.2026) published 3 of the 3 on time" in texts(app.caption)
    assert "Days with a measured temperature: 1 of 1" in texts(app.caption)
    assert "Only 1 day has a measured temperature so far" in texts(app.info)


def test_the_chart_puts_each_mean_and_each_forecast_at_its_own_day(evening):
    files = reader.Folder(evening.folder)
    forecasts, _ = reader.read_forecasts(files)

    data = page.chart_data(forecasts, reader.read_report(files))

    points = {(row.series, row.day.isoformat()): row.temperature for row in data.itertuples()}
    assert points == {
        (page.MEASURED, "2026-12-19"): 8.69,
        (page.MEASURED, "2026-12-20"): 8.64,
        (page.FORECAST, "2026-12-20"): 8.40,
        (page.FORECAST, "2026-12-21"): 8.20,
        (page.FORECAST, "2026-12-22"): 8.46,
    }
    assert (data["noon"].dt.hour == 12).all()
    assert set(data["series"]) == set(page.COLOURS)


def example() -> tuple[list[reader.Forecast], reader.Report]:
    """The forecasts and the report of the example files."""
    files = reader.Folder(EXAMPLE)
    return reader.read_forecasts(files)[0], reader.read_report(files)


def test_the_last_30_days_are_30_calendar_days_also_with_gaps():
    # The real files of 22.12.2026: 30 measured days from 20.11 to 20.12 (one day is
    # missing) and forecasts up to 22.12 made 33 days (review of 22.12.2026).
    forecasts, report = example()
    assert min(report.means) == dt.date(2026, 11, 20)

    data = page.chart_data(forecasts, report)

    assert (min(data["day"]), max(data["day"])) == (dt.date(2026, 11, 23), dt.date(2026, 12, 22))
    assert (max(data["day"]) - min(data["day"])).days + 1 == page.CHART_DAYS == 30
    # Enough forecast files are read for every day of the chart.
    assert reader.MAX_FORECASTS >= page.CHART_DAYS and served.MEASURED_DAYS >= page.CHART_DAYS


def test_an_old_forecast_outside_the_chart_is_not_drawn():
    _, report = example()
    old = reader.Forecast(dt.date(2026, 11, 1), 9.0, 9.0, "8", "full", "data-2026-10-31", dt.datetime(2026, 10, 31, tzinfo=SWISS))
    assert page.FORECAST not in set(page.chart_data([old], report)["series"])


def test_a_day_without_a_real_mean_is_a_gap_in_the_line_not_a_straight_line():
    # The real case of 17.12.2026: too few readings, so the report has no mean for that day.
    _, report = example()
    report = report._replace(means={dt.date(2026, 12, 16): 8.74, dt.date(2026, 12, 18): 8.66})

    data = page.chart_data([], report)

    assert [day.isoformat() for day in data["day"]] == ["2026-12-16", "2026-12-17", "2026-12-18"]
    assert data["temperature"].isna().tolist() == [False, True, False]


def test_the_chart_can_be_empty_or_without_a_report(evening):
    assert page.chart_data([], None).empty
    forecasts, _ = reader.read_forecasts(reader.Folder(evening.folder))
    assert set(page.chart_data(forecasts, None)["series"]) == {page.FORECAST}


def test_the_table_has_both_errors_and_the_newest_day_first(evening):
    write_forecast(evening.folder, "2026-12-22", dt.datetime(2026, 12, 22, 20, 15, tzinfo=SWISS))
    write_report(evening.folder, dt.datetime(2026, 12, 22, 21, 0, tzinfo=SWISS), {"2026-12-19": 8.64}, "2026-12-22")

    table = page.day_table(reader.read_report(reader.Folder(evening.folder)))

    # 21.12 should have a mean by now and has none: it stays visible, with empty errors.
    assert [day.isoformat() for day in table["Day"]] == ["2026-12-21", "2026-12-20"]
    assert table["Status"].tolist() == [served.NO_LABEL, served.SCORED]
    assert table["Error of the model (°C)"].isna().tolist() == [True, False]
    assert table["Error of the model (°C)"].iloc[1] == pytest.approx(0.24)
    assert table["Error of persistence (°C)"].iloc[1] == pytest.approx(0.06)


@pytest.mark.parametrize("content", [None, "{", '{"report_version": 1}'], ids=["no file", "cut off", "incomplete"])
def test_without_a_sound_report_the_forecast_is_still_shown(evening, content):
    report = evening.folder / "monitoring" / "report.json"
    report.unlink() if content is None else report.write_text(content)

    app = evening()  # it also checks that the page did not stop with an error

    assert app.metric[0].value == "8.5 °C"
    assert "The report about the last forecasts is not available" in texts(app.warning)


def test_a_broken_newest_file_is_said_openly(evening):
    write_forecast(evening.folder, "2026-12-22", dt.datetime(2026, 12, 22, 20, 15, tzinfo=SWISS))
    (evening.folder / "forecasts" / "2026-12-22.json").write_text("{")

    app = evening(dt.datetime(2026, 12, 22, 21, 0, tzinfo=SWISS))

    assert app.metric[0].label == "Today, Tuesday, 22 December 2026"
    assert "1 forecast file(s) could not be read" in texts(app.warning)


def test_an_empty_bucket_gives_a_sentence_and_no_number(tmp_path, evening, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(reader.FOLDER_VARIABLE, str(empty))

    app = evening()

    assert "There is no published forecast to show" in texts(app.error)
    assert len(app.metric) == 0


def test_a_bucket_that_does_not_answer_gives_a_sentence_without_details(evening, monkeypatch, capsys):
    def broken() -> reader.Files:
        raise ConnectionError("secret-host.internal refused")

    monkeypatch.setattr(reader, "open_files", broken)

    app = evening()

    assert "cannot be read at the moment" in texts(app.error)
    # The reason is in the log, never on the public page.
    assert "secret-host" not in texts(app.error) + texts(app.markdown) + texts(app.caption)
    assert "secret-host" in capsys.readouterr().out


def test_the_public_page_hides_error_details_and_the_developer_menu():
    import tomllib

    settings = tomllib.loads((PAGE.parents[3] / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert settings["client"] == {"toolbarMode": "minimal", "showErrorDetails": "none"}
    assert settings["browser"]["gatherUsageStats"] is False


def check_page(folder: Path) -> subprocess.CompletedProcess:
    """Runs the check script of CI on the files of `folder`. A new process, because the script sets the clock."""
    # PYTHONUTF8=1: on Windows, Python would print the "°" of the temperature in another
    # encoding than the one this test reads.
    return subprocess.run(
        [sys.executable, str(EXAMPLE / "check_page.py"), str(PAGE)],
        env=os.environ | {reader.FOLDER_VARIABLE: str(folder), "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8",
    )


def test_the_example_files_pass_the_check_of_the_image():
    # The same script as in CI, where it runs inside the image.
    result = check_page(EXAMPLE)
    assert result.returncode == 0 and "page OK" in result.stdout, result.stderr


def test_the_check_of_the_image_fails_without_the_example_files(tmp_path):
    result = check_page(tmp_path)
    assert result.returncode != 0 and "no published forecast" in result.stderr
