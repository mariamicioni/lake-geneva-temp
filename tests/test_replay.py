"""Tests for common/web.py: the whole pipeline on saved API answers (replay mode) and answers that break off. No internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push. CI also runs
# the Docker image on the same saved answers (.github/workflows/ci.yml, MS2 review A3).
import datetime as dt
import http.client  # IncompleteRead: what Python says when a connection breaks off
import io
import json
import runpy  # runs the check script of the fixtures folder and returns its functions
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from lakegeneva.common import features, web
from lakegeneva.features import ingest_water, ingest_weather_runs, run_pipeline

ANSWERS = Path(__file__).parent / "fixtures" / "replay"


def no_internet(*args, **kwargs):
    raise AssertionError("the replay mode must not use the internet")


class CutAnswer(io.BytesIO):
    """A web answer whose connection breaks off: 2 bytes arrived, 979 are missing."""

    def read(self, *args):
        raise http.client.IncompleteRead(b'{"', 979)


def test_each_api_has_one_saved_answer_by_host_and_path():
    # The query (dates, point) is left out: it changes every day.
    assert web.answer_name("https://data.bafu.admin.ch/api") == "data.bafu.admin.ch_api.json"
    url = "https://previous-runs-api.open-meteo.com/v1/forecast?latitude=46.2&start_date=2026-11-20"
    assert web.answer_name(url) == "previous-runs-api.open-meteo.com_v1_forecast.json"
    # Every API of the daily run has its answer in the fixtures folder.
    for name in (
        "data.bafu.admin.ch_api.json",
        "previous-runs-api.open-meteo.com_v1_forecast.json",
        "api.open-meteo.com_v1_forecast.json",
        "single-runs-api.open-meteo.com_v1_forecast.json",
    ):
        assert (ANSWERS / name).is_file(), name


def test_without_the_variable_the_request_goes_to_the_web(monkeypatch):
    monkeypatch.delenv(web.REPLAY, raising=False)
    sent = []
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout: sent.append((request.full_url, timeout)) or io.BytesIO(b"answer")
    )

    with web.open_url(urllib.request.Request("https://api.open-meteo.com/v1/forecast?x=1"), timeout=5) as response:
        assert response.read() == b"answer"
    assert sent == [("https://api.open-meteo.com/v1/forecast?x=1", 5)]


def test_an_answer_that_breaks_off_counts_as_a_lost_connection(monkeypatch):
    # The downloads try an OSError again. IncompleteRead is none (found on 22.12.2026).
    monkeypatch.delenv(web.REPLAY, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: CutAnswer())

    with pytest.raises(OSError, match="broke off.*979 more expected"):
        web.open_url(urllib.request.Request("https://api.open-meteo.com/v1/forecast"), timeout=5)


def test_an_error_answer_that_breaks_off_counts_as_a_lost_connection_too(monkeypatch):
    # An answer with the code 400 has a text as well, and its connection can break off
    # (review of 22.12.2026: ingest_weather_single.py reads that text).
    def cut_error(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, CutAnswer())

    monkeypatch.delenv(web.REPLAY, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", cut_error)

    with pytest.raises(ConnectionError, match="broke off"):
        web.open_url(urllib.request.Request("https://api.example/v1"), timeout=60)


def test_a_whole_error_answer_keeps_its_code_and_its_text(monkeypatch):
    def refused(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"run not available"))

    monkeypatch.delenv(web.REPLAY, raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", refused)

    with pytest.raises(urllib.error.HTTPError) as problem:
        web.open_url(urllib.request.Request("https://api.example/v1"), timeout=60)
    assert (problem.value.code, problem.value.read()) == (400, b"run not available")


def test_a_weather_answer_that_breaks_off_is_tried_again(monkeypatch):
    monkeypatch.delenv(web.REPLAY, raising=False)
    good = (ANSWERS / "previous-runs-api.open-meteo.com_v1_forecast.json").read_bytes()
    answers, waits = [CutAnswer(), io.BytesIO(good)], []
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: answers.pop(0))
    monkeypatch.setattr(time, "sleep", waits.append)  # no real waiting in a test

    # The second answer is complete, after one minute of waiting. It holds exactly these days.
    hours = ingest_weather_runs.fetch(dt.date(2026, 11, 20), dt.date(2026, 11, 28))
    assert hours == json.loads(good)["hourly"] and waits == [60] and answers == []


def test_water_uses_existenz_when_the_answer_of_bafu_breaks_off(monkeypatch, tmp_path):
    monkeypatch.delenv(web.REPLAY, raising=False)
    asked, waits = [], []

    def fake_urlopen(request, timeout):
        asked.append(request.full_url)
        if request.full_url == ingest_water.BAFU_API_URL:
            return CutAnswer()
        payload = [{"timestamp": 1760000000, "par": "temperature", "val": 18.5}]
        return io.BytesIO(json.dumps({"payload": payload}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", waits.append)

    # Three tries at BAFU with a minute between them, then the fallback.
    path = ingest_water.download_daily(out=tmp_path)
    assert asked[:3] == [ingest_water.BAFU_API_URL] * 3 and asked[3].startswith(ingest_water.API_URL)
    assert len(asked) == 4 and waits == [60, 60]
    assert "18.5" in path.read_text(encoding="utf-8")


def test_a_missing_answer_stops_at_once(monkeypatch, tmp_path):
    # Not an OSError: the download scripts would retry that three times with a minute
    # of waiting, and a missing file does not appear by waiting.
    monkeypatch.setenv(web.REPLAY, str(tmp_path))
    monkeypatch.setattr(urllib.request, "urlopen", no_internet)

    with pytest.raises(web.MissingAnswer, match="data.bafu.admin.ch_api.json") as stop:
        web.open_url(urllib.request.Request("https://data.bafu.admin.ch/api"), timeout=5)
    assert not isinstance(stop.value, OSError)


def test_the_whole_pipeline_runs_on_the_saved_answers_without_internet(monkeypatch, tmp_path):
    # The same as CI's image check: all five steps of run_pipeline, in an empty folder,
    # with the internet switched off. A change that breaks a download or the table fails here.
    monkeypatch.setenv(web.REPLAY, str(ANSWERS))
    monkeypatch.setattr(urllib.request, "urlopen", no_internet)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_pipeline"])

    run_pipeline.main()

    # One raw file per download, and the feature table built from them.
    assert len(list((tmp_path / "data" / "raw").glob("*.csv"))) == 4
    table = pd.read_parquet(tmp_path / "data" / "features" / "features.parquet")
    # The same check as in CI's image job (tests/fixtures/replay/check_table.py): the
    # issue day 26.11, all ten features on its row, and some rows with a label.
    assert check_table(table).startswith("table OK: issue day 2026-11-26 with all 10 features")
    # And the check really fails when a feature is missing on the issue day (review of
    # 27.11.2026: without wind the date was still right, and the old check stayed green).
    broken = table.copy()
    broken.loc[features.issue_day(table), "wind_sw_fc_d0"] = None
    with pytest.raises(SystemExit, match="misses wind_sw_fc_d0"):
        check_table(broken)
    unlabelled = table.assign(**{features.LABEL: None})
    with pytest.raises(SystemExit, match="no row has a label"):
        check_table(unlabelled)
    # Labels, but every labelled row misses a feature: no row to learn from (review of
    # 27.11.2026: this passed before). The row of the issue day has no label, so it stays complete.
    no_training_row = table.copy()
    no_training_row.loc[table[features.LABEL].notna(), "wind_max_fc_d1"] = None
    with pytest.raises(SystemExit, match="none has all 10 features too"):
        check_table(no_training_row)


def check_table(table: pd.DataFrame) -> str:
    """The check function of tests/fixtures/replay/check_table.py (a plain script, not a module)."""
    return runpy.run_path(str(ANSWERS / "check_table.py"))["check"](table)
