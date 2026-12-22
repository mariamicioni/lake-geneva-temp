"""Tests for the check of the weather answers (MS3 editorial point A3). They do not use the internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
#
# The answers are the saved real ones of tests/fixtures/replay/ (README there), so the
# tests also show that the three real APIs send exactly what the check asks for.
import csv
import datetime as dt
import io
import json
from pathlib import Path

import pytest

from lakegeneva.common import open_meteo, web
from lakegeneva.features import ingest_weather, ingest_weather_runs, ingest_weather_single

SAVED = Path(__file__).parent / "fixtures" / "replay"
NEWEST = "api.open-meteo.com_v1_forecast.json"
# The three downloads: the script, the options that ask for the hours of the saved answer
# once more, that answer, and the ending of the names in it.
DOWNLOADS = {
    "48 hours old": (
        ingest_weather_runs,
        ["--start", "2026-11-20", "--end", "2026-11-28"],
        "previous-runs-api.open-meteo.com_v1_forecast.json",
        "_previous_day2",
    ),
    # This one always asks from today on, so the clock below shows the day of the answer.
    "newest": (ingest_weather, [], NEWEST, ""),
    "06 UTC run": (
        ingest_weather_single,
        ["--start", "2026-11-21", "--end", "2026-11-21"],
        "single-runs-api.open-meteo.com_v1_forecast.json",
        "",
    ),
}


class Clock(dt.datetime):
    """A clock that stands still: 23:30 UTC on the day of the saved answers, so in Switzerland the next day has begun."""

    @classmethod
    def now(cls, tz=None):
        return cls(2026, 11, 27, 23, 30, tzinfo=tz) if tz is dt.UTC else cls(2026, 11, 28, 0, 30, tzinfo=tz)


def saved(name: str) -> dict:
    """The saved real answer of one API, as json.load() gives it."""
    return json.loads((SAVED / name).read_text(encoding="utf-8"))


def check(answer: dict, first: dt.datetime = dt.datetime(2026, 11, 27), count: int = 72) -> dict:
    """checked_hours() as the newest forecast uses it: three days from 27.11.2026 on."""
    return open_meteo.checked_hours(answer, first=first, count=count)


@pytest.fixture
def api(monkeypatch, tmp_path):
    """A fake Open-Meteo: api(download, answers) prepares one download, which saves into tmp_path.

    Returns its main(), the list of its requests and the list of its waiting times. Every
    request gets the next answer; the last answer is given again and again.
    """

    def prepare(download: str, *answers: dict):
        script, options, _, _ = DOWNLOADS[download]
        requests, waits = [], []

        def fake_urlopen(request, timeout):
            requests.append(request.full_url)
            answer = answers[min(len(requests), len(answers)) - 1]
            return io.BytesIO(json.dumps(answer).encode())  # bytes, like a real HTTP response

        monkeypatch.setattr(script.urllib.request, "urlopen", fake_urlopen)
        monkeypatch.setattr(script.time, "sleep", waits.append)  # no real waiting in a test
        monkeypatch.setattr(dt, "datetime", Clock)
        monkeypatch.setattr("sys.argv", [script.__name__, "--out", str(tmp_path), *options])
        return script.main, requests, waits

    return prepare


def saved_rows(folder: Path) -> list[dict]:
    """The rows of the one file that a download has saved."""
    [file] = folder.iterdir()
    return list(csv.DictReader(file.read_text(encoding="utf-8").splitlines()))


# --- A good answer ---------------------------------------------------------------------------


@pytest.mark.parametrize("download", DOWNLOADS)
def test_a_real_answer_is_saved_completely(api, tmp_path, download):
    script, _, name, suffix = DOWNLOADS[download]
    answer = saved(name)
    main, requests, _ = api(download, answer)

    main()

    # One request, and every hour and every value is in the file, exactly as it was sent.
    assert len(requests) == 1
    rows = saved_rows(tmp_path)
    assert [row["time_utc"] for row in rows] == answer["hourly"]["time"]
    for column in (variable + suffix for variable in open_meteo.UNITS):
        sent = ["" if value is None else str(value) for value in answer["hourly"][column]]
        assert [row[column] for row in rows] == sent
    # The check looks at every variable that the script saves, not at fewer.
    assert list(open_meteo.UNITS) == script.VARIABLES


# --- Another unit: the download stops at once ---------------------------------------------------


@pytest.mark.parametrize("download", DOWNLOADS)
@pytest.mark.parametrize(
    ("variable", "unit"),
    [
        ("temperature_2m", "K"),  # what the reviewer of MS3 tried: Kelvin ...
        ("wind_speed_10m", "m/s"),  # ... and m/s, which no limit can see
        ("sunshine_duration", "h"),
        ("wind_direction_10m", "rad"),
        ("temperature_2m", None),  # the answer does not name the unit at all
        ("time", "unixtime"),  # the times as seconds since 1970 instead of a date and an hour
    ],
)
def test_another_unit_stops_the_download_at_once(api, tmp_path, download, variable, unit):
    _, _, name, suffix = DOWNLOADS[download]
    answer = saved(name)
    # The times have the same name in every answer, the four variables get the ending.
    column = variable if variable == "time" else variable + suffix
    right = answer["hourly_units"].pop(column)
    if unit is not None:
        answer["hourly_units"][column] = unit
    main, requests, waits = api(download, answer)

    # The message names the value, the wrong unit and the right one.
    with pytest.raises(open_meteo.WrongUnits) as stop:
        main()
    assert f"{column} in {unit!r} instead of {right!r}" in str(stop.value)
    # Exactly one request and no waiting: another unit does not go away after a minute.
    assert len(requests) == 1 and waits == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("download", DOWNLOADS)
@pytest.mark.parametrize("offset", [3600, False, None])
def test_times_that_are_not_utc_stop_the_download_at_once(api, tmp_path, download, offset):
    # The first download files had this: "00:00" in Swiss winter time is 23:00 UTC of the day
    # before, so every value would move by one hour. The times look right, only the offset
    # shows it. False is no number, but Python counts it as 0. None: the answer does not name
    # its offset at all.
    answer = saved(DOWNLOADS[download][2])
    del answer["utc_offset_seconds"]
    if offset is not None:
        answer["utc_offset_seconds"] = offset
    main, requests, waits = api(download, answer)

    with pytest.raises(open_meteo.WrongUnits, match=f"times {offset} seconds away from UTC"):
        main()
    assert len(requests) == 1 and waits == []
    assert list(tmp_path.iterdir()) == []


def test_the_message_names_every_wrong_unit():
    # So one look at the log of the job is enough.
    answer = saved(NEWEST)
    answer["hourly_units"] = dict.fromkeys(answer["hourly_units"], "x")

    with pytest.raises(open_meteo.WrongUnits) as stop:
        check(answer)
    assert all(f"{variable} in 'x'" in str(stop.value) for variable in open_meteo.UNITS)


def test_a_variable_without_any_value_has_no_unit_to_check():
    # The 48-hour-old sunshine does not exist before 20.01.2024. The downloads have their
    # own rule for empty answers, so an odd unit of nothing must not stop them.
    answer = saved(NEWEST)
    answer["hourly"]["sunshine_duration"] = [None] * 72
    answer["hourly_units"]["sunshine_duration"] = "undefined"
    assert check(answer) == answer["hourly"]

    # With one single value the unit counts again. 0 is a value: an hour without sun.
    answer["hourly"]["sunshine_duration"][0] = 0.0
    with pytest.raises(open_meteo.WrongUnits, match="sunshine_duration in 'undefined'"):
        check(answer)


# --- A damaged answer: three attempts, and nothing is saved ---------------------------------------


def only(hours: slice):
    """A damage: only these hours are left. All five lists stay equally long."""

    def damage(answer: dict, wind: str) -> None:
        answer["hourly"] = {name: values[hours] for name, values in answer["hourly"].items()}

    return damage


def leave_out_one_hour(answer: dict, wind: str) -> None:
    for values in answer["hourly"].values():
        del values[30]


def send_one_hour_twice(answer: dict, wind: str) -> None:
    for values in answer["hourly"].values():
        values.insert(30, values[30])


def send_one_row_more(time: str | None):
    """A damage: another row at the end, with this time (None = null)."""

    def damage(answer: dict, wind: str) -> None:
        for name, values in answer["hourly"].items():
            values.append(time if name == "time" else 0.0)

    return damage


def send_the_day_before(answer: dict, wind: str) -> None:
    times = [dt.datetime.fromisoformat(time) - dt.timedelta(days=1) for time in answer["hourly"]["time"]]
    answer["hourly"]["time"] = [f"{time:%Y-%m-%dT%H:%M}" for time in times]


def replace(column: str, value):
    """A damage: another value for one hour in the middle ("wind" = the list with the wind speeds)."""

    def damage(answer: dict, wind: str) -> None:
        answer["hourly"][wind if column == "wind" else column][30] = value

    return damage


# What can be wrong with an answer, and what the message must say about it. Each function
# damages a saved answer; wind is the name of its list with the wind speeds.
DAMAGES = {
    # The form: a part is missing, or it is no list.
    "no hours": ("incomplete answer", lambda answer, wind: answer.pop("hourly")),
    "no units": ("incomplete answer", lambda answer, wind: answer.pop("hourly_units")),
    "hours are null": ("incomplete answer", lambda answer, wind: answer.update(hourly=None)),
    "units are null": ("incomplete answer", lambda answer, wind: answer.update(hourly_units=None)),
    "no wind": ("incomplete answer", lambda answer, wind: answer["hourly"].pop(wind)),
    "wind is null": ("incomplete answer", lambda answer, wind: answer["hourly"].update({wind: None})),
    "last wind missing": ("incomplete answer", lambda answer, wind: answer["hourly"][wind].pop()),
    "last time missing": ("incomplete answer", lambda answer, wind: answer["hourly"]["time"].pop()),
    # An object and a text have a length too, so the length alone is not enough.
    "wind is an object": (
        "incomplete answer",
        lambda answer, wind: answer["hourly"].update({wind: {str(i): 9.0 for i in range(len(answer["hourly"][wind]))}}),
    ),
    "wind is a text": (
        "incomplete answer",
        lambda answer, wind: answer["hourly"].update({wind: "9" * len(answer["hourly"][wind])}),
    ),
    # The hours: exactly the ones that were asked for. Here all five lists stay equally long,
    # so only the times can show that something is wrong. [] in a message = no such hour.
    "without the first hour": (r"hour 1 is \['.*T0[17]:00'\] instead of \['", only(slice(1, None))),
    "without the last hour": (r"is \[\] instead of \['", only(slice(None, -1))),
    "without the last two hours": (r"is \[\] instead of \['", only(slice(None, -2))),
    "only one hour": (r"got 1; hour 2 is \[\] instead of", only(slice(1))),
    "no hour at all": (r"got 0; hour 1 is \[\] instead of", only(slice(0))),
    "one hour is left out": ("hour 31 is", leave_out_one_hour),
    "one hour is there twice": ("hour 32 is", send_one_hour_twice),
    "one hour more": (r"is \['2026-12-01T00:00'\] instead of \[\]", send_one_row_more("2026-12-01T00:00")),
    "one row more without a time": (r"is \[None\] instead of \[\]", send_one_row_more(None)),
    "the day before": ("hour 1 is", send_the_day_before),
    "one time is null": (r"hour 31 is \[None\] instead of", replace("time", None)),
    "one time is no time": (r"hour 31 is \['soon'\] instead of", replace("time", "soon")),
    "one time is no full hour": (r"hour 31 is \['2026-11-21T06:30'\] instead of", replace("time", "2026-11-21T06:30")),
    # The values: numbers.
    "one wind is true": ("is not a number", replace("wind", True)),
    "one wind is a text": ("is not a number", replace("wind", "calm")),
    "one wind is NaN": ("is not a number", replace("wind", float("nan"))),
    "one wind is infinite": ("is not a number", replace("wind", float("inf"))),
}


@pytest.mark.parametrize("download", DOWNLOADS)
@pytest.mark.parametrize("damage", DAMAGES)
def test_a_damaged_answer_is_tried_again_and_never_saved(api, tmp_path, download, damage):
    # This can be a short problem of the API: three attempts with a minute between them, as
    # for a lost connection. Before, a missing list stopped the script in the middle of its
    # file, and with a missing hour the job stayed green and lost it (reviews of 22.12.2026).
    _, _, name, suffix = DOWNLOADS[download]
    answer = saved(name)
    message, make_damage = DAMAGES[damage]
    make_damage(answer, "wind_speed_10m" + suffix)
    main, requests, waits = api(download, answer)

    with pytest.raises(ValueError, match=message):
        main()
    assert len(requests) == 3 and waits == [60, 60]
    # No file, not even a part of one.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("download", DOWNLOADS)
def test_the_next_attempt_can_bring_the_missing_hours(api, tmp_path, download):
    whole = saved(DOWNLOADS[download][2])
    damaged = saved(DOWNLOADS[download][2])
    only(slice(None, -2))(damaged, "")
    main, requests, waits = api(download, damaged, whole)

    main()

    # The second answer is complete: one minute of waiting, and no hour is lost.
    assert len(requests) == 2 and waits[0] == 60
    assert [row["time_utc"] for row in saved_rows(tmp_path)] == whole["hourly"]["time"]


@pytest.mark.parametrize("column", ["time", *open_meteo.UNITS])
def test_every_list_of_an_answer_must_be_complete(column):
    answer = saved(NEWEST)
    answer["hourly"][column].pop()

    # The message shows which list is too short: 71 values instead of 72.
    with pytest.raises(ValueError, match=f"'{column}': 71"):
        check(answer)


# The last one: all five lists are missing, so none of them is shorter than the others.
@pytest.mark.parametrize("answer", [[], None, "error", {}, {"hourly": {}, "hourly_units": {}}])
def test_an_answer_of_another_kind_is_incomplete(answer):
    with pytest.raises(ValueError, match="incomplete answer"):
        check(answer)


@pytest.mark.parametrize("variable", open_meteo.UNITS)
def test_every_value_must_be_a_number_or_empty(variable):
    answer = saved(NEWEST)
    # A whole number, a decimal number and an empty hour are fine.
    answer["hourly"][variable][:3] = [0, 0.5, None]
    assert check(answer) == answer["hourly"]

    # Not a number, also when Python can count with it (True is 1) or it looks like one.
    for value in (True, False, "8.5", [8.5], float("nan"), float("inf"), float("-inf")):
        answer["hourly"][variable][-1] = value
        with pytest.raises(ValueError, match=f"a value of {variable} is not a number"):
            check(answer)


# --- The replay mode (common/web.py) -----------------------------------------------------------


def test_in_the_replay_mode_the_day_may_differ_but_the_hours_must_be_complete(monkeypatch):
    # CI asks for the days around today and always gets the saved answer of 27.11.2026.
    answer, another_day = saved(NEWEST), dt.datetime(2027, 1, 10)
    monkeypatch.setenv(web.REPLAY, str(SAVED))
    assert check(answer, first=another_day) == answer["hourly"]

    # The rest of the rule stays, so CI also finds a script that asks for other hours than
    # it expects: the first clock time, and the number of hours.
    with pytest.raises(ValueError, match=r"hour 1 is \['2026-11-27T00:00'\] instead of \['2026-11-27T06:00'\]"):
        check(answer, first=another_day.replace(hour=6))
    for count, message in ((71, r"hour 72 is \['2026-11-29T23:00'\] instead of \[\]"), (73, r"hour 73 is \[\]")):
        with pytest.raises(ValueError, match=message):
            check(answer, first=another_day, count=count)
    # Without any hour there is no day to take over.
    only(slice(0))(answer, "")
    with pytest.raises(ValueError, match="asked for 72 hours, got 0"):
        check(answer, first=another_day)


def test_without_the_replay_mode_another_day_is_a_wrong_answer(monkeypatch):
    monkeypatch.delenv(web.REPLAY, raising=False)

    with pytest.raises(ValueError, match=r"hour 1 is \['2026-11-27T00:00'\] instead of \['2027-01-10T00:00'\]"):
        check(saved(NEWEST), first=dt.datetime(2027, 1, 10))
