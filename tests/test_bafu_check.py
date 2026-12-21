"""Tests for the BAFU check of an evening try (features/bafu_check.py). No internet: the download is replaced."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import subprocess
import sys
from zoneinfo import ZoneInfo

import pytest

from lakegeneva.common import features
from lakegeneva.features import bafu_check, ingest_water

S = dt.date(2026, 12, 17)  # an evening on which BAFU was late (86 readings at 23:40)
SWISS = ZoneInfo("Europe/Zurich")


def swiss(hour: int, minute: int, second: int = 0, day: dt.date = S) -> dt.datetime:
    """A Swiss clock time on `day`, as the UTC time the code gets."""
    return dt.datetime.combine(day, dt.time(hour, minute, second), tzinfo=SWISS).astimezone(dt.UTC)


def readings(start_utc: dt.datetime, count: int) -> dict[int, dict[str, float]]:
    """`count` 10-minute readings from `start_utc` on, in the shape the APIs give them."""
    return {
        int((start_utc + dt.timedelta(minutes=10 * i)).timestamp()): {"temperature": 8.6, "flow": 200.0}
        for i in range(count)
    }


# --- When a try may wait ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("now", "last_chance", "next_try", "expected"),
    [
        (swiss(20, 17), False, True, True),  # the scheduler's first try of the evening
        (swiss(23, 17), False, True, True),
        (swiss(23, 39, 59), False, True, True),
        (swiss(23, 40), False, True, False),  # from 23:40 on: the last try, it always rebuilds
        (swiss(23, 47), False, True, False),
        (swiss(1, 45, day=S + dt.timedelta(days=1)), False, True, False),  # after midnight
        (swiss(20, 17), True, True, False),  # the catch-up run never waits
        # No later try planned (GitHub's own schedule, a run by hand): it never waits,
        # or that evening's downloads and audit copy would be lost (review of 21.12.2026).
        (swiss(20, 17), False, False, False),
        (swiss(23, 10), False, False, False),  # GitHub's 19:29 UTC run, started 3 hours late
    ],
)
def test_only_an_early_scheduler_try_may_wait_for_bafu(now, last_chance, next_try, expected):
    assert bafu_check.may_wait(S, now, last_chance, next_try) is expected


def test_the_last_try_is_at_23_40_swiss_time_also_in_summer():
    summer = dt.date(2026, 7, 10)
    assert bafu_check.last_try_from(summer) == dt.datetime(2026, 7, 10, 21, 40, tzinfo=dt.UTC)
    assert bafu_check.last_try_from(S) == dt.datetime(2026, 12, 17, 22, 40, tzinfo=dt.UTC)


# --- What a try decides ------------------------------------------------------------------


def test_enough_readings_rebuild_and_too_few_wait():
    needed, count, text = bafu_check.decide(S, swiss(20, 17), False, True, count=lambda day: 96)
    assert needed and count == 96 and "the pipeline runs" in text
    # The same limit as the pipeline: 90 is enough, 89 is not.
    assert bafu_check.decide(S, swiss(20, 17), False, True, count=lambda day: 90)[0]
    needed, count, text = bafu_check.decide(S, swiss(22, 47), False, True, count=lambda day: 71)
    assert not needed and count == 71
    assert "only 71 of the 90 readings of 17.12.2026" in text
    assert not bafu_check.decide(S, swiss(20, 17), False, True, count=lambda day: 89)[0]


def test_the_last_try_and_the_catch_up_run_do_not_even_ask():
    def must_not_ask(day: dt.date) -> int:
        raise AssertionError("BAFU was asked")

    assert bafu_check.decide(S, swiss(23, 47), False, True, count=must_not_ask)[:2] == (True, None)
    needed, count, text = bafu_check.decide(S, swiss(20, 17), True, True, count=must_not_ask)
    assert (needed, count) == (True, None) and text.startswith("the catch-up run")
    # GitHub's own evening run, early enough to wait, but no try comes after it.
    needed, count, text = bafu_check.decide(S, swiss(23, 10), False, False, count=must_not_ask)
    assert (needed, count) == (True, None) and text.startswith("no later try is planned")


@pytest.mark.parametrize("problem", [OSError("BAFU does not answer"), SystemExit("The API returned no readings.")])
def test_a_failing_check_never_blocks_the_pipeline(problem):
    # The check must never be the reason a forecast is missing (review of 20.12.2026):
    # the normal pipeline has its own fallback (existenz.ch) and its own checks.
    def broken(day: dt.date) -> int:
        raise problem

    needed, count, text = bafu_check.decide(S, swiss(20, 17), False, True, count=broken)
    assert (needed, count) == (True, None) and "the BAFU check failed" in text


# --- How it counts: exactly like the pipeline ----------------------------------------------


def test_the_live_count_counts_the_swiss_day_and_keeps_the_earlier_downloads(tmp_path, monkeypatch):
    # The Swiss day 17.12 runs from 16.12 23:00 UTC to 17.12 23:00 UTC (winter), and
    # 18:00 Swiss time is 17:00 UTC.
    # An earlier download (the morning catch-up of the evening before) has the first
    # readings of the night: 23:50 Swiss time on 16.12 (not 17.12!) and 00:00-00:20.
    earlier = readings(dt.datetime(2026, 12, 16, 22, 50, tzinfo=dt.UTC), 4)
    ingest_water.write_csv(earlier, tmp_path / "water_2606_fetched_2026-12-17.csv")
    # BAFU's answer now: from 00:30 Swiss time to 18:50, but without 00:00-00:20.
    answer = readings(dt.datetime(2026, 12, 16, 23, 30, tzinfo=dt.UTC), 111)
    monkeypatch.setattr(ingest_water, "fetch_bafu", lambda start, end: answer)

    count = bafu_check.live_count(S, tmp_path, pull=False)  # the earlier file is already there

    # 00:30-17:50 Swiss time from the new download (105) + 00:00-00:20 from the earlier
    # one (3) = 108. Not the 23:50 of the day before, not the readings from 18:00 on.
    assert count == 108
    # The new download was saved next to the earlier one, as the pipeline would do.
    assert len(list(tmp_path.glob("water_2606_fetched_*.csv"))) == 2
    # And it is the pipeline's own count of the same files.
    table = features.water_features(features.load_water(tmp_path))
    assert int(table.loc["2026-12-17", "n_readings_d0"]) == count


def test_the_live_count_uses_the_same_download_as_the_pipeline(tmp_path, monkeypatch):
    # BAFU down: the same fallback to existenz.ch as in the daily job.
    def broken_bafu(start: dt.date, end: dt.date) -> dict:
        raise OSError("BAFU does not answer")

    asked = []
    monkeypatch.setattr(ingest_water, "fetch_bafu", broken_bafu)
    monkeypatch.setattr(
        ingest_water,
        "fetch",
        lambda start, end: asked.append((start, end)) or readings(dt.datetime(2026, 12, 16, 23, 0, tzinfo=dt.UTC), 95),
    )

    assert bafu_check.live_count(S, tmp_path, pull=False) == 95
    # The last 7 days until tomorrow, like the daily run (ingest_water.download_daily).
    today = dt.datetime.now(dt.UTC).date()
    assert asked == [(today - dt.timedelta(days=7), today + dt.timedelta(days=1))]


def test_the_earlier_downloads_come_from_the_bucket_first(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **options: calls.append((command, options)))
    monkeypatch.setattr(ingest_water, "fetch_bafu", lambda start, end: calls.append("download") or readings(
        dt.datetime(2026, 12, 16, 23, 0, tzinfo=dt.UTC), 96))

    assert bafu_check.live_count(S, tmp_path / "raw") == 96
    # First the pull of the folder's pointer file, then the new download next to it.
    command, options = calls[0]
    assert command == ["dvc", "pull", f"{tmp_path / 'raw'}.dvc"]
    assert options["check"] is True  # a failed pull must raise, not pass quietly
    assert options["timeout"] < 4 * 60  # stops before the 4 minutes of the whole check
    assert calls[1] == "download"
    assert bafu_check.live_count.__defaults__[0] == "data/raw"  # data/raw.dvc in the job


@pytest.mark.parametrize(
    "problem",
    [
        subprocess.CalledProcessError(1, ["dvc", "pull"]),  # the bucket said no
        subprocess.TimeoutExpired(["dvc", "pull"], 150),  # the bucket is too slow
        FileNotFoundError("dvc"),  # no dvc on the machine
    ],
)
def test_without_the_earlier_downloads_the_try_rebuilds_instead_of_waiting(tmp_path, monkeypatch, problem):
    # With only the new download the count can be lower than the pipeline's, and the try
    # would wait for nothing (review of 21.12.2026). So a failed pull means: rebuild.
    def failing_pull(command: list[str], **options: object) -> None:
        raise problem

    monkeypatch.setattr(subprocess, "run", failing_pull)
    monkeypatch.setattr(ingest_water, "fetch_bafu", lambda start, end: pytest.fail("counted without the earlier files"))

    needed, count, text = bafu_check.decide(S, swiss(20, 17), False, True, count=lambda day: bafu_check.live_count(day, tmp_path))
    assert (needed, count) == (True, None) and "the BAFU check failed" in text


def test_a_try_that_must_rebuild_does_not_pull_or_download(monkeypatch):
    # The last try and the catch-up run rebuild anyway: no 35 MB from the bucket for nothing.
    monkeypatch.setattr(subprocess, "run", lambda command, **options: pytest.fail("pulled"))
    monkeypatch.setattr(ingest_water, "download_daily", lambda **options: pytest.fail("downloaded"))
    assert bafu_check.decide(S, swiss(23, 47), False, True)[:2] == (True, None)
    assert bafu_check.decide(S, swiss(20, 17), True, True)[:2] == (True, None)
    assert bafu_check.decide(S, swiss(20, 17), False, False)[:2] == (True, None)


# --- The command, as the job "ready" runs it ---------------------------------------------


def test_the_command_writes_the_outputs_of_the_job(tmp_path, monkeypatch, capsys):
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(bafu_check, "live_count", lambda day, raw: 71)
    # An evening far ahead, so the real clock is always before its last try.
    monkeypatch.setattr(sys, "argv", ["bafu_check", "--service-day", "2099-01-01", "--next-try-planned"])

    bafu_check.main()

    assert output.read_text(encoding="utf-8") == "needed=false\nbafu_readings=71\n"
    assert "::notice title=Waiting for BAFU::" in capsys.readouterr().out
    # Without --next-try-planned (GitHub's own run): rebuild, BAFU not asked.
    monkeypatch.setattr(sys, "argv", ["bafu_check", "--service-day", "2099-01-01"])
    bafu_check.main()
    assert output.read_text(encoding="utf-8").endswith("needed=true\nbafu_readings=\n")
    assert "::notice title=Pipeline needed::no later try is planned" in capsys.readouterr().out
    # The catch-up run: rebuild, and no count (BAFU was not asked).
    monkeypatch.setattr(sys, "argv", ["bafu_check", "--service-day", "2099-01-01", "--last-chance"])
    bafu_check.main()
    assert output.read_text(encoding="utf-8").endswith("needed=true\nbafu_readings=\n")
    assert "::notice title=Pipeline needed::the catch-up run" in capsys.readouterr().out


def test_outside_github_the_outputs_are_printed(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    bafu_check.write_outputs(True, 96)
    assert capsys.readouterr().out == "needed=true\nbafu_readings=96\n"
