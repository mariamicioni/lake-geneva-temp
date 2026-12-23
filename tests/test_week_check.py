"""Tests for the once-per-week rule of the automatic retrain (training/week_check.py). No MLflow server: the versions are fakes."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from lakegeneva.training import track, week_check

SWISS = ZoneInfo("Europe/Zurich")


def swiss(year: int, month: int, day: int, hour: int = 12, minute: int = 0) -> dt.datetime:
    """A Swiss clock time, as the UTC time the code gets."""
    return dt.datetime(year, month, day, hour, minute, tzinfo=SWISS).astimezone(dt.UTC)


def version(number: str, created: dt.datetime, gate: str | None = "passed", promoted: dt.datetime | None = None) -> SimpleNamespace:
    """A fake MLflow ModelVersion with what the rule reads: number, creation time (ms) and tags."""
    tags = {} if gate is None else {"gate": gate}
    if promoted is not None:
        tags[track.PROMOTED_AT] = promoted.isoformat(timespec="seconds")  # as track.stamp_promotion writes it
    return SimpleNamespace(version=number, creation_timestamp=int(created.timestamp() * 1000), tags=tags)


MONDAY = swiss(2026, 12, 21, 8, 50)  # v9: registered and promoted by the retrain started by hand on 21.12.2026
NEXT_MONDAY = swiss(2026, 12, 28, 7, 20)


# --- The Swiss week -----------------------------------------------------------------------


def test_the_week_starts_on_monday_at_midnight_swiss_time():
    # Sunday 20.12.2026 23:30 UTC is already Monday 00:30 in Switzerland (winter, UTC+1).
    assert week_check.swiss_week(dt.datetime(2026, 12, 20, 23, 30, tzinfo=dt.UTC)) == (2026, 52)
    assert week_check.swiss_week(dt.datetime(2026, 12, 20, 22, 59, tzinfo=dt.UTC)) == (2026, 51)  # Sunday 23:59
    # In summer (UTC+2) the week starts at 22:00 UTC on Sunday.
    assert week_check.swiss_week(dt.datetime(2026, 7, 12, 22, 0, tzinfo=dt.UTC)) == (2026, 29)
    assert week_check.swiss_week(dt.datetime(2026, 7, 12, 21, 59, tzinfo=dt.UTC)) == (2026, 28)


def test_the_week_of_new_year_is_one_week():
    # Thursday 31.12.2026 and Sunday 03.01.2027 are both in ISO week 53 of 2026; the
    # calendar year alone would split that week in two.
    assert week_check.swiss_week(swiss(2026, 12, 31)) == week_check.swiss_week(swiss(2027, 1, 3)) == (2026, 53)
    assert week_check.swiss_week(swiss(2027, 1, 4, 0, 0)) == (2027, 1)


# --- When the champion counts as promoted this week ------------------------------------------


def test_a_champion_promoted_this_week_stops_the_next_automatic_run():
    v10 = version("10", NEXT_MONDAY, promoted=NEXT_MONDAY + dt.timedelta(minutes=3))
    # GitHub's late fallback on the same Monday evening, after new data (23:47 UTC) ...
    assert week_check.promoted_this_week(v10, dt.datetime(2026, 12, 28, 23, 47, tzinfo=dt.UTC))
    # ... and any automatic run until Sunday 24:00 Swiss time.
    assert week_check.promoted_this_week(v10, swiss(2027, 1, 3, 23, 59))
    # Next Monday at 00:00 Swiss time the new week begins: train again.
    assert not week_check.promoted_this_week(v10, swiss(2027, 1, 4, 0, 0))


def test_the_promotion_time_counts_not_the_creation_time():
    # v8 was registered last week but promoted by hand only this week (a rollback): no
    # automatic run this week may train and move the alias away again.
    v8 = version("8", swiss(2026, 12, 14, 23, 50), "promoted by hand", promoted=swiss(2026, 12, 29, 10, 0))
    assert week_check.promoted_this_week(v8, swiss(2026, 12, 30))
    # And a version registered this week but promoted last week cannot happen; the other
    # way round: registered and promoted last week -> train.
    v9 = version("9", MONDAY, promoted=MONDAY)
    assert not week_check.promoted_this_week(v9, NEXT_MONDAY)


def test_a_promotion_that_failed_halfway_does_not_stop_the_week():
    # Codex's case (review of 21.12.2026): v10 passed the gate, its tag "gate" says
    # "passed", but moving the alias failed. The champion is still v9 from last week
    # (with its promotion time), so the next automatic run trains again. v10 itself
    # is not the champion, so the rule never even looks at it.
    champion = version("9", MONDAY, promoted=MONDAY)
    assert not week_check.promoted_this_week(champion, NEXT_MONDAY + dt.timedelta(hours=10))


def test_an_older_champion_without_the_tag_counts_from_its_creation():
    # v9 was promoted before the tag promoted_at_utc existed: its creation time stands
    # in, if its gate tag says it was promoted (so a GitHub run later on 21.12 stops).
    v9 = version("9", MONDAY)
    assert week_check.promoted_this_week(v9, dt.datetime(2026, 12, 21, 23, 47, tzinfo=dt.UTC))
    assert week_check.promoted_this_week(version("9", MONDAY, "promoted by hand"), MONDAY)
    assert not week_check.promoted_this_week(v9, NEXT_MONDAY)


@pytest.mark.parametrize("gate", ["error", "failed", None])
def test_without_a_promotion_tag_or_time_nothing_counts(gate):
    # Not a normal champion (the alias moves only after "passed" or by hand), but if
    # the tags say nothing about a promotion, the run trains.
    assert not week_check.promoted_this_week(version("9", MONDAY, gate), MONDAY)


def test_no_champion_means_train():
    assert not week_check.promoted_this_week(None, MONDAY)


def test_a_promotion_time_without_a_time_zone_is_refused():
    broken = version("10", NEXT_MONDAY)
    broken.tags[track.PROMOTED_AT] = "2026-12-28T07:20:00"  # no +00:00
    with pytest.raises(ValueError, match="without a time zone"):
        week_check.promoted_at(broken)


# --- The decision and the command -----------------------------------------------------------


def test_the_decision_says_why():
    v10 = version("10", NEXT_MONDAY, promoted=NEXT_MONDAY)
    needed, text = week_check.decide(dt.datetime(2026, 12, 28, 23, 47, tzinfo=dt.UTC), lambda: v10)
    assert not needed
    assert "the champion v10 was promoted on 28.12.2026 07:20 Swiss time (gate: passed)" in text
    assert "start Retrain by hand (source: manual)" in text
    needed, text = week_check.decide(swiss(2027, 1, 4, 7, 17), lambda: v10)
    assert needed and "the champion v10 was not promoted in week 1 of 2027" in text
    needed, text = week_check.decide(MONDAY, lambda: None)
    assert needed and "no champion yet" in text


@pytest.mark.parametrize("problem", [OSError("DagsHub does not answer"), ValueError("a broken tag")])
def test_a_registry_that_cannot_be_read_never_stops_the_training(problem):
    def broken() -> None:
        raise problem

    needed, text = week_check.decide(MONDAY, broken)
    assert needed and f"the registry could not be read ({type(problem).__name__}: {problem})" in text
    # A broken promotion time is read inside the same guard.
    bad = version("10", NEXT_MONDAY)
    bad.tags[track.PROMOTED_AT] = "yesterday"
    assert week_check.decide(NEXT_MONDAY, lambda: bad)[0]


def test_the_command_writes_the_output_of_the_job(tmp_path, monkeypatch, capsys):
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    # A champion promoted "now": the real clock is in its week.
    now = dt.datetime.now(dt.UTC)
    monkeypatch.setattr(week_check, "champion_version", lambda: version("9", now, promoted=now))
    week_check.main()
    assert output.read_text(encoding="utf-8") == "needed=false\n"
    assert "::notice title=Already retrained this week::the champion v9 was promoted" in capsys.readouterr().out
    monkeypatch.setattr(week_check, "champion_version", lambda: None)
    week_check.main()
    assert output.read_text(encoding="utf-8") == "needed=false\nneeded=true\n"
    assert "::notice title=Retrain needed::" in capsys.readouterr().out


def test_outside_github_the_output_is_printed(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    week_check.write_output(True)
    assert capsys.readouterr().out == "needed=true\n"


def test_the_champion_is_read_through_its_alias(monkeypatch):
    import mlflow

    asked = []

    class Client:
        def get_registered_model(self, name: str) -> SimpleNamespace:
            asked.append(("model", name))
            return SimpleNamespace(aliases={"champion": 9})  # MLflow may give the number as int

        def get_model_version(self, name: str, number: str) -> SimpleNamespace:
            asked.append(("version", name, number))
            return version(number, MONDAY)

    monkeypatch.setattr(mlflow, "MlflowClient", Client)
    assert week_check.champion_version().version == "9"
    assert asked == [("model", "lake-geneva-temp"), ("version", "lake-geneva-temp", "9")]
    # Without the alias: no champion, no second question.
    Client.get_registered_model = lambda self, name: SimpleNamespace(aliases={})
    assert week_check.champion_version() is None
