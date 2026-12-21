"""Was the champion already promoted this week? A check before an automatic retrain (MS3 editorial point A1).

The retrain can be started by three things: GitHub's own schedule (often hours late),
the scheduler in Google Cloud (on time), and a person ("Run workflow"). Two
automatic starts on the same Monday would train twice and register two versions; a
late one on Monday evening would even train on newer data and could move the alias
again. So an AUTOMATIC run does not train again once this week's model is decided:

  - it stops (needed=false, the run stays green) if the CURRENT CHAMPION was promoted
    in this Swiss calendar week (Monday 00:00 to Sunday 24:00, Swiss time), by the
    gate or by a person (a rollback with track.py --promote is a promotion too);
  - it trains (needed=true) otherwise. A new version whose gate said "error" (the check
    could not run, e.g. DagsHub did not answer) or "failed" (e.g. G5, the table one day
    late) did not move the alias, so the champion is still last week's: a later run
    may do better. The same if the alias move itself failed;
  - it trains if the registry cannot be read or has no champion: then the training
    itself shows the problem, and a forecast never depends on this check.

A run started by a person (source "manual") does not run this check: it always trains,
for example after a change of the training code.

    python -m lakegeneva.training.week_check

It writes "needed=true|false" to $GITHUB_OUTPUT (the output of the job "week" in
retrain.yml), or prints it when it runs outside GitHub.
"""
# Why "promoted this week" and not "trained on this data version": a run that GitHub
# starts on Monday at 23:47 UTC (it happened on 14.12.2026) comes after Monday
# evening's feature pipeline, so it sees a NEW data version and would train again
# (reviews of 21.12.2026).
# Why the champion's promotion time (tag promoted_at_utc) and not "a version of this
# week says passed": track.py writes the tag "gate" BEFORE it moves the alias. If the
# move fails, the new version says "passed" but is not the champion, and a rule on
# that tag would block every retrain for the rest of the week (review of 21.12.2026).
# promoted_at_utc is written only after the move worked. MLflow itself keeps no
# history of the alias.
# Why without the DagsHub token: the registry of this public repository can be read
# without it, so the token stays in the one step that writes (the training).

import datetime as dt  # the clock and the weeks
import os  # GITHUB_OUTPUT: the file GitHub reads the job outputs from
from collections.abc import Callable  # type hint: the function that reads the champion
from typing import Protocol  # describes what the rule reads of an MLflow ModelVersion
from zoneinfo import ZoneInfo  # the Swiss clock of the week

from lakegeneva.common import features  # TIMEZONE: our days and weeks are Swiss ones
from lakegeneva.training.track import CHAMPION, MODEL_NAME, PROMOTED_AT  # the alias, the model, the tag

# Champions promoted before 21.12.2026 (v9 and older) have no tag promoted_at_utc. For
# them the creation time stands in, if their gate tag says that they were promoted. The
# champion was promoted right after its creation (the gate runs in the same job), unless
# a person promoted it later by hand: then this time is too early, and the run trains.
DONE_TAGS = ("passed", "promoted by hand")


class Version(Protocol):
    """What the rule reads of an MLflow ModelVersion (the tests use fakes with the same three fields)."""

    version: str  # the number, as text: "9"
    creation_timestamp: int  # when it was registered, milliseconds since 01.01.1970 (UTC)
    tags: dict[str, str] | None  # e.g. {"gate": "passed", "promoted_at_utc": "2026-12-28T06:20:12+00:00"}


def swiss_week(moment: dt.datetime) -> tuple[int, int]:
    """The Swiss calendar week of a moment: (ISO year, ISO week), from Monday 00:00 to Sunday 24:00 Swiss time."""
    # isocalendar(): the ISO year can differ from the calendar year around New Year:
    # Thursday 31.12.2026 and Sunday 03.01.2027 are both in week 53 of 2026.
    year, week, _ = moment.astimezone(ZoneInfo(features.TIMEZONE)).isocalendar()
    return year, week


def created_at(version: Version) -> dt.datetime:
    """When the version was registered (MLflow gives milliseconds since 01.01.1970, UTC)."""
    return dt.datetime.fromtimestamp(int(version.creation_timestamp) / 1000, dt.UTC)


def promoted_at(version: Version) -> dt.datetime | None:
    """When the alias moved to this version: its tag promoted_at_utc, or for an older champion its creation time."""
    tags = version.tags or {}
    if PROMOTED_AT in tags:
        moment = dt.datetime.fromisoformat(tags[PROMOTED_AT])
        if moment.tzinfo is None:  # track.py always writes +00:00; a time without a zone is unclear
            raise ValueError(f"{PROMOTED_AT} without a time zone: {tags[PROMOTED_AT]!r}")
        return moment
    return created_at(version) if tags.get("gate") in DONE_TAGS else None


def promoted_this_week(champion: Version | None, now: dt.datetime) -> bool:
    """Was the champion promoted in the Swiss week of `now`?"""
    if champion is None:
        return False
    moment = promoted_at(champion)
    return moment is not None and swiss_week(moment) == swiss_week(now)


def champion_version() -> Version | None:
    """The version the alias "champion" points to, read from MLflow (address from MLFLOW_TRACKING_URI), or None."""
    import mlflow  # only here: the tests of the rule above need no MLflow server

    client = mlflow.MlflowClient()
    aliases = client.get_registered_model(MODEL_NAME).aliases  # e.g. {"champion": "9"}
    if CHAMPION not in aliases:
        return None
    return client.get_model_version(MODEL_NAME, str(aliases[CHAMPION]))


def decide(now: dt.datetime, champion: Callable[[], Version | None] = champion_version) -> tuple[bool, str]:
    """Should this automatic run train? Returns (needed, reason)."""
    year, week = swiss_week(now)
    try:
        version = champion()
        done = promoted_this_week(version, now)
    except Exception as problem:
        # On purpose ANY problem: fail-open, the training runs and shows the problem.
        return True, f"the registry could not be read ({type(problem).__name__}: {problem}), so the retrain runs"
    if version is None:
        return True, "the registry has no champion yet: the retrain runs"
    if not done:
        return True, f"the champion v{version.version} was not promoted in week {week} of {year} (Swiss time): the retrain runs"
    moment = promoted_at(version).astimezone(ZoneInfo(features.TIMEZONE))
    return False, (
        f"the champion v{version.version} was promoted on {moment:%d.%m.%Y %H:%M} Swiss time "
        f"(gate: {(version.tags or {}).get('gate')}). An automatic retrain runs once per week, so this run stops here. "
        f"To train anyway, start Retrain by hand (source: manual)"
    )


def write_output(needed: bool) -> None:
    """The output of the job "week": into $GITHUB_OUTPUT on GitHub, on the screen otherwise."""
    line = f"needed={'true' if needed else 'false'}"
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as file:
            file.write(line + "\n")
    else:
        print(line)


def main() -> None:
    # champion_version named here, at the call: a default argument is fixed when the file is read.
    needed, reason = decide(dt.datetime.now(dt.UTC), champion_version)
    # A notice, not a warning: a second automatic start in one week is the normal case
    # (GitHub's schedule is the fallback of the scheduler in Google Cloud).
    print(f"::notice title={'Retrain needed' if needed else 'Already retrained this week'}::{reason}")
    write_output(needed)


if __name__ == "__main__":
    main()
