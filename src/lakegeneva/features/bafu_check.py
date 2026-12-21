"""Is BAFU ready for tonight? A light check before an evening try rebuilds everything (MS3 editorial point A1).

The scheduler starts the feature pipeline every 30 minutes in the evening (A1: the
forecast should be out before midnight). The job "ready" first asks whether the stored
table is already on time for the service evening S. If it is not, this script decides
whether THIS try should rebuild the data:

  - the last try of the evening (from 23:40 Swiss time on) and the morning catch-up
    run ("last chance") always rebuild: the evening's downloads are saved, and the
    readings BAFU has by then count;
  - so does every run with no later try planned for the evening: GitHub's own
    schedule (often hours late) and a run by hand. Only the scheduler's evening runs
    (--next-try-planned) come every 30 minutes, so only they may wait;
  - any other try first asks BAFU itself: it gets the earlier downloads from the
    bucket (dvc pull data/raw.dvc), runs the same daily water download as the
    pipeline (ingest_water.download_daily) next to them, and counts with the
    pipeline's own functions (features.load_water + water_features). With at least 90
    readings of S before 18:00 the try rebuilds; with fewer it waits for the next try:
    no rebuild, no data commit, and the forecast job only logs "pending" with this
    count;
  - if the check itself fails (the bucket, BAFU or existenz.ch do not answer, a file
    is broken), the try rebuilds: the normal pipeline has its own fallback and its own
    checks.

    python -m lakegeneva.features.bafu_check --service-day 2026-12-21 --next-try-planned  # a scheduler try
    python -m lakegeneva.features.bafu_check --service-day 2026-12-21 --last-chance       # the catch-up run

It writes "needed=true|false" and "bafu_readings=<count>" to $GITHUB_OUTPUT (the outputs
of the job "ready"), or prints them when it runs outside GitHub.
"""
# Why a check before the pipeline: every pipeline run saves its downloads as new files,
# so data/raw.dvc changes and every run makes a data commit. On an evening when BAFU is
# late (17.12.2026: 86 readings at 23:40), eight tries would make eight commits of the
# same unfinished day (reviews of 20.12.2026). Now the scheduler's tries of a late
# evening make two: the last evening try and the morning catch-up. GitHub's own runs
# (the fallback) can add one each if they come while the evening is still late.
#
# Why only with a later try planned: a run that waits must be followed by one that
# does not. GitHub's own evening run has no next try that evening (only the morning
# catch-up), and it often starts at 23:10. If it waited, that evening's downloads and
# the audit copy of the newest weather forecast would never be saved (review of
# 21.12.2026). So without the scheduler everything runs as before this check existed.
#
# Why the same download and the same count as the pipeline: a count of its own could
# differ by a few readings (for example counting from midnight UTC instead of midnight
# Swiss time gives 80 instead of 86 for 17.12.2026), and then the check would wait while
# the pipeline would have published, or the other way round (review of 20.12.2026).

import argparse  # reads the options --service-day, --last-chance, --next-try-planned and --raw
import datetime as dt  # the clock and the dates
import os  # GITHUB_OUTPUT: the file GitHub reads the job outputs from
import subprocess  # runs `dvc pull` for the earlier downloads
from collections.abc import Callable  # type hint: the function that counts
from pathlib import Path  # the folder of the raw downloads
from zoneinfo import ZoneInfo  # the Swiss clock of the last try

from lakegeneva.common import features  # load_water, water_features, the 90-readings rule
from lakegeneva.features import check_fresh, ingest_water  # the readings of a day; the daily download

# From this Swiss time on, a try of the evening S is the last one before midnight: it
# always rebuilds, so the evening's downloads are saved even if BAFU is still late. The
# scheduler's last evening try is at 23:47; the try before it at 23:17.
LAST_TRY = dt.time(23, 40)

# The longest wait for the earlier downloads (35 MB, normally about 20 s on GitHub).
# Longer means the bucket has a problem: then the try rebuilds, and the pipeline shows
# the problem. The workflow stops the whole check after 4 minutes anyway.
PULL_TIMEOUT_S = 150


def last_try_from(service: dt.date) -> dt.datetime:
    """When the last try of the evening S begins: 23:40 Swiss time on S."""
    return dt.datetime.combine(service, LAST_TRY, tzinfo=ZoneInfo(features.TIMEZONE))


def may_wait(service: dt.date, now: dt.datetime, last_chance: bool, next_try_planned: bool) -> bool:
    """May this try wait for BAFU instead of rebuilding? Only with a later try planned, not in the catch-up run, not from 23:40 on."""
    # A run after midnight is after 23:40 of S too, so it rebuilds as well.
    return next_try_planned and not last_chance and now < last_try_from(service)


def pull_earlier_downloads(raw_dir: Path | str) -> None:
    """Get the earlier downloads from the bucket (dvc pull data/raw.dvc), so the count has the same files as the pipeline."""
    # check=True: a failed pull raises CalledProcessError, a slow one TimeoutExpired, a
    # missing dvc FileNotFoundError. decide() turns each of them into a rebuild: with
    # only the new download the count could be lower than the pipeline's (an earlier
    # file can have a reading that BAFU's answer now lacks), and the try would wait
    # for nothing (review of 21.12.2026).
    subprocess.run(["dvc", "pull", f"{Path(raw_dir)}.dvc"], check=True, timeout=PULL_TIMEOUT_S)


def live_count(service: dt.date, raw_dir: Path | str = "data/raw", pull: bool = True) -> int:
    """How many readings of S before 18:00 there are now: a new daily download next to the earlier ones, counted like the pipeline."""
    # Only here, not as a step of its own in the workflow: so it runs only when a try
    # may wait (the last try and the catch-up run do not count), and it is inside the
    # 4-minute limit of the check. pull=False: for the tests, which bring their own files.
    if pull:
        pull_earlier_downloads(raw_dir)
    # The download is saved as a new file in raw_dir. In the job "ready" this folder is
    # thrown away with the machine: nothing is committed, nothing is pushed.
    ingest_water.download_daily(out=raw_dir)
    table = features.water_features(features.load_water(raw_dir))
    return check_fresh.readings_before_cutoff(table, service)


def decide(
    service: dt.date,
    now: dt.datetime,
    last_chance: bool,
    next_try_planned: bool,
    count: Callable[[dt.date], int] = live_count,
) -> tuple[bool, int | None, str]:
    """Should this try rebuild the data? Returns (needed, readings at BAFU or None, reason)."""
    if not may_wait(service, now, last_chance, next_try_planned):
        if last_chance:
            why = "the catch-up run"
        elif not next_try_planned:
            why = "no later try is planned for this evening (not a run of the scheduler)"
        else:
            why = f"the last try of the evening (from {LAST_TRY:%H:%M} Swiss time)"
        return True, None, f"{why}: the pipeline runs, whatever BAFU has"
    try:
        readings = count(service)
    except (Exception, SystemExit) as problem:
        # SystemExit too: the download stops with it when both sources send nothing.
        # The check must never be the reason a forecast is missing (review of 20.12.2026).
        return True, None, f"the BAFU check failed ({type(problem).__name__}: {problem}), so the normal pipeline runs"
    if readings >= features.MIN_READINGS_D0:
        return True, readings, f"BAFU has {readings} readings of {service:%d.%m.%Y} before 18:00: the pipeline runs"
    return False, readings, (
        f"BAFU has only {readings} of the {features.MIN_READINGS_D0} readings of {service:%d.%m.%Y} before 18:00 "
        f"that the forecast needs: this try waits, the next one asks again"
    )


def write_outputs(needed: bool, readings: int | None) -> None:
    """The outputs of the job "ready": into $GITHUB_OUTPUT on GitHub, on the screen otherwise."""
    lines = [f"needed={'true' if needed else 'false'}", f"bafu_readings={'' if readings is None else readings}"]
    target = os.environ.get("GITHUB_OUTPUT")
    if target:
        with open(target, "a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
    else:
        print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # type=dt.date.fromisoformat turns "2026-12-21" into a date object.
    parser.add_argument("--service-day", type=dt.date.fromisoformat, required=True, help="the service evening S, YYYY-MM-DD")
    parser.add_argument("--last-chance", action="store_true", help="the catch-up run: always rebuild")
    parser.add_argument("--next-try-planned", action="store_true", help="a scheduler try: another one follows in 30 minutes")
    parser.add_argument("--raw", default="data/raw", help="the folder of the raw downloads")
    args = parser.parse_args()
    needed, readings, reason = decide(
        args.service_day,
        dt.datetime.now(dt.UTC),
        args.last_chance,
        args.next_try_planned,
        lambda day: live_count(day, args.raw),
    )
    if needed:
        print(f"::notice title=Pipeline needed::{reason}")
    else:
        # A notice, not a warning: waiting for BAFU is the normal case of an early try.
        print(f"::notice title=Waiting for BAFU::{reason}")
    write_outputs(needed, readings)


if __name__ == "__main__":
    main()
