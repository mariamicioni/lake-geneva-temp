"""The answer of Open-Meteo, with a check of its units and its form (MS3 editorial point A3).

Every answer names the unit of its values ("hourly_units"). The three weather downloads
take the hours from the answer with checked_hours(), which compares these units with the
ones that the features and the model are made for. If a unit is different, the download
stops at once. If the answer does not have exactly the hours that were asked for, or a
value is no number, the download tries again. In both cases nothing of it is saved.
"""
# Based on the Open-Meteo documentation, "JSON Return Object" (hourly_units and
# utc_offset_seconds), and on real answers of all three APIs, read on 22.12.2026.
#
# Why this check next to the limits in features.py: the limits find a temperature in
# Kelvin (about 280), but not a wind in m/s instead of km/h. 18 km/h would arrive as 5,
# and that looks like a calm day. The number alone cannot show the mistake, the unit can.
# (Review A of MS3 put both into a table, and the check of the evening still passed.)

import datetime as dt  # the hours that were asked for
import math  # math.isfinite: a real number, not infinite
import os  # os.environ: is the replay mode on?

from lakegeneva.common import web  # the name of the replay mode

# The unit that Open-Meteo names for the times: texts like "2026-12-22T00:00".
TIME_UNIT = "iso8601"
# The units that Open-Meteo sends when the request asks for no other ones. The names are
# those of the current forecast; the 48-hour-old forecast adds an ending to them.
UNITS = {
    "temperature_2m": "°C",
    "sunshine_duration": "s",  # seconds of sunshine in the hour
    "wind_speed_10m": "km/h",
    "wind_direction_10m": "°",  # degrees the wind comes from
}


class WrongUnits(Exception):
    """Open-Meteo sent values in another unit than this project uses."""

    # Not an OSError or ValueError on purpose: the downloads try those two again after a
    # minute of waiting. Another unit does not go away by waiting, so the download stops
    # at once (the same idea as MissingAnswer in web.py).


def is_number(value: object) -> bool:
    """A real number? Not true or false: Python counts true as 1, so a temperature of true became 1 °C.

    Not NaN ("not a number") or infinite either: json.load() accepts both.
    """
    return type(value) is int or (type(value) is float and math.isfinite(value))


def checked_hours(answer: dict, first: dt.datetime, count: int, suffix: str = "") -> dict:
    """The "hourly" part of an answer, after checking its form, its units, its hours and its values.

    first, count: the hours that were asked for: `count` hours, beginning at `first` (UTC).
    suffix: the ending of the names in this answer ("_previous_day2" for the 48-hour-old
    forecast, nothing for the others).
    """
    # The five lists of an answer (the times and the four variables) and their units.
    expected = {"time": TIME_UNIT} | {variable + suffix: unit for variable, unit in UNITS.items()}
    # 1. The form: five lists with the same number of values. Before, a missing or shorter
    # list stopped a script in the middle of its file, and with a shorter list of times it
    # lost hours without any error (reviews of 22.12.2026). This can be a short problem of
    # the API. ValueError: the downloads try again.
    parts = answer if isinstance(answer, dict) else {}
    hourly, units = parts.get("hourly"), parts.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ValueError("incomplete answer: no hours or no units")
    lengths = {name: len(hourly[name]) if isinstance(hourly.get(name), list) else "no list" for name in expected}
    if "no list" in lengths.values() or len(set(lengths.values())) > 1:
        raise ValueError(f"incomplete answer, values per list: {lengths}")
    # 2. The units.
    wrong = []
    for name, unit in expected.items():
        # Without any value there is no unit to check. The downloads have their own rule
        # for empty answers.
        has_values = any(value is not None for value in hourly[name])
        if has_values and units.get(name) != unit:
            wrong.append(f"{name} in {units.get(name)!r} instead of {unit!r}")
    # The times must be UTC. In Swiss time the same texts would mean other hours, and no
    # other check could see it (the files before 27.10.2026 had that, see load_weather()).
    offset = parts.get("utc_offset_seconds")
    if not is_number(offset) or offset != 0:
        wrong.append(f"times {offset!r} seconds away from UTC")
    if wrong:
        raise WrongUnits(f"Open-Meteo sent other units than before, so nothing was saved: {'; '.join(wrong)}")
    # 3. The hours: exactly the ones that were asked for, in order. This one rule finds an
    # hour that is missing (also the first or the last one), there twice, empty or no time
    # at all, and a row too many. Before, such an answer was saved, and the hour was lost
    # without any error (reviews of 22.12.2026).
    times = hourly["time"]
    if os.environ.get(web.REPLAY) and times:
        # A saved answer (replay mode, web.py) is from another day than the request. So its
        # own first day counts, but the clock time and the number of hours must be right.
        first = dt.datetime.combine(dt.date.fromisoformat(str(times[0])[:10]), first.time())
    asked = [f"{first + dt.timedelta(hours=i):%Y-%m-%dT%H:%M}" for i in range(count)]
    if times != asked:
        # The message names the first difference. An empty list [] means: no such hour.
        place = next(i for i in range(count + 1) if times[i : i + 1] != asked[i : i + 1])
        raise ValueError(
            f"wrong answer: asked for {count} hours, got {len(times)}; "
            f"hour {place + 1} is {times[place : place + 1]} instead of {asked[place : place + 1]}"
        )
    # 4. The values: every one is a number or empty (None).
    for name in (variable + suffix for variable in UNITS):
        if not all(value is None or is_number(value) for value in hourly[name]):
            raise ValueError(f"wrong answer: a value of {name} is not a number")
    return hourly
