"""Training experiments: is the model worth it, how much data, how often to retrain?

Three questions from the SW09 lecture ("Your pipeline") and two from the MS2 summary
and its review, answered on the test days from 21.01.2025, always with the walk-forward
test of train.py:

1. Ladder: from the cheapest forecast to the full model, with error and training time.
2. Data: train only on the last 4, 6 or 12 months instead of all earlier rows.
3. Retrain: a new model every day, every week, every month or only once, on the test
   days and on the validation year.
4. Forecast: the 48-hour-old forecast (the features now) against the forecast of the
   06:00 UTC model run of the same day (a promise of the MS2 summary).
5. Weather point: Geneva against a point on the open lake (only with --lake-point,
   it downloads the lake's forecast; MS2 review point B2).
6. Season: the error of each month, and the winter months December to February, on
   the validation year and on the test days (review of 30.11.2026).
7. Winter: what is served from December to February: the full model, the full model
   with a season input, the water-only model, or persistence (MS3 editorial point A2).
8. History: the water-only model trained on all days since 2016, not only on the days
   that also have a weather forecast (a plan of docs/ms3_summary.pdf).

Every difference that the README names comes with its 95 % interval, from the same
bootstrap as the baselines, so every number of the README can be repeated.

Questions 1-4 look back at the test days. They informed three choices (retrain weekly,
train on all earlier rows, keep the 48-hour-old forecast), so they are no clean test of
those choices; the README part "Which choices used the test days" says which ones also
have validation-only evidence (question 3 prints it for the weekly retrain). Question 5
decides on the validation year. Question 6 only reports: it changes no setting.
Question 7 decides on the validation year, with a rule that was written down and
committed before question 7 was first run on the real table; the test days are only
reported. Question 8 uses only the validation year; no test day is scored.

    python src/lakegeneva/training/experiments.py
"""
# Based on the MLOps HS26 SW09 lecture (Efficiency Techniques), "Your pipeline"
# questions 1, 4 and 5, Dr. M. Bravin [14] in README.md. The lecture's own scripts
# are not used: they test a LightGBM model on hourly Lucerne temperatures.
# Why the same alpha in every experiment: it is chosen once on the validation year
# (as in train.py), so each experiment changes only one thing. With fewer training
# rows the same alpha is a slightly stronger penalty; that is part of the answer.

import argparse  # reads the command-line option --features
import datetime as dt  # type hint: the first and last day of the lake download
import time  # perf_counter() measures how long training takes
from collections.abc import Iterable  # type hint: anything a for loop can go through (a list, an index of dates)

import numpy as np  # median of the measured times; np.ones for the "all test days" window
import pandas as pd  # the daily feature table

from lakegeneva.common import baselines, feature_store, features, location  # the baselines and column names; the read path; the lake point
from lakegeneva.common.settings import MAX_MAE_INCREASE, OCT_JAN_MONTHS  # G2 of the gate, also the winter rule; the window Oct-Jan
from lakegeneva.features import ingest_weather_runs  # the 48-hour-old forecast, here at the lake point (question 5)
from lakegeneva.training import train  # the model and the walk-forward test

# The training windows of question 2, in days (None: all earlier rows). Not shorter
# than 4 months: a model needs at least settings.MIN_TRAIN_ROWS = 90 rows.
WINDOWS = {"last 4 months": 120, "last 6 months": 182, "last 12 months": 365, "all earlier rows": None}
# How often a new model is trained in question 3, in days. 100,000 days = never again
# after the first test day.
RETRAIN = {"every day": 1, "every week": 7, "every month": 30, "only once": 100_000}
# How many times one fit is timed; the median ignores a single slow run.
TIMING_REPEATS = 5
# The winter months of questions 6 and 7, by the day that is forecast (tomorrow).
# December to February, as the MS3 editors wrote it (point A2). Not chosen from the
# data: November also looks weak on the test days, but months picked from test days
# would be a decision from the test days.
WINTER_MONTHS = [12, 1, 2]

# --- Question 7: what is served in winter (MS3 editorial point A2) ---------------
# The rule below was written on 19.12.2026, checked by two AI reviews (Codex, Gemini)
# and committed BEFORE question 7 was first run on the real table, so its numbers
# could not shape it. Known before: question 6 (01.12.2026) had already printed the
# winter numbers of options 0, B and C on the validation year (full model - persistence
# +0.040 degC, water-only - persistence -0.013 degC). Option A had never been computed.
#
# The four options. Every option is trained on all rows known at 18:00 (not only on
# winter rows: the first winter day of the validation year has too few winter rows
# before it), and every alpha is chosen by train.choose_alpha on the validation year.
OPTION_FULL = "0 full model all year"  # today's model, the reference
OPTION_PERSISTENCE = "C persistence in winter"  # no change in Dec-Feb, the full model otherwise
OPTION_SEASON = "A full model + season"  # one model all year with two season inputs
OPTION_WATER = "B water-only in winter"  # the water-only model in Dec-Feb, the full model otherwise
# The order of simplicity: if two options are exactly equal at the end of the rule,
# the earlier one wins (nothing new < one rule < two new inputs < a second model).
OPTIONS = (OPTION_FULL, OPTION_PERSISTENCE, OPTION_SEASON, OPTION_WATER)
# Option A's two season inputs: the sine and cosine of the day of the year of the day
# that is forecast (tomorrow, D+1), with a year of 365.25 days. Two numbers instead of
# the day number itself, so that 31 December and 1 January are neighbours. In a linear
# model they can only shift the predicted change up or down with the season; they
# cannot make the weather count less in winter (both reviews said so). Option B is the
# strong form of that: no weather at all in winter.
SEASON_COLUMNS = ["season_sin", "season_cos"]
YEAR_DAYS = 365.25
SEASON_FEATURES = train.FEATURES_FULL + SEASON_COLUMNS
# The tolerance of the rule, in degC: the same 0.005 as in gate check G2, about 1 % of the
# persistence MAE on the validation year. When the rule was committed, the number stood here
# a second time, because gate.py imports this file and Python allows no import in a circle.
# Now both read it from settings.py (MS3 editorial point E2).
WINTER_TOLERANCE = MAX_MAE_INCREASE
# The rule (decide_winter below), on the scored days of the validation year:
# 1. An option is eligible if its winter MAE is not higher than persistence's winter
#    MAE AND its MAE over all scored validation days is at most WINTER_TOLERANCE higher
#    than option 0's. Every option is checked the same way, also C and 0.
# 2. Of the eligible options, all whose winter MAE is within WINTER_TOLERANCE of the
#    lowest eligible winter MAE are kept; of these, the one with the lowest MAE over
#    all scored validation days wins.
# 3. If no option is eligible, the rule stops with an error. With option 0 in the list
#    this cannot happen with real forecasts: if 0 is not worse than persistence in
#    winter, 0 is eligible; if it is worse, C (persistence in winter) improves the year
#    and is eligible. So an empty list means the numbers are inconsistent, and a person
#    must look (a review on 19.12.2026; the first version quietly served C instead).
# An eligible option 0 is not kept automatically: another option still wins if rule 2
# picks it.
# The 95 % intervals are printed next to the MAEs, but they decide nothing (51 winter
# days are too few for an interval rule). The test days are only reported.


def forecast_month_in(days: pd.DatetimeIndex, months: Iterable[int]) -> np.ndarray:
    """Yes/no for each issue day: is the day that is forecast (the next day) in one of `months`?"""
    # By the day that is forecast, as the Oct-Jan window of train.py: the forecast made
    # on 31 January is for 1 February.
    return np.asarray((days + pd.Timedelta(days=1)).month.isin(months))


def scores(rows: pd.DataFrame, forecast: pd.Series, days: Iterable[pd.Timestamp]) -> dict:
    """MAE on all test days, on the big-change days and in October to January (°C).

    Every day in `days` needs a forecast.
    """
    # The same rule as train.evaluate(): a missing forecast (NaN, or a day that is not
    # there) must stop the experiment instead of quietly dropping out of the mean. This
    # script makes the tables of the README (found in a review on 20.11.2026).
    train.check_every_day_forecast(forecast, days)
    big = baselines.big_change_days(rows.loc[forecast.index])
    # October to January too: the README table shows it for every rung since the
    # review of 30.11.2026 (before, only MLflow had the model's number).
    oct_jan = forecast_month_in(forecast.index, OCT_JAN_MONTHS)
    return {
        "test MAE": train.mae(rows, forecast),
        "change > 0.8 MAE": train.mae(rows, forecast[big.to_numpy()]),
        "Oct-Jan MAE": train.mae(rows, forecast[oct_jan]),
    }


def windows_of(part: pd.DataFrame) -> dict:
    """The windows of the README as yes/no lists over the days of `part`."""
    return {
        "all test days": np.ones(len(part), dtype=bool),
        "change > 0.8": baselines.big_change_days(part).to_numpy(),
        # October to January by the day that is forecast (tomorrow), as in train.py.
        "Oct-Jan": forecast_month_in(part.index, OCT_JAN_MONTHS),
    }


def difference(error_a: pd.Series, error_b: pd.Series, in_window: np.ndarray) -> dict:
    """MAE(a) - MAE(b) on the days in `in_window`: the gain of a in % and the 95 % interval."""
    # Below 0 means that a is better. The interval says how sure that is: if it holds
    # 0, the days cannot tell which one is better.
    row = {"days": int(in_window.sum())}
    if row["days"] > 0:
        mae_a, mae_b = error_a[in_window].mean(), error_b[in_window].mean()
        row |= {"diff": mae_a - mae_b, "gain_%": 100 * (1 - mae_a / mae_b)}
    # The same rule as in train.evaluate(): with fewer than 35 days an interval would
    # look far too sure, so there is none.
    if row["days"] >= baselines.MIN_DAYS_BOOTSTRAP:
        _, row["ci_low"], row["ci_high"] = baselines.bootstrap_mae_difference(
            error_a[in_window], error_b[in_window]
        )
    return row


def window_differences(error_a: pd.Series, error_b: pd.Series, part: pd.DataFrame) -> dict:
    """difference() in each window of the README; the big-change window also counts its events."""
    result = {}
    for window, in_window in windows_of(part).items():
        row = difference(error_a, error_b, in_window)
        if window == "change > 0.8":
            # Next to the day count: how many separate events these days are, as runs
            # of consecutive days (MS2 review point B3; train.py logs the same number).
            row = {"days": row.pop("days"), "events": baselines.count_events(part.index[in_window])} | row
        result[window] = row
    return result


def fit_seconds(rows: pd.DataFrame, columns: list[str], alpha: float) -> float:
    """Median time of one training fit on all rows (seconds)."""
    times = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        train.train_final(rows, columns, alpha)
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def average_change(rows: pd.DataFrame, days: Iterable[pd.Timestamp]) -> pd.Series:
    """Persistence plus the average change so far: no feature and no model."""
    # Why this rung: the last reading before 18:00 is an afternoon value, and on
    # average it is warmer than the mean of the next day (by 0.31 degC on 14.11.2026,
    # by 0.44 degC from April to September). Adding the average change of the rows
    # known at 18:00 corrects this with one number. So the Ridge rungs must beat THIS
    # rung to show that the features help; beating plain persistence is not enough.
    forecasts = {
        day: rows.at[day, "water_last"] + train.change(train.known_at_18(rows, day)).mean() for day in days
    }
    return pd.Series(forecasts, name="forecast", dtype=float).rename_axis("date")


def ladder(rows: pd.DataFrame, test_days: pd.DatetimeIndex, alphas: dict) -> pd.DataFrame:
    """Question 1: each rung, from free to the full model, on the same test days."""
    part = rows.loc[test_days]
    result = {
        # The first three rungs cost nothing: no training at all.
        "1 persistence": scores(rows, baselines.persistence(part), test_days) | {"one fit (ms)": 0.0},
        # Rung 2 is the target baseline: the trend factor frozen on the validation days.
        "2 trend-adjusted persistence": scores(rows, baselines.target_baseline(part), test_days) | {"one fit (ms)": 0.0},
        "3 persistence + average change": scores(rows, average_change(rows, test_days), test_days) | {"one fit (ms)": 0.0},
    }
    for rung, name in (("4 Ridge, water only", "water_only"), ("5 Ridge, all features", "full")):
        columns = train.FEATURE_SETS[name]
        start = time.perf_counter()
        forecast = train.walk_forward(rows, columns, alphas[name], test_days)
        seconds = time.perf_counter() - start
        result[rung] = scores(rows, forecast, test_days) | {
            "one fit (ms)": 1000 * fit_seconds(rows, columns, alphas[name]),
            # One model per test day: the whole walk-forward test.
            "walk-forward (s)": seconds,
        }
    return pd.DataFrame(result).T


def intervals(rows: pd.DataFrame, test_days: pd.DatetimeIndex, alphas: dict) -> pd.DataFrame:
    """Question 1, continued: the differences between rungs, with their 95 % intervals."""
    # Why: the README says e.g. "against row 3 the model gains 6 %" and gives an
    # interval. Before, these intervals were computed by hand; now this function
    # prints them (found in a review on 15.11.2026). The forecasts are the same as in
    # ladder(); they are made again here (a few seconds), so ladder() stays simple.
    part = rows.loc[test_days]
    forecasts = {
        "1 persistence": baselines.persistence(part),
        "2 target baseline": baselines.target_baseline(part),
        "3 average change": average_change(rows, test_days),
        "4 water only": train.walk_forward(rows, train.FEATURE_SETS["water_only"], alphas["water_only"], test_days),
        "5 all features": train.walk_forward(rows, train.FEATURES_FULL, alphas["full"], test_days),
    }
    # Every rung needs a real forecast on every test day, as in scores() (a NaN would
    # quietly drop out of the means and the intervals).
    for forecast in forecasts.values():
        train.check_every_day_forecast(forecast, test_days)
    # The error of each rung on each test day (°C, without sign). reindex: the same
    # days in the same order for every rung, so the yes/no lists of the windows fit.
    errors = {name: (f.reindex(part.index) - part[features.LABEL]).abs() for name, f in forecasts.items()}
    # The comparisons of the README: how far is the model from the target baseline of
    # the success criterion (row 2) and from plain persistence, is row 3 better than
    # persistence (it would pass the gate without any feature), do the features beat
    # row 3, and does the weather help on top of the water features?
    pairs = [
        ("5 all features", "2 target baseline"),
        ("5 all features", "1 persistence"),
        ("3 average change", "1 persistence"),
        ("5 all features", "3 average change"),
        ("5 all features", "4 water only"),
    ]
    result = {}
    for a, b in pairs:
        for window, row in window_differences(errors[a], errors[b], part).items():
            result[(f"{a} - {b}", window)] = row
    return pd.DataFrame(result).T


def learning_curve(rows: pd.DataFrame, test_days: pd.DatetimeIndex, alpha: float) -> pd.DataFrame:
    """Question 2: the full model trained on less data, on the same test days."""
    result = {}
    for name, window in WINDOWS.items():
        forecast = train.walk_forward(rows, train.FEATURES_FULL, alpha, test_days, window_days=window)
        result[name] = scores(rows, forecast, test_days) | {"days with a forecast": len(forecast)}
    return pd.DataFrame(result).T


def retrain_replay(rows: pd.DataFrame, test_days: pd.DatetimeIndex, alpha: float) -> pd.DataFrame:
    """Question 3: the full model retrained less often, on the same test days and on the validation year."""
    # The validation year too, because the choice "every week" rests on it: the test
    # days only look back (README, "Which choices used the test days"). Before, the
    # validation numbers of the README came from a script outside the repository
    # (review of 30.11.2026). Each setting is compared with a new model every day on the
    # same validation forecasts, with the 95 % interval.
    validation = baselines.validation_days(rows).index
    result, validation_errors = {}, {}
    for name, every in RETRAIN.items():
        forecast = train.walk_forward(rows, train.FEATURES_FULL, alpha, test_days, retrain_every=every)
        on_validation = train.walk_forward(rows, train.FEATURES_FULL, alpha, validation, retrain_every=every)
        validation_errors[name] = (on_validation - rows.loc[on_validation.index, features.LABEL]).abs()
        big = baselines.big_change_days(rows.loc[on_validation.index]).to_numpy()
        result[name] = scores(rows, forecast, test_days) | {
            # The first validation days have no forecast (fewer than 90 earlier rows).
            "validation forecasts": len(on_validation),
            "validation MAE": validation_errors[name].mean(),
            "validation change > 0.8 MAE": validation_errors[name][big].mean(),
        }
    # Every setting starts with its first model on the same day, so all have the same
    # validation forecasts; the check stops the script if that ever changes.
    daily = validation_errors["every day"]
    for name, errors in validation_errors.items():
        train.check_every_day_forecast(errors, daily.index)
        row = difference(errors.reindex(daily.index), daily, np.ones(len(daily), dtype=bool))
        result[name] |= {
            "validation - every day": row.get("diff", np.nan),
            "ci_low": row.get("ci_low", np.nan),
            "ci_high": row.get("ci_high", np.nan),
        }
    return pd.DataFrame(result).T


def enough_single_runs(rows: pd.DataFrame, single: pd.DataFrame) -> tuple[bool, str]:
    """Are there enough 06:00 UTC runs for question 4? Yes or no, and how many days there are."""
    # The comparison chooses alpha on the validation year and compares on the test days, so
    # it needs days with both forecasts in both periods. After the daily download alone
    # there are only the last 7 days. Before, question 4 then stopped the script with
    # "alpha cannot be chosen", and the questions after it never ran (found in the deep
    # reviews of 22.12.2026, with the commands of the README in their order).
    part = rows[single.reindex(rows.index)[features.WEATHER_FEATURES].notna().all(axis=1)]
    # scored_days: only the days with enough earlier rows to train a model get a forecast.
    validation = len(train.scored_days(part, baselines.validation_days(part).index))
    test = len(baselines.test_days(part))
    return validation > 0 and test > 0, f"{validation} days of the validation year and {test} test days"


def forecast_comparison(rows: pd.DataFrame, single: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 4: the same model with the weather features from the 06:00 UTC run instead.

    Returns the error of each variant, and the difference between them with its interval.
    """
    # The same water features and labels; only the five weather columns are replaced.
    with_single = rows.copy()
    with_single[features.WEATHER_FEATURES] = single.reindex(rows.index)[features.WEATHER_FEATURES]
    # A fair comparison: only the days on which both forecasts exist (the 06:00 UTC
    # runs start on 10.08.2024), for training and for testing.
    both = with_single[features.WEATHER_FEATURES].notna().all(axis=1)
    variants = {
        "48-hour-old forecast (the features now)": rows[both],
        "06:00 UTC run of the same day": with_single[both],
    }
    result, errors = {}, {}
    for name, part in variants.items():
        test_days = baselines.test_days(part)
        # Each variant chooses its own setting on its validation days, as in train.py.
        alpha = train.choose_alpha(part, train.FEATURES_FULL)[0]
        forecast = train.walk_forward(part, train.FEATURES_FULL, alpha, test_days)
        result[name] = scores(part, forecast, test_days) | {"alpha": alpha, "test days": len(forecast)}
        errors[name] = (forecast - part.loc[forecast.index, features.LABEL]).abs()
    # Is the fresher forecast clearly better? 0.438 against 0.440 degC alone does not
    # say it; the interval of the difference does (found in a review on 15.11.2026).
    # Both variants have the same rows, so they forecast the same days.
    old, fresh = variants  # the two names, in the order of the dict above
    part = rows.loc[errors[old].index]
    differences = window_differences(errors[fresh], errors[old], part)
    return pd.DataFrame(result).T, pd.DataFrame(differences).T


def lake_weather(start: dt.date, end: dt.date) -> pd.DataFrame:
    """The five weather features from the 48-hour-old forecast at the lake point (downloads it)."""
    # The same request as the daily job (ingest_weather_runs.fetch), only at another
    # point, and with the grid cell over the water (location.py); nothing is saved.
    # Public API, no key; about 15 seconds since 2024.
    hourly = ingest_weather_runs.fetch(
        start,
        end,
        location.LAKE_LATITUDE,
        location.LAKE_LONGITUDE,
        cell_selection=location.LAKE_CELL_SELECTION,
    )
    hours = pd.DataFrame(hourly)
    hours["time_utc"] = pd.to_datetime(hours.pop("time"), utc=True)
    hours["time_local"] = hours["time_utc"].dt.tz_convert(features.TIMEZONE)
    # The shared definition of the weather features, on the lake's hours.
    return features.weather_features(hours)


def lake_point_comparison(rows: pd.DataFrame, lake: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 5 (MS2 review point B2): is the Geneva point enough, or does a point on the lake help?

    lake: the weather features at the lake point (lake_weather). The validation MAE
    decides; the test days are only reported. Returns the error of each version, and
    the difference of each lake version to Geneva with its interval, on the validation
    year and in each window of the test days.
    """
    lake = lake.reindex(rows.index)
    # Version 2: all five weather features from the lake point instead of Geneva.
    instead = rows.copy()
    instead[features.WEATHER_FEATURES] = lake[features.WEATHER_FEATURES]
    # Version 3: Geneva, plus the lake's south-west wind of today and tomorrow, the two
    # features of the upwelling (review point A3).
    extra = ["wind_sw_lake_d0", "wind_sw_lake_d1"]
    added = rows.copy()
    added[extra] = lake[["wind_sw_fc_d0", "wind_sw_fc_d1"]].to_numpy()
    # A fair comparison: only the days on which both points have all features.
    both = lake[features.WEATHER_FEATURES].notna().all(axis=1)
    variants = {
        "Geneva (the features now)": (rows[both], train.FEATURES_FULL),
        "lake point instead of Geneva": (instead[both], train.FEATURES_FULL),
        "Geneva + the lake's south-west wind": (added[both], train.FEATURES_FULL + extra),
    }
    result, errors, validation_errors = {}, {}, {}
    for name, (part, columns) in variants.items():
        test_days = baselines.test_days(part)
        # Each version chooses its own setting on its validation days, as in train.py,
        # and its validation MAE at that setting is the number that decides.
        alpha, validation = train.choose_alpha(part, columns)
        # The validation forecasts once more at the chosen setting (the same days as in
        # choose_alpha), so the deciding difference gets its interval, and the big-change
        # days of the validation year can be shown too (review of 26.11.2026).
        on_validation = train.walk_forward(part, columns, alpha, baselines.validation_days(part).index)
        validation_errors[name] = (on_validation - part.loc[on_validation.index, features.LABEL]).abs()
        big_on_validation = baselines.big_change_days(part.loc[on_validation.index]).to_numpy()
        forecast = train.walk_forward(part, columns, alpha, test_days)
        result[name] = {
            "validation MAE (decides)": validation[alpha],
            "validation change > 0.8 MAE": validation_errors[name][big_on_validation].mean(),
        } | scores(part, forecast, test_days) | {"alpha": alpha, "test days": len(forecast)}
        errors[name] = (forecast - part.loc[forecast.index, features.LABEL]).abs()
    # Each lake version against Geneva on the same days, with the interval: a small
    # difference alone does not say that one point is better (as in question 4). First
    # the validation year: all its days decide, its big-change days and October to
    # January are shown next to them. Then the test days, which are only reported.
    geneva = next(iter(variants))
    periods = {
        "validation year": (validation_errors, rows.loc[validation_errors[geneva].index]),
        "test days": (errors, rows.loc[errors[geneva].index]),
    }
    differences = {}
    for name in list(variants)[1:]:
        for period, (period_errors, part) in periods.items():
            for window, row in window_differences(period_errors[name], period_errors[geneva], part).items():
                # windows_of() calls the first window "all test days"; here it is all
                # days of the period.
                label = "all days" if window == "all test days" else window
                if period == "validation year" and label == "all days":
                    label += " (decides)"
                differences[f"{name} - Geneva, {period}, {label}"] = row
    return pd.DataFrame(result).T, pd.DataFrame(differences).T


def season(rows: pd.DataFrame, test_days: pd.DatetimeIndex, alphas: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Question 6: the error of each month, and the winter months December to February.

    On the validation year and on the test days, by the month of the day that is
    forecast. Returns the MAE of persistence and of the two models in each month, and
    the differences between them in the winter months with their 95 % intervals.
    Only a report: no setting is chosen here.
    """
    # Why (review of 30.11.2026, from the public test forecasts of version 6): one
    # average over all days hides the winter. From December to February the lake
    # changes little from one day to the next, and plain persistence is hard to beat
    # there. The validation year is shown next to the test days, so that a plan for
    # MS4 can be decided on the validation year, not on the test days.
    periods = {"validation year": baselines.validation_days(rows).index, "test days": test_days}
    months, winter = [], {}
    for period, days in periods.items():
        full = train.walk_forward(rows, train.FEATURES_FULL, alphas["full"], days)
        water = train.walk_forward(rows, train.FEATURE_SETS["water_only"], alphas["water_only"], days)
        # Every test day needs a forecast. On the validation year the first days have
        # none (fewer than 90 earlier rows); all three are scored on the same days.
        if period == "test days":
            train.check_every_day_forecast(full, days)
        scored = full.index
        train.check_every_day_forecast(water, scored)
        part = rows.loc[scored]
        errors = {
            "persistence": (baselines.persistence(part) - part[features.LABEL]).abs(),
            "water only": (water.reindex(scored) - part[features.LABEL]).abs(),
            "all features": (full - part[features.LABEL]).abs(),
        }
        # One row per month of the day that is forecast: the number of days and the MAE of each.
        month = (scored + pd.Timedelta(days=1)).to_period("M").rename("forecast month")
        table = pd.DataFrame(errors).groupby(month).mean()
        table.insert(0, "days", pd.DataFrame(errors).groupby(month).size())
        table.insert(0, "period", period)
        months.append(table)
        in_winter = forecast_month_in(scored, WINTER_MONTHS)
        for a, b in (("all features", "persistence"), ("water only", "persistence"), ("all features", "water only")):
            winter[f"{a} - {b}, {period}"] = difference(errors[a], errors[b], in_winter)
    return pd.concat(months), pd.DataFrame(winter).T


def with_season(rows: pd.DataFrame) -> pd.DataFrame:
    """A copy of `rows` with option A's two season inputs, from the day that is forecast (D+1)."""
    # The day of the year of tomorrow: the forecast made on 31 December is for 1 January.
    day_of_year = np.asarray((rows.index + pd.Timedelta(days=1)).day_of_year, dtype=float)
    # One turn of the circle per year: 2 pi * day / 365.25.
    angle = 2 * np.pi * day_of_year / YEAR_DAYS
    return rows.assign(season_sin=np.sin(angle), season_cos=np.cos(angle))


def option_forecasts(rows: pd.DataFrame, days: Iterable[pd.Timestamp], alphas: dict) -> pd.DataFrame:
    """Question 7: the forecast of each option on `days`, one column per option, all on the same days.

    alphas: the alpha of the full model ("full"), of the water-only model ("water_only")
    and of the full model with the season inputs ("season"), each chosen on the
    validation year.
    """
    # The same walk-forward test as train.py: for each day a new model, trained on the
    # rows known at 18:00 on that day (up to D-2), on all of them, not only winter rows.
    full = train.walk_forward(rows, train.FEATURES_FULL, alphas["full"], days)
    water = train.walk_forward(rows, train.FEATURE_SETS["water_only"], alphas["water_only"], days)
    season = train.walk_forward(with_season(rows), SEASON_FEATURES, alphas["season"], days)
    # Every option on exactly the same days, or no comparison at all (a review asked for
    # it: an option with fewer days could look better only because of its days).
    if not (water.index.equals(full.index) and season.index.equals(full.index)):
        raise ValueError("the options of question 7 have forecasts on different days")
    in_winter = forecast_month_in(full.index, WINTER_MONTHS)
    persistence = baselines.persistence(rows.loc[full.index])
    # B and C are the full model outside the winter months. where(condition, other)
    # keeps a value where the condition is true and takes `other` where it is false.
    return pd.DataFrame(
        {
            OPTION_FULL: full,
            OPTION_PERSISTENCE: full.where(~in_winter, persistence),
            OPTION_SEASON: season,
            OPTION_WATER: full.where(~in_winter, water),
        }
    )


def decide_winter(validation: pd.DataFrame, persistence_winter: float) -> tuple[str, str, pd.Series]:
    """The rule of question 7 (written above WINTER_TOLERANCE): which option is served in winter.

    validation: one row per option with its "winter MAE" and "all MAE" on the scored
    days of the validation year. persistence_winter: persistence's winter MAE on the
    same days. Returns the chosen option, the reason as text and which options were eligible.
    """
    # In the order of simplicity, so that an exact tie at the end goes to the simpler one.
    scores = validation.reindex(list(OPTIONS))[["winter MAE", "all MAE"]]
    # Fail-closed: a missing MAE (no winter day, a missing forecast, an option that is
    # not in the table) stops the decision instead of quietly leaving an option out.
    if not np.isfinite(scores.to_numpy(dtype=float)).all() or not np.isfinite(persistence_winter):
        raise ValueError("question 7 cannot decide: a validation MAE is missing (no winter day, or a missing forecast)")
    # Rule 1: not worse than persistence in winter, and at most WINTER_TOLERANCE worse
    # than option 0 over all scored validation days.
    reference = scores.loc[OPTION_FULL, "all MAE"]
    eligible = (scores["winter MAE"] <= persistence_winter) & (scores["all MAE"] <= reference + WINTER_TOLERANCE)
    if not eligible.any():
        # Rule 3: impossible with consistent numbers (see the rule above), so stop.
        raise ValueError(
            "question 7 cannot decide: no option met rule 1, which is impossible with consistent "
            "forecasts (option 0 or C is always eligible); check the numbers"
        )
    # Rule 2: every eligible option close to the lowest eligible winter MAE, measured
    # from that lowest value (not pairwise, so that 0.250, 0.254 and 0.258 keep only the
    # first two); then the lowest MAE over all scored validation days. idxmin() returns
    # the first of equal values, i.e. the simpler option.
    best = scores.loc[eligible, "winter MAE"].min()
    shortlist = scores[eligible & (scores["winter MAE"] <= best + WINTER_TOLERANCE)]
    chosen = shortlist["all MAE"].idxmin()
    reason = (
        f"eligible: {', '.join(scores.index[eligible])}; lowest winter MAE {best:.4f} degC; "
        f"within {WINTER_TOLERANCE} of it: {', '.join(shortlist.index)}; of these the lowest MAE "
        f"over all validation days: {shortlist.loc[chosen, 'all MAE']:.4f} degC"
    )
    return chosen, reason, eligible


def winter_choice(
    rows: pd.DataFrame, test_days: pd.DatetimeIndex, alphas: dict
) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Question 7: the options on the validation year (which decides) and on the test days (only reported).

    Returns the MAEs of each option and of persistence, their differences with 95 %
    intervals, the chosen option and the reason.
    """
    # Option A's alpha: chosen on the validation year like the other two (train.py).
    alphas = alphas | {"season": train.choose_alpha(with_season(rows), SEASON_FEATURES)[0]}
    periods = {"validation year": baselines.validation_days(rows).index, "test days": test_days}
    table, differences = [], {}
    for period, days in periods.items():
        forecasts = option_forecasts(rows, days, alphas)
        # Every option needs a real number on every scored day: on every test day, and
        # on the validation days that got a forecast (the first days of the validation
        # year have none: fewer than 90 earlier rows). Before, only option 0 was checked
        # on the test days: a review on 19.12.2026 set one forecast of option A to NaN,
        # and the comparison still printed a gain over 78 days, from 77 of them,
        # because difference() skips a missing value. Now that stops the run.
        expected = days if period == "test days" else forecasts.index
        for name in OPTIONS:
            train.check_every_day_forecast(forecasts[name], expected)
        part = rows.loc[forecasts.index]
        truth = part[features.LABEL]
        # The error of each option on each day, and of persistence as the yardstick.
        errors = forecasts.sub(truth, axis=0).abs()
        errors["persistence"] = (baselines.persistence(part) - truth).abs()
        in_winter = forecast_month_in(forecasts.index, WINTER_MONTHS)
        every_day = np.ones(len(errors), dtype=bool)
        for name in errors.columns:
            # skipna=False: a missing error makes the MAE missing, so the rule stops.
            table.append(
                {
                    "period": period,
                    "option": name,
                    "winter days": int(in_winter.sum()),
                    "winter MAE": errors[name][in_winter].mean(skipna=False),
                    "all days": len(errors),
                    "all MAE": errors[name].mean(skipna=False),
                }
            )
        # Each option against persistence and against today's model, in winter and on all days.
        for name in OPTIONS:
            for other in ("persistence", OPTION_FULL):
                if name == other:
                    continue
                for window, in_window in (("winter", in_winter), ("all days", every_day)):
                    differences[f"{name} - {other}, {period}, {window}"] = difference(
                        errors[name], errors[other], in_window
                    )
    table = pd.DataFrame(table).set_index(["period", "option"])
    # The decision reads ONLY the validation year.
    validation = table.loc["validation year"]
    chosen, reason, eligible = decide_winter(validation, validation.loc["persistence", "winter MAE"])
    reason += f"; alpha: full {alphas['full']}, water-only {alphas['water_only']}, full + season {alphas['season']}"
    table["eligible"] = ""
    for name, is_eligible in eligible.items():
        table.loc[("validation year", name), "eligible"] = "yes" if is_eligible else "no"
    return table, pd.DataFrame(differences).T, chosen, reason


def water_history(table: pd.DataFrame, rows: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Question 8: is the water-only model better if it learns from all days since 2016? (validation year)

    table: the whole feature table (its water features reach back to 2016). rows: the
    rows with all ten features, from which today's model learns. alpha: the setting of
    today's water-only model. Returns the MAEs, and the differences with 95 % intervals;
    None if the table has less than a year of days before `rows`.
    """
    # Why: docs/ms3_summary.pdf promised this test for MS4. Both parts of the winter policy
    # learn from the same rows, the ones with all ten features, so that a comparison shows
    # only the effect of the features. These rows start on 21.01.2024, because the archive
    # of the weather forecasts starts there. A model that needs no weather could also learn
    # from the eight years before.
    columns = train.FEATURE_SETS["water_only"]
    # The same two rules as in train.model_rows, but only for the water features: no
    # impossible value and no empty cell.
    possible = features.without_impossible(table, features.PLAUSIBLE_FEATURES)
    history = possible[possible[columns + [features.LABEL]].notna().all(axis=1)].sort_index()
    if (history.index < rows.index.min()).sum() < 365:
        return None
    today = train.validation_forecast(rows, columns, alpha)
    # Both models are scored on the same days: the days of the validation year for which
    # today's model has a forecast (the days of question 7).
    days = today.index
    # The model with the long history chooses its own alpha, on these same days.
    tried = {strength: train.walk_forward(history, columns, strength, days) for strength in train.ALPHAS}
    long_alpha = min(tried, key=lambda strength: train.mae(rows, tried[strength]))
    part = rows.loc[days]
    truth = part[features.LABEL]
    # The real first year in the name: with a table that somebody rebuilt from a later year on,
    # "since 2016" would be wrong (review of 23.12.2026).
    short_name, long_name = "water only, today's rows", f"water only, since {history.index.min().year}"
    errors = {
        "persistence": (baselines.persistence(part) - truth).abs(),
        short_name: (today - truth).abs(),
        long_name: (tried[long_alpha] - truth).abs(),
    }
    windows = {"winter": forecast_month_in(days, WINTER_MONTHS), "all days": np.ones(len(days), dtype=bool)}
    result = pd.DataFrame(
        {f"{window} MAE": {name: error[on].mean() for name, error in errors.items()} for window, on in windows.items()}
    )
    # What each model learned from, and its setting (persistence learns nothing).
    result["alpha"] = pd.Series({short_name: alpha, long_name: long_alpha})
    result["first training row"] = pd.Series({short_name: rows.index.min().date(), long_name: history.index.min().date()})
    differences = {window: difference(errors[long_name], errors[short_name], on) for window, on in windows.items()}
    return result, pd.DataFrame(differences).T


def main() -> None:
    # Command-line options; __doc__ (the text at the top) becomes the --help text.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--features", default="data/features/features.parquet", help="the checked-out feature table (after dvc pull)"
    )
    parser.add_argument(
        "--data-version", metavar="TAG_OR_COMMIT", help="use an older data version, e.g. data-v1 (needs the bucket key)"
    )
    # Question 4 needs the raw files of the 06:00 UTC runs: they are not in the feature
    # store, because the model does not use them (yet).
    parser.add_argument("--raw", default="data/raw", help="folder with the raw files")
    # Question 5 downloads the forecast at the lake point (public API, no key), so it
    # needs the internet and runs only when asked for.
    parser.add_argument("--lake-point", action="store_true", help="also question 5: a weather point on the lake")
    args = parser.parse_args()

    # The same read path as train.py (feature_store.py, review point E1).
    table, data = feature_store.load_features(args.data_version, args.features)
    print(
        f"data version: {data['data_requested']}, tag {data['data_tag']}, DVC hash {data['data_md5']}, "
        f"proven by DVC: {data['data_matches_dvc']}"
    )
    rows = train.model_rows(table)
    test_days = baselines.test_days(rows)
    # The setting of each model, chosen on the validation year only (as in train.py).
    alphas = {name: train.choose_alpha(rows, columns)[0] for name, columns in train.FEATURE_SETS.items()}
    # The frozen test period (MS3 editorial point B1): new days do not change these tables.
    print(
        f"{len(test_days)} test days from {test_days.min():%d.%m.%Y} to {test_days.max():%d.%m.%Y}; "
        f"alpha {alphas}; MAE in degC"
    )

    print("\n1 Ladder: is the model worth its training?")
    print(ladder(rows, test_days, alphas).round(3).to_string())
    print("\n  Differences between rungs (a - b, below 0: a is better) with 95 % intervals")
    print(intervals(rows, test_days, alphas).round(3).to_string())
    print("\n2 Data: the full model trained on less data")
    print(learning_curve(rows, test_days, alphas["full"]).round(3).to_string())
    print("\n3 Retrain: the full model retrained less often (validation: the validation year; 4 decimals)")
    # 4 decimals: on the validation year every day and every week differ only there.
    print(retrain_replay(rows, test_days, alphas["full"]).round(4).to_string())
    print("\n4 Forecast: the 48-hour-old forecast against the 06:00 UTC run of the same day")
    # The 06:00 UTC runs are raw files, not part of the feature store. Without them (for
    # example after the no-key rebuild of the README) question 4 is skipped and the other
    # questions still run (found in the review of 01.12.2026: before, the script stopped
    # here, so question 6 was never reached).
    try:
        single_runs = features.load_single_runs(args.raw)
    except FileNotFoundError as error:
        print(f"  skipped: {error}. Get them with ingest_weather_single.py (README, How to run).")
    else:
        single = features.single_run_weather_features(single_runs)
        enough, counts = enough_single_runs(rows, single)
        if enough:
            comparison, differences = forecast_comparison(rows, single)
            print(comparison.round(3).to_string())
            print("\n  06:00 UTC run - 48-hour-old forecast (below 0: the fresher one is better) with 95 % intervals")
            print(differences.round(3).to_string())
        else:
            print(
                f"  skipped: too few 06:00 UTC runs, they can be compared on {counts}. "
                "Get all of them with ingest_weather_single.py --start 2024-08-10 (README, How to run)."
            )
    if args.lake_point:
        print(f"\n5 Weather point: Geneva against a point on the lake ({location.LAKE_LATITUDE} N, {location.LAKE_LONGITUDE} E)")
        # One day before the first row (for the night hours of the first day) up to tomorrow.
        start, end = rows.index.min() - pd.Timedelta(days=1), table.index.max() + pd.Timedelta(days=1)
        lake = lake_weather(start.date(), end.date())
        comparison, differences = lake_point_comparison(rows, lake)
        print(comparison.round(3).to_string())
        print(
            "\n  Lake version - Geneva (below 0: the lake version is better) with 95 % intervals:"
            " the validation year decides, the test days are only reported"
        )
        print(differences.round(3).to_string())
    print("\n6 Season: the MAE in each month of the day that is forecast (only reported)")
    months, winter = season(rows, test_days, alphas)
    print(months.round(3).to_string())
    print("\n  December to February (a - b, below 0: a is better) with 95 % intervals")
    print(winter.round(3).to_string())
    print("\n7 Winter: what is served from December to February (the validation year decides; 4 decimals)")
    # 4 decimals: the tolerance of the rule is 0.005 degC.
    options, differences, chosen, reason = winter_choice(rows, test_days, alphas)
    print(options.round(4).to_string())
    print("\n  Differences (a - b, below 0: a is better) with 95 % intervals; they decide nothing")
    print(differences.round(4).to_string())
    print(f"\n  Chosen for the winter: {chosen}\n  Why: {reason}")
    print("\n8 History: the water-only model trained on all days with water data (validation year only; 4 decimals)")
    answer = water_history(table, rows, alphas["water_only"])
    if answer is None:
        print("  skipped: the water data starts too late. Get all of it with ingest_water.py --start 2016-01-01.")
    else:
        result, differences = answer
        print(result.round(4).to_string())
        print("\n  All days with water data - today's rows (below 0: the long history is better) with 95 % intervals")
        print(differences.round(4).to_string())


# Runs main() only when the file is started as a script, not when it is imported
# (the tests import this file).
if __name__ == "__main__":
    main()
