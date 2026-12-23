"""Tests for the training experiments (ladder, data, retrain). Small fake tables, no internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import sys  # sys.argv: the command line that main() reads

import numpy as np  # np.nan: a forecast that is not a number
import pandas as pd
import pytest

from lakegeneva.common import baselines, features
from lakegeneva.training import experiments, gate, train
from tests.test_train import fake_rows


@pytest.fixture
def small(monkeypatch):
    """A fake table across TEST_START and settings small enough for a fast test."""
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(experiments, "WINDOWS", {"last 30 days": 30, "all earlier rows": None})
    monkeypatch.setattr(experiments, "TIMING_REPEATS", 1)
    rows = fake_rows(120, start="2024-12-01")
    test_days = rows.index[rows.index >= baselines.TEST_START]
    return rows, test_days


def test_ladder_has_every_rung_on_the_same_days(small):
    rows, test_days = small

    result = experiments.ladder(rows, test_days, {"full": 0.1, "water_only": 0.1})

    assert list(result.index) == [
        "1 persistence",
        "2 trend-adjusted persistence",
        "3 persistence + average change",
        "4 Ridge, water only",
        "5 Ridge, all features",
    ]
    # In the fake data the change depends only on a weather feature: the full model
    # learns it, persistence and the water-only model cannot.
    assert result.loc["5 Ridge, all features", "test MAE"] < result.loc["4 Ridge, water only", "test MAE"]
    assert result.loc["5 Ridge, all features", "test MAE"] < result.loc["1 persistence", "test MAE"]
    # The baselines need no training; the models report a time.
    assert result.loc["1 persistence", "one fit (ms)"] == 0
    assert result.loc["3 persistence + average change", "one fit (ms)"] == 0
    assert result.loc["5 Ridge, all features", "one fit (ms)"] > 0


def test_average_change_corrects_a_constant_offset():
    rows = fake_rows(30)
    # Tomorrow's mean is always 0.3 degC below the last reading (an afternoon reading is warm).
    rows[features.LABEL] = rows["water_last"] - 0.3
    days = rows.index[10:]

    forecast = experiments.average_change(rows, days)

    # One number corrects it completely, while plain persistence is always 0.3 off.
    assert train.mae(rows, forecast) == pytest.approx(0)
    assert train.mae(rows, rows.loc[days, "water_last"]) == pytest.approx(0.3)
    # Only rows known at 18:00 count: a wild label on the day before changes nothing.
    changed = rows.copy()
    changed.loc[days[-1] - pd.Timedelta(days=1), features.LABEL] += 100
    assert experiments.average_change(changed, [days[-1]])[days[-1]] == forecast[days[-1]]


def test_forecast_comparison_uses_only_days_with_both_forecasts(small):
    rows, _ = small
    # The 06:00 UTC run gives exactly the same weather here, except that it is missing
    # on the first 10 days (like before 10.08.2024 in the real data).
    single = rows[features.WEATHER_FEATURES].copy()
    single.iloc[:10] = None

    result, differences = experiments.forecast_comparison(rows, single)

    first, second = result.index
    # The same days for both, and with the same features the same error.
    assert result.loc[first, "test days"] == result.loc[second, "test days"]
    assert result.loc[first, "test MAE"] == pytest.approx(result.loc[second, "test MAE"])
    # So the difference is 0, and its interval is exactly 0 too.
    assert differences.loc["all test days", "days"] == result.loc[first, "test days"]
    assert differences.loc["all test days", "diff"] == pytest.approx(0)
    assert differences.loc["all test days", "ci_low"] == pytest.approx(0)
    assert differences.loc["all test days", "ci_high"] == pytest.approx(0)


def test_intervals_compare_the_rungs_of_the_ladder(small):
    rows, test_days = small
    alphas = {"full": 0.1, "water_only": 0.1}

    result = experiments.intervals(rows, test_days, alphas)
    ladder = experiments.ladder(rows, test_days, alphas)

    # Five comparisons, each in the three windows of the README.
    assert len(result) == 5 * 3
    # The model against the target baseline: the same difference as in the ladder.
    full_vs_target = result.loc[("5 all features - 2 target baseline", "all test days")]
    assert full_vs_target["diff"] == pytest.approx(
        ladder.loc["5 Ridge, all features", "test MAE"] - ladder.loc["2 trend-adjusted persistence", "test MAE"]
    )
    # The difference is the difference of the two MAEs in the ladder (the same days).
    full_vs_water = result.loc[("5 all features - 4 water only", "all test days")]
    expected = ladder.loc["5 Ridge, all features", "test MAE"] - ladder.loc["4 Ridge, water only", "test MAE"]
    assert full_vs_water["diff"] == pytest.approx(expected)
    # In the fake data only a weather feature matters: the full model is clearly
    # better, so the whole interval is below 0.
    assert full_vs_water["ci_high"] < 0
    # Only 10 test days in October to January here: a difference, but no interval
    # (fewer than 35 days would look far too sure).
    oct_jan = result.loc[("5 all features - 4 water only", "Oct-Jan")]
    assert oct_jan["days"] == 10
    assert pd.isna(oct_jan["ci_low"])
    # Next to the big-change days: how many events they are (review point B3), and only there.
    big = baselines.big_change_days(rows.loc[test_days]).to_numpy()
    big_row = result.loc[("5 all features - 4 water only", "change > 0.8")]
    assert big_row["days"] == big.sum()
    assert big_row["events"] == baselines.count_events(test_days[big])
    assert pd.isna(result.loc[("5 all features - 4 water only", "all test days"), "events"])


def test_a_missing_forecast_stops_the_experiments(small, monkeypatch):
    rows, test_days = small
    # The walk-forward test gives one forecast that is not a number (NaN).
    real_walk_forward = train.walk_forward

    def one_forecast_missing(*args, **kwargs):
        forecast = real_walk_forward(*args, **kwargs)
        forecast.iloc[5] = np.nan
        return forecast

    monkeypatch.setattr(train, "walk_forward", one_forecast_missing)

    # Before, mean() skipped that day and the README tables would have been computed on
    # fewer days without a word (review of 20.11.2026). Now every table stops.
    with pytest.raises(ValueError, match="not a number"):
        experiments.ladder(rows, test_days, {"full": 0.1, "water_only": 0.1})
    with pytest.raises(ValueError, match="not a number"):
        experiments.intervals(rows, test_days, {"full": 0.1, "water_only": 0.1})
    with pytest.raises(ValueError, match="not a number"):
        experiments.retrain_replay(rows, test_days, 0.1)


def test_learning_curve_and_retrain_cover_every_setting(small):
    rows, test_days = small

    curve = experiments.learning_curve(rows, test_days, 0.1)
    replay = experiments.retrain_replay(rows, test_days, 0.1)

    assert list(curve.index) == list(experiments.WINDOWS)
    assert list(replay.index) == list(experiments.RETRAIN)
    # A new model every day is the walk-forward test of train.py itself.
    daily = train.walk_forward(rows, train.FEATURES_FULL, 0.1, test_days)
    assert replay.loc["every day", "test MAE"] == pytest.approx(train.mae(rows, daily))
    # The October-January column is the same forecast on the days whose next day is
    # in October to January (review of 30.11.2026).
    oct_jan = experiments.forecast_month_in(daily.index, [10, 11, 12, 1])
    assert replay.loc["every day", "Oct-Jan MAE"] == pytest.approx(train.mae(rows, daily[oct_jan]))


def test_retrain_replay_also_scores_the_validation_year_without_test_labels(small):
    rows, test_days = small

    replay = experiments.retrain_replay(rows, test_days, 0.1)

    # The validation numbers of "weekly is enough" are the walk-forward test on the
    # validation days (review of 30.11.2026: before, no code of the repository printed them).
    validation = baselines.validation_days(rows).index
    daily = train.walk_forward(rows, train.FEATURES_FULL, 0.1, validation)
    weekly = train.walk_forward(rows, train.FEATURES_FULL, 0.1, validation, retrain_every=7)
    assert replay.loc["every day", "validation forecasts"] == len(daily)
    assert replay.loc["every day", "validation MAE"] == pytest.approx(train.mae(rows, daily))
    assert replay.loc["every week", "validation MAE"] == pytest.approx(train.mae(rows, weekly))
    assert replay.loc["every week", "validation - every day"] == pytest.approx(
        train.mae(rows, weekly) - train.mae(rows, daily)
    )
    assert replay.loc["every day", "validation - every day"] == 0
    # No label of a test day reaches a validation number: change all of them wildly.
    changed = rows.copy()
    changed.loc[test_days, features.LABEL] += 100
    again = experiments.retrain_replay(changed, test_days, 0.1)
    columns = ["validation forecasts", "validation MAE", "validation change > 0.8 MAE", "validation - every day"]
    pd.testing.assert_frame_equal(again[columns], replay[columns])


def test_the_comparisons_stop_at_the_last_test_day(small, monkeypatch):
    rows, _ = small
    monkeypatch.setattr(train, "ALPHAS", (0.1,))
    # 25.11. to 04.12.2026: four more test days and six days after the test (MS3
    # editorial point B1). The tables of the README must not grow with new days.
    late = pd.concat([rows, fake_rows(10, start="2026-11-25", seed=1)])
    same_weather = late[features.WEATHER_FEATURES].copy()

    for comparison in (experiments.forecast_comparison, experiments.lake_point_comparison):
        table, _ = comparison(late, same_weather)
        assert (table["test days"] == 69 + 4).all(), comparison.__name__


def test_without_the_06_utc_files_only_question_4_is_skipped(small, monkeypatch, capsys, tmp_path):
    # With four more test days and one day after the test period (29.11.2026).
    rows = pd.concat([small[0], fake_rows(5, start="2026-11-25", seed=1)])
    # The no-key rebuild of the README has no files of the 06:00 UTC runs. Before, the
    # script stopped at question 4 and never reached question 6 (review of 01.12.2026).
    data = {"data_requested": "fake", "data_tag": "none", "data_md5": "none", "data_matches_dvc": "unknown"}
    monkeypatch.setattr(experiments.feature_store, "load_features", lambda version, path: (rows, data))
    monkeypatch.setattr(sys, "argv", ["experiments.py", "--raw", str(tmp_path)])  # an empty folder

    experiments.main()

    printed = capsys.readouterr().out
    assert "skipped: No single-run files" in printed
    assert "73 test days from 21.01.2025 to 28.11.2026" in printed
    # The questions before and after it still run.
    assert "3 Retrain" in printed
    assert "6 Season" in printed
    assert "December to February" in printed
    assert "7 Winter" in printed
    assert "Chosen for the winter: " in printed
    # The no-key rebuild starts in January 2024, so there is no long history for question 8.
    assert "skipped: the water data starts too late" in printed


def test_with_only_a_week_of_06_utc_files_question_4_is_skipped_too(small, monkeypatch, capsys):
    # What a reader without a key has after the daily commands of the README: only the last
    # 7 days of the 06:00 UTC runs. Before, question 4 stopped the script with "alpha cannot
    # be chosen", so questions 6 and 7 were never printed (deep reviews of 22.12.2026).
    rows = small[0]
    last_week = rows[features.WEATHER_FEATURES].tail(7)
    data = {"data_requested": "fake", "data_tag": "none", "data_md5": "none", "data_matches_dvc": "unknown"}
    monkeypatch.setattr(experiments.feature_store, "load_features", lambda version, path: (rows, data))
    monkeypatch.setattr(features, "load_single_runs", lambda folder: None)
    monkeypatch.setattr(features, "single_run_weather_features", lambda runs: last_week)
    monkeypatch.setattr(sys, "argv", ["experiments.py"])

    experiments.main()

    printed = capsys.readouterr().out
    assert "skipped: too few 06:00 UTC runs, they can be compared on 0 days of the validation year and 7 test days" in printed
    assert "Chosen for the winter: " in printed


def test_question_4_needs_scored_validation_days_and_test_days(small):
    rows, test_days = small
    weather = rows[features.WEATHER_FEATURES]

    # All days: the validation days after the first 20 rows, and every test day.
    scored = train.scored_days(rows, baselines.validation_days(rows).index)
    assert experiments.enough_single_runs(rows, weather) == (
        True, f"{len(scored)} days of the validation year and {len(test_days)} test days"
    )
    # Validation days that no model can forecast (too few earlier rows) do not count.
    assert experiments.enough_single_runs(rows, weather.drop(weather.index[:45])) == (
        False, f"0 days of the validation year and {len(test_days)} test days"
    )
    # An archive that stops before the first test day.
    assert experiments.enough_single_runs(rows, weather[weather.index < baselines.TEST_START])[0] is False


def test_season_scores_each_month_and_the_winter_on_the_same_days(small):
    rows, test_days = small
    alphas = {"full": 0.1, "water_only": 0.1}

    months, winter = experiments.season(rows, test_days, alphas)

    # Every test day counts once, in the month of the day that is forecast.
    on_test = months[months["period"] == "test days"]
    assert on_test["days"].sum() == len(test_days)
    # The winter difference of the model to persistence: the two MAEs on the test days
    # whose next day is in December to February.
    full = train.walk_forward(rows, train.FEATURES_FULL, 0.1, test_days)
    in_winter = experiments.forecast_month_in(test_days, experiments.WINTER_MONTHS)
    expected = train.mae(rows, full[in_winter]) - train.mae(rows, rows.loc[test_days[in_winter], "water_last"])
    row = winter.loc["all features - persistence, test days"]
    assert row["days"] == in_winter.sum()
    assert row["diff"] == pytest.approx(expected)
    # The months of one period are the mean of their days: February of the test days.
    february = on_test.loc[pd.Period("2025-02", "M")]
    in_february = (test_days + pd.Timedelta(days=1)).to_period("M") == pd.Period("2025-02", "M")
    assert february["days"] == in_february.sum()
    assert february["all features"] == pytest.approx(train.mae(rows, full[in_february]))
    # The validation year is scored on its days with a forecast, the same days for all three.
    on_validation = months[months["period"] == "validation year"]
    validation_forecasts = train.walk_forward(rows, train.FEATURES_FULL, 0.1, baselines.validation_days(rows).index)
    assert on_validation["days"].sum() == len(validation_forecasts)


def test_a_lake_point_with_the_same_weather_scores_the_same(small, monkeypatch):
    rows, _ = small
    monkeypatch.setattr(train, "ALPHAS", (0.1, 100.0))
    # The "lake" has exactly Geneva's weather (review point B2): replacing the weather
    # features changes nothing, and the extra lake wind only adds a copy.
    lake = rows[features.WEATHER_FEATURES].copy()

    comparison, differences = experiments.lake_point_comparison(rows, lake)

    assert list(comparison.index) == [
        "Geneva (the features now)",
        "lake point instead of Geneva",
        "Geneva + the lake's south-west wind",
    ]
    geneva, instead = comparison.iloc[0], comparison.iloc[1]
    assert instead["validation MAE (decides)"] == pytest.approx(geneva["validation MAE (decides)"])
    assert instead["test MAE"] == pytest.approx(geneva["test MAE"])
    # The difference of "lake instead" to Geneva is 0 on every window that has days,
    # also on the validation year, which decides.
    rows_instead = differences[differences.index.str.startswith("lake point instead of Geneva")]
    assert "lake point instead of Geneva - Geneva, validation year, all days (decides)" in rows_instead.index
    assert rows_instead["diff"].dropna().abs().max() == pytest.approx(0)


def test_each_lake_version_gets_its_own_weather_on_the_same_days(small, monkeypatch):
    rows, _ = small
    monkeypatch.setattr(train, "ALPHAS", (0.1,))
    # Lake weather that differs from Geneva's in every value (random, so it also gives
    # other forecasts; a constant shift would not, the scaler removes it), and one
    # validation day without it (review of 26.11.2026: with the same weather at both
    # points, a version that quietly kept Geneva's weather passed every test).
    random = np.random.default_rng(1).normal(0, 1, (len(rows), len(features.WEATHER_FEATURES)))
    lake = pd.DataFrame(random, index=rows.index, columns=features.WEATHER_FEATURES)
    missing = rows.index[30]  # 31.12.2024
    lake.loc[missing] = np.nan
    # Remember the rows and columns that each version chooses its setting on.
    given = []
    real_choose_alpha = train.choose_alpha

    def remember(part, columns):
        given.append((part.copy(), list(columns)))
        return real_choose_alpha(part, columns)

    monkeypatch.setattr(train, "choose_alpha", remember)

    comparison, differences = experiments.lake_point_comparison(rows, lake)

    (geneva, geneva_columns), (instead, instead_columns), (added, added_columns) = given
    weather, water = features.WEATHER_FEATURES, features.WATER_FEATURES + [features.LABEL]
    kept = rows.drop(missing)
    # The same days for all three versions: without the day that has no lake weather.
    for part in (geneva, instead, added):
        assert part.index.equals(kept.index)
    assert comparison["test days"].nunique() == 1
    # Version 1: Geneva's weather. Version 2: the lake's weather, with the same water
    # features and labels. Version 3: Geneva's weather plus the lake's south-west wind.
    pd.testing.assert_frame_equal(geneva[weather], kept[weather])
    pd.testing.assert_frame_equal(instead[weather], lake.drop(missing))
    pd.testing.assert_frame_equal(instead[water], kept[water])
    pd.testing.assert_frame_equal(added[weather], kept[weather])
    extra = ["wind_sw_lake_d0", "wind_sw_lake_d1"]
    np.testing.assert_array_equal(
        added[extra].to_numpy(), lake.drop(missing)[["wind_sw_fc_d0", "wind_sw_fc_d1"]].to_numpy()
    )
    assert geneva_columns == instead_columns == train.FEATURES_FULL
    assert added_columns == train.FEATURES_FULL + extra
    # The deciding row compares the validation forecasts (not the test days): its
    # difference is the difference of the two validation MAEs, on all validation forecasts.
    deciding = differences.loc["lake point instead of Geneva - Geneva, validation year, all days (decides)"]
    validation_mae = comparison["validation MAE (decides)"]
    assert validation_mae.iloc[1] != pytest.approx(validation_mae.iloc[0])
    assert deciding["diff"] == pytest.approx(validation_mae.iloc[1] - validation_mae.iloc[0])
    on_validation = train.walk_forward(kept, train.FEATURES_FULL, 0.1, baselines.validation_days(kept).index)
    assert deciding["days"] == len(on_validation)
    # The big-change days of the validation year: their own MAE and difference, with
    # the events next to the day count (review of 26.11.2026).
    big = baselines.big_change_days(kept.loc[on_validation.index]).to_numpy()
    big_row = differences.loc["lake point instead of Geneva - Geneva, validation year, change > 0.8"]
    assert big_row["days"] == big.sum() > 0
    assert big_row["events"] == baselines.count_events(on_validation.index[big])
    big_mae = comparison["validation change > 0.8 MAE"]
    assert big_row["diff"] == pytest.approx(big_mae.iloc[1] - big_mae.iloc[0])
    geneva_errors = (on_validation - kept.loc[on_validation.index, features.LABEL]).abs()
    assert big_mae.iloc[0] == pytest.approx(geneva_errors[big].mean())
    # The test days are reported in the same way, as the difference of the test MAEs.
    on_test = differences.loc["lake point instead of Geneva - Geneva, test days, all days"]
    assert on_test["diff"] == pytest.approx(comparison["test MAE"].iloc[1] - comparison["test MAE"].iloc[0])


def test_the_lake_forecast_is_turned_into_the_same_weather_features(monkeypatch):
    # A fake answer of the Previous Runs API for two Swiss days (UTC hours, winter).
    hours = pd.date_range("2025-01-14 23:00", periods=48, freq="h", tz="UTC")
    answer = {"time": hours.strftime("%Y-%m-%dT%H:%M").tolist()}
    for column, value in ((features.TEMPERATURE, 4.0), (features.SUNSHINE, 1800.0), (features.WIND_SPEED, 10.0), (features.WIND_DIRECTION, 225.0)):
        answer[column] = [value] * 48
    # Two impossible hours: 4 degC in Kelvin, and 999 km/h. The numbers below are the same
    # as without them, so they are ignored at the lake point too (MS3 editorial point A3).
    answer[features.TEMPERATURE][30] = 277.15
    answer[features.WIND_SPEED][3] = 999.0
    asked = []

    def fake_fetch(start, end, latitude, longitude, cell_selection=None):
        asked.append((latitude, longitude, cell_selection))
        return answer

    monkeypatch.setattr(experiments.ingest_weather_runs, "fetch", fake_fetch)

    lake = experiments.lake_weather(pd.Timestamp("2025-01-15").date(), pd.Timestamp("2025-01-16").date())

    # The lake point was asked for, not Geneva, with the grid cell over the water ...
    assert asked == [(experiments.location.LAKE_LATITUDE, experiments.location.LAKE_LONGITUDE, "nearest")]
    # ... and the shared weather features come out: wind from the south-west, 10 km/h.
    assert lake.loc[pd.Timestamp("2025-01-15"), "air_temp_fc_d1"] == pytest.approx(4.0)
    assert lake.loc[pd.Timestamp("2025-01-15"), "wind_sw_fc_d0"] == pytest.approx(10.0)


# --- Question 7: what is served in winter (MS3 editorial point A2) -----------------
# The four options in the order of the rule's tie-break (simplest first).
TODAY, C, A, B = experiments.OPTIONS


@pytest.fixture
def autumn_to_spring(monkeypatch):
    """A fake table from September 2024 to April 2025: validation and test days in and outside winter."""
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    rows = fake_rows(220, start="2024-09-01")
    test_days = rows.index[rows.index >= baselines.TEST_START]
    return rows, test_days


def option_scores(winter: dict, all_days: dict) -> pd.DataFrame:
    """A hand-made validation table for the rule: one row per option."""
    return pd.DataFrame({"winter MAE": winter, "all MAE": all_days})


def test_the_season_inputs_go_by_the_day_that_is_forecast():
    rows = fake_rows(3, start="2024-12-30")  # issue days 30.12.2024, 31.12.2024, 01.01.2025

    season = experiments.with_season(rows)

    # The forecast made on 31 December is for 1 January: day 1 of the year.
    angle = 2 * np.pi * 1 / experiments.YEAR_DAYS
    assert season.loc["2024-12-31", "season_sin"] == pytest.approx(np.sin(angle))
    assert season.loc["2024-12-31", "season_cos"] == pytest.approx(np.cos(angle))
    # 31 December and 1 January (the forecast days of 30.12 and 31.12) are neighbours,
    # not a whole year apart: the reason for sine and cosine instead of the day number.
    neighbours = season[experiments.SEASON_COLUMNS].diff().abs().iloc[1]
    assert (neighbours < 0.05).all()
    # The original table is not changed, and the other columns stay the same.
    assert "season_sin" not in rows.columns
    pd.testing.assert_frame_equal(season[rows.columns], rows)


def test_b_and_c_differ_from_the_full_model_only_in_winter(autumn_to_spring):
    rows, _ = autumn_to_spring
    days = baselines.validation_days(rows).index
    alphas = {"full": 0.1, "water_only": 0.1, "season": 0.1}

    forecasts = experiments.option_forecasts(rows, days, alphas)

    full = train.walk_forward(rows, train.FEATURES_FULL, 0.1, days)
    water = train.walk_forward(rows, train.FEATURE_SETS["water_only"], 0.1, days)
    in_winter = experiments.forecast_month_in(forecasts.index, experiments.WINTER_MONTHS)
    # The fake validation days have winter and other days, so both parts are tested.
    assert in_winter.any() and (~in_winter).any()
    assert list(forecasts.columns) == list(experiments.OPTIONS)
    assert forecasts.index.equals(full.index)  # every option on the same days
    # B: the water-only model in winter, the full model on the other days.
    assert (forecasts[B][~in_winter] == full[~in_winter]).all()
    assert (forecasts[B][in_winter] == water[in_winter]).all()
    # C: persistence (the last reading, no change) in winter, the full model otherwise.
    assert (forecasts[C][~in_winter] == full[~in_winter]).all()
    assert (forecasts[C][in_winter] == rows.loc[forecasts.index[in_winter], "water_last"]).all()
    # A: one model all year, with the two season inputs, trained on all earlier rows.
    season = train.walk_forward(experiments.with_season(rows), experiments.SEASON_FEATURES, 0.1, days)
    assert (forecasts[A] == season).all()


def test_the_rule_keeps_options_close_to_the_best_winter_mae_not_pairwise():
    # C is within 0.005 of A, and A within 0.005 of B, but C is 0.008 from the best (B).
    # A pairwise rule would chain them and pick C (lowest MAE over all days); the rule
    # measures from the best winter MAE, so only A and B are kept, and A wins.
    table = option_scores(
        winter={TODAY: 0.300, C: 0.258, A: 0.254, B: 0.250}, all_days={TODAY: 0.500, C: 0.470, A: 0.480, B: 0.495}
    )

    chosen, reason, eligible = experiments.decide_winter(table, persistence_winter=0.258)

    assert chosen == A
    assert list(eligible[eligible].index) == [C, A, B]  # 0 loses to persistence in winter
    assert "within 0.005 of it: " + A + ", " + B in reason


def test_an_option_much_worse_over_the_year_is_not_eligible():
    # A is the best in winter, but over all validation days it is 0.006 worse than today.
    table = option_scores(
        winter={TODAY: 0.300, C: 0.260, A: 0.200, B: 0.250}, all_days={TODAY: 0.500, C: 0.490, A: 0.506, B: 0.495}
    )

    chosen, _, eligible = experiments.decide_winter(table, persistence_winter=0.260)

    assert not eligible[A]
    assert chosen == B  # C is 0.010 above B in winter, so it is not kept


def test_today_s_model_stays_when_it_does_not_lose_in_winter():
    # The case of the fake data in a review: the full model beats persistence in winter.
    # Then C is worse over the year than today's model (not eligible), and 0 stays.
    table = option_scores(
        winter={TODAY: 0.200, C: 0.250, A: 0.210, B: 0.240}, all_days={TODAY: 0.500, C: 0.510, A: 0.500, B: 0.503}
    )

    chosen, _, eligible = experiments.decide_winter(table, persistence_winter=0.250)

    assert eligible[TODAY] and not eligible[C]
    assert chosen == TODAY


def test_an_exact_tie_goes_to_the_simpler_option():
    table = option_scores(
        winter={TODAY: 0.300, C: 0.250, A: 0.250, B: 0.250}, all_days={TODAY: 0.500, C: 0.490, A: 0.490, B: 0.490}
    )

    chosen, _, _ = experiments.decide_winter(table, persistence_winter=0.250)

    assert chosen == C  # nothing new < one rule < two new inputs < a second model


def test_no_eligible_option_stops_the_rule():
    # Impossible with real forecasts (C equals persistence in winter, so C is eligible
    # whenever 0 is not), so made by hand: every option above persistence in winter.
    # Inconsistent numbers must stop the rule, not quietly serve one option (a review
    # on 19.12.2026; the first version served C here).
    table = option_scores(
        winter={TODAY: 0.300, C: 0.300, A: 0.300, B: 0.300}, all_days={TODAY: 0.500, C: 0.500, A: 0.500, B: 0.500}
    )

    with pytest.raises(ValueError, match="no option met rule 1"):
        experiments.decide_winter(table, persistence_winter=0.250)


@pytest.mark.parametrize("period", ["validation year", "test days"])
def test_a_missing_forecast_of_any_option_stops_question_7(autumn_to_spring, monkeypatch, period):
    rows, test_days = autumn_to_spring
    # The case of a review on 19.12.2026: one forecast of option A is not a number. Before,
    # only option 0 was checked on the test days, and the comparison printed a gain over
    # 78 days that came from 77 of them.
    real = experiments.option_forecasts
    test_start = test_days.min()

    def one_missing(rows: pd.DataFrame, days: pd.DatetimeIndex, alphas: dict) -> pd.DataFrame:
        forecasts = real(rows, days, alphas)
        # The period of this call: the test days start at TEST_START.
        if (forecasts.index.min() >= test_start) == (period == "test days"):
            forecasts.iloc[len(forecasts) // 2, forecasts.columns.get_loc(A)] = np.nan
        return forecasts

    monkeypatch.setattr(experiments, "option_forecasts", one_missing)

    with pytest.raises(ValueError, match="not a number"):
        experiments.winter_choice(rows, test_days, {"full": 0.1, "water_only": 0.1})


def test_a_missing_validation_mae_stops_the_rule():
    complete = option_scores(
        winter={TODAY: 0.300, C: 0.250, A: 0.240, B: 0.230}, all_days={TODAY: 0.500, C: 0.490, A: 0.490, B: 0.480}
    )
    not_a_number = complete.copy()
    not_a_number.loc[B, "winter MAE"] = np.nan

    with pytest.raises(ValueError, match="cannot decide"):
        experiments.decide_winter(not_a_number, persistence_winter=0.250)
    # An option that is not in the table at all is missing too, not quietly left out.
    with pytest.raises(ValueError, match="cannot decide"):
        experiments.decide_winter(complete.drop(index=A), persistence_winter=0.250)
    with pytest.raises(ValueError, match="cannot decide"):
        experiments.decide_winter(complete, persistence_winter=np.nan)


def test_the_tolerance_of_the_rule_is_the_gate_s():
    # The rule uses the same 0.005 degC as G2. Both read it from settings.py (E2), and this
    # test keeps it so.
    assert experiments.WINTER_TOLERANCE == gate.MAX_MAE_INCREASE


def test_the_winter_choice_reads_no_test_label(autumn_to_spring):
    rows, test_days = autumn_to_spring
    alphas = {"full": 0.1, "water_only": 0.1}

    table, differences, chosen, reason = experiments.winter_choice(rows, test_days, alphas)

    # Every label not known at 18:00 on the first test day changes (from the row of
    # 20.01.2025, whose label is the mean of the first test day) ...
    changed = rows.copy()
    changed.loc[changed.index >= baselines.TEST_START - pd.Timedelta(days=1), features.LABEL] += 100
    table2, _, chosen2, reason2 = experiments.winter_choice(changed, test_days, alphas)
    # ... and the decision and the validation numbers stay exactly the same.
    assert (chosen2, reason2) == (chosen, reason)
    pd.testing.assert_frame_equal(table2.loc["validation year"], table.loc["validation year"])
    # The test can notice a change: the test-day numbers did move.
    assert not table2.loc["test days"].equals(table.loc["test days"])
    validation = table.loc["validation year"]
    # Every option and persistence on the same validation days, winter days included.
    assert validation["all days"].nunique() == 1 and validation["winter days"].min() > 0
    # C is persistence in winter, so its winter MAE is persistence's, exactly.
    assert validation.loc[C, "winter MAE"] == validation.loc["persistence", "winter MAE"]
    assert set(validation.loc[list(experiments.OPTIONS), "eligible"]) <= {"yes", "no"}
    # The differences: each option against persistence and against today's model.
    assert f"{B} - persistence, validation year, winter" in differences.index
    assert f"{A} - {TODAY}, test days, all days" in differences.index


# --- Question 8: the water-only model with all days since 2016 ----------------------


def long_history() -> pd.DataFrame:
    """A fake table from April 2023 to April 2025 whose weather forecasts start only on 01.09.2024."""
    table = fake_rows(750, start="2023-04-01")
    table.loc[table.index < "2024-09-01", features.WEATHER_FEATURES] = np.nan
    return table


def test_the_long_history_reaches_only_the_model_that_asks_for_it(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 10.0))
    table = long_history()
    table.loc["2023-04-01", "water_last"] = 400  # an impossible reading: this row counts as missing
    rows = train.model_rows(table)
    short, long = "water only, today's rows", "water only, since 2023"  # the first year of this table

    result, differences = experiments.water_history(table, rows, 0.1)

    assert result.loc[short, "first training row"].isoformat() == "2024-09-01"
    assert result.loc[long, "first training row"].isoformat() == "2023-04-02"
    # Today's model is the walk-forward test of train.py, and both are scored on its days.
    today = train.validation_forecast(rows, train.FEATURE_SETS["water_only"], 0.1)
    assert result.loc[short, "all days MAE"] == pytest.approx(train.mae(rows, today))
    assert differences.loc["all days", "days"] == len(today)
    assert differences.loc["all days", "diff"] == pytest.approx(result.loc[long, "all days MAE"] - result.loc[short, "all days MAE"])
    # Other labels in 2023 change the model with the long history, and nothing else.
    changed = table.copy()
    changed.loc["2023-06-01":"2023-08-31", features.LABEL] += 100
    other, _ = experiments.water_history(changed, train.model_rows(changed), 0.1)
    assert other.loc[long, "all days MAE"] != pytest.approx(result.loc[long, "all days MAE"])
    pd.testing.assert_series_equal(other.loc[short], result.loc[short])


def test_question_8_reads_no_test_label(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 10.0))
    table = long_history()
    result, differences = experiments.water_history(table, train.model_rows(table), 0.1)

    # Every label that is not known at 18:00 on the first test day changes.
    table.loc[table.index >= baselines.TEST_START - pd.Timedelta(days=1), features.LABEL] += 100
    again, differences_again = experiments.water_history(table, train.model_rows(table), 0.1)

    pd.testing.assert_frame_equal(again, result)
    pd.testing.assert_frame_equal(differences_again, differences)


def test_without_a_year_of_earlier_days_there_is_no_answer_to_question_8():
    table = long_history()
    table = table[table.index >= "2023-09-15"]  # 352 days before the first row with weather
    assert experiments.water_history(table, train.model_rows(table), 0.1) is None
