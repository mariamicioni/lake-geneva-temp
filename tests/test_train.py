"""Tests for the training pipeline. They use small fake tables and no internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import numpy as np
import pandas as pd
import pytest  # pytest.approx: compares decimal numbers with a tiny tolerance

from lakegeneva.common import baselines, features, winter_policy
from lakegeneva.training import experiments, train


def fake_rows(n_days: int, start: str = "2024-06-01", seed: int = 0) -> pd.DataFrame:
    """A fake feature table: random features, label = last reading + a known change."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n_days, freq="D", name="date")
    table = pd.DataFrame(rng.normal(0, 1, (n_days, len(features.FEATURES))), index=days, columns=features.FEATURES)
    table["water_last"] = 15 + rng.normal(0, 2, n_days)
    # Only possible values, like in the real table (features.PLAUSIBLE_FEATURES): these four
    # are never negative. For the model the 10 changes nothing: it centres every column.
    table[["water_mean_d0", "water_mean_3d", "sunshine_fc_d1", "wind_max_fc_d1"]] += 10
    # Tomorrow changes by half of the south-west wind of tomorrow, nothing else.
    table[features.LABEL] = table["water_last"] + 0.5 * table["wind_sw_fc_d1"]
    return table


def test_a_model_for_day_d_learns_only_until_d_minus_2():
    rows = fake_rows(10)
    day = rows.index[7]

    known = train.known_at_18(rows, day)

    # The label of D-1 is the mean of D itself, which is not over at 18:00.
    assert known.index.max() == day - pd.Timedelta(days=2)


def test_labels_not_known_at_18_do_not_change_the_forecast(monkeypatch):
    # The main leakage test: the forecast for day D must not change if any label
    # that is unknown at 18:00 on D changes (the labels of D-1, D and later).
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(60)
    day = rows.index[40]
    before = train.walk_forward(rows, features.FEATURES, 1.0, [day])

    changed = rows.copy()
    changed.loc[changed.index >= day - pd.Timedelta(days=1), features.LABEL] += 100
    after = train.walk_forward(changed, features.FEATURES, 1.0, [day])

    assert after[day] == before[day]

    # Check that the test can notice a leak: a label that IS known (D-2) changes it.
    changed.loc[day - pd.Timedelta(days=2), features.LABEL] += 100
    assert train.walk_forward(changed, features.FEATURES, 1.0, [day])[day] != before[day]


def test_the_model_learns_a_simple_change(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 30)
    rows = fake_rows(120)
    days = rows.index[60:]

    forecast = train.walk_forward(rows, features.FEATURES, 0.1, days)

    # The change is exactly half of one feature, so the model is almost perfect,
    # while persistence misses the whole change.
    assert train.mae(rows, forecast) < 0.05
    assert train.mae(rows, rows.loc[days, "water_last"]) > 0.3


def test_a_very_strong_penalty_gives_persistence_plus_the_mean_change(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(40)
    day = rows.index[-1]

    forecast = train.walk_forward(rows, features.FEATURES, 1e12, [day])

    # All coefficients are pushed to 0: only the average change of the training rows is left.
    known = train.known_at_18(rows, day)
    expected = rows.at[day, "water_last"] + train.change(known).mean()
    assert forecast[day] == pytest.approx(expected)


def test_days_with_too_few_earlier_rows_get_no_forecast(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(20)

    forecast = train.walk_forward(rows, features.FEATURES, 1.0, rows.index)

    # The first forecast needs 10 known rows: rows 0-9 are known on day 11 (index 11).
    assert forecast.index.min() == rows.index[11]


def test_a_window_uses_only_the_most_recent_rows(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(80)
    day = rows.index[-1]
    before = train.walk_forward(rows, features.FEATURES, 1.0, [day], window_days=30)

    # A row older than the 30-day window does not change the forecast ...
    changed = rows.copy()
    changed.loc[day - pd.Timedelta(days=40), features.LABEL] += 100
    assert train.walk_forward(changed, features.FEATURES, 1.0, [day], window_days=30)[day] == before[day]
    # ... a row inside the window does.
    changed.loc[day - pd.Timedelta(days=10), features.LABEL] += 100
    assert train.walk_forward(changed, features.FEATURES, 1.0, [day], window_days=30)[day] != before[day]


def test_a_kept_model_does_not_learn_from_newer_rows(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(80)
    days = rows.index[50:57]  # one week: a new model only on the first day
    weekly = train.walk_forward(rows, features.FEATURES, 1.0, days, retrain_every=7)

    # The label of row 52 becomes known on day 54 (2 days later). The weekly model was
    # trained on day 50, so its forecast for day 56 must not change; a daily model's does.
    changed = rows.copy()
    changed.loc[rows.index[52], features.LABEL] += 100
    assert train.walk_forward(changed, features.FEATURES, 1.0, days, retrain_every=7)[days[-1]] == weekly[days[-1]]
    daily = train.walk_forward(rows, features.FEATURES, 1.0, days)
    assert train.walk_forward(changed, features.FEATURES, 1.0, days)[days[-1]] != daily[days[-1]]


def test_a_gap_in_the_window_keeps_the_last_model(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(80)
    # A gap of 30 days in the data (rows 30 to 59 are missing).
    rows = rows.drop(rows.index[30:60])

    forecast = train.walk_forward(rows, features.FEATURES, 1.0, rows.index, window_days=20)

    # Right after the gap, the last 20 days hold almost no rows, so no new model can
    # be trained. The model of the last day before the gap is kept: every day from the
    # first model on (day 11, see the test above) has a forecast (found in a review on
    # 15.11.2026: before, the 11 days after the gap had none).
    assert list(forecast.index) == list(rows.index[11:])


def test_the_test_days_never_choose_the_setting(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 1000.0))
    # Rows on both sides of TEST_START (21.01.2025).
    rows = fake_rows(80, start="2024-12-01")
    alpha, errors = train.choose_alpha(rows, features.FEATURES)

    # Wild labels on the test days: the validation errors and the setting stay the same.
    changed = rows.copy()
    changed.loc[changed.index >= baselines.TEST_START, features.LABEL] = 1000.0
    assert train.choose_alpha(changed, features.FEATURES) == (alpha, errors)


def test_the_setting_uses_only_labels_known_at_the_first_test_forecast(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 1000.0))
    rows = fake_rows(80, start="2024-12-01")
    alpha, errors = train.choose_alpha(rows, features.FEATURES)

    # The label of the day before TEST_START is the mean of the first test day, which
    # is not over at 18:00 on that day: changing it must not change the setting.
    changed = rows.copy()
    changed.loc[baselines.TEST_START - pd.Timedelta(days=1), features.LABEL] += 100
    assert train.choose_alpha(changed, features.FEATURES) == (alpha, errors)

    # The label of TEST_START - 2 (the mean of the day before) is known: it counts.
    changed.loc[baselines.TEST_START - pd.Timedelta(days=2), features.LABEL] += 100
    assert train.choose_alpha(changed, features.FEATURES)[1] != errors


def test_only_the_validation_year_chooses_the_setting(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 1000.0))
    # A table that starts before the validation year (21.01.2024), as after a longer
    # backfill: the earlier rows may still train, but only the validation year is
    # scored, as for the target baseline (review of 26.11.2026).
    rows = fake_rows(200, start="2023-11-01")
    scored = []
    real_walk_forward = train.walk_forward

    def remember_the_days(rows, columns, alpha, days, **kwargs):
        scored.append(pd.DatetimeIndex(days))
        return real_walk_forward(rows, columns, alpha, days, **kwargs)

    monkeypatch.setattr(train, "walk_forward", remember_the_days)

    train.choose_alpha(rows, features.FEATURES)

    # One walk-forward test per alpha, each on the validation year only.
    assert len(scored) == 2
    for days in scored:
        assert days.equals(baselines.validation_days(rows).index)
        assert days.min() == baselines.VALIDATION_START


def test_choosing_alpha_stops_when_no_validation_day_can_be_scored():
    # A table that starts 11 days before TEST_START: no validation day has 90 earlier
    # rows, so every validation error is empty. Before the fix, choose_alpha quietly
    # returned the first alpha (0.1) (found in a review on 15.11.2026).
    rows = fake_rows(80, start="2025-01-10")

    # pytest.raises: the test passes only if this error comes, with this text in it.
    with pytest.raises(ValueError, match="alpha cannot be chosen"):
        train.choose_alpha(rows, features.FEATURES)


def test_model_rows_need_all_features_and_a_label():
    rows = fake_rows(3)
    rows.iloc[0, rows.columns.get_loc("air_temp_fc_d1")] = np.nan  # a missing forecast
    rows.iloc[1, rows.columns.get_loc(features.LABEL)] = np.nan  # tomorrow not over yet

    # Only the third day is complete. The water-only model uses the same rows, so
    # both models are compared on exactly the same days.
    assert list(train.model_rows(rows).index) == [rows.index[2]]


@pytest.mark.parametrize("feature", features.FEATURES)
def test_model_rows_leave_out_a_day_with_an_impossible_value(feature, capsys):
    # A stored table can be damaged, e.g. a temperature in Kelvin on an old day. The evening
    # check only looks at the newest row, so the training has to look itself (MS3 editorial
    # point A3, review of 22.12.2026).
    rows = fake_rows(3)
    low, high = features.PLAUSIBLE_FEATURES[feature]
    rows.loc[rows.index[0], feature] = high + 1
    rows.loc[rows.index[1], feature] = low - 1
    before = rows.copy()

    assert list(train.model_rows(rows).index) == [rows.index[2]]
    # The log says what happened, and the given table still has all its values.
    assert f"2 values of {feature} outside" in capsys.readouterr().out
    pd.testing.assert_frame_equal(rows, before)

    # True is not the number 1: a damaged column of true and false gives no rows at all.
    assert train.model_rows(rows.assign(**{feature: True})).empty


def test_evaluate_compares_with_persistence_in_each_window():
    rows = fake_rows(60, start="2025-02-01")
    # A perfect forecast: the error is 0, the gain 100 %.
    forecast = rows[features.LABEL].rename("forecast")

    result = train.evaluate(rows, forecast)

    assert list(result.index) == ["test, all year", "test, change > 0.8", "test, Oct-Jan", "after the test"]
    assert result.loc["test, all year", "model"] == 0
    assert result.loc["test, all year", "gain_%"] == pytest.approx(100)
    # The target is 20 % below the target baseline (the frozen trend factor).
    assert result.loc["test, all year", "target"] == pytest.approx(0.8 * result.loc["test, all year", "trend_adjusted"])
    # February to March: no October-to-January day.
    assert result.loc["test, Oct-Jan", "days"] == 0
    # The big-change days also as events (runs of consecutive days, review point B3).
    big = baselines.big_change_days(rows.loc[forecast.index])
    assert result.loc["test, change > 0.8", "events"] == baselines.count_events(rows.index[big.to_numpy()])


def test_the_days_after_the_test_period_cannot_change_the_test_result():
    # MS3 editorial point B1. 20.11. to 09.12.2026: 9 test days, then 11 days after them.
    rows = fake_rows(20, start="2026-11-20")
    forecast = rows["water_last"].rename("forecast")
    before = train.evaluate(rows, forecast)
    assert before.loc["test, all year", "days"] == 9
    assert before.loc["after the test", "days"] == 11

    # A wild label on every later day, the first one (29.11.) included.
    changed = rows.copy()
    changed.loc[changed.index >= pd.Timestamp("2026-11-29"), features.LABEL] += 100
    after = train.evaluate(changed, forecast)

    # All numbers of the test period stay: the error, the target, the events.
    test = ["test, all year", "test, change > 0.8", "test, Oct-Jan"]
    pd.testing.assert_frame_equal(after.loc[test], before.loc[test])
    # Only the window of the later days sees the change.
    assert before.loc["after the test", "model"] < 5 and after.loc["after the test", "model"] > 90


def test_the_forecasts_go_on_after_the_test_period(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 100.0))
    # 01.12.2024 to 18.02.2025 (29 test days) and 20.11. to 03.12.2026 (9 test days and 5
    # days after the test).
    table = pd.concat([fake_rows(80, start="2024-12-01"), fake_rows(14, start="2026-11-20", seed=1)])

    for name, result in train.run(table).items():
        # The later days are a series of their own: forecast, and shown, but not test days.
        assert result["forecast"].index.max() == pd.Timestamp("2026-12-03"), name
        assert result["evaluation"].loc["test, all year", "days"] == 38, name
        assert result["evaluation"].loc["after the test", "days"] == 5, name


def test_the_october_to_january_window_goes_by_the_day_that_is_forecast():
    # The forecast made on 30.09 is for 01.10, so it counts; the one made on 31.01 is for
    # 01.02, so it does not (the same rule as baselines.py). Before, the only window test
    # had February to March data, and a window by the issue day passed it too (review
    # of 01.12.2026).
    autumn = fake_rows(3, start="2025-09-29")  # 29.09, 30.09, 01.10
    winter = fake_rows(2, start="2026-01-30")  # 30.01, 31.01

    in_autumn = train.evaluate(autumn, autumn[features.LABEL].rename("forecast"))
    in_winter = train.evaluate(winter, winter[features.LABEL].rename("forecast"))

    assert in_autumn.loc["test, Oct-Jan", "days"] == 2  # 30.09 and 01.10, not 29.09
    assert in_winter.loc["test, Oct-Jan", "days"] == 1  # 30.01, not 31.01


def test_the_final_model_learns_from_every_row_with_a_label():
    # The model of the live forecast must learn from all rows, the oldest and the newest.
    # In a review on 01.12.2026 a copy that trained it only on the validation year
    # passed every test (and the gate would have let it through).
    rows = fake_rows(60, start="2025-01-01")
    model = train.train_final(rows, features.FEATURES, 1.0)

    for day in (rows.index[0], rows.index[-1]):
        changed = rows.copy()
        changed.loc[day, features.LABEL] += 100
        again = train.train_final(changed, features.FEATURES, 1.0)
        # A wild label on that one row must move the model's answers.
        assert not np.allclose(again.predict(rows[features.FEATURES]), model.predict(rows[features.FEATURES]))


def test_a_forecast_with_missing_values_gives_no_result():
    rows = fake_rows(60, start="2025-02-01")
    # Plain persistence as the "model", then its 8 worst days set to NaN (not a number).
    forecast = rows["water_last"].rename("forecast")
    worst = (forecast - rows[features.LABEL]).abs().nlargest(8).index
    forecast[worst] = np.nan

    # Before, mean() skipped the 8 days, the MAE got better and the table still said 60
    # days (review of 18.11.2026). Now there is no MAE and no target at all.
    with pytest.raises(ValueError, match="not a number"):
        train.evaluate(rows, forecast)


def test_every_expected_day_needs_a_forecast():
    days = pd.date_range("2025-02-01", periods=5, freq="D")
    forecast = pd.Series(1.0, index=days[:4])  # the last day has no forecast

    with pytest.raises(ValueError, match="1 of 5 days have no forecast"):
        train.check_every_day_forecast(forecast, days)
    # All five days with a number: no error.
    train.check_every_day_forecast(pd.Series(1.0, index=days), days)


def test_the_target_comes_from_the_frozen_baseline_even_when_persistence_wins():
    rows = fake_rows(60, start="2025-02-01")
    # A big 3-day trend: on these test days the target baseline (water_last - 0.075 x
    # trend) is far worse than plain persistence. Before (MS2 review point B1) the
    # target then switched to the better baseline on these very days, persistence.
    # Now the baseline was chosen once on the validation days and stays.
    rows["water_trend_3d"] = 10.0
    # The model forecast here is plain persistence itself.
    forecast = rows["water_last"].rename("forecast")

    result = train.evaluate(rows, forecast).loc["test, all year"]

    assert result["persistence"] < result["trend_adjusted"]
    assert result["target"] == pytest.approx(0.8 * result["trend_adjusted"])
    assert result["target"] != pytest.approx(0.8 * result["persistence"])
    # The gain and the interval are against the same target baseline.
    assert result["gain_%"] == pytest.approx(100 * (1 - result["persistence"] / result["trend_adjusted"]))
    assert result["diff"] == pytest.approx(result["persistence"] - result["trend_adjusted"])


def test_the_scored_days_are_the_days_walk_forward_forecasts(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    rows = fake_rows(60, start="2024-01-01")
    # A gap of a week in the data: walk_forward keeps the last model, so those later
    # days are still scored; only the first days (no model yet) are not.
    rows = rows.drop(pd.date_range("2024-02-05", "2024-02-11"))
    days = rows.index

    forecast = train.walk_forward(rows, features.FEATURES, 1.0, days)

    assert train.scored_days(rows, days).equals(forecast.index)
    # The first scored day is the first one with 20 rows known at 18:00 (up to D-2).
    assert forecast.index[0] == rows.index[21]


# --- The served winter policy (MS3 editorial point A2) ------------------------------


def test_the_served_policy_is_option_b_of_question_7(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 100.0))
    # October to early March: winter days and non-winter days in both periods (the
    # validation days from late October, the test days from 21.01.2025).
    table = fake_rows(160, start="2024-10-01")
    rows = train.model_rows(table)

    results = train.run(table)
    policy = results[train.POLICY]

    # Question 7 chose option B on the validation year (experiments.py). What training
    # tests and the gate judges must be exactly that option, on the same days, both on
    # the validation year and on the test days (a review on 19.12.2026 asked for it).
    alphas = {"full": results["full"]["alpha"], "water_only": results["water_only"]["alpha"], "season": 1.0}
    for name, forecast in (("validation_forecast", policy["validation_forecast"]), ("forecast", policy["forecast"])):
        option_b = experiments.option_forecasts(rows, forecast.index, alphas)[experiments.OPTION_WATER]
        assert forecast.index.equals(results["full"][name].index), name
        assert np.array_equal(forecast.to_numpy(), option_b.to_numpy()), name
    # Winter and non-winter forecast days in both periods, so the test above would see a
    # switch that is wrong in either direction.
    assert set(winter_policy.forecast_month(policy["validation_forecast"].index)) >= {11, 12}
    assert set(winter_policy.forecast_month(policy["forecast"].index)) >= {2, 3}
    # The policy is made from the two results; nothing is trained again.
    assert policy["model"]["full"] is results["full"]["model"]
    assert policy["model"]["winter"] is results["water_only"]["model"]
    assert policy["alpha"] == {"full": results["full"]["alpha"], "winter": results["water_only"]["alpha"]}
    assert policy["columns"] == features.FEATURES + [winter_policy.MONTH_COLUMN]
    # Its test result is computed on its own forecasts.
    assert policy["evaluation"].equals(train.evaluate(rows, policy["forecast"]))


def test_the_policy_switches_by_the_day_that_is_forecast():
    # The row of 30.11 forecasts 01.12 (winter); the row of 28.02.2025 forecasts 01.03 (not winter).
    days = pd.DatetimeIndex(["2024-11-29", "2024-11-30", "2025-02-27", "2025-02-28"], name="date")
    full = pd.Series(1.0, index=days, name="forecast")
    winter = pd.Series(2.0, index=days, name="forecast")

    forecast = train.policy_forecast(full, winter)

    assert forecast.tolist() == [1.0, 2.0, 2.0, 1.0]
    assert forecast.index.equals(days)


def test_the_policy_refuses_two_forecasts_on_different_days():
    days = pd.date_range("2024-12-01", periods=5, freq="D", name="date")
    full = pd.Series(1.0, index=days)
    # One day fewer, or the same number of days but one day later: never mixed by position.
    with pytest.raises(ValueError, match="not on the same days"):
        train.policy_forecast(full, full.iloc[1:])
    with pytest.raises(ValueError, match="not on the same days"):
        train.policy_forecast(full, full.set_axis(days + pd.Timedelta(days=1)))


@pytest.mark.parametrize(
    ("decision", "red"),
    [
        ({"version": "2", "promoted": True, "monitoring": {"status": "ok", "error": None}}, []),
        ({"version": "2", "promoted": True}, []),  # older decisions without monitoring
        ({"version": "2", "promoted": False, "monitoring": {"error": None}}, ["did not promote version 2"]),
        ({"version": None, "error": "data version not proven", "monitoring": {"error": None}}, ["No model was registered"]),
        ({"version": "2", "promoted": True, "monitoring": {"error": "KeyError: x"}}, ["weekly monitoring", "KeyError: x"]),
        (
            {"version": "2", "promoted": False, "monitoring": {"error": "KeyError: x"}},
            ["did not promote version 2", "weekly monitoring"],
        ),
    ],
)
def test_the_run_ends_red_for_the_gate_and_for_a_failed_monitoring_after_it(decision, red):
    problem = train.outcome(decision)

    if not red:
        assert problem is None
    else:
        assert all(part in problem for part in red)
