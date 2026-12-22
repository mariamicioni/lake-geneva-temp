"""Tests for the promotion gate (gate.py). Small fake tables and fake numbers, no internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import os  # os.linesep: the line end of the computer ("\n" on Linux, "\r\n" on Windows)

import numpy as np
import pandas as pd
import pytest  # pytest.fixture: a fresh fake table for every test

from lakegeneva.common import baselines, features, winter_policy
from lakegeneva.training import gate, train
from tests.test_train import fake_rows


@pytest.fixture
def rows(monkeypatch):
    """A fake table across TEST_START (21.01.2025), with a small MIN_TRAIN_ROWS."""
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    return fake_rows(100, start="2024-12-01")


def summary_of(rows: pd.DataFrame, columns: list[str] = features.FEATURES, alpha: float = 1.0) -> dict:
    """The gate's validation summary of one procedure, made as in train.run (walk-forward on the validation year)."""
    return gate.validation_summary(rows, train.validation_forecast(rows, columns, alpha))


def good_summary(**changes) -> dict:
    """A validation summary of a healthy procedure; changes replace single numbers."""
    summary = {
        "validation_days": 274,
        "validation_md5": "abc",
        "validation_mae": 0.576,
        "validation_mae_persistence": 0.606,
        "validation_mae_row3": 0.595,
        # G6: the winter days of the validation year (the numbers of option B on 19.12.2026).
        "validation_winter_days": 51,
        "validation_mae_winter": 0.102,
        "validation_mae_winter_persistence": 0.115,
    }
    return summary | changes  # | : the same dict with the changed entries


def forecasts(values, start="2026-11-10") -> pd.Series:
    """Fake forecasts on consecutive days."""
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


# --- The most important rule: no label of a test day ------------------------------


def test_the_validation_summary_reads_no_label_of_a_test_day(rows):
    summary = summary_of(rows)

    # Wild labels from the day before TEST_START on: the label of 20.01.2025 is the mean
    # of the first test day, and every later label belongs to the test period. The gate
    # must not see any of them: the whole summary stays exactly the same.
    changed = rows.copy()
    changed.loc[changed.index >= baselines.TEST_START - pd.Timedelta(days=1), features.LABEL] = 1000.0
    assert summary_of(changed) == summary

    # Check that the test can notice: a validation label (known at the first test day) does change it.
    changed.loc[baselines.TEST_START - pd.Timedelta(days=10), features.LABEL] += 1
    assert summary_of(changed) != summary


def test_the_fingerprint_follows_the_labels_but_not_the_features(rows):
    summary = summary_of(rows)
    day = baselines.TEST_START - pd.Timedelta(days=5)  # a validation day with a forecast

    # Another label on a validation day: the MAEs are no longer comparable (other fingerprint).
    other_label = rows.copy()
    other_label.loc[day, features.LABEL] += 0.5
    assert summary_of(other_label)["validation_md5"] != summary["validation_md5"]

    # Another feature (e.g. a bug in features.py): still comparable, so that G2 can find it.
    other_feature = rows.copy()
    other_feature.loc[day, "air_temp_fc_d1"] += 5
    assert summary_of(other_feature)["validation_md5"] == summary["validation_md5"]


def test_the_fingerprint_is_the_same_on_windows_and_linux(rows, monkeypatch):
    # The same validation days on a laptop (Windows) and on GitHub (Linux) must give the
    # same fingerprint, or G2 could never compare the two (review of 18.11.2026).
    fingerprints = {}
    for computer, line_end in (("Linux", "\n"), ("Windows", "\r\n")):
        monkeypatch.setattr(os, "linesep", line_end)
        fingerprints[computer] = summary_of(rows)["validation_md5"]

    assert fingerprints["Linux"] == fingerprints["Windows"]


def test_the_validation_days_end_before_the_test_period(rows):
    summary = summary_of(rows)

    # The last validation day is 19.01.2025: its label (the mean of 20.01) is known at
    # 18:00 on the first test day. 20.01.2025 is neither a validation nor a test day.
    assert summary["validation_last"] == "2025-01-19"
    assert summary["validation_days"] > 0


def test_the_gate_and_the_alpha_choice_score_the_same_validation_days(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (1.0,))
    # A table that starts before the validation year (21.01.2024), as after a longer
    # backfill. Before, the gate judged every earlier row and choose_alpha too (review
    # of 26.11.2026: G1 passed over 1,755 days and failed on the 365 of the validation year).
    rows = fake_rows(470, start="2023-11-01")
    scored = []
    real_walk_forward = train.walk_forward

    def remember_the_days(rows, columns, alpha, days, **kwargs):
        scored.append(pd.DatetimeIndex(days))
        return real_walk_forward(rows, columns, alpha, days, **kwargs)

    monkeypatch.setattr(train, "walk_forward", remember_the_days)

    train.choose_alpha(rows, features.FEATURES)
    summary = summary_of(rows)  # train.validation_forecast, as in train.run

    # The same days for both, and only the validation year.
    alpha_days, gate_days = scored
    assert gate_days.equals(alpha_days)
    assert gate_days.min() == baselines.VALIDATION_START
    assert summary["validation_first"] == baselines.VALIDATION_START.date().isoformat()


def test_the_validation_summary_refuses_a_forecast_with_a_test_day(rows):
    # Since 19.12.2026 the forecast is made in train.run and handed to the gate. A
    # forecast that also holds test days would let test labels into G1 and G2: the gate
    # stops instead of scoring them (fail-closed).
    forecast = train.validation_forecast(rows, features.FEATURES, 1.0)
    test_day = pd.Series([15.0], index=pd.DatetimeIndex([baselines.TEST_START], name=forecast.index.name))
    with pytest.raises(ValueError, match="outside the validation year"):
        gate.validation_summary(rows, pd.concat([forecast, test_day]))
    # 20.01.2025 is neither a validation day nor a test day: refused too.
    gap_day = test_day.set_axis(test_day.index - pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="outside the validation year"):
        gate.validation_summary(rows, pd.concat([forecast, gap_day]))
    # The validation forecast alone is accepted.
    assert gate.validation_summary(rows, forecast)["validation_days"] == len(forecast)


def test_the_validation_summary_needs_every_scored_day_once(rows):
    # The forecast that train.run hands over: every validation day from the first one
    # with MIN_TRAIN_ROWS known rows on (before it, no model exists yet).
    forecast = train.validation_forecast(rows, features.FEATURES, 1.0)
    assert forecast.index.equals(train.scored_days(rows, baselines.validation_days(rows).index))
    assert gate.validation_summary(rows, forecast)["validation_days"] == len(forecast)

    # A day missing, only one day, a day twice, the days out of order, or a forecast on
    # a day before the first scored one: all refused (review of 19.12.2026: before,
    # 68 or 1 of 69 days and a doubled day were accepted, and with no champion yet
    # there is no fingerprint in G2 to notice).
    early_day = pd.Series([15.0], index=pd.DatetimeIndex([forecast.index[0] - pd.Timedelta(days=1)], name="date"))
    wrong = {
        "one day missing": forecast.drop(forecast.index[10]),
        "only one day": forecast.iloc[:1],
        "a day twice": pd.concat([forecast, forecast.iloc[[5]]]),
        "out of order": forecast.iloc[::-1],
        "before the first scored day": pd.concat([early_day, forecast]),
    }
    for problem, bad in wrong.items():
        try:
            gate.validation_summary(rows, bad)
        except ValueError as error:
            assert "validation forecast" in str(error), problem
        else:
            pytest.fail(f"accepted: {problem}")


# --- G1: better than the free forecasts ---------------------------------------------


def test_g1_needs_a_lower_mae_than_persistence_and_row_3(rows):
    # The fake procedure learns the change exactly, so it beats both free forecasts.
    passed, text = gate.check_free_forecasts(summary_of(rows))
    assert passed, text

    # Worse than row 3 (but better than persistence): no.
    assert not gate.check_free_forecasts(good_summary(validation_mae=0.600))[0]
    # Worse than persistence: no.
    assert not gate.check_free_forecasts(good_summary(validation_mae=0.700))[0]


def test_one_missing_validation_forecast_makes_g1_and_g2_say_no(rows):
    # The walk-forward test gives one forecast that is not a number (NaN).
    forecast = train.validation_forecast(rows, features.FEATURES, 1.0)
    forecast.iloc[3] = np.nan
    summary = gate.validation_summary(rows, forecast)

    # The MAE is not computed on the other days only: it is "not a number", so both
    # checks say no (found in a review on 17.11.2026: before, the day was skipped).
    assert np.isnan(summary["validation_mae"])
    assert not gate.check_free_forecasts(summary)[0]
    same_days = {"params": {"validation_md5": summary["validation_md5"]}, "metrics": {"validation_mae": 0.5}}
    assert not gate.check_champion_validation(summary, same_days)[0]


def test_g1_says_no_when_a_number_is_missing():
    # Fail-closed: NaN, infinity or no validation day at all is never a pass.
    assert not gate.check_free_forecasts(good_summary(validation_mae=float("nan")))[0]
    assert not gate.check_free_forecasts(good_summary(validation_mae_row3=float("inf")))[0]
    assert not gate.check_free_forecasts(good_summary(validation_days=0))[0]


# --- G2: not worse than the champion --------------------------------------------------


def champion(md5="abc", mae=0.576) -> dict:
    """What track.champion_info() gives for the champion's run (without the model)."""
    return {"params": {"validation_md5": md5}, "metrics": {"validation_mae": mae}}


def test_g2_allows_a_tiny_increase_only():
    # 0.004 worse than the champion: inside the 0.005 allowed.
    assert gate.check_champion_validation(good_summary(validation_mae=0.580), champion(mae=0.576))[0]
    # 0.006 worse: no.
    assert not gate.check_champion_validation(good_summary(validation_mae=0.582), champion(mae=0.576))[0]
    # Better than the champion: yes.
    assert gate.check_champion_validation(good_summary(validation_mae=0.570), champion(mae=0.576))[0]


def test_g2_does_not_compare_different_validation_days():
    # Other validation days or labels (another fingerprint): the two MAEs cannot be
    # compared, so the answer is no, and a person decides (track.promote_by_hand).
    passed, text = gate.check_champion_validation(good_summary(), champion(md5="other"))
    assert not passed and "not comparable" in text
    # A champion from before the gate has no fingerprint at all: also not comparable.
    passed, text = gate.check_champion_validation(good_summary(), {"params": {}, "metrics": {}})
    assert not passed and "not comparable" in text
    # The same fingerprint, but the champion's MAE is missing: no.
    assert not gate.check_champion_validation(good_summary(), {"params": {"validation_md5": "abc"}, "metrics": {}})[0]


def test_g2_is_skipped_only_without_a_champion():
    passed, text = gate.check_champion_validation(good_summary(), None)
    assert passed and text.startswith("skipped")


# --- G6: not worse than persistence in the winter -------------------------------------


def test_g6_needs_a_winter_mae_not_above_persistence():
    assert gate.check_winter(good_summary())[0]
    # Exactly as good as persistence: allowed (the rule of question 7: "<=").
    assert gate.check_winter(good_summary(validation_mae_winter=0.115))[0]
    # A little worse than persistence: no, there is no tolerance.
    passed, text = gate.check_winter(good_summary(validation_mae_winter=0.1151))
    assert not passed
    assert text.startswith("failed") and "51 winter days" in text


def test_g6_says_no_when_the_winter_cannot_be_judged():
    # No winter day, a missing number, or a summary from before G6: always "no".
    assert not gate.check_winter(good_summary(validation_winter_days=0))[0]
    assert not gate.check_winter(good_summary(validation_mae_winter=float("nan")))[0]
    assert not gate.check_winter(good_summary(validation_mae_winter_persistence=float("nan")))[0]
    old_summary = {k: v for k, v in good_summary().items() if "winter" not in k}
    assert not gate.check_winter(old_summary)[0]


def test_a_model_that_is_good_all_year_but_loses_in_winter_is_stopped_by_g6_alone():
    # The problem of MS3 (editorial point A2): the full model beat persistence over the
    # whole validation year (G1 passed), but in the winter it was worse (0.1552 against
    # 0.1149 degC, question 7). Every other check passes here; G6 alone says no.
    full_model = good_summary(validation_mae=0.5763, validation_mae_winter=0.1552, validation_mae_winter_persistence=0.1149)
    assert gate.check_free_forecasts(full_model)[0]
    passed, text = gate.check_winter(full_model)
    assert not passed
    checks = {name: "passed: fine" for name in gate.CHECKS} | {"g6_winter_vs_persistence": text}
    assert not gate.passes(checks)


def test_the_winter_days_go_by_the_day_that_is_forecast(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    # Validation days from late October 2024 to 19.01.2025: autumn and winter.
    rows = fake_rows(130, start="2024-10-01")
    forecast = train.validation_forecast(rows, features.FEATURES, 1.0)

    summary = gate.validation_summary(rows, forecast)

    # The row of 30.11 forecasts 01.12, so it is a winter day; the row of 29.11 is not.
    winter = winter_policy.in_winter(winter_policy.forecast_month(forecast.index))
    assert forecast.index[winter].min() == pd.Timestamp("2024-11-30")
    assert summary["validation_winter_days"] == winter.sum() == 51  # 30.11.2024 to 19.01.2025
    assert summary["validation_winter_days"] < summary["validation_days"]
    # The two winter MAEs, computed by hand on those days.
    days = forecast.index[winter]
    truth = rows.loc[days, features.LABEL]
    assert summary["validation_mae_winter"] == pytest.approx((forecast[days] - truth).abs().mean())
    assert summary["validation_mae_winter_persistence"] == pytest.approx((rows.loc[days, "water_last"] - truth).abs().mean())


def test_one_missing_winter_forecast_makes_g6_say_no(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    rows = fake_rows(130, start="2024-10-01")
    forecast = train.validation_forecast(rows, features.FEATURES, 1.0)
    forecast[pd.Timestamp("2024-12-15")] = np.nan  # one winter forecast is not a number

    summary = gate.validation_summary(rows, forecast)

    # The winter MAE is "not a number", not the MAE of the other 50 winter days.
    assert np.isnan(summary["validation_mae_winter"])
    assert not gate.check_winter(summary)[0]


# --- G3: shadow check against the champion --------------------------------------------


def test_g3_allows_small_differences_only():
    new = forecasts([10.0, 10.5, 11.0])
    # 0.2 degC apart on one day: allowed (limit 0.3).
    assert gate.check_shadow(new, new + [0.0, 0.2, 0.0])[0]
    # 1 degC apart on one day: no.
    assert not gate.check_shadow(new, new + [0.0, 1.0, 0.0])[0]
    # No champion: skipped.
    assert gate.check_shadow(new, None)[1].startswith("skipped")


def test_g3_says_no_when_the_forecasts_cannot_be_compared():
    new = forecasts([10.0, 10.5])
    assert not gate.check_shadow(new, forecasts([10.0, np.nan]))[0]  # a NaN forecast
    assert not gate.check_shadow(new, forecasts([10.0, 10.5], start="2026-01-01"))[0]  # other days
    assert not gate.check_shadow(forecasts([]), forecasts([]))[0]  # no day at all


# --- G4: a plausible change -----------------------------------------------------------


def test_g4_rejects_a_change_bigger_than_ever_before_the_test_period():
    newest = pd.DataFrame({"water_last": [10.0, 12.0]}, index=forecasts([0, 0]).index)
    # Changes of -0.3 and +0.5 degC: plausible.
    assert gate.check_plausible(forecasts([9.7, 12.5]), newest)[0]
    # A change of +10 degC (e.g. a model that returns a temperature instead of a change): no.
    assert not gate.check_plausible(forecasts([20.0, 12.0]), newest)[0]
    # A change of -6 degC: the limit holds in both directions.
    assert not gate.check_plausible(forecasts([4.0, 12.0]), newest)[0]
    # An infinite forecast: no.
    assert not gate.check_plausible(forecasts([np.inf, 12.0]), newest)[0]


# --- G5: fresh data -------------------------------------------------------------------


def test_g5_needs_the_row_of_the_issue_day_and_a_fresh_label():
    # A table up to Sunday 15.11.2026, all features, 108 readings before 18:00 each day.
    days = pd.date_range(end="2026-11-15", periods=3, freq="D", name="date")
    table = pd.DataFrame(1.0, index=days, columns=features.FEATURES)
    table["n_readings_d0"] = 108
    monday = dt.datetime(2026, 11, 16, 6, 0, tzinfo=dt.UTC)  # retrain.yml: S is Sunday
    friday = pd.Timestamp("2026-11-13")

    # A normal Monday morning: D is Sunday, the newest label Friday's (3 days).
    passed, text = gate.check_fresh_data(friday, table, monday)
    assert passed and "on time" in text
    # BAFU late on Sunday: D is Saturday, one day late, still yes (MS2 review point A2).
    late = table.copy()
    late.loc[pd.Timestamp("2026-11-15"), "n_readings_d0"] = 80
    passed, text = gate.check_fresh_data(friday, late, monday)
    assert passed and "delayed" in text
    # Fresh features, but no new label for 37 days (the case of the review of 18.11.2026): no.
    passed, text = gate.check_fresh_data(pd.Timestamp("2026-10-10"), table, monday)
    assert not passed and "label" in text
    # Four days later without a new row: D is 4 days before S: no.
    passed, text = gate.check_fresh_data(friday, table, monday + dt.timedelta(days=4))
    assert not passed and "4 days before" in text
    # The row of D misses a forecast (the old age rule would have taken Saturday's row), or
    # has an impossible one (Kelvin, MS3 editorial point A3): no.
    for value in (np.nan, 281.65):
        broken = table.copy()
        broken.loc[pd.Timestamp("2026-11-15"), "air_temp_fc_d1"] = value
        passed, text = gate.check_fresh_data(friday, broken, monday)
        assert not passed and "misses air_temp_fc_d1" in text
    # No row with a label at all: no.
    assert not gate.check_fresh_data(pd.NaT, table, monday)[0]


def test_g5_refuses_a_label_of_a_day_that_is_not_over():
    days = pd.date_range(end="2026-11-15", periods=3, freq="D", name="date")
    table = pd.DataFrame(1.0, index=days, columns=features.FEATURES)
    table["n_readings_d0"] = 108
    monday = dt.datetime(2026, 11, 16, 6, 0, tzinfo=dt.UTC)  # 07:00 in Switzerland

    # Saturday's label is the mean of Sunday, which is over: yes (2 days old).
    assert gate.check_fresh_data(pd.Timestamp("2026-11-14"), table, monday)[0]
    # Sunday's label would be the mean of Monday, which is not over at 07:00: no
    # (review of 27.11.2026: this passed before).
    passed, text = gate.check_fresh_data(pd.Timestamp("2026-11-15"), table, monday)
    assert not passed and "not over yet" in text
    # A label from the future: no.
    passed, text = gate.check_fresh_data(pd.Timestamp("2026-11-17"), table, monday)
    assert not passed and "not over yet" in text
    # The same rule as the table (features.label_ready): Sunday's label exists from the
    # last slot of Monday, 23:50 Swiss time = 22:50 UTC in winter. At 23:49 not yet, at
    # 23:50 yes (review of 27.11.2026: a first rule waited until midnight).
    sunday = pd.Timestamp("2026-11-15")
    assert not gate.check_fresh_data(sunday, table, dt.datetime(2026, 11, 16, 22, 49, tzinfo=dt.UTC))[0]
    passed, text = gate.check_fresh_data(sunday, table, dt.datetime(2026, 11, 16, 22, 50, tzinfo=dt.UTC))
    assert passed, text


# --- The newest rows and the final decision -------------------------------------------


def test_the_newest_rows_keep_the_days_without_a_label():
    table = fake_rows(20)
    table.iloc[-2:, table.columns.get_loc(features.LABEL)] = np.nan  # tomorrow is not over yet
    table.iloc[-5, table.columns.get_loc("air_temp_fc_d1")] = np.nan  # one forecast missing
    table.iloc[-4, table.columns.get_loc("air_temp_fc_d1")] = 281.65  # 8.5 degC in Kelvin: impossible

    newest = gate.newest_rows(table)

    # The two days without a label are in (they are the days of the live forecast) ...
    assert newest.index[-1] == table.index[-1]
    assert newest[features.LABEL].isna().sum() == 2
    # ... the two days without all features are not, and there are NEWEST_DAYS rows.
    assert table.index[-5] not in newest.index and table.index[-4] not in newest.index
    assert len(newest) == gate.NEWEST_DAYS


def test_a_model_is_promoted_only_if_every_check_passed_or_was_skipped():
    passed = {name: "passed: fine" for name in gate.CHECKS}
    assert gate.passes(passed)
    # Skipped (no champion yet) is allowed.
    assert gate.passes(passed | {"g3_shadow_vs_champion": "skipped: no champion yet"})
    # One failed check is enough for a no.
    assert not gate.passes(passed | {"g2_validation_vs_champion": "failed: not comparable"})
    # A missing check counts as no: a forgotten check can never promote a model.
    assert not gate.passes({name: text for name, text in passed.items() if name != "g5_fresh_data"})
    assert not gate.passes({})
