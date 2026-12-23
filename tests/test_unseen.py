"""Tests for the weekly score of the champion on the days it never saw (monitoring/unseen.py)."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import sys

import numpy as np
import pandas as pd
import pytest

from lakegeneva.common import features
from lakegeneva.monitoring import unseen
from lakegeneva.training import train  # known_at_18: the rule of the walk-forward test
from tests.test_train import fake_rows


class Fixed:
    """A fake model on the ten features: it predicts the same change for every day."""

    feature_names_in_ = np.array(features.FEATURES)

    def __init__(self, change: float) -> None:
        self.change = change

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.change, dtype=float)


def lake() -> pd.DataFrame:
    """30 days from 01.12.2026, like the real table: the newest two rows have no label yet."""
    table = fake_rows(30, start="2026-12-01")
    table.iloc[-2:, table.columns.get_loc(features.LABEL)] = np.nan
    # The readings before 18:00, all complete: the newest day (30.12) is the issue day D.
    table["n_readings_d0"] = 108
    return table


def champion(change: float = 0.1, last_row: str | None = "2026-12-19") -> dict:
    """What track.champion_info() gives: version, model and the params of its run."""
    return {"version": "9", "model": Fixed(change), "params": {} if last_row is None else {"last_row": last_row}, "metrics": {}}


def test_the_first_day_is_two_days_after_the_last_training_row():
    # The label of the row of 19.12 is the mean of 20.12, also of its hours after 18:00. A
    # model that learned this row knows too much for a forecast on the evening of 20.12: its
    # first fair day is 21.12 (review of 22.12.2026: the score started one day too early).
    table = lake()

    rows, missing, no_label = unseen.unseen_rows(table, "2026-12-19")

    # The row of 20.12 has a label and all features, and still it does not count.
    assert table.loc["2026-12-20"].notna().all()
    assert pd.Timestamp("2026-12-20") not in rows.index
    # 21.12 to 28.12: with a label (29. and 30. have none yet).
    assert rows.index.min() == pd.Timestamp("2026-12-21")
    assert rows.index.max() == pd.Timestamp("2026-12-28")
    assert len(rows) == 8
    assert missing == [] and no_label == []


def test_the_first_day_follows_the_rule_of_the_walk_forward_test():
    # The same rule in two places must stay the same: on the first new day a model may know
    # its last training row (train.known_at_18), one day earlier it may not.
    table, last_row = lake(), pd.Timestamp("2026-12-19")
    first = unseen.first_new_day("2026-12-19")

    assert last_row in train.known_at_18(table, first).index
    assert last_row not in train.known_at_18(table, first - pd.Timedelta(days=1)).index


@pytest.mark.parametrize("lost", [features.LABEL, "air_temp_fc_d1"])
def test_a_day_twice_stops_the_score_also_if_the_copy_is_incomplete(lost):
    # The copy lacks its label or a feature, so train.model_rows drops it, and a check of
    # only the scored rows would not see that the table is broken (review of 21.12.2026).
    table = lake()
    copy = table.loc[["2026-12-23"]].copy()
    copy[lost] = np.nan

    with pytest.raises(ValueError, match="more than once"):
        unseen.unseen_rows(pd.concat([table, copy]), "2026-12-19")


@pytest.mark.parametrize("value", [np.nan, 281.65])  # missing, or 8.5 degC in Kelvin
def test_a_day_with_a_label_but_without_all_features_is_counted_not_scored(value):
    table = lake()
    table.loc["2026-12-23", "air_temp_fc_d1"] = value

    rows, missing, _ = unseen.unseen_rows(table, "2026-12-19")

    assert missing == [pd.Timestamp("2026-12-23")]
    assert pd.Timestamp("2026-12-23") not in rows.index


def test_a_day_without_a_label_is_counted_but_the_newest_days_are_not():
    # 16.12.2026 in the real table: the next day had too few readings for a label.
    table = lake()
    table.loc["2026-12-24", features.LABEL] = np.nan

    rows, _, no_label = unseen.unseen_rows(table, "2026-12-19")

    # 29. and 30.12 cannot have a label yet: not counted as missing labels.
    assert no_label == [pd.Timestamp("2026-12-24")]
    assert len(rows) == 7


def test_the_champion_persistence_and_the_target_baseline_are_scored_on_the_same_days():
    table = lake()
    rows, _, _ = unseen.unseen_rows(table, "2026-12-19")

    per_day, summary = unseen.score(Fixed(0.1), rows)

    assert per_day.index.equals(rows.index)
    assert not per_day.isna().any().any()
    # The numbers by hand: the champion is the last reading plus 0.1.
    label, last = rows[features.LABEL], rows["water_last"]
    assert summary["mae_champion"] == pytest.approx((last + 0.1 - label).abs().mean())
    assert summary["mae_persistence"] == pytest.approx((last - label).abs().mean())
    trend = last - 0.075 * rows["water_trend_3d"]
    assert summary["mae_target_baseline"] == pytest.approx((trend - label).abs().mean())
    assert summary["diff_vs_persistence"] == pytest.approx(summary["mae_champion"] - summary["mae_persistence"])
    assert summary["ratio_vs_persistence"] == pytest.approx(summary["mae_champion"] / summary["mae_persistence"])
    assert (summary["days"], summary["first"], summary["last"]) == (8, "2026-12-21", "2026-12-28")


@pytest.mark.parametrize(
    ("model", "persistence", "expected"),
    [(0.2, 0.1, 2.0), (0.05, 0.1, 0.5), (0.1, 0.0, None), (None, 0.1, None), (0.1, None, None)],
)
def test_the_ratio_is_undefined_without_days_or_when_persistence_makes_no_error(model, persistence, expected):
    assert unseen.ratio(model, persistence) == expected


@pytest.mark.parametrize("last_row", ["2026-12-28", "2026-12-27"])
def test_no_new_day_gives_no_numbers_not_zeros(last_row):
    # Learned up to the newest row with a label (28.12), or up to the row before it: then
    # the row of 28.12 comes only one day later and does not count yet.
    table = lake()
    rows, _, _ = unseen.unseen_rows(table, last_row)

    per_day, summary = unseen.score(Fixed(0.1), rows)

    assert len(per_day) == 0
    assert summary == {
        "days": 0,
        "first": "none",
        "last": "none",
        "mae_champion": None,
        "mae_persistence": None,
        "mae_target_baseline": None,
        "diff_vs_persistence": None,
        "ratio_vs_persistence": None,
    }


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_forecast_that_is_not_a_number_stops_the_score(bad):
    rows, _, _ = unseen.unseen_rows(lake(), "2026-12-19")

    with pytest.raises(ValueError, match="not a number"):
        unseen.score(Fixed(bad), rows)


def test_a_day_twice_stops_the_score():
    rows, _, _ = unseen.unseen_rows(lake(), "2026-12-19")
    twice = pd.concat([rows, rows.iloc[:1]])

    with pytest.raises(ValueError, match="more than once"):
        unseen.score(Fixed(0.1), twice)


def test_a_forecast_on_other_days_stops_the_score(monkeypatch):
    rows, _, _ = unseen.unseen_rows(lake(), "2026-12-19")
    # A model whose forecast comes back on other dates (shifted by one day).
    monkeypatch.setattr(
        unseen.forecasting, "temperature_for_rows", lambda model, part: pd.Series(1.0, index=part.index + pd.Timedelta(days=1))
    )

    with pytest.raises(ValueError, match="same days"):
        unseen.score(Fixed(0.1), rows)


def test_the_weekly_score_of_a_champion():
    result = unseen.monitor(champion(), None, lake())

    assert result["status"] == unseen.OK and result["error"] is None
    assert (result["version"], result["last_row"]) == ("9", "2026-12-19")
    assert result["summary"]["days"] == 8
    assert result["summary"]["missing_feature_days"] == 0 and result["summary"]["no_label_days"] == 0
    assert len(result["per_day"]) == 8


def test_no_champion_yet_is_normal_not_an_error():
    result = unseen.monitor(None, None, lake())

    assert result["status"] == unseen.NO_CHAMPION
    assert result["error"] is None
    assert (result["version"], result["summary"]) == ("none", {"days": 0})


def test_a_champion_that_could_not_be_read_is_a_failed_score():
    result = unseen.monitor(None, "ConnectionError: DagsHub does not answer", lake())

    assert result["status"] == unseen.FAILED
    assert "could not be read" in result["error"] and "ConnectionError" in result["error"]


def test_a_champion_without_its_last_training_row_is_a_failed_score_not_a_crash():
    result = unseen.monitor(champion(last_row=None), None, lake())

    assert result["status"] == unseen.FAILED
    assert "last_row" in result["error"]
    assert result["version"] == "9"


def test_a_model_that_breaks_is_a_failed_score_not_a_crash():
    broken = champion()
    broken["model"] = None  # predict() is missing: any error inside the score

    result = unseen.monitor(broken, None, lake())

    assert result["status"] == unseen.FAILED and result["error"]


def test_worse_than_persistence_is_only_true_for_a_ratio_above_1():
    table = lake()
    better = unseen.monitor(champion(change=0.0), None, table)  # exactly persistence: ratio 1
    worse = unseen.monitor(champion(change=3.0), None, table)

    assert not unseen.worse_than_persistence(better)
    assert unseen.worse_than_persistence(worse)
    assert not unseen.worse_than_persistence(unseen.monitor(None, None, table))
    assert "ratio" in unseen.text(worse) and "v9" in unseen.text(worse)


def test_the_command_scores_any_version_and_writes_nothing(monkeypatch, capsys):
    from lakegeneva.training import track

    asked = []
    data = {"data_tag": "data-2026-12-28", "data_commit": "a" * 40, "data_matches_dvc": "yes"}
    monkeypatch.setattr(unseen.feature_store, "load_features", lambda path: (lake(), data))
    monkeypatch.setattr(track, "champion_info", lambda number=None: asked.append(number) or champion())
    monkeypatch.setattr(sys, "argv", ["unseen", "--version", "8"])

    unseen.main()

    assert asked == ["8"]
    out = capsys.readouterr().out
    assert "on 8 new days" in out and "2026-12-21" in out


# --- Second review of 21.12.2026: which labels should exist comes from the issue day ---


@pytest.mark.parametrize(
    ("missing", "expected"),
    [
        # The newest label that should exist (row 28.12 = the mean of 29.12) is missing.
        (["2026-12-28"], ["2026-12-28"]),
        # All eight labels of the week are missing: all counted, not 0.
        ([f"2026-12-{day}" for day in range(21, 29)], [f"2026-12-{day}" for day in range(21, 29)]),
    ],
)
def test_missing_labels_at_the_end_of_the_week_are_counted(missing, expected):
    table = lake()
    table.loc[missing, features.LABEL] = np.nan

    rows, _, no_label = unseen.unseen_rows(table, "2026-12-19")

    assert no_label == [pd.Timestamp(day) for day in expected]
    assert len(rows) == 8 - len(expected)


def test_a_day_that_is_not_in_the_table_at_all_counts_as_without_a_label():
    table = lake().drop(pd.Timestamp("2026-12-25"))

    _, _, no_label = unseen.unseen_rows(table, "2026-12-19")

    assert no_label == [pd.Timestamp("2026-12-25")]


def test_an_evening_with_late_bafu_data_demands_one_label_less():
    # BAFU is late: 30.12 has too few readings, so the issue day is 29.12, and the row of
    # 28.12 needs all of 29.12. It cannot have its label yet: not counted as missing.
    table = lake()
    table.loc["2026-12-30", "n_readings_d0"] = 40
    table.loc["2026-12-28", features.LABEL] = np.nan

    _, _, no_label = unseen.unseen_rows(table, "2026-12-19")

    assert no_label == []


def test_the_command_refuses_a_table_that_is_not_a_proven_data_version(monkeypatch):
    from lakegeneva.training import track

    asked = []
    data = {"data_tag": "unknown", "data_commit": "unknown", "data_matches_dvc": "no"}
    monkeypatch.setattr(unseen.feature_store, "load_features", lambda path: (lake(), data))
    monkeypatch.setattr(track, "champion_info", lambda number=None: asked.append(number) or champion())
    monkeypatch.setattr(sys, "argv", ["unseen"])

    with pytest.raises(SystemExit, match="not a proven data version"):
        unseen.main()
    assert asked == []  # stopped before it scored anything


def test_the_command_ends_with_an_error_code_if_the_score_fails(monkeypatch, capsys):
    from lakegeneva.training import track

    data = {"data_tag": "data-2026-12-28", "data_commit": "a" * 40, "data_matches_dvc": "yes"}
    monkeypatch.setattr(unseen.feature_store, "load_features", lambda path: (lake(), data))
    monkeypatch.setattr(track, "champion_info", lambda number=None: champion(last_row=None))
    monkeypatch.setattr(sys, "argv", ["unseen"])

    with pytest.raises(SystemExit) as stop:
        unseen.main()
    assert stop.value.code == 1
    assert "FAILED" in capsys.readouterr().out
