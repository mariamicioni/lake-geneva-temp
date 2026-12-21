"""Tests for the shared step from the model's answer (a change) to the forecast (a temperature)."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
# Why these tests: the model returns tomorrow's CHANGE. The step "last reading + change"
# must be the same code in the walk-forward test and in the live forecast (MS4).
# Otherwise the live forecast is not the forecast that was tested (training-serving skew).
import numpy as np
import pandas as pd
import pytest  # pytest.approx: compares decimal numbers with a tiny tolerance

from lakegeneva.common import features, forecasting, winter_policy
from lakegeneva.training import train
from tests.test_train import fake_rows


class FixedChange:
    """A fake model: it "predicts" the same change for every row and keeps what it was given."""

    def __init__(self, change: float, columns: list[str] | None = None):
        self.change = change
        if columns is not None:
            # scikit-learn sets this on a model that was trained on a table.
            self.feature_names_in_ = np.array(columns)

    def predict(self, x):
        self.given = x  # the rows the model got, so a test can look at them
        return np.full(len(x), self.change)


class Signature:
    """A fake of the MLflow model metadata: only what input_columns() reads."""

    def __init__(self, columns: list[str] | None):
        self.columns = columns

    def get_input_schema(self):  # the same name as the MLflow method
        if self.columns is None:
            return None  # a model logged without a signature
        return self  # the fake schema answers input_names() itself

    def input_names(self) -> list[str]:
        return list(self.columns)


class Registered(FixedChange):
    """A fake of a model loaded with mlflow.pyfunc: no feature_names_in_, the columns are in its signature."""

    def __init__(self, change: float, columns: list[str] | None):
        super().__init__(change)
        self.metadata = Signature(columns)

    def predict(self, x):
        super().predict(x)
        return pd.Series(np.full(len(x), self.change))  # pyfunc can answer with a table column


def test_the_forecast_is_the_last_reading_plus_the_predicted_change():
    model = FixedChange(-0.3)  # tomorrow is 0.3 degC colder than the last reading
    x = np.zeros((2, 3))  # two days; the fake model does not read the features

    forecast = forecasting.temperature(model, x, water_last=[15.0, 20.0])

    # One temperature per day: the last reading of that day plus the change.
    assert list(forecast) == pytest.approx([14.7, 19.7])
    # Not the change alone: that would be -0.3 on both days.
    assert list(forecast) != pytest.approx([-0.3, -0.3])


def test_rows_of_the_table_get_the_columns_of_the_model_in_its_order():
    # The feature table has more columns than the model uses (here also the label),
    # and this model was trained on two of them, in another order than in the table.
    rows = fake_rows(5)
    model = FixedChange(0.5, columns=["wind_sw_fc_d1", "water_last"])

    forecast = forecasting.temperature_for_rows(model, rows)

    # The model got exactly its own columns in its own order. The label (the truth of
    # tomorrow) was not handed over.
    assert list(model.given.columns) == ["wind_sw_fc_d1", "water_last"]
    # One forecast per date, in the same form as the result of train.walk_forward.
    assert forecast.index.equals(rows.index)
    assert forecast.name == "forecast"
    # The last reading of each day plus the change of 0.5 degC.
    assert list(forecast) == pytest.approx(list(rows["water_last"] + 0.5))


def test_the_final_model_gives_the_same_forecast_as_the_walk_forward_test(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(60)
    day = rows.index[40]
    # The tested forecast: walk_forward trains a model on the rows known at 18:00 on
    # that day and forecasts the day.
    tested = train.walk_forward(rows, features.FEATURES, 1.0, [day])[day]

    # The live way: the final model (train_final) on the SAME training rows, then the
    # shared function on the row of that day, as the live forecast will call it.
    model = train.train_final(train.known_at_18(rows, day), features.FEATURES, 1.0)
    live = forecasting.temperature_for_rows(model, rows.loc[[day]])[day]

    # The same temperature. approx with a very small tolerance: one model is trained
    # on plain arrays and one on a table, so the last digits may differ on another
    # computer (on the laptop of this project they are exactly equal).
    assert live == pytest.approx(tested, abs=1e-9)
    # And it is a temperature, not a change: close to the true mean of tomorrow
    # (about 14 degC here), while the model's own answer is a change of about 0.1 degC.
    truth = rows.at[day, features.LABEL]
    change = model.predict(rows.loc[[day], features.FEATURES])[0]
    assert abs(live - truth) < 1
    assert abs(change - truth) > 5


def test_the_test_and_the_live_forecast_go_through_the_same_function(monkeypatch):
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 10)
    rows = fake_rows(40)
    day = rows.index[-1]
    model = train.train_final(train.known_at_18(rows, day), features.FEATURES, 1.0)

    # Replace the shared function by one that always says 99 degC.
    monkeypatch.setattr(forecasting, "temperature", lambda model, x, water_last: np.full(len(x), 99.0))

    # Both ways now say 99 degC. So neither of them has its own copy of the step
    # "last reading + change": a change to the shared function changes both.
    assert train.walk_forward(rows, features.FEATURES, 1.0, [day])[day] == 99.0
    assert forecasting.temperature_for_rows(model, rows.loc[[day]])[day] == 99.0


def test_a_model_that_knows_the_change_gives_back_the_true_temperature():
    # forecasting.temperature() must be the exact reverse of train.change(). If the
    # model's change is the true change of every day, the forecast is the label.
    rows = fake_rows(5)

    class TrueChange:
        def predict(self, x):
            return train.change(rows).to_numpy()

    forecast = forecasting.temperature(TrueChange(), rows[features.FEATURES], rows["water_last"])

    assert list(forecast) == pytest.approx(list(rows[features.LABEL]))


def test_a_registered_model_gets_its_columns_from_its_signature_and_the_month_from_the_date():
    # The winter policy as it comes back from the registry (mlflow.pyfunc): the ten
    # features and the month of the day that is forecast, which is not in the table.
    columns = features.FEATURES + [winter_policy.MONTH_COLUMN]
    model = Registered(0.1, columns)
    rows = fake_rows(3, start="2024-11-29")  # forecast days 30.11, 01.12, 02.12

    forecast = forecasting.temperature_for_rows(model, rows)

    assert list(model.given.columns) == columns
    assert model.given[winter_policy.MONTH_COLUMN].tolist() == [11, 12, 12]
    assert np.allclose(forecast, rows["water_last"] + 0.1)
    assert forecast.index.equals(rows.index)
    # The table itself is not changed: the month is added to a copy.
    assert winter_policy.MONTH_COLUMN not in rows.columns


def test_rows_that_lost_their_dates_are_refused_for_the_winter_policy():
    # July rows after reset_index: the month would be read as January (winter). Stop.
    model = Registered(0.1, features.FEATURES + [winter_policy.MONTH_COLUMN])
    rows = fake_rows(2, start="2024-07-10").reset_index(drop=True)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        forecasting.temperature_for_rows(model, rows)


def test_an_old_registered_model_gets_no_month():
    # Versions 1-8: the ten features only. The month must not be handed to them.
    model = Registered(0.0, features.FEATURES)
    forecasting.temperature_for_rows(model, fake_rows(3))
    assert list(model.given.columns) == features.FEATURES


def test_a_model_without_a_signature_is_refused():
    # Without its columns the model could get the wrong ones: stop instead of guessing.
    with pytest.raises(ValueError, match="no signature"):
        forecasting.temperature_for_rows(Registered(0.0, None), fake_rows(3))


def test_a_model_that_gives_one_change_for_several_days_is_an_error():
    class OneAnswer:
        def predict(self, x):
            return np.array([-0.3])  # one number, whatever the number of days

    # numpy would add it to both days without an error (second review of 21.12.2026).
    with pytest.raises(ValueError, match="changes for"):
        forecasting.temperature(OneAnswer(), np.zeros((2, 3)), water_last=[15.0, 20.0])
