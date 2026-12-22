"""From the model's answer to the forecast: the last reading plus the predicted change.

The model does not predict tomorrow's temperature itself. It predicts tomorrow's
CHANGE: tomorrow's mean minus the last reading before 18:00 (train.change). To get a
temperature, the last reading must be added again. This file is the only place where
that step is made. It has two users:

- the walk-forward test of the training pipeline (train.walk_forward), and
- the live forecast (inference/predict.py), on the model it loads from the MLflow registry.
"""
# Why one shared file: training-serving skew. Before, "last reading + change" was one
# line inside train.walk_forward, and the registered model
# (models:/lake-geneva-temp@champion) returns only the change, about -0.3 degC. The
# live forecast would have had to write the step a second time by hand (found in a
# review on 15.11.2026). Two copies of one step can drift apart: for example, one
# copy adds today's mean instead of the last reading. Then the live forecast is not
# the forecast that was tested, and no test sees it. With one function, the tested
# forecast and the live forecast are the same code.
#
# Why a function, and not a model that returns the temperature itself:
# 1. All registered versions mean the same thing. Versions 1 and 2 return the change.
#    If newer versions returned the temperature, the alias "champion" could point at
#    either kind (the gate can keep an old version), and the live code would have to
#    know which. A wrong guess is wrong by a whole water temperature, without any
#    error message. This function works with every version, also the old ones.
# 2. A model that adds the last reading itself would need a class of this project.
#    MLflow saves a scikit-learn model as a file (version 6 as model.skops; older
#    MLflow used pickle), and both keep only the NAME of a class, not its code. So
#    loading such a model would need this project's code anyway, and an old version
#    could not be loaded any more after the class is renamed or moved. Since
#    19.12.2026 the registered model is the winter policy (common/winter_policy.py):
#    its code file is saved inside each version, so it still loads without our
#    package, and it still returns the change, like versions 1 to 8.
# 3. train.walk_forward trains hundreds of models on plain arrays, because that is
#    fast. A function can be called on arrays directly.
# The weak point of a function: model.predict() alone still gives the change. Three
# things protect against using it as a temperature: the MLflow signature of the
# model names its output MODEL_OUTPUT (track.log_run), the run parameter "target"
# says what the model predicts, and tests/test_track.py loads the champion the way
# the live forecast does and checks that the result is a temperature.

from typing import Protocol  # type hint: "anything that has these methods"

import numpy as np  # arrays: the last readings and the predicted changes
import pandas as pd  # the feature table, and the forecasts with their dates

from lakegeneva.common import winter_policy  # the month column that the winter policy needs

# The name of the model's output in MLflow (the "signature" of the model: its input
# columns and its output). With this name the model page itself says that the number
# is a change in degC, not a temperature.
MODEL_OUTPUT = "change_degC"


class Predictor(Protocol):
    """Anything with predict(): the scikit-learn pipeline of train.make_model(), or a small fake in a test."""

    # A Protocol only describes what the functions below use (review of 27.11.2026: the
    # hint "Pipeline" was narrower than the code, which works with any such model).
    # The "/" makes x positional only: the functions below call predict(x), and
    # scikit-learn names this argument X, so predict(x=...) would not work there.
    def predict(self, x: pd.DataFrame | np.ndarray, /) -> np.ndarray: ...


class TablePredictor(Predictor, Protocol):
    """A Predictor that was trained on a table: scikit-learn then keeps its column names in feature_names_in_."""

    # A property: the functions only read the names, and scikit-learn sets them itself
    # when the model is trained (review of 28.11.2026: a plain attribute would also allow writing).
    @property
    def feature_names_in_(self) -> np.ndarray: ...


class RegisteredPredictor(Predictor, Protocol):
    """A model loaded with mlflow.pyfunc.load_model: its input columns are in its signature (metadata)."""

    # The registry is read with mlflow.pyfunc since 19.12.2026, for the old versions
    # (scikit-learn pipelines) and the winter policy alike. Such a model has no
    # feature_names_in_; MLflow keeps the input columns in the model's signature.
    @property
    def metadata(self) -> object: ...


def input_columns(model: TablePredictor | RegisteredPredictor) -> list[str]:
    """The input columns of a model in its order: from scikit-learn, or from its MLflow signature."""
    # getattr(..., None): None if the model has no such attribute (a model from MLflow).
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        return [str(name) for name in names]
    schema = model.metadata.get_input_schema()
    # Without a signature the model cannot say which columns it needs, and guessing
    # could hand it the wrong ones: stop instead (every version since 15.11.2026 has one).
    if schema is None:
        raise ValueError("the model has no signature, so its input columns are unknown")
    return list(schema.input_names())


def inputs_for(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The columns a model needs, in its order, from rows of the feature table; the month is added if it is one of them."""
    # The month of the day that is forecast is not stored in the feature table (the
    # table and its DVC versions stay as they are). It comes from the date of the row,
    # by the same function as in training (common/winter_policy.py).
    if winter_policy.MONTH_COLUMN in columns:
        rows = rows.assign(**{winter_policy.MONTH_COLUMN: winter_policy.forecast_month(rows.index)})
    return rows[columns]


def temperature(
    model: Predictor, x: pd.DataFrame | np.ndarray, water_last: pd.Series | np.ndarray | list[float]
) -> np.ndarray:
    """Tomorrow's mean water temperature (°C): the last reading plus the change the model predicts.

    model: a trained model of train.make_model(); model.predict(x) gives the change.
    x: the feature rows, one row per day, with the columns the model was trained on
    (a table or a plain array).
    water_last: the last reading before 18:00 of the same days, in the same order.
    """
    # The reverse of train.change(): there, change = label - water_last; here,
    # forecast = water_last + predicted change.
    # np.asarray(..., dtype=float) makes a plain array of numbers out of whatever came
    # in (an array, a column of a table or a list), so the sum is one number per row.
    # The answer of a model loaded from MLflow is made a plain array too.
    last = np.asarray(water_last, dtype=float)
    change = np.asarray(model.predict(x), dtype=float)
    # Exactly one change per day (second review of 21.12.2026): numpy would otherwise
    # "broadcast" a single answer to every day without an error, and a wrong model
    # would look like a working one with the same change on all days.
    if change.shape != last.shape:
        raise ValueError(f"the model gave {change.shape} changes for {last.shape} last readings")
    return last + change


def temperature_for_rows(model: TablePredictor | RegisteredPredictor, rows: pd.DataFrame) -> pd.Series:
    """The forecast for rows of the feature table, one per day: what the live forecast calls.

    model: a model that was trained on a table (train.train_final), or a version loaded
    from the MLflow registry (mlflow.pyfunc), for example the champion.
    rows: rows of the feature table. Columns that the model does not use are ignored.
    """
    # A model knows the names and the order of its columns (scikit-learn keeps them in
    # feature_names_in_, MLflow in the signature). Taking exactly these columns in this
    # order means that the live forecast cannot hand the model other columns than in
    # training (this would be training-serving skew again). The winter policy also
    # needs the month of the forecast day, added here from the dates (inputs_for). A
    # model that was trained on plain arrays (inside train.walk_forward) has no names:
    # for it, use temperature() above.
    values = temperature(model, inputs_for(rows, input_columns(model)), rows["water_last"])
    # The same form as the result of train.walk_forward: one forecast per date.
    return pd.Series(values, index=rows.index, name="forecast")
