"""The winter policy: which model forecasts which day (MS3 editorial point A2).

From December to February (by the day that is forecast, tomorrow) the water-only
model is used, on all other days the full model with the weather. Question 7 of
experiments.py chose this on the validation year (option B), with a rule that was
committed before it was run (commit d154013, 19.12.2026).

This one file has two users, so that the tested forecast and the served forecast are
the same code (no training-serving skew):

- the training pipeline (train.py): the walk-forward test of the policy, and
- the registered model in MLflow: this file is saved INSIDE the model ("models from
  code"), and the class WinterPolicy at the end answers when the model is loaded.

Because the file travels with the model, it imports nothing from this project: the
registered model loads with MLflow, scikit-learn and pandas only (checked in
tests/test_winter_policy.py with the lakegeneva package blocked).
"""
# Why one MLflow model with both parts, and not two registered models: promotion and
# rollback move one alias, so the full model and the winter model always change
# together. Two registered models with two aliases could get out of step, for example
# if the second alias move failed.
# Why a code file and not a class of this project in a pickle: MLflow 3 saves plain
# scikit-learn models as model.skops, and skops refuses to load unknown classes. A
# pickle would keep only the NAME of a class, so an old version could not be loaded
# once the class moved. The code file is copied into each version, so every version
# keeps the code it was trained with.

from importlib.metadata import version  # the installed version of a package (for the model's requirements)

import numpy as np  # yes/no per row, and choosing between the two answers
import pandas as pd  # the dates of the rows

# The winter months, by the day that is forecast (tomorrow, D+1): December to
# February, as the MS3 editors wrote it (point A2). Not tuned on the data; question 7
# uses the same three months (tests check that both lists agree).
WINTER_MONTHS = (12, 1, 2)
# The input column with the month of the day that is forecast. The model gets it as
# an explicit column, not from the dates of the table: MLflow checks every input
# against the model's signature, and the dates (the table's index) are not part of it.
MONTH_COLUMN = "forecast_month"
# The packages the registered model needs, at the versions installed when it was
# trained (read from the environment, so they always match uv.lock). Written out by
# hand because MLflow's own guess also listed the dev tools (pytest, ruff), found in a
# test on 19.12.2026.
REQUIRED_PACKAGES = ("mlflow", "scikit-learn", "skops", "pandas", "numpy")


def forecast_month(days: pd.DatetimeIndex) -> np.ndarray:
    """The month (1-12) of the day that is forecast, for each issue day: the month of D+1.

    days: the dates of the rows (the index of the feature table), a DatetimeIndex.
    """
    # Only real dates. Rows that lost their dates (reset_index) have the numbers 0, 1, 2 ...
    # as index, and pandas would read them as moments of 1 January 1970: two July rows
    # became month 1, and the winter model would have answered in the summer, without
    # any error (found in a review on 19.12.2026). A missing date (NaT) gave a nonsense
    # number. Both are refused here. No rows at all is fine (no month to get wrong).
    if len(days) and not isinstance(days, pd.DatetimeIndex):
        raise ValueError(f"forecast_month() needs the dates of the rows (a DatetimeIndex), not {type(days).__name__}")
    if len(days) and days.hasnans:
        raise ValueError("forecast_month() got a missing date (NaT)")
    # The forecast made on 30 November is for 1 December: a winter day.
    return np.asarray((pd.DatetimeIndex(days) + pd.Timedelta(days=1)).month, dtype="int64")


def check_months(month: pd.Series | np.ndarray | list[int]) -> np.ndarray:
    """The months as whole numbers; an error for anything that is not a month 1-12."""
    # Each value is looked at on its own (dtype=object keeps them as they came). A plain
    # np.asarray([12, True, 5]) would first turn True into 1 (January) and the check
    # below could not see it any more (found in a review on 19.12.2026).
    values = np.asarray(month, dtype=object)
    # Only whole numbers: a missing value (NaN), a decimal (2.5) or a yes/no (True,
    # which Python would count as 1) means that something upstream is broken. Failing
    # here is safer than quietly treating such a day as a summer day (fail-closed).
    # bool is checked first because Python counts True and False as whole numbers too.
    whole = [isinstance(m, (int, np.integer)) and not isinstance(m, (bool, np.bool_)) for m in values.ravel()]
    if values.ndim != 1 or not all(whole) or not np.isin(values.astype("int64"), np.arange(1, 13)).all():
        raise ValueError(f"{MONTH_COLUMN} must be a whole month number 1-12 for every row")
    return values.astype("int64")


def in_winter(month: pd.Series | np.ndarray | list[int], winter_months: tuple[int, ...] = WINTER_MONTHS) -> np.ndarray:
    """Yes/no for each row: is the day that is forecast in a winter month?"""
    return np.isin(check_months(month), list(winter_months))


def choose(
    full_change: pd.Series | np.ndarray,
    winter_change: pd.Series | np.ndarray,
    month: pd.Series | np.ndarray | list[int],
    winter_months: tuple[int, ...] = WINTER_MONTHS,
) -> np.ndarray:
    """The policy: the winter model's answer in the winter months, the full model's on the other days.

    One answer of each model per row, in the same order as `month`: tomorrow's CHANGE
    (degC) in the registered model, or the forecast (last reading + change) in the
    walk-forward test of train.py. Both models add the same last reading, so choosing
    between the two forecasts is the same choice as between the two changes.
    """
    full, winter = np.asarray(full_change, dtype=float), np.asarray(winter_change, dtype=float)
    season = in_winter(month, winter_months)
    # One answer of each model and one month per row, all as plain lists of the same
    # length. Otherwise numpy would "broadcast": one winter answer would be copied to
    # every winter row without an error (found in a review on 19.12.2026).
    if not (full.ndim == winter.ndim == 1 and len(full) == len(winter) == len(season)):
        raise ValueError("choose() needs one full answer, one winter answer and one month per row")
    # np.where(condition, a, b): a where the condition is true, b where it is false.
    return np.where(season, winter, full)


def pip_requirements() -> list[str]:
    """The packages of the registered model with their installed versions, e.g. "mlflow==3.18.0"."""
    return [f"{package}=={version(package)}" for package in REQUIRED_PACKAGES]


# --- The registered model ------------------------------------------------------------
# MLflow is only in the dev group (the image of the feature pipeline has no MLflow), so
# the class exists only where MLflow is installed: in training, in the tests and
# wherever the model is loaded. The functions above work without it.
try:
    import mlflow
except ImportError:  # the Docker image of the feature pipeline
    mlflow = None

if mlflow is not None:

    class WinterPolicy(mlflow.pyfunc.PythonModel):
        """The registered model: two scikit-learn pipelines and the winter months; returns the change."""

        def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
            """Called once when MLflow loads the model: read the two pipelines and the months."""
            # The two pipelines are saved inside the model version as plain scikit-learn
            # models (track.py), so they load without any code of this project.
            self.full = mlflow.sklearn.load_model(context.artifacts["full"])
            self.winter = mlflow.sklearn.load_model(context.artifacts["winter"])
            # The months come from the model's own settings (model_config), so every
            # version keeps the months it was trained and tested with.
            self.winter_months = tuple(int(m) for m in context.model_config["winter_months"])

        def predict(
            self, context: mlflow.pyfunc.PythonModelContext, model_input: pd.DataFrame, params: dict | None = None
        ) -> np.ndarray:
            """Tomorrow's change (degC) for each row: the forecast is water_last plus this (forecasting.py)."""
            # Each pipeline takes exactly the columns it was trained on, by name and in
            # order (scikit-learn keeps them in feature_names_in_).
            full = self.full.predict(model_input[list(self.full.feature_names_in_)])
            winter = self.winter.predict(model_input[list(self.winter.feature_names_in_)])
            # The same function as in the walk-forward test of train.py.
            return choose(full, winter, model_input[MONTH_COLUMN].to_numpy(), self.winter_months)

    # MLflow runs this file under a name of its own when it saves or loads the model,
    # and set_model() tells it which object is the model. When the project imports the
    # file (train.py, tests), the name is lakegeneva.common.winter_policy, and nothing
    # is handed to MLflow: an import changes nothing in MLflow (a review on 19.12.2026
    # asked for that).
    if __name__ != "lakegeneva.common.winter_policy":
        mlflow.models.set_model(WinterPolicy())
