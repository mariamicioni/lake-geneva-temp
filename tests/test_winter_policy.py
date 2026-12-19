"""Tests for the winter policy (common/winter_policy.py): the months, the choice, and the saved model.

The last tests save the policy as an MLflow model in a temporary folder and load it in
a second Python process in which the lakegeneva package is blocked: the registered
model must not need this project's code (no tracking server, no internet).
"""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import json  # the second process prints its answers as JSON
import os  # the environment of the second process
import subprocess  # starts the second Python process
import sys  # sys.executable: the same Python (with MLflow) for the second process

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature

from lakegeneva.common import features, forecasting, winter_policy
from lakegeneva.training import experiments, train
from tests.test_train import fake_rows


@pytest.mark.parametrize(
    ("issue_day", "month", "winter"),
    [
        ("2024-11-29", 11, False),  # forecast for 30 November: not winter
        ("2024-11-30", 12, True),  # forecast for 1 December: winter
        ("2024-12-31", 1, True),  # forecast for 1 January: winter
        ("2024-02-28", 2, True),  # leap year: forecast for 29 February 2024, still winter
        ("2024-02-29", 3, False),  # forecast for 1 March 2024: not winter
        ("2025-02-27", 2, True),  # forecast for 28 February 2025: winter
        ("2025-02-28", 3, False),  # not a leap year: forecast for 1 March 2025, not winter
    ],
)
def test_the_month_is_the_month_of_the_day_that_is_forecast(issue_day, month, winter):
    days = pd.DatetimeIndex([issue_day])

    months = winter_policy.forecast_month(days)

    assert months.tolist() == [month]
    assert winter_policy.in_winter(months).tolist() == [winter]


def test_rows_without_their_dates_get_no_month():
    # Two July rows. With their dates: July. After reset_index the index is 0, 1, which
    # pandas would read as 1 January 1970: the winter model in the summer (review of
    # 19.12.2026). Refused instead, like a missing date and a plain list.
    rows = fake_rows(2, start="2024-07-10")
    assert winter_policy.forecast_month(rows.index).tolist() == [7, 7]
    for not_dates in (rows.reset_index(drop=True).index, pd.Index([0, 1]), ["2024-07-10", "2024-07-11"]):
        with pytest.raises(ValueError, match="DatetimeIndex"):
            winter_policy.forecast_month(not_dates)
    with pytest.raises(ValueError, match="missing date"):
        winter_policy.forecast_month(pd.DatetimeIndex(["2024-07-10", None]))
    # No rows at all: no month to get wrong.
    assert winter_policy.forecast_month(pd.Index([])).tolist() == []


@pytest.mark.parametrize("bad", [[0], [13], [np.nan], [2.5], [2.0], [True], ["12"], [None]])
def test_anything_that_is_not_a_whole_month_number_is_refused(bad):
    # NaN, decimals and yes/no values mean a broken input; True would count as 1
    # (January, a winter month) if it were let through.
    with pytest.raises(ValueError, match="whole month number"):
        winter_policy.in_winter(bad)


def test_a_yes_no_value_among_months_is_refused():
    # numpy would turn [12, True, 5] into [12, 1, 5] and True would become January
    # (a review on 19.12.2026). numpy's own yes/no values count too.
    for bad in ([12, True, 5], [12, np.True_, 5], np.array([True, False])):
        with pytest.raises(ValueError, match="whole month number"):
            winter_policy.check_months(bad)
    # Real month numbers in all usual forms still pass.
    assert winter_policy.check_months(pd.Series([12, 1, 5])).tolist() == [12, 1, 5]
    assert winter_policy.check_months(np.array([3], dtype="int32")).tolist() == [3]


def test_answers_and_months_of_different_lengths_are_refused():
    # Three full answers but one winter answer: numpy would copy the one winter answer
    # to every winter row without an error (a review on 19.12.2026).
    with pytest.raises(ValueError, match="one month per row"):
        winter_policy.choose([1.0, 2.0, 3.0], [10.0], [12, 1, 5])
    with pytest.raises(ValueError, match="one month per row"):
        winter_policy.choose([1.0, 2.0], [10.0, 20.0], [12, 1, 5])
    # A table of answers instead of one answer per row is refused too.
    with pytest.raises(ValueError, match="one month per row"):
        winter_policy.choose(np.ones((3, 1)), np.ones((3, 1)), [12, 1, 5])


def test_the_winter_answer_is_used_only_in_the_winter_months():
    full = np.array([1.0, 2.0, 3.0, 4.0])
    winter = np.array([10.0, 20.0, 30.0, 40.0])

    chosen = winter_policy.choose(full, winter, [11, 12, 2, 3])

    assert chosen.tolist() == [1.0, 20.0, 30.0, 4.0]


def test_the_months_are_the_months_of_question_7():
    # Question 7 chose the policy with these months; the served model must use the same.
    assert list(winter_policy.WINTER_MONTHS) == experiments.WINTER_MONTHS


def test_importing_the_file_hands_nothing_to_mlflow(tmp_path):
    # A review asked that training can import the shared function without touching
    # MLflow. In a fresh process: import the file, then check that no model was handed
    # to MLflow and that no tracking database was created.
    database = tmp_path / "mlflow.db"
    code = (
        "import mlflow.models.model as m\n"
        "import lakegeneva.common.winter_policy\n"
        "print(m.__mlflow_model__ is None)\n"
    )
    environment = os.environ | {"MLFLOW_TRACKING_URI": f"sqlite:///{database.as_posix()}"}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env=environment, check=True
    )

    assert result.stdout.strip().splitlines()[-1] == "True"
    assert not database.exists()


@pytest.fixture
def saved_policy(tmp_path):
    """The policy saved as an MLflow model in a folder, with its inputs and the answers it must give."""
    # November to January, so the inputs have winter and other days.
    rows = fake_rows(70, start="2024-11-01")
    full = train.train_final(rows, features.FEATURES, 1.0)
    winter = train.train_final(rows, features.WATER_FEATURES, 1.0)
    inputs = rows[features.FEATURES].assign(**{winter_policy.MONTH_COLUMN: winter_policy.forecast_month(rows.index)})
    expected = winter_policy.choose(
        full.predict(inputs[features.FEATURES]),
        winter.predict(inputs[features.WATER_FEATURES]),
        inputs[winter_policy.MONTH_COLUMN],
    )
    # The two pipelines as plain scikit-learn models, then the policy that holds them.
    parts = {}
    for name, model in (("full", full), ("winter", winter)):
        parts[name] = (tmp_path / name).as_posix()
        mlflow.sklearn.save_model(model, parts[name], pip_requirements=winter_policy.pip_requirements())
    path = tmp_path / "policy"
    mlflow.pyfunc.save_model(
        path=path.as_posix(),
        python_model=winter_policy.__file__,
        artifacts=parts,
        model_config={"winter_months": list(winter_policy.WINTER_MONTHS)},
        signature=infer_signature(inputs.head(3), pd.Series(expected[:3], name=forecasting.MODEL_OUTPUT)),
        input_example=inputs.head(3),
        pip_requirements=winter_policy.pip_requirements(),
    )
    inputs.to_parquet(tmp_path / "inputs.parquet")
    return path, tmp_path / "inputs.parquet", inputs, expected


def test_the_saved_policy_loads_and_answers_without_this_project(saved_policy):
    path, inputs_file, inputs, expected = saved_policy
    # A second process with the lakegeneva package blocked: any import of it fails.
    # -I: Python's isolated mode (no current folder, no PYTHONPATH on the path).
    code = (
        "import json, sys\n"
        "sys.modules['lakegeneva'] = None\n"
        "import mlflow, pandas as pd\n"
        "model = mlflow.pyfunc.load_model(sys.argv[1])\n"
        "print(json.dumps([float(x) for x in model.predict(pd.read_parquet(sys.argv[2]))]))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, path.as_posix(), inputs_file.as_posix()],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]

    answers = json.loads(result.stdout.strip().splitlines()[-1])

    # Exactly the answers of the two pipelines through choose(), on winter and other days.
    np.testing.assert_array_equal(answers, expected)
    assert winter_policy.in_winter(inputs[winter_policy.MONTH_COLUMN]).any()
    assert not winter_policy.in_winter(inputs[winter_policy.MONTH_COLUMN]).all()
    # The code file is inside the model, and the model needs only the listed packages.
    assert (path / "winter_policy.py").exists()
    requirements = (path / "requirements.txt").read_text()
    assert "pytest" not in requirements and "ruff" not in requirements
    for package in winter_policy.REQUIRED_PACKAGES:
        assert f"{package}==" in requirements


def test_the_saved_policy_refuses_rows_without_the_month(saved_policy):
    path, _, inputs, _ = saved_policy
    model = mlflow.pyfunc.load_model(path.as_posix())

    # Without the month the model cannot know the season: MLflow refuses the rows
    # (they do not match the model's signature) instead of guessing.
    with pytest.raises(Exception, match="(?i)schema|forecast_month"):
        model.predict(inputs.drop(columns=winter_policy.MONTH_COLUMN))
    # A month that is not 1-12 is refused by the model itself.
    wrong = inputs.head(2).assign(**{winter_policy.MONTH_COLUMN: np.array([0, 13], dtype="int64")})
    with pytest.raises(ValueError, match="whole month number"):
        model.predict(wrong)
