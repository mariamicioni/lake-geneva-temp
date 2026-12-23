"""Tests for the one settings file: the values, and that the scripts have no numbers of their own (E2)."""

import ast  # reads Python code as data, without running it
from pathlib import Path  # the path of a script

import numpy as np
import pandas as pd
import pytest

from lakegeneva.common import baselines, settings
from lakegeneva.training import experiments, gate, train

# A second copy of every setting, on purpose: a changed number in settings.py turns this test
# red until it is changed here too. So nobody changes a setting by accident, and a reviewer
# sees the old and the new value in two places of the same diff.
VALUES = {
    "VALIDATION_START": pd.Timestamp("2024-01-21"),
    "TEST_START": pd.Timestamp("2025-01-21"),
    "TEST_END": pd.Timestamp("2026-11-28"),
    "OCT_JAN_MONTHS": (10, 11, 12, 1),
    "BIG_CHANGE": 0.8,
    "TARGET_GAIN": 0.20,
    "TREND_FACTOR": -0.075,
    "BLOCK_DAYS": 7,
    "N_RESAMPLES": 2000,
    "SEED": 0,
    "MIN_DAYS_BOOTSTRAP": 35,
    "ALPHAS": (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0),
    "MIN_TRAIN_ROWS": 90,
    "MAX_MAE_INCREASE": 0.005,
    "MAX_SHADOW_DIFFERENCE": 0.3,
    "MAX_CHANGE": 5.304583,
    "NEWEST_DAYS": 7,
    "MAX_LABEL_AGE_DAYS": 5,
}


def names_in_settings() -> set[str]:
    """The names of all settings: everything in settings.py that is written in capital letters."""
    return {name for name in vars(settings) if name.isupper()}


@pytest.mark.parametrize("name", VALUES)
def test_a_setting_has_its_known_value(name):
    value = getattr(settings, name)
    assert value == VALUES[name]
    # 0 == False and 7 == 7.0 in Python, so the type is checked too.
    assert type(value) is type(VALUES[name])


def test_the_grid_of_trend_factors_goes_from_minus_1_to_1_in_steps_of_0_005():
    grid = settings.TREND_GRID
    assert (len(grid), grid[0], grid[-1]) == (401, -1.0, 1.0)
    assert np.allclose(np.diff(grid), 0.005)
    # "No trend at all" (plain persistence) is one of the candidates.
    assert 0.0 in grid


def test_no_setting_is_left_out_here():
    # A new setting must get its line in VALUES (the grid has its own test above).
    assert names_in_settings() == set(VALUES) | {"TREND_GRID"}


@pytest.mark.parametrize("script", [baselines, train, gate], ids=["baselines", "train", "gate"])
def test_a_script_has_no_number_of_its_own(script):
    # The point of E2: no window, threshold or limit may be written into these three files
    # again. Checked: every line at the top level that gives a value to a name in capital
    # letters. Names of models, windows and checks (text) may stay there.
    code = ast.parse(Path(script.__file__).read_text(encoding="utf-8"))
    own = []
    for line in code.body:
        if isinstance(line, ast.Assign):
            names = [target.id for target in line.targets if isinstance(target, ast.Name)]
        elif isinstance(line, ast.AnnAssign) and isinstance(line.target, ast.Name):
            names = [line.target.id]
        else:
            continue
        numbers = [part for part in ast.walk(line) if isinstance(part, ast.Constant) and type(part.value) in (int, float)]
        dates = [part for part in ast.walk(line) if isinstance(part, ast.Attribute) and part.attr == "Timestamp"]
        own += [name for name in names if name.isupper() and (numbers or dates)]
    assert own == []


@pytest.mark.parametrize("script", [baselines, train, experiments], ids=["baselines", "train", "experiments"])
def test_the_months_october_to_january_are_written_only_in_the_settings(script):
    # They stood in four places before (deep reviews of 22.12.2026). The test above cannot see
    # them, because they were written inside functions and not at the top of a file.
    code = ast.parse(Path(script.__file__).read_text(encoding="utf-8"))
    lists = [part for part in ast.walk(code) if isinstance(part, (ast.List, ast.Tuple, ast.Set))]
    numbers = [{item.value for item in part.elts if isinstance(item, ast.Constant)} for part in lists]
    assert set(settings.OCT_JAN_MONTHS) not in numbers


def test_every_setting_is_used_and_is_the_same_everywhere():
    # Each setting is imported by at least one of the three scripts (no number that nobody
    # reads), and a script that has the name has this value and not another one.
    for name in names_in_settings():
        users = [script for script in (baselines, train, gate) if hasattr(script, name)]
        assert users, f"nobody uses {name}"
        assert all(getattr(script, name) is getattr(settings, name) for script in users), name
    # The rule that chose the winter model has the tolerance of gate check G2.
    assert experiments.WINTER_TOLERANCE is settings.MAX_MAE_INCREASE
    assert experiments.OCT_JAN_MONTHS is settings.OCT_JAN_MONTHS
