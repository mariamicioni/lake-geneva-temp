"""The settings of the training, the test and the gate: every period, limit and threshold in one file.

MS3 editorial point E2: before, these numbers were spread over baselines.py, train.py and
gate.py. Now a change of a setting is a change of this one file, so a reviewer sees it at
once. Every number still stands next to the reason why it was chosen. The scripts import
the names they use, for example:

    from lakegeneva.common.settings import TEST_END

A new number here changes the next training run, and maybe also the champion. So
tests/test_settings.py holds a second copy of all values: a change needs two edits and
cannot happen by accident.
"""
# What is not here, on purpose:
# - the winter months: in winter_policy.py. That file is stored inside the registered
#   model, so it may import nothing from this project.
# - the limits of the water and weather values and the 18:00 cutoff: in features.py, the
#   one definition of the features for all three pipelines.
# - the windows of the live monitoring: in monitoring/served.py, the only file that uses
#   them.
# - the questions of experiments.py (for example the training windows that it compares):
#   they belong to one experiment each, and the live system never reads them.

import numpy as np  # np.arange: the list of trend factors to try
import pandas as pd  # pd.Timestamp: the dates of the periods

# --- The periods ----------------------------------------------------------------
# All dates are issue days: the day on which the forecast is made, for the next day.
# The first day with all features: the validation days run from here to 19.01.2025.
VALIDATION_START = pd.Timestamp("2024-01-21")
# The test days (review point A1): the first year with all features (21.01.2024
# to 20.01.2025) is for validation, to choose the model settings in MS3, so it
# never counts for the target. Only the days from here on count, and on each of
# them the model is trained again on the earlier days whose label is already
# known at 18:00 (walk-forward). The day just before is not used: its label is
# the mean of the test day itself, and that day is not over at 18:00.
TEST_START = pd.Timestamp("2025-01-21")
# The last test day, frozen (MS3 editorial point B1): its forecast is for 29.11.2026.
# Before, every new day became one more test day, so the verdict could change only
# because of the days that are counted: the model of MS3 missed its two targets by just
# 0.0135 and 0.0219 degC. The rule for the date looks at no result: it is the last test
# day of the MS3 report (677 test days, data version data-2026-11-29). The days after it
# are a series of their own: they are shown with the same measures, but no target is
# judged on them.
TEST_END = pd.Timestamp("2026-11-28")
# October to January: the winter window that is reported next to the target, by the month
# of the day that is forecast (as in the proposal; it decides nothing). Not the same as
# the three months of the winter model, December to February: winter_policy.py.
OCT_JAN_MONTHS = (10, 11, 12, 1)

# --- The target -----------------------------------------------------------------
# Days on which tomorrow's mean differs by more than 0.8 °C from the last
# reading: the days where persistence fails (proposal, review point B3). The names of the
# result windows also contain this number ("test, change > 0.8"), as text.
BIG_CHANGE = 0.8
# Success criterion: at least 20 % lower MAE than the target baseline (below), on
# the same days.
TARGET_GAIN = 0.20
# The target baseline: chosen on the validation days, then frozen.
# Before, the target was 20 % below the STRONGER of the two baselines on each
# window's own test days. Then the choice could switch as new test days came in,
# and the target moved with it (MS2 editorial summary, point B1). Now the baseline
# and its trend factor were chosen ONCE, on the validation days only, on 20.11.2026,
# and frozen in commit 52c68e5 (24.11.2026):
# - the days: 21.01.2024 to 19.01.2025, every day with all features and a label
#   (365 days). 20.01.2025 is left out: its label is the mean of 21.01.2025, the
#   first test day (the same rule as train.known_at_18).
# - the factor: the one with the lowest MAE on a grid from -1 to +1 in steps of
#   0.005 (baselines.fit_trend_factor(); the MAE because the target is an MAE).
# Result: factor -0.075, MAE 0.4949 degC, against 0.5062 degC for plain persistence
# (factor 0) and 0.7459 degC for the factor 1/3 of the MS1 reviews. So this is the
# stronger baseline on the validation days, and it is the target baseline from now on.
# The factor is NEGATIVE: tomorrow tends to move a little AGAINST the 3-day trend
# ("mean-reverting persistence"). The gain over persistence is small (95 % interval
# -0.0245 to -0.0001 degC) and the factor was fitted on those same days, so this is no
# proof that it is better on new days. It is a fixed choice: the target never
# switches back to plain persistence, also when persistence is better on some test
# days. Plain persistence stays in every table, for comparison.
# `python src/lakegeneva/common/baselines.py` fits the factor again, as a check.
TREND_FACTOR = -0.075
# The factors that fit_trend_factor() tries: -1.000, -0.995, ..., +1.000 (0 included).
TREND_GRID = np.round(np.arange(-1, 1.0001, 0.005), 3)

# --- The 95 % intervals (bootstrap) ------------------------------------------------
# Blocks of 7 days, 2,000 new test sets, a fixed seed (the same interval on every run).
BLOCK_DAYS = 7
N_RESAMPLES = 2000
SEED = 0
# An interval needs at least 5 blocks (35 days). With fewer days the new test sets
# are almost all the same, and the interval looks far too sure (checked on
# 27.10.2026: 8 days gave a narrow interval that means nothing).
MIN_DAYS_BOOTSTRAP = 5 * BLOCK_DAYS

# --- The training -----------------------------------------------------------------
# The penalty strengths that are tried on the validation year (from weak to strong).
# The range is wide on purpose: on 14.11.2026 the best value of a first, shorter
# list (0.1 to 1,000) was its largest one, so the best value could lie beyond it.
ALPHAS = (0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)
# A validation day counts only if at least 90 earlier rows (about three months) can
# be used for training. The first days of the validation year have almost none.
MIN_TRAIN_ROWS = 90

# --- The gate ---------------------------------------------------------------------
# All numbers were fixed from principles and from data before the test period, never
# from a test day (17.11.2026; each one is explained next to it). The checks G1 to G6
# are explained in gate.py.
# G2: how much worse than the champion the validation MAE may be: about 1 % of the
# persistence MAE on the validation days (0.606 degC). With the same code and the same
# old data the validation MAE does not change at all, so any increase comes from a
# change in the code or in the old data. The rule that chose the winter model uses the
# same number (question 7 of experiments.py).
MAX_MAE_INCREASE = 0.005
# G3: how far the new model's forecast may be from the champion's on one day. A normal
# weekly retrain moves a forecast by 0.015 degC on average and by at most 0.113 degC
# (validation days, 17.11.2026). 0.3 is almost 3 times that largest move.
MAX_SHADOW_DIFFERENCE = 0.3
# G4: the largest change from the last reading to tomorrow's mean in the 365 rows whose
# label was known at 18:00 on the first test day (21.01.2024-19.01.2025; it happened on
# 29.06.2024). It is fixed here as a number: taken from all training rows, it would come
# from a test-day label (8.29 degC on 06.07.2025), so a test day would set the limit
# (found in the review of 17.11.2026). A bigger predicted change is a sign of a broken
# model, not a proof. The live forecast has the same limit: inference/predict.py publishes
# no forecast that is further away from the last reading.
MAX_CHANGE = 5.304583
# G3 and G4 look at the newest rows that have all features (with or without a label).
NEWEST_DAYS = 7
# G5: how old the newest row WITH A LABEL may be. Normal: on Monday morning (retrain.yml)
# it is Friday's row, 3 days old, because a label needs the whole next day. If the
# feature run of Sunday failed, it is Thursday's (4 days), while Saturday's row still
# passes the issue-day check (one day late). 5 gives one more day. Older means that the
# labels stopped coming although the features did not (review of 18.11.2026: with
# fresh features and no new label for 37 days, the gate still passed).
MAX_LABEL_AGE_DAYS = 5
# G6 has no number of its own: the winter MAE may be at most persistence's, the same
# rule that made option B eligible in question 7 of experiments.py (fixed and committed
# on 19.12.2026 before it was run). No tolerance: a model that is worse than "no
# change" in the winter should not be served there.
