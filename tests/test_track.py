"""Tests for the MLflow tracking and the model registry. Everything stays in a temporary folder."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
# MLflow writes to a small database in tmp_path here, never to DagsHub.
import datetime as dt

import mlflow
import numpy as np
import pandas as pd
import pytest

from lakegeneva.common import feature_store, forecasting, winter_policy  # the read path; the shared step from the change to the temperature; the winter switch
from lakegeneva.common.features import LABEL  # the column with tomorrow's mean (the truth)
from lakegeneva.monitoring import unseen  # the weekly score of the previous champion (B2)
from lakegeneva.training import gate, track, train
from tests.test_train import fake_rows


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """MLflow with its own empty database and folder, for one test."""
    monkeypatch.chdir(tmp_path)  # model files go to tmp_path/mlruns
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


# A proven data version, as after `dvc pull` on GitHub: the DVC list confirms the table
# and a commit gives it back.
PROVEN = {"data_md5": "ab12cd.dir", "data_commit": "a" * 40, "data_tag": "none", "data_matches_dvc": "yes"}


def fake_lake(n_days: int, start: str) -> pd.DataFrame:
    """fake_rows, but tomorrow's change also follows the water's own 3-day trend."""
    table = fake_rows(n_days, start=start)
    # In fake_rows only the wind moves the water. Here the water's own trend carries half
    # of the change too, so the water-only model (the winter part of the policy) learns
    # something: the validation days of these tables are all in the winter, and a
    # water-only model that learns nothing would rightly fail G1. The wind half stays,
    # so the two parts give different answers and a mix-up of the two can be seen.
    table[LABEL] += 0.5 * table["water_trend_3d"]
    return table


def weather_hurts_in_winter(n_days: int = 250, start: str = "2024-07-01") -> pd.DataFrame:
    """A fake lake like the real one in MS3: the wind moves the water, but not in the winter."""
    table = fake_rows(n_days, start=start)
    # Outside the winter tomorrow's change is the south-west wind. In the winter (by the
    # forecast day) the lake is mixed: it changes only a little, with its own trend, and
    # the wind does nothing. A model trained on all rows keeps the wind in the winter.
    winter = winter_policy.in_winter(winter_policy.forecast_month(table.index))
    change = np.where(winter, 0.1 * table["water_trend_3d"], 1.0 * table["wind_sw_fc_d1"])
    table[LABEL] = table["water_last"] + change
    return table


def train_on(table: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, tmp_path) -> tuple:
    """train.run() on a fake table, made like the real one, with small settings."""
    monkeypatch.setattr(train, "MIN_TRAIN_ROWS", 20)
    monkeypatch.setattr(train, "ALPHAS", (0.1, 100.0))
    # Like the real table: the newest two days have all features but no label yet.
    table.iloc[-2:, table.columns.get_loc(LABEL)] = np.nan
    # Like the real table: the readings before 18:00 of each day, all complete here, so
    # the newest day is the issue day D (features.issue_day).
    table["n_readings_d0"] = 108
    # "Now" for the freshness check G5: the evening of the newest row, after 18:00 (Swiss
    # time), as in a real run (the fake table is from 2024/2025, so the real clock would
    # make it look old).
    monkeypatch.setattr(gate, "now", lambda: newest_evening(table))
    # The table as a file, read through the feature store like in train.py, so the run
    # names the md5 of the table it read. tmp_path has no DVC list, so the version
    # comes out "unknown"; the tests use it as proven, like a run on GitHub after
    # dvc pull (test_an_unproven_data_version_is_logged_but_not_registered: unknown).
    path = tmp_path / "features.parquet"
    table.to_parquet(path)
    _, data = feature_store.load_features(path=path)
    data = data | PROVEN
    return train.run(table), train.model_rows(table), data, table


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """train.run() on a small fake table across TEST_START (01.12.2024 to 10.03.2025): winter and the first days of March."""
    return train_on(fake_lake(100, start="2024-12-01"), monkeypatch, tmp_path)


def newest_evening(table: pd.DataFrame, days_later: int = 0) -> dt.datetime:
    """19:30 UTC (after the 18:00 cutoff in Switzerland) on the newest day of the table, plus `days_later`."""
    day = table.index.max().date() + dt.timedelta(days=days_later)
    return dt.datetime.combine(day, dt.time(19, 30), tzinfo=dt.UTC)


def two_targets(all_days: float, big_change: float) -> pd.DataFrame:
    """An evaluation table with the model's MAE in both windows; targets 0.42 and 1.54."""
    return pd.DataFrame(
        {"model": [all_days, big_change], "target": [0.42, 1.54]},
        index=["test, all year", "test, change > 0.8"],
    )


def test_target_is_met_only_when_both_targets_are_met():
    assert track.meets_target(two_targets(0.40, 1.50))
    # The mixed results: one target met, the other missed. Neither counts as met.
    assert not track.meets_target(two_targets(0.40, 1.60))  # good overall, misses the big-change days
    assert not track.meets_target(two_targets(0.44, 1.50))  # good on big-change days, misses overall
    assert not track.meets_target(two_targets(0.44, 1.60))


def test_target_is_not_met_when_a_window_was_not_tested():
    # Only the all-days row: the big-change target cannot be judged, so it is not met.
    only_all_days = pd.DataFrame({"model": [0.40], "target": [0.42]}, index=["test, all year"])
    assert not track.meets_target(only_all_days)
    # A window without an MAE (no big-change test days) is not met either.
    assert not track.meets_target(two_targets(0.40, float("nan")))


def test_flat_metrics_names_every_number_and_skips_empty_ones():
    evaluation = pd.DataFrame(
        {"days": [100, 5], "events": [np.nan, 3], "model": [0.4, 1.2], "ci_high": [-0.1, np.nan]},
        index=["test, all year", "test, change > 0.8"],
    )

    metrics = track.flat_metrics(evaluation)

    assert metrics == {
        "test_days": 100,
        "test_mae": 0.4,
        "test_ci_high": -0.1,
        "big_change_days": 5,
        "big_change_events": 3,  # runs of consecutive big-change days (review point B3)
        "big_change_mae": 1.2,
    }


def test_the_days_after_the_test_have_their_own_metric_names():
    # They must never be mixed up with the test metrics of a run (MS3 editorial point B1).
    evaluation = pd.DataFrame({"days": [677, 20], "model": [0.43, 0.2]}, index=["test, all year", "after the test"])

    metrics = track.flat_metrics(evaluation)

    assert metrics == {"test_days": 677, "test_mae": 0.43, "after_test_days": 20, "after_test_mae": 0.2}


def test_the_saved_forecasts_say_which_days_belong_to_the_test():
    # 28.11.2026 is the last test day; the error of the "test" lines is the logged test error.
    days = pd.DatetimeIndex(["2026-11-27", "2026-11-28", "2026-11-29"])
    rows = pd.DataFrame({"water_last": [9.0, 9.1, 9.2], "label_water_mean_d1": [9.1, 9.2, 9.3]}, index=days)

    table = track.forecast_table(pd.Series([9.0, 9.0, 9.0], index=days, name="forecast"), rows)

    assert list(table["period"]) == ["test", "test", "after the test"]
    assert list(table.columns) == ["forecast", "water_last", "label_water_mean_d1", "period"]


def test_a_run_logs_three_runs_and_registers_the_winter_policy(local_mlflow, trained):
    results, rows, data, table = trained

    track.track(results, rows, data, table)

    runs = mlflow.search_runs(experiment_names=[track.EXPERIMENT])
    assert sorted(runs["tags.mlflow.runName"]) == ["full", "water_only", "winter_policy"]
    # The code version, the data version and the test result are in every run.
    assert (runs["params.git_commit"] != "").all()
    assert (runs["params.data_md5"] != "").all()
    # The frozen test period too: runs with the same two days can be compared.
    assert set(runs["params.test_first"]) == {"2025-01-21"} and set(runs["params.test_last"]) == {"2026-11-28"}
    for name, result in results.items():
        run = runs[runs["tags.mlflow.runName"] == name].iloc[0]
        assert run["metrics.test_mae"] == pytest.approx(result["evaluation"].loc["test, all year", "model"])
    # The policy's run names its two alphas, its winter model and its months.
    policy = runs[runs["tags.mlflow.runName"] == train.POLICY].iloc[0]
    assert float(policy["params.alpha_full"]) == results["full"]["alpha"]
    assert float(policy["params.alpha_winter"]) == results["water_only"]["alpha"]
    assert policy["params.winter_model"] == "water_only"
    # The months are the model's config (inside the model); MLflow logs them as a param too.
    assert policy["params.winter_months"] == "[12, 1, 2]"
    # Only the policy is registered: one version, made from the policy's run.
    versions = local_mlflow.search_model_versions(f"name='{track.MODEL_NAME}'")
    assert len(versions) == 1
    assert versions[0].run_id == policy["run_id"]


def test_an_unproven_data_version_is_logged_but_not_registered(local_mlflow, trained):
    results, rows, data, table = trained
    # The table cannot be matched to a DVC version (no DVC list on this computer).
    unproven = data | {"data_md5": "unknown", "data_commit": "unknown", "data_tag": "unknown", "data_matches_dvc": "unknown"}

    decision = track.track(results, rows, unproven, table)

    # All three runs are logged, with the data version as it is ...
    runs = mlflow.search_runs(experiment_names=[track.EXPERIMENT])
    assert len(runs) == 3
    assert set(runs["params.data_matches_dvc"]) == {"unknown"}
    # ... but no model is registered, so no registered model points to an unknown version.
    assert local_mlflow.search_model_versions(f"name='{track.MODEL_NAME}'") == []
    assert decision["version"] is None and not decision["promoted"]
    assert "data version not proven" in decision["error"]


def test_the_champion_is_the_winter_policy_and_loads_back(local_mlflow, trained):
    results, rows, data, table = trained

    # The first run: no champion yet, and the fake data is easy to learn, so the policy
    # passes the gate and becomes the champion.
    decision = track.track(results, rows, data, table)
    assert decision["promoted"], decision

    loaded = mlflow.pyfunc.load_model(f"models:/{track.MODEL_NAME}@{track.CHAMPION}")
    # Every row: December to February (the water-only model answers) and March (the full one).
    x = forecasting.inputs_for(rows, forecasting.input_columns(loaded))
    month = x[winter_policy.MONTH_COLUMN]
    assert set(month) == {12, 1, 2, 3}
    parts = results[train.POLICY]["model"]
    full = parts["full"].predict(rows[train.FEATURES_FULL])
    winter = parts["winter"].predict(rows[train.FEATURE_SETS["water_only"]])
    assert not np.allclose(full, winter)  # the two parts differ, so a mix-up would show
    # The live forecast will load exactly this model: in the winter the winter part's
    # answer, otherwise the full part's (the same choice as in the walk-forward test).
    answers = np.asarray(loaded.predict(x))
    assert np.allclose(answers, winter_policy.choose(full, winter, month))
    assert np.allclose(answers[month == 3], full[month == 3])
    assert np.allclose(answers[month != 3], winter[month != 3])
    # Both parts are inside the one version, with their columns ...
    policy = loaded.unwrap_python_model()
    assert list(policy.full.feature_names_in_) == train.FEATURES_FULL
    assert list(policy.winter.feature_names_in_) == train.FEATURE_SETS["water_only"]
    assert policy.winter_months == winter_policy.WINTER_MONTHS
    # ... and both learned from every row with a label, not only from a part of them
    # (review of 01.12.2026: train.run() handing only the validation rows to
    # train_final() passed every test). The scaler counts the rows it saw.
    assert policy.full.named_steps["standardscaler"].n_samples_seen_ == len(rows)
    assert policy.winter.named_steps["standardscaler"].n_samples_seen_ == len(rows)


def test_the_champion_loaded_like_in_ms4_gives_a_temperature_not_a_change(local_mlflow, trained):
    results, rows, data, table = trained
    track.track(results, rows, data, table)

    # How the live forecast (MS4) will get its model: by the alias "champion" from the
    # registry. Then the shared function on the newest rows of the feature table.
    champion = mlflow.pyfunc.load_model(f"models:/{track.MODEL_NAME}@{track.CHAMPION}")
    # The newest rows WITH a label, so that the forecast can be compared with the truth:
    # the last days of February (winter) and the first days of March.
    labelled = rows.tail(12)
    forecast = forecasting.temperature_for_rows(champion, labelled)

    # The model's own answer is tomorrow's CHANGE: small numbers around 0, far away
    # from a water temperature (the fake last readings are between 8 and 21 degC).
    change = np.asarray(champion.predict(forecasting.inputs_for(labelled, forecasting.input_columns(champion))))
    truth = labelled[LABEL]
    assert np.abs(change).max() < 3
    assert np.abs(change - truth).min() > 5
    # The shared function gives a TEMPERATURE: within 1.5 degC of the true mean of
    # tomorrow (the water-only part cannot see the wind half of the fake change). These
    # rows were in the training data, so this says nothing about how good the model
    # is. It only shows that the number is a temperature.
    assert (forecast - truth).abs().max() < 1.5
    # It is the last reading plus that change, one forecast per date ...
    assert np.allclose(forecast, labelled["water_last"] + change)
    assert forecast.index.equals(labelled.index)
    # ... and the same forecast as from the two parts before they were stored in MLflow.
    parts = results[train.POLICY]["model"]
    by_parts = train.policy_forecast(
        forecasting.temperature_for_rows(parts["full"], labelled),
        forecasting.temperature_for_rows(parts["winter"], labelled),
    )
    assert np.allclose(forecast, by_parts)


def test_the_registered_model_says_that_its_output_is_a_change(local_mlflow, trained):
    results, rows, data, table = trained
    track.track(results, rows, data, table)

    # The signature is what the model page in MLflow shows: the input columns and the
    # output. get_model_info reads it without loading the model.
    signature = mlflow.models.get_model_info(f"models:/{track.MODEL_NAME}@{track.CHAMPION}").signature

    # The output has a name that says it is a change in degC. Before, it had no name,
    # and a reader could take the number for the temperature.
    assert signature.outputs.input_names() == [forecasting.MODEL_OUTPUT]
    assert "change" in forecasting.MODEL_OUTPUT
    # The inputs are the ten feature columns in the order of training, and the month of
    # the forecast day that switches to the winter part (whole numbers 1-12).
    assert signature.inputs.input_names() == train.FEATURES_FULL + [winter_policy.MONTH_COLUMN]
    month = signature.inputs.inputs[-1]
    assert month.type == mlflow.types.DataType.long


def test_the_first_run_skips_the_champion_checks_and_the_second_compares(local_mlflow, trained):
    results, rows, data, table = trained

    first = track.track(results, rows, data, table)
    second = track.track(results, rows, data, table)

    # Version 1: no champion yet, so G2 and G3 are skipped; G1 and G4 ran.
    assert first["checks"]["g2_validation_vs_champion"].startswith("skipped")
    assert first["checks"]["g3_shadow_vs_champion"].startswith("skipped")
    assert first["checks"]["g1_validation_vs_free_forecasts"].startswith("passed")
    # Version 2: the same code and data, so the same validation days (G2 can compare)
    # and the same forecasts as the champion (G3: no difference at all).
    assert second["checks"]["g2_validation_vs_champion"].startswith("passed")
    assert second["checks"]["g3_shadow_vs_champion"] == "passed: largest difference 0.000 degC on 7 days"
    assert second["promoted"]
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (2, "2")
    # Each check is a tag of the version, so the model page shows why it passed.
    tags = local_mlflow.get_model_version(track.MODEL_NAME, "2").tags
    assert tags["gate"] == "passed"
    assert tags["gate_g3_shadow_vs_champion"].startswith("passed")
    # The validation days and their fingerprint are logged with the run (for the next G2).
    runs = mlflow.search_runs(experiment_names=[track.EXPERIMENT])
    assert runs["params.validation_md5"].notna().all()
    assert runs["metrics.validation_mae_row3"].notna().all()
    # And the winter numbers of check G6, for every run (also the two parts).
    assert (runs["params.validation_winter_days"].astype(int) > 0).all()
    assert runs["metrics.validation_mae_winter"].notna().all()
    assert runs["metrics.validation_mae_winter_persistence"].notna().all()
    assert second["checks"]["g6_winter_vs_persistence"].startswith("passed")


def test_an_old_champion_without_the_winter_switch_is_still_compared(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    # Versions 1-8 on DagsHub are the full model alone (one scikit-learn pipeline, no
    # month column). Version 1 here is made the same way, with the code of before.
    with monkeypatch.context() as old_code:
        old_code.setattr(track, "SERVED", "full")
        first = track.track(results, rows, data, table)
    assert first["promoted"], first

    # It loads through mlflow.pyfunc like the new versions, needs no month, and gives
    # the same forecast as the pipeline before it was stored.
    old = track.champion_info()
    newest = gate.newest_rows(table)
    assert forecasting.input_columns(old["model"]) == train.FEATURES_FULL
    assert np.allclose(
        forecasting.temperature_for_rows(old["model"], newest),
        forecasting.temperature_for_rows(results["full"]["model"], newest),
    )

    second = track.track(results, rows, data, table)

    # The policy (version 2) was checked against version 1: no error, nothing skipped.
    assert second["error"] is None
    # G3 on the newest days, in March: the policy answers with its full part, the same
    # model as version 1, so there is no difference.
    assert second["checks"]["g3_shadow_vs_champion"] == "passed: largest difference 0.000 degC on 7 days"
    # G2 compares the SERVED forecasts on the same validation days. Every validation day
    # of this table is in the winter, where the water-only part cannot see the wind half
    # of the fake change: the policy is worse than version 1 here, so G2 says no.
    assert second["checks"]["g2_validation_vs_champion"].startswith("failed")
    assert not second["promoted"]


def test_a_full_model_that_loses_in_winter_is_stopped_by_g6(local_mlflow, monkeypatch, tmp_path):
    # The MS3 problem from start to end (editorial point A2): the full model alone, as
    # registered until 19.12.2026, on a lake where the wind does nothing in the winter.
    results, rows, data, table = train_on(weather_hurts_in_winter(), monkeypatch, tmp_path)
    monkeypatch.setattr(track, "SERVED", "full")

    decision = track.track(results, rows, data, table)

    # Over the whole validation year it beats both free forecasts (G1), and every other
    # check passes or is skipped (no champion yet) ...
    checks = decision["checks"]
    assert checks["g1_validation_vs_free_forecasts"].startswith("passed"), checks
    others = [name for name in gate.CHECKS if name not in ("g1_validation_vs_free_forecasts", "g6_winter_vs_persistence")]
    assert all(checks[name].startswith(("passed", "skipped")) for name in others), checks
    # ... but in the winter it is worse than "no change": G6 alone stops it.
    assert checks["g6_winter_vs_persistence"].startswith("failed"), checks
    assert not decision["promoted"]
    tags = local_mlflow.get_model_version(track.MODEL_NAME, decision["version"]).tags
    assert tags["gate"] == "failed"
    assert tags["gate_g6_winter_vs_persistence"].startswith("failed")
    # No champion was made.
    assert track.champion_version() is None


def test_a_model_that_fails_the_gate_does_not_take_the_alias(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1 passes and becomes the champion

    # The next run fails the shadow check (here: no difference at all is allowed any
    # more, a limit below 0). It is registered as version 2, but the alias stays.
    monkeypatch.setattr(gate, "MAX_SHADOW_DIFFERENCE", -1.0)
    decision = track.track(results, rows, data, table)

    assert not decision["promoted"]
    champion = local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION)
    assert champion.version in (1, "1")
    failed = local_mlflow.get_model_version(track.MODEL_NAME, "2")
    assert failed.tags["gate"] == "failed"
    assert failed.tags["gate_g3_shadow_vs_champion"].startswith("failed")


def test_a_champion_that_cannot_be_loaded_is_an_error_not_a_pass(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1 becomes the champion

    # The champion exists, but it cannot be read (e.g. DagsHub does not answer). This is
    # NOT the same as "no champion": the checks must not be skipped (fail-closed).
    def broken():
        raise ConnectionError("DagsHub does not answer")

    monkeypatch.setattr(track, "champion_info", broken)
    decision = track.track(results, rows, data, table)

    assert not decision["promoted"]
    assert "ConnectionError" in decision["error"]
    tags = local_mlflow.get_model_version(track.MODEL_NAME, "2").tags
    assert tags["gate"] == "error"
    # Read twice (at the start and once more before the score), failed both times.
    assert "could not be read (twice)" in decision["error"]
    # The weekly score could not read it either: "failed", and the run ends red.
    assert decision["monitoring"]["status"] == "failed"
    assert "could not be read" in decision["monitoring"]["error"]
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (1, "1")


def test_the_champion_is_loaded_by_the_version_whose_metrics_were_read(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1 becomes the champion

    # Remember which model address champion_info() loads.
    loaded = []
    real_load = mlflow.pyfunc.load_model
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: loaded.append(uri) or real_load(uri))

    champion = track.champion_info()

    # By the version number, not by "@champion": if the alias moved in between, the model
    # and the metrics would come from two different versions (review of 17.11.2026).
    assert loaded == [f"models:/{track.MODEL_NAME}/{champion['version']}"]


def test_a_rollback_while_the_gate_runs_is_not_undone(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1: champion
    track.track(results, rows, data, table)  # version 2: champion

    # While the gate of version 3 runs (after its checks against version 2), a person
    # rolls back to version 1 by hand.
    real_run_checks = gate.run_checks

    def checks_then_rollback(*args, **kwargs):
        checks = real_run_checks(*args, **kwargs)
        track.promote_by_hand("1")
        return checks

    monkeypatch.setattr(gate, "run_checks", checks_then_rollback)
    decision = track.track(results, rows, data, table)

    # Version 3 was checked against version 2, not against the champion of now: it must
    # not take the alias, or the retrain would undo the rollback (review of 18.11.2026).
    assert not decision["promoted"]
    assert "champion changed" in decision["error"]
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (1, "1")
    assert local_mlflow.get_model_version(track.MODEL_NAME, "3").tags["gate"] == "error"


def test_old_data_stops_the_promotion_but_not_the_logging(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    # 60 days later, without any new row: the table stopped growing.
    monkeypatch.setattr(gate, "now", lambda: newest_evening(table, days_later=60))

    decision = track.track(results, rows, data, table)

    # The run is logged and the version registered (old data can still be evaluated),
    # but it does not become the champion.
    assert not decision["promoted"]
    assert decision["checks"]["g5_fresh_data"].startswith("failed")
    assert len(mlflow.search_runs(experiment_names=[track.EXPERIMENT])) == 3


def test_a_person_can_promote_a_version_by_hand(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1: champion
    monkeypatch.setattr(gate, "MAX_SHADOW_DIFFERENCE", -1.0)
    track.track(results, rows, data, table)  # version 2: not promoted by the gate

    # A person checked version 2 and promotes it (when the gate could not decide).
    track.promote_by_hand("2")

    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (2, "2")
    # The tag says that a person decided, not the gate.
    assert local_mlflow.get_model_version(track.MODEL_NAME, "2").tags["gate"] == "promoted by hand"


# --- The promotion time (tag promoted_at_utc) for the once-per-week rule (review of 21.12.2026) ---


def promoted_time(client: mlflow.MlflowClient, number: str) -> str | None:
    return client.get_model_version(track.MODEL_NAME, number).tags.get(track.PROMOTED_AT)


def test_a_promotion_writes_its_time_and_a_refusal_does_not(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    before = dt.datetime.now(dt.UTC).replace(microsecond=0)
    track.track(results, rows, data, table)  # version 1: promoted by the gate
    stamp = dt.datetime.fromisoformat(promoted_time(local_mlflow, "1"))
    assert before <= stamp <= dt.datetime.now(dt.UTC) and stamp.tzinfo is not None
    monkeypatch.setattr(gate, "MAX_SHADOW_DIFFERENCE", -1.0)
    track.track(results, rows, data, table)  # version 2: refused by the gate
    assert promoted_time(local_mlflow, "2") is None
    # A person promotes version 2 by hand: that is a promotion too, with its own time.
    track.promote_by_hand("2")
    assert promoted_time(local_mlflow, "2") is not None


def test_a_failed_alias_move_leaves_no_promotion_time_and_the_week_check_trains(local_mlflow, trained, monkeypatch):
    from lakegeneva.training import week_check

    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1: champion
    # The champion was promoted last week (its time set back by 8 days).
    last_week = (dt.datetime.now(dt.UTC) - dt.timedelta(days=8)).isoformat(timespec="seconds")
    local_mlflow.set_model_version_tag(track.MODEL_NAME, "1", track.PROMOTED_AT, last_week)

    # Version 2 passes every check, but moving the alias fails (e.g. DagsHub drops the call).
    def no_alias(self: mlflow.MlflowClient, name: str, alias: str, number: str) -> None:
        raise OSError("DagsHub did not answer")

    monkeypatch.setattr(mlflow.MlflowClient, "set_registered_model_alias", no_alias)
    with pytest.raises(OSError, match="DagsHub did not answer"):
        track.track(results, rows, data, table)  # the run turns red

    # Version 2 says "passed" (the tag is written before the move) but has no time ...
    assert local_mlflow.get_model_version(track.MODEL_NAME, "2").tags["gate"] == "passed"
    assert promoted_time(local_mlflow, "2") is None
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (1, "1")
    # ... so the next automatic run trains again, read from the real (local) registry.
    needed, text = week_check.decide(dt.datetime.now(dt.UTC), week_check.champion_version)
    assert needed and "the champion v1 was not promoted in week" in text


class FlakyClient:
    """A fake MLflow client whose tag writes fail `failures` times, then work."""

    def __init__(self, failures: int) -> None:
        self.failures, self.calls, self.tags = failures, 0, {}

    def set_model_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise OSError("DagsHub did not answer")
        self.tags[(name, version, key)] = value


def test_the_promotion_time_is_tried_again_after_a_short_problem(monkeypatch):
    pauses = []
    monkeypatch.setattr(track.time, "sleep", pauses.append)
    client = FlakyClient(failures=2)
    track.stamp_promotion(client, "10")
    # Two failures, the third try works; a pause of 5 s before each new try.
    assert client.calls == 3 and pauses == [5, 5]
    assert dt.datetime.fromisoformat(client.tags[(track.MODEL_NAME, "10", track.PROMOTED_AT)]).tzinfo is not None


def test_a_promotion_time_that_cannot_be_saved_says_what_to_do(monkeypatch):
    monkeypatch.setattr(track.time, "sleep", lambda seconds: None)
    client = FlakyClient(failures=99)
    with pytest.raises(RuntimeError, match="moved to v8, but its promotion time could not be saved after 3 tries") as error:
        track.stamp_promotion(client, "8")
    assert "Promote v8 again (workflow promote.yml)" in str(error.value)
    assert client.calls == 3  # bounded: no endless retry


def test_a_rollback_whose_time_cannot_be_saved_turns_red_with_the_advice(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1: champion
    track.track(results, rows, data, table)  # version 2: champion
    monkeypatch.setattr(track.time, "sleep", lambda seconds: None)
    real_tag = mlflow.MlflowClient.set_model_version_tag

    def no_time(self: mlflow.MlflowClient, name: str, version: str, key: str, value: str) -> None:
        if key == track.PROMOTED_AT:
            raise OSError("DagsHub did not answer")
        real_tag(self, name, version, key, value)

    monkeypatch.setattr(mlflow.MlflowClient, "set_model_version_tag", no_time)
    # Codex's case: the rollback to v1 moves the alias, then DagsHub fails on the time.
    with pytest.raises(RuntimeError, match="Promote v1 again"):
        track.promote_by_hand("1")
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (1, "1")


# --- The weekly score of the previous champion (monitoring/unseen.py, MS3 editorial B2) ---


def served_run(local_mlflow: mlflow.MlflowClient, newest: bool = True) -> mlflow.entities.Run:
    """The newest (or oldest) logged run of the served winter policy."""
    runs = mlflow.search_runs(experiment_names=[track.EXPERIMENT], filter_string=f"tags.mlflow.runName = '{track.SERVED}'")
    run_id = runs.sort_values("start_time", ascending=not newest)["run_id"].iloc[0]
    return local_mlflow.get_run(run_id)


def test_the_first_version_has_no_previous_champion_and_stays_green(local_mlflow, trained):
    results, rows, data, table = trained

    first = track.track(results, rows, data, table)

    assert first["promoted"]
    assert first["monitoring"] == {"status": unseen.NO_CHAMPION, "error": None}
    run = served_run(local_mlflow)
    assert run.data.tags["monitoring"] == unseen.NO_CHAMPION
    assert run.data.params["prev_champion_version"] == "none"
    assert train.outcome(first) is None  # green


def test_the_previous_champion_is_scored_on_its_new_days_on_the_weekly_run(local_mlflow, monkeypatch, tmp_path):
    long = fake_lake(100, start="2024-12-01")
    short = long.iloc[:-7].copy()
    # Week 1: version 1 learns up to the newest labelled row of the shorter table.
    track.track(*train_on(short, monkeypatch, tmp_path))
    learned = local_mlflow.get_run(local_mlflow.get_model_version(track.MODEL_NAME, "1").run_id).data.params["last_row"]

    # Week 2: seven more days. The first one does not count: its evening came before the
    # end of the day whose mean version 1 had already learned (unseen.first_new_day).
    second = track.track(*train_on(long, monkeypatch, tmp_path))

    assert second["monitoring"] == {"status": unseen.OK, "error": None}
    run = served_run(local_mlflow)
    assert run.data.params["prev_champion_version"] == "1"
    assert run.data.params["prev_champion_last_row"] == learned
    assert run.data.metrics["prev_champion_unseen_days"] == 6
    assert pd.Timestamp(run.data.params["prev_champion_unseen_first"]) == pd.Timestamp(learned) + pd.Timedelta(days=2)
    for key in ("unseen_mae", "unseen_mae_persistence", "unseen_mae_target_baseline", "unseen_ratio_vs_persistence"):
        assert np.isfinite(run.data.metrics[f"prev_champion_{key}"])
    # The days behind the numbers, with the run.
    per_day = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="prev_champion_unseen_days.csv"))
    assert len(per_day) == 6
    # The two parts (full, water_only) are not the weekly run: no score on them.
    parts = mlflow.search_runs(experiment_names=[track.EXPERIMENT], filter_string="tags.mlflow.runName = 'full'")
    assert "params.prev_champion_version" not in parts.columns or parts["params.prev_champion_version"].isna().all()


def test_the_champion_is_read_once_for_the_score_and_the_gate(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1 becomes the champion
    reads = []
    real = track.champion_info
    monkeypatch.setattr(track, "champion_info", lambda number=None: reads.append(number) or real(number))

    second = track.track(results, rows, data, table)

    # One read: the weekly score and the gate judged the same version (reviews of 21.12.2026).
    assert reads == [None]
    assert second["checks"]["g2_validation_vs_champion"].startswith("passed")
    assert served_run(local_mlflow).data.params["prev_champion_version"] == "1"


def test_a_monitoring_score_that_fails_still_promotes_and_ends_red(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)

    def broken(model, part):
        raise RuntimeError("the score broke")

    monkeypatch.setattr(unseen, "score", broken)
    second = track.track(results, rows, data, table)

    # The training, the registration and the gate went on: version 2 is the champion.
    assert second["promoted"]
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (2, "2")
    assert second["monitoring"]["status"] == unseen.FAILED
    assert served_run(local_mlflow).data.tags["monitoring"].startswith("failed: RuntimeError")
    # Red only at the very end.
    assert "weekly monitoring of the previous champion failed" in train.outcome(second)


@pytest.mark.parametrize("method", ["log_param", "log_metric", "log_text"])
def test_a_monitoring_write_that_fails_still_promotes_and_ends_red(local_mlflow, monkeypatch, tmp_path, method):
    # Seven more days, so every write happens, also the file with the days (log_text):
    # with the same table twice there would be no new day and no file to write.
    long = fake_lake(100, start="2024-12-01")
    track.track(*train_on(long.iloc[:-7].copy(), monkeypatch, tmp_path))
    real = getattr(mlflow.MlflowClient, method)

    def no_monitoring_writes(self, run_id, key, *args, **kwargs):
        # log_param/log_metric get the key first; log_text gets the text, then the file name.
        name = args[0] if method == "log_text" else key
        if str(name).startswith("prev_champion"):
            raise ConnectionError("DagsHub does not answer")
        return real(self, run_id, key, *args, **kwargs)

    monkeypatch.setattr(mlflow.MlflowClient, method, no_monitoring_writes)
    second = track.track(*train_on(long, monkeypatch, tmp_path))

    assert second["promoted"]
    assert local_mlflow.get_model_version_by_alias(track.MODEL_NAME, track.CHAMPION).version in (2, "2")
    assert second["monitoring"]["status"] == unseen.OK  # the score worked, only the writing failed
    assert "writing it to MLflow: ConnectionError" in second["monitoring"]["error"]
    assert "weekly monitoring of the previous champion failed" in train.outcome(second)
    # MLflow never says "ok" for a score that is only half written (second review of 21.12.2026).
    assert served_run(local_mlflow).data.tags["monitoring"].startswith("failed: writing it to MLflow: ConnectionError")


def test_a_champion_read_that_fails_once_is_read_again_before_the_score(local_mlflow, trained, monkeypatch):
    results, rows, data, table = trained
    track.track(results, rows, data, table)  # version 1 becomes the champion
    reads = []
    real = track.champion_info

    def fails_once(number=None):
        reads.append(number)
        if len(reads) == 1:
            raise ConnectionError("DagsHub does not answer")
        return real(number)

    monkeypatch.setattr(track, "champion_info", fails_once)
    second = track.track(results, rows, data, table)

    # A short DagsHub failure at the start does not lose the week's score: the second
    # read is scored, and the gate judges the same version (no third read).
    assert reads == [None, None]
    assert second["monitoring"] == {"status": unseen.OK, "error": None}
    run = served_run(local_mlflow)
    assert run.data.tags["monitoring"] == unseen.OK
    assert run.data.params["prev_champion_version"] == "1"
    assert second["checks"]["g2_validation_vs_champion"].startswith("passed")
    assert second["promoted"]
    assert train.outcome(second) is None  # green
