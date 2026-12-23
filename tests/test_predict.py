"""Tests for the inference pipeline (inference/predict.py). A local MLflow database and a local folder, no internet."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
# MLflow writes to a small database in tmp_path here, never to DagsHub, and the
# forecasts go to a folder in tmp_path, never to the bucket.
import datetime as dt
import json
import shutil
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
from google.api_core.exceptions import PreconditionFailed  # what the bucket answers when the file exists
from mlflow.models import infer_signature

from lakegeneva.common import feature_store, features, forecasting, winter_policy
from lakegeneva.common.features import LABEL
from lakegeneva.inference import predict
from lakegeneva.training import track, train
from tests.test_train import fake_rows

# A proven data version, as after `dvc pull` on GitHub: the DVC list confirms the table
# and a commit gives it back.
PROVEN = {
    "data_md5": "ab12cd.dir",
    "data_commit": "a" * 40,
    "data_tag": "data-2024-12-20",
    "data_matches_dvc": "yes",
    "features_md5": "f" * 32,
}
WATER = train.FEATURE_SETS["water_only"]


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """MLflow with its own empty database and folder, for one test."""
    monkeypatch.chdir(tmp_path)  # model files go to tmp_path/mlruns
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    yield mlflow.MlflowClient()
    mlflow.set_tracking_uri(None)


def lake(service: str, n_days: int = 60) -> pd.DataFrame:
    """A fake feature table whose newest row is the service evening S, made like the real one."""
    days = pd.date_range(end=service, periods=n_days, freq="D")
    table = fake_rows(n_days, start=days[0].date().isoformat())
    # The wind and the water's own trend move the water (so both parts learn something).
    table[LABEL] = table["water_last"] + 0.5 * table["wind_sw_fc_d1"] + 0.5 * table["water_trend_3d"]
    # The newest two days have all features but no label yet, as in the real table.
    table.iloc[-2:, table.columns.get_loc(LABEL)] = np.nan
    # All readings before 18:00 were there (108 = 18 hours x 6), so the newest row is ready.
    table["n_readings_d0"] = 108
    return table


def evening(day: str, hour: int = 19, minute: int = 30, second: int = 0) -> dt.datetime:
    """A time on `day` in UTC: by default 19:30, after the scheduled start of the daily job."""
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(hour, minute, second), tzinfo=dt.UTC)


def run(store: predict.Store, table: pd.DataFrame, time: dt.datetime, **options) -> tuple[str, str]:
    """predict.publish at `time`, with the proven data, no GitHub facts, and the forecast made one minute later."""
    options.setdefault("facts", {})
    options.setdefault("clock", lambda: time + dt.timedelta(minutes=1))
    return predict.publish(store, table, options.pop("data", PROVEN), time, **options)


def register(table: pd.DataFrame, kind: str, last_row: str | None = None) -> dict:
    """Register a champion in the local registry: "old" (one pipeline, like v1-v8) or "policy" (the winter policy)."""
    rows = train.model_rows(table)
    last_row = last_row or rows.index.max().date().isoformat()
    with mlflow.start_run():
        # track.log_run logs this for every run; the inference job reads it.
        mlflow.log_param("last_row", last_row)
        full = train.train_final(rows, train.FEATURES_FULL, 1.0)
        if kind == "old":
            example = rows[train.FEATURES_FULL].head(3)
            signature = infer_signature(example, pd.Series(full.predict(example), name=forecasting.MODEL_OUTPUT))
            uri = mlflow.sklearn.log_model(full, name="model", signature=signature, input_example=example).model_uri
            parts = {"full": full}
        else:
            parts = {"full": full, "winter": train.train_final(rows, WATER, 1.0)}
            example = forecasting.inputs_for(rows.head(3), features.FEATURES + [winter_policy.MONTH_COLUMN])
            change = winter_policy.choose(
                parts["full"].predict(example[train.FEATURES_FULL]),
                parts["winter"].predict(example[WATER]),
                example[winter_policy.MONTH_COLUMN],
            )
            signature = infer_signature(example, pd.Series(change, name=forecasting.MODEL_OUTPUT))
            uri = track.log_policy(parts, example, signature)
    version = mlflow.register_model(uri, track.MODEL_NAME).version
    mlflow.MlflowClient().set_registered_model_alias(track.MODEL_NAME, track.CHAMPION, version)
    return parts


def read(store: predict.LocalStore, day: str) -> dict:
    """The forecast file of issue day `day`."""
    return json.loads((store.folder / f"{day}.json").read_text(encoding="utf-8"))


# --- The normal evening ---------------------------------------------------------------


def test_the_forecast_is_published_once_with_everything_needed_to_check_it(local_mlflow, tmp_path):
    table = lake("2024-12-20")
    parts = register(table, "policy")
    store = predict.LocalStore(tmp_path / "forecasts")

    outcome, text, _ = run(store, table, evening("2024-12-20"), facts={"trigger": "schedule"})

    assert outcome == "published", text
    record = read(store, "2024-12-20")
    row = table.loc[["2024-12-20"]]
    # The forecast of S = 20.12 is for 21.12: a winter day, so the water-only part answers.
    assert record["issue_day"] == "2024-12-20" and record["target_day"] == "2024-12-21"
    assert record["model"]["part"] == "water_only"
    expected = row["water_last"].iloc[0] + parts["winter"].predict(row[WATER])[0]
    assert record["forecast_degC"] == pytest.approx(expected)
    # The same number as the shared function of the walk-forward test and the gate.
    loaded = mlflow.pyfunc.load_model(f"models:/{track.MODEL_NAME}@{track.CHAMPION}")
    assert record["forecast_degC"] == pytest.approx(forecasting.temperature_for_rows(loaded, row).iloc[0])
    # The free forecasts are frozen with it, and the inputs as the model got them.
    assert record["persistence_degC"] == row["water_last"].iloc[0]
    # The target baseline: the last reading plus the frozen factor (-0.075) times the 3-day trend.
    assert record["target_baseline_degC"] == pytest.approx(row["water_last"].iloc[0] - 0.075 * row["water_trend_3d"].iloc[0])
    assert record["inputs"] == {column: row[column].iloc[0] for column in features.FEATURES}
    assert record["readings_before_cutoff"] == 108
    # Which model and which data: everything to find them again.
    assert record["model"]["name"] == track.MODEL_NAME and record["model"]["version"] == "1"
    assert record["model"]["last_training_row"] == "2024-12-18"
    assert record["data"] == PROVEN
    assert record["run"] == {"trigger": "schedule"}
    assert record["schema_version"] == predict.SCHEMA_VERSION
    # The text names the storage time of the file: the publication time.
    assert "(storage time)" in text

    # A second run of the same evening (for example the catch-up run) writes nothing.
    before = (store.folder / "2024-12-20.json").read_bytes()
    again, _, _ = run(store, table, evening("2024-12-21", hour=3), last_chance=True)
    assert again == "already"
    assert (store.folder / "2024-12-20.json").read_bytes() == before
    assert sorted(path.name for path in store.folder.iterdir()) == ["2024-12-20.json"]


def test_the_time_in_the_file_is_taken_after_the_champion_is_loaded(local_mlflow, tmp_path):
    # The run starts at 23:59:55 Swiss time (22:59:55 UTC), loading the champion takes
    # 25 seconds, so the forecast is made at 00:00:20. The file must not say 23:59:55
    # (review of 19.12.2026): that would count a late forecast as on time.
    table = lake("2024-12-20")
    register(table, "policy")
    store = predict.LocalStore(tmp_path)

    run(store, table, evening("2024-12-20", hour=22, minute=59, second=55), clock=lambda: evening("2024-12-20", 23, 0, 20))

    assert read(store, "2024-12-20")["made_at_utc"] == "2024-12-20T23:00:20+00:00"


def test_a_forecast_after_midnight_is_still_for_the_same_evening(local_mlflow, tmp_path):
    # The catch-up run at 03:29 UTC on 21.12 belongs to the evening of 20.12 (the newest
    # start of an evening, 19:00 UTC on 20.12): it forecasts 21.12, a day that is not over yet.
    table = lake("2024-12-20")
    register(table, "policy")
    store = predict.LocalStore(tmp_path)

    outcome, _, _ = run(store, table, evening("2024-12-21", hour=3), last_chance=True)

    assert outcome == "published"
    record = read(store, "2024-12-20")
    assert record["target_day"] == "2024-12-21"
    assert record["made_at_utc"] == "2024-12-21T03:31:00+00:00"


def test_the_evening_given_by_the_workflow_wins_over_the_clock(local_mlflow, tmp_path, monkeypatch):
    # The job "ready" checked at 18:59 UTC on 20.12, so its evening is 19.12. The job
    # "forecast" starts at 19:01, when the clock already names 20.12. It must forecast
    # the evening that was checked (19.12, for 20.12), or that forecast is missed
    # (review of 19.12.2026). The command gets it with --service-day.
    table = lake("2024-12-20")
    register(table, "policy", last_row="2024-12-17")  # learned up to 19.12 - 2 days
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN))
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-20", hour=19, minute=1))
    monkeypatch.setattr(sys, "argv", ["predict", "--store", str(tmp_path), "--service-day", "2024-12-19"])

    predict.main()

    folder = tmp_path / "forecasts"
    assert sorted(path.name for path in folder.iterdir()) == ["2024-12-19.json"]
    # The attempt file sits in the folder of the same evening.
    assert [path.parent.name for path in (tmp_path / "attempts").rglob("*.json")] == ["2024-12-19"]
    record = json.loads((folder / "2024-12-19.json").read_text(encoding="utf-8"))
    assert record["issue_day"] == "2024-12-19" and record["target_day"] == "2024-12-20"


# --- Evenings without a forecast ------------------------------------------------------


def test_a_delayed_evening_publishes_nothing_and_yesterdays_file_does_not_count(local_mlflow, tmp_path):
    table = lake("2024-12-20")
    register(table, "policy")
    store = predict.LocalStore(tmp_path)
    # Yesterday's forecast exists. Tonight the row of S = 20.12 has too few readings
    # before 18:00 (BAFU was late), so D = 19.12: the inputs for 21.12 are not there.
    assert store.create("2024-12-19.json", "{}") is not None
    table.loc["2024-12-20", "n_readings_d0"] = 40

    outcome, text, _ = run(store, table, evening("2024-12-20"))

    # Not "already" (yesterday's file is not tonight's) and not published: pending.
    assert outcome == "pending", text
    assert not store.exists("2024-12-20.json")
    # In the catch-up run a still delayed evening is an error, so the job turns red.
    with pytest.raises(predict.ForecastError, match="still delayed"):
        run(store, table, evening("2024-12-21", hour=3), last_chance=True)
    assert not store.exists("2024-12-20.json")


@pytest.mark.parametrize("value", [np.nan, 281.65])
def test_a_missing_or_impossible_feature_in_the_row_of_the_evening_publishes_nothing(local_mlflow, tmp_path, value):
    table = lake("2024-12-20")
    register(table, "policy")
    # The weather forecast of tomorrow is missing, or in Kelvin (MS3 editorial point A3).
    table.loc["2024-12-20", "air_temp_fc_d1"] = value
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="misses air_temp_fc_d1"):
        run(store, table, evening("2024-12-20"))
    assert not store.exists("2024-12-20.json")


def test_an_unproven_data_version_publishes_nothing(local_mlflow, tmp_path):
    table = lake("2024-12-20")
    register(table, "policy")
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="not proven"):
        run(store, table, evening("2024-12-20"), data=PROVEN | {"data_matches_dvc": "unknown"})
    assert not store.exists("2024-12-20.json")


def test_a_test_run_may_use_a_table_rebuilt_without_the_key(local_mlflow, tmp_path, monkeypatch, capsys):
    # What feature_store.data_version() says about a table that was rebuilt from the public
    # APIs in a fresh clone: DVC's list of files is not there, so nothing is proven.
    unknown = {key: "unknown" for key in ("data_md5", "data_commit", "data_tag", "data_matches_dvc")}
    table = lake("2024-12-20")
    register(table, "policy")
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, unknown | {"features_md5": "f" * 32}))

    # Without the option it stays an error, also in a local folder.
    with pytest.raises(SystemExit) as stop:
        command(tmp_path / "strict", monkeypatch, evening("2024-12-20"))
    assert stop.value.code == 1
    assert "data version not proven" in capsys.readouterr().out
    assert not (tmp_path / "strict" / "forecasts").exists()

    # With it, the forecast is made, and the file says openly that its data is not proven.
    folder = tmp_path / "test_run"
    command(folder, monkeypatch, evening("2024-12-20"), "--allow-unproven")
    record = read(predict.LocalStore(folder / "forecasts"), "2024-12-20")
    assert record["data"] == unknown | {"features_md5": "f" * 32}
    # The same command once more: the file is already there and stays.
    command(folder, monkeypatch, evening("2024-12-20", hour=20), "--allow-unproven")
    assert "is already published" in capsys.readouterr().out
    assert read(predict.LocalStore(folder / "forecasts"), "2024-12-20") == record
    # The strict check, which the monitoring uses too, does not accept this file.
    with pytest.raises(predict.ForecastError, match="data version not proven"):
        predict.check_published(json.dumps(record), dt.date(2024, 12, 20))


def test_a_forecast_for_the_bucket_always_needs_a_proven_table(monkeypatch, capsys):
    # The option without --store stops before the bucket is opened or a table is read.
    def forbidden(*args: object, **options: object) -> None:
        raise AssertionError("must not be reached")

    monkeypatch.setattr(predict, "BucketStore", forbidden)
    monkeypatch.setattr(feature_store, "load_features", forbidden)
    monkeypatch.setattr(sys, "argv", ["predict", "--allow-unproven"])
    with pytest.raises(SystemExit) as stop:
        predict.main()
    assert stop.value.code == 2
    assert "works only with --store" in capsys.readouterr().err


def test_publish_itself_never_writes_an_unproven_forecast_into_the_bucket():
    # The same rule without the command line: publish() stops before it asks the bucket anything.
    client = FakeClient()
    unknown = {key: "unknown" for key in ("data_md5", "data_commit", "data_tag", "data_matches_dvc")}

    with pytest.raises(ValueError, match="only with a local folder"):
        run(
            predict.BucketStore(client=client),
            lake("2024-12-20"),
            evening("2024-12-20"),
            data=unknown,
            champion=lambda: champion_with(0.1),
            allow_unproven=True,
        )
    assert (client.objects, client.calls) == ({}, [])


def test_a_champion_that_learned_after_d_minus_2_publishes_nothing(local_mlflow, tmp_path):
    # Issue day 20.12 may use rows up to 18.12. A champion trained on rows up to 19.12
    # (a retrain after the evening) knows the mean of 20.12: refused.
    table = lake("2024-12-20")
    register(table, "policy", last_row="2024-12-19")
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="learned from rows up to 2024-12-19"):
        run(store, table, evening("2024-12-20"))
    assert not store.exists("2024-12-20.json")


class SameChange:
    """A model that predicts the same change on every day: a broken one if the change is large."""

    # The names of its input columns, as scikit-learn keeps them (forecasting.input_columns).
    feature_names_in_ = np.array(train.FEATURES_FULL)

    def __init__(self, change: float) -> None:
        self.change = change

    def predict(self, x: pd.DataFrame, /) -> np.ndarray:
        return np.full(len(x), self.change)


def champion_with(change: float) -> dict:
    """What predict.load_champion returns, with a model that always predicts `change`."""
    return {"name": track.MODEL_NAME, "version": "3", "run_id": "r", "last_row": "2024-12-18", "model": SameChange(change)}


@pytest.mark.parametrize("change", [100.0, -20.0, 5.31, -5.31])
def test_a_forecast_too_far_from_the_last_reading_is_not_published(tmp_path, change):
    # The case of the deep reviews of 22.12.2026: a model that adds 100 degC. Before, the
    # only check was "a real number", and the wrong file would have stayed for good.
    table = lake("2024-12-20")
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="v3 forecasts .* so it is not published"):
        run(store, table, evening("2024-12-20"), champion=lambda: champion_with(change))
    assert not store.exists("2024-12-20.json")


@pytest.mark.parametrize("last_reading, change", [(4.6, -5.0), (33.0, 3.0)])
def test_a_forecast_below_0_or_above_35_degrees_is_not_published(tmp_path, last_reading, change):
    # Both are near enough to the last reading, so only the limits of the water itself stop
    # them (the two examples of the review of 23.12.2026: -0.40 and 36 degC).
    table = lake("2024-12-20")
    table.loc["2024-12-20", "water_last"] = last_reading
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="outside 0 to 35 degC"):
        run(store, table, evening("2024-12-20"), champion=lambda: champion_with(change))
    assert not store.exists("2024-12-20.json")


@pytest.mark.parametrize("change", [0.92, 5.3, -5.3])
def test_a_large_change_that_was_really_seen_is_published(tmp_path, change):
    # 0.92 degC is the largest change of the walk-forward test. The limit itself (5.30) is
    # the largest real change before the test period, so it must stay possible.
    table = lake("2024-12-20")
    store = predict.LocalStore(tmp_path)

    outcome, text, _ = run(store, table, evening("2024-12-20"), champion=lambda: champion_with(change))

    assert outcome == "published", text
    record = read(store, "2024-12-20")
    assert record["forecast_degC"] - record["persistence_degC"] == pytest.approx(change)


def test_no_forecast_for_a_day_that_is_already_over(local_mlflow, tmp_path):
    # An evening handed over by the workflow, but the run reaches the upload only after
    # the forecast day has ended (midnight Swiss time = 23:00 UTC in winter).
    table = lake("2024-12-20")
    register(table, "policy", last_row="2024-12-17")
    store = predict.LocalStore(tmp_path)

    with pytest.raises(predict.ForecastError, match="already over"):
        run(store, table, evening("2024-12-20", hour=22), service=dt.date(2024, 12, 19), clock=lambda: evening("2024-12-20", 23, 0, 5))
    assert not store.exists("2024-12-19.json")


# --- Which model answered -------------------------------------------------------------


def test_an_old_champion_answers_with_the_full_model_also_in_winter(local_mlflow, tmp_path):
    # Versions 1-8 are the full model alone: in December the file must not say
    # "water_only" only because of the calendar (review of 19.12.2026).
    table = lake("2024-12-20")
    parts = register(table, "old")
    store = predict.LocalStore(tmp_path)

    run(store, table, evening("2024-12-20"))

    record = read(store, "2024-12-20")
    row = table.loc[["2024-12-20"]]
    assert record["model"]["part"] == "full"
    assert record["forecast_degC"] == pytest.approx(row["water_last"].iloc[0] + parts["full"].predict(row[train.FEATURES_FULL])[0])


def test_the_winter_policy_answers_with_the_full_model_in_march(local_mlflow, tmp_path):
    table = lake("2025-03-10")
    parts = register(table, "policy")
    store = predict.LocalStore(tmp_path)

    run(store, table, evening("2025-03-10"))

    record = read(store, "2025-03-10")
    row = table.loc[["2025-03-10"]]
    assert record["model"]["part"] == "full"
    assert record["forecast_degC"] == pytest.approx(row["water_last"].iloc[0] + parts["full"].predict(row[train.FEATURES_FULL])[0])


def test_the_champion_is_loaded_by_its_version_number(local_mlflow, tmp_path, monkeypatch):
    table = lake("2024-12-20")
    register(table, "old")
    register(table, "policy")  # version 2 takes the alias
    loaded = []
    real_load = mlflow.pyfunc.load_model
    monkeypatch.setattr(mlflow.pyfunc, "load_model", lambda uri: loaded.append(uri) or real_load(uri))

    champion = predict.load_champion()

    # By the number, not by "@champion": the version written into the file is the one
    # that answered, even if the alias moves while the job runs.
    assert loaded == [f"models:/{track.MODEL_NAME}/2"]
    assert champion["version"] == "2"


# --- A file that is already there: sound, or an error -----------------------------------


# A sound file of the evening 20.12, as publish writes it (the fields the check reads).
SOUND = {
    "schema_version": 1,
    "issue_day": "2024-12-20",
    "target_day": "2024-12-21",
    "forecast_degC": 8.1,
    "persistence_degC": 8.2,
    "target_baseline_degC": 8.15,
    "model": {"name": track.MODEL_NAME, "version": "8", "part": "full"},
    "data": PROVEN,
}
GONE = object()  # marks a field that is taken out of the file


def changed(path: str, value: object) -> str:
    """The sound file with one field changed (or taken out with GONE), as JSON text. path: "model.version"."""
    record = json.loads(json.dumps(SOUND))  # a deep copy
    *parents, key = path.split(".")
    inner = record
    for parent in parents:
        inner = inner[parent]
    if value is GONE:
        del inner[key]
    else:
        inner[key] = value
    return json.dumps(record)  # NaN is written as NaN, as Python's json does


def test_a_sound_file_of_the_evening_counts_as_published(tmp_path):
    store = predict.LocalStore(tmp_path)
    (tmp_path / "2024-12-20.json").write_text(json.dumps(SOUND), encoding="utf-8")

    outcome, _, _ = run(store, lake("2024-12-20"), evening("2024-12-20"))

    assert outcome == "already"


@pytest.mark.parametrize(
    "broken",
    [
        "not JSON at all",
        "{}",
        '["a list"]',
        # Another evening.
        changed("issue_day", "2024-12-19"),
        changed("target_day", "2024-12-22"),
        # Another layout; true is not 1 here (in Python True == 1).
        changed("schema_version", 2),
        changed("schema_version", True),
        changed("schema_version", "1"),
        # The three numbers the monitoring compares (review of 19.12.2026).
        changed("forecast_degC", float("nan")),
        changed("forecast_degC", True),
        changed("forecast_degC", "8.1"),
        changed("forecast_degC", GONE),
        changed("persistence_degC", GONE),
        changed("persistence_degC", None),
        changed("target_baseline_degC", GONE),
        # The model: a version number, a name, a known part.
        changed("model.version", True),
        changed("model.version", ""),
        changed("model.version", GONE),
        changed("model.name", GONE),
        changed("model.part", "summer"),
        changed("model", GONE),
        # The data: a version DVC proves.
        changed("data.data_md5", "unknown"),
        changed("data.data_matches_dvc", "unknown"),
        changed("data.data_commit", None),
        changed("data", GONE),
    ],
)
def test_a_broken_file_of_the_evening_is_an_error_and_stays_as_it_is(tmp_path, broken):
    # "A file exists" is not "the forecast is published": a broken file would otherwise
    # hide a missing forecast behind a green job (review of 19.12.2026).
    store = predict.LocalStore(tmp_path)
    (tmp_path / "2024-12-20.json").write_text(broken, encoding="utf-8")

    with pytest.raises(predict.ForecastError, match="not a sound forecast"):
        run(store, lake("2024-12-20"), evening("2024-12-20"))
    assert (tmp_path / "2024-12-20.json").read_text(encoding="utf-8") == broken


class Late(predict.LocalStore):
    """A store that did not see the other run's file when it looked (a race)."""

    def exists(self, name: str) -> bool:
        return False


def test_a_file_written_meanwhile_by_another_run_is_not_replaced(local_mlflow, tmp_path):
    table = lake("2024-12-20")
    register(table, "policy")
    # The other run's forecast: a sound file, made by a first publish elsewhere.
    run(predict.LocalStore(tmp_path / "other"), table, evening("2024-12-20"))
    folder = tmp_path / "mine"
    folder.mkdir()
    shutil.copy(tmp_path / "other" / "2024-12-20.json", folder / "2024-12-20.json")
    before = (folder / "2024-12-20.json").read_bytes()

    outcome, text, _ = run(Late(folder), table, evening("2024-12-20", minute=45))

    assert outcome == "already" and "another run" in text
    assert (folder / "2024-12-20.json").read_bytes() == before


def test_a_broken_file_written_meanwhile_by_another_run_is_an_error(local_mlflow, tmp_path):
    table = lake("2024-12-20")
    register(table, "policy")
    (tmp_path / "2024-12-20.json").write_text("half a file", encoding="utf-8")

    with pytest.raises(predict.ForecastError, match="not a sound forecast"):
        run(Late(tmp_path), table, evening("2024-12-20"))
    assert (tmp_path / "2024-12-20.json").read_text(encoding="utf-8") == "half a file"


class FakeBlob:
    """A fake of one object in the bucket: it refuses to replace, like Google Cloud Storage with if_generation_match=0."""

    def __init__(self, client: "FakeClient", name: str) -> None:
        self.client, self.name = client, name
        self.time_created = None

    def exists(self) -> bool:
        return self.name in self.client.objects

    def download_as_text(self, encoding: str) -> str:
        return self.client.objects[self.name]

    def upload_from_string(self, text: str, content_type: str, if_generation_match: int) -> None:
        self.client.calls.append((self.name, content_type, if_generation_match))
        if if_generation_match == 0 and self.name in self.client.objects:
            raise PreconditionFailed("the object already exists")
        self.client.objects[self.name] = text
        # The bucket answers with the object's facts, among them its creation time.
        self.time_created = self.client.created

    def reload(self) -> None:
        self.time_created = self.client.created


class FakeClient:
    """A fake of storage.Client: one bucket, its objects in a dict."""

    def __init__(self) -> None:
        self.objects, self.calls, self.buckets = {}, [], []
        self.created = dt.datetime(2024, 12, 20, 19, 31, 7, tzinfo=dt.UTC)

    def bucket(self, name: str):  # the same name as the client method
        self.buckets.append(name)
        client = self

        class Bucket:
            def blob(self, path: str) -> FakeBlob:
                return FakeBlob(client, path)

            def get_blob(self, path: str) -> FakeBlob | None:
                # Like the real bucket: the object with its facts, or None if there is none.
                if path not in client.objects:
                    return None
                blob = FakeBlob(client, path)
                blob.time_created = client.created
                return blob

        return Bucket()


def test_the_bucket_store_creates_a_file_only_if_none_exists_and_gives_its_storage_time():
    client = FakeClient()
    store = predict.BucketStore(client=client)
    day = predict.file_name(dt.date(2024, 12, 20))

    assert not store.exists(day)
    # The creation time comes from the bucket, not from this code's clock.
    assert store.create(day, "first") == client.created
    assert store.exists(day) and store.read(day) == "first"
    # The second upload is refused by the bucket: None, and the first file stays.
    assert store.create(day, "second") is None
    assert client.objects == {"forecasts/2024-12-20.json": "first"}
    # Every upload asks the bucket for "only if no object with this name exists".
    assert [call[2] for call in client.calls] == [0, 0]
    assert client.buckets == [predict.BUCKET] == ["lake-geneva-temp-data"]
    assert store.where(day) == "gs://lake-geneva-temp-data/forecasts/2024-12-20.json"
    # The creation time of an existing file, and None for a missing one.
    assert store.created(day) == client.created
    assert store.created("2024-12-21.json") is None


# --- The command, as the workflow runs it ---------------------------------------------


def test_the_command_is_green_when_pending_and_red_in_the_catch_up_run(local_mlflow, tmp_path, monkeypatch, capsys):
    table = lake("2024-12-20")
    register(table, "policy")
    table.loc["2024-12-20", "n_readings_d0"] = 40  # a delayed evening
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN))
    folder = str(tmp_path / "forecasts")

    # The evening run: green (exit code 0), with a warning for the run summary.
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-20"))
    monkeypatch.setattr(sys, "argv", ["predict", "--store", folder])
    predict.main()
    assert "::warning title=Forecast pending::" in capsys.readouterr().out

    # The catch-up run, still delayed: red (exit code 1), with the reason.
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-21", hour=3))
    monkeypatch.setattr(sys, "argv", ["predict", "--store", folder, "--last-chance"])
    with pytest.raises(SystemExit) as stop:
        predict.main()
    assert stop.value.code == 1
    assert "::error title=No forecast published::" in capsys.readouterr().out


# --- The promise and the attempt log (MS3 editorial point A1) ---------------------------


@pytest.mark.parametrize(
    ("published", "expected"),
    [
        # Winter: midnight Swiss time is 23:00 UTC.
        (dt.datetime(2024, 12, 20, 19, 31, tzinfo=dt.UTC), True),
        (dt.datetime(2024, 12, 20, 22, 59, 59, tzinfo=dt.UTC), True),
        (dt.datetime(2024, 12, 20, 23, 0, 0, tzinfo=dt.UTC), False),
        # The morning catch-up publishes late.
        (dt.datetime(2024, 12, 21, 5, 20, tzinfo=dt.UTC), False),
    ],
)
def test_the_promise_is_midnight_swiss_time_at_the_end_of_the_issue_evening(published, expected):
    assert predict.on_time(published, dt.date(2024, 12, 20)) is expected


def test_the_promise_follows_summer_time():
    # Summer: midnight Swiss time is 22:00 UTC.
    assert predict.on_time(dt.datetime(2025, 7, 10, 21, 59, 59, tzinfo=dt.UTC), dt.date(2025, 7, 10))
    assert not predict.on_time(dt.datetime(2025, 7, 10, 22, 0, tzinfo=dt.UTC), dt.date(2025, 7, 10))


class Timed(predict.LocalStore):
    """A local store that gives the creation time a bucket would: 3 seconds after the (test) clock.
    A plain folder gives the real time of writing, which would make every 2024 test evening late."""

    times: dict = {}  # file -> its "bucket time", kept for later runs of the same test

    def create(self, name: str, text: str) -> dt.datetime | None:
        if super().create(name, text) is None:
            return None
        Timed.times[self.folder / name] = predict.now() + dt.timedelta(seconds=3)
        return Timed.times[self.folder / name]

    def created(self, name: str) -> dt.datetime | None:
        return Timed.times.get(self.folder / name) or super().created(name)


class LostAnswer(Timed):
    """The upload arrives, but its answer is lost: the library tries again and the bucket refuses."""

    def create(self, name: str, text: str) -> dt.datetime | None:
        super().create(name, text)
        return None


def test_the_result_gives_the_storage_time_and_says_whether_the_promise_was_kept(local_mlflow, tmp_path, monkeypatch):
    table = lake("2024-12-20")
    register(table, "policy")

    # Published in the evening: on time, and the storage time is the store's, not the run's clock.
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-20", hour=20, minute=0))
    result = run(Timed(tmp_path / "evening"), table, evening("2024-12-20", hour=19, minute=59))
    assert result.outcome == "published" and "on time" in result.text
    assert result.stored_at == evening("2024-12-20", hour=20, minute=0, second=3)
    # Published only by the morning catch-up (05:20 UTC = 06:20 Swiss time): late.
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-21", hour=5, minute=20))
    result = run(Timed(tmp_path / "morning"), table, evening("2024-12-21", hour=5, minute=17), last_chance=True)
    assert result.outcome == "published" and "LATE (promise: before midnight" in result.text


def test_a_lost_upload_answer_keeps_the_storage_time(local_mlflow, tmp_path, monkeypatch):
    # The forecast arrived in the bucket, but the answer was lost and the retry was
    # refused: the run says "already", and still hands back the real storage time
    # (review of 20.12.2026), so the evidence of the publication is not lost.
    table = lake("2024-12-20")
    register(table, "policy")
    monkeypatch.setattr(predict, "now", lambda: evening("2024-12-20", hour=20, minute=0))

    result = run(LostAnswer(tmp_path), table, evening("2024-12-20", hour=19, minute=59))

    assert result.outcome == "already" and "retried upload" in result.text
    assert result.stored_at == evening("2024-12-20", hour=20, minute=0, second=3)
    assert predict.on_time(result.stored_at, dt.date(2024, 12, 20))


def attempts(folder) -> list[dict]:
    """All attempt files of a test run, in the order of their names (= the order of the runs)."""
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "attempts").rglob("*.json"))]


def command(folder, monkeypatch, time: dt.datetime, *options: str) -> None:
    """Run the command as the workflow does, at `time`, into a local folder."""
    monkeypatch.setattr(predict, "now", lambda: time)
    monkeypatch.setattr(sys, "argv", ["predict", "--store", str(folder), *options])
    predict.main()


def test_every_run_leaves_one_attempt_file_whatever_it_did(local_mlflow, tmp_path, monkeypatch):
    table = lake("2024-12-20")
    register(table, "policy")
    table.loc["2024-12-20", "n_readings_d0"] = 40  # BAFU is late tonight
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN))
    # The facts the workflow hands over.
    for name, value in {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "RUN_SOURCE": "cloud-scheduler",
        "REQUESTED_AT": "2024-12-20T19:17:02Z",
        "RUN_CREATED_AT": "2024-12-20T19:17:05Z",
        "JOB_STARTED_AT": "2024-12-20T19:19:40Z",
        "GITHUB_RUN_ID": "111",
        "GITHUB_RUN_ATTEMPT": "1",
        "BAFU_READINGS": "71",
    }.items():
        monkeypatch.setenv(name, value)

    # The forecast folder gives a bucket-like storage time (3 seconds after the clock).
    monkeypatch.setattr(predict, "LocalStore", Timed)
    # 1. 20:30 Swiss time (19:30 UTC): still pending.
    command(tmp_path, monkeypatch, evening("2024-12-20", minute=30))
    # 2. 21:00 Swiss time (20:00 UTC): BAFU is complete, the forecast is published.
    table.loc["2024-12-20", "n_readings_d0"] = 108
    monkeypatch.setenv("BAFU_READINGS", "108")
    monkeypatch.setenv("GITHUB_RUN_ID", "112")
    command(tmp_path, monkeypatch, evening("2024-12-20", hour=20, minute=0))
    # 3. 21:30 Swiss time (20:30 UTC): already published.
    monkeypatch.setenv("GITHUB_RUN_ID", "113")
    command(tmp_path, monkeypatch, evening("2024-12-20", hour=20, minute=30))

    pending, published, already = attempts(tmp_path)
    assert [pending["outcome"], published["outcome"], already["outcome"]] == ["pending", "published", "already"]
    # All three in the folder of the evening 20.12, one file per run.
    names = sorted(path.relative_to(tmp_path / "attempts").as_posix() for path in (tmp_path / "attempts").rglob("*.json"))
    assert names == [
        "2024-12-20/20241220T193000Z_111_1.json",
        "2024-12-20/20241220T200000Z_112_1.json",
        "2024-12-20/20241220T203000Z_113_1.json",
    ]
    # The pending try: both counts of the readings, nothing published.
    assert pending["readings_stored_table"] == 40 and pending["readings_bafu_live"] == 71
    assert pending["forecast_stored_at_utc"] is None and pending["on_time"] is None
    assert pending["last_chance"] is False
    # The published try: the storage time and the promise kept.
    forecast_file = tmp_path / "forecasts" / "2024-12-20.json"
    assert published["forecast_stored_at_utc"] == "2024-12-20T20:00:03+00:00"
    assert published["on_time"] is True
    # The later "already" try carries the same storage time: every attempt has the evidence.
    assert already["forecast_stored_at_utc"] == "2024-12-20T20:00:03+00:00" and already["on_time"] is True
    # The file name and "logged_at_utc" come from one clock reading.
    assert published["logged_at_utc"] == "2024-12-20T20:00:00+00:00"
    assert published["readings_stored_table"] == 108
    assert published["promise"] == predict.PROMISE
    assert published["promised_by_utc"] == "2024-12-20T23:00:00+00:00"
    # The four times of a run, kept apart.
    assert published["run"]["requested_at_utc"] == "2024-12-20T19:17:02Z"
    assert published["run"]["run_created_at_utc"] == "2024-12-20T19:17:05Z"
    assert published["run"]["job_started_at_utc"] == "2024-12-20T19:19:40Z"
    assert published["run"]["source"] == "cloud-scheduler"
    # The forecast file names the same run.
    assert json.loads(forecast_file.read_text(encoding="utf-8"))["run"] == published["run"]
    assert published["started_at_utc"] == "2024-12-20T20:00:00+00:00"


def test_a_refused_forecast_is_logged_as_an_error_and_the_job_turns_red(local_mlflow, tmp_path, monkeypatch):
    table = lake("2024-12-20")
    register(table, "policy")
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN | {"data_matches_dvc": "unknown"}))

    with pytest.raises(SystemExit) as stop:
        command(tmp_path, monkeypatch, evening("2024-12-20"))

    assert stop.value.code == 1
    [error] = attempts(tmp_path)
    assert error["outcome"] == "error" and "not proven" in error["text"]
    assert error["readings_stored_table"] == 108


def test_any_other_failure_is_logged_too_and_then_raised(local_mlflow, tmp_path, monkeypatch):
    # For example DagsHub does not answer while the champion is loaded (review of
    # 20.12.2026: not only ForecastError must leave an attempt file).
    table = lake("2024-12-20")
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN))

    def no_answer() -> dict:
        raise RuntimeError("DagsHub does not answer")

    monkeypatch.setattr(predict, "load_champion", no_answer)

    with pytest.raises(RuntimeError, match="DagsHub"):
        command(tmp_path, monkeypatch, evening("2024-12-20"))

    [error] = attempts(tmp_path)
    assert error["outcome"] == "error" and error["text"] == "RuntimeError: DagsHub does not answer"
    assert not (tmp_path / "forecasts" / "2024-12-20.json").exists()


def test_a_table_that_cannot_be_read_is_logged_in_the_folder_of_the_evening(tmp_path, monkeypatch):
    def no_table() -> tuple:
        raise FileNotFoundError("data/features/features.parquet")

    monkeypatch.setattr(feature_store, "load_features", no_table)

    with pytest.raises(FileNotFoundError):
        command(tmp_path, monkeypatch, evening("2024-12-20"))

    [error] = attempts(tmp_path)
    assert error["service_day"] == "2024-12-20" and error["readings_stored_table"] is None
    assert error["text"].startswith("FileNotFoundError")


def test_a_late_forecast_gives_a_warning_on_the_page_of_the_run(local_mlflow, tmp_path, monkeypatch, capsys):
    table = lake("2024-12-20")
    register(table, "policy")
    monkeypatch.setattr(feature_store, "load_features", lambda: (table, PROVEN))
    monkeypatch.setattr(predict, "LocalStore", Timed)
    # In the evening: on time, no warning.
    command(tmp_path / "evening", monkeypatch, evening("2024-12-20", hour=20, minute=0))
    output = capsys.readouterr().out
    assert "on time" in output and "::warning" not in output
    # GitHub's own timetable came after midnight (00:40 Swiss time): published, but late.
    command(tmp_path / "night", monkeypatch, evening("2024-12-20", hour=23, minute=40))
    assert "::warning title=Forecast late::forecast for 21.12.2024" in capsys.readouterr().out
    # The next try finds the late forecast. It is done, so there is no second warning.
    command(tmp_path / "night", monkeypatch, evening("2024-12-21", hour=5, minute=17), "--last-chance")
    output = capsys.readouterr().out
    assert "is already published" in output and "::warning" not in output


class Broken(predict.LocalStore):
    """A store that cannot be written to."""

    def create(self, name: str, text: str) -> dt.datetime | None:
        raise OSError("no space left")


def test_a_failing_attempt_log_only_warns(tmp_path, capsys):
    predict.write_attempt(Broken(tmp_path), "2024-12-20/x.json", {"outcome": "published"})
    assert "::warning title=Attempt not logged::OSError: no space left" in capsys.readouterr().out
    # An attempt file of the same name is never replaced.
    store = predict.LocalStore(tmp_path)
    predict.write_attempt(store, "2024-12-20/y.json", {"outcome": "pending"})
    predict.write_attempt(store, "2024-12-20/y.json", {"outcome": "published"})
    assert json.loads((tmp_path / "2024-12-20" / "y.json").read_text(encoding="utf-8")) == {"outcome": "pending"}
    assert "exists already" in capsys.readouterr().out


@pytest.mark.parametrize(("value", "expected"), [("71", 71), ("0", 0), ("", None), ("unknown", None)])
def test_the_live_bafu_count_is_read_only_when_it_is_a_number(monkeypatch, value, expected):
    monkeypatch.setenv("BAFU_READINGS", value)
    assert predict.live_readings() == expected
