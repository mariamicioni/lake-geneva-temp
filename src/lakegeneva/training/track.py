"""Experiment tracking and model registry with MLflow (hosted on DagsHub).

Every training run is logged with the code version (git commit), the data version
(DVC), its settings, its test results and the trained model. The winter policy (the
full model, and the water-only model from December to February; MS3 editorial point
A2) is registered as a new version of "lake-geneva-temp", and the alias "champion"
moves to it only if it passes the promotion gate (gate.py). The full and the
water-only model are logged too, for comparison. Versions 1 to 8 were the full model
alone. Each weekly run also scores the champion of the week before on the days it never
saw, and logs the result next to the new version (monitoring/unseen.py, MS3 editorial
point B2).

    python src/lakegeneva/training/track.py --promote <version>   # promote by hand
"""
# Based on the MLOps HS26 Block 1 exercise solution (mlops-quotes, train.py), F. Bär
# [5] in README.md: log the parameters, the git commit, the metrics and the model,
# register every model, and move the alias "champion" to the one that is used.
# Changed for this project: the data version from DVC is logged too, the evaluation
# tables are saved with the run, the signature names the model's output (a change,
# not a temperature), and a gate decides about the alias.
#
# Where the runs go: to the address in the environment variable MLFLOW_TRACKING_URI
# (DagsHub: https://dagshub.com/<user>/lake-geneva-temp.mlflow, with the user name and
# a token in MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD). Without it, MLflow
# writes to a local database mlflow.db and the folder mlruns/ (both not in Git), which
# is how the code is tested on a laptop. `uv run mlflow ui` shows the local runs.
#
# MLflow is only in the dev group of pyproject.toml (like in the exercise): the Docker
# image of the feature pipeline does not need it. That is why it is imported inside the
# functions and not at the top of this file.

import argparse  # reads the command-line option --promote
import contextlib  # contextlib.suppress: a last try that may fail without an error
import datetime as dt  # the time of a promotion (tag promoted_at_utc)
import tempfile  # a folder for the two parts of the winter policy before they go into MLflow
import time  # a short pause before the stamp of a promotion is written again
from pathlib import Path  # paths inside that folder

import pandas as pd  # the evaluation tables

from lakegeneva.common import baselines, forecasting, winter_policy  # the frozen trend factor; model inputs and output; the policy
from lakegeneva.common.feature_store import git, is_proven  # runs git; is the data version proven?
from lakegeneva.monitoring import unseen  # the weekly score of the champion on its new days (B2)
from lakegeneva.training import gate, train  # the six checks that decide about the alias; the name of the served policy

# The MLflow experiment (a folder of runs) and the registered model.
EXPERIMENT = "lake-geneva-temp"
MODEL_NAME = "lake-geneva-temp"
# The alias of the model that the live forecast uses (inference/predict.py).
CHAMPION = "champion"
# The tag with the time the alias REALLY moved to a version (UTC, ISO 8601), written only
# after the move worked. The tag "gate" is written before the move, so "passed" alone
# does not prove the promotion: if the move fails, the version says "passed" but is not
# the champion (review of 21.12.2026). week_check.py reads this tag.
PROMOTED_AT = "promoted_at_utc"
# How often the stamp is tried, and the pause between two tries (seconds).
STAMP_TRIES = 3
STAMP_PAUSE_S = 5
# The one result of train.run() that is registered: the served winter policy.
SERVED = train.POLICY
# Short metric names for the windows of train.evaluate().
WINDOW_NAMES = {
    "test, all year": "test",
    "test, change > 0.8": "big_change",
    "test, Oct-Jan": "oct_jan",
    # The days after the frozen test period (MS3 editorial point B1).
    baselines.AFTER_TEST: "after_test",
}
COLUMN_NAMES = {
    "days": "days",
    # Only in the big-change window: runs of consecutive big-change days (review point B3).
    "events": "events",
    "model": "mae",
    "persistence": "mae_persistence",
    # The target baseline (frozen factor, param trend_factor). Runs before commit 52c68e5 (24.11.2026)
    # logged here the factor 1/3, and their target came from the better baseline.
    "trend_adjusted": "mae_trend_adjusted",
    "target": "target",
    "gain_%": "gain_pct",
    "diff": "diff",
    "ci_low": "ci_low",
    "ci_high": "ci_high",
}


def git_commit() -> str:
    """The commit of the code that trained the model; "-dirty" if a tracked file was changed."""
    commit = git("rev-parse", "HEAD")
    if not commit:
        return "no-git"
    # --untracked-files=no: only changes to files that are in Git count. A run from
    # changed code cannot be repeated from the commit alone, so it gets a mark.
    changed = git("status", "--porcelain", "--untracked-files=no")
    return commit + ("-dirty" if changed else "")


def forecast_table(forecast: pd.Series, rows: pd.DataFrame) -> pd.DataFrame:
    """Every forecast next to the last reading, the real mean and its period: "test" or "after the test"."""
    # The later days stand in the same file. Without the column "period", somebody who
    # calculates the error of the whole file would get another number than test_mae
    # (review of 22.12.2026).
    table = forecast.to_frame().join(rows[["water_last", "label_water_mean_d1"]])
    table["period"] = ["test" if day <= baselines.TEST_END else baselines.AFTER_TEST for day in table.index]
    return table


def flat_metrics(evaluation: pd.DataFrame) -> dict:
    """The evaluation table as single numbers for MLflow, e.g. test_mae or big_change_ci_high."""
    metrics = {}
    for window, prefix in WINDOW_NAMES.items():
        if window not in evaluation.index:
            continue
        for column, name in COLUMN_NAMES.items():
            value = evaluation.loc[window].get(column)
            if value is not None and pd.notna(value):  # windows without an interval are skipped
                metrics[f"{prefix}_{name}"] = float(value)
    return metrics


def log_policy(parts: dict, example: pd.DataFrame, signature: object) -> str:
    """Log the winter policy as ONE MLflow model that holds both pipelines; return its model URI."""
    import mlflow.pyfunc  # logs the policy (its code file and its two parts)
    import mlflow.sklearn  # saves each part as a plain scikit-learn model

    # "Models from code": the file common/winter_policy.py is saved inside the model, and
    # its class WinterPolicy answers when the model is loaded. The two pipelines are
    # saved as plain scikit-learn models first and go into the model as its artifacts.
    # So one version holds both, and moving the alias promotes both together.
    with tempfile.TemporaryDirectory() as folder:
        artifacts = {}
        for part, model in parts.items():  # "full" and "winter"
            artifacts[part] = (Path(folder) / part).as_posix()
            mlflow.sklearn.save_model(model, artifacts[part], pip_requirements=winter_policy.pip_requirements())
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=winter_policy.__file__,
            artifacts=artifacts,
            # The months travel with the model, so each version keeps its own.
            model_config={"winter_months": list(winter_policy.WINTER_MONTHS)},
            signature=signature,
            input_example=example,
            # Only the packages the model needs, at their installed versions (MLflow's
            # own guess also listed the dev tools, found in a test on 19.12.2026).
            pip_requirements=winter_policy.pip_requirements(),
        )
    return info.model_uri


def log_run(name: str, result: dict, rows: pd.DataFrame, versions: dict, summary: dict) -> str:
    """Log one trained model (or the winter policy) with everything needed to repeat it; return its model URI."""
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature  # builds the signature from example rows

    columns = result["columns"]
    # The winter policy has one alpha per part (a dict); a single model has one number.
    alpha = result["alpha"]
    if isinstance(alpha, dict):
        settings = {
            "alpha_full": alpha["full"],
            "alpha_winter": alpha["winter"],
            "winter_model": train.WINTER_FEATURE_SET,
            # The winter months are not logged here: they are the model's config
            # (log_policy), and MLflow logs that as the param "winter_months" itself.
            # Logging them here too made MLflow warn about two values for one param.
        }
    else:
        settings = {"alpha": alpha}
    with mlflow.start_run(run_name=name):
        mlflow.log_params(
            {
                "feature_set": name,
                "features": ",".join(columns),
                **settings,
                # What the model predicts; the forecast is the last reading plus this
                # (forecasting.temperature(), the same step in the test and live).
                "target": "tomorrow's mean minus the last reading before 18:00",
                # The baseline of the 20 % target, frozen on the validation days (MS2
                # review point B1). With it, runs from before and after the change can
                # be told apart: the older runs have no trend_factor.
                "target_baseline": "water_last + trend_factor * water_trend_3d",
                "trend_factor": baselines.TREND_FACTOR,
                # The frozen test period (MS3 editorial point B1): the test metrics of all
                # runs with the same two days are on the same days. Older runs do not
                # have these params; their test period ended with their newest label.
                "test_first": baselines.TEST_START.date().isoformat(),
                "test_last": baselines.TEST_END.date().isoformat(),
                "training_rows": len(rows),
                "first_row": rows.index.min().date().isoformat(),
                "last_row": rows.index.max().date().isoformat(),
                **versions,
                # The validation days of the gate (gate.validation_summary) and their
                # fingerprint: the next run can compare its validation MAE with this
                # one only if the fingerprint is the same (check G2).
                # validation_winter_days: how many of them are winter days (check G6).
                **{
                    key: summary[key]
                    for key in ("validation_days", "validation_first", "validation_last", "validation_md5", "validation_winter_days")
                },
            }
        )
        # Test results, and the validation error of every alpha that was tried (the
        # winter policy has none of its own: its parts are logged in their own runs).
        mlflow.log_metrics(flat_metrics(result["evaluation"]))
        mlflow.log_metrics({f"validation_mae_alpha_{a:g}": error for a, error in result["validation_mae"].items()})
        # The validation MAE of the procedure and of the two free forecasts (check G1), and
        # of the procedure and persistence on the winter days only (check G6). Logged for
        # every run, so the model page shows that the full model alone loses in winter.
        mlflow.log_metrics(
            {
                key: summary[key]
                for key in (
                    "validation_mae",
                    "validation_mae_persistence",
                    "validation_mae_row3",
                    "validation_mae_winter",
                    "validation_mae_winter_persistence",
                )
            }
        )
        # The tables behind the numbers, to read or compare later.
        mlflow.log_text(result["evaluation"].to_csv(), "evaluation.csv")
        mlflow.log_text(forecast_table(result["forecast"], rows).to_csv(), "test_forecasts.csv")
        # The final model, trained on all rows. input_example: a few real rows, so the
        # model page shows which columns the model expects (its "signature"). For the
        # winter policy one of them is the month of the forecast day (inputs_for).
        example = forecasting.inputs_for(rows.head(3), columns)
        # The signature also names the OUTPUT. The registered model returns tomorrow's
        # change (about -0.3 degC), not the temperature. Without a name, MLflow only
        # says "a number", and a reader could take it for the temperature (found in a
        # review on 15.11.2026). infer_signature reads the column names of the example
        # rows and the name of the example answers; the name is "change_degC". It
        # changes nothing in the model or its numbers, only the text on the model page.
        # The temperature is made by forecasting.temperature_for_rows(model, rows).
        model = result["model"]
        if isinstance(model, dict):  # the winter policy: its two pipelines
            change = winter_policy.choose(
                model["full"].predict(example[forecasting.input_columns(model["full"])]),
                model["winter"].predict(example[forecasting.input_columns(model["winter"])]),
                example[winter_policy.MONTH_COLUMN],
            )
        else:
            change = model.predict(example)
        signature = infer_signature(example, pd.Series(change, name=forecasting.MODEL_OUTPUT))
        if isinstance(model, dict):
            return log_policy(model, example, signature)
        info = mlflow.sklearn.log_model(model, name="model", input_example=example, signature=signature)
        return info.model_uri


def meets_target(evaluation: pd.DataFrame) -> bool:
    """The success criterion of the README: 20 % below the target baseline on all test days AND on the big-change days."""
    # The README has two targets, and both must be met (found in a review on 14.11.2026:
    # the first version checked only all test days). A window that is missing or has
    # no MAE counts as not met: a target cannot be met on days that were not tested.
    for window in ("test, all year", "test, change > 0.8"):
        if window not in evaluation.index:
            return False
        row = evaluation.loc[window]
        model, target = row.get("model"), row.get("target")
        if model is None or target is None or pd.isna(model) or pd.isna(target) or model > target:
            return False
    return True


def register(model_uri: str) -> str:
    """Register the model as a new version (without moving the alias); return the version."""
    import mlflow

    # str(): MLflow 3 gives the version as a number; the registry calls take text too.
    return str(mlflow.register_model(model_uri, MODEL_NAME).version)


def champion_version() -> str | None:
    """The version that has the alias "champion" right now, e.g. "3". None if there is none."""
    import mlflow
    from mlflow.exceptions import MlflowException

    client = mlflow.MlflowClient()
    # "No champion" must be CONFIRMED: only then may checks G2 and G3 be skipped. Any
    # other problem (DagsHub does not answer) is raised, and the gate says "error"
    # instead of "passed" (fail-closed, review of 17.11.2026).
    try:
        aliases = client.get_registered_model(MODEL_NAME).aliases  # e.g. {"champion": "3"}
    except MlflowException as error:
        # The only confirmed case: the registered model does not exist at all yet.
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    # .get(): None if the model exists but no version has the alias yet.
    return aliases.get(CHAMPION)


def champion_info(number: str | None = None) -> dict | None:
    """The current champion (or version `number`): its model, and the parameters and metrics of its run. None if there is none."""
    import mlflow
    import mlflow.pyfunc  # loads any version: a scikit-learn pipeline (v1-v8) or the winter policy

    # number: a version to read instead of the champion (python -m lakegeneva.monitoring.unseen --version 9).
    if number is None:
        number = champion_version()
    if number is None:
        return None
    client = mlflow.MlflowClient()
    version = client.get_model_version(MODEL_NAME, number)
    run = client.get_run(version.run_id)  # the run that trained the champion
    return {
        "version": version.version,
        # Loaded by its version NUMBER, not by the alias: if a person moved the alias in
        # between (track.py --promote), "@champion" could load another version than the
        # one whose metrics were just read, and G2 and G3 would compare two different
        # models (found in a review on 17.11.2026).
        # mlflow.pyfunc, not mlflow.sklearn: the champion can be an old version (one
        # scikit-learn pipeline) or the winter policy (two pipelines and a code file),
        # and pyfunc loads both. forecasting.temperature_for_rows reads its input
        # columns from the signature (19.12.2026, MS3 editorial point A2).
        "model": mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version.version}"),
        "params": run.data.params,
        "metrics": run.data.metrics,
    }


def decide(
    version: str, checks: dict, error: str | None, target_met: bool, checked_against: str | None
) -> tuple[bool, str | None]:
    """Write the result of the gate as tags of the version; move the alias if it passed.

    Returns (promoted?, error): the error can be new here (the champion changed).

    checked_against: the champion version the checks compared with (None: there was none).
    """
    import mlflow

    client = mlflow.MlflowClient()
    promote = error is None and gate.passes(checks)
    if promote:
        # The alias is read again right before it is moved. If a person moved it while
        # the gate ran (for example a rollback with track.py --promote), the checks were
        # made against another champion: this version is not promoted, and the next run
        # compares with the new champion. Without this, a retrain could undo a rollback
        # (review of 18.11.2026). str(): MLflow gives versions as numbers or text.
        try:
            now = champion_version()
        except Exception as problem:  # cannot read the alias: fail-closed
            now, error = "unknown", f"{type(problem).__name__}: {problem}"
        if str(now) != str(checked_against):
            promote = False
            error = error or f"the champion changed while the gate ran (checked against v{checked_against}, now v{now})"
    # "error": the gate could not check (not the same as "failed": the gate checked and said no).
    client.set_model_version_tag(MODEL_NAME, version, "gate", "passed" if promote else ("error" if error else "failed"))
    # One tag per check, so the model page shows WHY: e.g. "failed: largest difference 1.2 degC".
    for name, text in checks.items():
        client.set_model_version_tag(MODEL_NAME, version, f"gate_{name}", text)
    if error:
        client.set_model_version_tag(MODEL_NAME, version, "gate_error", error[:4000])
    # The gate is not the success criterion: a champion passed the gate, but it may still
    # miss the 20 % target. This tag says which.
    client.set_model_version_tag(MODEL_NAME, version, "target_20_percent", "met" if target_met else "not met")
    if promote:
        # Moving the alias is the promotion: the live forecast loads models:/<name>@champion.
        client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
        stamp_promotion(client, version)  # only reached if the move worked
    return promote, error


def stamp_promotion(client: object, version: str) -> None:
    """Write the time of the promotion to the version, right after the alias moved to it (3 tries)."""
    # The alias has already moved when this runs, so the promotion itself is done. But
    # without its time, a ROLLBACK by hand (to a version promoted in an earlier week)
    # would look old to week_check.py, and the next automatic retrain could undo it
    # (review of 21.12.2026). So a short problem at DagsHub gets two more tries, and a
    # longer one stops with a message that says what to do.
    # timespec="seconds": e.g. 2026-12-21T07:50:45+00:00, readable on the model page.
    stamp = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    for attempt in range(1, STAMP_TRIES + 1):
        try:
            client.set_model_version_tag(MODEL_NAME, version, PROMOTED_AT, stamp)
            return
        except Exception as problem:
            if attempt == STAMP_TRIES:
                raise RuntimeError(
                    f"the alias {CHAMPION} moved to v{version}, but its promotion time could not be saved "
                    f"after {STAMP_TRIES} tries ({type(problem).__name__}: {problem}). Promote v{version} again "
                    f"(workflow promote.yml), so that no automatic retrain this week undoes this promotion"
                ) from problem
            print(f"saving the promotion time of v{version} failed ({problem}), trying again in {STAMP_PAUSE_S} s", flush=True)
            time.sleep(STAMP_PAUSE_S)


def track(results: dict, rows: pd.DataFrame, data: dict, table: pd.DataFrame) -> dict:
    """Log every result of train.run(); register the winter policy and promote it if it passes the gate.

    rows: the rows with all features and a label (train.model_rows).
    data: the data version of the table, from feature_store.load_features().
    table: the whole feature table, for the checks on the newest days and the issue day.
    Returns the version, whether it was promoted, and the result of each check.
    """
    import mlflow
    import mlflow.pyfunc  # loads the registered candidate back

    mlflow.set_experiment(EXPERIMENT)
    # data: the version of the table that train.py really read (feature_store.py), with
    # the hash in data/features.dvc and the data tag (review point E1).
    versions = {"git_commit": git_commit(), **data}
    # The champion BEFORE this run, read once (MS3 editorial point B2, reviews of
    # 21.12.2026). Its weekly score on the days it never saw and the gate below use
    # exactly this version: read twice, the alias could move in between, and the two
    # would judge different versions. If it cannot be read here, it is read once more
    # before the score is written (see below); the gate uses that same result.
    previous, previous_problem = None, None
    try:
        previous = champion_info()
    except Exception as problem:
        previous_problem = f"{type(problem).__name__}: {problem}"
    monitoring = unseen.monitor(previous, previous_problem, table)
    write_problem = None
    decision = {}
    for name, result in results.items():
        # The validation days of the gate, for every result (logged for comparison),
        # from the walk-forward forecast that train.run made on the validation year.
        summary = gate.validation_summary(rows, result["validation_forecast"])
        model_uri = log_run(name, result, rows, versions, summary)
        # Only the served winter policy is a candidate for the live forecast. The full
        # and the water-only model are logged for the comparison (review point B2): they
        # are its two parts. Until 19.12.2026 (versions 1-8) the full model was
        # registered alone; it lost to persistence in the winter (MS3 editorial A2).
        if name != SERVED:
            continue
        # If the champion could not be read at the start, it is read ONCE more here, a few
        # minutes later (after the runs above were logged), before the score is written
        # and before the gate (second review of 21.12.2026). Without this, a short DagsHub
        # failure at the start lost the weekly score, while the gate read the champion
        # again and could promote a new version: the week check then skips the next
        # automatic retrain, so that week's score would never be made. The score and the
        # gate both use the result of this read, so they still judge the same version.
        if previous_problem is not None:
            try:
                previous, previous_problem = champion_info(), None
            except Exception as problem:
                previous_problem = f"{type(problem).__name__}: {problem}"
            monitoring = unseen.monitor(previous, previous_problem, table)
        # The weekly score goes on this run, the one of the new version ("log the ratio
        # with each weekly run", MS3 editorial summary). A failure to write it is kept
        # and reported at the end; it never stops the registration or the gate.
        write_problem = write_monitoring(monitoring)
        # Registered only on a proven data version: the DVC list confirms the table and
        # a commit or tag gives it back. Otherwise the model would point to no data
        # version (review point E1; registered with "unknown" in a review on 24.11.2026).
        # The runs above stay logged, so the numbers can still be compared.
        if not is_proven(versions):
            reason = (
                f"data version not proven (DVC match: {versions['data_matches_dvc']}, "
                f"commit: {versions['data_commit']}, tag: {versions['data_tag']}). For the checked-out table: "
                f"commit the pointer and run dvc pull. For an older version (--data-version): its DVC file list "
                f"is not on this computer, so it can be trained on and logged, but not registered"
            )
            decision = {"version": None, "promoted": False, "checks": {}, "error": reason}
            print(f"NOT registered: {reason}")
            continue
        version = register(model_uri)
        checks, error, checked_against = {}, None, None
        try:
            # The checks run on the model as it was loaded BACK from the registry: the
            # artifact that would become the champion (review of 17.11.2026).
            candidate = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}")
            # The champion that the weekly score used (read at the start, or once more
            # above). If both reads failed, the gate cannot compare: it says "error"
            # (fail-closed), never "passed", and nothing is promoted. Raised inside this
            # try on purpose, so it is caught below like any other gate problem.
            if previous_problem is not None:
                raise RuntimeError(f"the champion could not be read (twice): {previous_problem}")
            champion = previous
            checked_against = champion["version"] if champion else None
            # rows.index.max(): the newest row with a label, for the freshness check G5.
            checks = gate.run_checks(summary, candidate, champion, table, rows.index.max())
        except Exception as problem:
            # On purpose ANY problem: fail-closed, a check that could not run must never
            # count as passed.
            error = f"{type(problem).__name__}: {problem}"
        target_met = meets_target(result["evaluation"])
        promoted, error = decide(version, checks, error, target_met, checked_against)
        decision = {"version": version, "promoted": promoted, "checks": checks, "error": error}
        print(f"registered {MODEL_NAME} v{version}; gate {'passed: alias champion -> v' + version if promoted else 'NOT passed: champion unchanged'}; 20 % target {'met' if target_met else 'not met'}")
        for check, text in checks.items():
            print(f"  {check}: {text}")
        if error:
            print(f"  gate error: {error}")
    print(f"weekly score of the previous champion on its new days: {unseen.text(monitoring)}")
    if unseen.worse_than_persistence(monitoring):
        # Only a warning (GitHub shows it on the run page): a few days decide nothing.
        print("::warning::the previous champion was worse than persistence on its new days (see the run's monitoring metrics)")
    problems = [p for p in (monitoring["error"], f"writing it to MLflow: {write_problem}" if write_problem else None) if p]
    decision["monitoring"] = {"status": monitoring["status"], "error": "; ".join(problems) or None}
    print(
        f"data: {versions['features_file']} (md5 {versions['features_md5'][:8]}), DVC version: "
        f"{versions['data_matches_dvc']}, tag: {versions['data_tag']}, commit: {versions['data_commit'][:7]}"
    )
    print(f"runs logged to {mlflow.get_tracking_uri()}")
    return decision


def write_monitoring(monitoring: dict) -> str | None:
    """Log the weekly score (unseen.monitor) on the run that was just logged. Returns the error text, or None. Never raises."""
    import mlflow

    run_id, client = None, None
    try:
        # The run of the served policy, which log_run has just ended.
        run_id = mlflow.last_active_run().info.run_id
        client = mlflow.MlflowClient()
        status = monitoring["status"]
        summary = monitoring["summary"]
        # "prev_champion": the version that was the champion when this run started, NOT
        # the model of this run. With its version and last_row, and the data commit of
        # this run, the score can be made again later (unseen.py --version).
        client.log_param(run_id, "prev_champion_version", monitoring["version"])
        client.log_param(run_id, "prev_champion_last_row", monitoring["last_row"])
        if status == unseen.OK:
            client.log_param(run_id, "prev_champion_unseen_first", summary["first"])
            client.log_param(run_id, "prev_champion_unseen_last", summary["last"])
            client.log_metric(run_id, "prev_champion_unseen_days", summary["days"])
            client.log_metric(run_id, "prev_champion_missing_feature_days", summary["missing_feature_days"])
            client.log_metric(run_id, "prev_champion_no_label_days", summary["no_label_days"])
            numbers = {
                "prev_champion_unseen_mae": summary["mae_champion"],
                "prev_champion_unseen_mae_persistence": summary["mae_persistence"],
                "prev_champion_unseen_mae_target_baseline": summary["mae_target_baseline"],
                "prev_champion_unseen_diff_vs_persistence": summary["diff_vs_persistence"],
                "prev_champion_unseen_ratio_vs_persistence": summary["ratio_vs_persistence"],
            }
            # A number that does not exist (no day, or a ratio that is undefined) is left
            # out, never logged as 0.
            for key, value in numbers.items():
                if value is not None:
                    client.log_metric(run_id, key, value)
            if monitoring["per_day"] is not None and len(monitoring["per_day"]):
                client.log_text(run_id, monitoring["per_day"].to_csv(), "prev_champion_unseen_days.csv")
        # The tag LAST (second review of 21.12.2026): "ok" in MLflow only after every
        # number and the file above were really written. [:500]: an error text can be
        # long, and a tag value has a size limit.
        client.set_tag(run_id, "monitoring", status if status != unseen.FAILED else f"failed: {monitoring['error']}"[:500])
    except Exception as problem:
        error = f"{type(problem).__name__}: {problem}"
        # The tag then says that the writing failed, so MLflow never shows "ok" for a
        # score that is only half there. If even this fails (MLflow does not answer at
        # all), the run has no tag, and the red job still says what happened.
        if client is not None and run_id is not None:
            with contextlib.suppress(Exception):
                client.set_tag(run_id, "monitoring", f"failed: writing it to MLflow: {error}"[:500])
        return error
    return None


def promote_by_hand(version: str) -> None:
    """Move the alias "champion" to a version after a person checked it."""
    # When the gate cannot decide (for example the champion was trained before this gate
    # existed, so its validation MAE has no fingerprint, or old labels changed), the
    # new version is not promoted. A person looks at the tags and the numbers of the
    # version in MLflow and, if it is fine, promotes it with this command. The tag
    # says that a person decided, not the gate.
    # Normally it runs in the workflow promote.yml, which waits while a retrain runs
    # (same concurrency group): started from a laptop during a retrain, the retrain
    # could overwrite it between its last check and its alias write (review of
    # 20.11.2026). So from a laptop only when no Retrain run is in progress.
    import mlflow

    client = mlflow.MlflowClient()
    client.get_model_version(MODEL_NAME, version)  # stops with an error if the version does not exist
    client.set_model_version_tag(MODEL_NAME, version, "gate", "promoted by hand")
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    stamp_promotion(client, version)  # a rollback is a promotion too: no automatic retrain this week undoes it
    print(f"alias {CHAMPION} -> {MODEL_NAME} v{version} (promoted by hand)")


def main() -> None:
    # Command-line options; __doc__ (the text at the top) becomes the --help text.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--promote", required=True, metavar="VERSION", help="the model version to promote by hand")
    args = parser.parse_args()
    promote_by_hand(args.promote)


# Runs main() only when the file is started as a script, not when it is imported
# (train.py and the tests import this file).
if __name__ == "__main__":
    main()
