"""Checks of the job "forecast" in the feature pipeline workflow. GitHub cannot run here, so the file is read as YAML."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import re  # finds the names left in a condition
from pathlib import Path

import pytest
import yaml  # PyYAML: reads the workflow the way GitHub reads it (installed with MLflow)

from tests.workflow_yaml import crons  # the schedule as GitHub reads it

WORKFLOW = Path(__file__).parent.parent / ".github" / "workflows" / "feature-pipeline.yml"


def job() -> dict:
    """The job "forecast" as GitHub reads it."""
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["forecast"]


def runs(condition: str, ready: str, features: str, ref: str = "refs/heads/main") -> bool:
    """Would GitHub start the job? The `if:` of the workflow, evaluated for the results of the two jobs before it."""
    # The condition is a GitHub expression. It is turned into the same Python
    # expression word by word, then evaluated with only these three names, so the test
    # follows the real line of the workflow and not a copy of it.
    expression = condition.strip()
    assert expression.startswith("${{") and expression.endswith("}}")
    expression = expression[3:-2]
    # GitHub's own rule: a condition without a status function (success(), failure(),
    # always(), cancelled()) gets "success() &&" in front, and success() is false when a
    # "needs" job was skipped or failed. Without this rule here, deleting !cancelled()
    # from the workflow would go unnoticed, and GitHub would then skip the retry after
    # an on-time evening (review of 19.12.2026; GitHub docs, "Status check functions").
    if not re.search(r"\b(success|failure|always|cancelled)\(\)", expression):
        expression = f"success() && ({expression})"
    for github, python in (
        ("!cancelled()", "True"),  # the run was not cancelled by hand
        ("success()", "(ready == 'success' and features == 'success')"),
        ("&&", " and "),
        ("||", " or "),
        ("needs.features.result", "features"),
        ("needs.ready.result", "ready"),
        ("github.ref", "ref"),
    ):
        expression = expression.replace(github, python)
    # Nothing else may be left outside the quoted texts: an unknown name would mean
    # that the workflow asks something this test does not know.
    names = set(re.findall(r"[A-Za-z_]+", re.sub(r"'[^']*'", "", expression)))
    assert names <= {"True", "and", "or", "features", "ready", "ref"}, names
    # eval() of a text from our own workflow file, with no built-in functions and only
    # the three names above: it can compare texts, nothing else.
    return eval(expression, {"__builtins__": {}}, {"features": features, "ready": ready, "ref": ref})


@pytest.mark.parametrize(
    ("ready", "features", "ref", "expected"),
    [
        # The normal evening: the check said "needed", the data was stored.
        ("success", "success", "refs/heads/main", True),
        # The evening was already on time, so "features" had nothing to do: the forecast
        # job must still run, because it is the retry of a failed forecast (review of
        # 19.12.2026: GitHub skips a job whose "needs" job was skipped, unless the
        # condition says otherwise).
        ("success", "skipped", "refs/heads/main", True),
        # A manual run without catch_up: no check, the data is built, then the forecast.
        ("skipped", "success", "refs/heads/main", True),
        # The check itself failed, "features" ran to show the problem and worked.
        ("failure", "success", "refs/heads/main", True),
        # The data job turned red, for example only because the 06 UTC weather download
        # (experiments only) failed: the forecast still runs, and predict.py itself
        # refuses data that DVC does not prove or that lacks tonight's row (review of
        # 19.12.2026: a first version blocked the forecast here).
        ("success", "failure", "refs/heads/main", True),
        ("failure", "failure", "refs/heads/main", True),
        ("failure", "skipped", "refs/heads/main", True),
        # A run of another branch publishes nothing, like the job "features".
        ("success", "success", "refs/heads/test", False),
        ("success", "skipped", "refs/heads/test", False),
        ("success", "failure", "refs/heads/test", False),
    ],
)
def test_the_forecast_job_runs_after_the_data_job_whatever_its_result(ready, features, ref, expected):
    assert job()["needs"] == ["ready", "features"]
    assert runs(job()["if"], ready, features, ref) is expected


def step(name_part: str) -> dict:
    """The one step of the job whose name contains `name_part`."""
    found = [s for s in job()["steps"] if name_part in s.get("name", "")]
    assert len(found) == 1, name_part
    return found[0]


def test_the_forecast_job_reads_the_new_data_version_and_the_registry():
    steps = job()["steps"]
    checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout"))
    # The branch tip after the data push (not the commit that started the run), with the
    # whole history, so the forecast can name the commit of its data version.
    assert checkout["with"] == {"ref": "${{ github.ref }}", "fetch-depth": 0}
    assert step("Get the feature table")["run"].strip() == "dvc pull data/features.dvc"
    # With MLflow (the dev group), like retrain.yml: not --no-dev.
    assert step("Install the exact versions")["run"].strip() == "uv sync --locked"
    env = step("Forecast tomorrow")["env"]
    assert env["MLFLOW_TRACKING_PASSWORD"] == "${{ secrets.MLFLOW_TRACKING_PASSWORD }}"
    assert env["GOOGLE_APPLICATION_CREDENTIALS"] == "${{ runner.temp }}/gcp-key.json"
    assert env["JOB_STARTED_AT"] == "${{ steps.start.outputs.at }}"


def test_the_catch_up_run_is_the_last_chance():
    # The catch-up run (03:00 UTC, or a manual catch-up run) passes --last-chance: a
    # still delayed evening turns the job red there, so a missing forecast sends an email.
    forecast = step("Forecast tomorrow")
    assert "0 3 * * *" in crons(WORKFLOW)
    assert forecast["env"]["LAST_CHANCE"] == "${{ github.event.schedule == '0 3 * * *' || inputs.catch_up == true }}"
    script = forecast["run"]
    assert 'if [ "$LAST_CHANCE" = "true" ]; then ARGS="$ARGS --last-chance"; fi' in script
    assert "python -m lakegeneva.inference.predict $ARGS" in script


def test_the_evening_is_decided_once_and_handed_to_the_forecast():
    # The job "ready" names the service evening S once; check_fresh and predict.py both
    # get that S, so a run that crosses 19:00 UTC between the two jobs cannot check one
    # evening and forecast another (review of 19.12.2026).
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    ready = workflow["jobs"]["ready"]
    assert ready["outputs"]["service"] == "${{ steps.check.outputs.service }}"
    check = next(s for s in ready["steps"] if s.get("id") == "check")["run"]
    assert 'echo "service=$SERVICE" >> "$GITHUB_OUTPUT"' in check
    assert 'check_fresh --require-on-time --service-day "$SERVICE"' in check
    # SERVICE is set before it is used.
    assert check.index("SERVICE=$(") < check.index('--service-day "$SERVICE"')
    forecast = step("Forecast tomorrow")
    assert forecast["env"]["SERVICE_DAY"] == "${{ needs.ready.outputs.service }}"
    # Without the job "ready" (a manual run) SERVICE_DAY is empty: then the clock names S.
    assert 'if [ -n "$SERVICE_DAY" ]; then ARGS="$ARGS --service-day $SERVICE_DAY"; fi' in forecast["run"]
    # The last freshness check of the job "features" judges the same evening.
    fresh = next(s for s in workflow["jobs"]["features"]["steps"] if s.get("name") == "Check that the data is fresh")
    assert fresh["env"]["SERVICE_DAY"] == "${{ needs.ready.outputs.service }}"
    assert 'if [ -n "$SERVICE_DAY" ]; then ARGS="--service-day $SERVICE_DAY"; fi' in fresh["run"]
    assert "python -m lakegeneva.features.check_fresh $ARGS" in fresh["run"]


def test_the_forecast_job_only_reads():
    # It never pushes: less than the workflow's "contents: write". actions: read lets it
    # ask GitHub when the run was created (MS3 editorial point A1).
    assert job()["permissions"] == {"contents": "read", "actions": "read"}


def test_every_run_notes_its_times_and_who_started_it():
    start = step("Note when this job started")
    assert start["id"] == "start"
    assert start["env"]["GH_TOKEN"] == "${{ github.token }}"
    # GitHub's creation time of the run, from its API; "unknown" if that fails, so the
    # forecast is never blocked by its own log. The fallback replaces the whole answer
    # (an error answer can print "null" first), and only one clean time stamp passes
    # (reviews of 20.12.2026: two lines in the output file stopped the job).
    assert (
        'CREATED=$(timeout 10s gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID" --jq .created_at) '
        "|| CREATED=unknown" in start["run"]
    )
    assert '[[ "$CREATED" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$ ]] || CREATED=unknown' in start["run"]
    assert start["run"].index("|| CREATED=unknown") < start["run"].index('echo "created=$CREATED"')
    assert 'echo "created=$CREATED" >> "$GITHUB_OUTPUT"' in start["run"]
    env = step("Forecast tomorrow")["env"]
    assert env["RUN_CREATED_AT"] == "${{ steps.start.outputs.created }}"
    assert env["REQUESTED_AT"] == "${{ inputs.requested_at }}"
    inputs = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))[True]["workflow_dispatch"]["inputs"]
    assert inputs["source"] == {
        "description": "Who starts this run (leave manual when you start it yourself)",
        "type": "choice",
        "options": ["manual", "cloud-scheduler"],
        "default": "manual",
    }
    assert inputs["requested_at"]["type"] == "string" and inputs["requested_at"]["default"] == ""


@pytest.mark.parametrize(
    ("event", "source", "expected"),
    [
        ("schedule", "", "github-schedule"),
        ("workflow_dispatch", "cloud-scheduler", "cloud-scheduler"),
        ("workflow_dispatch", "manual", "manual"),
        # An old manual run without the input (or a re-run of one) still says "manual".
        ("workflow_dispatch", "", "manual"),
    ],
)
def test_the_source_of_a_run_is_named_from_the_real_expression(event, source, expected):
    # The GitHub expression of the workflow, turned into Python word by word (like runs()
    # above): "a && b || c" picks b when a is true, otherwise c. An empty text counts as false.
    expression = step("Forecast tomorrow")["env"]["RUN_SOURCE"].strip()
    assert expression.startswith("${{") and expression.endswith("}}")
    expression = expression[3:-2]
    for github, python in (("&&", " and "), ("||", " or "), ("github.event_name", "event"), ("inputs.source", "source")):
        expression = expression.replace(github, python)
    names = set(re.findall(r"[A-Za-z_]+", re.sub(r"'[^']*'", "", expression)))
    assert names <= {"and", "or", "event", "source"}, names
    assert eval(expression, {"__builtins__": {}}, {"event": event, "source": source}) == expected
