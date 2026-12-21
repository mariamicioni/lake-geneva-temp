"""Checks of the weekly retrain workflow. GitHub cannot run here, so the file is read as text."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import re  # finds a schedule line that is active, not inside a comment
from pathlib import Path

import pytest

from tests.workflow_yaml import crons  # the schedule as GitHub reads it

WORKFLOW = Path(__file__).parent.parent / ".github" / "workflows" / "retrain.yml"
PROMOTE = Path(__file__).parent.parent / ".github" / "workflows" / "promote.yml"


def test_retraining_is_scheduled_weekly_and_can_be_started_by_hand():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # The MS3 requirement: retraining starts on its own, not only by hand. An active line,
    # not only the text: with the schedule commented out ("# - cron: ...") the old
    # check of the text still passed (review of 30.11.2026).
    assert re.search(r'^\s*- cron: "37 6 \* \* 1"\s*$', workflow, re.MULTILINE)  # every Monday, 06:37 UTC
    # And read as YAML, the way GitHub reads it: the time must be under on: schedule:
    # (a misspelled key passed the text check above; review of 01.12.2026).
    assert crons(WORKFLOW) == ["37 6 * * 1"]
    assert re.search(r"^\s*workflow_dispatch:", workflow, re.MULTILINE)


def active(workflow: str) -> str:
    """The workflow without its comment lines: a step that is commented out does not run."""
    # Before, the tests searched the whole text, so a step that was commented out still
    # counted (review of 01.12.2026: the freshness check commented out, all tests passed).
    return "\n".join(line for line in workflow.splitlines() if not line.strip().startswith("#"))


def test_retraining_reads_the_feature_store_and_runs_the_training_pipeline():
    workflow = active(WORKFLOW.read_text(encoding="utf-8"))
    # Only the feature table comes from the bucket, then the same script as on the laptop.
    assert "dvc pull data/features.dvc" in workflow
    assert "python src/lakegeneva/training/train.py" in workflow
    # The step of the main branch is not --no-mlflow: that run must be logged and registered.
    assert "--no-mlflow" not in step(workflow, "Train, test and register the model")


def step(workflow: str, name: str) -> str:
    """The lines of one step of the workflow, from its name up to the next step, without comments."""
    text = workflow[workflow.index(f"- name: {name}") :]
    end = text.find("- name:", 1)  # -1 if it is the last step
    text = text if end == -1 else text[:end]
    # Comment lines are left out: the comment ABOVE the next step would otherwise count
    # as part of this step (it names --no-mlflow, for example).
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))


def test_only_the_main_branch_logs_and_registers():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # A run on another branch must never register a model or move the alias (found in a
    # review on 18.11.2026): the registering step runs only on main ...
    register = step(workflow, "Train, test and register the model")
    assert "if: github.ref == 'refs/heads/main'" in register
    # ... and the step for every other branch trains with --no-mlflow and gets no token.
    other = step(workflow, "Train and test only")
    assert "if: github.ref != 'refs/heads/main'" in other
    assert "train.py --no-mlflow" in other
    assert "MLFLOW_TRACKING_PASSWORD" not in other


def test_training_stops_if_the_feature_table_is_old():
    # Only active lines: the check must really run, not only be named in a comment.
    workflow = active(WORKFLOW.read_text(encoding="utf-8"))
    # The freshness check runs after the table is pulled and before the training, so an
    # old table is never trained on or registered (found in a review on 15.11.2026).
    # .index() gives the position of the text in the file: the steps run top to bottom.
    pull = workflow.index("dvc pull data/features.dvc")
    check = workflow.index("python -m lakegeneva.features.check_fresh")
    training = workflow.index("python src/lakegeneva/training/train.py")
    assert pull < check < training


def test_the_token_comes_only_from_the_secret():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # The token is handed over as an environment variable from GitHub's secrets, never
    # written into the file itself.
    assert "MLFLOW_TRACKING_PASSWORD: ${{ secrets.MLFLOW_TRACKING_PASSWORD }}" in workflow
    assert workflow.count("MLFLOW_TRACKING_PASSWORD:") == 1
    # The job only reads the repository: retraining never commits anything.
    assert "contents: read" in workflow


def test_a_promotion_by_hand_waits_for_a_running_retrain():
    retrain = WORKFLOW.read_text(encoding="utf-8")
    promote = PROMOTE.read_text(encoding="utf-8")
    # Both workflows use the same concurrency group, so GitHub runs them one after the
    # other: a retrain can never overwrite a promotion made while it runs (found in a
    # review on 20.11.2026).
    assert 'group: retrain' in retrain and 'group: retrain' in promote
    # Started by hand only, with the version as an input; only from the main branch.
    assert "workflow_dispatch:" in promote and "schedule:" not in promote
    assert crons(PROMOTE) == []
    assert "if: github.ref == 'refs/heads/main'" in promote
    # The typed version reaches the command through an environment variable, never
    # written into the command itself (no script injection) ...
    run = step(promote, "Move the alias champion to the version")
    assert "VERSION: ${{ inputs.version }}" in run
    assert 'track.py --promote "$VERSION"' in run
    assert "${{ inputs.version }}" not in next(line for line in run.splitlines() if "run:" in line)
    # ... and the token comes only from the secret.
    assert "MLFLOW_TRACKING_PASSWORD: ${{ secrets.MLFLOW_TRACKING_PASSWORD }}" in promote


# --- At most one automatic retrain per week (training/week_check.py, reviews of 21.12.2026) ---


def jobs() -> dict:
    """The jobs of the retrain workflow as GitHub reads them."""
    import yaml  # PyYAML, installed with MLflow

    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def triggers() -> dict:
    import yaml

    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return workflow.get(True, workflow.get("on"))  # PyYAML reads the key `on` as True


def evaluate(condition: str, scope: dict, success: str) -> bool:
    """A GitHub `if:` turned into Python word by word, evaluated with only the names in `scope`.

    success: what success() means for this job, as Python: "True" for a job with no
    "needs", "(week == 'success')" for the job after the check.
    """
    expression = condition.strip()
    if expression.startswith("${{"):
        expression = expression.removeprefix("${{").removesuffix("}}")
    # GitHub's rule: a condition without a status function gets "success() &&" in front,
    # and success() is false when a job in "needs" was skipped or failed.
    if not re.search(r"\b(success|failure|always|cancelled)\(\)", expression):
        expression = f"success() && ({expression})"
    for github, python in (
        ("!cancelled()", "True"),  # the run was not cancelled by hand
        ("success()", success),
        ("&&", " and "),
        ("||", " or "),
        ("needs.week.outputs.needed", "needed"),
        ("needs.week.result", "week"),
        ("github.event_name", "event"),
        ("inputs.source", "source"),
    ):
        expression = expression.replace(github, python)
    names = set(re.findall(r"[A-Za-z_]+", re.sub(r"'[^']*'", "", expression)))
    assert names <= {"True", "and", "or", *scope}, names
    return bool(eval(expression, {"__builtins__": {}}, scope))


def test_the_scheduler_and_a_person_are_told_apart_by_an_input():
    inputs = triggers()["workflow_dispatch"]["inputs"]
    # The Run workflow button defaults to "manual": a person always trains.
    assert inputs["source"]["type"] == "choice"
    assert inputs["source"]["options"] == ["manual", "cloud-scheduler"]
    assert inputs["source"]["default"] == "manual"
    # The scheduler also sends the time it asked; GitHub refuses undeclared inputs (HTTP 422).
    assert inputs["requested_at"]["type"] == "string" and inputs["requested_at"]["required"] is False
    assert set(inputs) == {"source", "requested_at"}


@pytest.mark.parametrize(
    ("event", "source", "expected"),
    [
        ("schedule", "", True),  # GitHub's own Monday run (no inputs)
        ("workflow_dispatch", "cloud-scheduler", True),  # the scheduler in Google Cloud
        ("workflow_dispatch", "manual", False),  # a person: always trains, no check
    ],
)
def test_only_automatic_runs_check_the_week(event, source, expected):
    assert "needs" not in jobs()["week"]  # the first job: success() is simply true
    assert evaluate(jobs()["week"]["if"], {"event": event, "source": source}, "True") is expected


@pytest.mark.parametrize(
    ("week", "needed", "expected"),
    [
        ("skipped", "", True),  # a run by hand
        ("success", "true", True),  # no model promoted this week yet
        ("success", "false", False),  # this week's model is already promoted: stop, green
        ("failure", "", True),  # the check job itself broke: train, and show the problem
        # Only an explicit "false" stops: a check that gave no answer or a strange one
        # must not skip the retrain silently (review of 21.12.2026).
        ("success", "", True),
        # (Not "False": GitHub compares texts without case, so 'False' equals 'false'.)
        ("success", "maybe", True),
    ],
)
def test_the_training_runs_unless_this_weeks_model_is_promoted(week, needed, expected):
    train = jobs()["train"]
    assert train["needs"] == "week"
    assert evaluate(train["if"], {"week": week, "needed": needed}, "(week == 'success')") is expected


def test_the_week_check_never_blocks_the_training_and_needs_no_token():
    week = jobs()["week"]
    check = next(s for s in week["steps"] if s.get("id") == "check")
    assert week["outputs"]["needed"] == "${{ steps.check.outputs.needed }}"
    # A broken or hanging check means: train (a whole command line, not a comment).
    commands = [line.strip() for line in check["run"].splitlines() if not line.strip().startswith("#")]
    assert 'timeout 3m uv run --locked python -m lakegeneva.training.week_check || echo "needed=true" >> "$GITHUB_OUTPUT"' in commands
    assert week["timeout-minutes"] >= 5
    # The registry is public to read: the token stays in the one step that writes.
    assert "MLFLOW_TRACKING_PASSWORD" not in str(week)
    assert check["env"]["MLFLOW_TRACKING_URI"] == "https://dagshub.com/mariamicioni/lake-geneva-temp.mlflow"
