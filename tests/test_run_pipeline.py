"""Tests for run_pipeline.py: all steps of the feature pipeline, in the right order."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
# No test here downloads anything: each step's main() is replaced by a small fake.
# The real steps have their own tests in the other test files.
import re
import sys
from pathlib import Path

import pytest

from lakegeneva.features import (
    build_features,
    ingest_water,
    ingest_weather,
    ingest_weather_runs,
    ingest_weather_single,
    run_pipeline,
)
from tests.workflow_yaml import crons  # the schedule as GitHub reads it

ALL_STEPS = [ingest_water, ingest_weather_runs, ingest_weather, ingest_weather_single, build_features]
WORKFLOW = Path(__file__).parent.parent / ".github" / "workflows" / "feature-pipeline.yml"


def record_steps(monkeypatch) -> list:
    """Replace each step's main() by a fake that only writes down that it ran."""
    # monkeypatch changes something for one test and puts it back afterwards.
    ran = []
    for step in ALL_STEPS:
        # step=step gives each fake its own step (otherwise all would see the last one).
        monkeypatch.setattr(step, "main", lambda step=step: ran.append(step))
    # The command line of a normal start: the program name and no options.
    monkeypatch.setattr(sys, "argv", ["run_pipeline"])
    return ran


def test_all_steps_run_and_the_table_comes_last(monkeypatch):
    ran = record_steps(monkeypatch)

    run_pipeline.main()

    # Every step ran exactly once, and the table is built after all the downloads.
    assert sorted(ran, key=ALL_STEPS.index) == ALL_STEPS
    assert ran[-1] is build_features


def test_a_failed_step_stops_the_run(monkeypatch):
    ran = record_steps(monkeypatch)

    def fail():
        raise OSError("the API does not answer")

    # The second step fails, after the water download has worked.
    monkeypatch.setattr(ingest_weather_runs, "main", fail)

    # pytest.raises: the test passes only if the error comes out of main(). This is
    # what makes "docker run" end with an error code.
    with pytest.raises(OSError):
        run_pipeline.main()
    # Only the water download ran: no later step, and no table from incomplete data.
    assert ran == [ingest_water]


@pytest.mark.parametrize("problem", [OSError("TLS handshake timed out"), SystemExit("The API returned no forecast values.")])
def test_a_failed_audit_copy_warns_and_the_run_goes_on(monkeypatch, capsys, problem):
    # The newest forecast is only an audit copy: as in the daily job, its failure is a
    # warning, and the table is still built (review of 30.11.2026).
    ran = record_steps(monkeypatch)

    def fail():
        raise problem

    monkeypatch.setattr(ingest_weather, "main", fail)

    run_pipeline.main()

    assert ran == [ingest_water, ingest_weather_runs, ingest_weather_single, build_features]
    assert "WARNING: lakegeneva.features.ingest_weather failed" in capsys.readouterr().out
    # Only this step: every other one still stops the run (test above).
    assert run_pipeline.OPTIONAL_STEPS == (ingest_weather,)


def test_help_stops_before_anything_is_downloaded(monkeypatch):
    # CI starts "run_pipeline --help" in the image: it must not call the APIs.
    ran = record_steps(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run_pipeline", "--help"])

    # argparse prints the help text and ends the program with exit code 0 (no error).
    with pytest.raises(SystemExit) as stop:
        run_pipeline.main()

    assert stop.value.code == 0
    assert ran == []


def test_the_daily_job_has_the_same_steps_in_the_same_order():
    # The daily job lists its steps in the workflow file, this file lists them in
    # STEPS. Read the script names from the workflow, e.g. "ingest_water".
    in_workflow = re.findall(r"src/lakegeneva/features/(\w+)\.py", WORKFLOW.read_text(encoding="utf-8"))
    # step.__name__ is the full name "lakegeneva.features.ingest_water"; keep the last part.
    in_steps = [step.__name__.split(".")[-1] for step in run_pipeline.STEPS]

    assert in_workflow == in_steps


def test_the_daily_job_stores_data_only_after_a_good_build():
    # GitHub cannot run here, so this reads the workflow file as text. read_text
    # turns Windows line ends into \n, so the test works on every computer.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # The build step has the name (id) that the store step asks about.
    assert "- name: Build the feature table\n        id: build\n" in workflow
    # A failed build must not save new raw files next to an old feature table.
    assert (
        "- name: Store the new data version\n"
        "        if: always() && steps.build.outcome == 'success' && github.ref == 'refs/heads/main'\n"
    ) in workflow


def test_only_the_main_branch_publishes_data_and_pushes():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # The step that runs dvc push and git push origin HEAD:main.
    step = workflow[workflow.index("- name: Store the new data version") :]
    step = step[: step.index("- name:", 1)]  # up to the next step
    assert "git push origin HEAD:main" in step
    # Its condition names the main branch: a run on another branch must never push its
    # commits to main (found in a review on 18.11.2026).
    condition = next(line for line in step.splitlines() if line.strip().startswith("if:"))
    assert "github.ref == 'refs/heads/main'" in condition


def test_the_data_version_is_named_and_tagged_after_its_issue_day():
    workflow = WORKFLOW.read_text(encoding="utf-8")
    step = workflow[workflow.index("- name: Store the new data version") :]
    step = step[: step.index("- name:", 1)]  # up to the next step
    # The issue day comes from the build step (build_features.py), not from the clock of
    # the run (review point A1: GitHub often commits after midnight).
    assert "ISSUE_DAY: ${{ steps.build.outputs.issue_day }}" in step
    assert 'git commit -m "chore(data): daily update ${ISSUE_DAY' in step
    assert "date +" not in step
    # The pointer this run built is read before the rebase, the tag is made on the commit
    # to publish (checked against it), and main and the tag are pushed together
    # atomically: both or neither (review of 25.11.2026; the push itself is tested in
    # test_tag_data.py with a remote that refuses the tag).
    built = step.index("BUILT=$(git show HEAD:data/features.dvc")
    rebase = step.index("git pull --rebase origin main")
    tag = step.index('lakegeneva.features.tag_data "$ISSUE_DAY" --expect "$BUILT" --commit HEAD')
    push = step.index('git push --atomic origin HEAD:main "refs/tags/data-$ISSUE_DAY"')
    assert built < rebase < tag < push
    # No separate tag push that could fail after main was already pushed.
    assert 'git push origin "refs/tags/' not in step


def test_a_catch_up_run_later_in_the_night_runs_only_if_the_evening_is_not_on_time():
    # MS2 review point E4: a second run against late data. On 6 of 16 evenings
    # (11.-26.11.2026) the evening run came before BAFU had the readings of the day.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    # Two schedules: the evening run and the catch-up run later in the night.
    # Active lines, not only the text in a comment (review of 30.11.2026).
    # Off the full hour since 21.12.2026 (MS3 editorial point A1).
    for cron in (r"29 19 \* \* \*", r"29 3 \* \* \*"):
        assert re.search(rf'^\s*- cron: "{cron}"\s*$', workflow, re.MULTILINE), cron
    # And under on: schedule: when read as YAML, the way GitHub reads it (review of 01.12.2026).
    assert crons(WORKFLOW) == ["29 19 * * *", "29 3 * * *"]
    # The check runs in EVERY scheduled run and in a manual catch-up run: GitHub starts
    # both schedules hours late and in any order, so whichever comes second must see
    # that the first one was on time (review of 27.11.2026).
    check = workflow[workflow.index("  ready:") : workflow.index("  features:")]
    assert "if: github.event_name == 'schedule' || inputs.catch_up" in check
    # It looks at the branch tip after the wait, not at the commit that started the run,
    # and notes that commit for the build (review of 27.11.2026: a queued run checked
    # old pointers, and two pointer commits conflicted).
    assert "ref: ${{ github.ref }}" in check
    assert 'echo "sha=$(git rev-parse HEAD)"' in check
    assert "sha: ${{ steps.tip.outputs.sha }}" in check
    # It gets only the table (not the raw files) and asks whether the evening is on time.
    assert "run: dvc pull data/features.dvc" in check
    assert "check_fresh --require-on-time" in check
    assert 'echo "needed=false"' in check and 'echo "needed=true"' in check
    assert "needed: ${{ steps.check.outputs.needed }}" in check
    # The pipeline job waits for the check and runs if the check was skipped (a manual
    # run), if it says "needed", or if it failed. Never when it says "on time".
    job = workflow[workflow.index("  features:") :]
    header = job[: job.index("steps:")]
    assert "needs: ready" in header
    condition = next(line for line in header.splitlines() if line.strip().startswith("if:"))
    for part in (
        "!cancelled()",
        "needs.ready.result == 'skipped'",
        "needs.ready.outputs.needed == 'true'",
        "needs.ready.result == 'failure'",
    ):
        assert part in condition
    # And it builds on exactly the commit the check looked at (or the branch tip).
    checkout = job[job.index("- uses: actions/checkout@v7") : job.index("- uses: astral-sh/setup-uv")]
    assert "ref: ${{ needs.ready.outputs.sha || github.ref }}" in checkout
    assert "fetch-depth: 0" in checkout
    # A manual run can be a catch-up run too (to try it), off by default.
    assert "catch_up:" in workflow and "type: boolean" in workflow and "default: false" in workflow


def test_only_the_audit_copy_may_fail_without_turning_the_job_red():
    # The newest forecast (audit copy) is not used by the model. Its download failed on
    # 14.11, 23.11 and 30.11.2026 (Open-Meteo TLS timeouts) and turned the whole job red,
    # although the data was stored. Now it may fail, but a warning records the gap.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    job = workflow[workflow.index("  features:") :]
    audit = job[job.index("- name: Save the newest forecast (audit copy)") :]
    audit = audit[: audit.index("- name:", 1)]
    assert "id: audit" in audit
    assert "continue-on-error: true" in audit
    warn = job[job.index("- name: Warn if the audit copy is missing") :]
    warn = warn[: warn.index("- name:", 1)]
    assert "if: always() && steps.audit.outcome == 'failure'" in warn
    assert "::warning title=Audit copy missing::" in warn
    # It is the only step that may fail quietly: the downloads and steps the model
    # needs still turn the job red.
    assert job.count("continue-on-error: true") == 1
