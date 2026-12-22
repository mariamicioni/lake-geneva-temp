"""Checks of deploy/: the scheduler and the web page in Google Cloud.

Google cannot run here, so the files are read as YAML and text, or run with a fake gcloud.
"""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml  # PyYAML: a Google Workflow is a YAML file

from lakegeneva.app import reader
from lakegeneva.features import bafu_check, check_fresh
from tests.workflow_yaml import crons

ROOT = Path(__file__).parent.parent
DISPATCH = ROOT / "deploy" / "dispatch.yaml"
SETUP = ROOT / "deploy" / "setup.sh"
PAGE = ROOT / "deploy" / "page.sh"
FEATURE_PIPELINE = ROOT / ".github" / "workflows" / "feature-pipeline.yml"
RETRAIN = ROOT / ".github" / "workflows" / "retrain.yml"


def steps() -> dict:
    """The steps of the Workflow by name (each step is a one-key map in a list)."""
    workflow = yaml.safe_load(DISPATCH.read_text(encoding="utf-8"))
    return {name: body for step in workflow["main"]["steps"] for name, body in step.items()}


def jobs() -> dict:
    assigned = {key: value for item in steps()["init"]["assign"] for key, value in item.items()}
    return assigned["jobs"]


def declared_inputs(path: Path) -> set[str]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    triggers = workflow.get(True, workflow.get("on"))  # PyYAML reads the key `on` as True
    return set(triggers["workflow_dispatch"]["inputs"])


def strings(tree: object, path: str = "") -> list[tuple[str, str]]:
    """Every text in the Workflow with its place, e.g. ("dispatch.try.args.url", "${...}")."""
    if isinstance(tree, dict):
        return [found for key, value in tree.items() for found in strings(value, f"{path}.{key}" if path else str(key))]
    if isinstance(tree, list):
        return [found for index, value in enumerate(tree) for found in strings(value, f"{path}[{index}]")]
    return [(path, tree)] if isinstance(tree, str) else []


# --- The Workflow (deploy/dispatch.yaml) ---------------------------------------------------


def test_the_workflow_knows_exactly_three_jobs_and_what_each_starts():
    # A job name, not a file: a scheduler job cannot start anything else (review of 21.12.2026).
    assert set(jobs()) == {"evening", "morning", "retrain"}
    assert jobs()["evening"] == {"workflow": "feature-pipeline.yml", "inputs": {}, "not_before_utc_hour": 19}
    # The morning catch-up is the last chance; the value as text, as GitHub's API takes it.
    assert jobs()["morning"] == {"workflow": "feature-pipeline.yml", "inputs": {"catch_up": "true"}, "not_before_utc_hour": -1}
    assert jobs()["retrain"] == {"workflow": "retrain.yml", "inputs": {}, "not_before_utc_hour": -1}
    # An unknown name stops the execution.
    refuse = steps()["refuse_unknown_job"]["switch"][0]
    assert refuse["condition"] == "${not(job_name in jobs)}"
    assert "raise" in refuse["steps"][0]["stop_unknown_job"]


def test_every_input_it_sends_is_declared_in_the_github_workflow():
    # GitHub refuses undeclared inputs (HTTP 422). The Workflow adds source and requested_at.
    body = steps()["dispatch"]["try"]["args"]["body"]
    assert body["ref"] == "main"
    assert body["inputs"] == "${github_inputs}"
    assigned = {key: value for item in steps()["note_the_time"]["assign"] for key, value in item.items()}
    assert assigned["extra_inputs"] == {"source": "cloud-scheduler", "requested_at": "${requested_at}"}
    assert assigned["github_inputs"] == "${map.merge(job.inputs, extra_inputs)}"
    files = {"feature-pipeline.yml": FEATURE_PIPELINE, "retrain.yml": RETRAIN}
    for job in jobs().values():
        assert set(job["inputs"]) | set(assigned["extra_inputs"]) <= declared_inputs(files[job["workflow"]])
    # "cloud-scheduler" is one of the choices of the input source in both workflows.
    for path in files.values():
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        options = workflow.get(True, workflow.get("on"))["workflow_dispatch"]["inputs"]["source"]["options"]
        assert "cloud-scheduler" in options


def test_the_call_goes_to_this_repository_with_the_documented_headers():
    args = steps()["dispatch"]["try"]["args"]
    assigned = {key: value for item in steps()["init"]["assign"] for key, value in item.items()}
    assert assigned["repo"] == "mariamicioni/lake-geneva-temp"
    assert args["url"] == '${"https://api.github.com/repos/" + repo + "/actions/workflows/" + job.workflow + "/dispatches"}'
    assert args["headers"]["Accept"] == "application/vnd.github+json"
    assert args["headers"]["X-GitHub-Api-Version"] == "2026-03-10"
    assert args["headers"]["Authorization"] == '${"Bearer " + token}'
    # No undocumented body field (return_run_details is not in GitHub's docs of 21.12.2026).
    assert set(steps()["dispatch"]["try"]["args"]["body"]) == {"ref", "inputs"}


def test_only_safe_retries():
    # A retry after a lost answer would start a second run: only the predicate for calls
    # that are not idempotent (429, 503, no connection), 3 tries in all (review of 21.12.2026).
    retry = steps()["dispatch"]["retry"]
    assert retry["predicate"] == "${http.default_retry_predicate_non_idempotent}"
    assert retry["max_retries"] == 2


def test_the_token_is_used_only_in_the_authorization_header():
    # The variable `token` inside an expression ${...} (not the secret's name github-dispatch-token).
    variable = re.compile(r"(?<![\w-])token(?![\w-])")
    places = [place for place, text in strings(steps()) if text.startswith("${") and variable.search(text)]
    assert places == ["dispatch.try.args.headers.Authorization"]
    # It is the result of the secret step, read from the one secret.
    read = steps()["read_token"]
    assert read["call"] == "googleapis.secretmanager.v1.projects.secrets.versions.accessString"
    assert read["result"] == "token" and read["args"] == {"secret_id": "${secret_name}", "version": "latest"}
    # And nothing that is logged or returned names the token or the headers.
    logged = [text for place, text in strings(steps()) if ".json." in place or ".return." in place or place.startswith("done.")]
    assert logged and not [text for text in logged if "token" in text or "headers" in text or "answer.headers" in text]


def test_the_summer_skip_follows_the_start_of_the_service_evening():
    # The evening job skips a try before 19:00 UTC, the same hour as check_fresh.
    assert jobs()["evening"]["not_before_utc_hour"] == check_fresh.SCHEDULE_HOUR_UTC
    assigned = {key: value for item in steps()["note_the_time"]["assign"] for key, value in item.items()}
    assert assigned["now_s"] == "${sys.now()}"
    assert assigned["requested_at"] == "${time.format(now_s)}"
    # The UTC hour from the seconds since 01.01.1970 UTC (no text to parse, so no
    # leading zero like "08" that could be read wrongly). The same formula in Python:
    assert assigned["utc_hour"] == "${int(now_s / 3600) % 24}"
    for moment, hour in [("2026-12-21T19:12:03.5", 19), ("2026-07-01T18:42:00", 18), ("2026-12-22T08:59:59", 8),
                         ("2026-12-21T23:42:00", 23), ("2026-12-22T00:00:00", 0)]:
        seconds = dt.datetime.fromisoformat(moment).replace(tzinfo=dt.UTC).timestamp()
        assert int(seconds / 3600) % 24 == hour
    assert steps()["skip_before_the_evening"]["switch"][0]["condition"] == "${utc_hour < job.not_before_utc_hour}"


def test_no_expression_writes_a_map():
    # Google's expression language has no map literal: {"source": ...} inside ${...}
    # stopped the first deploy (21.12.2026). Maps are written as YAML in assign steps.
    expressions = [(place, text) for place, text in strings(steps()) if text.startswith("${")]
    assert expressions
    assert [(place, text) for place, text in expressions if "{" in text[2:]] == []


def test_the_run_number_is_read_from_the_answer_if_there_is_one():
    take = steps()["read_the_run_from_the_answer"]["switch"][0]
    assert take["condition"] == '${get_type(answer.body) == "map"}'
    logged = steps()["log_dispatched"]["args"]["json"]
    assert logged["run_id"] == "${run_id}" and logged["outcome"] == "dispatched"


# --- The setup script (deploy/setup.sh) ----------------------------------------------------


def setup_text() -> str:
    return SETUP.read_text(encoding="utf-8")


def commands() -> str:
    """The script without its comment lines."""
    return "\n".join(line for line in setup_text().splitlines() if not line.strip().startswith("#"))


def test_the_script_has_unix_line_endings_everywhere():
    # CRLF would break bash in Cloud Shell; .gitattributes keeps *.sh at LF on checkout.
    assert b"\r" not in SETUP.read_bytes()
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()


def test_the_script_stops_at_errors_and_never_prints_its_commands():
    assert setup_text().startswith("#!/usr/bin/env bash\n")
    assert "\nset -euo pipefail\n" in setup_text()
    assert not re.search(r"set -[a-z]*x|xtrace", commands())


def test_the_token_is_typed_invisibly_and_stored_without_a_line_break():
    script = commands()
    assert 'read -r -s -p "GitHub token' in script
    assert 'printf \'%s\' "$token" | gcloud secrets versions add "$SECRET" --data-file=-' in script
    assert "unset token" in script
    assert "echo \"$token\"" not in script and "echo $token" not in script
    # Only a fine-grained token (limited to one repository) is accepted.
    assert "^github_pat_[A-Za-z0-9_]+$" in script


def test_the_rights_are_as_small_as_google_allows():
    script = commands()
    # The secret: global (the connector reads global secrets), data only in Zurich, and
    # readable only by the Workflow's account, on this secret, not on the project.
    assert '--replication-policy=user-managed --locations="$REGION"' in script
    assert 'gcloud secrets add-iam-policy-binding "$SECRET"' in script
    assert script.count("roles/secretmanager.secretAccessor") == 1
    # Starting the Workflow: a custom role with only that permission, instead of
    # roles/workflows.invoker (project-wide, can also cancel and read executions).
    assert '--permissions="workflows.executions.create"' in script
    assert "roles/workflows.invoker" not in script
    # sys.log needs the log writer role.
    assert "roles/logging.logWriter" in script
    # The Workflow runs with call logging off and the basic history only.
    assert "--call-log-level=log-none" in script
    assert "--execution-history-level=execution-history-basic" in script
    assert 'REGION="europe-west6"' in script


def test_the_three_scheduler_jobs_match_the_workflow_and_the_pipeline():
    script = commands()
    lines = re.findall(r'^\s*"([a-z-]+)\|([^|]+)\|([a-z]+)"$', script, re.MULTILINE)
    assert lines == [
        ("feature-evening", "12,42 20-23 * * *", "evening"),
        ("feature-morning", "17 6 * * *", "morning"),
        ("retrain-monday", "17 7 * * 1", "retrain"),
    ]
    assert {job for _, _, job in lines} == set(jobs())
    assert 'TIME_ZONE="Europe/Zurich"' in script and '--time-zone="$TIME_ZONE"' in script
    # The last evening try is from 23:40 on (always rebuilds), and before midnight.
    last_minute = max(int(minute) for minute in lines[0][1].split()[0].split(","))
    last_hour = max(int(hour) for hour in lines[0][1].split()[1].split("-"))
    assert (last_hour, last_minute) >= (bafu_check.LAST_TRY.hour, bafu_check.LAST_TRY.minute)
    assert (last_hour, last_minute) < (24, 0)
    # The Monday retrain starts before GitHub's fallback (06:37 UTC = 07:37 Swiss winter time).
    assert crons(RETRAIN) == ["37 6 * * 1"]
    # Cloud Scheduler does not retry: a second start could start a second GitHub run.
    assert "--max-retry-attempts=0" in script


def bash() -> str | None:
    """A real bash: on Linux (CI) the one on the PATH; on Windows Git's bash, not the WSL shim of System32."""
    if sys.platform.startswith("linux"):
        return shutil.which("bash")
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    return str(git_bash) if git_bash.exists() else None


def test_the_script_is_valid_bash_and_builds_the_message_body_google_expects():
    runner = bash()
    if runner is None:
        if sys.platform.startswith("linux"):
            pytest.fail("bash is missing on Linux")
        pytest.skip("no Git bash on this Windows computer")
    # bash -n: read the script without running it (syntax only). The script comes through
    # stdin, so no path has to be translated between Windows and bash.
    subprocess.run([runner, "-n"], input=SETUP.read_bytes(), check=True)
    # Load the functions without running main (the guard at the end), then build the body.
    # eval "$(cat)": the script from stdin (Git's bash on Windows has no /dev/stdin for Python).
    # gcloud is replaced by a function that fails loudly: loading the script must never
    # run it (GitHub's machines have a real gcloud; the guard at the end of the script).
    fake = 'gcloud() { echo "gcloud was called" >&2; exit 99; }; '
    loaded = subprocess.run([runner, "-c", fake + 'eval "$(cat)"'], input=SETUP.read_bytes(), capture_output=True)
    assert loaded.returncode == 0 and b"gcloud was called" not in loaded.stderr
    out = subprocess.run(
        [runner, "-c", fake + 'eval "$(cat)"; body evening'], input=SETUP.read_bytes(), capture_output=True, check=True
    ).stdout.decode()
    outer = json.loads(out)
    # The Workflows API wants the argument as a JSON text inside the JSON body.
    assert isinstance(outer["argument"], str)
    assert json.loads(outer["argument"]) == {"job": "evening"}


# A fake gcloud for the retry test: "describe" answers $EXISTS (0 = the job exists),
# create/update fail until call number $OK_FROM; sleep does nothing (no 10 s waits).
RETRY_SCENARIO = """
sleep() { :; }
PROJECT=p
gcloud() {
  if [[ "$1 $2 $3" == "scheduler jobs describe" ]]; then return "$EXISTS"; fi
  calls=$((calls + 1)); [ "$calls" -ge "$OK_FROM" ]
}
calls=0
if retry ensure_job feature-evening "12,42 20-23 * * *" evening >/dev/null 2>&1; then r=success; else r=failure; fi
echo "$r $calls"
"""


@pytest.mark.parametrize(
    ("exists", "ok_from", "expected"),
    [
        (1, 99, "failure 3"),  # create always fails: 3 tries, then the script stops
        (0, 99, "failure 3"),  # update always fails
        (1, 2, "success 2"),  # create fails once: tried again
        (0, 2, "success 2"),  # update fails once
        (1, 1, "success 1"),  # create works at once
        (0, 1, "success 1"),  # update works at once
    ],
)
def test_a_failed_scheduler_job_is_tried_again_and_then_stops_the_script(exists, ok_from, expected):
    # Inside `retry` bash switches `set -e` off, so ensure_job must report a failed
    # create/update itself (review of 21.12.2026: before, every case said "success 1").
    runner = bash()
    if runner is None:
        if sys.platform.startswith("linux"):
            pytest.fail("bash is missing on Linux")
        pytest.skip("no Git bash on this Windows computer")
    script = SETUP.read_text(encoding="utf-8") + "\n" + RETRY_SCENARIO
    out = subprocess.run(
        [runner, "-c", f'EXISTS={exists} OK_FROM={ok_from}; eval "$(cat)"'],
        input=script.encode(),
        capture_output=True,
        check=True,
    ).stdout.decode()
    assert out.strip() == expected


# --- The script of the web page (deploy/page.sh) --------------------------------------------

# Every program that page.sh calls is replaced by a function that only writes down the call
# (one line each) and gives the answer of a healthy Google Cloud. `export -f`: the script
# runs in a bash of its own, and exported functions reach it. The variables choose what goes
# wrong: BUCKETS (the buckets of the project), CHANGED (what git status prints), HEALTH (the
# page's answer), and the exit codes of git status (GIT), the checksum of the upload program
# (CHECKSUM), the upload (UPLOAD), the deploy (DEPLOY) and the switch of the visitors to the
# new version (TRAFFIC). r: the backslashes in it are for bash, not for Python.
FAKE_CLOUD = r"""
gcloud() {
  echo "gcloud $*" >> "$CALLS"
  case "$*" in
    "config get-value project") echo "$PROJECT_SET" ;;
    "iam service-accounts describe"*|"artifacts repositories describe"*) return "$MISSING" ;;
    "storage buckets list"*) echo "$BUCKETS" ;;
    "run deploy"*) return "$DEPLOY" ;;
    "run services update-traffic"*) return "$TRAFFIC" ;;
    "run services describe"*) echo "https://page.example" ;;
  esac
}
docker() { echo "docker $*" >> "$CALLS"; }
curl() {
  echo "curl $*" >> "$CALLS"
  if [[ "$*" != *crane.tar.gz* ]]; then echo "$HEALTH"; fi
}
sha256sum() { echo "sha256sum $(cat)" >> "$CALLS"; return "$CHECKSUM"; }
# tar -xzf <file> -C <folder> crane: puts a fake crane into the folder.
tar() {
  echo "tar $*" >> "$CALLS"
  printf '#!/usr/bin/env bash\necho "crane $*" >> "$CALLS"\nexit "$UPLOAD"\n' > "$4/crane"
  chmod +x "$4/crane"
}
git() { if [[ "$1" == status ]]; then printf '%s' "$CHANGED"; return "$GIT"; else echo 0123456789abcdef; fi; }
sleep() { :; }
export -f gcloud docker curl sha256sum tar git sleep
bash deploy/page.sh
"""


def run_page(tmp_path: Path, **what: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Runs the whole page.sh with the fake programs; returns the result and every call it made."""
    runner = bash()
    if runner is None:
        if sys.platform.startswith("linux"):
            pytest.fail("bash is missing on Linux")
        pytest.skip("no Git bash on this Windows computer")
    calls = tmp_path / "calls.txt"
    calls.touch()
    healthy = {"PROJECT_SET": "my-project", "BUCKETS": f"another-bucket\n{reader.BUCKET}", "CHANGED": "", "GIT": "0"}
    healthy |= {"MISSING": "1", "CHECKSUM": "0", "UPLOAD": "0", "DEPLOY": "0", "TRAFFIC": "0", "HEALTH": "ok"}
    # as_posix: Git's bash understands C:/... but not backslashes. TMPDIR: where mktemp works.
    env = os.environ | healthy | what | {"CALLS": calls.as_posix(), "TMPDIR": tmp_path.as_posix()}
    result = subprocess.run([runner, "-c", FAKE_CLOUD], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    return result, calls.read_text(encoding="utf-8").splitlines()


def folders_left(tmp_path: Path) -> list[str]:
    """The folders that page.sh made (TMPDIR) and did not delete.

    Looked up here and not by the names in the calls: on Windows, bash and Python write the
    same folder differently (/tmp/... and C:/...), so Python would never find those names.
    """
    return [left.name for left in tmp_path.iterdir() if left.is_dir()]


def one(calls: list[str], start: str) -> str:
    """The one call that starts like this."""
    found = [call for call in calls if call.startswith(start)]
    assert len(found) == 1, (start, found)
    return found[0]


def test_the_page_goes_online_with_the_image_of_the_current_commit(tmp_path):
    result, calls = run_page(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "The page is online, for everybody: https://page.example" in result.stdout
    image = "europe-west6-docker.pkg.dev/my-project/web/lake-geneva-page:0123456789abcdef"
    build = one(calls, "docker build")
    assert "-f Dockerfile.app" in build and "APP_VERSION=0123456789abcdef" in build and f"-t {image}" in build
    # The upload: out of Docker into a file, and exactly this file into the registry. Never
    # with `docker push`, which Cloud Shell's Docker cannot do (22.12.2026).
    assert not [call for call in calls if call.startswith("docker push")]
    upload = one(calls, "crane push")
    file = upload.split()[2]
    assert upload == f"crane push {file} {image}" and one(calls, "docker save") == f"docker save {image} -o {file}"
    # The big file was in the folder of this test (TMPDIR) and is deleted afterwards.
    assert tmp_path.name in file and not folders_left(tmp_path)
    deploy = one(calls, "gcloud run deploy")
    assert f"--image={image}" in deploy
    # All visitors to the new version, also after a rollback (review of 22.12.2026).
    traffic = one(calls, "gcloud run services update-traffic lake-geneva-page")
    assert "--to-latest" in traffic
    # Built, stored, deployed, visitors sent there, checked: in this order.
    order = [calls.index(call) for call in (build, one(calls, "docker save"), upload, deploy, traffic)]
    assert order == sorted(order) and calls[-1] == "curl -fsS --max-time 20 https://page.example/_stcore/health"
    # Reading setup.sh for its helpers must not run it: no scheduler, no token.
    assert not [call for call in calls if "scheduler" in call or "secrets" in call or "workflows" in call]


def test_the_page_is_public_but_may_only_read_the_bucket(tmp_path):
    _, calls = run_page(tmp_path)
    account = "lake-geneva-page@my-project.iam.gserviceaccount.com"
    deploy = one(calls, "gcloud run deploy").split()
    assert "--allow-unauthenticated" in deploy and f"--service-account={account}" in deploy
    # The only right that is given to anybody: reading, on the bucket the page reads.
    assert [call for call in calls if "add-iam-policy-binding" in call] == [
        f"gcloud storage buckets add-iam-policy-binding gs://{reader.BUCKET}"
        f" --member=serviceAccount:{account} --role=roles/storage.objectViewer"
    ]
    # It has that right before the page starts.
    assert calls.index(" ".join(deploy)) > calls.index(one(calls, "gcloud storage buckets add-iam-policy-binding"))


def test_the_page_cannot_become_expensive(tmp_path):
    _, calls = run_page(tmp_path)
    deploy = one(calls, "gcloud run deploy").split()
    # Nothing runs without a visitor, one instance for the whole service, a small machine.
    # Not --max-instances: it limits each version by itself (review of 22.12.2026).
    assert {"--min=0", "--max=1", "--cpu=1", "--memory=512Mi"} <= set(deploy)
    assert not [option for option in deploy if option.startswith(("--max-instances", "--min-instances"))]
    assert "--no-cpu-throttling" not in deploy  # it would count the time without visitors too
    # The port of the image, where Cloud Run sends the visitors.
    dockerfile = (ROOT / "Dockerfile.app").read_text(encoding="utf-8")
    assert "--port=8080" in deploy and "STREAMLIT_SERVER_PORT=8080" in dockerfile and "EXPOSE 8080" in dockerfile
    assert "--disable-vulnerability-scanning" in one(calls, "gcloud artifacts repositories create")


def test_running_the_page_script_again_creates_nothing_twice(tmp_path):
    result, calls = run_page(tmp_path, MISSING="0")  # the account and the image folder exist
    assert result.returncode == 0, result.stderr
    assert not [call for call in calls if " create " in call]
    assert one(calls, "gcloud run deploy")


@pytest.mark.parametrize(
    ("what", "message", "deployed"),
    [
        ({"CHANGED": " M src/lakegeneva/app/page.py"}, "not committed. Nothing was deployed", False),
        ({"GIT": "128"}, "", False),  # git status itself fails and prints why
        ({"PROJECT_SET": ""}, "No project is set", False),
        # Another project is selected: its buckets, or none, or a name that only starts the same.
        ({"BUCKETS": "another-bucket"}, "is not in the project my-project. Nothing was changed", False),
        ({"BUCKETS": ""}, "is not in the project my-project. Nothing was changed", False),
        ({"BUCKETS": f"{reader.BUCKET}-old"}, "is not in the project my-project. Nothing was changed", False),
        ({"DEPLOY": "1"}, "", True),  # gcloud itself prints what went wrong
        ({"TRAFFIC": "1"}, "", True),
        ({"HEALTH": "Forbidden"}, "The page does not answer", True),
    ],
)
def test_the_page_script_stops_and_never_says_online_when_something_is_wrong(tmp_path, what, message, deployed):
    result, calls = run_page(tmp_path, **what)
    assert result.returncode != 0
    assert message in result.stderr
    assert "online" not in result.stdout
    assert bool([call for call in calls if call.startswith("gcloud run deploy")]) is deployed
    if not deployed:
        # The script had only asked two questions: nothing was built, created or allowed.
        questions = {"gcloud config get-value project", "gcloud storage buckets list --format=value(name)"}
        assert set(calls) <= questions


def test_the_upload_program_is_a_fixed_version_that_is_checked_before_it_runs(tmp_path):
    _, calls = run_page(tmp_path)
    download, check = one(calls, "curl -fsSL"), one(calls, "sha256sum")
    assert "/google/go-containerregistry/releases/download/v0.22.1/" in download
    # The checksum of exactly the downloaded file, before it is unpacked and before it runs.
    file = download.split()[3]
    assert check == f"sha256sum 0ab7a1d6932a213aed964ce97666c3077fe691c8606413674a8b3e0b9ec4cda0 *{file}"
    order = [calls.index(call) for call in (download, check, one(calls, f"tar -xzf {file}"), one(calls, "crane push"))]
    assert order == sorted(order)


@pytest.mark.parametrize(
    ("what", "tries"),
    [
        ({"CHECKSUM": "1"}, 0),  # not the expected file: it never runs
        ({"UPLOAD": "1"}, 3),  # the registry does not answer: three tries, then stop
    ],
)
def test_without_the_image_in_the_registry_nothing_is_deployed(tmp_path, what, tries):
    result, calls = run_page(tmp_path, **what)
    assert result.returncode != 0 and "online" not in result.stdout
    assert len([call for call in calls if call.startswith("crane push")]) == tries
    assert not [call for call in calls if call.startswith("gcloud run")]
    assert not folders_left(tmp_path)  # also after an error


def test_the_page_script_has_unix_line_endings_and_stops_at_errors():
    assert b"\r" not in PAGE.read_bytes()
    text = PAGE.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and "\nset -euo pipefail\n" in text


# --- No token anywhere in the repository ----------------------------------------------------


def test_no_github_token_is_written_in_the_repository():
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    pattern = re.compile(r"github_pat_[A-Za-z0-9_]{20,}|ghp_[A-Za-z0-9]{30,}")
    found = []
    for name in tracked:
        path = ROOT / name
        if path.is_file() and path.stat().st_size < 2_000_000:
            if pattern.search(path.read_bytes().decode("utf-8", errors="ignore")):
                found.append(name)
    assert found == []
