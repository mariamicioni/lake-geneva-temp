"""Tests for .github/workflows/ci.yml: CI checks the code with ruff before the tests."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import re  # checks that a version is a full number like 0.14.0
import tomllib  # reads pyproject.toml (standard library since Python 3.11)
from pathlib import Path

import yaml  # PyYAML: reads the workflow the way GitHub reads it (installed with MLflow)

ROOT = Path(__file__).parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
ALL_WORKFLOWS = sorted(WORKFLOW.parent.glob("*.yml"))


def test_ci_runs_ruff_before_the_tests():
    # MS2 review point E5: "add ruff to CI". ruff comes first, because it takes a second.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    ruff = workflow.index("run: uv run ruff check")
    tests = workflow.index("run: uv run pytest")
    assert ruff < tests


def test_the_image_runs_the_pipeline_on_saved_answers_without_internet():
    # MS2 review point A3: not only --help, but the whole pipeline in the image, on the
    # saved answers of tests/fixtures/replay, with the network of the container off.
    workflow = WORKFLOW.read_text(encoding="utf-8")
    step = workflow[workflow.index("- name: Run the pipeline in the image on saved API answers") :]
    assert "--network none" in step
    assert "-e LAKEGENEVA_REPLAY=/replay" in step
    assert '-v "$PWD/tests/fixtures/replay:/replay:ro"' in step
    # The table it built is checked in the same container with the rules of
    # tests/test_replay.py (issue day, all features, labels), not only by its date, and
    # nothing pipes the output, so the exit code of docker is the exit code of the step
    # (review of 27.11.2026: tee hid a failed container).
    this_step = step.split("- name:")[1]
    assert "| tee" not in this_step
    assert "shell: bash" in this_step
    # The first container runs the image's OWN default command: nothing after the image
    # name (review of 27.11.2026: "sh -c ..." replaced it, so a broken CMD stayed green).
    lines = [line.strip() for line in this_step.splitlines()]
    first_run = lines.index(next(line for line in lines if line.startswith("docker run")))
    command = " ".join(lines[first_run : lines.index("lake-geneva-features:ci") + 1])
    assert command.endswith("lake-geneva-features:ci")
    assert '-v "$PWD/replay-out:/app/data/features"' in command
    # The second container checks that table with the rules of tests/test_replay.py.
    assert "lake-geneva-features:ci python /replay/check_table.py /out/features.parquet" in this_step
    # And it runs after the image is built, in the image job.
    assert workflow.index("tags: lake-geneva-features:ci") < workflow.index("Run the pipeline in the image")


def test_ruff_is_pinned_and_requires_type_hints_in_src():
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    # ruff is a dev dependency, so uv.lock pins its version and the image stays without it.
    assert any(str(package).startswith("ruff") for package in settings["dependency-groups"]["dev"])
    assert 'name = "ruff"' in (ROOT / "uv.lock").read_text(encoding="utf-8")
    lint = settings["tool"]["ruff"]["lint"]
    # The rules are named (a newer ruff with other defaults checks the same), and type
    # hints (ANN) are required everywhere except in the tests.
    assert "ANN" in lint["select"]
    assert lint["per-file-ignores"]["tests/*"] == ["ANN"]


def page_step(name: str) -> str:
    """The commands of one step of the job "page-image", as one line."""
    steps = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["page-image"]["steps"]
    commands = next(step["run"] for step in steps if step.get("name") == name)
    return " ".join(commands.replace("\\\n", " ").split())


def test_ci_builds_the_page_from_its_own_dockerfile():
    job = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["page-image"]
    assert job["needs"] == "test"
    build = next(step["with"] for step in job["steps"] if step.get("uses", "").startswith("docker/build-push-action"))
    assert (build["file"], build["tags"], build["push"]) == ("Dockerfile.app", "lake-geneva-page:ci", False)


def test_the_page_is_read_inside_the_image_without_internet():
    command = page_step("Check that the page shows the example forecast")
    assert "--network none" in command and "-e LAKEGENEVA_APP_DATA=/files" in command
    assert command.endswith("lake-geneva-page:ci python /files/check_page.py /app/src/lakegeneva/app/page.py")


def test_the_real_server_is_started_with_the_default_command():
    # 22.12.2026: the page was fine in every test, but the server of the first image stopped
    # at once. So CI starts the image with nothing after its name, and asks the server.
    command = page_step("Check that the web server starts")
    start, ask = command.split(" curl ")
    assert start.endswith("lake-geneva-page:ci")
    assert "--fail" in ask and "--max-time 5" in ask and "http://localhost:8080/_stcore/health" in ask
    assert ask.endswith("|| { docker logs page; exit 1; }")


def test_the_page_image_has_only_the_packages_of_the_page():
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = {package.split(">=")[0] for package in settings["dependency-groups"]["app"]}
    assert names == {"google-cloud-storage", "streamlit", "tzdata"}
    # The tests need the page's packages too; the pipelines (--no-dev) get none of them.
    assert {"include-group": "app"} in settings["dependency-groups"]["dev"]
    assert not any("streamlit" in package for package in settings["project"]["dependencies"])
    dockerfile = (ROOT / "Dockerfile.app").read_text(encoding="utf-8")
    assert "uv export --locked --only-group app --no-emit-project" in dockerfile
    assert "\nUSER 1001\n" in dockerfile
    # Both images start from exactly the same base images (the pinned digests).
    pinned = [{word for word in (ROOT / name).read_text(encoding="utf-8").split() if "@sha256:" in word and "/" not in word.split("@")[0]}
              for name in ("Dockerfile", "Dockerfile.app")]
    assert pinned[0] == pinned[1] and len(pinned[0]) == 1


def steps_of(path: Path) -> list[dict]:
    """All steps of all jobs of a workflow, read as YAML: a commented-out line does not count."""
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    return [step for job in jobs.values() for step in job["steps"]]


def test_every_job_uses_the_same_fixed_uv_version():
    # Without "version", setup-uv takes the newest uv, so the live system could change
    # although nobody changed the repository (review of 22.12.2026).
    found = {
        path.name: [step.get("with", {}).get("version") for step in steps_of(path) if step.get("uses", "").startswith("astral-sh/setup-uv@")]
        for path in ALL_WORKFLOWS
    }
    assert all(found.values())  # every workflow installs uv at least once
    versions = {version for in_file in found.values() for version in in_file}
    assert len(versions) == 1, found
    assert re.fullmatch(r"\d+\.\d+\.\d+", str(versions.pop()))


def test_the_tools_that_build_our_package_have_fixed_versions():
    # They are not in uv.lock, and every live run builds the package (review of 23.12.2026).
    build = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["build-system"]
    assert any(tool.startswith("hatchling==") for tool in build["requires"])
    assert [tool for tool in build["requires"] if not re.fullmatch(r"[a-z-]+==\d+(\.\d+)+", tool)] == []


def test_dvc_and_the_packages_below_it_are_fixed_in_every_job():
    # "dvc==3.67.1" alone fixes only DVC itself. --exclude-newer also fixes the packages
    # below it, with a full time stamp in UTC (a plain date depends on the clock of the
    # machine). One and the same line everywhere, also in the README.
    commands = [
        step["run"].strip() for path in ALL_WORKFLOWS for step in steps_of(path) if "uv tool install" in step.get("run", "")
    ]
    assert len(commands) == 4  # three jobs of the feature pipeline and the retrain
    assert set(commands) == {commands[0]}
    assert re.fullmatch(r'uv tool install --exclude-newer \d{4}-\d{2}-\d{2}T00:00:00Z "dvc\[gs\]==\d+\.\d+\.\d+"', commands[0])
    assert commands[0] in (ROOT / "README.md").read_text(encoding="utf-8")
