"""Tests for .github/workflows/ci.yml: CI checks the code with ruff before the tests."""
# How to run: `uv run pytest` (locally) - CI runs the same on every push.
import tomllib  # reads pyproject.toml (standard library since Python 3.11)
from pathlib import Path

import yaml  # PyYAML: reads the workflow the way GitHub reads it (installed with MLflow)

ROOT = Path(__file__).parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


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
