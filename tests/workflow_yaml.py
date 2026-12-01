"""Reads the schedule of a GitHub workflow file as YAML, the way GitHub reads it (a helper for the tests)."""
# Why YAML and not only the text: a test that searches the text for "- cron: ..." still
# passes when the key above it is misspelled ("schedules:" instead of "schedule:"), and
# then GitHub never starts the workflow on its own (found in the review of 01.12.2026).
from pathlib import Path

import yaml  # PyYAML: reads YAML files (already installed, MLflow needs it; see uv.lock)


def crons(path: Path) -> list[str]:
    """The cron times under on: schedule: of the workflow (an empty list if it has no schedule)."""
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML follows YAML 1.1, where the word `on` also means "true": the key of the
    # triggers comes back as True, not as the text "on". Both are accepted here.
    triggers = workflow.get(True, workflow.get("on")) or {}
    return [entry["cron"] for entry in triggers.get("schedule") or []]
