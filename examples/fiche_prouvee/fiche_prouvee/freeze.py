"""Lightweight submission-freeze checks for local and remote entry points."""

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FINAL_FREEZE = Path(__file__).resolve().parent.parent / "final-freeze.json"
REVISION_FILE = ROOT / ".halo-submission-revision"


def _submission_revision(environ=None, revision_file=REVISION_FILE):
    environ = os.environ if environ is None else environ
    revision = environ.get("HALO_SUBMISSION_REVISION")
    if revision:
        return revision.strip()
    revision_file = Path(revision_file)
    if revision_file.is_file():
        revision = revision_file.read_text().strip()
        if revision:
            return revision
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "submission revision unavailable: set HALO_SUBMISSION_REVISION, provide "
            f"{revision_file}, or run from a Git checkout"
        ) from error


def assert_final_reveal_ready(environ=None, freeze_file=FINAL_FREEZE, git_runner=None, *, require_git=True):
    """Validate a clean local HEAD, or only the embedded revision when Git is intentionally absent."""
    environ = os.environ if environ is None else environ
    freeze = json.loads(Path(freeze_file).read_text())
    if freeze.get("expected_submission_revision") != "git:HEAD":
        raise RuntimeError("final freeze does not name the committed git HEAD contract")
    if not environ.get("HALO_SUBMISSION_REVISION", "").strip():
        raise RuntimeError("final reveal requires HALO_SUBMISSION_REVISION")
    git_runner = git_runner or subprocess.run
    try:
        head = git_runner(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = git_runner(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        if require_git:
            raise RuntimeError("final reveal requires a readable local Git checkout") from error
        head = None
        dirty = ""
    declared = _submission_revision(environ=environ)
    if head is not None and dirty:
        raise RuntimeError("final reveal requires a clean Git worktree")
    if head is not None and declared != head:
        raise RuntimeError(f"HALO submission revision {declared} does not match checked-out FINAL commit {head}")
    if not re.fullmatch(r"[0-9a-f]{40}", declared):
        raise RuntimeError("final reveal requires a full 40-character submission commit")
    return declared
