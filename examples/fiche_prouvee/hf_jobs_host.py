"""Package and submit the frozen G1 evaluator to Hugging Face Jobs."""

import argparse
import gzip
import hashlib
import io
import os
import re
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, Volume, get_token, run_job

ARCHIVE_REPO = "Powlisher/halo-general-guard-source"
ARCHIVE_NAME = "general-guard-source.tar.gz"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
TIMEOUT = "90m"
RUN_ID_PATTERN = re.compile(r"[0-9a-f]{12}-[0-9a-f]{12}")
SOURCE_PATHS = (
    Path("examples/fiche_prouvee"),
    Path("examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml"),
)
ARCHIVE_EXAMPLES_INIT = b'"""HF Jobs archive examples import package."""\n'


def repository_revision():
    """Return the clean full HEAD required for the source archive."""
    revision = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True).stdout
    if status:
        raise RuntimeError("HF Jobs source archive requires a clean checkout")
    declared = os.environ.get("HALO_SUBMISSION_REVISION", revision)
    if declared != revision:
        raise RuntimeError("HALO_SUBMISSION_REVISION does not match the checkout HEAD")
    return revision


def build_archive(revision):
    """Return a deterministic gzip tar containing only G1 code and its recipe."""
    payload = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=payload, mode="wb", compresslevel=9, mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        marker = revision.encode()
        info = tarfile.TarInfo(".halo-submission-revision")
        info.size = len(marker)
        info.mtime = 0
        archive.addfile(info, io.BytesIO(marker))
        info = tarfile.TarInfo("examples/__init__.py")
        info.size = len(ARCHIVE_EXAMPLES_INIT)
        info.mtime = 0
        archive.addfile(info, io.BytesIO(ARCHIVE_EXAMPLES_INIT))
        for source in SOURCE_PATHS:
            paths = sorted(source.rglob("*")) if source.is_dir() else [source]
            for path in paths:
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                info = archive.gettarinfo(str(path), arcname=str(path))
                info.mtime = 0
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
    return payload.getvalue()


def upload_archive(api, content):
    """Upload the archive privately and return its immutable dataset revision."""
    api.create_repo(ARCHIVE_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.create_commit(
        repo_id=ARCHIVE_REPO,
        repo_type="dataset",
        operations=[CommitOperationAdd(path_in_repo=ARCHIVE_NAME, path_or_fileobj=io.BytesIO(content))],
        commit_message="Freeze G1 evaluator source",
    )
    return api.repo_info(ARCHIVE_REPO, repo_type="dataset").sha


def submit_job(revision, content, token, resume_run_id=None):
    """Upload the archive and submit the bounded H200 job."""
    if resume_run_id is not None and RUN_ID_PATTERN.fullmatch(resume_run_id) is None:
        raise ValueError("resume_run_id must match 12 lowercase hex characters, a hyphen, and 12 lowercase hex characters")
    run_id = resume_run_id or f"{revision[:12]}-{uuid.uuid4().hex[:12]}"
    digest = hashlib.sha256(content).hexdigest()
    archive_revision = upload_archive(HfApi(token=token), content)
    output_dir = f"/outputs/general-guard/{run_id}"
    command = f"""
set -euo pipefail
cd /workspace
mkdir -p /tmp/g1 {output_dir}
hf download --repo-type dataset --revision {archive_revision} {ARCHIVE_REPO} {ARCHIVE_NAME} --local-dir /tmp/g1
printf '%s  %s\n' '{digest}' '/tmp/g1/{ARCHIVE_NAME}' | sha256sum -c -
tar -xzf /tmp/g1/{ARCHIVE_NAME} -C /workspace
test "$(cat /workspace/.halo-submission-revision)" = "$HALO_SUBMISSION_REVISION"
python3 -m pip install 'lm-eval[ifeval]==0.4.9.2' bfcl-eval==2025.12.5 soundfile==0.13.1
python3 -m nltk.downloader punkt
python3 -m examples.fiche_prouvee.general_guard --output-dir {output_dir}
""".strip()
    job = run_job(
        image=IMAGE,
        command=["bash", "-lc", command],
        flavor="h200",
        timeout=TIMEOUT,
        env={"HALO_SUBMISSION_REVISION": revision, "HALO_G1_PLATFORM": "HF Jobs H200"},
        secrets={"HF_TOKEN": token},
        volumes=[Volume(type="bucket", source="Powlisher/halo-runs", mount_path="/outputs")],
    )
    return job, run_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-run-id")
    args = parser.parse_args()
    revision = repository_revision()
    content = build_archive(revision)
    digest = hashlib.sha256(content).hexdigest()
    if args.dry_run:
        sys.stdout.write(f"revision={revision} sha256={digest} bytes={len(content)}\n")
        return
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError("HF_TOKEN is required to upload the private source archive and submit the job")
    job, run_id = submit_job(revision, content, token, args.resume_run_id)
    sys.stdout.write(f"Submitted HF Job: {job.id} ({job.url}); run_id={run_id}\n")


if __name__ == "__main__":
    main()
