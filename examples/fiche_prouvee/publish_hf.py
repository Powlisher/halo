"""Publish the generated dataset, then optionally a trained model, through a strict allowlist."""

import argparse
import fnmatch
import hashlib
import os
import re
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from .fiche_prouvee.data import write_bundle

EXPECTED_DATASET_SHA256 = "94c4d05bd33ccddab2609bde9729d32cfb9ce30d7273032d76fdece251298f12"
COMPETITION_NAME = "White Circle Halo Competition"
MODEL_FILE_PATTERNS = (
    "*.safetensors",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "chat_template.json",
    "chat_template.jinja",
    "README.md",
)
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


def _repo_name(value, user, default_name):
    return value or f"{user}/{default_name}"


def _dataset_card(sha256):
    return f"""---
configs:
- config_name: default
  data_files:
  - split: train
    path: train.sft.jsonl
---

# Fiche Prouvée SFT

Generated evidence-grounded tool conversations for the {COMPETITION_NAME}.

`train.sft.jsonl` SHA-256: `{sha256}`.
"""


def _create_and_require_private(api, repo_id, repo_type, token):
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True, token=token)
    info = api.repo_info(repo_id, repo_type=repo_type, token=token)
    if info.private is not True:
        raise RuntimeError(f"refusing to upload: {repo_type} repository {repo_id} is not private")


def _model_allowlist(model_dir):
    allowed = []
    for path in sorted(model_dir.iterdir()):
        if path.is_file() and any(fnmatch.fnmatchcase(path.name, pattern) for pattern in MODEL_FILE_PATTERNS):
            allowed.append(path.name)
    if not any(name.endswith(".safetensors") for name in allowed):
        raise ValueError("--model-dir must contain a top-level .safetensors weights file")
    return allowed


def publish(
    dataset_repo=None,
    model_repo=None,
    model_dir=None,
    make_public=False,
    run_name=None,
    api=None,
    token=None,
):
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be set")
    if model_dir is None and (model_repo is not None or run_name is not None):
        raise ValueError("--model-repo and --run-name require --model-dir")
    if model_dir is not None and (not run_name or not RUN_NAME.fullmatch(run_name)):
        raise ValueError("--run-name is required with --model-dir and must be tag-safe")

    api = api or HfApi()
    user = api.whoami(token=token)["name"]
    dataset_repo = _repo_name(dataset_repo, user, "fiche-prouvee-sft")
    resolved_model_repo = _repo_name(model_repo, user, "qwen3-4b-fiche-prouvee") if model_dir is not None else None
    model_path = Path(model_dir) if model_dir is not None else None
    if model_path is not None and not model_path.is_dir():
        raise ValueError("--model-dir must be an existing directory")

    with tempfile.TemporaryDirectory(prefix="fiche-prouvee-publish-") as temporary:
        dataset_dir = Path(temporary) / "dataset"
        report = write_bundle(dataset_dir, splits=("train",))
        dataset_file = dataset_dir / "train.sft.jsonl"
        actual_sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()
        if actual_sha256 != report["hashes"]["train.sft.jsonl"] or actual_sha256 != EXPECTED_DATASET_SHA256:
            raise ValueError("generated dataset SHA-256 does not match the pre-registered value")
        (dataset_dir / "README.md").write_text(_dataset_card(actual_sha256))

        allowlist = _model_allowlist(model_path) if model_path is not None else None
        _create_and_require_private(api, dataset_repo, "dataset", token)
        if model_path is not None:
            _create_and_require_private(api, resolved_model_repo, "model", token)

        api.upload_folder(repo_id=dataset_repo, repo_type="dataset", folder_path=str(dataset_dir), token=token)
        model_revision = None
        model_tag = None
        if model_path is not None:
            commit = api.upload_folder(
                repo_id=resolved_model_repo,
                repo_type="model",
                folder_path=str(model_path),
                allow_patterns=allowlist,
                token=token,
            )
            model_revision = commit.oid
            model_tag = f"run-{run_name}"
            api.create_tag(
                resolved_model_repo,
                tag=model_tag,
                revision=model_revision,
                repo_type="model",
                exist_ok=False,
                token=token,
            )
        if make_public:
            api.update_repo_settings(dataset_repo, repo_type="dataset", private=False, token=token)
            if resolved_model_repo is not None:
                api.update_repo_settings(resolved_model_repo, repo_type="model", private=False, token=token)
    return {
        "dataset_repo": dataset_repo,
        "model_repo": resolved_model_repo,
        "model_revision": model_revision,
        "model_tag": model_tag,
        "dataset_sha256": actual_sha256,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", help="Defaults to <HF user>/fiche-prouvee-sft")
    parser.add_argument("--model-repo", help="Defaults to <HF user>/qwen3-4b-fiche-prouvee")
    parser.add_argument("--model-dir", help="Local trained model directory; omit to publish only the dataset")
    parser.add_argument("--run-name", help="Model run identifier; creates the immutable tag run-<run_name>")
    parser.add_argument("--make-public", action="store_true", help="Make uploaded repositories public afterward")
    args = parser.parse_args()
    publish(
        args.dataset_repo,
        args.model_repo,
        args.model_dir,
        make_public=args.make_public,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
