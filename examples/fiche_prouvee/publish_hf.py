"""Publish the generated dataset and a local model directory to private Hub repositories."""

import argparse
import hashlib
import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from .fiche_prouvee.data import write_bundle

EXPECTED_DATASET_SHA256 = "94c4d05bd33ccddab2609bde9729d32cfb9ce30d7273032d76fdece251298f12"
COMPETITION_NAME = "White Circle Halo Competition"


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


def publish(dataset_repo, model_repo, model_dir, make_public=False, api=None, token=None):
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN must be set")
    api = api or HfApi()
    user = api.whoami(token=token)["name"]
    dataset_repo = _repo_name(dataset_repo, user, "fiche-prouvee-sft")
    model_repo = _repo_name(model_repo, user, "qwen3-4b-fiche-prouvee")
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise ValueError("--model-dir must be an existing directory")

    with tempfile.TemporaryDirectory(prefix="fiche-prouvee-publish-") as temporary:
        dataset_dir = Path(temporary) / "dataset"
        report = write_bundle(dataset_dir, splits=("train",))
        dataset_file = dataset_dir / "train.sft.jsonl"
        actual_sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()
        if actual_sha256 != report["hashes"]["train.sft.jsonl"] or actual_sha256 != EXPECTED_DATASET_SHA256:
            raise ValueError("generated dataset SHA-256 does not match the pre-registered value")
        (dataset_dir / "README.md").write_text(_dataset_card(actual_sha256))

        api.create_repo(dataset_repo, repo_type="dataset", private=True, exist_ok=True, token=token)
        api.upload_folder(
            repo_id=dataset_repo,
            repo_type="dataset",
            folder_path=str(dataset_dir),
            token=token,
        )
        api.create_repo(model_repo, repo_type="model", private=True, exist_ok=True, token=token)
        api.upload_folder(repo_id=model_repo, repo_type="model", folder_path=str(model_dir), token=token)
        if make_public:
            api.update_repo_visibility(dataset_repo, repo_type="dataset", private=False, token=token)
            api.update_repo_visibility(model_repo, repo_type="model", private=False, token=token)
    return {"dataset_repo": dataset_repo, "model_repo": model_repo, "dataset_sha256": actual_sha256}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", help="Defaults to <HF user>/fiche-prouvee-sft")
    parser.add_argument("--model-repo", help="Defaults to <HF user>/qwen3-4b-fiche-prouvee")
    parser.add_argument("--model-dir", required=True, help="Local trained model directory")
    parser.add_argument("--make-public", action="store_true", help="Make both repositories public after upload")
    args = parser.parse_args()
    publish(args.dataset_repo, args.model_repo, args.model_dir, make_public=args.make_public)


if __name__ == "__main__":
    main()
