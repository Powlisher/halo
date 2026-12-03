"""Publish the generated dataset, then optionally a trained model, through a strict allowlist."""

import argparse
import fnmatch
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

EXPECTED_DATASET_SHA256 = "f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae"
COMPETITION_NAME = "White Circle Halo Competition"
DEFAULT_DATASET_REPO = "Powlisher/fiche-prouvee-sft"
DEFAULT_MODEL_REPO = "Powlisher/qwen3-4b-fiche-prouvee"
MODEL_FILE_PATTERNS = (
    "model*.safetensors",
    "model.safetensors.index.json",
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


def preflight_publish(dataset_repo, model_repo, run_name, *, api, token):
    """Require private destinations and resolve an existing immutable run tag before any upload."""
    _create_and_require_private(api, dataset_repo, "dataset", token)
    _create_and_require_private(api, model_repo, "model", token)
    tag_name = f"run-{run_name}"
    refs = api.list_repo_refs(model_repo, repo_type="model", token=token)
    tag = next((tag for tag in refs.tags if tag.name == tag_name), None)
    return {
        "dataset_repo": dataset_repo,
        "model_repo": model_repo,
        "model_tag": tag_name,
        "model_revision": None if tag is None else tag.target_commit,
    }


def _model_allowlist(model_dir):
    if (model_dir / "adapter_config.json").exists() or (model_dir / "adapter_model.safetensors").exists():
        raise ValueError(
            "refusing to publish an unmerged PEFT adapter; first run `halo run merge-peft-adapters` "
            "and publish its standalone output directory"
        )
    allowed = []
    for path in sorted(model_dir.iterdir()):
        if path.is_symlink():
            raise ValueError(f"refusing symbolic link in model export: {path.name}")
        if path.is_file() and any(fnmatch.fnmatchcase(path.name, pattern) for pattern in MODEL_FILE_PATTERNS):
            allowed.append(path.name)
    if "config.json" not in allowed or not any(name.endswith(".safetensors") for name in allowed):
        raise ValueError("--model-dir must be a merged model with config.json and top-level SafeTensors weights")
    if "tokenizer_config.json" not in allowed:
        raise ValueError("--model-dir must contain tokenizer_config.json")
    tokenizer_config = json.loads((model_dir / "tokenizer_config.json").read_text())
    has_chat_template = bool(tokenizer_config.get("chat_template")) or any(
        name in allowed for name in ("chat_template.json", "chat_template.jinja")
    )
    if not has_chat_template:
        raise ValueError("--model-dir must preserve the tokenizer chat template")
    return allowed


def _ensure_model_card(model_dir):
    card = model_dir / "README.md"
    text = card.read_text() if card.exists() else "# Fiche Prouvée\n"
    if COMPETITION_NAME not in text:
        text = text.rstrip() + f"\n\nFine-tuned for the {COMPETITION_NAME}.\n"
        card.write_text(text)


def write_bundle(*args, **kwargs):
    """Load the generator only when publication runs; ``--help`` needs no pydantic chain."""
    from .fiche_prouvee.data import write_bundle as generate_bundle  # noqa: PLC0415

    return generate_bundle(*args, **kwargs)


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
    dataset_repo = dataset_repo or DEFAULT_DATASET_REPO
    resolved_model_repo = (model_repo or DEFAULT_MODEL_REPO) if model_dir is not None else None
    model_path = Path(model_dir) if model_dir is not None else None
    if model_path is not None and not model_path.is_dir():
        raise ValueError("--model-dir must be an existing directory")

    preflight = None
    if model_path is not None:
        preflight = preflight_publish(
            dataset_repo,
            resolved_model_repo,
            run_name,
            api=api,
            token=token,
        )
        if preflight["model_revision"] is not None:
            raise FileExistsError(
                f"refusing to upload: {preflight['model_tag']} already exists at {preflight['model_revision']}"
            )

    with tempfile.TemporaryDirectory(prefix="fiche-prouvee-publish-") as temporary:
        dataset_dir = Path(temporary) / "dataset"
        report = write_bundle(dataset_dir, splits=("train",))
        dataset_file = dataset_dir / "train.sft.jsonl"
        actual_sha256 = hashlib.sha256(dataset_file.read_bytes()).hexdigest()
        if actual_sha256 != report["hashes"]["train.sft.jsonl"] or actual_sha256 != EXPECTED_DATASET_SHA256:
            raise ValueError("generated dataset SHA-256 does not match the pre-registered value")
        (dataset_dir / "README.md").write_text(_dataset_card(actual_sha256))

        if model_path is not None:
            _ensure_model_card(model_path)
        allowlist = _model_allowlist(model_path) if model_path is not None else None
        if model_path is None:
            _create_and_require_private(api, dataset_repo, "dataset", token)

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
    parser.add_argument("--dataset-repo", help=f"Defaults to {DEFAULT_DATASET_REPO}")
    parser.add_argument("--model-repo", help=f"Defaults to {DEFAULT_MODEL_REPO}")
    parser.add_argument(
        "--model-dir",
        help="Merged standalone model directory from `halo run merge-peft-adapters`; adapters are refused",
    )
    parser.add_argument("--run-name", help="Model run identifier; creates the immutable tag run-<run_name>")
    parser.add_argument("--make-public", action="store_true", help="Make uploaded repositories public afterward")
    parser.add_argument("--preflight", action="store_true", help="Check private destinations and run tag only")
    args = parser.parse_args()
    if args.preflight:
        if args.model_dir is not None or not args.run_name:
            parser.error("--preflight requires --run-name and does not accept --model-dir")
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN must be set")
        result = preflight_publish(
            args.dataset_repo or DEFAULT_DATASET_REPO,
            args.model_repo or DEFAULT_MODEL_REPO,
            args.run_name,
            api=HfApi(),
            token=token,
        )
    else:
        result = publish(
            args.dataset_repo,
            args.model_repo,
            args.model_dir,
            make_public=args.make_public,
            run_name=args.run_name,
        )
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
