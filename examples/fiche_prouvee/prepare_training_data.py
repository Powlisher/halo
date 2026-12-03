"""Prepare the pinned Fiche Prouvée training file for a native Halo run."""

import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET_REPO = "Powlisher/fiche-prouvee-sft"
DATASET_REVISION = "main"
EXPECTED_SHA256 = "f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae"
OUTPUT = Path("/tmp/fiche-prouvee-train.sft.jsonl")


def prepare(download=hf_hub_download, output=OUTPUT):
    source = Path(
        download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename="train.sft.jsonl",
            revision=DATASET_REVISION,
        )
    )
    content = source.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"training dataset SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")
    Path(output).write_bytes(content)
    return digest


if __name__ == "__main__":
    prepare()
