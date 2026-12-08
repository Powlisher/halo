"""Prepare the pinned natif10 or deterministic natif11 SFT file."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .fiche_prouvee.tools import tool_specs

DATASET_REPO = "Powlisher/fiche-prouvee-sft"
DATASET_REVISION = "main"
EXPECTED_SHA256 = "f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae"
OUTPUT = Path("/tmp/fiche-prouvee-train.sft.jsonl")
NATIF11_OUTPUT = Path("/tmp/fiche-prouvee-natif11-train.sft.jsonl")
ULTRACHAT_REPO = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
ULTRACHAT_CONFIG = "default"
ULTRACHAT_SPLIT = "train_sft"
MIX_SEED = 20_261_206
PRIVATE_ROWS = 540
ULTRACHAT_ROWS = 135
NEGATIVE_TOOL_ROWS = 68
MAX_SERIALIZED_BYTES = 3_400
IRRELEVANT_PATTERN = re.compile(
    r"\b(product|price|pricing|cost|stock|inventory|shop|store|buy|purchase|order|review|rating|ship|shipping|"
    r"deliver|delivery|return|refund|seller|merchant|catalog|listing|account|payment|checkout|approve|approval|"
    r"calculate|compute|convert|translate|integrate|retrieve|lookup|search|book|reserve|schedule|send|create|delete|update)\w*\b",
    re.IGNORECASE,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def prompt_text(messages):
    return "\n".join(message.get("content") or "" for message in messages if message.get("role") == "user")


def _conversation_text(messages):
    return "\n".join(message.get("content") or "" for message in messages)


def _prefix_within_limit(messages, tools):
    """Return the longest complete user/assistant prefix below the byte ceiling."""
    selected = []
    best = None
    for message in messages:
        if message.get("role") not in {"user", "assistant"} or not isinstance(message.get("content"), str):
            return None
        selected.append({"role": message["role"], "content": message["content"]})
        if message["role"] == "assistant" and selected[0]["role"] == "user":
            row = {"messages": list(selected), "tools": tools}
            if len(canonical_line(row)) <= MAX_SERIALIZED_BYTES:
                best = row
            else:
                break
    return best


def select_ultrachat(rows, count=ULTRACHAT_ROWS, seed=MIX_SEED):
    """Select pinned rows in a seeded order and attach deterministic irrelevant tools."""
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    schemas = tool_specs()
    selected = []
    for index in indices:
        messages = rows[index]["messages"]
        if IRRELEVANT_PATTERN.search(_conversation_text(messages)):
            continue
        attach_tools = len(selected) < NEGATIVE_TOOL_ROWS
        if attach_tools:
            tool_count = 1 + random.Random(seed + index).randrange(len(schemas))
            tools = random.Random(seed ^ index).sample(schemas, tool_count)
            tools.sort(key=lambda item: item["function"]["name"])
        else:
            tools = []
        row = _prefix_within_limit(messages, tools)
        if row is None:
            continue
        selected.append(row)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise RuntimeError(f"only {len(selected)} eligible UltraChat rows for requested count {count}")
    return selected


def load_ultrachat(dataset_loader=load_dataset):
    return dataset_loader(
        ULTRACHAT_REPO,
        ULTRACHAT_CONFIG,
        split=ULTRACHAT_SPLIT,
        revision=ULTRACHAT_REVISION,
    )


def prepare(download=hf_hub_download, output=OUTPUT, source=None):
    """Verify the registered bytes from a local regeneration or the Hub."""
    if source is None:
        source = download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            filename="train.sft.jsonl",
            revision=DATASET_REVISION,
        )
    content = Path(source).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"training dataset SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")
    Path(output).write_bytes(content)
    return digest


def prepare_natif11(download=hf_hub_download, dataset_loader=load_dataset, output=NATIF11_OUTPUT):
    """Append the deterministic public UltraChat share to the verified private rows."""
    private_path = Path(output).with_suffix(".natif10.jsonl")
    prepare(download=download, output=private_path)
    private_lines = private_path.read_bytes().splitlines(keepends=True)
    if len(private_lines) != PRIVATE_ROWS:
        raise RuntimeError(f"natif10 row count mismatch: expected {PRIVATE_ROWS}, got {len(private_lines)}")
    public_rows = select_ultrachat(load_ultrachat(dataset_loader))
    with Path(output).open("wb") as handle:
        handle.writelines(private_lines)
        handle.writelines(canonical_line(row) for row in public_rows)
    private_path.unlink()
    public_content = b"".join(canonical_line(row) for row in public_rows)
    return {
        "natif10_rows": len(private_lines),
        "ultrachat_rows": len(public_rows),
        "negative_tool_rows": sum(bool(row["tools"]) for row in public_rows),
        "total_rows": len(private_lines) + len(public_rows),
        "sha256": file_sha256(output),
        "ultrachat_sha256": hashlib.sha256(public_content).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("natif10", "natif11"), default="natif10")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source", type=Path, help="Regenerated natif10 file; the registered SHA-256 is required")
    args = parser.parse_args()
    if args.source is not None and args.mode != "natif10":
        parser.error("--source is supported only with --mode natif10")
    if args.mode == "natif10":
        sys.stdout.write(prepare(output=args.output or OUTPUT, source=args.source) + "\n")
    else:
        sys.stdout.write(json.dumps(prepare_natif11(output=args.output or NATIF11_OUTPUT), sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
