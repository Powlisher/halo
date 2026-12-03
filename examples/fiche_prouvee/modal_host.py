"""Modal host for native Halo training, publication, and public evaluation."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

app = modal.App("fiche-prouvee-native-host")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = image.add_local_dir(".", "/workspace", copy=True, ignore=[".env", ".git", "**/__pycache__"])


def _host_revision():
    revision = os.environ.get("HALO_SUBMISSION_REVISION")
    if revision:
        return revision
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


image = image.env({"HALO_SUBMISSION_REVISION": _host_revision()})

with image.imports():
    from huggingface_hub import HfApi

hf_secret = modal.Secret.from_name("huggingface-secret")
outputs = modal.Volume.from_name("fiche-prouvee-outputs", create_if_missing=True)
OUTPUT_MOUNT = "/outputs"


def _run_evaluation(model, revision, seed, split, data_arguments, *, compare_base=False, limit=None, offset=0):
    command = [
        "bash",
        "examples/fiche_prouvee/eval.sh",
        "--model",
        model,
        "--seed",
        str(seed),
        "--split",
        split,
    ]
    if compare_base:
        command.append("--compare-base")
    if revision:
        command.extend(("--revision", revision))
    if limit is not None:
        command.extend(("--limit", str(limit)))
    if offset:
        command.extend(("--offset", str(offset)))
    command.extend(data_arguments)
    environment = {**os.environ, "HALO_EVAL_OUTPUT": f"{OUTPUT_MOUNT}/eval"}
    subprocess.run(command, cwd="/workspace", env=environment, check=True)
    outputs.commit()


def _require_saved_model(directory, *, adapter=False):
    directory = Path(directory)
    if adapter:
        required = (directory / "adapter_config.json", directory / "adapter_model.safetensors")
    else:
        weights = [path for path in directory.glob("model*.safetensors") if path.stat().st_size]
        required = (directory / "config.json", directory / "tokenizer_config.json", *weights)
    if (not adapter and not weights) or any(not path.is_file() or not path.stat().st_size for path in required):
        artifact = "adapter" if adapter else "merged model"
        raise RuntimeError(f"training produced no complete top-level {artifact} artifact")


def _complete_checkpoints(output_dir):
    complete = []
    for directory in Path(output_dir).glob("checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", directory.name)
        state_file = directory / "trainer_state.json"
        if match is None or not state_file.is_file():
            continue
        try:
            state = json.loads(state_file.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        step = int(match.group(1))
        if state.get("global_step") != step:
            continue
        try:
            _require_saved_model(directory, adapter=True)
        except RuntimeError:
            continue
        complete.append((step, directory))
    return [directory for _, directory in sorted(complete)]


def _commit_new_checkpoints(output_dir, committed):
    for checkpoint in _complete_checkpoints(output_dir):
        if checkpoint.name not in committed:
            outputs.commit()
            committed.add(checkpoint.name)


def _run_training(command, output_dir):
    process = subprocess.Popen(command, cwd="/workspace")
    committed = set()
    while process.poll() is None:
        _commit_new_checkpoints(output_dir, committed)
        time.sleep(5)
    _commit_new_checkpoints(output_dir, committed)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    checkpoints = _complete_checkpoints(output_dir)
    if not checkpoints:
        raise RuntimeError("training produced no complete checkpoint-N adapter artifact")
    return checkpoints[-1]


@app.function(image=image, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def whoami():
    """Print only the authenticated Hugging Face account name."""
    sys.stdout.write(HfApi().whoami()["name"] + "\n")


@app.function(image=image, gpu="H100", timeout=7_200, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def train(run_name="sft", max_steps=None):
    adapter_dir = f"{OUTPUT_MOUNT}/checkpoints/{run_name}/adapter"
    command = [
        "halo",
        "launch",
        "sft",
        "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml",
        "-n",
        "1",
        "--report_to=none",
        f"--output_dir={adapter_dir}",
    ]
    if max_steps is not None:
        command.append(f"--max_steps={max_steps}")
    _run_training(command, adapter_dir)
    outputs.commit()


@app.function(image=image, timeout=3_600, memory=32_768, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def merge_and_publish(run_name):
    """Merge the newest complete adapter checkpoint and publish it privately."""
    adapter_dir = f"{OUTPUT_MOUNT}/checkpoints/{run_name}/adapter"
    checkpoints = _complete_checkpoints(adapter_dir)
    if not checkpoints:
        raise RuntimeError("training produced no complete checkpoint-N adapter artifact")
    checkpoint_dir = checkpoints[-1]
    merged_dir = f"{OUTPUT_MOUNT}/checkpoints/{run_name}/merged"
    subprocess.run(
        [
            "halo",
            "run",
            "merge-peft-adapters",
            "--adapter_dir",
            str(checkpoint_dir),
            "--output_dir",
            merged_dir,
            "--dtype",
            "bfloat16",
            "--max_shard_size",
            "2GB",
        ],
        cwd="/workspace",
        check=True,
    )
    _require_saved_model(merged_dir)
    outputs.commit()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.publish_hf",
            "--model-dir",
            merged_dir,
            "--run-name",
            run_name,
        ],
        cwd="/workspace",
        check=True,
    )


@app.function(image=image, timeout=600, volumes={OUTPUT_MOUNT: outputs})
def aggregate(model_json, base_json, output_dir):
    """Combine two completed single-model jobs without reserving a GPU."""
    paths = [Path(path).resolve() for path in (model_json, base_json, output_dir)]
    mount = Path(OUTPUT_MOUNT).resolve()
    if any(mount not in path.parents for path in paths):
        raise ValueError("aggregation inputs and output must be inside the outputs Volume")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.aggregate",
            "--model-json",
            model_json,
            "--base-json",
            base_json,
            "--output",
            output_dir,
        ],
        cwd="/workspace",
        check=True,
    )
    outputs.commit()


@app.function(image=image, gpu="H100", timeout=7_200, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def evaluate(model, seed, fresh_seed, revision=None, split="final", compare_base=False, limit=None, offset=0):
    """Evaluate a public fresh lot; this function has no access to sealed seeds."""
    _run_evaluation(
        model,
        revision,
        seed,
        split,
        ("--fresh-seed", str(fresh_seed)),
        compare_base=compare_base,
        limit=limit,
        offset=offset,
    )
