"""Modal host for native Halo commands; credentials and sealed seeds stay in named secrets."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

app = modal.App("fiche-prouvee-native-host")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = image.add_local_dir(".", "/workspace", copy=True, ignore=[".env", ".git", "**/__pycache__"])

with image.imports():
    from huggingface_hub import HfApi

hf_secret = modal.Secret.from_name("huggingface-secret")
outputs = modal.Volume.from_name("fiche-prouvee-outputs", create_if_missing=True)
OUTPUT_MOUNT = "/outputs"


def _run_evaluation(model, revision, seed, split, data_arguments):
    command = [
        "bash",
        "examples/fiche_prouvee/eval.sh",
        "--model",
        model,
        "--seed",
        str(seed),
        "--split",
        split,
        "--compare-base",
    ]
    if revision:
        command.extend(("--revision", revision))
    command.extend(data_arguments)
    environment = {**os.environ, "HALO_EVAL_OUTPUT": f"{OUTPUT_MOUNT}/eval"}
    subprocess.run(command, cwd="/workspace", env=environment, check=True)
    outputs.commit()


def _require_saved_model(directory):
    directory = Path(directory)
    weights = [path for path in directory.rglob("*.safetensors") if path.stat().st_size]
    configs = list(directory.rglob("config.json")) + list(directory.rglob("adapter_config.json"))
    if not weights or not configs:
        raise RuntimeError("training produced no nonempty SafeTensors weights and model configuration")


@app.function(image=image, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def whoami():
    """Print only the authenticated Hugging Face account name."""
    sys.stdout.write(HfApi().whoami()["name"] + "\n")


@app.function(image=image, gpu="H100", timeout=7_200, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def train(run_name="sft"):
    output_dir = f"{OUTPUT_MOUNT}/checkpoints/{run_name}"
    subprocess.run(
        [
            "halo",
            "launch",
            "sft",
            "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml",
            "-n",
            "1",
            "--report_to=none",
            f"--output_dir={output_dir}",
        ],
        cwd="/workspace",
        check=True,
    )
    _require_saved_model(output_dir)
    outputs.commit()


@app.function(image=image, gpu="H100", timeout=3_600, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def evaluate(model, seed, fresh_seed, revision=None, split="final"):
    """Evaluate a public fresh lot; this function has no access to sealed seeds."""
    _run_evaluation(model, revision, seed, split, ("--fresh-seed", str(fresh_seed)))


@app.function(
    image=image,
    gpu="H100",
    timeout=3_600,
    secrets=[hf_secret, modal.Secret.from_name("fiche-prouvee-seeds")],
    volumes={OUTPUT_MOUNT: outputs},
)
def reveal(model, seed, revision=None, split="final"):
    """Evaluate a sealed lot; the dedicated secret exists only for this remote command."""
    payload = os.environ["HALO_SEALED_SEEDS_JSON"]
    json.loads(payload)
    with tempfile.TemporaryDirectory(prefix="fiche-prouvee-seeds-", dir="/dev/shm") as temporary:
        seed_file = Path(temporary) / "sealed-seeds.json"
        seed_file.write_text(payload)
        seed_file.chmod(0o600)
        _run_evaluation(model, revision, seed, split, ("--reveal", "--sealed-seeds", str(seed_file)))
