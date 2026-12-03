"""Optional Modal host that runs the unchanged native Halo commands."""

import subprocess

import modal

app = modal.App("fiche-prouvee-native-host")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
image = image.add_local_dir(".", "/workspace", copy=True, ignore=[".env", ".git", "**/__pycache__"])


@app.function(image=image, gpu="H100", timeout=7_200)
def train():
    subprocess.run(
        [
            "halo",
            "launch",
            "sft",
            "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml",
            "-n",
            "1",
            "--report_to=none",
        ],
        cwd="/workspace",
        check=True,
    )


@app.function(image=image, gpu="H100", timeout=3_600)
def evaluate(model, seed, split="final"):
    subprocess.run(
        [
            "bash",
            "examples/fiche_prouvee/eval.sh",
            "--model",
            model,
            "--seed",
            str(seed),
            "--split",
            split,
            "--reveal",
        ],
        cwd="/workspace",
        check=True,
    )
