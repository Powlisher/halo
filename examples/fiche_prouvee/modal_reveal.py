"""Separate Modal app for evaluation with sealed seeds."""

import json
import os
import stat
import tempfile
from pathlib import Path

import modal

from examples.fiche_prouvee.fiche_prouvee.freeze import assert_final_reveal_ready
from examples.fiche_prouvee.modal_host import (
    OUTPUT_MOUNT,
    PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS,
    PAID_EVALUATION_TIMEOUT_SECONDS,
    _run_evaluation,
    hf_secret,
    image,
    outputs,
)

# Host-side import happens before Modal requests a GPU.  Repeat remotely to
# protect direct invocation and images where Git metadata is unavailable.
if modal.is_local():
    assert_final_reveal_ready()

app = modal.App("fiche-prouvee-native-reveal")
seed_secret = modal.Secret.from_name("fiche-prouvee-seeds")


@app.function(
    image=image,
    gpu="H100",
    timeout=PAID_EVALUATION_TIMEOUT_SECONDS,
    startup_timeout=PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS,
    scaledown_window=2,
    secrets=[hf_secret, seed_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def reveal(model, seed, split, revision=None, compare_base: bool = False, prompt_profile="default"):
    """Evaluate one model on a sealed lot; base comparison is an explicit opt-in."""
    # The image deliberately excludes .git; the host-side call above already
    # checked the clean worktree, while this verifies the embedded full SHA.
    assert_final_reveal_ready(require_git=False)
    payload = os.environ["HALO_SEALED_SEEDS_JSON"]
    json.loads(payload)
    with tempfile.TemporaryDirectory(prefix="fiche-prouvee-seeds-", dir="/dev/shm") as temporary:
        seed_file = Path(temporary) / "sealed-seeds.json"
        descriptor = os.open(seed_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, stat.S_IRUSR | stat.S_IWUSR)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(payload)
        _run_evaluation(
            model,
            revision,
            seed,
            split,
            ("--reveal", "--sealed-seeds", str(seed_file)),
            compare_base=compare_base,
            prompt_profile=prompt_profile,
        )
