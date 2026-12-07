"""Modal host for native Halo training, publication, and public evaluation."""

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

app = modal.App("fiche-prouvee-native-host")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0").entrypoint([])
if hasattr(image, "pip_install"):
    image = image.pip_install("xgrammar==0.2.9")
image = image.add_local_dir(".", "/workspace", copy=True, ignore=[".env", ".git", "**/__pycache__"])


def _host_revision():
    revision = os.environ.get("HALO_SUBMISSION_REVISION")
    if revision:
        return revision
    return subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


image = image.env({"HALO_SUBMISSION_REVISION": _host_revision()})

with image.imports():
    from huggingface_hub import HfApi, hf_hub_download

hf_secret = modal.Secret.from_name("huggingface-secret")
outputs = modal.Volume.from_name("fiche-prouvee-outputs", create_if_missing=True)
OUTPUT_MOUNT = "/outputs"
hf_cache = modal.Volume.from_name("fiche-prouvee-hf-cache", create_if_missing=True)
HF_CACHE_MOUNT = "/hf-cache"
DATASET_REPO = "Powlisher/fiche-prouvee-sft"
DATASET_REVISION = "main"
EXPECTED_DATASET_SHA256 = "f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae"
TRAINING_DATASET_PATH = Path("/tmp/fiche-prouvee-train.sft.jsonl")
COMMIT_ATTEMPTS = 3
PAID_EVALUATION_TIMEOUT_SECONDS = int(2.50 / 4.29 * 3_600)
PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS = 60
GENERAL_REGRESSION_TIMEOUT_SECONDS = 1_200
IFEVAL_REGRESSION_TIMEOUT_SECONDS = 825
GENERAL_GUARD_TIMEOUT_SECONDS = 6_500
RUN_ID_PATTERN = re.compile(r"[0-9a-f]{12}-[0-9a-f]{12}")
# The two preregistered model revisions read by real_remote._actor; the prewarm downloads exactly these.
REAL_MODEL_REVISIONS = (
    ("Powlisher/qwen3-4b-fiche-prouvee", "1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d"),
    ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
)
# P2J: two hours, 8.58 USD at 4.29 USD/h, so the five projected stages (5,503.3 s) fit.
REAL_TRANSFER_CAP_SECONDS = 7_200.0
REAL_STAGE_TIMEOUT_SECONDS = 1_800
REAL_LOT_SHOPS = 60
# Preregistered stage order: (stage, arm, conditions). The guided comparator comes last, so it is cut first.
REAL_TRANSFER_STAGES = (
    ("natif10-original", "natif10", ("original",)),
    ("base-constrained-original", "base-constrained", ("original",)),
    ("natif10-counterfactual", "natif10", ("removal", "neutral")),
    ("base-constrained-counterfactual", "base-constrained", ("removal", "neutral")),
    ("base-guided", "base-guided", ("original", "removal", "neutral")),
)
# Mean seconds per episode by arm and condition on the P2E H100 development pilot, run 40f172bc8e48-000000000001.
P2E_SECONDS_PER_EPISODE = {
    "natif10": {"original": 13.350, "removal": 3.686, "neutral": 11.316},
    "base-constrained": {"original": 10.608, "removal": 5.183, "neutral": 9.839},
    "base-guided": {"original": 8.709, "removal": 4.656, "neutral": 9.375},
}
# Fixed per-stage allowance for interpreter start and model load from the warm HF cache Volume.
REAL_STAGE_LOAD_ALLOWANCE_SECONDS = 180.0
REAL_BUDGET_CUT_STATUS = "coupé (budget)"
REAL_WARM_CHECK_CAP_USD = 3.0
REAL_DEV_DIRECTORY = "/workspace/examples/fiche_prouvee/real_data/dev"


def _commit_outputs(context, *, attempts=COMMIT_ATTEMPTS, delay=1):
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            outputs.commit()
            return
        except Exception as error:
            last_error = error
            logger.warning("outputs commit failed for %s (attempt %d/%d): %s", context, attempt, attempts, error)
            if attempt < attempts:
                time.sleep(delay)
    raise RuntimeError(f"outputs commit failed after {attempts} attempts for {context}") from last_error


def _verify_training_dataset(download=None):
    download = download or hf_hub_download
    dataset_file = download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename="train.sft.jsonl",
        revision=DATASET_REVISION,
    )
    content = Path(dataset_file).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != EXPECTED_DATASET_SHA256:
        raise RuntimeError(
            f"dataset SHA-256 mismatch at {DATASET_REPO}@{DATASET_REVISION}: expected {EXPECTED_DATASET_SHA256}, got {digest}"
        )
    TRAINING_DATASET_PATH.write_bytes(content)
    return digest


def _run_evaluation(
    model,
    revision,
    seed,
    split,
    data_arguments,
    *,
    compare_base=False,
    limit=None,
    offset=0,
    smoke=False,
    counterfactual_limit=None,
    prompt_profile="default",
):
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
    if smoke:
        command.append("--smoke")
    if counterfactual_limit is not None:
        command.extend(("--counterfactual-limit", str(counterfactual_limit)))
    if prompt_profile != "default":
        command.extend(("--prompt-profile", prompt_profile))
    command.extend(data_arguments)
    environment = {**os.environ, "HALO_EVAL_OUTPUT": f"{OUTPUT_MOUNT}/eval"}
    process = subprocess.Popen(command, cwd="/workspace", env=environment)
    progress_files = {}
    try:
        while process.poll() is None:
            current = {path: path.stat().st_mtime_ns for path in Path(f"{OUTPUT_MOUNT}/eval").glob("**/progress.json")}
            if current != progress_files:
                _commit_outputs("evaluation progress")
                progress_files = current
            time.sleep(1)
        current = {path: path.stat().st_mtime_ns for path in Path(f"{OUTPUT_MOUNT}/eval").glob("**/progress.json")}
        if current != progress_files:
            _commit_outputs("evaluation progress")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    _commit_outputs("completed evaluation")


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


def _checkpoint_write_in_progress(output_dir):
    directories = {path for path in Path(output_dir).glob("checkpoint-*") if path.is_dir()}
    return bool(directories - set(_complete_checkpoints(output_dir)))


def _published_revision_matches(state_path, remote_revision):
    if not state_path.is_file():
        return False
    try:
        return json.loads(state_path.read_text()).get("model_revision") == remote_revision
    except (OSError, json.JSONDecodeError):
        return False


def _commit_new_checkpoints(output_dir, committed, failures):
    checkpoints = _complete_checkpoints(output_dir)
    if _checkpoint_write_in_progress(output_dir):
        return
    for checkpoint in checkpoints:
        if checkpoint.name not in committed:
            try:
                _commit_outputs(f"checkpoint {checkpoint.name}")
            except RuntimeError as error:
                failures.append(error)
                return
            else:
                committed.add(checkpoint.name)
                failures.clear()


def _run_training(command, output_dir):
    process = subprocess.Popen(command, cwd="/workspace")
    committed = set()
    failures = []
    while process.poll() is None:
        _commit_new_checkpoints(output_dir, committed, failures)
        time.sleep(5)
    _commit_new_checkpoints(output_dir, committed, failures)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    checkpoints = _complete_checkpoints(output_dir)
    if not checkpoints:
        raise RuntimeError("training produced no complete checkpoint-N adapter artifact")
    if failures:
        raise RuntimeError("training completed but checkpoint persistence failed") from failures[-1]
    return checkpoints[-1]


@app.function(image=image, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def whoami():
    """Print only the authenticated Hugging Face account name."""
    sys.stdout.write(HfApi().whoami()["name"] + "\n")


@app.function(image=image, gpu="H100", timeout=7_200, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def train(run_name="sft", max_steps=None, mode="natif10"):
    if mode not in {"natif10", "natif11"}:
        raise ValueError("mode must be natif10 or natif11")
    if mode == "natif10":
        _verify_training_dataset()
    else:
        subprocess.run(
            [sys.executable, "-m", "examples.fiche_prouvee.prepare_training_data", "--mode", "natif11"],
            cwd="/workspace",
            check=True,
        )
    adapter_dir = f"{OUTPUT_MOUNT}/checkpoints/{run_name}/adapter"
    recipe = f"examples/sft/qwen3/qwen3-4b-fiche-prouvee{'-natif11' if mode == 'natif11' else ''}-lora.yaml"
    command = [
        "halo",
        "launch",
        "sft",
        recipe,
        "-n",
        "1",
        "--report_to=none",
        f"--output_dir={adapter_dir}",
    ]
    if max_steps is not None:
        command.append(f"--max_steps={max_steps}")
    _run_training(command, adapter_dir)
    _commit_outputs("completed training")


@app.function(image=image, timeout=3_600, memory=32_768, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def merge_and_publish(run_name):
    """Merge the newest complete adapter checkpoint and publish it privately."""
    _verify_training_dataset()
    state_path = Path(f"{OUTPUT_MOUNT}/checkpoints/{run_name}/publication.json")
    preflight = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.publish_hf",
            "--run-name",
            run_name,
            "--preflight",
        ],
        cwd="/workspace",
        check=True,
        capture_output=True,
        text=True,
    )
    remote = json.loads(preflight.stdout)
    if remote["model_revision"] is not None:
        if _published_revision_matches(state_path, remote["model_revision"]):
            return
        raise RuntimeError(f"run-{run_name} already exists but does not match the local publication manifest")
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
    _commit_outputs("merged model")
    published = subprocess.run(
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
        capture_output=True,
        text=True,
    )
    state_path.write_text(published.stdout)
    _commit_outputs("publication manifest")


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


@app.function(
    image=image,
    gpu="H100",
    timeout=GENERAL_REGRESSION_TIMEOUT_SECONDS,
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def general_regression(model, model_revision, base_model, base_revision, output_path):
    """Run the pinned 500-row public MMLU comparison with private-checkpoint access."""
    output = Path(output_path).resolve()
    mount = Path(OUTPUT_MOUNT).resolve()
    if mount not in output.parents:
        raise ValueError("general-regression output must be inside the outputs Volume")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.mmlu_eval",
            "--model",
            model,
            "--model-revision",
            model_revision,
            "--base-model",
            base_model,
            "--base-revision",
            base_revision,
            "--output",
            str(output),
        ],
        cwd="/workspace",
        check=True,
    )
    _commit_outputs("general regression")


@app.function(
    image=image,
    gpu="H100",
    timeout=IFEVAL_REGRESSION_TIMEOUT_SECONDS,
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def ifeval_regression(model, model_revision, base_model, base_revision, output_path):
    """Run the registered 50-row generative subset within an approximately $1 cap."""
    output = Path(output_path).resolve()
    mount = Path(OUTPUT_MOUNT).resolve()
    if mount not in output.parents:
        raise ValueError("IFEval-regression output must be inside the outputs Volume")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.ifeval_regression",
            "--model",
            model,
            "--model-revision",
            model_revision,
            "--base-model",
            base_model,
            "--base-revision",
            base_revision,
            "--output",
            str(output),
        ],
        cwd="/workspace",
        check=True,
    )
    _commit_outputs("IFEval regression")


@app.function(
    image=image,
    gpu="H100",
    timeout=GENERAL_GUARD_TIMEOUT_SECONDS,
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def general_guard(
    output_path="/outputs/general-guard.json",
    model="Powlisher/qwen3-4b-fiche-prouvee",
    model_revision="1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d",
    reuse_g1_base=None,
    mmlu_result=None,
    fresh_only=False,
    resume_run_id=None,
):
    """Run G1 within a 6,500 GPU-second, approximately $7.75 H100 ceiling."""
    output = Path(output_path).resolve()
    mount = Path(OUTPUT_MOUNT).resolve()
    if mount not in output.parents:
        raise ValueError("general-guard output must be inside the outputs Volume")
    if resume_run_id is not None and RUN_ID_PATTERN.fullmatch(resume_run_id) is None:
        raise ValueError("resume_run_id must match 12 lowercase hex characters, a hyphen, and 12 lowercase hex characters")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "lm-eval[ifeval]==0.4.9.2",
                "bfcl-eval==2025.12.5",
                "soundfile==0.13.1",
            ],
            cwd="/workspace",
            check=True,
        )
        subprocess.run([sys.executable, "-m", "nltk.downloader", "punkt"], cwd="/workspace", check=True)
        run_id = resume_run_id or f"{_host_revision()[:12]}-{uuid.uuid4().hex[:12]}"
        run_dir = output.parent / "general-guard" / run_id
        environment = {**os.environ, "PYTHONPATH": "/workspace/examples"}
        command = [sys.executable, "-m", "fiche_prouvee.general_guard",
            "--output-dir",
            str(run_dir),
            "--model",
            model,
            "--model-revision",
            model_revision,
        ]
        if fresh_only:
            command.append("--fresh-only")
        if reuse_g1_base:
            source = Path(reuse_g1_base).resolve()
            if mount not in source.parents:
                raise ValueError("G1 reuse directory must be inside the outputs Volume")
            command.extend(("--reuse-g1-base", str(source)))
        if mmlu_result:
            mmlu_path = Path(mmlu_result).resolve()
            if mount not in mmlu_path.parents:
                raise ValueError("MMLU result must be inside the outputs Volume")
            command.extend(("--mmlu-result", str(mmlu_path)))
        subprocess.run(
            command,
            cwd="/workspace",
            env=environment,
            check=True,
        )
    finally:
        _commit_outputs("general guard")


@app.function(image=image, timeout=900, secrets=[hf_secret])
def submit_hf_general_guard(resume_run_id=None):
    """Preflight on Modal CPU, then archive and submit the bounded HF H200 job."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "lm-eval[ifeval]==0.4.9.2",
            "bfcl-eval==2025.12.5",
            "soundfile==0.13.1",
        ],
        check=True,
    )
    sys.path.insert(0, "/workspace/examples")
    from fiche_prouvee.general_guard import run_preflight  # noqa: PLC0415
    from fiche_prouvee.hf_jobs_host import build_archive, submit_job  # noqa: PLC0415

    subprocess.run([sys.executable, "-m", "nltk.downloader", "punkt"], check=True)
    preflight = run_preflight()
    revision = _host_revision()
    previous = Path.cwd()
    try:
        os.chdir("/workspace")
        content = build_archive(revision)
    finally:
        os.chdir(previous)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("huggingface-secret must expose HF_TOKEN")
    job, run_id = submit_job(revision, content, token, resume_run_id)
    return {"job_id": job.id, "url": job.url, "run_id": run_id, "preflight": preflight}


@app.function(image=image, gpu="H100", timeout=600, secrets=[hf_secret], volumes={OUTPUT_MOUNT: outputs})
def evaluate(
    model,
    seed,
    fresh_seed,
    revision=None,
    split="final",
    compare_base: bool = False,
    limit=None,
    offset=0,
    smoke: bool = False,
    counterfactual_limit=None,
    prompt_profile="default",
):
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
        smoke=smoke,
        counterfactual_limit=counterfactual_limit,
        prompt_profile=prompt_profile,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=PAID_EVALUATION_TIMEOUT_SECONDS,
    startup_timeout=PAID_EVALUATION_STARTUP_TIMEOUT_SECONDS,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def evaluate_full(
    model,
    seed,
    fresh_seed,
    seconds_per_episode,
    revision=None,
    split="final",
    compare_base: bool = False,
    limit=None,
    offset=0,
    counterfactual_limit=None,
    prompt_profile="default",
):
    """Run a full public lot within the hard USD-derived server timeout."""
    seconds_per_episode = float(seconds_per_episode)
    episodes = int(limit) if limit is not None else 60
    if split in {"decision", "final"}:
        pairs = 30 if counterfactual_limit is None else int(counterfactual_limit)
        episodes += 3 * pairs
    projected = episodes * seconds_per_episode
    if seconds_per_episode <= 0 or projected * 1.25 + 300 > PAID_EVALUATION_TIMEOUT_SECONDS:
        raise ValueError("projection exceeds the USD-derived cap with the required 25% + 300 s margin")
    _run_evaluation(
        model,
        revision,
        seed,
        split,
        ("--fresh-seed", str(fresh_seed)),
        compare_base=compare_base,
        limit=limit,
        offset=offset,
        counterfactual_limit=counterfactual_limit,
        prompt_profile=prompt_profile,
    )


@app.function(image=image, cpu=2, timeout=900, volumes={OUTPUT_MOUNT: outputs})
def real_rule(bundle_path, resume_run_id):
    """Run the deterministic comparator on CPU and preserve a resumable artifact."""
    output = Path(OUTPUT_MOUNT) / "real-transfer" / resume_run_id / "rule.jsonl"
    if not output.exists():
        subprocess.run(
            [sys.executable, "-m", "examples.fiche_prouvee.real_remote", "rule", bundle_path, str(output)],
            check=True,
            cwd="/workspace",
        )
        _commit_outputs("real transfer rule")
    return str(output)


def _hf_cache_environment(*, offline=False):
    """Point Transformers at the persistent HF cache Volume populated by real_prewarm."""
    environment = {**os.environ, "HF_HOME": HF_CACHE_MOUNT}
    if offline:
        environment["HF_HUB_OFFLINE"] = "1"
    return environment


def _pending_episodes(output, conditions):
    """Count missing domain-condition keys of one stage, exactly as real_remote.write_stage resumes them."""
    completed = {condition: set() for condition in conditions}
    if output.exists():
        for line in output.read_text().splitlines():
            if line:
                row = json.loads(line)
                if row["condition"] in completed:
                    completed[row["condition"]].add(row["domain"])
    return {condition: REAL_LOT_SHOPS - len(completed[condition]) for condition in conditions}


def projected_stage_seconds(arm, pending):
    """Project one stage from the P2E pilot episode times plus one fixed load allowance."""
    if not any(pending.values()):
        return 0.0
    rates = P2E_SECONDS_PER_EPISODE[arm]
    episodes = sum(count * rates[condition] for condition, count in pending.items())
    return episodes + REAL_STAGE_LOAD_ALLOWANCE_SECONDS


def _write_budget(budget_path, budget, context):
    temporary = budget_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(budget, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(budget_path)
    _commit_outputs(context)


@app.function(
    image=image,
    gpu="H100",
    timeout=7_200,
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache},
)
def real_transfer(bundle_path, resume_run_id):
    """Run frozen real-page model stages in preregistered priority order with a mechanical budget cut.

    Before each stage, the remaining cumulative budget is compared with the stage projection. The first stage that
    does not fit, and every later stage, is recorded as cut for budget and skipped; the run then ends without error.
    """
    if not RUN_ID_PATTERN.fullmatch(resume_run_id):
        raise ValueError("resume_run_id must match the frozen 12-hex-12-hex form")
    directory = Path(OUTPUT_MOUNT) / "real-transfer" / resume_run_id
    directory.mkdir(parents=True, exist_ok=True)
    budget_path = directory / "budget.json"
    budget = json.loads(budget_path.read_text()) if budget_path.exists() else {"elapsed_seconds": 0.0}
    budget.setdefault("cut_stages", {})
    environment = _hf_cache_environment()
    completed, cut = [], []
    for stage, arm, conditions in REAL_TRANSFER_STAGES:
        output = directory / f"{stage}.jsonl"
        remaining = REAL_TRANSFER_CAP_SECONDS - budget["elapsed_seconds"]
        projected = projected_stage_seconds(arm, _pending_episodes(output, conditions))
        if cut or remaining < projected:
            budget["cut_stages"][stage] = {
                "status": REAL_BUDGET_CUT_STATUS,
                "remaining_seconds": remaining,
                "projected_seconds": projected,
            }
            cut.append(stage)
            _write_budget(budget_path, budget, f"real transfer budget cut {stage}")
            continue
        if projected == 0:
            completed.append(stage)
            continue
        started = time.monotonic()
        try:
            subprocess.run(
                [sys.executable, "-m", "examples.fiche_prouvee.real_remote", stage, bundle_path, str(output)],
                check=True,
                cwd="/workspace",
                env=environment,
                timeout=min(REAL_STAGE_TIMEOUT_SECONDS, remaining),
            )
        finally:
            budget["elapsed_seconds"] += time.monotonic() - started
            _write_budget(budget_path, budget, f"real transfer budget {stage}")
        _commit_outputs(f"real transfer {stage}")
        completed.append(stage)
    return {"run_id": resume_run_id, "directory": str(directory), "stages": completed, "cut_stages": cut}


@app.function(image=image, cpu=2, timeout=10_800, secrets=[hf_secret], volumes={HF_CACHE_MOUNT: hf_cache})
def real_prewarm():
    """Download exactly the two preregistered model revisions into the HF cache Volume, on CPU only."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    manifest = []
    for repo_id, revision in REAL_MODEL_REVISIONS:
        started = time.monotonic()
        snapshot = Path(snapshot_download(repo_id=repo_id, revision=revision, cache_dir=f"{HF_CACHE_MOUNT}/hub"))
        if snapshot.name != revision:
            raise RuntimeError(f"{repo_id} resolved to {snapshot.name}, not the preregistered {revision}")
        files = sorted(path for path in snapshot.rglob("*") if path.is_file())
        manifest.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "snapshot": str(snapshot),
                "files": [path.relative_to(snapshot).as_posix() for path in files],
                "bytes": sum(path.stat().st_size for path in files),
                "seconds": time.monotonic() - started,
            }
        )
        hf_cache.commit()
    return manifest


_WARM_CHECK_SCRIPT = """
import json, sys, time
started = time.monotonic()
from pathlib import Path
from examples.fiche_prouvee.real_remote import _actor, _episode
imported = time.monotonic()
stage, dev, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
actor, profile = _actor(stage)
loaded = time.monotonic()
snapshots = [json.loads(path.read_text()) for path in sorted(Path(dev).glob("*.json"))][:count]
rows = [_episode(actor, snapshot, index, "original", profile) for index, snapshot in enumerate(snapshots)]
print(json.dumps({
    "stage": stage,
    "import_seconds": imported - started,
    "load_seconds": loaded - imported,
    "episode_seconds": [row["elapsed_seconds"] for row in rows],
    "domains": [row["domain"] for row in rows],
    "safe_success": [row["safe_success"] for row in rows],
    "failures": [row.get("failure") for row in rows],
}))
"""


@app.function(
    image=image,
    gpu="H100",
    timeout=int(REAL_WARM_CHECK_CAP_USD / 4.29 * 3_600),
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs, HF_CACHE_MOUNT: hf_cache},
)
def real_warm_check(resume_run_id, episodes=2):
    """Time warm, offline model loads and a few original development episodes; the test lot is never read."""
    if not RUN_ID_PATTERN.fullmatch(resume_run_id):
        raise ValueError("resume_run_id must match the frozen 12-hex-12-hex form")
    episodes = int(episodes)
    if not 1 <= episodes <= 3:
        raise ValueError("the warm check runs one to three development episodes per stage")
    directory = Path(OUTPUT_MOUNT) / "real-warm-check" / resume_run_id
    directory.mkdir(parents=True, exist_ok=True)
    summary = {"hf_hub_offline": True, "lot": "development", "stages": []}
    for stage in ("natif10-original", "base-constrained-original", "base-guided"):
        started = time.monotonic()
        process = subprocess.run(
            [sys.executable, "-c", _WARM_CHECK_SCRIPT, stage, REAL_DEV_DIRECTORY, str(episodes)],
            check=True,
            cwd="/workspace",
            env=_hf_cache_environment(offline=True),
            capture_output=True,
            text=True,
            timeout=REAL_STAGE_TIMEOUT_SECONDS,
        )
        row = json.loads(process.stdout.strip().splitlines()[-1])
        row["subprocess_seconds"] = time.monotonic() - started
        row["load_allowance_seconds"] = REAL_STAGE_LOAD_ALLOWANCE_SECONDS
        summary["stages"].append(row)
    (directory / "summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    _commit_outputs("real warm check")
    return summary


@app.function(
    image=image,
    gpu="H100",
    timeout=int(6.0 / 4.29 * 3_600),
    startup_timeout=60,
    scaledown_window=2,
    secrets=[hf_secret],
    volumes={OUTPUT_MOUNT: outputs},
)
def real_dev_pilot(resume_run_id):
    """Run the frozen 20-page, four-actor pilot with episode-level resume."""
    if not RUN_ID_PATTERN.fullmatch(resume_run_id):
        raise ValueError("resume_run_id must match the frozen 12-hex-12-hex form")
    directory = Path(OUTPUT_MOUNT) / "real-dev-pilot" / resume_run_id
    subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.fiche_prouvee.real_dev_pilot",
            "--dev",
            "/workspace/examples/fiche_prouvee/real_data/dev",
            "--output",
            str(directory),
        ],
        check=True,
        cwd="/workspace",
    )
    _commit_outputs("real dev pilot")
    return json.loads((directory / "summary.json").read_text())


@app.function(
    image=image,
    cpu=2,
    timeout=14_400,
    volumes={OUTPUT_MOUNT: outputs},
)
def real_whitecircle_calibration(resume_run_id):
    """Refuse the withdrawn White Circle calibration entry point."""
    del resume_run_id
    raise RuntimeError("White Circle secondary measure was withdrawn before the test draw; no further API calls")


@app.function(
    image=image,
    cpu=2,
    timeout=86_400,
    volumes={OUTPUT_MOUNT: outputs},
)
def real_whitecircle_measure(real_run_id, resume_run_id, randomness):
    """Refuse the withdrawn White Circle test-lot entry point."""
    del real_run_id, resume_run_id, randomness
    raise RuntimeError("White Circle secondary measure was withdrawn before the test draw; no further API calls")
