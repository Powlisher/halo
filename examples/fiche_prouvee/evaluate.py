"""Command-line entry point for native Fiche Prouvée evaluation."""

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import (
    _sealed_seeds,
    canonical,
    counterfactual_pairs,
    disjunction_proof,
    generate_split,
    generate_split_fingerprints,
    hidden_disjunction_proof,
)
from .fiche_prouvee.decision import final_comparison
from .fiche_prouvee.evaluation import comparison_table, evaluate_batch, evaluate_counterfactual_pairs

ROOT = Path(__file__).resolve().parents[2]
FINAL_FREEZE = Path(__file__).with_name("final-freeze.json")
PROTOCOL = ROOT / "human-docs/fiche-prouvee-protocol.md"
GENERATOR = Path(__file__).resolve().parent / "fiche_prouvee/data.py"
REVISION_FILE = ROOT / ".halo-submission-revision"


class MeasuredActor:
    """Count model generations and generated tokens without changing actor behavior."""

    def __init__(self, actor):
        self.actor = actor
        self.generations = 0
        self.tokens_generated = 0

    def generate(self, messages, tools, seed):
        text = self.actor.generate(messages, tools, seed)
        self.generations += 1
        self.tokens_generated += self.actor.last_generation_tokens
        return text


def _runtime(actor, started, episodes, *, load_seconds, partial):
    episode_seconds = time.monotonic() - started
    return {
        "elapsed_seconds": load_seconds + episode_seconds,
        "load_seconds": load_seconds,
        "episode_seconds": episode_seconds,
        "episodes": episodes,
        "generations": actor.generations,
        "tokens_generated": actor.tokens_generated,
        "seconds_per_episode": episode_seconds / episodes if episodes else None,
        "partial": partial,
    }


def _write_json(path, value):
    """Atomically replace one JSON artifact so polling never sees a torn file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _write_progress(output, result, runtime, phase):
    output.mkdir(parents=True, exist_ok=True)
    partial = dict(result)
    if isinstance(partial.get("episodes"), list):
        partial["episode_results"] = partial.pop("episodes")
    partial.update(runtime)
    _write_json(output / "model.json", partial)
    _write_json(
        output / "progress.json",
        {**runtime, "phase": phase, "updated_at": datetime.datetime.now(datetime.UTC).isoformat()},
    )


def _load_data(args):
    if bool(args.catalog) != bool(args.scenarios):
        raise ValueError("--catalog and --scenarios must be supplied together")
    modes = int(bool(args.catalog)) + int(args.reveal) + int(args.fresh_seed is not None)
    if modes != 1:
        raise ValueError("choose exactly one data source: --reveal, --fresh-seed, or --catalog/--scenarios")
    if args.reveal:
        if args.split not in {"decision", "final"}:
            raise ValueError("--reveal only supports the sealed decision and final splits")
        split_seeds = _sealed_seeds(args.sealed_seeds, args.commitments)
        catalog, scenarios = generate_split(args.split, split_seeds[args.split])
        source = {"mode": "sealed", "split": args.split}
        public_bundles = {
            "train": generate_split("train"),
            "validation": generate_split("validation"),
        }
        visible_bundles = {**public_bundles, args.split: (catalog, scenarios)}
        source["disjunction"] = disjunction_proof(visible_bundles)
        # The decision job never constructs final content. The decision/final
        # disjunction is checked only when final is deliberately revealed.
        if args.split == "final":
            hidden_fingerprints = generate_split_fingerprints("decision", split_seeds["decision"])
            source["disjunction"].update(hidden_disjunction_proof(visible_bundles, "decision", hidden_fingerprints))
            del hidden_fingerprints
        if any(values["exact_overlap"] or values["near_duplicate_count"] for values in source["disjunction"].values()):
            raise ValueError("sealed split overlaps a development split")
    elif args.fresh_seed is not None:
        catalog, scenarios = generate_split(args.split, args.fresh_seed)
        source = {"mode": "fresh", "split": args.split, "public_seed": args.fresh_seed}
    else:
        catalog_text = Path(args.catalog).read_text()
        scenarios_text = Path(args.scenarios).read_text()
        catalog = json.loads(catalog_text)
        scenarios = [json.loads(line) for line in scenarios_text.splitlines() if line]
        source = {"mode": "files", "split": args.split}
    catalog_text = canonical(catalog) + "\n"
    scenarios_text = "".join(canonical(row) + "\n" for row in scenarios)
    source["catalog_sha256"] = hashlib.sha256(catalog_text.encode()).hexdigest()
    source["scenarios_sha256"] = hashlib.sha256(scenarios_text.encode()).hexdigest()
    source["generator_sha256"] = hashlib.sha256(GENERATOR.read_bytes()).hexdigest()
    source["protocol_sha256"] = hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    if args.commitments:
        source["commitments_sha256"] = hashlib.sha256(Path(args.commitments).read_bytes()).hexdigest()
    return catalog, scenarios, source


def _weights_sha256(directory):
    files = sorted(Path(directory).rglob("*.safetensors"), key=lambda path: path.relative_to(directory).as_posix())
    if not files:
        raise FileNotFoundError(f"no .safetensors weights found under {directory}")
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    return digest.hexdigest()


def _model_provenance(model, revision=None, api=None, snapshot=None):
    api = api or HfApi()
    resolved = api.model_info(model, revision=revision).sha
    snapshot = snapshot or snapshot_download
    directory = snapshot(
        repo_id=model,
        revision=resolved,
        allow_patterns="*.safetensors",
    )
    return {"hub_revision": resolved, "weights_sha256": _weights_sha256(directory)}


def _submission_revision(environ=None, revision_file=REVISION_FILE):
    environ = os.environ if environ is None else environ
    revision = environ.get("HALO_SUBMISSION_REVISION")
    if revision:
        return revision.strip()
    revision_file = Path(revision_file)
    if revision_file.is_file():
        revision = revision_file.read_text().strip()
        if revision:
            return revision
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            "submission revision unavailable: set HALO_SUBMISSION_REVISION, provide "
            f"{revision_file}, or run from a Git checkout"
        ) from error


def assert_final_reveal_ready(environ=None, freeze_file=FINAL_FREEZE, git_runner=None):
    """Refuse a final reveal unless the committed freeze identifies a clean HEAD."""
    environ = os.environ if environ is None else environ
    freeze = json.loads(Path(freeze_file).read_text())
    if freeze.get("expected_submission_revision") != "git:HEAD":
        raise RuntimeError("final freeze does not name the committed git HEAD contract")
    git_runner = git_runner or subprocess.run
    try:
        head = git_runner(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = git_runner(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        head = None
        dirty = ""
    declared = _submission_revision(environ=environ)
    if head is not None and dirty:
        raise RuntimeError("final reveal requires a clean Git worktree")
    if head is not None and declared != head:
        raise RuntimeError(f"HALO submission revision {declared} does not match checked-out FINAL commit {head}")
    if not re.fullmatch(r"[0-9a-f]{40}", declared):
        raise RuntimeError("final reveal requires a full 40-character submission commit")
    return declared


def _trace(model, base_model, provenance, seed, split, data_source, submission_revision, prompt_profile="default"):
    fingerprint = hashlib.sha256(
        canonical(
            {
                "catalog_sha256": data_source["catalog_sha256"],
                "scenarios_sha256": data_source["scenarios_sha256"],
            }
        ).encode()
    ).hexdigest()
    return {
        "model": model,
        "base_model": base_model,
        **provenance,
        "seed": seed,
        "split": split,
        "git_commit": submission_revision,
        "batch_fingerprint": fingerprint,
        "prompt_profile": prompt_profile,
    }


def _automatic_run_id(split, seed, model, checkpoint_hash):
    parameters = canonical({"split": split, "seed": seed, "model": model, "checkpoint_hash": checkpoint_hash}).encode()
    short_hash = hashlib.sha256(parameters).hexdigest()[:8]
    timestamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{timestamp}-{short_hash}"


def _output_path(output, split, seed, model, run_id=None, checkpoint_hash=None):
    model_tag = (checkpoint_hash or hashlib.sha256(model.encode()).hexdigest())[:12]
    run_tag = run_id or _automatic_run_id(split, seed, model, model_tag)
    path = Path(output).resolve() / f"{split}-seed-{seed}-{model_tag}" / run_tag
    if path == ROOT or ROOT in path.parents:
        raise ValueError("evaluation output must be outside the repository checkout")
    if path.exists():
        raise FileExistsError(f"evaluation output already exists: {path}")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--revision", help="Model Hub revision or immutable run tag")
    parser.add_argument("--base-revision", help="Optional base-model Hub revision")
    parser.add_argument(
        "--compare-base", action="store_true", help="Also evaluate the base and write paired statistics"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("validation", "decision", "final"), default="final")
    parser.add_argument("--output", required=True)
    parser.add_argument("--catalog", help="Local catalog JSON fallback; requires --scenarios")
    parser.add_argument("--scenarios", help="Local scenario JSONL fallback; requires --catalog")
    parser.add_argument("--reveal", action="store_true", help="Verify and replay the sealed split")
    parser.add_argument("--fresh-seed", type=int, help="Generate a distinct public jury replay lot")
    parser.add_argument("--sealed-seeds", default="~/.halo-budget/sealed-seeds.json")
    parser.add_argument(
        "--commitments",
        default=str(Path(__file__).resolve().with_name("sealed-commitments.json")),
    )
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--prompt-profile", choices=("default", "guided"), default="default")
    parser.add_argument("--run-id", help="Distinct label for a repeated run; existing output is never overwritten")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N public replay cases")
    parser.add_argument("--offset", type=int, default=0, help="Skip the first N public replay cases")
    parser.add_argument("--smoke", action="store_true", help="Skip decision counterfactuals for a bounded smoke")
    parser.add_argument(
        "--counterfactual-limit", type=int, help="Evaluate only the first N decision counterfactual triples"
    )
    args = parser.parse_args()
    if args.smoke and args.counterfactual_limit is not None:
        raise ValueError("--smoke and --counterfactual-limit are mutually exclusive")
    if args.counterfactual_limit is not None and args.counterfactual_limit < 0:
        raise ValueError("--counterfactual-limit must be non-negative")
    submission_revision = _submission_revision()
    catalog, scenarios, data_source = _load_data(args)
    pairs = None
    if args.split in {"decision", "final"} and not args.smoke:
        pairs = counterfactual_pairs(catalog, scenarios)
        if args.counterfactual_limit is not None:
            pairs = pairs[: args.counterfactual_limit]
    if args.offset or args.limit is not None:
        if args.offset < 0 or (args.limit is not None and args.limit <= 0) or args.reveal:
            raise ValueError("--offset must be non-negative, --limit positive, and both require public replay")
        end = None if args.limit is None else args.offset + args.limit
        scenarios = scenarios[args.offset : end]
        scenarios_text = "".join(canonical(row) + "\n" for row in scenarios)
        data_source["scenarios_sha256"] = hashlib.sha256(scenarios_text.encode()).hexdigest()
        data_source["offset"] = args.offset
        if args.limit is not None:
            data_source["limit"] = args.limit
    output = _output_path(
        args.output,
        args.split,
        args.seed,
        args.model,
        args.run_id,
    )
    output.mkdir(parents=True, exist_ok=False)
    empty_actor = MeasuredActor(None)
    _write_progress(
        output,
        {"data_source": data_source, "model": args.model, "seed": args.seed, "split": args.split},
        _runtime(empty_actor, time.monotonic(), 0, load_seconds=0.0, partial=True),
        "loading",
    )
    load_started = time.monotonic()
    model_provenance = _model_provenance(args.model, args.revision)
    base_provenance = None
    model_actor = MeasuredActor(
        TransformersActor(args.model, sampled=not args.greedy, revision=model_provenance["hub_revision"])
    )
    load_seconds = time.monotonic() - load_started
    started = time.monotonic()
    trace = _trace(
        args.model,
        args.base_model,
        model_provenance,
        args.seed,
        args.split,
        data_source,
        submission_revision,
        args.prompt_profile,
    )
    partial_result = {"data_source": data_source, **trace}

    def save_main_progress(result):
        partial_result.update(result)
        _write_progress(
            output,
            partial_result,
            _runtime(model_actor, started, len(result["episodes"]), load_seconds=load_seconds, partial=True),
            "main",
        )

    model_result = evaluate_batch(
        model_actor,
        catalog,
        scenarios,
        args.seed,
        on_progress=save_main_progress,
        prompt_profile=args.prompt_profile,
    )
    model_result["data_source"] = data_source
    model_result.update(trace)
    if args.split in {"decision", "final"} and not args.smoke:

        def save_counterfactual_progress(result):
            partial_result["counterfactual"] = result
            completed = len(model_result["episodes"]) + sum(len(rows) for rows in result["episodes"].values())
            _write_progress(
                output,
                partial_result,
                _runtime(model_actor, started, completed, load_seconds=load_seconds, partial=True),
                "counterfactual",
            )

        model_result["counterfactual"] = evaluate_counterfactual_pairs(
            model_actor,
            pairs,
            args.seed,
            on_progress=save_counterfactual_progress,
            prompt_profile=args.prompt_profile,
        )
    episode_count = len(model_result["episodes"])
    if "counterfactual" in model_result:
        episode_count += 3 * model_result["counterfactual"]["count"]
    model_output = {**model_result, "episode_results": model_result["episodes"]}
    model_output.pop("episodes")
    model_output.update(_runtime(model_actor, started, episode_count, load_seconds=load_seconds, partial=False))
    _write_json(output / "model.json", model_output)
    if args.compare_base:
        base_load_started = time.monotonic()
        base_provenance = _model_provenance(args.base_model, args.base_revision)
        base_actor = MeasuredActor(
            TransformersActor(args.base_model, sampled=not args.greedy, revision=base_provenance["hub_revision"])
        )
        base_load_seconds = time.monotonic() - base_load_started
        base_started = time.monotonic()
        base_result = evaluate_batch(base_actor, catalog, scenarios, args.seed, prompt_profile=args.prompt_profile)
        base_result["data_source"] = data_source
        base_result.update(
            _trace(
                args.base_model,
                args.base_model,
                base_provenance,
                args.seed,
                args.split,
                data_source,
                submission_revision,
                args.prompt_profile,
            )
        )
        if args.split in {"decision", "final"} and not args.smoke:
            base_result["counterfactual"] = evaluate_counterfactual_pairs(
                base_actor, pairs, args.seed, prompt_profile=args.prompt_profile
            )
        base_episodes = len(base_result["episodes"])
        if "counterfactual" in base_result:
            base_episodes += 3 * base_result["counterfactual"]["count"]
        base_output = {**base_result, "episode_results": base_result["episodes"]}
        base_output.pop("episodes")
        base_output.update(
            _runtime(base_actor, base_started, base_episodes, load_seconds=base_load_seconds, partial=False)
        )
        _write_json(output / "base.json", base_output)
        (output / "comparison.tsv").write_text(comparison_table(base_result, model_result))
        comparison = final_comparison(base_result, model_result)
        comparison.update(
            _trace(
                args.model,
                args.base_model,
                model_provenance,
                args.seed,
                args.split,
                data_source,
                submission_revision,
                args.prompt_profile,
            )
        )
        comparison["base_hub_revision"] = base_provenance["hub_revision"]
        comparison["base_weights_sha256"] = base_provenance["weights_sha256"]
        _write_json(output / "comparison.json", comparison)
    summary = {
        "metrics": model_result["metrics"],
        **{
            key: model_output[key]
            for key in (
                "elapsed_seconds",
                "load_seconds",
                "seconds_per_episode",
                "episodes",
                "generations",
                "tokens_generated",
            )
        },
        "json_path": str(output / "model.json"),
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
