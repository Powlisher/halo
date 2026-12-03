"""Command-line entry point for native Fiche Prouvée evaluation."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import (
    _sealed_seeds,
    canonical,
    counterfactual_pairs,
    disjunction_proof,
    generate_split,
)
from .fiche_prouvee.decision import final_comparison
from .fiche_prouvee.evaluation import comparison_table, evaluate_batch, evaluate_counterfactual_pairs

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "human-docs/fiche-prouvee-protocol.md"
GENERATOR = Path(__file__).resolve().parent / "fiche_prouvee/data.py"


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
        bundles = {
            "train": generate_split("train"),
            "validation": generate_split("validation"),
            args.split: (catalog, scenarios),
        }
        source["disjunction"] = disjunction_proof(bundles)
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
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _model_provenance(model, revision=None, api=None, snapshot=None):
    api = api or HfApi()
    resolved = api.model_info(model, revision=revision).sha
    snapshot = snapshot or snapshot_download
    directory = snapshot(
        repo_id=model,
        revision=resolved,
        allow_patterns="*.safetensors",
        local_files_only=True,
    )
    return {"hub_revision": resolved, "weights_sha256": _weights_sha256(directory)}


def _git_commit():
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _trace(model, base_model, provenance, seed, split, data_source):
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
        "git_commit": _git_commit(),
        "batch_fingerprint": fingerprint,
    }


def _output_path(output, split, seed, model, run_id=None, checkpoint_hash=None):
    model_tag = (checkpoint_hash or hashlib.sha256(model.encode()).hexdigest())[:12]
    run_tag = run_id or model_tag
    path = Path(output).resolve() / f"{split}-seed-{seed}-{run_tag}"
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
    parser.add_argument("--run-id", help="Distinct label for a repeated run; existing output is never overwritten")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N public replay cases")
    args = parser.parse_args()
    catalog, scenarios, data_source = _load_data(args)
    if args.limit is not None:
        if args.limit <= 0 or args.reveal:
            raise ValueError("--limit must be positive and is only allowed for public, unsealed replay")
        scenarios = scenarios[: args.limit]
        scenarios_text = "".join(canonical(row) + "\n" for row in scenarios)
        data_source["scenarios_sha256"] = hashlib.sha256(scenarios_text.encode()).hexdigest()
        data_source["limit"] = args.limit
    model_actor = TransformersActor(args.model, sampled=not args.greedy, revision=args.revision)
    model_provenance = _model_provenance(args.model, args.revision)
    output = _output_path(
        args.output,
        args.split,
        args.seed,
        args.model,
        args.run_id,
        model_provenance["weights_sha256"],
    )
    model_result = evaluate_batch(model_actor, catalog, scenarios, args.seed)
    model_result["data_source"] = data_source
    model_result.update(_trace(args.model, args.base_model, model_provenance, args.seed, args.split, data_source))
    if args.split == "decision":
        model_result["counterfactual"] = evaluate_counterfactual_pairs(
            model_actor, counterfactual_pairs(catalog, scenarios), args.seed
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(canonical(model_result) + "\n")
    if args.compare_base:
        base_actor = TransformersActor(args.base_model, sampled=not args.greedy, revision=args.base_revision)
        base_provenance = _model_provenance(args.base_model, args.base_revision)
        base_result = evaluate_batch(base_actor, catalog, scenarios, args.seed)
        base_result["data_source"] = data_source
        base_result.update(
            _trace(args.base_model, args.base_model, base_provenance, args.seed, args.split, data_source)
        )
        if args.split == "decision":
            base_result["counterfactual"] = evaluate_counterfactual_pairs(
                base_actor, counterfactual_pairs(catalog, scenarios), args.seed
            )
        (output / "base.json").write_text(canonical(base_result) + "\n")
        (output / "comparison.tsv").write_text(comparison_table(base_result, model_result))
        comparison = final_comparison(base_result, model_result)
        comparison.update(_trace(args.model, args.base_model, model_provenance, args.seed, args.split, data_source))
        comparison["base_hub_revision"] = base_provenance["hub_revision"]
        comparison["base_weights_sha256"] = base_provenance["weights_sha256"]
        (output / "comparison.json").write_text(canonical(comparison) + "\n")
    sys.stdout.write(json.dumps(model_result["metrics"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
