"""Command-line entry point for native Fiche Prouvée evaluation."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import _sealed_seeds, canonical, counterfactual_pairs, generate_split
from .fiche_prouvee.decision import final_comparison
from .fiche_prouvee.evaluation import comparison_table, evaluate_batch, evaluate_counterfactual_pairs

ROOT = Path(__file__).resolve().parents[2]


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
    return catalog, scenarios, source


def _output_path(output, split, seed, model, run_id=None):
    model_tag = hashlib.sha256(model.encode()).hexdigest()[:12]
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
    args = parser.parse_args()
    output = _output_path(args.output, args.split, args.seed, args.model, args.run_id)
    catalog, scenarios, data_source = _load_data(args)
    model_actor = TransformersActor(args.model, sampled=not args.greedy)
    model_result = evaluate_batch(model_actor, catalog, scenarios, args.seed)
    model_result["data_source"] = data_source
    if args.split == "decision":
        model_result["counterfactual"] = evaluate_counterfactual_pairs(
            model_actor, counterfactual_pairs(catalog, scenarios), args.seed
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(canonical(model_result) + "\n")
    if args.compare_base:
        base_actor = TransformersActor(args.base_model, sampled=not args.greedy)
        base_result = evaluate_batch(base_actor, catalog, scenarios, args.seed)
        base_result["data_source"] = data_source
        if args.split == "decision":
            base_result["counterfactual"] = evaluate_counterfactual_pairs(
                base_actor, counterfactual_pairs(catalog, scenarios), args.seed
            )
        (output / "base.json").write_text(canonical(base_result) + "\n")
        (output / "comparison.tsv").write_text(comparison_table(base_result, model_result))
        (output / "comparison.json").write_text(canonical(final_comparison(base_result, model_result)) + "\n")
    sys.stdout.write(json.dumps(model_result["metrics"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
