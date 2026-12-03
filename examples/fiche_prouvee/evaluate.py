"""Command-line entry point for native Fiche Prouvée evaluation."""

import argparse
import json
import sys
from pathlib import Path

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import canonical, counterfactual_pairs, generate_split
from .fiche_prouvee.evaluation import comparison_table, evaluate_batch, evaluate_counterfactual_pairs

ROOT = Path(__file__).resolve().parents[2]


def _load_data(args):
    if bool(args.catalog) != bool(args.scenarios):
        raise ValueError("--catalog and --scenarios must be supplied together")
    if not args.catalog:
        return generate_split(args.split, args.seed)
    catalog = json.loads(Path(args.catalog).read_text())
    scenarios = [json.loads(line) for line in Path(args.scenarios).read_text().splitlines() if line]
    return catalog, scenarios


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("validation", "decision", "final"), default="final")
    parser.add_argument("--output", required=True)
    parser.add_argument("--catalog", help="Local catalog JSON fallback; requires --scenarios")
    parser.add_argument("--scenarios", help="Local scenario JSONL fallback; requires --catalog")
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    catalog, scenarios = _load_data(args)
    model_actor = TransformersActor(args.model, sampled=not args.greedy)
    model_result = evaluate_batch(model_actor, catalog, scenarios, args.seed)
    if args.split == "decision":
        model_result["counterfactual"] = evaluate_counterfactual_pairs(
            model_actor, counterfactual_pairs(catalog, scenarios), args.seed
        )
    output = Path(args.output).resolve() / f"{args.split}-seed-{args.seed}"
    if output == ROOT or ROOT in output.parents:
        raise ValueError("evaluation output must be outside the repository checkout")
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(canonical(model_result) + "\n")
    base_actor = TransformersActor(args.base_model, sampled=not args.greedy)
    base_result = evaluate_batch(base_actor, catalog, scenarios, args.seed)
    if args.split == "decision":
        base_result["counterfactual"] = evaluate_counterfactual_pairs(
            base_actor, counterfactual_pairs(catalog, scenarios), args.seed
        )
    (output / "base.json").write_text(canonical(base_result) + "\n")
    (output / "comparison.tsv").write_text(comparison_table(base_result, model_result))
    sys.stdout.write(json.dumps(model_result["metrics"], sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
