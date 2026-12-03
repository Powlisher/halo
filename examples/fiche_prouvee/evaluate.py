"""Command-line entry point for native Fiche Prouvée evaluation."""

import argparse
import json
from pathlib import Path

from .fiche_prouvee.data import canonical, generate_split
from .fiche_prouvee.evaluation import comparison_table, evaluate_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("validation", "decision", "final"), default="final")
    parser.add_argument("--output", required=True)
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    from .fiche_prouvee.actor import TransformersActor

    catalog, scenarios = generate_split(args.split, args.seed)
    model_result = evaluate_batch(
        TransformersActor(args.model, sampled=not args.greedy), catalog, scenarios, args.seed,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.json").write_text(canonical(model_result) + "\n")
    base_result = evaluate_batch(
        TransformersActor(args.base_model, sampled=not args.greedy), catalog, scenarios, args.seed,
    )
    (output / "base.json").write_text(canonical(base_result) + "\n")
    (output / "comparison.tsv").write_text(comparison_table(base_result, model_result))
    print(json.dumps(model_result["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
