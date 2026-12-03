"""Aggregate separately evaluated model and base JSON files on CPU."""

import argparse
import json
from pathlib import Path

from .fiche_prouvee.data import canonical
from .fiche_prouvee.decision import final_comparison
from .fiche_prouvee.evaluation import comparison_table


def aggregate(model_path, base_path, output_dir):
    model = json.loads(Path(model_path).read_text())
    base = json.loads(Path(base_path).read_text())
    for name, result in (("model", model), ("base", base)):
        if result.get("partial") is not False:
            raise ValueError(f"{name} result is partial")
        if not isinstance(result.get("episode_results"), list):
            raise ValueError(f"{name} result has no episode_results list")
        result["episodes"] = result["episode_results"]
    identity = ("seed", "split", "batch_fingerprint")
    if any(model.get(key) != base.get(key) for key in identity):
        raise ValueError("model and base results do not describe the same seed, split, and evaluation batch")
    comparison = final_comparison(base, model)
    comparison.update(
        {
            "model": model["model"],
            "base_model": base["model"],
            "hub_revision": model["hub_revision"],
            "weights_sha256": model["weights_sha256"],
            "base_hub_revision": base["hub_revision"],
            "base_weights_sha256": base["weights_sha256"],
            "seed": model["seed"],
            "split": model["split"],
            "batch_fingerprint": model["batch_fingerprint"],
        }
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.tsv").write_text(comparison_table(base, model))
    (output / "comparison.json").write_text(canonical(comparison) + "\n")
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-json", required=True)
    parser.add_argument("--base-json", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    aggregate(args.model_json, args.base_json, args.output)


if __name__ == "__main__":
    main()
