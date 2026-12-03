"""Run the frozen 500-row MMLU regression comparison."""

import argparse
import importlib
import json
from pathlib import Path

from .general_regression import compare_predictions, file_sha256, load_and_score, write_result

INDICES = Path(__file__).with_name("mmlu_indices.json")


def load_rows(indices_path=INDICES, dataset_loader=None):
    """Load the pinned MMLU test split and select the committed rows in order."""
    if dataset_loader is None:
        dataset_loader = importlib.import_module("datasets").load_dataset
    specification = json.loads(Path(indices_path).read_text())
    dataset = dataset_loader(
        specification["dataset"],
        data_files={specification["split"]: specification["data_file"]},
        split=specification["split"],
        revision=specification["revision"],
    )
    if len(dataset) != specification["population"]:
        raise ValueError("pinned MMLU population differs from the committed index specification")
    indices = specification["indices"]
    if len(indices) != 500 or len(set(indices)) != 500 or indices != sorted(indices):
        raise ValueError("MMLU index specification must contain 500 unique sorted indices")
    return [dataset[index] for index in indices], specification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows, specification = load_rows()
    model_predictions = load_and_score(args.model, args.model_revision, rows)
    base_predictions = load_and_score(args.base_model, args.base_revision, rows)
    result = compare_predictions(rows, model_predictions, base_predictions)
    result.update(
        {
            "model": args.model,
            "model_revision": args.model_revision,
            "base_model": args.base_model,
            "base_revision": args.base_revision,
            "dataset": specification,
            "indices_sha256": file_sha256(INDICES),
        }
    )
    write_result(args.output, result)


if __name__ == "__main__":
    main()
