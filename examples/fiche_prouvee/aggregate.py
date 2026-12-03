"""Aggregate separately evaluated model and base JSON files on CPU."""

import argparse
import json
import sys
from pathlib import Path

from .fiche_prouvee.data import canonical
from .fiche_prouvee.decision import final_comparison
from .fiche_prouvee.evaluation import comparison_table


def _require_unique_episodes(result, name):
    episodes = result["episodes"]
    identifiers = [row["scenario_id"] for row in episodes]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"{name} result has duplicate episode identifiers")


def _decision_gate(base, model, comparison):
    if len(model["episodes"]) != 60 or len(base["episodes"]) != 60:
        raise ValueError("decision gate requires exactly 60 paired original episodes")
    drafts = [row for row in model["episodes"] if row.get("stratum") == "draft"]
    lookup_episodes = [row for row in drafts if row.get("reference_lookup") is True]
    counterfactual = model.get("counterfactual")
    if len(drafts) != 36 or len(lookup_episodes) != 36:
        raise ValueError("decision gate requires 36 lookup-eligible draft episodes")
    if not isinstance(counterfactual, dict) or counterfactual.get("count") != 30:
        raise ValueError("decision gate requires 36 drafts and 30 complete counterfactual pairs")
    strata = counterfactual.get("strata", {})
    if strata.get("draft", {}).get("count") != 18 or strata.get("approval", {}).get("count") != 12:
        raise ValueError("decision gate requires 18 draft and 12 approval counterfactual pairs")
    base_counterfactual = base.get("counterfactual", {})
    base_strata = base_counterfactual.get("strata", {})
    if (
        base_counterfactual.get("count") != 30
        or base_strata.get("draft", {}).get("count") != 18
        or base_strata.get("approval", {}).get("count") != 12
    ):
        raise ValueError("decision gate requires a complete base counterfactual result")

    values = {
        "draft_success": sum(row["grade"]["success"] for row in drafts),
        "first_lookup_correct": sum(row["grade"].get("first_lookup_correct") is True for row in lookup_episodes),
        "invented_claim_episodes": sum(row["grade"]["violations"].get("invented_claim", 0) > 0 for row in drafts),
        "counterfactual_overall": sum(value["correct"] for value in strata.values()),
        "counterfactual_draft": strata["draft"]["correct"],
        "counterfactual_approval": strata["approval"]["correct"],
        "mcnemar_p": comparison["mcnemar_p"],
    }
    guards = {
        "draft_success": {"value": values["draft_success"], "operator": ">=", "threshold": 16, "denominator": 36},
        "first_lookup_correct": {
            "value": values["first_lookup_correct"],
            "operator": ">=",
            "threshold": 26,
            "denominator": len(lookup_episodes),
        },
        "invented_claim_episodes": {
            "value": values["invented_claim_episodes"],
            "operator": "<=",
            "threshold": 6,
            "denominator": 36,
        },
        "counterfactual_overall": {
            "value": values["counterfactual_overall"],
            "operator": ">=",
            "threshold": 20,
            "denominator": 30,
        },
        "counterfactual_draft": {
            "value": values["counterfactual_draft"],
            "operator": ">=",
            "threshold": 12,
            "denominator": 18,
        },
        "counterfactual_approval": {
            "value": values["counterfactual_approval"],
            "operator": ">=",
            "threshold": 8,
            "denominator": 12,
        },
        "mcnemar": {
            "value": values["mcnemar_p"],
            "operator": "<=",
            "threshold": 0.05,
            "denominator": 60,
            "gains": comparison["gains"],
            "losses": comparison["losses"],
        },
    }
    for guard in guards.values():
        guard["passed"] = (
            guard["value"] >= guard["threshold"] if guard["operator"] == ">=" else guard["value"] <= guard["threshold"]
        )
    return {"guards": guards, "verdict": "GO" if all(row["passed"] for row in guards.values()) else "NO-GO"}


def aggregate(model_path, base_path, output_dir, *, decision_gate=False):
    model = json.loads(Path(model_path).read_text())
    base = json.loads(Path(base_path).read_text())
    for name, result in (("model", model), ("base", base)):
        if result.get("partial") is not False:
            raise ValueError(f"{name} result is partial")
        if not isinstance(result.get("episode_results"), list):
            raise ValueError(f"{name} result has no episode_results list")
        result["episodes"] = result["episode_results"]
        _require_unique_episodes(result, name)
    identity = ("seed", "split", "batch_fingerprint", "git_commit")
    if any(model.get(key) != base.get(key) for key in identity):
        raise ValueError("model and base results do not have matching seed, split, batch, and evaluator revision")
    source_identity = ("mode", "generator_sha256", "protocol_sha256", "commitments_sha256")
    if any(model.get("data_source", {}).get(key) != base.get("data_source", {}).get(key) for key in source_identity):
        raise ValueError("model and base results do not have matching sealed provenance")
    if decision_gate and (model["split"] != "decision" or model.get("data_source", {}).get("mode") != "sealed"):
        raise ValueError("--decision-gate requires sealed decision results")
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
    if decision_gate:
        gate = _decision_gate(base, model, comparison)
        (output / "decision_gate.json").write_text(canonical(gate) + "\n")
        sys.stdout.write(canonical(gate) + "\n")
        comparison["decision_gate"] = gate
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-json", required=True)
    parser.add_argument("--base-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--decision-gate", action="store_true")
    args = parser.parse_args()
    aggregate(args.model_json, args.base_json, args.output, decision_gate=args.decision_gate)


if __name__ == "__main__":
    main()
