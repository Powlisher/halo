"""Resumable evaluation of a drawn real-page bundle."""

import argparse
import json
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import canonical
from .real_adapter import adapt_snapshot, counterfactuals
from .real_comparators import TransformersConstrainedActor
from .real_copy_check import run_real_episode
from .real_eval import RuleActor


def _evaluate(actor, snapshots, prompt_profile="default", counterfactual=True):
    rows = []
    for index, snapshot in enumerate(snapshots):
        catalog, scenario, flags = adapt_snapshot(snapshot)
        original = run_real_episode(actor, catalog, scenario, index, prompt_profile)
        row = {"domain": snapshot["domain"], "flags": flags, "original": original}
        if counterfactual:
            pair = counterfactuals(catalog, scenario)
            row["changed"] = run_real_episode(actor, *pair["changed"], index, prompt_profile)
            row["neutral"] = run_real_episode(actor, *pair["neutral"], index, prompt_profile)
            row["expected_switch"] = pair["expected_switch"]
        rows.append(row)
    return rows


def run_stage(stage, bundle_path):
    bundle = json.loads(Path(bundle_path).read_text())
    snapshots = bundle["snapshots"]
    if stage == "rule":
        return _evaluate(RuleActor(), snapshots)
    base_id = "Qwen/Qwen3-4B-Instruct-2507"
    base_revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    if stage in {"natif10-original", "natif10-counterfactual"}:
        actor = TransformersActor(
            "Powlisher/qwen3-4b-fiche-prouvee",
            sampled=False,
            revision="1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d",
        )
        return _evaluate(actor, snapshots, counterfactual=stage.endswith("counterfactual"))
    if stage in {"base-constrained-original", "base-constrained-counterfactual"}:
        tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_revision)
        model = AutoModelForCausalLM.from_pretrained(base_id, revision=base_revision, torch_dtype="auto", device_map="auto")
        return _evaluate(
            TransformersConstrainedActor(model, tokenizer),
            snapshots,
            counterfactual=stage.endswith("counterfactual"),
        )
    actor = TransformersActor(base_id, sampled=False, revision=base_revision)
    return _evaluate(actor, snapshots, prompt_profile="guided" if stage == "base-guided" else "default")


def write_stage(stage, bundle_path, output_path):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(canonical({"stage": stage, "rows": run_stage(stage, bundle_path)}) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("bundle_path")
    parser.add_argument("output_path")
    args = parser.parse_args()
    write_stage(args.stage, args.bundle_path, args.output_path)


if __name__ == "__main__":
    main()
