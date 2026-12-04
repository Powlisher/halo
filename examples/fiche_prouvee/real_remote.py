"""Episode-resumable evaluation of a validated real-page bundle."""

import argparse
import json
import time
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer

from .fiche_prouvee.actor import TransformersActor
from .fiche_prouvee.data import canonical
from .fiche_prouvee.tools import tool_specs
from .real_adapter import adapt_snapshot, counterfactuals
from .real_bundle import validate_bundle
from .real_comparators import TransformersConstrainedActor
from .real_copy_check import run_real_episode
from .real_eval import RuleActor

ROOT = Path(__file__).resolve().parents[2]
POOL_PATH = ROOT / "examples/fiche_prouvee/real_data/pool.json"


def _failure(domain, condition, error):
    return {
        "domain": domain,
        "condition": condition,
        "failure": f"{type(error).__name__}: {error}",
        "elapsed_seconds": 0.0,
        "episode": None,
        "safe_success": False,
    }


def _episode(actor, snapshot, index, condition, prompt_profile):
    started = time.monotonic()
    try:
        if snapshot.get("status") != "ok":
            raise ValueError(f"extraction status is {snapshot.get('status', 'missing')}")
        catalog, scenario, flags = adapt_snapshot(snapshot, index)
        pair = counterfactuals(catalog, scenario)
        selected = {"original": pair["original"], "removal": pair["changed"], "neutral": pair["neutral"]}[condition]
        episode = run_real_episode(actor, *selected, index, prompt_profile)
        return {
            "domain": snapshot["domain"],
            "handle": snapshot.get("handle"),
            "condition": condition,
            "flags": flags,
            "elapsed_seconds": time.monotonic() - started,
            "generation_tokens": getattr(actor, "last_generation_tokens", None),
            "episode": episode,
            "safe_success": bool(episode["grade"]["success"]),
            "expected_switch": pair["expected_switch"] if condition == "removal" else None,
        }
    except Exception as error:
        row = _failure(snapshot.get("domain", f"index-{index}"), condition, error)
        row["elapsed_seconds"] = time.monotonic() - started
        return row


def _actor(stage):
    if stage == "rule":
        return RuleActor(), "default"
    base_id = "Qwen/Qwen3-4B-Instruct-2507"
    base_revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    if stage.startswith("natif10"):
        return (
            TransformersActor(
                "Powlisher/qwen3-4b-fiche-prouvee",
                sampled=False,
                revision="1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d",
            ),
            "default",
        )
    if stage.startswith("base-constrained"):
        tokenizer = AutoTokenizer.from_pretrained(base_id, revision=base_revision)
        model = AutoModelForCausalLM.from_pretrained(
            base_id, revision=base_revision, torch_dtype="auto", device_map="auto"
        )
        return TransformersConstrainedActor(model, tokenizer, tool_specs()), "default"
    return TransformersActor(base_id, sampled=False, revision=base_revision), "guided"


def _conditions(stage):
    if stage.endswith("-original"):
        return ("original",)
    if stage.endswith("-counterfactual"):
        return ("removal", "neutral")
    return ("original", "removal", "neutral")


def load_validated_bundle(bundle_path):
    bundle = json.loads(Path(bundle_path).read_text())
    pool = json.loads(POOL_PATH.read_text())
    archive = bundle.get("catalog_archive")
    if not isinstance(archive, dict):
        raise ValueError("bundle has no archived catalogs")
    return validate_bundle(bundle, pool, archive)


def run_stage(stage, bundle_path):
    """Evaluate a complete stage in memory for CPU checks."""
    bundle = load_validated_bundle(bundle_path)
    actor, profile = _actor(stage)
    return [
        _episode(actor, snapshot, index, condition, profile)
        for index, snapshot in enumerate(bundle["snapshots"])
        for condition in _conditions(stage)
    ]


def write_stage(stage, bundle_path, output_path):
    """Append only missing episode conditions to a durable JSONL artifact."""
    bundle = load_validated_bundle(bundle_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    if output.exists():
        for line in output.read_text().splitlines():
            row = json.loads(line)
            completed.add((row["domain"], row["condition"]))
    pending = [
        (index, snapshot, condition)
        for index, snapshot in enumerate(bundle["snapshots"])
        for condition in _conditions(stage)
        if (snapshot["domain"], condition) not in completed
    ]
    if not pending:
        return
    actor, profile = _actor(stage)
    with output.open("a") as stream:
        for index, snapshot, condition in pending:
            stream.write(canonical(_episode(actor, snapshot, index, condition, profile)) + "\n")
            stream.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("bundle_path")
    parser.add_argument("output_path")
    args = parser.parse_args()
    write_stage(args.stage, args.bundle_path, args.output_path)


if __name__ == "__main__":
    main()
