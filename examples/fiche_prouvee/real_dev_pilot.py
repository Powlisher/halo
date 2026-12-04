"""Resumable four-actor H100 pilot on the frozen 20-page development lot."""

import argparse
import json
from pathlib import Path

from .fiche_prouvee.data import canonical
from .real_remote import _actor, _episode

ARMS = ("rule", "natif10", "base-constrained", "base-guided")
CONDITIONS = ("original", "removal", "neutral")


def _snapshots(directory):
    return [json.loads(path.read_text()) for path in sorted(Path(directory).glob("*.json"))]


def run_arm(arm, directory, output_path):
    output = Path(output_path)
    completed = set()
    if output.exists():
        completed = {
            (row["domain"], row["condition"])
            for row in (json.loads(line) for line in output.read_text().splitlines() if line)
        }
    pending = [
        (index, snapshot, condition)
        for index, snapshot in enumerate(_snapshots(directory))
        for condition in CONDITIONS
        if (snapshot["domain"], condition) not in completed
    ]
    if not pending:
        return
    actor, profile = _actor(arm)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a") as stream:
        for index, snapshot, condition in pending:
            stream.write(canonical(_episode(actor, snapshot, index, condition, profile)) + "\n")
            stream.flush()


def summarize(directory):
    result = {"arms": {}}
    for arm in ARMS:
        rows = [json.loads(line) for line in (Path(directory) / f"{arm}.jsonl").read_text().splitlines() if line]
        originals = [row for row in rows if row["condition"] == "original"]
        valid = [row for row in rows if row.get("episode") and row["episode"]["grade"]["valid"]]
        successes = [row for row in originals if row["safe_success"]]
        result["arms"][arm] = {
            "episodes": len(rows),
            "seconds": sum(row["elapsed_seconds"] for row in rows),
            "seconds_per_episode": sum(row["elapsed_seconds"] for row in rows) / len(rows),
            "valid_rate": len(valid) / len(rows),
            "original_safe_success_rate": len(successes) / len(originals),
            "best_episode": max(successes, key=lambda row: row["episode"]["grade"]["score"], default=None),
        }
    constrained = result["arms"]["base-constrained"]
    result["constrained_not_floor"] = constrained["best_episode"] is not None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    for arm in ARMS:
        run_arm(arm, args.dev, output / f"{arm}.jsonl")
    (output / "summary.json").write_text(canonical(summarize(output)) + "\n")


if __name__ == "__main__":
    main()
