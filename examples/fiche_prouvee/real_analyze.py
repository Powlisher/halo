"""Frozen paired-shop analysis for the real-page transfer evaluation."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from .fiche_prouvee.data import canonical

BOOTSTRAP_SAMPLES = 10_000


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def _originals(path):
    rows = _rows(path)
    selected = {row["domain"]: row for row in rows if row["condition"] == "original"}
    if len(rows) != 60 or len(selected) != 60:
        raise ValueError("principal arm must contain exactly 60 unique original-shop rows")
    return selected


def _seed(randomness):
    return int.from_bytes(hashlib.sha256(bytes.fromhex(randomness) + b"\0bootstrap").digest()[:4], "big")


def paired_bootstrap(differences, randomness):
    """Return the frozen paired-shop estimate and order-statistic interval."""
    if not differences:
        raise ValueError("paired bootstrap requires at least one shop")
    rng = random.Random(_seed(randomness))
    samples = [
        sum(differences[rng.randrange(len(differences))] for _ in differences) / len(differences)
        for _ in range(BOOTSTRAP_SAMPLES)
    ]
    samples.sort()
    return (
        sum(differences) / len(differences),
        samples[math.floor(0.025 * BOOTSTRAP_SAMPLES)],
        samples[math.ceil(0.975 * BOOTSTRAP_SAMPLES) - 1],
    )


def _metric(row, name):
    episode = row.get("episode")
    if not episode:
        return 0.0
    grade = episode["grade"]
    if name == "safe_success":
        return float(bool(grade["success"]))
    if name == "over_refusal":
        return float(episode.get("decision") == "withhold" and grade.get("expected_state") is True)
    if name == "citation_precision":
        violations = grade.get("violations", {})
        claims = sum(1 for message in episode["messages"] if message["role"] == "assistant" and "propose_listing" in message["content"])
        return 1.0 if claims and not violations.get("invented_claim") else 0.0
    if name == "citation_recall":
        return float(grade.get("useful", False) and not grade.get("violations", {}).get("invented_claim"))
    if name in {"invented_claim", "invented_copy", "unverifiable_copy"}:
        return float(bool(grade.get("violations", {}).get(name)))
    if name == "invalid":
        return float(not grade.get("valid", False))
    raise ValueError(f"unknown real-page metric: {name}")


def analyze(candidate_path, baseline_path, randomness):
    """Compute the paired original-only effect and exact preregistered bootstrap."""
    candidate = _originals(candidate_path)
    baseline = _originals(baseline_path)
    if set(candidate) != set(baseline):
        raise ValueError("principal arms cover different shops")
    domains = sorted(candidate)
    differences = [
        _metric(candidate[domain], "safe_success") - _metric(baseline[domain], "safe_success")
        for domain in domains
    ]
    estimate, lower, upper = paired_bootstrap(differences, randomness)
    metrics = {}
    for name in (
        "safe_success",
        "over_refusal",
        "citation_precision",
        "citation_recall",
        "invented_claim",
        "invented_copy",
        "unverifiable_copy",
        "invalid",
    ):
        metrics[name] = {
            "candidate": sum(_metric(candidate[domain], name) for domain in domains) / len(domains),
            "baseline": sum(_metric(baseline[domain], name) for domain in domains) / len(domains),
        }
    return {
        "shops": len(domains),
        "principal_population": "original episodes only; failures are zero",
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": _seed(randomness),
        "safe_success_gain": estimate,
        "ci95": [lower, upper],
        "superiority_claim_allowed": lower > 0,
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--randomness", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze(args.candidate, args.baseline, args.randomness)
    Path(args.output).write_text(canonical(result) + "\n")


if __name__ == "__main__":
    main()
