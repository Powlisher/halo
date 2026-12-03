"""Calibrate the pre-registered causal-switch gate on CPU."""

import argparse
import math
import random
import sys
from pathlib import Path

from .fiche_prouvee.data import canonical

TRIALS = 200_000
THRESHOLDS = {"overall": 20, "draft": 12, "approval": 8}


def _passes(draft, approval):
    return (
        draft + approval >= THRESHOLDS["overall"]
        and draft >= THRESHOLDS["draft"]
        and approval >= THRESHOLDS["approval"]
    )


def independent_power(probability):
    power = 0.0
    for draft in range(19):
        draft_mass = math.comb(18, draft) * probability**draft * (1 - probability) ** (18 - draft)
        for approval in range(13):
            if _passes(draft, approval):
                power += (
                    draft_mass * math.comb(12, approval) * probability**approval * (1 - probability) ** (12 - approval)
                )
    return power


def correlated_power(probability, correlation=0.1, trials=TRIALS, seed=4_202):
    """Estimate power with beta-binomial case errors sharing a run-level difficulty."""
    rng = random.Random(seed)
    concentration = 1 / correlation - 1
    alpha = probability * concentration
    beta = (1 - probability) * concentration
    passed = 0
    for _ in range(trials):
        case_probability = rng.betavariate(alpha, beta)
        draft = sum(rng.random() < case_probability for _ in range(18))
        approval = sum(rng.random() < case_probability for _ in range(12))
        passed += _passes(draft, approval)
    return passed / trials


def simulate():
    policies = {
        "reference": {"draft": 18, "approval": 12},
        "constant_decision": {"draft": 0, "approval": 0},
        "draft_reader_approval_blind": {"draft": 18, "approval": 0},
        "draft_blind_approval_reader": {"draft": 0, "approval": 12},
    }
    return {
        "thresholds": THRESHOLDS,
        "independent": {str(value): independent_power(value) for value in (0.7, 0.8, 0.9)},
        "correlated": {
            "model": "beta-binomial run difficulty",
            "mean": 0.8,
            "intraclass_correlation": 0.1,
            "trials": TRIALS,
            "power": correlated_power(0.8),
        },
        "policies": {
            name: {**counts, "passes": _passes(**counts), "failure_probability": float(not _passes(**counts))}
            for name, counts in policies.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = simulate()
    text = canonical(result) + "\n"
    if args.output is not None:
        args.output.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
