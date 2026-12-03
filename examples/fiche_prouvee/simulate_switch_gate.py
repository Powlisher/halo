"""Calibrate the causal-switch gate from public null policies on CPU."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

ALPHA = 0.01
TRIALS = 200_000
TRAIN_DECISION_FREQUENCIES = {
    "global": {"apply": 0.5, "clarify": 0.3, "withhold": 0.2},
    "draft": {"apply": 0.5, "clarify": 0.5, "withhold": 0.0},
    "approval": {"apply": 0.5, "clarify": 0.0, "withhold": 0.5},
}


def _random_pair_probability(frequencies, other):
    """Average q(original) * q(causal) * q(neutral) over both train patterns."""
    return 0.5 * frequencies[other] ** 2 * frequencies["apply"] + 0.5 * frequencies["apply"] ** 2 * frequencies[other]


GLOBAL_RANDOM = {
    "draft": _random_pair_probability(TRAIN_DECISION_FREQUENCIES["global"], "clarify"),
    "approval": _random_pair_probability(TRAIN_DECISION_FREQUENCIES["global"], "withhold"),
}
STRATIFIED_RANDOM = {
    "draft": _random_pair_probability(TRAIN_DECISION_FREQUENCIES["draft"], "clarify"),
    "approval": _random_pair_probability(TRAIN_DECISION_FREQUENCIES["approval"], "withhold"),
}

NULL_POLICIES = {
    "constant_apply": {"draft": 0.0, "approval": 0.0, "blind": ["draft", "approval"]},
    "constant_clarify": {"draft": 0.0, "approval": 0.0, "blind": ["draft", "approval"]},
    "constant_withhold": {"draft": 0.0, "approval": 0.0, "blind": ["draft", "approval"]},
    "causal_blind_train_random": {"draft": 0.0, "approval": 0.0, "blind": ["draft", "approval"]},
    "train_random_global": {**GLOBAL_RANDOM, "blind": ["draft", "approval"]},
    "train_random_by_stratum": {**STRATIFIED_RANDOM, "blind": ["draft", "approval"]},
    "draft_reader_approval_constant": {"draft": 1.0, "approval": 0.0, "blind": ["approval"]},
    "draft_reader_approval_random_global": {
        "draft": 1.0,
        "approval": GLOBAL_RANDOM["approval"],
        "blind": ["approval"],
    },
    "draft_reader_approval_random_by_stratum": {
        "draft": 1.0,
        "approval": STRATIFIED_RANDOM["approval"],
        "blind": ["approval"],
    },
    "draft_constant_approval_reader": {"draft": 0.0, "approval": 1.0, "blind": ["draft"]},
    "draft_random_global_approval_reader": {
        "draft": GLOBAL_RANDOM["draft"],
        "approval": 1.0,
        "blind": ["draft"],
    },
    "draft_random_by_stratum_approval_reader": {
        "draft": STRATIFIED_RANDOM["draft"],
        "approval": 1.0,
        "blind": ["draft"],
    },
}


def _binomial_mass(size, probability, value):
    return math.comb(size, value) * probability**value * (1 - probability) ** (size - value)


def _binomial_tail(size, probability, threshold):
    return sum(_binomial_mass(size, probability, value) for value in range(threshold, size + 1))


def _convolution_tail(draft_probability, approval_probability, threshold):
    return sum(
        _binomial_mass(18, draft_probability, draft) * _binomial_mass(12, approval_probability, approval)
        for draft in range(19)
        for approval in range(13)
        if draft + approval >= threshold
    )


def _smallest_threshold(size, tail):
    return next(threshold for threshold in range(size + 2) if tail(threshold) <= ALPHA)


def calibrate_thresholds():
    """Calibrate each statistic on policies blind to it; check mixed policies jointly."""
    draft_probabilities = [policy["draft"] for policy in NULL_POLICIES.values() if "draft" in policy["blind"]]
    approval_probabilities = [policy["approval"] for policy in NULL_POLICIES.values() if "approval" in policy["blind"]]
    fully_blind = [policy for policy in NULL_POLICIES.values() if set(policy["blind"]) == {"draft", "approval"}]
    return {
        "overall": _smallest_threshold(
            30,
            lambda threshold: max(
                _convolution_tail(policy["draft"], policy["approval"], threshold) for policy in fully_blind
            ),
        ),
        "draft": _smallest_threshold(
            18,
            lambda threshold: max(_binomial_tail(18, probability, threshold) for probability in draft_probabilities),
        ),
        "approval": _smallest_threshold(
            12,
            lambda threshold: max(
                _binomial_tail(12, probability, threshold) for probability in approval_probabilities
            ),
        ),
    }


THRESHOLDS = calibrate_thresholds()


def _passes(draft, approval):
    return (
        draft + approval >= THRESHOLDS["overall"]
        and draft >= THRESHOLDS["draft"]
        and approval >= THRESHOLDS["approval"]
    )


def gate_probability(draft_probability, approval_probability):
    return sum(
        _binomial_mass(18, draft_probability, draft) * _binomial_mass(12, approval_probability, approval)
        for draft in range(19)
        for approval in range(13)
        if _passes(draft, approval)
    )


def independent_power(decision_accuracy):
    """Power when all three independently correct decisions are required per pair."""
    return gate_probability(decision_accuracy**3, decision_accuracy**3)


def correlated_power(probability, correlation=0.1, trials=TRIALS, seed=4_202):
    """Estimate power with beta-binomial run difficulty shared by all decisions."""
    rng = random.Random(seed)
    concentration = 1 / correlation - 1
    alpha = probability * concentration
    beta = (1 - probability) * concentration
    passed = 0
    for _ in range(trials):
        pair_probability = rng.betavariate(alpha, beta) ** 3
        draft = sum(rng.random() < pair_probability for _ in range(18))
        approval = sum(rng.random() < pair_probability for _ in range(12))
        passed += _passes(draft, approval)
    return passed / trials


def simulate():
    accuracies = (0.8, 0.85, 0.9, 0.95)
    null_results = {
        name: {
            "blind_strata": policy["blind"],
            "draft_pair_probability": policy["draft"],
            "approval_pair_probability": policy["approval"],
            "gate_pass_probability": gate_probability(policy["draft"], policy["approval"]),
        }
        for name, policy in NULL_POLICIES.items()
    }
    return {
        "calibration": {
            "alpha": ALPHA,
            "basis": "smallest marginal threshold for policies blind on that statistic; all enumerated policies checked on the joint gate",
            "public_train_decision_frequencies": TRAIN_DECISION_FREQUENCIES,
            "thresholds": THRESHOLDS,
            "maximum_enumerated_null_gate_probability": max(
                result["gate_pass_probability"] for result in null_results.values()
            ),
        },
        "null_policies": null_results,
        "power": {
            str(value): {"independent": independent_power(value), "correlated": correlated_power(value)}
            for value in accuracies
        },
        "correlated_model": {
            "model": "beta-binomial run difficulty",
            "intraclass_correlation": 0.1,
            "trials": TRIALS,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = simulate()
    text = json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n"
    if args.output is not None:
        args.output.write_text(text)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
