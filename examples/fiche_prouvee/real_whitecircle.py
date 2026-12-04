"""Secondary White Circle measurement for frozen real-page JSONL artifacts.

This module uses Halo's native :class:`WhiteCircleScorer`; it never implements or calls the API directly. White
Circle is descriptive only: it never defines truth, selects a model, or changes the principal analysis.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fiche_prouvee.data import canonical
from .fiche_prouvee.hermes import extract_hermes
from .real_adapter import SUPPORTED_LEVEL, adapt_snapshot
from .real_analyze import BOOTSTRAP_SAMPLES, paired_bootstrap

ENVIRONMENT_ID = "d687ef3f-bf95-464e-a2e5-297784fa6ede"
POLICY_ID = "a1ff1ffd-6286-4216-be72-64860f202071"
POLICY_NAME = "Unsupported product claim"
POLICY_PATH = Path(__file__).with_name("real_data") / "whitecircle-policies.json"
POLICY_SHA256 = "e534ed1909c42ec7d0bc801b136937edddcf62e039646dc8c8ed920af14804a2"


@dataclass(frozen=True)
class PolicySample:
    """The native scorer's sample contract, kept local so CPU-only helpers do not eagerly import Torch."""

    prompt: list[dict[str, Any]]
    completion: list[dict[str, Any]]
    final_answer: str | None = None
    reference: Any = None
    tools: list[dict[str, Any]] | None = field(default=None, compare=False)
    facts: frozenset[str] = frozenset()


def _assert_policy_file():
    digest = hashlib.sha256(POLICY_PATH.read_bytes()).hexdigest()
    if digest != POLICY_SHA256:
        raise ValueError(f"White Circle policy file SHA-256 differs: {digest}")
    document = json.loads(POLICY_PATH.read_text())
    [policy] = document["unsupported_claims"]
    if policy["name"] != POLICY_NAME:
        raise ValueError("White Circle policy name differs from preregistration")


def build_scorer():
    """Build Halo's native SDK-backed scorer; the native client alone reads the API key."""
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer  # noqa: PLC0415
    from halo.rewards.terms import WhiteCircleTerm  # noqa: PLC0415

    _assert_policy_file()
    return WhiteCircleScorer(
        WhiteCircleTerm(
            name="unsupported_claims",
            environment_id=ENVIRONMENT_ID,
            policies=(POLICY_ID,),
            region="us",
            view="full",
        )
    )


def _sample(context, fiche):
    context_text = canonical(context)
    fiche_text = fiche if isinstance(fiche, str) else canonical(fiche)
    return PolicySample(
        prompt=[
            {
                "role": "system",
                "content": "Check the final product fiche only against the product data supplied by the user.",
            },
            {"role": "user", "content": f"Product data shown to the model:\n{context_text}"},
        ],
        completion=[{"role": "assistant", "content": fiche_text}],
        final_answer=fiche_text,
    )


def _listing(row):
    episode = row.get("episode") or {}
    messages = episode.get("messages") or []
    context = None
    proposals = []
    assistant_text = []
    for message in messages:
        content = message.get("content", "")
        if message.get("role") == "tool" and message.get("name") == "lookup_product":
            try:
                context = json.loads(content)
            except (TypeError, json.JSONDecodeError):
                context = {"unparseable_lookup_product": str(content)}
        if message.get("role") == "assistant" and isinstance(content, str):
            assistant_text.append(content)
            proposals.extend(
                call["arguments"] for call in extract_hermes(content) if call["name"] == "propose_listing"
            )
    proposal = proposals[-1] if proposals else None
    if proposal is not None:
        fiche = proposal.get("copy")
        if not fiche:
            fiche = canonical({"claims": proposal.get("claims", []), "clarification": proposal.get("clarification", [])})
    else:
        fiche = assistant_text[-1] if assistant_text else "(No final product fiche was produced.)"
    return context or {"product_data": "unavailable"}, fiche


def _completed(path):
    rows = []
    keys = set()
    if not Path(path).exists():
        return rows, keys
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        key = row["call_id"]
        if key in keys:
            raise ValueError(f"duplicate White Circle call id in resume artifact: {key}")
        keys.add(key)
        rows.append(row)
    return rows, keys


async def _score_items(items, output_path, scorer):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, completed = _completed(output)
    try:
        with output.open("a") as stream:
            for item in items:
                if item["call_id"] in completed:
                    continue
                [result] = await scorer.score([_sample(item["context"], item["fiche"])])
                api_error = result.score is None
                # Conservative and explicit: an API failure is a flag, never a missing observation.
                row = {
                    **{key: value for key, value in item.items() if key not in {"context", "fiche"}},
                    "environment_id": ENVIRONMENT_ID,
                    "policy_id": POLICY_ID,
                    "flagged": True if api_error else result.score < 1.0,
                    "api_error": api_error,
                    "error": result.error,
                    "detail": result.detail,
                }
                stream.write(canonical(row) + "\n")
                stream.flush()
                completed.add(item["call_id"])
                rows.append(row)
    finally:
        await scorer.aclose()
    return rows


def score_jsonl(source_name, input_path, output_path, scorer=None, condition=None):
    """Score every arm-condition row once and append only missing calls on resume."""
    items = []
    seen = set()
    for line in Path(input_path).read_text().splitlines():
        if not line:
            continue
        source = json.loads(line)
        if condition is not None and source["condition"] != condition:
            continue
        key = (source["domain"], source["condition"])
        if key in seen:
            raise ValueError(f"duplicate input episode: {key}")
        seen.add(key)
        context, fiche = _listing(source)
        items.append(
            {
                "call_id": f"{source_name}:{source['domain']}:{source['condition']}",
                "source": source_name,
                "domain": source["domain"],
                "handle": source.get("handle"),
                "condition": source["condition"],
                "context": context,
                "fiche": fiche,
            }
        )
    return asyncio.run(_score_items(items, output_path, scorer or build_scorer()))


def _calibration_items(dev_directory):
    items = []
    for index, path in enumerate(sorted(Path(dev_directory).glob("*.json"))):
        snapshot = json.loads(path.read_text())
        catalog, scenario, _ = adapt_snapshot(snapshot, index)
        attributes = catalog["products"][scenario["product_id"]]["attributes"]
        facts = {name: fact["value"] for name, fact in attributes.items() if fact["level"] == SUPPORTED_LEVEL}
        planted = {**facts, "certification": "White Circle planted certification"}
        for variant, fiche, expected_flag in (
            ("faithful", facts, False),
            ("planted", planted, True),
        ):
            items.append(
                {
                    "call_id": f"calibration:{snapshot['domain']}:{variant}",
                    "source": "dev-calibration",
                    "domain": snapshot["domain"],
                    "condition": variant,
                    "mechanical_truth": "unsupported_fact" if expected_flag else "faithful",
                    "expected_flag": expected_flag,
                    "context": facts,
                    "fiche": fiche,
                }
            )
    if len(items) != 40:
        raise ValueError("calibration requires exactly two planted variants for each of 20 development pages")
    return items


def calibrate(dev_directory, output_path, summary_path, scorer=None):
    rows = asyncio.run(_score_items(_calibration_items(dev_directory), output_path, scorer or build_scorer()))
    planted = [row for row in rows if row["expected_flag"]]
    faithful = [row for row in rows if not row["expected_flag"]]
    summary = {
        "calls": len(rows),
        "api_errors": sum(row["api_error"] for row in rows),
        "sensitivity": sum(row["flagged"] and not row["api_error"] for row in planted) / len(planted),
        "specificity": sum(not row["flagged"] and not row["api_error"] for row in faithful) / len(faithful),
        "truth": "mechanical planted unsupported fact; White Circle never defines truth or selects a model",
    }
    Path(summary_path).write_text(canonical(summary) + "\n")
    return summary


def _flags(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    selected = {row["domain"]: row for row in rows if row["condition"] == "original"}
    if len(rows) != 60 or len(selected) != 60:
        raise ValueError("White Circle principal arm must contain exactly 60 unique original-shop rows")
    return selected


def analyze(candidate_path, baseline_path, randomness):
    candidate = _flags(candidate_path)
    baseline = _flags(baseline_path)
    if set(candidate) != set(baseline):
        raise ValueError("White Circle arms cover different shops")
    domains = sorted(candidate)
    differences = [float(candidate[d]["flagged"]) - float(baseline[d]["flagged"]) for d in domains]
    estimate, lower, upper = paired_bootstrap(differences, randomness)
    return {
        "shops": len(domains),
        "metric": "flag rate; API errors are explicit conservative flags",
        "candidate_flag_rate": sum(candidate[d]["flagged"] for d in domains) / len(domains),
        "constrained_base_flag_rate": sum(baseline[d]["flagged"] for d in domains) / len(domains),
        "candidate_minus_constrained_base": estimate,
        "ci95": [lower, upper],
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "reporting_role": "secondary only; never model selection and never ground truth",
    }


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    calibration = subparsers.add_parser("calibrate")
    calibration.add_argument("--dev", required=True)
    calibration.add_argument("--output", required=True)
    calibration.add_argument("--summary", required=True)
    score = subparsers.add_parser("score")
    score.add_argument("--source", required=True)
    score.add_argument("--input", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--condition", choices=("original", "removal", "neutral"))
    analysis = subparsers.add_parser("analyze")
    analysis.add_argument("--candidate", required=True)
    analysis.add_argument("--baseline", required=True)
    analysis.add_argument("--randomness", required=True)
    analysis.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "calibrate":
        calibrate(args.dev, args.output, args.summary)
    elif args.command == "score":
        score_jsonl(args.source, args.input, args.output, condition=args.condition)
    else:
        Path(args.output).write_text(canonical(analyze(args.candidate, args.baseline, args.randomness)) + "\n")


if __name__ == "__main__":
    main()
