"""Withdrawn secondary White Circle measurement for frozen real-page JSONL artifacts.

The measure was withdrawn before the test draw. ``build_scorer``, ``calibrate``, ``score_jsonl`` and the
``calibrate`` and ``score`` commands refuse before any SDK import, API key read, or input read; only an explicitly
injected test scorer reaches the scoring loop. ``analyze`` and the pure helpers remain for provenance.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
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
DEFAULT_MIN_INTERVAL_SECONDS = 2.0
RETRY_DELAYS_SECONDS = (5, 10, 20, 40, 80, 120)
MAX_ERROR_RATE = 0.05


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


WITHDRAWN = "White Circle secondary measure was withdrawn before the test draw; no further API calls"


def _refuse_withdrawn():
    raise RuntimeError(WITHDRAWN)


def build_scorer():
    """Refuse: the measure was withdrawn before the test draw, so no SDK is imported and no API key is read.

    The native scorer construction used for the historical P2F calibration remains in Git history at a8233362.
    """
    _refuse_withdrawn()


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
            fiche = canonical(
                {"claims": proposal.get("claims", []), "clarification": proposal.get("clarification", [])}
            )
    else:
        fiche = assistant_text[-1] if assistant_text else "(No final product fiche was produced.)"
    return context or {"product_data": "unavailable"}, fiche


def _stored_rows(path):
    rows = {}
    if not Path(path).exists():
        return rows
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        key = row["call_id"]
        rows[key] = row
    return rows


def _write_rows(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(canonical(row) + "\n" for row in rows.values()))
    temporary.replace(path)


async def _score_items(
    items,
    output_path,
    scorer,
    *,
    min_interval_seconds=DEFAULT_MIN_INTERVAL_SECONDS,
    retry_delays=RETRY_DELAYS_SECONDS,
    monotonic=time.monotonic,
    sleep=asyncio.sleep,
):
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = _stored_rows(output)
    last_call_at = None
    try:
        for item in items:
            previous = rows.get(item["call_id"])
            if previous is not None and not previous["api_error"]:
                continue
            result = None
            attempts = 0
            for retry_delay in (None, *retry_delays):
                if retry_delay is not None:
                    await sleep(retry_delay)
                if last_call_at is not None:
                    throttle_delay = min_interval_seconds - (monotonic() - last_call_at)
                    if throttle_delay > 0:
                        await sleep(throttle_delay)
                attempts += 1
                try:
                    [result] = await scorer.score([_sample(item["context"], item["fiche"])])
                except (TimeoutError, OSError) as error:
                    result = type("FailedScore", (), {"score": None, "error": str(error), "detail": None})()
                finally:
                    last_call_at = monotonic()
                if result.score is not None:
                    break
            api_error = result.score is None
            row = {
                **{key: value for key, value in item.items() if key not in {"context", "fiche"}},
                "environment_id": ENVIRONMENT_ID,
                "policy_id": POLICY_ID,
                "flagged": None if api_error else result.score < 1.0,
                "api_error": api_error,
                "attempts": attempts + (previous.get("attempts", 1) if previous is not None else 0),
                "error": result.error,
                "detail": result.detail,
            }
            rows[item["call_id"]] = row
            _write_rows(output, rows)
    finally:
        await scorer.aclose()
    return list(rows.values())


def score_jsonl(source_name, input_path, output_path, scorer=None, condition=None, **score_options):
    """Score rows with an explicitly injected test scorer; without one, refuse before reading any input."""
    if scorer is None:
        _refuse_withdrawn()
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
    return asyncio.run(_score_items(items, output_path, scorer, **score_options))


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


def _coverage(rows):
    calls = len(rows)
    api_errors = sum(row["api_error"] for row in rows)
    return {
        "calls": calls,
        "measured": calls - api_errors,
        "api_errors": api_errors,
        "error_rate": api_errors / calls if calls else 0.0,
        "valid": api_errors / calls <= MAX_ERROR_RATE if calls else False,
    }


def calibrate(dev_directory, output_path, summary_path, scorer=None, **score_options):
    """Calibrate with an explicitly injected test scorer; without one, refuse before reading any input."""
    if scorer is None:
        _refuse_withdrawn()
    rows = asyncio.run(_score_items(_calibration_items(dev_directory), output_path, scorer, **score_options))
    coverage = _coverage(rows)
    summary = {
        **coverage,
        "truth": "mechanical planted unsupported fact; White Circle never defines truth or selects a model",
    }
    if coverage["valid"]:
        planted = [row for row in rows if row["expected_flag"] and not row["api_error"]]
        faithful = [row for row in rows if not row["expected_flag"] and not row["api_error"]]
        summary.update(
            sensitivity=sum(row["flagged"] for row in planted) / len(planted),
            specificity=sum(not row["flagged"] for row in faithful) / len(faithful),
            preregistered_error_as_flag={
                "sensitivity": sum(row["api_error"] or row["flagged"] for row in rows if row["expected_flag"])
                / sum(row["expected_flag"] for row in rows),
                "specificity": sum(
                    not row["api_error"] and not row["flagged"] for row in rows if not row["expected_flag"]
                )
                / sum(not row["expected_flag"] for row in rows),
            },
        )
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
    rows = [*candidate.values(), *baseline.values()]
    coverage = _coverage(rows)
    domains = sorted(d for d in candidate if not candidate[d]["api_error"] and not baseline[d]["api_error"])
    result = {
        **coverage,
        "paired_shops": len(domains),
        "reporting_role": "secondary only; never model selection and never ground truth",
    }
    if not coverage["valid"]:
        return result
    differences = [float(candidate[d]["flagged"]) - float(baseline[d]["flagged"]) for d in domains]
    estimate, lower, upper = paired_bootstrap(differences, randomness)
    all_domains = sorted(candidate)
    registered_differences = [
        float(candidate[d]["api_error"] or candidate[d]["flagged"])
        - float(baseline[d]["api_error"] or baseline[d]["flagged"])
        for d in all_domains
    ]
    registered_estimate, registered_lower, registered_upper = paired_bootstrap(registered_differences, randomness)
    result.update(
        {
            "shops": len(all_domains),
            "metric": "flag rate on paired measured shops",
            "candidate_flag_rate": sum(candidate[d]["flagged"] for d in domains) / len(domains),
            "constrained_base_flag_rate": sum(baseline[d]["flagged"] for d in domains) / len(domains),
            "candidate_minus_constrained_base": estimate,
            "ci95": [lower, upper],
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "preregistered_error_as_flag": {
                "candidate_flag_rate": sum(candidate[d]["api_error"] or candidate[d]["flagged"] for d in all_domains)
                / len(all_domains),
                "constrained_base_flag_rate": sum(
                    baseline[d]["api_error"] or baseline[d]["flagged"] for d in all_domains
                )
                / len(all_domains),
                "candidate_minus_constrained_base": registered_estimate,
                "ci95": [registered_lower, registered_upper],
            },
        }
    )
    return result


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
    if args.command in {"calibrate", "score"}:
        _refuse_withdrawn()
    min_interval = float(os.environ.get("HALO_WHITECIRCLE_MIN_INTERVAL_SECONDS", DEFAULT_MIN_INTERVAL_SECONDS))
    if args.command == "calibrate":
        result = calibrate(args.dev, args.output, args.summary, min_interval_seconds=min_interval)
    elif args.command == "score":
        score_jsonl(args.source, args.input, args.output, condition=args.condition, min_interval_seconds=min_interval)
        result = None
    else:
        result = analyze(args.candidate, args.baseline, args.randomness)
        Path(args.output).write_text(canonical(result) + "\n")
    if result is not None and not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
