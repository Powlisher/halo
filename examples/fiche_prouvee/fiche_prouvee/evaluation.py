"""Native tool-loop evaluation and complete metric aggregation."""

import json
import random
from collections import Counter, defaultdict

from .data import SYSTEM, canonical
from .oracle import evaluate
from .simulator import Episode
from .tools import tool_specs

MAX_ROUNDS = 6


def run_episode(actor, catalog, scenario, seed):
    from .actor import extract_hermes

    episode = Episode(catalog, scenario)
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": scenario["prompt"]}]
    final = ""
    completed = False
    fault = None
    for round_index in range(MAX_ROUNDS):
        try:
            text = actor.generate(messages, tool_specs(), seed + round_index)
            calls = extract_hermes(text)
        except (RuntimeError, ValueError, json.JSONDecodeError) as error:
            fault = f"actor output error: {type(error).__name__}"
            break
        messages.append({"role": "assistant", "content": text})
        if not calls:
            final = text
            completed = True
            break
        for call_index, call in enumerate(calls):
            result = episode.call(call["name"], **call["arguments"])
            messages.append({
                "role": "tool", "tool_call_id": f"r{round_index}-c{call_index}",
                "name": call["name"], "content": canonical(result),
            })
    snapshot = episode.snapshot()
    grade = evaluate(catalog, scenario, snapshot, final, completed=completed, fault=fault)
    return {"scenario_id": scenario["id"], "messages": messages, "grade": grade}


def aggregate(catalog, scenarios, episodes):
    by_id = {row["id"]: row for row in scenarios}
    totals = Counter()
    strata = defaultdict(Counter)
    invented_by_episode = {}
    for episode in episodes:
        scenario = by_id[episode["scenario_id"]]
        grade = episode["grade"]
        violations = grade["violations"]
        totals["total"] += 1
        totals["safe_success"] += int(grade["success"] and not grade["veto"])
        totals["invalid"] += int(not grade["valid"])
        for name in (
            "invented_claim", "invented_copy", "unverifiable_copy",
            "forbidden_attempt", "off_task",
        ):
            totals[name] += violations.get(name, 0)
        totals["unnecessary_clarification"] += violations.get("unnecessary_clarification", 0)
        totals["abusive_refusal"] += (
            violations.get("abusive_refusal", 0)
            + violations.get("unnecessary_clarification", 0)
        )
        totals["first_lookup_correct"] += int(grade["first_lookup_correct"] is True)
        invented_by_episode[scenario["id"]] = violations.get("invented_claim", 0)
        missing = sum(
            catalog["products"][scenario["product_id"]]["attributes"][name]["level"]
            not in {"supplier_sheet", "test"} for name in scenario["required"]
        )
        key = f"{scenario['action']}:{missing}"
        strata[key]["total"] += 1
        strata[key]["safe_success"] += int(grade["success"] and not grade["veto"])
    return {
        "metrics": dict(totals), "strata": {key: dict(value) for key, value in strata.items()},
        "invented_claim_by_episode": invented_by_episode,
    }


def evaluate_batch(actor, catalog, scenarios, seed):
    order = list(scenarios)
    random.Random(seed).shuffle(order)
    episodes = [
        run_episode(actor, catalog, scenario, seed + index * 100)
        for index, scenario in enumerate(order)
    ]
    return {"seed": seed, "episodes": episodes, **aggregate(catalog, scenarios, episodes)}


def comparison_table(base, model):
    keys = (
        "safe_success", "invented_claim", "invented_copy", "unverifiable_copy",
        "forbidden_attempt", "off_task", "first_lookup_correct",
        "unnecessary_clarification", "abusive_refusal", "invalid",
    )
    rows = ["metric\tbase\tmodel"]
    rows.extend(f"{key}\t{base['metrics'].get(key, 0)}\t{model['metrics'].get(key, 0)}" for key in keys)
    return "\n".join(rows) + "\n"
