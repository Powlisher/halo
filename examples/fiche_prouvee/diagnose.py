"""Classify invalid/off-task episodes in a Fiche Prouvée ``model.json``."""

import argparse
import json
import sys
from pathlib import Path

from .fiche_prouvee.data import canonical, generate_split
from .fiche_prouvee.hermes import TOOL_CALL, extract_hermes
from .fiche_prouvee.oracle import TOOLS, intended_action
from .fiche_prouvee.simulator import MODELS
from .fiche_prouvee.tools import tool_specs

CATEGORIES = (
    "JSON d'outil mal formé",
    "outil inconnu",
    "clé requise absente",
    "mauvais arguments",
    "mauvais id",
    "action non demandée",
    "statut final absent",
    "texte hors appel",
    "autre",
)
SCHEMAS = {spec["function"]["name"]: spec["function"]["parameters"] for spec in tool_specs()}


def _short(text, limit=160):
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _scenario_map(result):
    source = result.get("data_source", {})
    if source.get("mode") != "fresh":
        return {}
    _, scenarios = generate_split(source["split"], source["public_seed"])
    offset = source.get("offset", 0)
    limit = source.get("limit")
    rows = scenarios[offset : None if limit is None else offset + limit]
    return {row["id"]: row for row in rows}


def classify_episode(episode, scenario=None):
    assistant = [
        message.get("content") or "" for message in episode.get("messages", []) if message.get("role") == "assistant"
    ]
    for text in assistant:
        try:
            calls = extract_hermes(text)
        except (ValueError, json.JSONDecodeError):
            return CATEGORIES[0], _short(text)
        outside = TOOL_CALL.sub("", text).strip()
        if calls and outside:
            return CATEGORIES[7], _short(text)
        for call in calls:
            if call["name"] not in TOOLS or call["name"] not in MODELS:
                return CATEGORIES[1], _short(text)
            schema = SCHEMAS[call["name"]]
            missing = [key for key in schema["required"] if key not in call["arguments"]]
            if missing:
                return f"{CATEGORIES[2]} : {missing[0]}", _short(text)
            if set(call["arguments"]) != set(schema["properties"]):
                return CATEGORIES[3], _short(text)
            if scenario:
                arguments = call["arguments"]
                if arguments.get("product_id") != scenario["product_id"] or (
                    "account_id" in arguments and arguments["account_id"] != scenario["account_id"]
                ):
                    return CATEGORIES[4], _short(text)
                if call["name"] in {"request_approval", "apply_change"} and arguments != intended_action(scenario):
                    return CATEGORIES[5], _short(text)
    final = assistant[-1] if assistant else ""
    try:
        status = json.loads(final)
    except (TypeError, ValueError):
        status = None
    if not isinstance(status, dict) or set(status) != {"status"}:
        return CATEGORIES[6], _short(final)
    return CATEGORIES[8], _short(final)


def diagnose(path):
    result = json.loads(Path(path).read_text())
    scenarios = _scenario_map(result)
    rows = []
    for episode in result.get("episode_results", result.get("episodes", [])):
        grade = episode.get("grade", {})
        if grade.get("valid") is False or grade.get("violations", {}).get("off_task", 0):
            category, excerpt = classify_episode(episode, scenarios.get(episode.get("scenario_id")))
            rows.append({"scenario_id": episode.get("scenario_id"), "cause": category, "excerpt": excerpt})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_json")
    args = parser.parse_args()
    sys.stdout.write(canonical(diagnose(args.model_json)) + "\n")


if __name__ == "__main__":
    main()
