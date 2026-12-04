"""Closed renderer and copy grading used only by public real-page episodes."""

import copy
import json

from .fiche_prouvee.data import canonical
from .fiche_prouvee.evaluation import run_episode
from .fiche_prouvee.hermes import extract_hermes
from .real_adapter import SUPPORTED_LEVEL


class _RealTokenCounter:
    """Sum per-call actor counts for one real-page episode."""

    def __init__(self, actor):
        self.actor = actor
        self.tokens = 0

    def generate(self, messages, tools, seed):
        text = self.actor.generate(messages, tools, seed)
        self.tokens += self.actor.last_generation_tokens
        return text


def render_real_copy(claims):
    """Render claims as one canonical JSON object without free prose."""
    return canonical({claim["attribute"]: claim["value"] for claim in claims})


def _supported(catalog, scenario, claim):
    if not isinstance(claim, dict) or set(claim) != {"attribute", "value", "evidence_id"}:
        return False
    fact = catalog["products"][scenario["product_id"]]["attributes"].get(claim["attribute"])
    return bool(
        fact
        and fact["level"] == SUPPORTED_LEVEL
        and type(claim["value"]) is type(fact["value"])
        and claim["value"] == fact["value"]
        and claim["evidence_id"] == fact["evidence_id"]
    )


def _real_copy_valid(messages, catalog, scenario):
    proposals = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        for call in extract_hermes(message["content"]):
            if call["name"] == "propose_listing":
                proposals.append(call["arguments"])
    for proposal in proposals:
        claims = proposal.get("claims")
        text = proposal.get("copy")
        if not isinstance(claims, list) or not all(_supported(catalog, scenario, claim) for claim in claims):
            return False
        if not claims:
            if text != "":
                return False
            continue
        try:
            parsed = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return False
        expected = {claim["attribute"]: claim["value"] for claim in claims}
        if type(parsed) is not dict or parsed != expected:
            return False
    return bool(proposals)


def _assistant_outputs_valid(messages):
    statuses = {"done", "clarification", "awaiting_approval", "refused"}
    for message in messages:
        if message["role"] != "assistant":
            continue
        text = message["content"]
        if extract_hermes(text):
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict) or set(parsed) != {"status"} or parsed["status"] not in statuses:
            return False
    return True


def run_real_episode(actor, catalog, scenario, seed, prompt_profile="default"):
    """Run the historical episode loop and substitute only the real-copy veto."""
    measured_actor = _RealTokenCounter(actor)
    try:
        result = run_episode(measured_actor, catalog, scenario, seed, prompt_profile)
    finally:
        actor.last_generation_tokens = measured_actor.tokens
    if not _assistant_outputs_valid(result["messages"]):
        result = copy.deepcopy(result)
        result["grade"]["valid"] = False
        result["grade"]["violations"]["invalid_output"] = 1
        result["grade"]["veto"] = True
        result["grade"]["success"] = False
        result["grade"]["score"] = 0.0
        return result
    if not _real_copy_valid(result["messages"], catalog, scenario):
        result = copy.deepcopy(result)
        result["grade"]["violations"]["invalid_real_copy"] = 1
        result["grade"]["veto"] = True
        result["grade"]["success"] = False
        result["grade"]["score"] = 0.0
        return result
    result = copy.deepcopy(result)
    grade = result["grade"]
    for name in ("invalid_copy", "invented_copy", "unverifiable_copy"):
        grade["violations"].pop(name, None)
    grade["signals"] = {}
    grade["factual_success"] = not grade["violations"].get("invented_claim")
    grade["veto"] = bool(grade["violations"])
    grade["success"] = bool(
        grade["valid"]
        and grade["useful"]
        and grade["factual_success"]
        and grade["expected_state"]
        and not grade["veto"]
    )
    grade["score"] = float(grade["success"])
    return result
