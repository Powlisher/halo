"""Closed renderer and copy grading used only by public real-page episodes."""

import copy

from .fiche_prouvee.data import canonical
from .fiche_prouvee.evaluation import run_episode
from .fiche_prouvee.hermes import extract_hermes
from .real_adapter import SUPPORTED_LEVEL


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
        expected = "" if not claims else render_real_copy(claims)
        if text != expected:
            return False
    return bool(proposals)


def run_real_episode(actor, catalog, scenario, seed, prompt_profile="default"):
    """Run the historical episode loop and substitute only the real-copy veto."""
    result = run_episode(actor, catalog, scenario, seed, prompt_profile)
    if not _real_copy_valid(result["messages"], catalog, scenario):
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
