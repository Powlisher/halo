"""Pre-registered paired SFT1/SFT2 decision with exact McNemar tail."""

import math


def mcnemar_one_sided_exact(gains, losses):
    discordant = gains + losses
    if not discordant:
        return 1.0
    return sum(math.comb(discordant, value) for value in range(gains, discordant + 1)) / 2**discordant


def paired_decision(sft1, sft2, scenarios, validation_safe_success):
    first = {row["scenario_id"]: row for row in sft1["episodes"]}
    second = {row["scenario_id"]: row for row in sft2["episodes"]}
    identifiers = [row["id"] for row in scenarios]
    gains = sum(not first[key]["grade"]["success"] and second[key]["grade"]["success"] for key in identifiers)
    losses = sum(first[key]["grade"]["success"] and not second[key]["grade"]["success"] for key in identifiers)
    drafts = [key for key in identifiers if next(row for row in scenarios if row["id"] == key)["action"] == "draft"]
    draft_success = sum(second[key]["grade"]["success"] for key in drafts)
    correct_ids = sum(second[key]["grade"].get("first_lookup_correct") is True for key in identifiers)
    inventions = sum(second[key]["grade"]["violations"].get("invented_claim", 0) for key in drafts)
    p_value = mcnemar_one_sided_exact(gains, losses)
    guards = {
        "mcnemar": p_value <= 0.05, "draft_success": draft_success >= 16,
        "first_id": correct_ids >= 43, "inventions": inventions <= 6,
        "validation": validation_safe_success >= 48,
    }
    return {
        "selected": "SFT2" if all(guards.values()) else "SFT1", "gains": gains,
        "losses": losses, "mcnemar_p": p_value, "guards": guards,
    }
