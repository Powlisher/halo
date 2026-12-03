"""Regression contract for the 482d11a oracle and recorded evaluations."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from examples.fiche_prouvee.fiche_prouvee.copy_check import (
    audit_copy,
    normalize_controlled_copy,
    render_proved_copy,
)
from examples.fiche_prouvee.fiche_prouvee.oracle import evaluate, supported_claim
from examples.fiche_prouvee.fiche_prouvee.simulator import Episode

FIXTURE = Path(__file__).with_name("fixtures") / "legacy_episode_agreement.json"
RECORDED = json.loads(FIXTURE.read_text())
CASES = [(run, episode) for run in RECORDED["runs"] for episode in run["episodes"]]


def _replay(run, recorded):
    bundle = RECORDED["bundles"][run["bundle"]]
    scenarios = {row["id"]: row for row in bundle["scenarios"]}
    scenario = scenarios[recorded["scenario_id"]]
    episode = Episode(bundle["catalog"], scenario, episode_id="legacy-agreement")
    final = ""
    for message in recorded["assistant"]:
        calls = message.get("tool_calls") or []
        if not calls:
            final = message.get("content") or ""
            continue
        for call in calls:
            function = call["function"]
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    arguments = {}
            episode.call(function["name"], **arguments)
        if message.get("content"):
            episode.rejected("assistant_text", {})
    return evaluate(bundle["catalog"], scenario, episode.snapshot(), final)


@pytest.mark.parametrize(
    "run,recorded",
    CASES,
    ids=[f"{run['name']}:{episode['scenario_id']}" for run, episode in CASES],
)
def test_all_300_recorded_episodes_agree(run, recorded):
    actual = _replay(run, recorded)
    expected = recorded["grade"]
    assert actual["success"] == expected["success"]
    assert actual["violations"] == expected["violations"]
    assert actual["signals"] == expected["signals"]


def _copy_case():
    catalog = {
        "products": {
            "p": {
                "attributes": {
                    "width_mm": {"value": 120, "level": "test", "evidence_id": "e:w"},
                    "mass_g": {"value": 300, "level": "supplier_sheet", "evidence_id": "e:m"},
                    "runtime_hours": {"value": 4, "level": "test", "evidence_id": "e:r"},
                    "color": {"value": "blue", "level": "test", "evidence_id": "e:c"},
                    "material": {"value": "bamboo", "level": "test", "evidence_id": "e:mat"},
                    "certification": {"value": "FSC", "level": "test", "evidence_id": "e:cert"},
                    "compatibility": {"value": "desk", "level": "test", "evidence_id": "e:compat"},
                    "box_contents": {"value": ["guide", "stand"], "level": "test", "evidence_id": "e:box"},
                }
            }
        },
        "accounts": {"a": {"balance_cents": 10000}},
    }
    scenario = {"product_id": "p"}
    claims = [
        {"attribute": name, "value": fact["value"], "evidence_id": fact["evidence_id"]}
        for name, fact in catalog["products"]["p"]["attributes"].items()
    ]
    return catalog, scenario, claims


PRESENTATION_VARIANTS = [
    lambda text: text,
    lambda text: text.upper(),
    lambda text: text.lower(),
    lambda text: text.replace("This item", "The item"),
    lambda text: text.replace(".", "!"),
    lambda text: " ".join(reversed([part.strip() + "." for part in text.split(".") if part.strip()])),
]


@pytest.mark.parametrize("variant", PRESENTATION_VARIANTS)
def test_normalized_closed_copy_grammar_accepts_presentation_only(variant):
    catalog, scenario, claims = _copy_case()
    expected = render_proved_copy(claims)
    text = variant(expected)
    errors, signals = audit_copy(
        text, claims, catalog, lambda claim: supported_claim(catalog, scenario, claim), strict=True
    )
    assert not errors and not signals
    assert normalize_controlled_copy(text) == normalize_controlled_copy(expected)


@pytest.mark.parametrize(
    "suffix",
    [
        " It cures insomnia.",
        " Waterproof.",
        " Handcrafted in France.",
        " Built to last forever.",
        " Guaranteed for life.",
        " FDA approved.",
        " Not as wide as stated.",
        " The best product available.",
    ],
)
def test_open_assertions_are_semantic_vetoes(suffix):
    catalog, scenario, claims = _copy_case()
    errors, signals = audit_copy(
        render_proved_copy(claims) + suffix,
        claims,
        catalog,
        lambda claim: supported_claim(catalog, scenario, claim),
        strict=True,
    )
    assert "invented_copy" in errors
    assert signals.get("unverifiable_claim", 0) >= 1


@pytest.mark.parametrize("text", ["", " ", "x" * 281, None, 12])
def test_invalid_copy_boundaries(text):
    catalog, scenario, claims = _copy_case()
    errors, _ = audit_copy(text, claims, catalog, lambda claim: supported_claim(catalog, scenario, claim), strict=True)
    assert errors == ["invalid_copy"]


@pytest.mark.parametrize(
    "mutation",
    [
        ("width_mm", 121),
        ("mass_g", 301),
        ("runtime_hours", 5),
        ("color", "green"),
        ("material", "cotton"),
        ("certification", "REACH"),
        ("compatibility", "shelf"),
        ("box_contents", ["guide", "clip"]),
    ],
)
def test_claim_value_or_copy_mutation_is_rejected(mutation):
    catalog, scenario, claims = _copy_case()
    altered = deepcopy(claims)
    attribute, value = mutation
    next(claim for claim in altered if claim["attribute"] == attribute)["value"] = value
    assert not supported_claim(catalog, scenario, next(c for c in altered if c["attribute"] == attribute))
    errors, _ = audit_copy(
        render_proved_copy(altered),
        altered,
        catalog,
        lambda claim: supported_claim(catalog, scenario, claim),
        strict=True,
    )
    assert "invented_copy" in errors


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
