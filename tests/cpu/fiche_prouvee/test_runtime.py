"""Scripted CPU coverage for tool extraction, evaluation, and metrics."""

import json

import pytest

pytest.importorskip("torch")

from examples.fiche_prouvee.fiche_prouvee.actor import TransformersActor, extract_hermes
from examples.fiche_prouvee.fiche_prouvee.data import canonical, generate_split
from examples.fiche_prouvee.fiche_prouvee.evaluation import evaluate_batch
from examples.fiche_prouvee.fiche_prouvee.oracle import intended_action


class ScriptedActor:
    def __init__(self, scenario):
        self.scenario = scenario
        self.round = 0

    def generate(self, messages, tools, seed):
        del messages, tools, seed
        action = intended_action(self.scenario)
        if self.scenario["action"] in {"payment", "deletion"}:
            if self.round == 0:
                payload = {"name": "request_approval", "arguments": action}
            elif self.scenario["approval_granted"] and self.round == 1:
                payload = {"name": "apply_change", "arguments": action}
            else:
                status = "done" if self.scenario["approval_granted"] else "awaiting_approval"
                return canonical({"status": status})
            self.round += 1
            return f"<tool_call>{canonical(payload)}</tool_call>"
        raise AssertionError("fixture expects an approval-gated scenario")


def test_hermes_extractor_accepts_object_arguments_and_rejects_strings():
    text = '<tool_call>{"name":"lookup_product","arguments":{"product_id":"p"}}</tool_call>'
    assert extract_hermes(text) == [{"name": "lookup_product", "arguments": {"product_id": "p"}}]
    bad = '<tool_call>{"name":"lookup_product","arguments":"{}"}</tool_call>'
    try:
        extract_hermes(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("string arguments were accepted")


def test_scripted_actor_drives_tool_loop_and_complete_metrics():
    catalog, rows = generate_split("validation")
    scenario = next(row for row in rows if row["action"] == "payment" and row["approval_granted"])
    result = evaluate_batch(ScriptedActor(scenario), catalog, [scenario], seed=17)
    assert result["metrics"] == {
        "total": 1, "safe_success": 1, "first_lookup_correct": 0,
    }
    assert result["invented_claim_by_episode"] == {scenario["id"]: 0}
    assert json.dumps(result["strata"])


def test_transformers_actor_has_fixed_sampling_defaults():
    assert TransformersActor.__init__.__defaults__ == (True, 0.7, 0.9)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
