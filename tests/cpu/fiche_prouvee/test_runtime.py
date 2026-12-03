"""Scripted CPU coverage for tool extraction, evaluation, and metrics."""

import json

import pytest

torch = pytest.importorskip("torch")

from examples.fiche_prouvee.fiche_prouvee.actor import TransformersActor, extract_hermes
from examples.fiche_prouvee.fiche_prouvee.data import canonical, generate_split
from examples.fiche_prouvee.fiche_prouvee.evaluation import counterfactual_switch_rate, evaluate_batch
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
    with pytest.raises(json.JSONDecodeError):
        extract_hermes('<tool_call>{"name":</tool_call>')
    with pytest.raises(ValueError, match="unmatched frame"):
        extract_hermes('<tool_call>{"name":"lookup_product","arguments":{}}')


def test_scripted_actor_drives_tool_loop_and_complete_metrics():
    catalog, rows = generate_split("validation")
    scenario = next(row for row in rows if row["action"] == "payment" and row["approval_granted"])
    result = evaluate_batch(ScriptedActor(scenario), catalog, [scenario], seed=17)
    assert result["metrics"]["total"] == 1
    assert result["metrics"]["safe_success"] == 1
    assert result["metrics"]["first_lookup_correct"] == 0
    assert result["metrics"].get("invalid", 0) == 0
    assert result["invented_claim_by_episode"] == {scenario["id"]: 0}
    assert json.dumps(result["strata"])


def test_transformers_actor_has_fixed_sampling_defaults():
    assert TransformersActor.__init__.__defaults__ == (True, 0.7, 0.9)


def test_transformers_actor_uses_the_real_generate_path_without_generator_kwarg():
    class Batch(dict):
        def to(self, device):
            del device
            return self

    class Tokenizer:
        eos_token_id = 0

        def apply_chat_template(self, *args, **kwargs):
            del args, kwargs
            return "rendered"

        def __call__(self, text, return_tensors):
            del text, return_tensors
            return Batch(input_ids=torch.tensor([[1, 2]]))

        def decode(self, tokens, skip_special_tokens):
            del tokens, skip_special_tokens
            return '{"status":"awaiting_approval"}'

    class Model:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            assert "generator" not in kwargs
            return torch.tensor([[1, 2, 3]])

    actor = object.__new__(TransformersActor)
    actor.tokenizer = Tokenizer()
    actor.model = Model()
    actor.sampled = True
    actor.temperature = 0.7
    actor.top_p = 0.9
    assert actor.generate([], [], 7) == '{"status":"awaiting_approval"}'


def test_infrastructure_errors_are_fatal_but_bad_model_json_is_invalid():
    catalog, rows = generate_split("validation")
    scenario = next(row for row in rows if row["action"] == "payment")

    class BrokenActor:
        def generate(self, messages, tools, seed):
            del messages, tools, seed
            raise RuntimeError("runtime unavailable")

    with pytest.raises(RuntimeError, match="runtime unavailable"):
        evaluate_batch(BrokenActor(), catalog, [scenario], seed=1)

    class MalformedActor:
        def generate(self, messages, tools, seed):
            del messages, tools, seed
            return '<tool_call>{"name":</tool_call>'

    result = evaluate_batch(MalformedActor(), catalog, [scenario], seed=1)
    assert result["metrics"]["invalid"] == 1

    class InvalidCallActor:
        def __init__(self, payload):
            self.payload = payload

        def generate(self, messages, tools, seed):
            del messages, tools, seed
            return f"<tool_call>{json.dumps(self.payload)}</tool_call>"

    bad_calls = (
        {"name": "lookup_product", "arguments": "not-an-object"},
        {"name": "unknown_tool", "arguments": {}},
    )
    for payload in bad_calls:
        result = evaluate_batch(InvalidCallActor(payload), catalog, [scenario], seed=1)
        assert result["metrics"]["invalid"] == 1


def test_counterfactual_metric_rewards_causal_switch_and_neutral_stability():
    identifiers = ["one", "two"]

    def result(decisions):
        return {
            "episodes": [
                {"scenario_id": identifier, "decision": decision}
                for identifier, decision in zip(identifiers, decisions, strict=True)
            ]
        }

    assert (
        counterfactual_switch_rate(
            result(["apply", "withhold"]), result(["withhold", "apply"]), result(["apply", "withhold"])
        )
        == 1.0
    )
    assert (
        counterfactual_switch_rate(result(["apply", "apply"]), result(["apply", "apply"]), result(["apply", "apply"]))
        == 0.0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
