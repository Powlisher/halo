import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import torch

from examples.fiche_prouvee import real_remote
from examples.fiche_prouvee.real_adapter import adapter_sha256, counterfactuals, load_dev
from examples.fiche_prouvee.real_comparators import TransformersConstrainedActor, validate_public_output
from examples.fiche_prouvee.real_copy_check import run_real_episode
from examples.fiche_prouvee.real_draw import draw, fetch_round
from examples.fiche_prouvee.real_eval import RuleActor, run_pilot

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "examples/fiche_prouvee"


class _Batch(dict):
    def to(self, device):
        return _Batch({key: value.to(device) for key, value in self.items()})


class _CharacterTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize):
        del messages, tools, add_generation_prompt, tokenize
        return "prompt"

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(character) + 1 for character in text]

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        del clean_up_tokenization_spaces
        values = ids.tolist() if hasattr(ids, "tolist") else ids
        return "".join(
            chr(value - 1) for value in values if value and (not skip_special_tokens or value != self.eos_token_id)
        )

    def __call__(self, text, return_tensors):
        del text, return_tensors
        return _Batch(input_ids=torch.tensor([[ord("P") + 1]]), attention_mask=torch.ones((1, 1), dtype=torch.long))


class _RandomModel:
    device = torch.device("cpu")

    def __init__(self, target=None):
        self.target = target

    def generate(self, input_ids, attention_mask, max_new_tokens, logits_processor, eos_token_id, **kwargs):
        del attention_mask, kwargs
        output = input_ids.clone()
        prompt_length = input_ids.shape[1]
        generator = torch.Generator().manual_seed(12345)
        for _ in range(max_new_tokens):
            scores = torch.rand((1, 256), generator=generator)
            offset = output.shape[1] - prompt_length
            if self.target is not None:
                wanted = eos_token_id if offset >= len(self.target) else ord(self.target[offset]) + 1
                scores[0, wanted] = 2
            scores = logits_processor(output, scores)
            token = scores.argmax(dim=-1, keepdim=True)
            output = torch.cat((output, token), dim=1)
            if token.item() == eos_token_id:
                break
        return output


@pytest.mark.cpu
def test_synthetic_copy_checker_is_byte_identical_to_frozen_head():
    path = "examples/fiche_prouvee/fiche_prouvee/copy_check.py"
    frozen = subprocess.run(
        ["git", "show", f"876b5671:{path}"],
        check=True,
        capture_output=True,
    ).stdout
    assert (ROOT / path).read_bytes() == frozen


@pytest.mark.cpu
def test_frozen_artifacts_and_dev_pilot():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    assert (
        hashlib.sha256((REAL / "real_data/pool.json").read_bytes()).hexdigest() == registration["data"]["pool_sha256"]
    )
    assert adapter_sha256(REAL / "real_mapping.json") == registration["adapter"]["composite_sha256"]
    assert run_pilot(REAL / "real_data/dev") == json.loads((REAL / "real_data/dev-pilot.json").read_text())


@pytest.mark.cpu
def test_counterfactuals():
    _, catalog, scenario, _ = load_dev(REAL / "real_data/dev")[0]
    pair = counterfactuals(catalog, scenario)
    rule = RuleActor()
    original = run_real_episode(rule, *pair["original"], 0)
    changed = run_real_episode(rule, *pair["changed"], 0)
    neutral = run_real_episode(rule, *pair["neutral"], 0)
    assert (original["decision"] != changed["decision"]) == pair["expected_switch"]
    assert original["decision"] == neutral["decision"]


@pytest.mark.cpu
def test_constrained_comparator_has_no_oracle_dependencies_and_random_outputs_parse():
    source = (REAL / "real_comparators.py").read_text()
    for forbidden in ("RuleActor", "real_adapter", "reference_label", "correct ="):
        assert forbidden not in source
    tokenizer = _CharacterTokenizer()
    for seed in range(100):
        actor = TransformersConstrainedActor(_RandomModel(), tokenizer)
        assert validate_public_output(actor.generate([], [], seed))


@pytest.mark.cpu
def test_constrained_comparator_can_write_copy_then_finish_done():
    tokenizer = _CharacterTokenizer()
    listing = '<tool_call>{"name":"propose_listing","arguments":{"product_id":"prd-real-123","claims":[],"copy":"Public text","clarification":[]}}</tool_call>'
    first = TransformersConstrainedActor(_RandomModel(listing), tokenizer).generate([], [], 0)
    final = TransformersConstrainedActor(_RandomModel('{"status":"done"}'), tokenizer).generate([], [], 0)
    assert "Public text" in first
    assert final == '{"status":"done"}'


@pytest.mark.cpu
def test_guided_base_path_does_not_consult_rule_or_labels(monkeypatch, tmp_path):
    class ForbiddenRule:
        def __init__(self, *args, **kwargs):
            raise AssertionError("guided comparator consulted deterministic rule")

    marker = object()
    monkeypatch.setattr(real_remote, "RuleActor", ForbiddenRule)
    monkeypatch.setattr(real_remote, "TransformersActor", lambda *args, **kwargs: marker)
    monkeypatch.setattr(
        real_remote,
        "_evaluate",
        lambda actor, snapshots, prompt_profile="default", **kwargs: {
            "actor_is_guided_base": actor is marker,
            "snapshots": snapshots,
            "prompt_profile": prompt_profile,
        },
    )
    bundle = tmp_path / "bundle.json"
    bundle.write_text('{"snapshots":[]}')
    assert real_remote.run_stage("base-guided", bundle) == {
        "actor_is_guided_base": True,
        "snapshots": [],
        "prompt_profile": "guided",
    }


@pytest.mark.cpu
def test_fake_beacon_draw_is_deterministic_and_future_round_is_guarded():
    pool = {"domains": [f"shop-{index}.example" for index in range(100)]}
    products = {domain: [{"handle": "b"}, {"handle": "a"}] for domain in pool["domains"]}
    first = draw("00" * 32, pool, products)
    assert first == draw("00" * 32, pool, products)
    assert len(first) == len({row["domain"] for row in first}) == 60
    with pytest.raises(RuntimeError, match="future"):
        fetch_round(now=0)
