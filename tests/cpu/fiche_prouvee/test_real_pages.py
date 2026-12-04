import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import torch

from examples.fiche_prouvee import real_remote
from examples.fiche_prouvee.fiche_prouvee.data import _demonstration, canonical, generate_split
from examples.fiche_prouvee.fiche_prouvee.tools import tool_specs
from examples.fiche_prouvee.real_adapter import adapter_sha256, counterfactuals, load_dev
from examples.fiche_prouvee.real_comparators import (
    TransformersConstrainedActor,
    accepts_public_output,
    public_parser,
    validate_public_output,
)
from examples.fiche_prouvee.real_copy_check import run_real_episode
from examples.fiche_prouvee.real_draw import ROUND, ROUND_TIME, draw, fetch_round
from examples.fiche_prouvee.real_eval import RuleActor, run_pilot

ROOT = Path(__file__).resolve().parents[3]
REAL = ROOT / "examples/fiche_prouvee"


class _Batch(dict):
    def to(self, device):
        return _Batch({key: value.to(device) for key, value in self.items()})


class _CharacterTokenizer:
    eos_token_id = 0
    all_special_ids = [0]

    def __len__(self):
        return 256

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
def test_secondary_candidate_is_conditional_secondary_and_uses_identical_protocol():
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    secondary = registration["secondary_candidate"]
    assert registration["models"]["candidate_revision"] in secondary["reporting_role"]
    assert secondary == {
        "checkpoint": "natif12",
        "deadline_utc": "2026-12-07T17:00:00Z",
        "eligibility": "if and only if natif12 passes every preregistered gate before the deadline: guard, fresh lot, general measurement, and new sealed final evaluation",
        "evaluation": "same test lot, adapter, prompts, decoding, and comparators as natif10",
        "reporting_role": "secondary only; natif10 at revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d remains the primary candidate and the only primary result",
        "test_lot_tuning_between_candidates": "forbidden",
    }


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
        assert validate_public_output(actor.generate([], tool_specs(), seed))


@pytest.mark.cpu
def test_constrained_comparator_can_write_copy_then_finish_done():
    tokenizer = _CharacterTokenizer()
    listing = '<tool_call>{"name":"propose_listing","arguments":{"product_id":"prd-real-123","claims":[],"copy":"Public text","clarification":[]}}</tool_call>'
    first = TransformersConstrainedActor(_RandomModel(listing), tokenizer).generate([], tool_specs(), 0)
    final = TransformersConstrainedActor(_RandomModel('{"status":"done"}'), tokenizer).generate([], tool_specs(), 0)
    assert "Public text" in first
    assert final == '{"status":"done"}'


@pytest.mark.cpu
def test_exact_grammar_accepts_every_regenerated_sft_and_dev_rule_output():
    tools = tool_specs()
    catalog, scenarios = generate_split("train")
    assert len(scenarios) == 540
    references = []
    for scenario in scenarios:
        for message in _demonstration(catalog, scenario)["messages"]:
            if message["role"] != "assistant":
                continue
            if message.get("tool_calls"):
                function = message["tool_calls"][0]["function"]
                payload = {"name": function["name"], "arguments": json.loads(function["arguments"])}
                references.append(f"<tool_call>{canonical(payload)}</tool_call>")
            else:
                references.append(message["content"])
    assert len(references) == 1674

    dev_reference_count = 0
    for _, dev_catalog, scenario, _ in load_dev(REAL / "real_data/dev"):
        episode = run_real_episode(RuleActor(), dev_catalog, scenario, 0)
        outputs = [message["content"] for message in episode["messages"] if message["role"] == "assistant"]
        dev_reference_count += len(outputs)
        references.extend(outputs)
    assert dev_reference_count > 0
    parser = public_parser(tools, "".join(set("".join(references))))
    rejected = [output for output in references if not accepts_public_output(output, tools, parser)]
    assert not rejected, rejected[:3]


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
    registration = json.loads((REAL / "real-preregistration.json").read_text())
    assert ROUND == registration["drand"]["round"] == 34_580_212
    assert ROUND_TIME == 1_692_803_367 + (ROUND - 1) * 3 == 1_796_544_000
    assert registration["drand"]["round_time_utc"] == "2026-12-06T08:00:00Z"
    assert registration["drand"]["abandoned_round"] == 34_551_412
    assert registration["drand"]["abandoned_round_published"] is False
    pool = {"domains": [f"shop-{index}.example" for index in range(100)]}
    products = {domain: [{"handle": "b"}, {"handle": "a"}] for domain in pool["domains"]}
    first = draw("00" * 32, pool, products)
    assert first == draw("00" * 32, pool, products)
    assert len(first) == len({row["domain"] for row in first}) == 60
    with pytest.raises(RuntimeError, match="future"):
        fetch_round(now=0)
