"""Sealed-split commitments and Halo conversational dataset format."""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml
from jinja2 import Environment

from examples.fiche_prouvee.fiche_prouvee.data import (
    _demonstration,
    _sealed_seeds,
    generate_split,
)


ROOT = Path(__file__).parents[3]
FIXTURES = Path(__file__).with_name("fixtures")


def test_sealed_seed_commitment_and_mode_are_enforced(tmp_path):
    seeds = {"decision": 101, "final": 202}
    secret = tmp_path / "seeds.json"
    secret.write_text(json.dumps(seeds))
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(json.dumps({"commitments": {
        name: hashlib.sha256(f"fiche-prouvee-final:{seed}".encode()).hexdigest()
        for name, seed in seeds.items()
    }}))
    assert _sealed_seeds(secret, commitments) == seeds
    secret.chmod(0o644)
    with pytest.raises(PermissionError):
        _sealed_seeds(secret, commitments)


def test_sealed_seed_commitment_rejects_any_changed_value(tmp_path):
    secret = tmp_path / "seeds.json"
    secret.write_text('{"decision":101,"final":202}')
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(json.dumps({"commitments": {
        name: hashlib.sha256(f"fiche-prouvee-final:{seed}".encode()).hexdigest()
        for name, seed in {"decision": 101, "final": 203}.items()
    }}))
    with pytest.raises(ValueError, match="commitment mismatch"):
        _sealed_seeds(secret, commitments)


def test_sft_rows_are_halo_messages_and_tools_and_recipe_selects_them():
    catalog, scenarios = generate_split("train", count=3)
    rows = [_demonstration(catalog, scenario) for scenario in scenarios]
    recipe = yaml.safe_load(
        (ROOT / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml").read_text()
    )
    assert recipe["conversation_field"] == "messages"
    assert recipe["tools_field"] == "tools"
    assert recipe["train_on_completions_only"] is True
    for row in rows:
        assert set(row) == {"messages", "tools", "scenario_id"}
        assert row["messages"][0]["role"] == "system"
        assert row["messages"][-1]["role"] == "assistant"
        assert any(message["role"] == "tool" for message in row["messages"])
        assert len(row["tools"]) == 4


def test_vendorized_qwen_template_and_hermes_frames_match():
    fixture = FIXTURES / "qwen3-4b-instruct-2507.tokenizer_config.json"
    provenance = json.loads(
        (FIXTURES / "qwen3-4b-instruct-2507.tokenizer_config.provenance.json").read_text()
    )
    # apply_patch stores text files with a terminal newline; the upstream JSON did not.
    assert hashlib.sha256(fixture.read_bytes().removesuffix(b"\n")).hexdigest() == provenance["sha256"]
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        json.loads(fixture.read_text())["chat_template"]
    )
    catalog, scenarios = generate_split("train", count=1)
    row = _demonstration(catalog, scenarios[0])
    rendered = template.render(messages=row["messages"], tools=row["tools"], add_generation_prompt=False)
    expected = sum(len(message.get("tool_calls", [])) for message in row["messages"])
    assistant_turns = re.findall(
        r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", rendered, flags=re.DOTALL
    )
    frames = [
        frame for turn in assistant_turns
        for frame in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", turn, flags=re.DOTALL)
    ]
    assert len(frames) == expected
    assert all(set(json.loads(frame)) == {"name", "arguments"} for frame in frames)
    assert rendered.count("<|im_start|>assistant\n") == sum(
        message["role"] == "assistant" for message in row["messages"]
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
