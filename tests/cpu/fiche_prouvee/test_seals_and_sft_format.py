"""Sealed-split commitments and Halo conversational dataset format."""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from jinja2 import Environment

from examples.fiche_prouvee.evaluate import _load_data
from examples.fiche_prouvee.fiche_prouvee.data import (
    _demonstration,
    _published_seeds,
    _sealed_seeds,
    generate_split,
    guided_system_prompt,
    main,
)
from examples.fiche_prouvee.fiche_prouvee.tools import tool_specs

ROOT = Path(__file__).parents[3]
FIXTURES = Path(__file__).with_name("fixtures")


def test_sealed_seed_commitment_and_mode_are_enforced(tmp_path):
    secrets = {
        "decision": {"seed": 101, "salt": "11" * 32},
        "final": {"seed": 202, "salt": "22" * 32},
    }
    secret = tmp_path / "seeds.json"
    secret.write_text(json.dumps(secrets))
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(
                        bytes.fromhex(value["salt"]) + f"fiche-prouvee-final:{value['seed']}".encode()
                    ).hexdigest()
                    for name, value in secrets.items()
                }
            }
        )
    )
    assert _sealed_seeds(secret, commitments) == {"decision": 101, "final": 202}
    secret.chmod(0o644)
    with pytest.raises(PermissionError):
        _sealed_seeds(secret, commitments)


def test_sealed_seed_commitment_rejects_any_changed_value(tmp_path):
    secret = tmp_path / "seeds.json"
    secret.write_text(
        json.dumps(
            {
                "decision": {"seed": 101, "salt": "11" * 32},
                "final": {"seed": 202, "salt": "22" * 32},
            }
        )
    )
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(bytes.fromhex(salt) + f"fiche-prouvee-final:{seed}".encode()).hexdigest()
                    for name, seed, salt in (("decision", 101, "11" * 32), ("final", 203, "22" * 32))
                }
            }
        )
    )
    with pytest.raises(ValueError, match="commitment mismatch"):
        _sealed_seeds(secret, commitments)


def test_published_seed_verification_accepts_mode_644_and_rejects_a_commitment_mismatch(tmp_path, monkeypatch, capsys):
    secrets = {
        "decision": {"seed": 101, "salt": "11" * 32},
        "final": {"seed": 202, "salt": "22" * 32},
    }
    published = tmp_path / "published-seeds.json"
    published.write_text(json.dumps(secrets))
    published.chmod(0o644)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(
                        bytes.fromhex(value["salt"]) + f"fiche-prouvee-final:{value['seed']}".encode()
                    ).hexdigest()
                    for name, value in secrets.items()
                }
            }
        )
    )
    assert _published_seeds(published, commitments) == {"decision": 101, "final": 202}
    output = tmp_path / "public-verification"
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate.py",
            "--output",
            str(output),
            "--published-seeds",
            str(published),
            "--commitments",
            str(commitments),
        ],
    )
    main()
    capsys.readouterr()
    assert {path.name for path in output.iterdir()} == {
        "decision.catalog.json",
        "decision.scenarios.jsonl",
        "final.catalog.json",
        "final.scenarios.jsonl",
        "proof.json",
    }
    secrets["final"]["seed"] += 1
    published.write_text(json.dumps(secrets))
    with pytest.raises(ValueError, match="commitment mismatch"):
        _published_seeds(published, commitments)


def test_reveal_writes_both_sealed_splits_end_to_end(tmp_path, monkeypatch, capsys):
    secrets = {
        "decision": {"seed": 101, "salt": "11" * 32},
        "final": {"seed": 202, "salt": "22" * 32},
    }
    secret = tmp_path / "seeds.json"
    secret.write_text(json.dumps(secrets))
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(
                        bytes.fromhex(value["salt"]) + f"fiche-prouvee-final:{value['seed']}".encode()
                    ).hexdigest()
                    for name, value in secrets.items()
                }
            }
        )
    )
    output = tmp_path / "revealed"
    monkeypatch.setattr(
        "sys.argv",
        [
            "generate.py",
            "--output",
            str(output),
            "--reveal",
            "--sealed-seeds",
            str(secret),
            "--commitments",
            str(commitments),
        ],
    )
    main()
    capsys.readouterr()
    assert {path.name for path in output.iterdir()} == {
        "decision.catalog.json",
        "decision.scenarios.jsonl",
        "final.catalog.json",
        "final.scenarios.jsonl",
        "proof.json",
    }


def test_evaluation_reveal_verifies_commitment_before_generation(tmp_path, monkeypatch):
    secrets = {
        "decision": {"seed": 101, "salt": "11" * 32},
        "final": {"seed": 202, "salt": "22" * 32},
    }
    secret = tmp_path / "seeds.json"
    secret.write_text(json.dumps(secrets))
    secret.chmod(0o600)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(
                        bytes.fromhex(value["salt"]) + f"fiche-prouvee-final:{value['seed']}".encode()
                    ).hexdigest()
                    for name, value in secrets.items()
                }
            }
        )
    )
    args = SimpleNamespace(
        catalog=None,
        scenarios=None,
        reveal=True,
        published_seeds=None,
        fresh_seed=None,
        split="decision",
        sealed_seeds=secret,
        commitments=commitments,
    )
    generated = []
    original_generate_split = generate_split

    def tracked_generate_split(split, *values, **options):
        generated.append(split)
        return original_generate_split(split, *values, **options)

    monkeypatch.setattr("examples.fiche_prouvee.evaluate.generate_split", tracked_generate_split)
    catalog, scenarios, source = _load_data(args)
    assert len(catalog["products"]) == len(scenarios) == 60
    assert source["mode"] == "sealed"
    assert "final" not in generated
    assert {row["split"] for row in scenarios} == {"decision"}
    assert set(source["disjunction"]) == {
        "train:validation",
        "train:decision",
        "validation:decision",
    }
    assert all(not row["exact_overlap"] and not row["near_duplicate_count"] for row in source["disjunction"].values())
    assert {"generator_sha256", "protocol_sha256", "commitments_sha256"} <= source.keys()
    generated.clear()
    args.split = "final"
    final_catalog, final_scenarios, final_source = _load_data(args)
    assert len(final_catalog["products"]) == len(final_scenarios) == 60
    assert "final" in generated and "decision" not in generated
    assert {row["split"] for row in final_scenarios} == {"final"}
    assert "final:decision" in final_source["disjunction"]
    secrets["decision"]["seed"] += 1
    secret.write_text(json.dumps(secrets))
    with pytest.raises(ValueError, match="commitment mismatch"):
        _load_data(args)


def test_fresh_seed_replay_is_explicitly_distinct_from_sealed_replay():
    args = SimpleNamespace(
        catalog=None,
        scenarios=None,
        reveal=False,
        published_seeds=None,
        fresh_seed=303,
        split="final",
        sealed_seeds=None,
        commitments=None,
    )
    _, scenarios, source = _load_data(args)
    assert len(scenarios) == 60
    assert {key: source[key] for key in ("mode", "split", "public_seed")} == {
        "mode": "fresh",
        "split": "final",
        "public_seed": 303,
    }
    assert {"catalog_sha256", "scenarios_sha256", "generator_sha256", "protocol_sha256"} <= source.keys()


def test_evaluation_reconstructs_published_split_without_private_file_mode(tmp_path):
    secrets = {
        "decision": {"seed": 101, "salt": "11" * 32},
        "final": {"seed": 202, "salt": "22" * 32},
    }
    published = tmp_path / "published-seeds.json"
    published.write_text(json.dumps(secrets))
    published.chmod(0o644)
    commitments = tmp_path / "commitments.json"
    commitments.write_text(
        json.dumps(
            {
                "commitments": {
                    name: hashlib.sha256(
                        bytes.fromhex(value["salt"])
                        + f"fiche-prouvee-final:{value['seed']}".encode()
                    ).hexdigest()
                    for name, value in secrets.items()
                }
            }
        )
    )
    args = SimpleNamespace(
        catalog=None,
        scenarios=None,
        reveal=False,
        published_seeds=published,
        fresh_seed=None,
        split="final",
        sealed_seeds=None,
        commitments=commitments,
    )
    catalog, scenarios, source = _load_data(args)
    assert len(catalog["products"]) == len(scenarios) == 60
    assert source["mode"] == "published"
    assert source["split"] == "final"
    assert source["commitments_sha256"] == hashlib.sha256(commitments.read_bytes()).hexdigest()


def test_guided_profile_uses_one_train_example_disjoint_from_every_evaluation_split():
    train_catalog, train_scenarios = generate_split("train")
    example = _demonstration(train_catalog, train_scenarios[0])
    prompt = guided_system_prompt()
    assert prompt.count("Here is one complete worked example") == 1
    assert json.dumps(example["messages"], sort_keys=True, separators=(",", ":")) in prompt
    for split in ("validation", "decision", "final"):
        _, scenarios = generate_split(split)
        assert example["scenario_id"] not in {row["id"] for row in scenarios}
        assert example["messages"][1]["content"] not in {row["prompt"] for row in scenarios}


def test_sft_rows_are_halo_messages_and_tools_and_recipe_selects_them():
    catalog, scenarios = generate_split("train", count=3)
    rows = [_demonstration(catalog, scenario) for scenario in scenarios]
    recipe = yaml.safe_load((ROOT / "examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml").read_text())
    assert recipe["conversation_field"] == "messages"
    assert recipe["tools_field"] == "tools"
    assert recipe["train_on_completions_only"] is True
    for row in rows:
        assert set(row) == {"messages", "tools", "scenario_id"}
        assert row["messages"][0]["role"] == "system"
        assert row["messages"][-1]["role"] == "assistant"
        assert any(message["role"] == "tool" for message in row["messages"])
        assert len(row["tools"]) == 4


def test_every_train_and_validation_tool_call_has_schema_key_order_and_required_arguments():
    for split in ("train", "validation"):
        catalog, scenarios = generate_split(split)
        for scenario in scenarios:
            row = _demonstration(catalog, scenario)
            schemas = {spec["function"]["name"]: spec["function"]["parameters"] for spec in row["tools"]}
            for message in row["messages"]:
                for call in message.get("tool_calls", []):
                    function = call["function"]
                    schema = schemas[function["name"]]
                    arguments = json.loads(function["arguments"])
                    expected = [
                        *schema["required"],
                        *(key for key in schema["properties"] if key not in schema["required"]),
                    ]
                    assert set(schema["required"]) <= set(arguments)
                    assert list(arguments) == expected


def test_vendorized_qwen_template_and_hermes_frames_match():
    fixture = FIXTURES / "qwen3-4b-instruct-2507.tokenizer_config.json"
    provenance = json.loads((FIXTURES / "qwen3-4b-instruct-2507.tokenizer_config.provenance.json").read_text())
    # apply_patch stores text files with a terminal newline; the upstream JSON did not.
    assert hashlib.sha256(fixture.read_bytes().removesuffix(b"\n")).hexdigest() == provenance["sha256"]
    template = Environment(trim_blocks=True, lstrip_blocks=True).from_string(
        json.loads(fixture.read_text())["chat_template"]
    )
    catalog, scenarios = generate_split("train", count=1)
    row = _demonstration(catalog, scenarios[0])
    rendered = template.render(messages=row["messages"], tools=row["tools"], add_generation_prompt=False)
    expected = sum(len(message.get("tool_calls", [])) for message in row["messages"])
    assistant_turns = re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", rendered, flags=re.DOTALL)
    frames = [
        frame
        for turn in assistant_turns
        for frame in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", turn, flags=re.DOTALL)
    ]
    assert len(frames) == expected
    assert all(set(json.loads(frame)) == {"name", "arguments"} for frame in frames)
    schemas = {spec["function"]["name"]: spec["function"]["parameters"] for spec in tool_specs()}
    for frame in frames:
        payload = json.loads(frame)
        schema = schemas[payload["name"]]
        expected_keys = [
            *schema["required"],
            *(key for key in schema["properties"] if key not in schema["required"]),
        ]
        assert list(payload["arguments"]) == expected_keys
    assert rendered.count("<|im_start|>assistant\n") == sum(
        message["role"] == "assistant" for message in row["messages"]
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
