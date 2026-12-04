import hashlib
import json
from pathlib import Path

import pytest
import yaml

from examples.fiche_prouvee import general_guard, prepare_training_data, verify_natif11_data
from examples.fiche_prouvee.fiche_prouvee.tools import tool_specs


def _conversation(prompt="Explain photosynthesis clearly."):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "Plants transform light into chemical energy."},
        ]
    }


def test_natif11_selection_is_deterministic_and_has_registered_negative_count():
    rows = [_conversation(f"Explain topic {index} clearly with distinct words.") for index in range(200)]
    first = prepare_training_data.select_ultrachat(rows)
    second = prepare_training_data.select_ultrachat(rows)
    assert first == second
    assert len(first) == 135
    assert sum(bool(row["tools"]) for row in first) == 68
    assert all(set(row) == {"messages", "tools"} for row in first)
    assert all(len(prepare_training_data.canonical_line(row)) <= 3_400 for row in first)


def test_natif11_filter_rejects_potentially_relevant_tool_prompts():
    rows = [_conversation("What is this product's price and delivery status?")] + [
        _conversation(f"Teach me neutral subject {index} in detail.") for index in range(200)
    ]
    selected = prepare_training_data.select_ultrachat(rows, count=20)
    assert all("product" not in prepare_training_data.prompt_text(row["messages"]) for row in selected)


def test_natif11_mixer_checks_private_count_and_writes_one_halo_file(tmp_path):
    private = tmp_path / "private.jsonl"
    content = b"".join(json.dumps({"messages": [], "tools": []}).encode() + b"\n" for _ in range(540))
    private.write_bytes(content)
    output = tmp_path / "mixed.jsonl"

    def download(**kwargs):
        assert kwargs["revision"] == "main"
        return private

    rows = [_conversation(f"Explain neutral subject {index} carefully.") for index in range(200)]
    original = prepare_training_data.EXPECTED_SHA256
    prepare_training_data.EXPECTED_SHA256 = hashlib.sha256(content).hexdigest()
    try:
        result = prepare_training_data.prepare_natif11(download=download, dataset_loader=lambda *a, **k: rows, output=output)
    finally:
        prepare_training_data.EXPECTED_SHA256 = original
    assert result["total_rows"] == 675
    assert result["ultrachat_rows"] == 135
    assert result["negative_tool_rows"] == 68
    assert len(output.read_text().splitlines()) == 675


def test_public_disjunction_fixture_rejects_overlap_and_foreign_tools():
    rows = [{"messages": _conversation()["messages"], "tools": tool_specs()[:1]}]
    benchmarks = {"ifeval": ["unrelated eight word benchmark sentence with no common phrase here"]}
    result = verify_natif11_data.verify(rows, benchmarks, {"some_bfcl_name"})
    assert result["eight_gram_prompt_overlaps"] == {"ifeval": 0}
    assert result["fiche_prouvee_tool_schemas_only"] is True

    overlapping = [{"messages": _conversation("one two three four five six seven eight nine")["messages"], "tools": []}]
    try:
        verify_natif11_data.verify(overlapping, {"gsm8k": ["one two three four five six seven eight"]}, set())
    except RuntimeError as error:
        assert "8-gram overlap" in str(error)
    else:
        raise AssertionError("overlap was accepted")


def test_fresh_bfcl_indices_are_exact_g1_complement(monkeypatch):
    rows = [{"function": [], "question": [[{"role": "user", "content": str(index)}]]} for index in range(240)]
    monkeypatch.setattr(general_guard, "_load_jsonl", lambda *args: rows)
    selected = general_guard.load_fresh_bfcl_tasks()["bfcl_irrelevance"]
    assert len(selected) == 140
    assert {int(row["question"][0][0]["content"]) for row in selected}.isdisjoint(
        json.loads(general_guard.INDICES.read_text())["bfcl_irrelevance"]["indices"]
    )


def test_natif11_recipe_changes_only_dataset():
    root = Path(__file__).parents[3] / "examples/sft/qwen3"
    natif10 = yaml.safe_load((root / "qwen3-4b-fiche-prouvee-lora.yaml").read_text())
    natif11 = yaml.safe_load((root / "qwen3-4b-fiche-prouvee-natif11-lora.yaml").read_text())
    assert natif11.pop("dataset") == ["/tmp/fiche-prouvee-natif11-train.sft.jsonl"]
    natif10.pop("dataset")
    assert natif11 == natif10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
