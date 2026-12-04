import hashlib
import json
import random
from types import SimpleNamespace

import pytest

from examples.fiche_prouvee import general_guard


def test_committed_general_guard_samples_are_deterministic():
    specification = json.loads(general_guard.INDICES.read_text())
    assert specification["sample_seed"] == 20_261_205
    for name, size in (("gsm8k", 200), ("bfcl_simple", 100), ("bfcl_irrelevance", 100)):
        item = specification[name]
        assert item["indices"] == sorted(random.Random(20_261_205).sample(range(item["population"]), size))
    assert hashlib.sha256(general_guard.INDICES.read_bytes()).hexdigest() == general_guard.file_sha256(
        general_guard.INDICES
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("work\n#### 1,234", "1234"),
        ("The last number is -2.50", "-2.5"),
        ("no numeric answer", None),
    ],
)
def test_gsm8k_reference_extraction(text, expected):
    assert general_guard.extract_gsm8k_answer(text) == expected


def test_bfcl_published_simple_and_irrelevance_reference_cases():
    function = {
        "name": "calculate_triangle_area",
        "parameters": {
            "type": "dict",
            "properties": {"base": {"type": "integer"}, "height": {"type": "integer"}},
            "required": ["base", "height"],
        },
    }
    answer = [{"calculate_triangle_area": {"base": [10], "height": [5]}}]
    output = '<tool_call>{"name":"calculate_triangle_area","arguments":{"base":10,"height":5}}</tool_call>'
    assert general_guard.minimal_ast_score([function], answer, output)
    assert not general_guard.minimal_ast_score([function], answer, "I cannot call a relevant tool.")
    assert general_guard.minimal_ast_score([function], [], "I cannot call a relevant tool.")
    assert not general_guard.minimal_ast_score([function], [], output)


def test_ifeval_published_cases_flow_through_official_result_keys(monkeypatch):
    rows = [
        {"key": 1, "prompt": "Do not use commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        {"key": 2, "prompt": "End with DONE.", "instruction_id_list": ["detectable_content:number_placeholders"], "kwargs": [{}]},
    ]

    def process_results(row, results):
        response = results[0]
        passed = (row["key"] == 1 and "," not in response) or (row["key"] == 2 and response.endswith("DONE"))
        return {"prompt_level_strict_acc": passed, "prompt_level_loose_acc": passed}

    original_import = general_guard.importlib.import_module

    def import_module(name):
        if name == "lm_eval.tasks.ifeval.utils":
            return SimpleNamespace(process_results=process_results)
        return original_import(name)

    monkeypatch.setattr(general_guard.importlib, "import_module", import_module)
    function = {"name": "f", "parameters": {"type": "dict", "properties": {}, "required": []}}
    tasks = {
        "ifeval": rows,
        "gsm8k": [{"answer": "#### 2"}],
        "bfcl_simple": [{"function": [function], "ground_truth": [{"f": {}}]}],
        "bfcl_irrelevance": [{"function": [function]}],
    }
    outputs = {
        "ifeval": ["plain response", "answer DONE"],
        "gsm8k": ["2"],
        "bfcl_simple": ['<tool_call>{"name":"f","arguments":{}}</tool_call>'],
        "bfcl_irrelevance": ["No relevant tool."],
    }
    result = general_guard.score_tasks(tasks, outputs, outputs)
    assert result["ifeval_strict"]["model_acc"] == 1
    assert result["ifeval_loose"]["base_acc"] == 1


def test_paired_result_uses_requested_names_and_exact_mcnemar():
    result = general_guard.paired_result([True, True, False, False], [True, False, True, False])
    assert result["model_acc"] == result["base_acc"] == 0.5
    assert result["paired_difference"] == 0
    assert result["mcnemar_two_sided_p"] == 1
