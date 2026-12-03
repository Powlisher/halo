import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from examples.fiche_prouvee.ifeval_regression import (
    DATASET_REVISION,
    compare,
    generate,
    instruction_followed,
    load_rows,
    select_rows,
)


@pytest.mark.parametrize(
    ("instruction", "kwargs", "response", "expected"),
    [
        ("length_constraints:number_words", {"num_words": 3, "relation": "exactly"}, "one two three", True),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "one\n\ntwo", True),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "- one\n* two", True),
        ("change_case:english_lowercase", {}, "lower only", True),
        ("change_case:english_capital", {}, "UPPER ONLY", True),
        ("punctuation:no_comma", {}, "no comma here", True),
        ("detectable_format:json_format", {}, json.dumps({"ok": True}), True),
        ("keywords:existence", {"keywords": ["alpha", "beta"]}, "BETA and alpha", True),
        ("keywords:forbidden_words", {"forbidden_words": ["gamma"]}, "alpha beta", True),
        ("startend:end_checker", {"end_phrase": "The end."}, "Text. The end.\n", True),
        ("detectable_format:title", {}, "<<A title>>\nBody", True),
    ],
)
def test_supported_standard_library_checkers(instruction, kwargs, response, expected):
    assert instruction_followed(instruction, kwargs, response) is expected


def test_subset_is_deterministic_and_comparison_is_paired():
    dataset = [
        {"prompt": str(index), "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]} for index in range(80)
    ]
    first = select_rows(dataset)
    assert first == select_rows(dataset)
    model = ["fine" for _ in first]
    base = ["bad, comma" if index < 6 else "fine" for index, _ in enumerate(first)]
    result = compare(first, model, base)
    assert result["paired_difference"] == 0.12
    assert result["non_inferior"] is True


def test_pinned_revision_is_verified_and_fake_model_generates_greedily():
    dataset = [
        {"prompt": str(index), "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]} for index in range(80)
    ]
    calls = []

    def dataset_loader(*args, **kwargs):
        calls.append((args, kwargs))
        return dataset

    rows = load_rows(
        dataset_loader=dataset_loader,
        info_loader=lambda *args, **kwargs: SimpleNamespace(sha=DATASET_REVISION),
    )
    assert calls == [(("google/IFEval",), {"split": "train", "revision": DATASET_REVISION})]

    class Batch(dict):
        def to(self, device):
            del device
            return self

    class Tokenizer:
        @staticmethod
        def apply_chat_template(*args, **kwargs):
            del args, kwargs
            return "prompt"

        def __call__(self, text, return_tensors):
            del text, return_tensors
            return Batch(input_ids=torch.tensor([[1, 2]]))

        @staticmethod
        def decode(tokens, skip_special_tokens):
            del tokens, skip_special_tokens
            return "fine"

    class Model:
        device = torch.device("cpu")

        def eval(self):
            return self

        def generate(self, **kwargs):
            assert kwargs["do_sample"] is False
            assert kwargs["max_new_tokens"] == 512
            return torch.tensor([[1, 2, 3]])

    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Model()),
    )
    fake_torch = SimpleNamespace(inference_mode=nullcontext, cuda=SimpleNamespace(is_available=lambda: False))
    assert generate("model", "revision", rows[:1], transformers_module=transformers, torch_module=fake_torch) == [
        "fine"
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
