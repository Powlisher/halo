import hashlib
import random
from types import SimpleNamespace

import pytest
import torch

from examples.fiche_prouvee import mmlu_eval
from examples.fiche_prouvee.general_regression import compare_predictions, score_rows


class FakeDataset:
    def __len__(self):
        return 14_042

    def __getitem__(self, index):
        return {"question": f"answer={index % 4}", "choices": ["a", "b", "c", "d"], "answer": index % 4}


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        del kwargs
        answer = int(text.split("answer=")[1][0])
        input_ids = [10 + answer, 20]
        if text[-1:] in "ABCD":
            input_ids.append(1 + "ABCD".index(text[-1]))
        return {"input_ids": input_ids}


class FakeModel:
    device = torch.device("cpu")

    def __call__(self, input_ids, attention_mask):
        del attention_mask
        logits = torch.zeros((*input_ids.shape, 8))
        answer_token = int(input_ids[0, 0]) - 9
        logits[:, 1, answer_token] = 10
        return SimpleNamespace(logits=logits)


def test_pinned_fake_dataset_and_fake_model_score_the_committed_sample():
    calls = []

    def loader(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeDataset()

    rows, specification = mmlu_eval.load_rows(dataset_loader=loader)
    assert calls == [
        (
            ("cais/mmlu",),
            {
                "data_files": {"test": "all/test/0000.parquet"},
                "split": "test",
                "revision": "1fdcb6a518ffbcf6adf337062a207be33206619e",
            },
        )
    ]
    assert len(rows) == 500
    assert score_rows(FakeModel(), FakeTokenizer(), rows) == [row["answer"] for row in rows]

    rng = random.Random(specification["sample_seed"])
    assert specification["indices"] == sorted(rng.sample(range(specification["population"]), 500))
    digest = hashlib.sha256(mmlu_eval.INDICES.read_bytes()).hexdigest()
    assert digest == "01bcb8cfd73e280e251f924e0675c23c01293d07e7cecd0abb6d0f58586d04ec"


def test_paired_non_inferiority_statistics_use_the_registered_margin():
    rows = [{"answer": answer} for answer in [0, 0, 0, 0]]
    result = compare_predictions(rows, [0, 0, 1, 0], [0, 0, 0, 1])
    assert result["accuracy_difference"] == 0
    assert result["gains"] == result["losses"] == 1
    assert result["mcnemar_two_sided_p"] == 1
    assert result["non_inferiority_margin"] == 0.03
    assert result["non_inferior"] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
