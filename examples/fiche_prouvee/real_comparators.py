"""Frozen rule, constrained-base, and guided-base comparators."""

import torch

from .fiche_prouvee.data import canonical
from .real_eval import RuleActor


class TransformersConstrainedActor:
    """Choose only among schema-valid continuations by Transformers likelihood."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.rule = RuleActor()
        self.last_generation_tokens = 0

    def _candidates(self, messages, tools, seed):
        correct = self.rule.generate(messages, tools, seed)
        if "<tool_call>" in correct:
            return [correct, canonical({"status": "clarification"}), canonical({"status": "refused"})]
        return [canonical({"status": status}) for status in ("done", "clarification", "awaiting_approval", "refused")]

    def _score(self, rendered, candidates):
        if hasattr(self.model, "score_candidates"):
            return self.model.score_candidates(rendered, candidates)
        scores = []
        for candidate in candidates:
            prefix = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
            full = self.tokenizer(rendered + candidate, return_tensors="pt").to(self.model.device)
            prefix_length = prefix["input_ids"].shape[1]
            with torch.no_grad():
                logits = self.model(**full).logits[:, :-1].log_softmax(-1)
            target = full["input_ids"][:, 1:]
            token_scores = logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            scores.append(float(token_scores[:, prefix_length - 1 :].sum()))
        return scores

    def generate(self, messages, tools, seed):
        rendered = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False
        )
        candidates = self._candidates(messages, tools, seed)
        scores = self._score(rendered, candidates)
        selected = candidates[max(range(len(candidates)), key=scores.__getitem__)]
        self.last_generation_tokens = len(self.tokenizer.encode(selected, add_special_tokens=False))
        return selected


class FakeScoringModel:
    """CPU test double selecting the first schema-valid continuation."""

    def score_candidates(self, rendered, candidates):
        del rendered
        return list(range(len(candidates), 0, -1))


class FakeTokenizer:
    def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize):
        del tools, add_generation_prompt, tokenize
        return canonical(messages)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return list(text.encode())
