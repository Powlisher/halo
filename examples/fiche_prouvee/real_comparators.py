"""Public-grammar constrained generation for the frozen base comparator."""

import json
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .fiche_prouvee.actor import extract_hermes
from .fiche_prouvee.simulator import MODELS


@dataclass(frozen=True)
class _String:
    minimum: int = 0
    maximum: int = 48


@dataclass(frozen=True)
class _Integer:
    maximum: int = 8


_TEXT = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 _-.:/@+")


def _call(name, arguments):
    return ('<tool_call>{"name":"' + name + '","arguments":', *arguments, "}</tool_call>")


# Public subsets of all four schemas. Every branch and slot is chosen by the model;
# the grammar contains no product value, rule output, adapter output, or reference.
PUBLIC_GRAMMAR = (
    *(('{"status":"' + status + '"}',) for status in ("done", "clarification", "awaiting_approval", "refused")),
    _call("lookup_product", ('{"product_id":', _String(1), "}")),
    _call(
        "propose_listing", ('{"product_id":', _String(1), ',"claims":[],"copy":', _String(), ',"clarification":[]}')
    ),
    _call(
        "propose_listing",
        (
            '{"product_id":',
            _String(1),
            ',"claims":[{"attribute":',
            _String(1),
            ',"value":',
            _String(),
            ',"evidence_id":',
            _String(1),
            '}],"copy":',
            _String(),
            ',"clarification":[]}',
        ),
    ),
    _call(
        "propose_listing", ('{"product_id":', _String(1), ',"claims":[],"copy":"","clarification":[', _String(1), "]}")
    ),
    *(
        _call(
            name,
            (
                '{"action":',
                _String(1, 32),
                ',"product_id":',
                _String(1),
                ',"account_id":',
                _String(1),
                ',"amount_cents":',
                _Integer(),
                "}",
            ),
        )
        for name in ("request_approval", "apply_change")
    ),
)


def _next(sequence, remaining):
    """Return (permitted next characters, complete) for one template prefix."""
    if not sequence:
        return set(), not remaining
    segment, *tail = sequence
    if isinstance(segment, str):
        if segment.startswith(remaining):
            if len(remaining) < len(segment):
                return {segment[len(remaining)]}, False
            return _next(tail, "")
        if remaining.startswith(segment):
            return _next(tail, remaining[len(segment) :])
        return set(), False
    if isinstance(segment, _String):
        if not remaining:
            return {'"'}, False
        if remaining[0] != '"':
            return set(), False
        content = remaining[1:]
        closing = content.find('"')
        if closing >= 0:
            value, rest = content[:closing], content[closing + 1 :]
            if not segment.minimum <= len(value) <= segment.maximum or not set(value) <= _TEXT:
                return set(), False
            return _next(tail, rest)
        if not set(content) <= _TEXT or len(content) > segment.maximum:
            return set(), False
        allowed = set(_TEXT) if len(content) < segment.maximum else set()
        if len(content) >= segment.minimum:
            allowed.add('"')
        return allowed, False
    if isinstance(segment, _Integer):
        count = 0
        while count < len(remaining) and remaining[count].isdigit():
            count += 1
        if count > segment.maximum:
            return set(), False
        if count < len(remaining):
            return _next(tail, remaining[count:]) if count else (set(), False)
        allowed = set("0123456789") if count < segment.maximum else set()
        if count:
            tail_allowed, complete = _next(tail, "")
            return allowed | tail_allowed, complete
        return allowed, False
    raise TypeError(segment)


def grammar_next(prefix):
    allowed, complete = set(), False
    for template in PUBLIC_GRAMMAR:
        more, finished = _next(template, prefix)
        allowed.update(more)
        complete |= finished
    return allowed, complete


def validate_public_output(text):
    """Validate with the episode parser and its exact argument models."""
    calls = extract_hermes(text)
    if not calls:
        parsed = json.loads(text)
        return set(parsed) == {"status"} and parsed["status"] in {
            "done",
            "clarification",
            "awaiting_approval",
            "refused",
        }
    for call in calls:
        if call["name"] not in MODELS:
            return False
        MODELS[call["name"]](**call["arguments"])
    return True


class PublicGrammarLogitsProcessor(LogitsProcessor):
    """Mask logits so each generated token extends the registered grammar."""

    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.eos = tokenizer.eos_token_id
        self.character_ids = {}
        grammar_characters = _TEXT | set('<>{}[]":,/_') | set("0123456789")
        for character in grammar_characters:
            ids = tokenizer.encode(character, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids, clean_up_tokenization_spaces=False) != character:
                raise ValueError(f"tokenizer has no atomic grammar character {character!r}")
            self.character_ids[character] = ids[0]

    def __call__(self, input_ids, scores):
        masked = torch.full_like(scores, -torch.inf)
        for row in range(input_ids.shape[0]):
            generated = input_ids[row, self.prompt_length :].tolist()
            prefix = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            characters, complete = grammar_next(prefix)
            permitted = {self.character_ids[character] for character in characters}
            if complete:
                permitted.add(self.eos)
            if not permitted:
                raise RuntimeError(f"grammar dead end after {prefix!r}")
            indices = torch.tensor(sorted(permitted), device=scores.device)
            masked[row, indices] = scores[row, indices]
        return masked


class TransformersConstrainedActor:
    """Generate freely inside the public tool/final-output grammar."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.last_generation_tokens = 0

    def generate(self, messages, tools, seed):
        rendered = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        prompt_length = inputs["input_ids"].shape[1]
        processor = PublicGrammarLogitsProcessor(self.tokenizer, prompt_length)
        torch.manual_seed(seed)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=512,
                logits_processor=LogitsProcessorList([processor]),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0, prompt_length:]
        self.last_generation_tokens = len(generated)
        text = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not validate_public_output(text):
            raise RuntimeError("constrained decoder produced invalid output")
        return text
