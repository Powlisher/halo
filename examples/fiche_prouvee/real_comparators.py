"""Token-level JSON-schema enforcement for the frozen base comparator."""

import functools
import json

import torch
from lmformatenforcer import (
    JsonSchemaParser,
    SequenceParser,
    StringParser,
    TokenEnforcer,
    TokenEnforcerTokenizerData,
    UnionParser,
)
from lmformatenforcer.characterlevelparser import CharacterLevelParserConfig
from transformers import LogitsProcessor, LogitsProcessorList

from .fiche_prouvee.actor import extract_hermes
from .fiche_prouvee.simulator import MODELS

TERMINAL_SCHEMA = {
    "type": "object",
    "properties": {"status": {"enum": ["done", "clarification", "awaiting_approval", "refused"]}},
    "required": ["status"],
    "additionalProperties": False,
}

_ANY_JSON = {"anyOf": [{"type": kind} for kind in ("string", "number", "object", "array", "boolean", "null")]}


def _lmfe_schema(value):
    """Translate JSON Schema's empty 'any value' schema for LMFE 0.11.3."""
    if value == {}:
        return _ANY_JSON
    if isinstance(value, dict):
        return {key: _lmfe_schema(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lmfe_schema(item) for item in value]
    return value


def public_parser(tools, alphabet=None):
    """Build the public language directly from the exact exposed tool schemas."""
    config_arguments = {"force_json_field_order": False, "max_json_array_length": 512}
    if alphabet is not None:
        config_arguments["alphabet"] = alphabet
    config = CharacterLevelParserConfig(**config_arguments)
    alternatives = [JsonSchemaParser(TERMINAL_SCHEMA, config=config)]
    for tool in tools:
        function = tool["function"]
        call_schema = {
            "type": "object",
            "properties": {
                "name": {"const": function["name"]},
                "arguments": _lmfe_schema(function["parameters"]),
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        alternatives.append(
            SequenceParser(
                [
                    StringParser("<tool_call>"),
                    JsonSchemaParser(call_schema, config=config),
                    StringParser("</tool_call>"),
                ]
            )
        )
    return UnionParser(alternatives)


def _decode(tokenizer, tokens):
    return tokenizer.decode(tokens, clean_up_tokenization_spaces=False).rstrip("�")


@functools.lru_cache(maxsize=4)
def _tokenizer_data(tokenizer):
    """Build LMFE's token trie without its Transformers-version-specific adapter."""
    token_zero = tokenizer.encode("0", add_special_tokens=False)[-1]
    regular = []
    for token_id in range(len(tokenizer)):
        if token_id in tokenizer.all_special_ids:
            continue
        decoded_after_zero = tokenizer.decode([token_zero, token_id], clean_up_tokenization_spaces=False)[1:]
        decoded_alone = tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
        regular.append((token_id, decoded_after_zero, len(decoded_after_zero) > len(decoded_alone)))
    return TokenEnforcerTokenizerData(
        regular,
        functools.partial(_decode, tokenizer),
        tokenizer.eos_token_id,
        False,
        len(tokenizer),
    )


class SchemaTokenLogitsProcessor(LogitsProcessor):
    """Permit every vocabulary token whose decoded text preserves schema validity."""

    def __init__(self, tokenizer, parser):
        self.enforcer = TokenEnforcer(_tokenizer_data(tokenizer), parser)

    def __call__(self, input_ids, scores):
        masked = torch.full_like(scores, -torch.inf)
        for row, sequence in enumerate(input_ids.tolist()):
            allowed = self.enforcer.get_allowed_tokens(sequence).allowed_tokens
            indices = torch.tensor(allowed, device=scores.device)
            masked[row, indices] = scores[row, indices]
        return masked


def validate_public_output(text):
    """Validate generated text with the episode parser and exact Pydantic models."""
    calls = extract_hermes(text)
    if not calls:
        parsed = json.loads(text)
        return set(parsed) == {"status"} and parsed["status"] in TERMINAL_SCHEMA["properties"]["status"]["enum"]
    for call in calls:
        if call["name"] not in MODELS:
            return False
        MODELS[call["name"]](**call["arguments"])
    return True


def accepts_public_output(text, tools, root_parser=None):
    """Return whether the token-independent public parser accepts a complete output."""
    parser = root_parser or public_parser(tools)
    try:
        for character in text:
            parser = parser.add_character(character)
    except (ValueError, IndexError):
        return False
    return parser.can_end() and validate_public_output(text)


class TransformersConstrainedActor:
    """Greedily generate with full-vocabulary, exact-schema token masking."""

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
        processor = SchemaTokenLogitsProcessor(self.tokenizer, public_parser(tools))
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
