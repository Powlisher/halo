"""Compiled exact-schema enforcement for the frozen base comparator."""

import json

import torch
import xgrammar as xgr
from transformers import LogitsProcessor, LogitsProcessorList

from .fiche_prouvee.actor import extract_hermes
from .fiche_prouvee.data import canonical
from .fiche_prouvee.simulator import MODELS

TERMINAL_SCHEMA = {
    "type": "object",
    "properties": {"status": {"enum": ["done", "clarification", "awaiting_approval", "refused"]}},
    "required": ["status"],
    "additionalProperties": False,
}


def _inline_schema(schema):
    definitions = schema.get("$defs", {})

    def expand(value):
        if isinstance(value, dict):
            if set(value) == {"$ref"} and value["$ref"].startswith("#/$defs/"):
                return expand(definitions[value["$ref"].removeprefix("#/$defs/")])
            return {key: expand(item) for key, item in value.items() if key != "$defs"}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value

    return expand(schema)


def public_schema(tools):
    """Derive the generated JSON union from the effective strict Pydantic models."""
    calls = []
    for tool in tools:
        name = tool["function"]["name"]
        if name not in MODELS:
            raise ValueError(f"tool has no effective argument model: {name}")
        arguments = _inline_schema(MODELS[name].model_json_schema(by_alias=True))
        public_properties = tool["function"]["parameters"]["properties"]
        arguments["properties"] = {
            key: arguments["properties"][key] for key in public_properties
        }
        calls.append(
            {
                "type": "object",
                "properties": {
                    "name": {"const": name},
                    "arguments": arguments,
                },
                "required": ["name", "arguments"],
                "additionalProperties": False,
            }
        )
    return {"anyOf": [TERMINAL_SCHEMA, *calls]}


def build_compiled_grammar(tokenizer, tools):
    """Compile native-framed calls and bare terminal JSON against the full vocabulary."""
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer))
    compiler = xgr.GrammarCompiler(tokenizer_info, max_threads=8)
    schemas = public_schema(tools)["anyOf"]
    terminal = xgr.Grammar.from_json_schema(
        schemas[0], any_whitespace=True, strict_mode=True, any_order=False
    )
    framed_calls = [
        xgr.Grammar.concat(
            xgr.Grammar.from_regex(r"<tool_call>\n"),
            xgr.Grammar.from_json_schema(schema, any_whitespace=True, strict_mode=True, any_order=False),
            xgr.Grammar.from_regex(r"\n</tool_call>"),
        )
        for schema in schemas[1:]
    ]
    return compiler.compile_grammar(xgr.Grammar.union(terminal, *framed_calls))


class SchemaTokenLogitsProcessor(LogitsProcessor):
    """Apply an XGrammar bitmask while advancing one matcher per generated row."""

    def __init__(self, compiled_grammar, vocab_size, prompt_length):
        self.compiled_grammar = compiled_grammar
        self.vocab_size = vocab_size
        self.prompt_length = prompt_length
        self.matchers = []
        self.consumed = []

    def __call__(self, input_ids, scores):
        rows = input_ids.tolist()
        while len(self.matchers) < len(rows):
            self.matchers.append(xgr.GrammarMatcher(self.compiled_grammar))
            self.consumed.append(self.prompt_length)
        bitmask = xgr.allocate_token_bitmask(len(rows), self.vocab_size)
        for row, sequence in enumerate(rows):
            for token_id in sequence[self.consumed[row] :]:
                if not self.matchers[row].accept_token(token_id):
                    raise RuntimeError("generated token left the compiled grammar")
            self.consumed[row] = len(sequence)
            self.matchers[row].fill_next_token_bitmask(bitmask, row)
        if bitmask.device != scores.device:
            bitmask = bitmask.to(scores.device)
        xgr.apply_token_bitmask_inplace(scores, bitmask, vocab_size=self.vocab_size)
        return scores


def _public_text(payload):
    if set(payload) == {"name", "arguments"}:
        return f"<tool_call>{canonical(payload)}</tool_call>"
    return canonical(payload)


def validate_public_output(text):
    """Validate generated text with the episode parser and exact Pydantic models."""
    calls = extract_hermes(text)
    if not calls:
        parsed = json.loads(text)
        return set(parsed) == {"status"} and parsed["status"] in TERMINAL_SCHEMA["properties"]["status"]["enum"]
    for call in calls:
        if call["name"] not in MODELS:
            return False
        MODELS[call["name"]].model_validate(call["arguments"])
    return True


def accepts_public_output(text, tokenizer, tools, compiled_grammar=None):
    """Return whether production grammar accepts a complete public output."""
    grammar = compiled_grammar or build_compiled_grammar(tokenizer, tools)
    matcher = xgr.GrammarMatcher(grammar, terminate_without_stop_token=True)
    for token_id in tokenizer.encode(text, add_special_tokens=False):
        if not matcher.accept_token(token_id):
            return False
    if not matcher.is_terminated():
        return False
    try:
        return validate_public_output(text)
    except (TypeError, ValueError):
        return False


class TransformersConstrainedActor:
    """Greedily generate through a compiled exact-schema vocabulary mask."""

    def __init__(self, model, tokenizer, tools):
        self.model = model
        self.tokenizer = tokenizer
        self.compiled_grammar = build_compiled_grammar(tokenizer, tools)
        self.last_generation_tokens = 0

    def generate(self, messages, tools, seed):
        rendered = self.tokenizer.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        prompt_length = inputs["input_ids"].shape[1]
        processor = SchemaTokenLogitsProcessor(self.compiled_grammar, len(self.tokenizer), prompt_length)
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
        return text
