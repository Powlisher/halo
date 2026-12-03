"""In-process Transformers actor and Hermes tool-call extraction."""

import json
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def extract_hermes(text):
    frames = TOOL_CALL.findall(text)
    if text.count("<tool_call>") != len(frames) or text.count("</tool_call>") != len(frames):
        raise ValueError("Hermes tool call has an unmatched frame")
    calls = []
    for frame in frames:
        payload = json.loads(frame)
        if not isinstance(payload, dict):
            raise ValueError("Hermes tool call requires an object payload")
        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ValueError("Hermes tool call requires string name and object arguments")
        calls.append({"name": name, "arguments": arguments})
    return calls


class TransformersActor:
    def __init__(self, model_id, sampled=True, temperature=0.7, top_p=0.9, revision=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype="auto",
            device_map="auto",
        )
        self.sampled = sampled
        self.temperature = temperature
        self.top_p = top_p
        self.last_generation_tokens = 0

    def generate(self, messages, tools, seed):
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=False,
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        torch.manual_seed(seed)
        kwargs = {
            "max_new_tokens": 512,
            "do_sample": self.sampled,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if self.sampled:
            kwargs.update(temperature=self.temperature, top_p=self.top_p)
        output = self.model.generate(**inputs, **kwargs)
        generated = output[0, inputs["input_ids"].shape[1] :]
        self.last_generation_tokens = len(generated)
        return self.tokenizer.decode(generated, skip_special_tokens=True)
