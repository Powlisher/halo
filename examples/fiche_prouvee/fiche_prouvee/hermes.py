"""Torch-free parsing of Hermes tool-call frames."""

import json
import re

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
