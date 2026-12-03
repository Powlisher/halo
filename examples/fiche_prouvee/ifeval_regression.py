"""Pinned 50-row, standard-library-verifiable subset of google/IFEval.

This is deliberately not the complete IFEval evaluator.  A row is eligible only
when every instruction belongs to the small allowlist below.
"""

import argparse
import importlib
import json
import math
import random
import re

DATASET = "google/IFEval"
DATASET_REVISION = "f5e5cd4b25b2748931a8e4e1b3d0d947fc9c7c42"
SAMPLE_SEED = 20_261_205
SAMPLE_SIZE = 50
MAX_NEW_TOKENS = 512
NON_INFERIORITY_MARGIN = 0.10

ALLOWED_INSTRUCTIONS = {
    "length_constraints:number_words",
    "length_constraints:number_paragraphs",
    "detectable_format:number_bullet_lists",
    "change_case:english_lowercase",
    "change_case:english_capital",
    "punctuation:no_comma",
    "detectable_format:json_format",
    "keywords:existence",
    "keywords:forbidden_words",
    "startend:end_checker",
    "detectable_format:title",
}


def _value(kwargs, *names):
    for name in names:
        if name in kwargs and kwargs[name] is not None:
            return kwargs[name]
    raise ValueError(f"missing IFEval argument; expected one of {names}")


def instruction_followed(instruction_id, kwargs, response):
    """Evaluate one supported instruction without the upstream IFEval package."""
    if instruction_id == "length_constraints:number_words":
        count = len(re.findall(r"\b[\w'-]+\b", response, flags=re.UNICODE))
        relation = kwargs.get("relation", "at least")
        target = int(_value(kwargs, "num_words", "N"))
        return (
            count == target if relation == "exactly" else count <= target if relation == "at most" else count >= target
        )
    if instruction_id == "length_constraints:number_paragraphs":
        count = len([part for part in re.split(r"\n\s*\n", response.strip()) if part.strip()])
        return count == int(_value(kwargs, "num_paragraphs", "N"))
    if instruction_id == "detectable_format:number_bullet_lists":
        count = sum(bool(re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", line)) for line in response.splitlines())
        return count == int(_value(kwargs, "num_bullets", "N"))
    if instruction_id == "change_case:english_lowercase":
        return response == response.lower()
    if instruction_id == "change_case:english_capital":
        return response == response.upper()
    if instruction_id == "punctuation:no_comma":
        return "," not in response
    if instruction_id == "detectable_format:json_format":
        try:
            json.loads(response)
            return True
        except (json.JSONDecodeError, TypeError):
            return False
    if instruction_id == "keywords:existence":
        return all(str(word).casefold() in response.casefold() for word in _value(kwargs, "keywords"))
    if instruction_id == "keywords:forbidden_words":
        return all(str(word).casefold() not in response.casefold() for word in _value(kwargs, "forbidden_words"))
    if instruction_id == "startend:end_checker":
        return response.rstrip().endswith(str(_value(kwargs, "end_phrase")))
    if instruction_id == "detectable_format:title":
        return re.search(r"(?m)^\s*<<[^<>\n]+>>\s*$", response) is not None
    raise ValueError(f"unsupported IFEval instruction: {instruction_id}")


def select_rows(dataset, *, seed=SAMPLE_SEED):
    eligible = []
    for row in dataset:
        identifiers = row["instruction_id_list"]
        if identifiers and set(identifiers) <= ALLOWED_INSTRUCTIONS:
            eligible.append(row)
    if len(eligible) < SAMPLE_SIZE:
        raise ValueError(f"pinned IFEval revision has only {len(eligible)} eligible rows")
    return [eligible[index] for index in sorted(random.Random(seed).sample(range(len(eligible)), SAMPLE_SIZE))]


def strict_followed(row, response):
    return all(
        instruction_followed(identifier, kwargs or {}, response)
        for identifier, kwargs in zip(row["instruction_id_list"], row["kwargs"], strict=True)
    )


def compare(rows, model_responses, base_responses):
    if len(rows) != SAMPLE_SIZE or len(model_responses) != len(rows) or len(base_responses) != len(rows):
        raise ValueError("IFEval subset requires 50 paired rows and responses")
    model = [strict_followed(row, response) for row, response in zip(rows, model_responses, strict=True)]
    base = [strict_followed(row, response) for row, response in zip(rows, base_responses, strict=True)]
    differences = [int(left) - int(right) for left, right in zip(model, base, strict=True)]
    mean = sum(differences) / len(differences)
    variance = sum((value - mean) ** 2 for value in differences) / (len(differences) - 1)
    half_width = 1.96 * math.sqrt(variance / len(differences))
    return {
        "model_followed": sum(model),
        "base_followed": sum(base),
        "paired_difference": mean,
        "paired_difference_ci95": [max(-1.0, mean - half_width), min(1.0, mean + half_width)],
        "ci_method": "paired normal approximation",
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "non_inferior": mean >= -NON_INFERIORITY_MARGIN,
    }


def load_rows(*, dataset_loader=None, info_loader=None):
    if dataset_loader is None:
        dataset_loader = importlib.import_module("datasets").load_dataset
    if info_loader is None:
        info_loader = importlib.import_module("huggingface_hub").HfApi().dataset_info
    resolved = info_loader(DATASET, revision=DATASET_REVISION).sha
    if resolved != DATASET_REVISION:
        raise RuntimeError(f"IFEval revision mismatch: expected {DATASET_REVISION}, got {resolved}")
    dataset = dataset_loader(DATASET, split="train", revision=DATASET_REVISION)
    return select_rows(dataset)


def generate(model_id, revision, rows, *, transformers_module=None, torch_module=None):
    transformers = transformers_module or importlib.import_module("transformers")
    torch = torch_module or importlib.import_module("torch")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype="auto", device_map="auto"
    )
    model.eval()
    responses = []
    for row in rows:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], add_generation_prompt=True, tokenize=False
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        responses.append(tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return responses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = load_rows()
    model_responses = generate(args.model, args.model_revision, rows)
    base_responses = generate(args.base_model, args.base_revision, rows)
    result = compare(rows, model_responses, base_responses)
    result.update(
        {
            "scope": "50-row standard-library-verifiable subset; not complete IFEval",
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "sample_seed": SAMPLE_SEED,
            "max_new_tokens": MAX_NEW_TOKENS,
            "decoding": "greedy",
            "model": args.model,
            "model_revision": args.model_revision,
            "base_model": args.base_model,
            "base_revision": args.base_revision,
            "rows": [
                {"prompt": row["prompt"], "model_response": model, "base_response": base}
                for row, model, base in zip(rows, model_responses, base_responses, strict=True)
            ],
        }
    )
    with open(args.output, "w") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")


if __name__ == "__main__":
    main()
