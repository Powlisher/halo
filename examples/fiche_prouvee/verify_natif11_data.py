"""Verify natif11 public-data provenance and benchmark disjunction."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from . import general_guard, prepare_training_data
from .fiche_prouvee.tools import tool_specs

WORD_PATTERN = re.compile(r"\w+", re.UNICODE)


def _jsonl(repo, revision, filename, download=hf_hub_download):
    path = download(repo_id=repo, repo_type="dataset", revision=revision, filename=filename)
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def _ngrams(text, width=8):
    words = [word.casefold() for word in WORD_PATTERN.findall(text)]
    return {tuple(words[index : index + width]) for index in range(len(words) - width + 1)}


def _question_text(row):
    question = row["question"]
    messages = question[0] if isinstance(question, list) and question and isinstance(question[0], list) else question
    return "\n".join(message.get("content") or "" for message in messages)


def load_benchmark_prompts(download=hf_hub_download, dataset_loader=load_dataset):
    ifeval = _jsonl(
        general_guard.IFEVAL_DATASET,
        general_guard.IFEVAL_REVISION,
        "ifeval_input_data.jsonl",
        download,
    )
    gsm8k = dataset_loader(
        general_guard.GSM8K_DATASET,
        "main",
        split="test",
        revision=general_guard.GSM8K_REVISION,
    )
    simple = _jsonl(
        general_guard.BFCL_DATASET,
        general_guard.BFCL_REVISION,
        "BFCL_v3_simple.json",
        download,
    )
    irrelevance = _jsonl(
        general_guard.BFCL_DATASET,
        general_guard.BFCL_REVISION,
        "BFCL_v3_irrelevance.json",
        download,
    )
    prompts = {
        "ifeval": [row["prompt"] for row in ifeval],
        "gsm8k": [row["question"] for row in gsm8k],
        "bfcl_simple": [_question_text(row) for row in simple],
        "bfcl_irrelevance": [_question_text(row) for row in irrelevance],
    }
    names = {
        function["name"]
        for row in (*simple, *irrelevance)
        for function in row["function"]
    }
    return prompts, names


def verify(rows, benchmark_prompts, bfcl_names):
    expected_tools = {json.dumps(item, sort_keys=True) for item in tool_specs()}
    benchmark_ngrams = {
        name: set().union(*(_ngrams(prompt) for prompt in prompts))
        for name, prompts in benchmark_prompts.items()
    }
    overlaps = dict.fromkeys(benchmark_prompts, 0)
    names_in_data = set()
    bfcl_names_casefold = {name.casefold(): name for name in bfcl_names}
    for row in rows:
        prompt = prepare_training_data.prompt_text(row["messages"])
        row_words = {word.casefold() for word in WORD_PATTERN.findall(json.dumps(row, ensure_ascii=False))}
        names_in_data.update(bfcl_names_casefold[word] for word in row_words & bfcl_names_casefold.keys())
        prompt_ngrams = _ngrams(prompt)
        for name, grams in benchmark_ngrams.items():
            overlaps[name] += bool(prompt_ngrams & grams)
        for tool in row["tools"]:
            serialized = json.dumps(tool, sort_keys=True)
            if serialized not in expected_tools:
                raise RuntimeError("natif11 contains a tool schema outside Fiche Prouvée")
            names_in_data.add(tool["function"]["name"])
    collisions = sorted(names_in_data & bfcl_names)
    if collisions:
        raise RuntimeError(f"BFCL function names occur in natif11 tools: {collisions}")
    if any(overlaps.values()):
        raise RuntimeError(f"8-gram overlap with public tests: {overlaps}")
    return {
        "bfcl_function_name_count": len(bfcl_names),
        "bfcl_function_name_collisions": collisions,
        "eight_gram_prompt_overlaps": overlaps,
        "fiche_prouvee_tool_schemas_only": True,
        "max_serialized_row_bytes": max(len(prepare_training_data.canonical_line(row)) for row in rows),
        "negative_tool_rows": sum(bool(row["tools"]) for row in rows),
        "ultrachat_rows": len(rows),
        "ultrachat_sha256": hashlib.sha256(
            b"".join(prepare_training_data.canonical_line(row) for row in rows)
        ).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = prepare_training_data.select_ultrachat(prepare_training_data.load_ultrachat())
    prompts, names = load_benchmark_prompts()
    result = verify(rows, prompts, names)
    content = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(content)
    sys.stdout.write(content)


if __name__ == "__main__":
    main()
