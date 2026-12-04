"""Run the pre-registered general-capability comparison."""

import argparse
import ast
import importlib
import importlib.metadata
import json
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from .general_regression import compare_predictions, file_sha256, write_result

MODEL = "Powlisher/qwen3-4b-fiche-prouvee"
MODEL_REVISION = "1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d"
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
IFEVAL_DATASET = "google/IFEval"
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
GSM8K_DATASET = "openai/gsm8k"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
BFCL_DATASET = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
INDICES = Path(__file__).with_name("general_guard_indices.json")
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")
BATCH_SIZE = 8


def extract_gsm8k_answer(text):
    """Extract a normalized final number using the registered GSM8K rule."""
    final = text.rsplit("####", 1)[-1] if "####" in text else text
    matches = NUMBER_PATTERN.findall(final)
    if not matches:
        return None
    value = matches[-1].replace(",", "")
    try:
        number = float(value)
    except ValueError:
        return None
    return str(int(number)) if number.is_integer() else format(number, ".15g")


def parse_tool_calls(text):
    """Parse JSON or Python-literal tool calls into BFCL's canonical AST shape."""
    candidates = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL) or [text.strip()]
    calls = []
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(candidate)
            except (SyntaxError, ValueError):
                continue
        values = value if isinstance(value, list) else [value]
        for item in values:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("function", {}).get("name")
            arguments = item.get("arguments") or item.get("function", {}).get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(name, str) and isinstance(arguments, dict):
                calls.append({name: arguments})
    return calls


def minimal_ast_score(functions, possible_answers, text):
    """Score one simple BFCL answer when the pinned official checker cannot run."""
    calls = parse_tool_calls(text)
    if not possible_answers:
        return not calls
    if len(calls) != 1:
        return False
    call = calls[0]
    name, arguments = next(iter(call.items()))
    descriptions = {function["name"]: function for function in functions}
    if name not in descriptions:
        return False
    expected = possible_answers[0].get(name)
    if expected is None or set(arguments) != set(expected):
        return False
    return all(arguments[key] in values for key, values in expected.items())


def official_bfcl_score(functions, possible_answers, text):
    """Return the pinned BFCL AST decision, or None when its checker is unusable."""
    if not possible_answers:
        return not parse_tool_calls(text)
    try:
        checker = importlib.import_module("bfcl_eval.eval_checker.ast_eval.ast_checker")
        enums = importlib.import_module("bfcl_eval.constants.enums")
        result = checker.ast_checker(
            functions,
            parse_tool_calls(text),
            possible_answers,
            enums.Language.PYTHON,
            "simple",
            BASE_MODEL,
        )
    except (ImportError, KeyError, TypeError, ValueError):
        return None
    return bool(result["valid"])


def paired_result(model_correct, base_correct):
    """Return the shared paired statistics with the G1 field names."""
    rows = [{"answer": True} for _ in model_correct]
    result = compare_predictions(rows, model_correct, base_correct)
    return {
        "total": result["total"],
        "model_acc": result["model_accuracy"],
        "base_acc": result["base_accuracy"],
        "paired_difference": result["accuracy_difference"],
        "paired_difference_ci95": result["accuracy_difference_ci95"],
        "ci_method": result["ci_method"],
        "mcnemar_two_sided_p": result["mcnemar_two_sided_p"],
        "gains": result["gains"],
        "losses": result["losses"],
    }


def _load_jsonl(repo_id, revision, filename):
    path = hf_hub_download(repo_id, filename=filename, revision=revision, repo_type="dataset")
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def load_tasks(dataset_loader=None):
    """Load pinned public tasks and select only the committed samples."""
    if dataset_loader is None:
        dataset_loader = importlib.import_module("datasets").load_dataset
    specification = json.loads(INDICES.read_text())
    ifeval = _load_jsonl(IFEVAL_DATASET, IFEVAL_REVISION, "ifeval_input_data.jsonl")
    gsm = dataset_loader(GSM8K_DATASET, "main", split="test", revision=GSM8K_REVISION)
    simple = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "BFCL_v3_simple.json")
    simple_answers = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "possible_answer/BFCL_v3_simple.json")
    irrelevant = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "BFCL_v3_irrelevance.json")
    populations = {"gsm8k": gsm, "bfcl_simple": simple, "bfcl_irrelevance": irrelevant}
    for name, rows in populations.items():
        if len(rows) != specification[name]["population"]:
            raise ValueError(f"pinned {name} population differs from the committed specification")
    answer_by_id = {row["id"]: row["ground_truth"] for row in simple_answers}
    return {
        "ifeval": ifeval,
        "gsm8k": [gsm[index] for index in specification["gsm8k"]["indices"]],
        "bfcl_simple": [
            {**simple[index], "ground_truth": answer_by_id[simple[index]["id"]]}
            for index in specification["bfcl_simple"]["indices"]
        ],
        "bfcl_irrelevance": [irrelevant[index] for index in specification["bfcl_irrelevance"]["indices"]],
    }


def _messages(task, row):
    if task == "ifeval":
        return [{"role": "user", "content": row["prompt"]}]
    if task == "gsm8k":
        return [{"role": "user", "content": row["question"] + "\nShow your work, then give the final answer."}]
    return row["question"][0]


def generate_tasks(model_id, revision, tasks):
    """Generate all task responses greedily from one frozen checkpoint."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype="auto", device_map="auto")
    model.eval()
    outputs = {}
    for task, rows in tasks.items():
        outputs[task] = []
        for offset in range(0, len(rows), BATCH_SIZE):
            rendered = []
            for row in rows[offset : offset + BATCH_SIZE]:
                options = {"add_generation_prompt": True, "tokenize": False}
                if task.startswith("bfcl"):
                    options["tools"] = [
                        {"type": "function", "function": function} for function in row["function"]
                    ]
                rendered.append(tokenizer.apply_chat_template(_messages(task, row), **options))
            encoded = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=False, max_new_tokens=1024 if task == "ifeval" else 512)
            outputs[task].extend(
                tokenizer.batch_decode(generated[:, encoded.input_ids.shape[1] :], skip_special_tokens=True)
            )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def score_tasks(tasks, model_outputs, base_outputs):
    """Score shared outputs with official IFEval and BFCL when available."""
    ifeval_utils = importlib.import_module("lm_eval.tasks.ifeval.utils")
    scored = {}
    for mode, key in (("strict", "prompt_level_strict_acc"), ("loose", "prompt_level_loose_acc")):
        model = [bool(ifeval_utils.process_results(row, [out])[key]) for row, out in zip(tasks["ifeval"], model_outputs["ifeval"], strict=True)]
        base = [bool(ifeval_utils.process_results(row, [out])[key]) for row, out in zip(tasks["ifeval"], base_outputs["ifeval"], strict=True)]
        scored[f"ifeval_{mode}"] = paired_result(model, base)
        scored[f"ifeval_{mode}"]["scorer_fidelity"] = "official lm-eval IFEval process_results"
    references = [extract_gsm8k_answer(row["answer"]) for row in tasks["gsm8k"]]
    model = [extract_gsm8k_answer(out) == ref for out, ref in zip(model_outputs["gsm8k"], references, strict=True)]
    base = [extract_gsm8k_answer(out) == ref for out, ref in zip(base_outputs["gsm8k"], references, strict=True)]
    scored["gsm8k_200"] = paired_result(model, base)
    scored["gsm8k_200"]["scorer_fidelity"] = "standard ####-or-last-number exact match"
    combined_model = []
    combined_base = []
    official = True
    for category in ("bfcl_simple", "bfcl_irrelevance"):
        category_model = []
        category_base = []
        for row, model_text, base_text in zip(tasks[category], model_outputs[category], base_outputs[category], strict=True):
            answers = row.get("ground_truth", [])
            model_score = official_bfcl_score(row["function"], answers, model_text)
            base_score = official_bfcl_score(row["function"], answers, base_text)
            if model_score is None or base_score is None:
                official = False
                model_score = minimal_ast_score(row["function"], answers, model_text)
                base_score = minimal_ast_score(row["function"], answers, base_text)
            category_model.append(model_score)
            category_base.append(base_score)
        scored[category] = paired_result(category_model, category_base)
        combined_model.extend(category_model)
        combined_base.extend(category_base)
    scored["bfcl"] = paired_result(combined_model, combined_base)
    fidelity = "official bfcl-eval AST for simple; exact no-call decision for irrelevance" if official else "documented minimal AST fallback; not full official BFCL"
    for name in ("bfcl_simple", "bfcl_irrelevance", "bfcl"):
        scored[name]["scorer_fidelity"] = fidelity
    return scored


def package_versions():
    """Record the packages that determine generation and scoring."""
    names = ("torch", "transformers", "datasets", "huggingface-hub", "lm-eval", "langdetect", "bfcl-eval")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tasks = load_tasks()
    model_outputs = generate_tasks(MODEL, MODEL_REVISION, tasks)
    base_outputs = generate_tasks(BASE_MODEL, BASE_REVISION, tasks)
    result = {
        "models": {"model": {"id": MODEL, "revision": MODEL_REVISION}, "base": {"id": BASE_MODEL, "revision": BASE_REVISION}},
        "datasets": {
            "ifeval": {"id": IFEVAL_DATASET, "revision": IFEVAL_REVISION, "indices": list(range(541))},
            "gsm8k": {"id": GSM8K_DATASET, "revision": GSM8K_REVISION, "config": "main", "split": "test"},
            "bfcl": {"id": BFCL_DATASET, "revision": BFCL_REVISION, "categories": ["simple", "irrelevance"]},
        },
        "indices": json.loads(INDICES.read_text()),
        "indices_sha256": file_sha256(INDICES),
        "packages": package_versions(),
        "decoding": {
            "do_sample": False,
            "batch_size": BATCH_SIZE,
            "ifeval_max_new_tokens": 1024,
            "other_max_new_tokens": 512,
        },
        "results": score_tasks(tasks, model_outputs, base_outputs),
    }
    write_result(args.output, result)


if __name__ == "__main__":
    main()
