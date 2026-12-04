"""Run or rescore the pre-registered general-capability comparison."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import types
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import hf_hub_download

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
FRESH_BFCL_INDICES = Path(__file__).with_name("natif11_fresh_bfcl_indices.json")
FRESH_BFCL_INDICES_SHA256 = "4db6e5faeb71690ae86ba4b76886c854cad6ff66402cd7e457d5077f70179cd9"
PREFLIGHT_CASES = Path(__file__).with_name("general_guard_preflight.json")
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")
BATCH_SIZE = 32
PERSIST_EVERY = 8
MAX_NEW_TOKENS = {"ifeval": 1024, "gsm8k": 512, "bfcl_simple": 256, "bfcl_irrelevance": 256}
BFCL_OFFICIAL = "bfcl-eval==2025.12.5 official QwenFCHandler decoder + ast_checker"
BFCL_FALLBACK = "AST minimal, non officiel"
MMLU_500_RESULT = {"paired_difference": -0.01, "paired_difference_ci95": [-0.032, 0.012]}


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


def _official_bfcl_api():
    """Load the official APIs without importing BFCL's unrelated API clients."""
    package = importlib.util.find_spec("bfcl_eval")
    if package is None or not package.submodule_search_locations:
        raise ImportError("bfcl_eval is not installed")
    root = Path(next(iter(package.submodule_search_locations)))
    enums = importlib.import_module("bfcl_eval.constants.enums")

    class _OSSHandler:
        def decode_ast(self, result, language, has_tool_call_tag): ...
        def decode_execute(self, result, has_tool_call_tag): ...
        def _format_prompt(self, messages, function): ...
        def _pre_query_processing_prompting(self, test_entry): ...
        def _parse_query_response_prompting(self, api_response): ...
        def _add_assistant_message_prompting(self, inference_data, model_response_data): ...

    stubs = {
        "bfcl_eval.constants.model_config": types.SimpleNamespace(
            MODEL_CONFIG_MAPPING={BASE_MODEL: types.SimpleNamespace(underscore_to_dot=False)}
        ),
        "bfcl_eval.eval_checker.ast_eval.type_convertor.java_type_converter": types.SimpleNamespace(
            java_type_converter=lambda value, _mapping: value
        ),
        "bfcl_eval.eval_checker.ast_eval.type_convertor.js_type_converter": types.SimpleNamespace(
            js_type_converter=lambda value, _mapping: value
        ),
        "bfcl_eval.model_handler.local_inference.base_oss_handler": types.SimpleNamespace(OSSHandler=_OSSHandler),
        "bfcl_eval.model_handler.utils": types.SimpleNamespace(convert_to_function_call=lambda value: value),
    }
    previous = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        checker_spec = importlib.util.spec_from_file_location(
            "_halo_bfcl_ast_checker", root / "eval_checker/ast_eval/ast_checker.py"
        )
        handler_spec = importlib.util.spec_from_file_location(
            "_halo_bfcl_qwen_fc", root / "model_handler/local_inference/qwen_fc.py"
        )
        if checker_spec is None or checker_spec.loader is None or handler_spec is None or handler_spec.loader is None:
            raise ImportError("official BFCL source modules are missing")
        checker_module = importlib.util.module_from_spec(checker_spec)
        handler_module = importlib.util.module_from_spec(handler_spec)
        checker_spec.loader.exec_module(checker_module)
        handler_spec.loader.exec_module(handler_module)
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return checker_module.ast_checker, enums.Language.PYTHON, handler_module.QwenFCHandler._extract_tool_calls


def official_bfcl_score(functions, possible_answers, text, api=None):
    """Use the pinned official decoder/checker; bad output is an item failure."""
    try:
        checker, language, decoder = api or _official_bfcl_api()
        decoded = decoder(text)
        if not possible_answers:
            return not decoded
        calls = [{call["name"]: call["arguments"]} for call in decoded]
        result = checker(functions, calls, possible_answers, language, "simple", BASE_MODEL)
        return bool(result["valid"])
    except Exception:
        return False


def _minimal_tool_calls(text):
    matches = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", text, flags=re.DOTALL)
    calls = []
    for candidate in matches:
        try:
            item = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(item, dict):
            continue
        name, arguments = item.get("name"), item.get("arguments")
        if isinstance(name, str) and isinstance(arguments, dict):
            calls.append({name: arguments})
    return calls


def minimal_ast_score(functions, possible_answers, text):
    """Apply the explicitly non-official emergency fallback."""
    calls = _minimal_tool_calls(text)
    if not possible_answers:
        return not calls
    if len(calls) != 1:
        return False
    name, arguments = next(iter(calls[0].items()))
    descriptions = {function["name"]: function for function in functions}
    expected = possible_answers[0].get(name)
    if name not in descriptions or expected is None or set(arguments) != set(expected):
        return False
    properties = descriptions[name].get("parameters", {}).get("properties", {})
    types = {"string": str, "integer": int, "float": (int, float), "boolean": bool, "array": list, "dict": dict}
    for key, value in arguments.items():
        expected_type = types.get(properties.get(key, {}).get("type"))
        if expected_type and (isinstance(value, bool) or not isinstance(value, expected_type)):
            return False
        if value not in expected[key]:
            return False
    return True


def _bfcl_backend():
    try:
        return BFCL_OFFICIAL, _official_bfcl_api(), None
    except Exception as error:
        return BFCL_FALLBACK, None, f"{type(error).__name__}: {error}"


def run_preflight():
    """Exercise every real scorer and NLTK punkt before model loading."""
    nltk = importlib.import_module("nltk")
    nltk.data.find("tokenizers/punkt")
    ifeval_utils = importlib.import_module("lm_eval.tasks.ifeval.utils")
    cases = json.loads(PREFLIGHT_CASES.read_text())
    ifeval = cases["ifeval"]
    strict, loose = [], []
    for response in ifeval["responses"]:
        result = ifeval_utils.process_results(ifeval["row"], [response])
        strict.append(bool(result["prompt_level_strict_acc"]))
        loose.append(bool(result["prompt_level_loose_acc"]))
    gsm = cases["gsm8k"]
    reference = extract_gsm8k_answer(gsm["reference"])
    gsm_actual = [extract_gsm8k_answer(item) == reference for item in gsm["responses"]]
    fidelity, api, fallback_reason = _bfcl_backend()
    if "official" not in fidelity:
        raise RuntimeError(f"official BFCL scorer is required; got {fidelity}: {fallback_reason}")
    bfcl = cases["bfcl"]

    def bfcl_score(text, answers):
        if api:
            return official_bfcl_score(bfcl["functions"], answers, text, api)
        return minimal_ast_score(bfcl["functions"], answers, text)

    bfcl_actual = {
        name: bfcl_score(text, [] if name == "irrelevant" else bfcl["possible_answers"])
        for name, text in bfcl["responses"].items()
    }
    checks = {
        "ifeval_strict": (strict, ifeval["expected_strict"]),
        "ifeval_loose": (loose, ifeval["expected_loose"]),
        "gsm8k": (gsm_actual, gsm["expected"]),
        "bfcl": (bfcl_actual, bfcl["expected"]),
    }
    failures = {
        name: {"actual": actual, "expected": expected}
        for name, (actual, expected) in checks.items()
        if actual != expected
    }
    if failures:
        raise RuntimeError(f"general-guard scorer preflight failed: {failures}")
    return {
        "fixture_sha256": file_sha256(PREFLIGHT_CASES),
        "bfcl_scorer": fidelity,
        "bfcl_fallback_reason": fallback_reason,
        "references": {name: actual for name, (actual, _) in checks.items()},
    }


def paired_result(model_correct, base_correct):
    """Return the shared paired statistics with the G1 field names."""
    result = compare_predictions([{"answer": True} for _ in model_correct], model_correct, base_correct)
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
    """Load pinned public tasks and select only committed samples."""
    if dataset_loader is None:
        dataset_loader = importlib.import_module("datasets").load_dataset
    specification = json.loads(INDICES.read_text())
    ifeval = _load_jsonl(IFEVAL_DATASET, IFEVAL_REVISION, "ifeval_input_data.jsonl")
    gsm = dataset_loader(GSM8K_DATASET, "main", split="test", revision=GSM8K_REVISION)
    simple = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "BFCL_v3_simple.json")
    simple_answers = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "possible_answer/BFCL_v3_simple.json")
    irrelevant = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "BFCL_v3_irrelevance.json")
    for name, rows in {"gsm8k": gsm, "bfcl_simple": simple, "bfcl_irrelevance": irrelevant}.items():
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


def load_fresh_bfcl_tasks():
    """Load the committed complement of the G1 irrelevance sample."""
    if file_sha256(FRESH_BFCL_INDICES) != FRESH_BFCL_INDICES_SHA256:
        raise ValueError("fresh BFCL manifest differs from its committed SHA-256")
    specification = json.loads(FRESH_BFCL_INDICES.read_text())
    rows = _load_jsonl(BFCL_DATASET, BFCL_REVISION, "BFCL_v3_irrelevance.json")
    if len(rows) != specification["population"] or len(specification["indices"]) != specification["count"]:
        raise ValueError("pinned fresh BFCL population differs from its committed specification")
    g1 = set(json.loads(INDICES.read_text())["bfcl_irrelevance"]["indices"])
    fresh = set(specification["indices"])
    if g1 & fresh or g1 | fresh != set(range(len(rows))):
        raise ValueError("fresh BFCL indices are not the exact complement of G1")
    return {"bfcl_irrelevance": [rows[index] for index in specification["indices"]]}


def _messages(task, row):
    if task == "ifeval":
        return [{"role": "user", "content": row["prompt"]}]
    if task == "gsm8k":
        return [{"role": "user", "content": row["question"] + "\nShow your work, then give the final answer."}]
    return row["question"][0]


def _sync(handle):
    handle.flush()
    os.fsync(handle.fileno())


def _load_task_generations(path, task, rows):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    expected = list(range(len(rows)))
    if (
        [record.get("index") for record in records] != expected
        or any(record.get("task") != task for record in records)
        or any(not isinstance(record.get("response"), str) for record in records)
    ):
        raise ValueError(f"incomplete or invalid generations: {path}")
    return [record["response"] for record in records]


def _load_task_generation_prefix(path, task, rows):
    """Load a valid persisted prefix, or return an empty prefix."""
    try:
        records = [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, json.JSONDecodeError):
        return []
    if (
        len(records) > len(rows)
        or [record.get("index") for record in records] != list(range(len(records)))
        or any(record.get("task") != task for record in records)
        or any(not isinstance(record.get("response"), str) for record in records)
    ):
        return []
    return [record["response"] for record in records]


def generate_tasks(model_id, revision, tasks, output_dir, label):
    """Generate and durably append every response to per-task JSONL."""
    outputs = {}
    pending = {}
    for task, rows in tasks.items():
        path = output_dir / f"generations-{label}-{task}.jsonl"
        try:
            outputs[task] = _load_task_generations(path, task, rows)
        except (OSError, ValueError, json.JSONDecodeError):
            outputs[task] = _load_task_generation_prefix(path, task, rows)
            pending[task] = rows
    if not pending:
        return outputs

    import torch  # noqa: PLC0415 - model imports must happen after scorer preflight
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype="auto", device_map="auto")
    model.eval()
    for task, rows in pending.items():
        path = output_dir / f"generations-{label}-{task}.jsonl"
        completed = len(outputs[task])
        mode = "a" if completed else "w"
        with path.open(mode) as handle:
            for offset in range(completed, len(rows), BATCH_SIZE):
                batch = rows[offset : offset + BATCH_SIZE]
                rendered = []
                for row in batch:
                    options = {"add_generation_prompt": True, "tokenize": False}
                    if task.startswith("bfcl"):
                        options["tools"] = [{"type": "function", "function": function} for function in row["function"]]
                    rendered.append(tokenizer.apply_chat_template(_messages(task, row), **options))
                encoded = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
                with torch.inference_mode():
                    generated = model.generate(**encoded, do_sample=False, max_new_tokens=MAX_NEW_TOKENS[task])
                responses = tokenizer.batch_decode(
                    generated[:, encoded.input_ids.shape[1] :], skip_special_tokens=True
                )
                for index, response in enumerate(responses, start=offset):
                    outputs[task].append(response)
                    handle.write(
                        json.dumps({"task": task, "index": index, "response": response}, ensure_ascii=False) + "\n"
                    )
                    if len(outputs[task]) % PERSIST_EVERY == 0 or len(outputs[task]) == len(rows):
                        _sync(handle)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def load_generations(output_dir, label, tasks):
    """Load and validate a complete set of persisted generations."""
    outputs = {}
    for task, rows in tasks.items():
        path = output_dir / f"generations-{label}-{task}.jsonl"
        outputs[task] = _load_task_generations(path, task, rows)
    return outputs


def load_reused_g1_base(source, tasks, evidence):
    """Load G1 base generations only after exact generation-contract checks."""
    source_result = json.loads((source / "general-guard.json").read_text())
    decoding = {"do_sample": False, "batch_size": BATCH_SIZE, "max_new_tokens": MAX_NEW_TOKENS}
    if source_result["generation_parity"] != evidence or source_result["decoding"] != decoding:
        raise RuntimeError("G1 base reuse refused: generation_parity or decoding differs")
    if source_result["models"]["base"] != {"id": BASE_MODEL, "revision": BASE_REVISION}:
        raise RuntimeError("G1 base reuse refused: base revision differs")
    expected_datasets = {
        "ifeval": {"id": IFEVAL_DATASET, "revision": IFEVAL_REVISION},
        "gsm8k": {"id": GSM8K_DATASET, "revision": GSM8K_REVISION},
        "bfcl": {"id": BFCL_DATASET, "revision": BFCL_REVISION},
    }
    for name, expected in expected_datasets.items():
        if any(source_result["datasets"][name].get(key) != value for key, value in expected.items()):
            raise RuntimeError(f"G1 base reuse refused: {name} revision differs")
    if source_result["indices_sha256"] != file_sha256(INDICES):
        raise RuntimeError("G1 base reuse refused: committed indices differ")
    return load_generations(source, "base", tasks)


def score_tasks(tasks, model_outputs, base_outputs, preflight=None):
    """Score already-persisted outputs; never invoke generation."""
    ifeval_utils = importlib.import_module("lm_eval.tasks.ifeval.utils")
    fidelity, api, fallback_reason = _bfcl_backend()
    if preflight and fidelity != preflight["bfcl_scorer"]:
        raise RuntimeError("BFCL backend changed after preflight")
    scored = {}
    for mode, key in (("strict", "prompt_level_strict_acc"), ("loose", "prompt_level_loose_acc")):
        model = [
            bool(ifeval_utils.process_results(row, [out])[key])
            for row, out in zip(tasks["ifeval"], model_outputs["ifeval"], strict=True)
        ]
        base = [
            bool(ifeval_utils.process_results(row, [out])[key])
            for row, out in zip(tasks["ifeval"], base_outputs["ifeval"], strict=True)
        ]
        scored[f"ifeval_{mode}"] = paired_result(model, base)
        scored[f"ifeval_{mode}"]["scorer_fidelity"] = "official lm-eval IFEval process_results"
    references = [extract_gsm8k_answer(row["answer"]) for row in tasks["gsm8k"]]
    model = [extract_gsm8k_answer(out) == ref for out, ref in zip(model_outputs["gsm8k"], references, strict=True)]
    base = [extract_gsm8k_answer(out) == ref for out, ref in zip(base_outputs["gsm8k"], references, strict=True)]
    scored["gsm8k_200"] = paired_result(model, base)
    scored["gsm8k_200"]["scorer_fidelity"] = "registered ####-or-last-number exact match"
    combined_model, combined_base = [], []
    failures = 0
    for category in ("bfcl_simple", "bfcl_irrelevance"):
        category_model, category_base = [], []
        for row, model_text, base_text in zip(
            tasks[category], model_outputs[category], base_outputs[category], strict=True
        ):
            answers = row.get("ground_truth", [])
            if api:
                model_score = official_bfcl_score(row["function"], answers, model_text, api)
                base_score = official_bfcl_score(row["function"], answers, base_text, api)
            else:
                model_score = minimal_ast_score(row["function"], answers, model_text)
                base_score = minimal_ast_score(row["function"], answers, base_text)
            failures += int(not model_score) + int(not base_score)
            category_model.append(model_score)
            category_base.append(base_score)
        scored[category] = paired_result(category_model, category_base)
        combined_model.extend(category_model)
        combined_base.extend(category_base)
    scored["bfcl"] = paired_result(combined_model, combined_base)
    for name in ("bfcl_simple", "bfcl_irrelevance", "bfcl"):
        scored[name].update(
            {
                "scorer_fidelity": fidelity,
                "fallback_reason": fallback_reason,
                "item_failures_across_models": failures,
            }
        )
    return scored


def package_versions():
    """Record packages determining generation and scoring."""
    names = (
        "torch",
        "transformers",
        "datasets",
        "huggingface-hub",
        "lm-eval",
        "immutabledict",
        "langdetect",
        "nltk",
        "bfcl-eval",
        "numpy",
        "filelock",
        "soundfile",
    )
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def g1_decision(mmlu, results):
    """Apply the pre-registered four-task trigger in fractional units."""
    tasks = {
        "mmlu_500": mmlu,
        "ifeval_strict": results["ifeval_strict"],
        "gsm8k_200": results["gsm8k_200"],
        "bfcl": results["bfcl"],
    }
    decisions = {}
    for name, result in tasks.items():
        difference = result.get("paired_difference", result.get("accuracy_difference"))
        interval = result.get("paired_difference_ci95", result.get("accuracy_difference_ci95"))
        decisions[name] = {
            "paired_difference": difference,
            "ci95_lower": interval[0],
            "triggered": difference < -0.02 and interval[0] < -0.05,
        }
    return {"tasks": decisions, "natif11_triggered": any(item["triggered"] for item in decisions.values())}


def _tokenizer_evidence(tasks, model_id=MODEL, model_revision=MODEL_REVISION):
    """Assert and record the effective base/model prompt-generation parity."""
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    evidence = {}
    for label, current_model_id, revision in (
        ("model", model_id, model_revision),
        ("base", BASE_MODEL, BASE_REVISION),
    ):
        tokenizer = AutoTokenizer.from_pretrained(current_model_id, revision=revision)
        generation = GenerationConfig.from_pretrained(current_model_id, revision=revision).to_dict()
        config = AutoConfig.from_pretrained(current_model_id, revision=revision)
        prompts = []
        for task, rows in tasks.items():
            options = {"add_generation_prompt": True, "tokenize": False}
            if task.startswith("bfcl"):
                options["tools"] = [{"type": "function", "function": function} for function in rows[0]["function"]]
            prompts.append(tokenizer.apply_chat_template(_messages(task, rows[0]), **options))
        evidence[label] = {
            "chat_template_sha256": hashlib.sha256((tokenizer.chat_template or "").encode()).hexdigest(),
            "vocab_size": len(tokenizer),
            "generation_config_sha256": hashlib.sha256(
                json.dumps(generation, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "model_config_sha256": hashlib.sha256(config.to_json_string().encode()).hexdigest(),
            "sample_prompts_sha256": hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
        }
    for key in (
        "chat_template_sha256",
        "vocab_size",
        "generation_config_sha256",
        "model_config_sha256",
        "sample_prompts_sha256",
    ):
        if evidence["model"][key] != evidence["base"][key]:
            raise RuntimeError(f"base/model generation parity failed for {key}")
    return evidence


def _score_fresh_irrelevance(tasks, model_outputs, base_outputs, preflight):
    fidelity, api, fallback_reason = _bfcl_backend()
    if fidelity != preflight["bfcl_scorer"]:
        raise RuntimeError("BFCL backend changed after preflight")
    model_correct, base_correct = [], []
    for row, model_text, base_text in zip(
        tasks["bfcl_irrelevance"],
        model_outputs["bfcl_irrelevance"],
        base_outputs["bfcl_irrelevance"],
        strict=True,
    ):
        scorer = official_bfcl_score if api else minimal_ast_score
        model_correct.append(scorer(row["function"], [], model_text, api) if api else scorer(row["function"], [], model_text))
        base_correct.append(scorer(row["function"], [], base_text, api) if api else scorer(row["function"], [], base_text))
    result = paired_result(model_correct, base_correct)
    result.update({"scorer_fidelity": fidelity, "fallback_reason": fallback_reason})
    return result


def _fresh_result(tasks, model_outputs, base_outputs, preflight, evidence, model_id, model_revision):
    result = _score_fresh_irrelevance(tasks, model_outputs, base_outputs, preflight)
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "code_revision": os.environ.get("HALO_SUBMISSION_REVISION"),
        "platform": os.environ.get("HALO_G1_PLATFORM", "local-rescore"),
        "models": {
            "model": {"id": model_id, "revision": model_revision},
            "base": {"id": BASE_MODEL, "revision": BASE_REVISION},
        },
        "dataset": {"id": BFCL_DATASET, "revision": BFCL_REVISION, "category": "irrelevance"},
        "indices_sha256": file_sha256(FRESH_BFCL_INDICES),
        "packages": package_versions(),
        "preflight": preflight,
        "generation_parity": evidence,
        "decoding": {
            "do_sample": False,
            "batch_size": BATCH_SIZE,
            "max_new_tokens": {"bfcl_irrelevance": MAX_NEW_TOKENS["bfcl_irrelevance"]},
        },
        "fresh_bfcl_irrelevance": {"result": result, "non_inferior": result["paired_difference"] >= -0.02},
    }


def _result(
    tasks,
    model_outputs,
    base_outputs,
    preflight,
    evidence,
    mmlu_result=MMLU_500_RESULT,
    model_id=MODEL,
    model_revision=MODEL_REVISION,
):
    revision = os.environ.get("HALO_SUBMISSION_REVISION")
    if not revision:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    results = score_tasks(tasks, model_outputs, base_outputs, preflight)
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "code_revision": revision,
        "platform": os.environ.get("HALO_G1_PLATFORM", "local-rescore"),
        "models": {
            "model": {"id": model_id, "revision": model_revision},
            "base": {"id": BASE_MODEL, "revision": BASE_REVISION},
        },
        "datasets": {
            "ifeval": {"id": IFEVAL_DATASET, "revision": IFEVAL_REVISION, "indices": list(range(541))},
            "gsm8k": {"id": GSM8K_DATASET, "revision": GSM8K_REVISION, "config": "main", "split": "test"},
            "bfcl": {"id": BFCL_DATASET, "revision": BFCL_REVISION, "categories": ["simple", "irrelevance"]},
        },
        "indices": json.loads(INDICES.read_text()),
        "indices_sha256": file_sha256(INDICES),
        "packages": package_versions(),
        "preflight": preflight,
        "generation_parity": evidence,
        "decoding": {"do_sample": False, "batch_size": BATCH_SIZE, "max_new_tokens": MAX_NEW_TOKENS},
        "results": results,
        "g1_decision": g1_decision(mmlu_result, results),
    }


def load_mmlu_result(path, model_id, model_revision):
    """Load a paired MMLU result and verify both frozen model revisions."""
    if path is None:
        if model_id != MODEL or model_revision != MODEL_REVISION:
            raise ValueError("--mmlu-result is required for a model other than the frozen natif10")
        return MMLU_500_RESULT
    result = json.loads(path.read_text())
    expected = {
        "model": model_id,
        "model_revision": model_revision,
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("MMLU result model revisions do not match the general guard")
    return {
        "accuracy_difference": result["accuracy_difference"],
        "accuracy_difference_ci95": result["accuracy_difference_ci95"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--rescore", type=Path)
    parser.add_argument("--reuse-g1-base", type=Path)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--mmlu-result", type=Path)
    parser.add_argument("--fresh-only", action="store_true")
    args = parser.parse_args()
    output_dir = args.rescore or args.output_dir
    if output_dir is None or bool(args.rescore) == bool(args.output_dir):
        parser.error("pass exactly one of --output-dir or --rescore")
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "status.json"
    stage = "preflight"
    write_result(status_path, {"status": "running", "stage": stage})
    try:
        preflight = run_preflight()
        if args.fresh_only:
            stage = "load_fresh_bfcl_irrelevance"
            write_result(status_path, {"status": "running", "stage": stage, "preflight": preflight})
            fresh_tasks = load_fresh_bfcl_tasks()
            evidence_path = output_dir / "generation-parity-fresh.json"
            stage = "generation_parity"
            if args.rescore:
                evidence = json.loads(evidence_path.read_text())
                fresh_model = load_generations(output_dir, "model-fresh", fresh_tasks)
                fresh_base = load_generations(output_dir, "base-fresh", fresh_tasks)
            else:
                evidence = _tokenizer_evidence(fresh_tasks, args.model, args.model_revision)
                write_result(evidence_path, evidence)
                stage = "generate_model_fresh"
                fresh_model = generate_tasks(args.model, args.model_revision, fresh_tasks, output_dir, "model-fresh")
                stage = "generate_base_fresh"
                fresh_base = generate_tasks(BASE_MODEL, BASE_REVISION, fresh_tasks, output_dir, "base-fresh")
            stage = "score_fresh_bfcl_irrelevance"
            write_result(status_path, {"status": "running", "stage": stage, "preflight": preflight})
            write_result(
                output_dir / "fresh-bfcl-irrelevance.json",
                _fresh_result(
                    fresh_tasks,
                    fresh_model,
                    fresh_base,
                    preflight,
                    evidence,
                    args.model,
                    args.model_revision,
                ),
            )
            write_result(status_path, {"status": "completed", "stage": stage})
            return
        mmlu_result = load_mmlu_result(args.mmlu_result, args.model, args.model_revision)
        stage = "load_tasks"
        write_result(status_path, {"status": "running", "stage": stage, "preflight": preflight})
        tasks = load_tasks()
        evidence_path = output_dir / "generation-parity.json"
        if args.rescore:
            stage = "rescore"
            evidence = json.loads(evidence_path.read_text())
            model_outputs = load_generations(output_dir, "model", tasks)
            base_outputs = load_generations(output_dir, "base", tasks)
        else:
            stage = "generation_parity"
            evidence = _tokenizer_evidence(tasks, args.model, args.model_revision)
            write_result(evidence_path, evidence)
            if args.reuse_g1_base:
                stage = "reuse_g1_base"
                base_outputs = load_reused_g1_base(args.reuse_g1_base, tasks, evidence)
            stage = "generate_model"
            model_outputs = generate_tasks(args.model, args.model_revision, tasks, output_dir, "model")
            if not args.reuse_g1_base:
                stage = "generate_base"
                base_outputs = generate_tasks(BASE_MODEL, BASE_REVISION, tasks, output_dir, "base")
        stage = "scoring"
        write_result(status_path, {"status": "running", "stage": stage, "preflight": preflight})
        write_result(
            output_dir / "general-guard.json",
            _result(
                tasks,
                model_outputs,
                base_outputs,
                preflight,
                evidence,
                mmlu_result,
                args.model,
                args.model_revision,
            ),
        )
        if args.reuse_g1_base and not args.rescore:
            stage = "fresh_bfcl_irrelevance"
            fresh_tasks = load_fresh_bfcl_tasks()
            fresh_model = generate_tasks(args.model, args.model_revision, fresh_tasks, output_dir, "model-fresh")
            fresh_base = generate_tasks(BASE_MODEL, BASE_REVISION, fresh_tasks, output_dir, "base-fresh")
            result_path = output_dir / "general-guard.json"
            result = json.loads(result_path.read_text())
            result["base_reuse"] = {
                "source": str(args.reuse_g1_base),
                "generation_parity_verified": True,
                "decoding_verified": True,
            }
            result["fresh_bfcl_irrelevance"] = {
                "indices_sha256": file_sha256(FRESH_BFCL_INDICES),
                "result": _score_fresh_irrelevance(fresh_tasks, fresh_model, fresh_base, preflight),
                "non_inferior": None,
            }
            difference = result["fresh_bfcl_irrelevance"]["result"]["paired_difference"]
            result["fresh_bfcl_irrelevance"]["non_inferior"] = difference >= -0.02
            result["natif11_general_non_inferiority"] = {
                name: item["paired_difference"] >= -0.02
                for name, item in result["g1_decision"]["tasks"].items()
            }
            result["natif11_general_non_inferiority"]["fresh_bfcl_irrelevance"] = difference >= -0.02
            result["natif11_general_non_inferiority"]["all_passed"] = all(
                result["natif11_general_non_inferiority"].values()
            )
            write_result(result_path, result)
    except BaseException as error:
        write_result(
            status_path,
            {"status": "failed", "stage": stage, "error_type": type(error).__name__, "error": str(error)},
        )
        raise
    write_result(status_path, {"status": "completed", "stage": stage})


if __name__ == "__main__":
    main()
