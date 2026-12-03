"""Paired MMLU letter-likelihood scoring and non-inferiority statistics."""

import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHOICES = "ABCD"
BOOTSTRAP_SEED = 20_261_205
BOOTSTRAP_SAMPLES = 10_000
NON_INFERIORITY_MARGIN = 0.03


def _prompt(row):
    choices = "\n".join(f"{letter}. {value}" for letter, value in zip(CHOICES, row["choices"], strict=True))
    return f"{row['question']}\n\n{choices}\n\nAnswer with only A, B, C, or D."


def _letter_scores(model, tokenizer, row):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": _prompt(row)}],
        add_generation_prompt=True,
        tokenize=False,
    )
    prompt_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
    candidate_ids = []
    for letter in CHOICES:
        full_ids = tokenizer(rendered + letter, add_special_tokens=False)["input_ids"]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            raise ValueError("MMLU answer changes the tokenized chat-template prefix")
        candidate_ids.append(full_ids[len(prompt_ids) :])
    if any(not values for values in candidate_ids):
        raise ValueError("tokenizer produced an empty MMLU answer candidate")
    sequences = [prompt_ids + values for values in candidate_ids]
    width = max(map(len, sequences))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    input_ids = torch.full((len(CHOICES), width), pad_id, dtype=torch.long, device=model.device)
    attention_mask = torch.zeros_like(input_ids)
    for index, sequence in enumerate(sequences):
        input_ids[index, : len(sequence)] = torch.tensor(sequence, device=model.device)
        attention_mask[index, : len(sequence)] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    scores = []
    for index, values in enumerate(candidate_ids):
        score = 0.0
        for offset, token_id in enumerate(values):
            position = len(prompt_ids) + offset - 1
            score += torch.log_softmax(logits[index, position], dim=-1)[token_id].item()
        scores.append(score)
    return scores


def score_rows(model, tokenizer, rows):
    """Return one deterministic A-D likelihood prediction for every MMLU row."""
    predictions = []
    for row in rows:
        scores = _letter_scores(model, tokenizer, row)
        predictions.append(max(range(len(CHOICES)), key=scores.__getitem__))
    return predictions


def load_and_score(model_id, revision, rows):
    """Load one frozen checkpoint, score the shared rows, and release its GPU memory."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()
    predictions = score_rows(model, tokenizer, rows)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predictions


def _mcnemar_two_sided_exact(gains, losses):
    discordant = gains + losses
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, value) for value in range(min(gains, losses) + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def _bootstrap_interval(differences):
    rng = random.Random(BOOTSTRAP_SEED)
    size = len(differences)
    estimates = sorted(
        sum(differences[rng.randrange(size)] for _ in range(size)) / size for _ in range(BOOTSTRAP_SAMPLES)
    )
    return [estimates[int(0.025 * BOOTSTRAP_SAMPLES)], estimates[int(0.975 * BOOTSTRAP_SAMPLES)]]


def compare_predictions(rows, model_predictions, base_predictions):
    """Return paired accuracy, uncertainty, and the pre-registered verdict."""
    if len(rows) != len(model_predictions) or len(rows) != len(base_predictions) or not rows:
        raise ValueError("MMLU rows and predictions must have one equal nonzero length")
    answers = [int(row["answer"]) for row in rows]
    model_correct = [prediction == answer for prediction, answer in zip(model_predictions, answers, strict=True)]
    base_correct = [prediction == answer for prediction, answer in zip(base_predictions, answers, strict=True)]
    differences = [int(model) - int(base) for model, base in zip(model_correct, base_correct, strict=True)]
    gains = differences.count(1)
    losses = differences.count(-1)
    difference = sum(differences) / len(differences)
    return {
        "total": len(rows),
        "model_correct": sum(model_correct),
        "base_correct": sum(base_correct),
        "model_accuracy": sum(model_correct) / len(rows),
        "base_accuracy": sum(base_correct) / len(rows),
        "accuracy_difference": difference,
        "accuracy_difference_ci95": _bootstrap_interval(differences),
        "ci_method": f"paired bootstrap, {BOOTSTRAP_SAMPLES} resamples, seed {BOOTSTRAP_SEED}",
        "gains": gains,
        "losses": losses,
        "mcnemar_two_sided_p": _mcnemar_two_sided_exact(gains, losses),
        "non_inferiority_margin": NON_INFERIORITY_MARGIN,
        "non_inferior": difference >= -NON_INFERIORITY_MARGIN,
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_result(path, result):
    Path(path).write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
