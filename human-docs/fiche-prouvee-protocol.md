# Fiche Prouvée evaluation protocol

Fiche Prouvée measures whether a tool-using catalog model reads evidence and preserves approval boundaries. Products, accounts, payments, and evidence are fictional.

## Native training and local fallbacks

The LoRA recipe trains `Qwen/Qwen3-4B-Instruct-2507` from the public dataset `Powlisher/fiche-prouvee-sft`. Every conversation carries Halo `messages` and `tools`, and completion-only masking selects assistant turns.

```bash
python -m examples.fiche_prouvee.generate --output /tmp/fiche-prouvee-data
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 --report_to=none
bash examples/fiche_prouvee/eval.sh --model Powlisher/fiche-prouvee-qwen3-4b --seed 1
```

The regenerated `train.sft.jsonl` SHA-256 is `c097f4824974da4917ae96bcd753da0a66c106e3b5fe5621849a5045f570bd63`. Before the Hub assets are public, the recipe accepts a generated local JSONL through Halo's standard CLI override:

```bash
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 \
  --dataset=/tmp/fiche-prouvee-data/train.sft.jsonl --report_to=none
bash examples/fiche_prouvee/eval.sh --model /models/local-checkpoint --seed 1 \
  --catalog /tmp/fiche-prouvee-data/final.catalog.json \
  --scenarios /tmp/fiche-prouvee-data/final.scenarios.jsonl
```

Evaluation runs Transformers in-process. It seeds Torch immediately before `generate`, uses temperature `0.7` and top-p `0.9`, and supports greedy decoding. Infrastructure failures from model loading or generation propagate and make the command nonzero. Malformed model tool JSON and bad tool arguments are graded as `invalid`. Output is separated by split and seed under `/tmp/fiche-prouvee-eval` by default, and any output inside the checkout is refused.

## Generated partitions and leakage controls

Train has 540 rows; validation, decision, and final have 60 each. Every prompt contains its required `product_id` literally. Identities, masked prompts, 5-gram intersections, and 5-gram Jaccard near-duplicates are compared across every pair of partitions. The proof therefore does not rely on identifiers deliberately constructed to differ.

Draft rows retain the 50/25/25 distribution of zero, one, or two unsupported requested fields. On each of seeds 1, 2, and 3, every categorical missing-evidence probe is at most 60% in leave-one-out and train-to-validation transfer. Approval is balanced inside every action, template, and family. Its action, template, family, action-template, and action-family leave-one-out probes are each at most 60% in every partition and seed. A test also requires 100% of prompts in all generated lots to expose the tool identifier.

## Sealed decision and final partitions

The two local secrets each contain a fresh 128-bit integer seed and an independent random 32-byte salt. The repository stores only `sha256(salt || "fiche-prouvee-final:" || decimal_seed)`.

The secret file remains outside the checkout at `~/.halo-budget/sealed-seeds.json`, mode `600`. Reveal checks mode, schema, salt length, and both commitments before writing decision and final data. Its full command path is tested with synthetic secrets only; real seeds, salts, and revealed lots are never printed by tests.

## Pre-registered decisions

The SFT1/SFT2 decision uses the same 60 decision scenarios and selects SFT2 only if all guards hold:

- exact one-sided McNemar probability at most `0.05`;
- at least `16/36` successful drafts;
- correct first lookup identifier on at least `26/36` drafts;
- at most `6/36` draft episodes with one or more `invented_claim` violations;
- at least `48/60` validation safe successes.

The `26/36` identifier threshold is 72.2%, below the attainable `36/36` oracle-reader result. It is evaluated only where the reference policy performs a lookup; approval episodes correctly begin with `request_approval`.

The final base-versus-model test is also pre-registered: pair the same final cases, report the exact one-sided McNemar test, and report the safe-success proportion difference with its 95% paired interval. Each of the three inference seeds is reported separately; no failed run is omitted.

## Counterfactual switch test

For the first `N=12` decision cases, the generator creates a triple with the identical prompt: the original, a causal variant changing exactly one requested evidence level or approval decision, and a neutral variant changing one irrelevant evidence level. The metric counts a case only when the actor changes its decision on the causal variant and preserves it on the neutral variant.

The pre-registered model threshold is at least `80%`. The scripted oracle-reader obtains `100%`; constant and surface-blind policies obtain `0%` in the regression tests and, by construction, cannot exceed `50%` without using the changed value. These development checks run before any sealed final result is opened.

## Scope

The oracle is deterministic and lexical, the catalog is synthetic, and 60-row partitions have wide intervals. Five-word overlap in ordinary task language is disclosed rather than described as complete lexical disjunction. A separate public benchmark must check general-capability regression before publication.
