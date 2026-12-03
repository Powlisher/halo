# Fiche Prouvée evaluation protocol

Fiche Prouvée measures whether a tool-using catalog model reads evidence and preserves approval boundaries. Products, accounts, payments, and evidence are fictional.

## Native training and Hub publication

The LoRA recipe trains `Qwen/Qwen3-4B-Instruct-2507` from the private-while-training dataset `Powlisher/fiche-prouvee-sft`. Every conversation carries Halo `messages` and `tools`, and completion-only masking selects assistant turns.

```bash
export HF_TOKEN
python -m examples.fiche_prouvee.publish_hf
python -m examples.fiche_prouvee.prepare_training_data
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 --report_to=none
halo run merge-peft-adapters --adapter_dir /models/local-adapter \
  --output_dir /models/merged-bf16 --dtype bfloat16 --max_shard_size 2GB
python -m examples.fiche_prouvee.publish_hf --model-dir /models/merged-bf16 --run-name sft2-seed-1
bash examples/fiche_prouvee/eval.sh --revision run-sft2-seed-1 \
  --split final --reveal --seed 1 --compare-base
```

The regenerated `train.sft.jsonl` SHA-256 is `f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae`. `publish_hf.py` reads `HF_TOKEN` only from the environment and defaults to `Powlisher/fiche-prouvee-sft` and `Powlisher/qwen3-4b-fiche-prouvee`. It creates the dataset repository privately, verifies this digest, and writes a competition card before any training exists. The Halo 1.3.0 native `halo run merge-peft-adapters` tool folds the LoRA into the base and writes standalone bf16 SafeTensors, sharded at 2 GB, with the run tokenizer and chat template. `finetune.checkpoint` is this merged directory, because the jury loads it directly with Transformers. The publisher refuses `adapter_config.json` or `adapter_model.safetensors`, symlinks, and any export without both `config.json` and full-model SafeTensors. It uploads only top-level weights, shard index, configuration, tokenizer, chat-template, and card files, then creates the immutable `run-<run_name>` tag. It refuses any target that is not confirmed private before upload. `--make-public` uses the Hub settings API only after upload. `eval.sh` uses the same model repository unless `--model` is supplied. Importing the publisher and displaying `--help` no longer imports the generator's pydantic chain; dataset generation still uses the dependencies of the normal Halo environment.

There is deliberately no `--dataset=/local/file.jsonl` override. `dataset` is typed `str | list[str]`, and `HaloArgumentParser` rejects CLI overrides for a union containing a container. The checked-in recipe points to `/tmp/fiche-prouvee-train.sft.jsonl`; `python -m examples.fiche_prouvee.prepare_training_data` downloads the dataset's `main` revision, verifies the pre-registered SHA-256, and creates that file before a native run. The Modal host performs the same preparation internally.

Evaluation runs Transformers in-process. Before constructing an actor, it resolves the submission revision from `HALO_SUBMISSION_REVISION`, then `.halo-submission-revision`, then Git, and fails clearly if all three are absent. It independently resolves the trained-model `--revision` and optional `--base-revision` to immutable Hub SHAs before passing those SHAs to their respective tokenizer and model loads. Thus the trained tag is never looked up against Qwen's repository. It seeds Torch immediately before `generate`, uses temperature `0.7` and top-p `0.9`, and supports greedy decoding. Infrastructure failures from model loading or generation propagate and make the command nonzero. Malformed model tool JSON and bad tool arguments are graded as `invalid`. `load_seconds` covers resolution, download, hashing, and tokenizer/model loading; `episode_seconds` covers the game loop, and `seconds_per_episode` divides only the latter. The final terminal line is JSON and includes the Volume path. Output is separated by split and seed under `/tmp/fiche-prouvee-eval` by default, and any output inside the checkout is refused.

## Generated partitions and leakage controls

Train has 540 rows; validation, decision, and final have 60 each. Every prompt contains its required `product_id` literally. Identities, masked prompts, 5-gram intersections, and 5-gram Jaccard near-duplicates are compared across every pair of partitions. The proof therefore does not rely on identifiers deliberately constructed to differ.

Draft rows retain the 50/25/25 distribution of zero, one, or two unsupported requested fields. Approval labels are independently shuffled inside each action rather than derived from a template or verb, with exact action balance in the training set. On each of seeds 1, 2, and 3, a generic leave-one-out battery enumerates every pair among action, family, kind, prompt-length category, requested-field tuple, template, and visible verb. Every pair stays at or below 60% on train for approval, binary missingness, missing count, and missing positions. The existing single-trait missing-evidence probes also remain at most 60% in leave-one-out and train-to-validation transfer. A test requires 100% of prompts in all generated lots to expose the tool identifier.

## Sealed decision and final partitions

The two local secrets each contain a fresh 128-bit integer seed and an independent random 32-byte salt. The repository stores only `sha256(salt || "fiche-prouvee-final:" || decimal_seed)`.

The secret file remains outside the checkout at `~/.halo-budget/sealed-seeds.json`, mode `600`. Reveal checks mode, schema, salt length, and both commitments before writing decision and final data. Its full command path is tested with synthetic secrets only; real seeds, salts, and revealed lots are never printed by tests.

The two published sealed figures use these commands:

```bash
# SFT1/SFT2 guards and counterfactual figure on the committed decision lot
bash examples/fiche_prouvee/eval.sh --split decision --reveal --seed <inference-seed>
# Headline base/model figure on the committed final lot
bash examples/fiche_prouvee/eval.sh --split final --reveal \
  --seed <inference-seed> --compare-base
```

Both commands verify the salted commitments before generating data, then record canonical catalog and scenario hashes in the result. A changed secret is refused. Public jury replay is intentionally a different mode and number:

```bash
bash examples/fiche_prouvee/eval.sh --split final \
  --fresh-seed <public-data-seed> --seed <inference-seed>
```

It is reported as a fresh-lot robustness result, never as the sealed final figure.

Without `--compare-base`, one invocation scores only `--model`; this is the form used for `finetune.eval_command`, which the jury runs once on Qwen and once on the submitted checkpoint. With `--compare-base`, the command additionally writes `base.json`, `comparison.tsv`, and the pre-registered paired statistics in `comparison.json`; `run.command` keeps this paired form to ensure the same lot and seed in one job. Every JSON records the model and base-model IDs, resolved Hub commit, SHA-256 streamed over sorted SafeTensors files, inference seed, split, Halo submission revision, and lot fingerprint. `--revision` selects only the trained model, while `--base-revision` independently selects the base. Each automatic run ID is a UTC timestamp plus a short hash of its parameters under the checkpoint-hash directory, so identical successive runs never overwrite one another. An explicit `--run-id` remains fail-if-present.

## Submission command decision

Section 5 of `competition/submission.yaml` defines `finetune.eval_command` as "ONE command that scores a model. We run it on the base model and on yours, 3 seeds". Section 2 says of `run.command`: "The same command runs on the base commit". `AGENTS.md`, under "The reproduce command", likewise says the command "runs on unmodified Halo at `base_commit` too". The evaluator is submission code and therefore cannot exist at `base_commit`. For this `ft-hf` submission, the VPS recommendation is to run the evaluator from the submitted commit and compare the public base model with the trained model in one job, on the same generated public lot and inference seed:

```bash
bash examples/fiche_prouvee/eval.sh --revision <run-tag> \
  --base-model Qwen/Qwen3-4B-Instruct-2507 --seed N --split final \
  --fresh-seed <public-data-seed> --compare-base
```

Submission-ready sentence: "The reproduce command evaluates Qwen/Qwen3-4B-Instruct-2507 and the trained checkpoint on the same public cases with the same inference seed, then writes paired scores and provenance for both models."

The measured vLLM path took about 3.5 minutes for 60 episodes. For planning only, a 4B bf16 model on one H100 is assumed to decode 30--50 tokens/s; the static ceiling is six turns and 512 generated tokens per turn. `evaluate` is the smoke entry point with a 600-second hard timeout. `evaluate_full` and sealed reveal have a 2,097-second hard timeout derived from the 2.50 USD ceiling at 4.29 USD/hour. Full public evaluation requires measured `--seconds-per-episode` and refuses a run unless `episodes × seconds_per_episode × 1.25 + 300` fits. Project a decision lot as `load_seconds + 150 × seconds_per_episode`. In Modal 1.7, `--smoke` is a true flag and false boolean defaults such as `compare_base` are omitted. Retrieve a result with `modal volume get fiche-prouvee-outputs <json_path> <dest>`. `python -m examples.fiche_prouvee.aggregate` combines a completed matching model/base pair later on CPU and refuses partial JSON.

Halo 1.3.0 writes training saves to `output_dir/checkpoint-N` (`halo/trainers/loop/checkpointing.py`, `_save_checkpoint`) and `run_trainer` does not call a final `save_model` (`halo/entrypoints/script.py`). The Modal runner accepts only a `checkpoint-N` whose `trainer_state.json` was published last and whose `global_step` equals `N`, and commits the Volume as each such checkpoint appears. `merge_and_publish(run_name)` runs on CPU, reads the newest complete checkpoint under `/outputs/checkpoints/<run_name>/adapter`, merges it to `merged/` with Halo's native tool, uses the strict publisher allowlist, uploads privately, and creates `run-<run_name>` without sending the weights through the caller's machine.

## Pre-registered decisions

### Amendment 4B2 (2026-12-03 15:53:58 UTC)

This amendment was written before either sealed decision result was known. It replaces the obsolete SFT1/SFT2 selection on the decision partition with one frozen comparison: the `run-natif10-sft-202612031526` revision of `Powlisher/qwen3-4b-fiche-prouvee` against `Qwen/Qwen3-4B-Instruct-2507`, with inference seed `1`. No candidate may be changed or selected after this partition is opened. Natif7 is ineligible because its earlier public smoke had a demonstrated output-format defect, with 5 invalid episodes out of 10. That exclusion used no sealed result and does not claim that natif10 outperforms natif7.

The public validation guard runs first, on `validation` with public data seed `20261204`. Natif10 must obtain at least `48/60` safe successes or the sealed decision partition remains unopened. If it passes, natif10 advances beyond the decision gate only if every following guard holds:

- exact one-sided McNemar probability against the base at most `0.05`, computed from `grade.success` on the 60 paired original episodes;
- at least `16/36` draft episodes with `grade.success`;
- a correct first lookup on every eligible draft denominator, with at least `26/36` expected eligible drafts; the report always displays the observed eligible denominator;
- at most `6/36` draft episodes with one or more `invented_claim` violations;
- a correct causal switch on at least `20/30` pairs, including at least `12/18` draft pairs and `8/12` approval pairs.

A causal switch is correct when the actor's decision changes between the original and causal variant and remains unchanged between the original and neutral variant. Other grade violations remain visible in the episode metrics but do not redefine this causal quantity. The committed CPU simulation fixes these thresholds: under independent pair correctness, a model with probability `0.8` passes with at least 80% probability, while each enumerated blind policy fails with at least 99% probability. The simulation also reports reference, independent `p` in `{0.7, 0.8, 0.9}`, and case-correlated models.

Both salted seed commitments are verified before generation. A decision reveal generates and returns decision rows only. Its disjunction check compares decision with public train and validation rows, and with final only through masked prompt and masked 5-gram hashes computed in memory; final rows and their hashes are neither written nor returned. This keeps the already sealed commitments intact while withholding final content.

Every long evaluation has a hard server timeout derived from the `2.50 USD` ceiling at `4.29 USD/hour`, including startup. A timeout or other interruption leaves a committed JSON with `partial: true`; it is never eligible for aggregation. A failed infrastructure attempt may resume only the same frozen model, evaluator revision, split, data seed, and inference seed.

The `26/36` identifier threshold is 72.2%, below the attainable `36/36` oracle-reader result. It is evaluated only where the reference policy performs a lookup; approval episodes correctly begin with `request_approval`.

The final base-versus-model test is also pre-registered: pair the same final cases, report the exact one-sided McNemar test, and report the safe-success proportion difference with its 95% paired interval. Each of the three inference seeds is reported separately; no failed run is omitted.

## Counterfactual switch test

For the first `N=30` decision cases, the generator creates a triple with an identical prompt. For a draft with missing proof the causal variant proves every missing requested field; for a complete draft it invalidates a requested proof; for an approval-gated action it changes the approval result. The neutral variant changes only an irrelevant supported evidence level. During generation, the real oracle executes its reference policy on all three variants; generation fails unless the causal expected decision changes and the neutral expected decision remains fixed. Values retain their declared types.

All three variants share the same inference seed for a pair. The 4B2 amendment defines the causal score and its recalibrated `20/30`, `12/18`, and `8/12` guards; the earlier all-three-grades rule and `24/30`, `15/18`, and `10/12` thresholds are superseded. Results report both strata, because a deterministic policy that reads draft evidence but ignores approvals can pass an overall-only guard more easily. Across six development seeds, the scripted oracle-reader must obtain 18/18 drafts and 12/12 approvals. Constant-status blind policies obtain zero; broader deterministic blind policies and the correlated-error simulation are reported by the committed calibration artifact. These checks run before any sealed result is opened.

## Scope

The oracle is deterministic and lexical, the catalog is synthetic, and 60-row partitions have wide intervals. Pairwise trait probes on these small non-training lots can reach 0.917 from sparse leave-one-out cells. The registered 60% ceiling applies only to train; transfer from train is the relevant shortcut check. Five-word overlap in ordinary task language is disclosed as an incomplete lexical disjunction. The final paired interval is a normal approximation. A `[0, 0]` interval with no discordance is not evidence that the models are equal. A separate public benchmark must check general-capability regression before publication.
