# Reproduce Fiche Prouvée

Use this guide for the submission commands. The historical commands in the
[registered protocol](../human-docs/fiche-prouvee-protocol.md) remain unchanged.
The submitted model is fixed at
`Powlisher/qwen3-4b-fiche-prouvee@1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d`.
Do not substitute a retrained model for the preregistered candidate.

## Training and export

Run from the root of a clean checkout in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on Linux x86_64 with one H100.
Keep scratch output outside the checkout and reserve space for the base weights,
training checkpoints and merged model. The recorded recipe uses 540 rows,
LoRA rank 64/alpha 128, batch 1 with accumulation 4, length 4096,
`bfd_split` packing, 1.5 epochs and learning rate 1e-4. The recipe is unchanged.

```bash
bash competition/train.sh
```

The script executes the complete preparation and training sequence:

```bash
output=$(mktemp -d /tmp/fiche-prouvee-retrain.XXXXXX)
python -m examples.fiche_prouvee.generate --output "$output/data"
python -m examples.fiche_prouvee.prepare_training_data --mode natif10 \
  --source "$output/data/train.sft.jsonl" --output /tmp/fiche-prouvee-train.sft.jsonl
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 \
  --report_to=none --seed=42 --model_revision=cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output_dir="$output/adapter"
halo run merge-peft-adapters --adapter_dir "$output/adapter/checkpoint-69" \
  --output_dir "$output/merged" --dtype bfloat16 --max_shard_size 2GB \
  --base_revision=cdbee75f17c01a7cc42f958dc650907174af0554
```

The generator's public train/validation seed is 71220261. It opens no private
seed file in this mode. `prepare_training_data` requires SHA-256
`f045f138f13b8caa86fa237c5fa494160b718c142c744ac31016894063125cae` before copying
any bytes. `--source` bypasses the Hub download without bypassing that check.
Without `--source`, the existing Hub preparation is also available:

```bash
python -m examples.fiche_prouvee.prepare_training_data --mode natif10 \
  --output /tmp/fiche-prouvee-train.sft.jsonl
```

The Hub path currently requires access; the locally regenerated path needs no
account or token. Publication of the full dataset on Hugging Face remains a
submission requirement even though local regeneration works.

The historical Modal command omitted `--seed`; pinned Transformers 5.24.1
TrainingArguments defaults to 42 and TRL 1.14.2 SFTConfig does not override it.
Halo applies that seed and uses it for the dataloader when `data_seed` is unset.
The explicit replay seed therefore matches the configuration-derived historical
value. It is not a value printed in the old log. Inference seeds 1/2/3 are separate.
The recorded run produced 184 packs, 69 optimizer steps and `checkpoint-69`.
The merge command fails if that checkpoint is absent; investigate any difference.

## Synthetic evaluation

After the checkpoint is publicly readable, this command scores one model:

```bash
bash examples/fiche_prouvee/eval.sh \
  --model Powlisher/qwen3-4b-fiche-prouvee \
  --revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d \
  --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 1
```

For the base, replace `--model` with `Qwen/Qwen3-4B-Instruct-2507` and
`--revision` with `cdbee75f17c01a7cc42f958dc650907174af0554`. Run each model
at seeds 1, 2 and 3. Add `--prompt-profile guided` to the base command to
replay the secondary guided baseline at seed 1. Outputs go to distinct run
subdirectories of `/tmp/fiche-prouvee-eval`; no upload occurs.
For a matched pair in one invocation, use the candidate command with
`--compare-base --base-revision cdbee75f17c01a7cc42f958dc650907174af0554`.
The historical logs are separate jobs; a paired invocation is not claimed to
have been validated in this preparation.

`--published-seeds` reads only already published synthetic seeds and verifies
the commitments. It does not open the real-page draw or private seed files.
To measure fresh synthetic robustness, replace that option and its argument
with `--fresh-seed 20261205`. This yields a different measurement.

The synthetic historical logs and aggregate are in [artifacts/synthetic](artifacts/synthetic).
Secondary historical measurements have provenance in
[artifacts/secondary-evidence.json](artifacts/secondary-evidence.json).
The completed real-page TEST records are included in
[competition/artifacts/real-test](artifacts/real-test):
[natif10-original.jsonl](artifacts/real-test/natif10-original.jsonl),
[base-constrained-original.jsonl](artifacts/real-test/base-constrained-original.jsonl),
[base-guided.jsonl](artifacts/real-test/base-guided.jsonl),
[rule.jsonl](artifacts/real-test/rule.jsonl),
[budget.json](artifacts/real-test/budget.json) and
[real-analysis.json](artifacts/real-test/real-analysis.json).
The analysis SHA-256 is
`c55a9e3112e9c2540bd7427142475bdc95a445c072a7c229570aff940257f161`;
its OpenTimestamps receipt is
[real-analysis.json.ots](artifacts/real-test/real-analysis.json.ots).
[SHA256SUMS](artifacts/real-test/SHA256SUMS) records every included file's digest.
The manifest records the verified counts,
gain, interval, bootstrap settings, negative verdict and source under `extra`,
and the principal baseline/model counts in `result.points`.
This preparation reads the completed analysis and JSONL records without rerunning
the real-page evaluation. The real-test scripts, preregistration and anchor are
unchanged.

The G1 reports are included as
[general-guard.json](artifacts/g1/general-guard.json) and
[n11-fresh-bfcl-irrelevance.json](artifacts/g1/n11-fresh-bfcl-irrelevance.json),
with [SHA256SUMS](artifacts/g1/SHA256SUMS).
The MMLU report is [mmlu-500-final.json](artifacts/secondary/mmlu-500-final.json),
with [SHA256SUMS](artifacts/secondary/SHA256SUMS).
All ten evidence files are byte-for-byte copies of the historical outputs.
From the checkout root, verify their digests without rerunning evaluation:

```bash
(cd competition/artifacts/real-test && shasum -a 256 -c SHA256SUMS)
(cd competition/artifacts/g1 && shasum -a 256 -c SHA256SUMS)
(cd competition/artifacts/secondary && shasum -a 256 -c SHA256SUMS)
```

## Dependencies and package resolution

The training and synthetic evaluation commands install nothing. The official
image supplies Halo 1.3.0; the checkout lock records torch 2.11.0+cu130,
Transformers 5.24.1, TRL 1.14.2, PEFT 0.22.0, Accelerate 1.11.0,
Datasets 5.0.1, huggingface-hub 1.33.0 and Pydantic 2.12.3.
No claim is made that the image was started on this Mac.

XGrammar 0.2.9 is outside the official Halo training image. The registered
Modal host adds it with `image.pip_install`. Only the separate real-page
constrained comparator requires it. For that evaluation, the archived FAQ
permits installing packages without rebuilding or restarting the jury image:

```bash
python -m pip install xgrammar==0.2.9
```

That installation belongs to the separate real-page evaluation environment. Neither `run.command` nor the synthetic `finetune.eval_command`
needs it. The exact GPU/image integration of the real comparator still needs
verification; a CPU XGrammar test is not that verification.

`examples/__init__.py` makes the checkout a regular Python package. Launching
from the checkout root therefore resolves it before an installed package named
`examples`, such as one from an evaluation dependency. The collision regression
test runs in a fresh subprocess with a conflicting installed package.

## CPU checks and launcher plan

These commands do not train or load model weights:

```bash
python -m examples.fiche_prouvee.generate --output /tmp/fiche-prouvee-public
python -m examples.fiche_prouvee.prepare_training_data --mode natif10 \
  --source /tmp/fiche-prouvee-public/train.sft.jsonl --output /tmp/fiche-prouvee-train.sft.jsonl
python -m examples.fiche_prouvee.generate \
  --published-seeds examples/fiche_prouvee/published-seeds.json --output /tmp/fiche-prouvee-synthetic
pytest -m cpu tests/cpu/fiche_prouvee tests/cpu/conventions
```

From a clean checkout with no credential file, a host with whitehalo can inspect
this plan without starting a container:

```bash
mkdir -p /tmp/fiche-prouvee-scratch
whitehalo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml \
  --dry-run --arch hopper --env-file none --aws none --scratch /tmp/fiche-prouvee-scratch \
  -n 1 -- --report_to=none --seed=42 \
  --model_revision=cdbee75f17c01a7cc42f958dc650907174af0554
```

A successful plan does not validate CUDA, the image, the model download or
training. Run the tests and real commands in the official image before calling
the GPU replay verified. The Linux convention suite has platform-specific
checks that a macOS run cannot certify.

## Submission boundaries

The administrator clarification archived on December 4 assigns `run.command`
to fine-tuning and `finetune.eval_command` to evaluation from the submission.
This manifest follows that split. The generic competition template still says
`run.command` also runs at `base_commit`; these new submission files do not
exist there. That generic-base requirement has not been demonstrated, and the
clarification's applicability remains an explicit final-review check for Paul.
The eval budget cited in that FAQ is two hours, excluding training.

The local branch is `remise-0812`. No public branch has been updated. The
checkpoint and dataset URLs name the intended existing repositories; anonymous
access, public cards, writeup hosting, X post, trajectories and final_review
still need final preparation. Empty manifest fields record those absences.
The current official cutoff is December 13 at 23:59 PT, December 14 at 07:59 UTC.
