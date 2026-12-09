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

The manifest's `finetune.eval_command` is the candidate/seed-1 invocation
above. Run these remaining commands from the same checkout to cover the
candidate at seeds 2 and 3 and the base at seeds 1, 2 and 3:

```bash
bash examples/fiche_prouvee/eval.sh --model Powlisher/qwen3-4b-fiche-prouvee --revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 2
bash examples/fiche_prouvee/eval.sh --model Powlisher/qwen3-4b-fiche-prouvee --revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 3
bash examples/fiche_prouvee/eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 1
bash examples/fiche_prouvee/eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 2
bash examples/fiche_prouvee/eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 3
```

The secondary guided synthetic baseline was measured only at seed 1:

```bash
bash examples/fiche_prouvee/eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 1 --prompt-profile guided
```

Outputs go to distinct run subdirectories of `/tmp/fiche-prouvee-eval`;
no upload occurs. For a matched pair in one invocation, use the candidate
command with `--compare-base --base-revision cdbee75f17c01a7cc42f958dc650907174af0554`.
The historical logs are separate jobs; this paired invocation remains unverified.
These synthetic commands reproduce the secondary `result.points`, not the
principal real-page TEST in `result.baseline` and `result.value`.

`--published-seeds` reads only already published synthetic seeds and verifies
the commitments. It does not open the real-page draw or private seed files.
To measure fresh synthetic robustness, replace that option and its argument
with `--fresh-seed 20261205`. This yields a different measurement.

The synthetic historical logs and aggregate are in [artifacts/synthetic](artifacts/synthetic).
Guided/fresh synthetic and real-development pilot measurements have summary
provenance in [artifacts/secondary-evidence.json](artifacts/secondary-evidence.json);
their complete per-episode raw outputs are absent from this checkout.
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
and the principal baseline/model counts in `result` and `result.points`.
The real test used one greedy run per arm. The preregistration lists seed 0,
but `real_remote.py` passes the snapshot index and the tool loop adds the round
index to the generation seed. This implementation detail does not create extra
repetitions. `result.seed: 42` records the training seed required by the template.
The guided constrained base and default-prompt candidate differ in prompt and
decoding; the result does not isolate a grammar effect. The archived records
support result verification. A complete real-test replay, including input
archives and GPU/XGrammar integration, remains unverified.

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
The training command was replayed successfully on December 9, 2026, from a clean
clone of `remise-0812@7de90538e31f81555fc1c67a709fb8336fad7d9c`, in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on one verified NVIDIA H100 80 GB.
Modal job `ap-kr7dHt7IshoOJuURaLKGWS` completed all 69 optimizer steps, produced
`checkpoint-69`, and merged the adapter. The unchanged `bash competition/train.sh`
took 4.194354 minutes (251.661230 seconds), including data
preparation, model load, training and merge. The existing model cache was used;
image/container startup and CPU checks are outside this duration. The logged
training loop took 138.3 seconds, versus 141 seconds historically.
The prepared training data matched the preregistered SHA-256 above.

The final step loss was 0.002068210393, versus the historical logged 0.00189
(about +0.00017821, or +9.43%). The logged mean training loss was 0.06287, versus
0.06286 (about +0.00001 at log precision). The historical log's digest matches
[training-provenance.json](artifacts/training-provenance.json). These values do not
establish numerical or weight identity. The replay model was not published and
does not replace the frozen candidate.

[Replay verification](artifacts/gpu-replay/verification.json),
[command timing and checkpoint inventory](artifacts/gpu-replay/summary.json),
[training log](artifacts/gpu-replay/train.log),
[trainer state](artifacts/gpu-replay/trainer_state.json) and
[historical loss source](artifacts/gpu-replay/historical-loss.json)
record the evidence. Verify it with:

```bash
(cd competition/artifacts/gpu-replay && shasum -a 256 -c SHA256SUMS)
```

The first attempt, `ap-TiAfQfzb19W7SN87TUGuxJ`, was stopped because Modal
upgraded its `H100` request to an H200. The single authorized retry used
`H100!` to require an H100 and checked the device before launching training.
The host and recipe were unchanged; the temporary replay launcher reused the
existing host's app and cache/output volumes, with an official training image
without the host's evaluation-only XGrammar installation.

XGrammar 0.2.9 is outside the official Halo training image. The registered
Modal host adds it with `image.pip_install`. Only the separate real-page
constrained comparator requires it. The FAQ consulted on December 4
(see Submission boundaries) permits evaluation-only package installation without
rebuilding or restarting the jury image:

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

A successful launcher plan alone does not validate CUDA or training. The H100
training replay above ran the complete command in the official image. CPU
convention results are recorded in
[the image test log](artifacts/gpu-replay/cpu-conventions.log). On the clean source
snapshot, the suite reported 722 passed, 26 failed, 19 errors and 4 skipped.
Modal's ephemeral port range starts at 16000 and conflicts with the test port
allocator; `/proc/self/clear_refs` is also unavailable. The suite additionally
finds an existing missing path reference and four missing `pytest.main` endings.
The host-compatible selection reports 183 passed and 3 failures on both the
initial clone and the edited tree. The global link check still finds the
protocol's absent generated `real_data/test-bundle.json`; the edited submission
pages pass their link check. [Validation details](artifacts/gpu-replay/validation.json)
record these limits. The real-page GPU/XGrammar integration remains unverified.

## Submission boundaries

Source for the training/evaluation split: White Circle Discord, administrator
clarification recorded on December 4, 2026, alongside the FAQ updated December 3:
"Run command is finetuning run and eval is eval". The recorded FAQ also says
"your eval runs from your submission, on the base model and on your checkpoint".
December 4 is the consultation date; the administrator message's exact timestamp,
author and channel were not preserved. No primary transcript is included in this
repository. This source supports the training/evaluation split but does not
establish an exemption from running `run.command` at `base_commit`.

The generic competition template still requires `run.command` to run at
`base_commit`; `competition/train.sh` and `examples/fiche_prouvee/eval.sh`
do not exist at that commit. This requirement remains unresolved. The recorded
FAQ assigns two hours to evaluation, excluding training. The real TEST has
one measured repetition per arm. Its `repeats: 1` is accepted by the manifest's
field structure and reports the actual measurement, but does not meet the
generic minimum of three repeats. The three synthetic inference seeds do not
supply missing real-test repetitions, and no waiver is established here.

The public branch target is `Powlisher/halo:remise-0812`; publication is pending.
Anonymous model/data access, public cards and GitHub App repository coverage
remain unverified. Publication links are added at submission time; the writeup,
X post and agent trajectories are pending. Empty manifest fields record these
absences, and `final_review` remains false.

The cutoff is December 13, 2026, at 23:59 PT (December 14 at 07:59 UTC).
Source: official Discord `#announcements`, Halo 1.3.1 announcement,
December 9, 2026, 00:51 UTC: "submissions close December 13, 11:59 PM PT".
The README at `base_commit` predates that announcement and still says
December 10 at 23:59 CET. The newer deadline is also recorded in the public
`whitecircle/halo` repository's README and AGENTS.md at commit
`f46dfdbb0bd1217101ed308fd449485d0602d01e`, inspected on December 9.
That README retains the 1.3.0 image for submissions whose base predates 1.3.1,
so the image pin in this guide remains unchanged.
