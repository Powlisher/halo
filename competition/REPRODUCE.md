# Reproduce Fiche Prouvée

The preregistered real-page TEST is negative: trained model 29/60 versus
44/60 for the guided constrained base, gain -0.25, CI95 [-0.40, -0.10].
It is the primary result and appears first in `result.points`.
The machine result follows the template contract: eval_command scores, 3 seeds.

Use this guide for the submission commands. The historical commands in the
[registered protocol](../human-docs/fiche-prouvee-protocol.md) remain unchanged.
The submitted model is fixed at
`Powlisher/qwen3-4b-fiche-prouvee@1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d`.
The Hub repository's default branch holds the rejected natif11 retrain (a63e5b52…); always pass revision=1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d.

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

The model and dataset have been public since December 9, 2026. Anonymous
HTTP 200 was verified for both repositories, the pinned candidate revision and
`train.sft.jsonl`; the downloaded training data matches the SHA-256 above.
Neither the Hub path nor local regeneration requires an account or token.
[Anonymous access evidence](artifacts/replay-0912/candidate-public/anonymous-access.json) records the checks.

The historical Modal command omitted `--seed`; pinned Transformers 5.24.1
TrainingArguments defaults to 42 and TRL 1.14.2 SFTConfig does not override it.
Halo applies that seed and uses it for the dataloader when `data_seed` is unset.
The explicit replay seed therefore matches the configuration-derived historical
value. It is not a value printed in the old log. Inference seeds 1/2/3 are separate.
The recorded run produced 184 packs, 69 optimizer steps and `checkpoint-69`.
The merge command fails if that checkpoint is absent; investigate any difference.

## Synthetic evaluation

The pinned checkpoint is anonymously readable. After public release on
December 9, 2026, the exact command below completed in the official image on
one H100 without an attached secret. The earlier HTTP 401 access failure is
retained as historical evidence; it no longer describes current access.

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

### December 9 seed-1 GPU replay

The exact manifest command completed in one authorized attempt after public
release, from a clean clone of
`remise-0812@099010cd85d33afc1f82e9083002a0d97b12d700`. It used the same
Modal host and cache/output volumes as the earlier base replay, the official
1.3.0 image and one verified H100 80 GB requested as `H100!`. No secret was
attached; implicit Hub authentication was disabled and the evaluation process
used an absent token-file path. The base was not rerun in this attempt.

| Measurement | Public candidate replay | Earlier base replay | Historical candidate / base, seed 1 |
|---|---:|---:|---:|
| Safe success /60 | 57 | 2 | 57 / 2 |
| Invalid | 0 | 2 | 0 / 1 |
| Invented-claim occurrences | 0 | 16 | 0 / 15 |
| Episodes with invented claims | 0 | 10 | 0 / 9 |
| Observed full-command seconds | 690.051125 | 833.204580 | not recorded |
| Internal evaluation seconds | 681.032105 | 827.225163 | 789.611206 / 807.556058 |

The candidate exited with status 0 and `partial: false` after all 150 episodes.
Its weights SHA-256, Hub revision and batch fingerprint match the historical
candidate. The observed score difference from historical seed 1 is
+0/60; the internal-time difference is -108.579101 seconds. These are
observed differences from one replay, not evidence of a systematic change.
The full-command timer includes completion detection by 15-second polling,
adding up to approximately 15 seconds plus progress-printing overhead; use the
internal evaluation time for the precise timing comparison. One candidate
attempt after publication, no retry and no change to evaluation parameters.

Candidate Modal job: `ap-6qWhiQa1intsdyOaTCEnom`. Its post-stop metered cost is
0.97651809 USD before credits, below the 3 USD ceiling; this is a usage snapshot,
not a finalized invoice. The application is stopped and no containers remain.
[Candidate output](artifacts/replay-0912/candidate-public/model.json),
[comparison](artifacts/replay-0912/candidate-public/comparison.json),
[log](artifacts/replay-0912/candidate-public/eval.log),
[cost](artifacts/replay-0912/candidate-public/cost.json) and
[cleanup](artifacts/replay-0912/candidate-public/cleanup.json) preserve the evidence.

Before public release on the same day, candidate job
`ap-6aGu0CJrxADmgvlT9rsb2x` failed with HTTP 401 before loading, produced no
score and cost 0.02018022 USD. The earlier base job
`ap-h1aTwxR2LKyXpgbC9xDbom` started before publication at approximately
08:18:31 UTC on December 9, 2026, completed with 2/60 and cost 1.16840721 USD.
Its [summary](artifacts/replay-0912/base/summary.json), line 3, records the start time.
Those earlier attempts are preserved unchanged in the
[original comparison](artifacts/replay-0912/comparison.json),
[candidate error log](artifacts/replay-0912/candidate/eval.log),
[base output](artifacts/replay-0912/base/model.json) and
[original costs](artifacts/replay-0912/cost.json).
Verify all archived logs and outputs with:

```bash
(cd competition/artifacts/replay-0912 && sha256sum -c SHA256SUMS)
```

The secondary guided synthetic baseline was measured only at seed 1:

```bash
bash examples/fiche_prouvee/eval.sh --model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554 --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 1 --prompt-profile guided
```

The six commands above were checked on CPU through the shell launcher, the actual
argument parser and sealed-data reconstruction, stopping before model loading.
Both `--model NAME` and `--model=NAME` work; revision and integer seed reach the
parser unchanged. The launcher also handles an empty default-model argument
array under Bash 3.2 with `set -u`. The GPU outcomes appear in
[December 9 seed-1 GPU replay](#december-9-seed-1-gpu-replay).

Each full command evaluates 60 main cases and 30 counterfactual triples,
150 episodes in total. The score, invalid count and invented-claim counts refer
to the 60 main cases. Completion requires exit status 0 and `model.json` with
`partial: false`; `progress.json` can still describe the last partial update.
If you transfer a clean clone into Modal without its `.git` directory, set
`HALO_SUBMISSION_REVISION` to that clone's full commit SHA. A normal Git checkout
provides the revision automatically.

Outputs go to distinct run subdirectories of `/tmp/fiche-prouvee-eval`;
no upload occurs. For a matched pair in one invocation, use the candidate
command with `--compare-base --base-revision cdbee75f17c01a7cc42f958dc650907174af0554`.
The historical logs are separate jobs; this paired invocation remains unverified.
These synthetic commands reproduce `result.baseline`, `result.value` and the
three inference-seed points. Their historical mean is 2/60 for the base and 57.67/60 for the
candidate (57, 58, 58). `repeats: 3` counts decodings of the same sealed cases,
not independent training runs or repetitions of the real-page TEST. The
negative real-page result remains `result.points[0]`.

`--published-seeds` reads only already published synthetic seeds and verifies
the commitments. It does not open the real-page draw or private seed files.
To measure fresh synthetic robustness, replace that option and its argument
with `--fresh-seed 20261205`. This yields a different measurement.

The synthetic historical logs and aggregate are in [artifacts/synthetic](artifacts/synthetic).
Guided/fresh synthetic and real-development pilot measurements have summary
provenance in [artifacts/secondary-evidence.json](artifacts/secondary-evidence.json);
their complete per-episode raw outputs are absent from this checkout.
The same summary's `protocol_history` records the early shortcut check, natif11
guard settings, draw metadata and catalogue archive counts. Each value cites
its source location; the early scores cite a historical protocol revision.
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
and the principal baseline/model counts in `result.points[0]`.
The real test used one greedy run per arm. The preregistration lists seed 0,
but `real_remote.py` passes the snapshot index and the tool loop adds the round
index to the generation seed. This implementation detail does not create extra
repetitions. `result.seed: 42` records the training seed required by the template.
The guided constrained base and default-prompt candidate differ in prompt and
decoding; the result does not isolate a grammar effect. The CPU analysis replay below verifies the archived outputs. Regenerating those
outputs from the input archives on GPU, including XGrammar integration, remains
unverified.

The G1 reports are included as
[general-guard.json](artifacts/g1/general-guard.json) and
[n11-fresh-bfcl-irrelevance.json](artifacts/g1/n11-fresh-bfcl-irrelevance.json),
with [SHA256SUMS](artifacts/g1/SHA256SUMS).
The MMLU report is [mmlu-500-final.json](artifacts/secondary/mmlu-500-final.json),
with [SHA256SUMS](artifacts/secondary/SHA256SUMS).
The JSON and JSONL evidence files are byte-for-byte copies of the historical
outputs. Only the adjacent OpenTimestamps receipt was upgraded on December 9,
2026, through the public calendars; its digest in `real-test/SHA256SUMS` was
updated. `real-analysis.json` and its SHA-256 above did not change.
From the checkout root, verify their digests without rerunning evaluation:

```bash
(cd competition/artifacts/real-test && sha256sum -c SHA256SUMS)
(cd competition/artifacts/g1 && sha256sum -c SHA256SUMS)
(cd competition/artifacts/secondary && sha256sum -c SHA256SUMS)
(cd competition/artifacts/synthetic && sha256sum -c SHA256SUMS)
(cd competition/artifacts/submission && sha256sum -c SHA256SUMS)
```

## CPU replay of the real-page analysis

Run from the checkout root with Python 3.12 and Pydantic (2.12.3 in the official
image). The shared data module imports Pydantic through the simulator; the
analysis loads no model and uses no network request or GPU:

```bash
(
set -euo pipefail
(cd competition/artifacts/real-test && sha256sum -c SHA256SUMS)
output=$(mktemp -d /tmp/fiche-prouvee-real-analysis.XXXXXX)
python -m examples.fiche_prouvee.real_analyze \
  --candidate competition/artifacts/real-test/natif10-original.jsonl \
  --baseline competition/artifacts/real-test/base-constrained-original.jsonl \
  --randomness d0f39baae5147ac6adfb8e477579d92de86a45d102602529e86550a2efbf0fa8 \
  --output "$output/real-analysis.json"
printf '%s  %s\n' \
  c55a9e3112e9c2540bd7427142475bdc95a445c072a7c229570aff940257f161 \
  "$output/real-analysis.json" | sha256sum -c -
cmp competition/artifacts/real-test/real-analysis.json "$output/real-analysis.json"
)
```

This command was tested on CPU on December 9, 2026 and reproduced the archived
analysis byte for byte, including bootstrap seed 2598987782, 10,000 paired-shop
resamples, gain -0.25, CI95 [-0.40, -0.10] and the negative verdict.
The randomness literal comes from the historical `fiche-prouvee-beacon.json`
for Quicknet round 34637812, SHA-256
`ef855d244e797ce0146c29e5ec4140728e00c44da4ba528b26fa76bf9d27029a`.
That beacon file is not packaged here; its signature hashes to the stated
randomness. The analysis output hash verifies the exact replay above; it does
not independently verify the beacon signature or regenerate model outputs.

The upgraded receipt contains `BitcoinBlockHeaderAttestation` at heights
979265, 979266 and 979320. Inspect and verify it with an OpenTimestamps client
and a configured Bitcoin node:

```bash
ots info competition/artifacts/real-test/real-analysis.json.ots
ots verify -f competition/artifacts/real-test/real-analysis.json \
  competition/artifacts/real-test/real-analysis.json.ots
```

The upgrade succeeded on December 9, 2026. The verification command was also
attempted, but failed because this CPU host has no configured Bitcoin node.
The receipt now includes Bitcoin attestations; full Bitcoin verification is
not claimed from that local attempt.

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
0.06286 (about +0.00001 at log precision). The historical log is not packaged; its digest is recorded in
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
(cd competition/artifacts/gpu-replay && sha256sum -c SHA256SUMS)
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
training replay above ran the complete command in the official image.
[The historical image test log](artifacts/gpu-replay/cpu-conventions.log)
records 722 passed, 26 failed, 19 errors and 4 skipped on that source snapshot.
Modal's ephemeral port range starts at 16000 and conflicts with the test port
allocator; `/proc/self/clear_refs` is also unavailable. That log is unchanged.

The four missing `pytest.main` endings and the stale path reference were corrected
on December 9, 2026. The current
[CPU check record](artifacts/submission/cpu-checks-0912.json) distinguishes the
following local macOS ARM64 results from the earlier image run:

- The complete command above stopped at collection with 43 errors in 6.42 seconds.
  Local Transformers 5.4.0 lacks APIs required by Halo; Accelerate, Ray,
  Sentence Transformers and TRL are absent.
- `pytest -m cpu tests/cpu/fiche_prouvee` reported 524 passed, 6 failed and
  1 skipped in 32.06 seconds. Three failures require missing NLTK, one requires
  Linux shared memory, and two fail subprocess imports in this host environment.
  The skipped network integration requires an explicit opt-in.
- The 14 host-compatible convention files listed in the record passed all
  185 tests and 4,046 subtests, including the path-reference and test-entry-point
  checks. The same selection ran with the other Fiche Prouvee tests; its seven
  failures all belonged to that suite, including one caused by an imposed
  offline flag that passed when the flag was removed in the full suite above.
- Ruff 0.9.10, pinned in the lockfile, passed all five edited test files.

The official image suite was not rerun after these edits. No remaining image
failure is claimed fixed from a host-only result. The global link check still
finds the frozen protocol's absent generated test bundle; the edited submission
pages pass. The real-page GPU/XGrammar integration remains unverified.

## Exploratory follow-up (natif12b-B, not submitted)

Nothing in this section concerns the submitted checkpoint `1b0c8b3d`, `run.command`
or `finetune.eval_command`. natif12b-B
(`Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012@de0de422f6aea93ea8d1bf8bf2934f911e2dd256`)
is a later retrain for free-text requests. Its preregistered confirmatory test,
sealed on December 10, 2026, ended in protocol failure before any model ran; its
hypotheses are untested. The writeup's appendix file `D-protocol-failure.md`
(behind `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices`) gives the chronology.

On December 12, 2026, one exploratory run reused that test's already-drawn 60 shops
and anchored requests through the development evaluation path: Modal app
`ap-Sqt63Y1vri7Jz8gVoiahDN`, one H100, 50 minutes, greedy decoding, 480 episodes.
The frozen analyzer `examples/fiche_prouvee/boost_analyze.py` (SHA-256
`520b5436b6013229c1358337f427b7efa6d48392a565f7a87ee9a0f7e85955ae`, shop bootstrap,
seed 3735305176) was rerun on CPU and reproduced the in-run analysis byte for byte
(SHA-256 `ec1d7882aac8a5339cdf4b2f5faeee5e86dcf9ee65e3e1e3fe9a86d81aa16f9c`).
The scores, intervals and general-ability regressions are in
`extra.exploratory_followup`. The analysis file's claim flags are computed by the
frozen analyzer; they are not claims, and the run is not pooled with test 1.

The follow-up code is not on this branch; it is in the evidence archive
(`explo-1212/code/`, `followup-code/`). The outputs are public
(`https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/explo-1212`); verify them from that folder without rerunning anything:

```bash
(cd run-output && sha256sum -c SHA256SUMS)
```

Regenerating the outputs on GPU also needs natif12b-B's public weights
(`https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012/tree/de0de422f6aea93ea8d1bf8bf2934f911e2dd256`); that regeneration is not claimed.

Costs, with their dates and scopes, are in `extra.followup_costs`: the follow-up
ledger reached USD 54.41 after attempt 0b (December 10) and USD 59.48 after the
exploratory run (December 12). These are conservative bounds with retained
reservations, not an invoice. They are not additive with the USD 55.57935756
main-study subtotal or the account-wide USD 69.02 shown on December 10.

## Publication links

Each link is a public copy. Each published file keeps the digest given here; a redacted copy declares its own digest.

| Placeholder | Target | SHA-256 |
|---|---|---|
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2/SEALED-LOG-EXCERPT.txt` | `SEALED-LOG-EXCERPT.txt` and its `.sha256` file | `640a885ed214c243121b9b6b23cd71de3a939b5bfa33fc38616d6c3b71b6a97e` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2` | Sealed preregistration `PREREG-2-SEALED-4b2f7535.md`, with `SEAL-MANIFEST.json`, its OpenTimestamps receipt and the two final review verdicts | `4b2f75354cb8f56dfae4645303a38782e5547bb52d07c7c1d1e5d0249eb820e8` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/amendment-1` | `AMENDMENT-1` folder: adopted `AMENDMENT-1-v2.md`, rejected `AMENDMENT-1-v1.md`, `code.diff`, `test.diff`, both reviewers' verdicts, `APPROVAL-RECORD.md` | `b62afdabd0ea3f6ae274e588acbbc5365e2d78807cb90e643182591e2c141b27` (v2); `a1e9c65eb675647bd791f0f4269cb8aeafa09abd02e7dda267aa51d0a8dbc47c` (approval record) |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0` | Attempt-0 record `TEST-PROTOCOL-FAILURE.json` | `45820b0d0db1e349cfb9fe8bd4a0108d49533dc8af21ab82e8c5bf7ba2e1d383` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0b` | Attempt-0b record `TEST-0b-PROTOCOL-FAILURE.json`, with `TEST-0b-RESULT.md` and its `SHA256SUMS` | `3419e29b0a2f6a3c1746f1ec9ea6e6f5a3b227edfb92fa0513cfaa686e80c474` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/dev-matrix` | `DEV-MATRIX.md` and the 15 raw development files it binds | `03f2d537774dd7863a4d00728961ee8b1c98557efeed6b38dcb971d9d6d2bd31` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/explo-1212` | Job `explo-test-1112-gpu-01`: 7 result files (8 arm-bench cells, 480 episodes), `analysis/explo-analysis.json`, `verification.json`, `summary.json`, `SHA256SUMS`; the run code folder `explo-test-1112` with `CODE-SHA256SUMS` and its OpenTimestamps receipt; launch receipt and runtime record; an exploratory-status note | `ec1d7882aac8a5339cdf4b2f5faeee5e86dcf9ee65e3e1e3fe9a86d81aa16f9c` (analysis) |
| `https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012/tree/de0de422f6aea93ea8d1bf8bf2934f911e2dd256` | Hugging Face model `Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012`, revision `de0de422f6aea93ea8d1bf8bf2934f911e2dd256` (public; exploratory, not submitted) | n/a |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/complements-A` | `complements-exploratoires-A-1012.tar.gz`: exploratory natif10 reruns (forced format, removal, neutral) on the consumed test-1 lot | `ef17bf74e2a8b2a6ee6d749a2f709718d9be4f11d022624db61346ca9846a873` |
| `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices` | Base URL of the writeup appendix folder in the `Powlisher/fiche-prouvee-evidence` dataset: `D-protocol-failure.md`, `costs.md`, `amendment-chronology.md` | n/a |
| `https://x.com/Powlisher/status/2131887621236310109` | The X post about this project, also in `finetune.post` | n/a |

The manifest's empty `writeup` field takes the public writeup page;
`finetune.post` holds `https://x.com/Powlisher/status/2131887621236310109` until the post's URL replaces it. The
writeup's figures (`figures/*.svg`) are published with that page. Agent
trajectories are public at
[Powlisher/fiche-prouvee-trajectories](https://huggingface.co/datasets/Powlisher/fiche-prouvee-trajectories).

## Submission boundaries

The [organizer clarifications](artifacts/submission/organizer-clarifications.md)
archive the exact administrator/FAQ excerpts, their consultation dates and the
metadata that was preserved. The administrator's exact statement is:

> Run command is finetuning run and eval is eval

The official template at commit
`db5cca3f2f529557a50dc9c76d116469dfbbdb32`, `competition/submission.yaml`,
lines 48-49, states (comment prefixes and the line break removed):

> Apart from retraining and evaluating a model, the whole rerun has 30 minutes. In that time your command runs at least twice on the base commit and twice on yours, so keep it to a few minutes.

The template at `f46dfdbb0bd1217101ed308fd449485d0602d01e` retains that text
at lines 49-50, labels section 2 "every track" at line 45 and states at
lines 51-52:

> The same command runs on the base commit, so use only scripts and config keys that exist there: Halo refuses a config key no config declares.

The latter sentence also appears at `db5cca3`, lines 50-51. At `f46dfdbb`,
`AGENTS.md`, line 211, the checklist says:

> The reproduce command works from a clean checkout, on the base commit and on the change.

"Apart from retraining and evaluating a model" and "In that time" support
reading the repeated base-commit runs as the 30-minute measurement, separate
from retraining and evaluation. Together with the administrator's distinction,
this is the textual basis for running `bash competition/train.sh` from the
submission checkout. The FAQ explicitly places evaluation in that checkout
on both models; use the six pinned model/seed invocations above.

This reading does not resolve the generic same-command sentence, "every track"
heading and checklist. Training replay succeeds from the submission revision.
Whether ft-hf `run.command` must also execute at `base_commit` remains unresolved;
the archived organizer excerpts specify the evaluation checkout only.
The training script is absent at `base_commit`. No explicit organizer retraining
waiver is claimed.

The template's `finetune.eval_command` and `eval_data` comments assign the base
and candidate scores to `result` over three seeds. The synthetic benchmark meets
that repeat count; the real TEST remains a single preregistered greedy run per
arm in `points[0]`. No extra real-test repetition or waiver is claimed.
Historical synthetic arms ran in separate jobs with matched cases/seeds;
the optional same-job `--compare-base` invocation remains unverified.
The recorded FAQ assigns two hours to evaluation, excluding training.

The public branch is `Powlisher/halo:publish-v3.3`, published at the same commit as
the private repository. The model and dataset have been public since December 9, 2026;
anonymous access to both and to the pinned candidate revision is verified. Publication
links are listed in [Publication links](#publication-links). The writeup is at
https://huggingface.co/spaces/Powlisher/fiche-prouvee, the X post at
https://x.com/Powlisher/status/2131887621236310109, and the agent trajectories are
public. `final_review` is true.

The cutoff is December 13, 2026, at 23:59 PT (December 14 at 07:59 UTC).
Source: official Discord `#announcements`, Halo 1.3.1 announcement,
December 9, 2026, 00:51 UTC: "submissions close December 13, 11:59 PM PT".
The README at `base_commit` predates that announcement and still says
December 10 at 23:59 CET. The newer deadline is also recorded in the public
`whitecircle/halo` repository's README and AGENTS.md at commit
`f46dfdbb0bd1217101ed308fd449485d0602d01e`, inspected on December 9.
That README retains the 1.3.0 image for submissions whose base predates 1.3.1,
so the image pin in this guide remains unchanged.
