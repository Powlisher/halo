# Fiche Prouvée

The preregistered real-page TEST is negative: trained model 29/60 against
44/60 for the guided constrained base on 60 Shopify pages from the public draw.
The gain is -0.25, with CI95 [-0.40, -0.10]; superiority_claim_allowed is false.
A preregistered follow-up on free-text requests (natif12b-B against the base, parse-then-rule and two rules) ended in protocol failure before any model ran, from two bugs in our run code; none of its hypotheses was tested, and an amendment approved by the operating AI agent, not personally by the founder, is disclosed in the writeup.

**Exploratory complement, not the submitted model.** The submitted model is
natif10 (`1b0c8b3d`). natif12b-B, a later retrain for free-text requests, is not
submitted. On December 12, 2026, one exploratory run reused the failed test's
already-drawn 60 shops: on free-text requests natif12b-B scored 58/60 against
21/60 for the base, +62 points with 95% interval [+50, +73], while keeping
general-ability regressions of IFEval strict -14.2 and BFCL combined -12.0 points.
A rule written from development requests scored 56/60 (+3, [-5, +12]), so no
advantage over rules is established; the two models also used different prompts.
This run is not confirmatory; details are in `extra.exploratory_followup`.

Track: `ft-hf`. Best-use track: `modal`. Team lead: @Powlisher.
Base model: `Qwen/Qwen3-4B-Instruct-2507`. Public branch target:
`Powlisher/halo:publish-v3.3`, published. `final_review` is true.

## What changed and why

Halo trains a LoRA on 540 deterministic conversations with product-evidence and
approval tools. Training targets lookup, clarification and approval sequences.
The generator, simulator and evaluation code live in `examples/fiche_prouvee/`.
The candidate and real-test protocol are frozen.

## Result and limits

Historically, on the same 60 synthetic cases, the base scores 2/60, the guided base scores 1/60
at inference seed 1 only, and the trained model scores 57, 58 and 58/60 at seeds
1, 2 and 3. Its mean is 57.67/60. These are repeated decodings,
not independent training runs. On this set, the base often made no tool call (34, 35, 36 of 60); only 1, 1, 0 outputs were graded invalid.
These counts do not isolate a tool-format effect; simulator enforcement must be
distinguished from the model's decisions.
Copy violations remain (2, 1, 2); this is not zero hallucination.

BFCL irrelevance regresses from 92/100 to 73/100 (-19 percentage points),
and MMLU from 351/500 to 346/500. On the separate real-page development pilot, trained scores 11/20,
constrained base and guided base 15/20 each. On the preregistered TEST, the
secondary guided base scores 44/60 original, 37/60 removal and 49/60 neutral.
The real TEST uses one greedy run per arm, with a guided constrained base and
the candidate's default prompt. The machine `result` describes the synthetic
benchmark replayed by `eval_command` over three inference seeds; the real
negative result is first in `points`. The principal interval uses 10,000
paired-shop bootstrap resamples, seed 2598987782. [REPRODUCE.md](REPRODUCE.md) links the included real-test records,
timestamp receipt, G1 reports and MMLU report, with SHA-256 verification commands.

The December 9, 2026 seed-1 replay after public release completed with candidate
57/60, 0 invalid and 0 invented-claim occurrences in 0 episodes
(historical: 57/60, 0 and 0). Before publication, the base replay scored 2/60
and was not rerun. One candidate attempt
after publication, no retry; the earlier HTTP 401 failure remains archived.
[REPRODUCE.md](REPRODUCE.md) records timings, costs and evidence.

## How to reproduce

In the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on one H100:

```bash
bash competition/train.sh
```

This regenerates and SHA-checks the data, trains the recorded recipe with seed 42,
and merges the adapter. A December 9, 2026 replay of `7de90538` on one H100
completed 69 steps and the merge in 4.194354 minutes. The published model is
unchanged. Timings, loss differences, the Modal job ID, evaluation commands and
validation results are in [REPRODUCE.md](REPRODUCE.md).
Real-test GPU/XGrammar integration remains unverified.

## What it builds on

Halo 1.3.0, Qwen3-4B-Instruct-2507, Transformers, TRL, PEFT and Accelerate;
XGrammar 0.2.9 for the separate real-page constrained comparator. Versions and
third-party evaluation datasets are listed in `submission.yaml`. Modal ran the
H100 training, CPU checkpoint merging, and evaluations on H100 and L40S
in isolated, reproducible jobs.
Reported usage for 69 Halo-named applications totals USD 55.57935756 before credits
for December 3-9, captured on December 9 at 09:30 UTC. This open-cycle subtotal
excludes generic HF helpers and workspace storage; the workspace summary does not
fully reconcile with it. [The usage snapshot](artifacts/submission/modal-usage-0912.json)
records commands, amounts and limits. The follow-up (natif12b-B, not submitted)
has its own Modal ledger, conservative bounds with retained reservations and not
an invoice: USD 54.41 after attempt 0b on December 10, then USD 59.48 after the
December 12 exploratory run. The account-wide total of USD 69.02 shown on
December 10 includes earlier spend. These dated scopes are not additive;
`extra.followup_costs` gives each one.

## Acknowledgment

Rules read and accepted by @Powlisher, 2026-12-03. The model and dataset have
been public since December 9, 2026; anonymous access to both and the pinned
candidate revision is verified. The scanned agent trajectories are public at
[Powlisher/fiche-prouvee-trajectories](https://huggingface.co/datasets/Powlisher/fiche-prouvee-trajectories).
The writeup is published on the Space and the X post is public; both are
linked below, and `final_review` is true. `WRITEUP.md` holds writeup v3.5.
GitHub App coverage of both repositories cannot be checked from this file.

## Publication links

Every link below is a public copy. Hashes are in `extra.publication_links`.

- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2/SEALED-LOG-EXCERPT.txt`: `SEALED-LOG-EXCERPT.txt` and its `.sha256` file.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2`: `PREREG-2-SEALED-4b2f7535.md`, seal manifest, its
  OpenTimestamps receipt and the two final review verdicts.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/amendment-1`: the `AMENDMENT-1` folder (adopted `AMENDMENT-1-v2.md`,
  rejected first draft, diffs, both verdicts, `APPROVAL-RECORD.md`).
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0`: attempt-0 record `TEST-PROTOCOL-FAILURE.json`.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0b`: attempt-0b record `TEST-0b-PROTOCOL-FAILURE.json`
  with `TEST-0b-RESULT.md`.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/dev-matrix`: `DEV-MATRIX.md` and the raw development files it binds.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/explo-1212`: outputs, analysis, `SHA256SUMS`, run code and launch
  receipt of job `explo-test-1112-gpu-01`.
- `https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012/tree/de0de422f6aea93ea8d1bf8bf2934f911e2dd256`: Hugging Face model
  `Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012` at `de0de422`, public, exploratory, not submitted.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/complements-A`: `complements-exploratoires-A-1012.tar.gz`, the exploratory natif10 reruns on the consumed test-1 lot.
- `https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices`: base URL of the writeup appendix folder in the
  `Powlisher/fiche-prouvee-evidence` dataset (`D-protocol-failure.md`,
  `costs.md`, `amendment-chronology.md`).
- `https://x.com/Powlisher/status/2131887621236310109`: the X post, also in `finetune.post`.

Writeup: https://huggingface.co/spaces/Powlisher/fiche-prouvee. X post: https://x.com/Powlisher/status/2131887621236310109.
