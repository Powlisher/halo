# Fiche Prouvée

The preregistered real-page TEST is negative: trained model 29/60 against
44/60 for the guided constrained base on 60 Shopify pages from the public draw.
The gain is -0.25, with CI95 [-0.40, -0.10]; superiority_claim_allowed is false.

Track: `ft-hf`. Best-use track: `modal`. Team lead: @Powlisher.
Base model: `Qwen/Qwen3-4B-Instruct-2507`. Public branch target:
`Powlisher/halo:remise-0812`; publication is pending. `final_review` is false.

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
records commands, amounts and limits.

## Acknowledgment

Rules read and accepted by @Powlisher, 2026-12-03. The model and dataset have
been public since December 9, 2026; anonymous access to both and the pinned
candidate revision is verified. Writeup, X post, scanned agent trajectories
and App coverage of both repositories remain to be completed or verified
before final review.
