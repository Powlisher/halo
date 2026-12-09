# Fiche Prouvée

The preregistered real-page TEST is negative: trained model 29/60 against
44/60 for the guided constrained base on 60 Shopify pages from the public draw.
The gain is -0.25, with CI95 [-0.40, -0.10]; superiority_claim_allowed is false.

Track: `ft-hf`. Best-use track: `modal`. Team lead: @Powlisher.
Base model: `Qwen/Qwen3-4B-Instruct-2507`. Final public branch prepared here:
`Powlisher/halo:remise-0812`; it has not been pushed. `final_review` is false.

## What changed and why

Halo trains a LoRA on 540 deterministic conversations with product-evidence and
approval tools. The model learns lookup, clarification and approval sequences.
The generator, simulator and evaluation code live in `examples/fiche_prouvee/`.
The frozen model is retained; this preparation changes no registered real-test file.

## Result and limits

On the same 60 synthetic cases, the base scores 2/60, the guided base scores 1/60
at inference seed 1 only, and the trained model scores 57, 58 and 58/60 at seeds
1, 2 and 3. Its mean is 57.666666666666664/60. These are repeated decodings,
not independent training runs. Tool-format failures contribute to the base gap;
simulator enforcement must be distinguished from the model's decisions.
BFCL irrelevance regresses from 92/100 to 73/100 (-19 percentage points),
and MMLU from 351/500 to 346/500. On the separate real-page development pilot, trained scores 11/20,
constrained base and guided base 15/20 each. On the preregistered TEST, the
secondary guided base scores 44/60 original, 37/60 removal and 49/60 neutral.
The principal interval uses 10,000 paired-shop bootstrap resamples, seed
2598987782. [REPRODUCE.md](REPRODUCE.md) links the included real-test records,
timestamp receipt, G1 reports and MMLU report, with SHA-256 verification commands.

## How to reproduce

In the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on one H100:

```bash
bash competition/train.sh
```

This regenerates and SHA-checks the data, trains the recorded recipe with seed 42,
and merges the adapter. The historical training loop took 141 seconds; total
command duration is unmeasured. The complete one-model evaluation command,
base substitution, inference seeds and CPU verification are in
[REPRODUCE.md](REPRODUCE.md). GPU execution of this revision remains unverified.

## What it builds on

Halo 1.3.0, Qwen3-4B-Instruct-2507, Transformers, TRL, PEFT and Accelerate;
XGrammar 0.2.9 for the separate real-page constrained comparator. Versions and
third-party evaluation datasets are listed in `submission.yaml`. Modal ran the
training, merge and evaluations; job IDs are in the manifest and provenance.

## Acknowledgment

Rules read and accepted by @Powlisher, 2026-12-03. Public model/data access,
writeup, X post, scanned agent trajectories and App coverage of both repositories
remain to be completed or verified before final review.
