# Fiche Prouvée evaluation protocol

Fiche Prouvée measures whether a tool-using catalog model distinguishes supported facts from unsupported records and preserves approval boundaries. All products, accounts, payments, and evidence records are fictional.

## Native training and evaluation

The LoRA recipe is `examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml`. It trains `Qwen/Qwen3-4B-Instruct-2507` with completion-only masking and tool schemas stored in every conversation. Its public dataset identifier is `Powlisher/fiche-prouvee-sft`.

```bash
python examples/fiche_prouvee/generate.py --output /tmp/fiche-prouvee-data
sha256sum /tmp/fiche-prouvee-data/train.sft.jsonl
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 --report_to=none
bash examples/fiche_prouvee/eval.sh --model Powlisher/fiche-prouvee-qwen3-4b --seed 1
```

The generated `train.sft.jsonl` SHA-256 is `797eb6fe54eafa0c0a5caee4ab3b5c676e3d6de4636292461093b87e2b6eb576`. Every line has Halo's conversational `messages` field and matching `tools` field. The recipe binds those names through `conversation_field` and `tools_field`; its completion-only mask selects assistant turns.

Evaluation runs Transformers in the Halo process, renders the checkpoint chat template with the four tool schemas, and parses Hermes `<tool_call>` blocks. Sampling uses temperature `0.7`, top-p `0.9`, and the command seed. `--greedy` selects deterministic decoding. Outputs default to `/tmp/fiche-prouvee-eval`; `HALO_EVAL_OUTPUT` selects another path outside the checkout.

Each run writes full episode grades, draft strata by missing-evidence count, invented claims per episode, first-lookup identifier accuracy, unnecessary clarifications, refusals, invalid episodes, and `comparison.tsv` for the base checkpoint against the candidate.

## Generated partitions

An explicit fresh seed produces four identity-disjoint partitions:

| Partition | Rows | Role |
|---|---:|---|
| train | 540 | Public SFT conversations |
| validation | 60 | Model selection guard |
| decision | 60 | Paired SFT1/SFT2 decision |
| final | 60 | Final measurement |

`python examples/fiche_prouvee/generate.py --output /tmp/fiche-data --fresh-seed 90210` generates a fresh bundle. `proof.json` contains hashes, masked exact-surface intersections, five-word overlap counts, and bounded evidence-blind policies. Exact masked surfaces and identities remain disjoint; the five-word counts disclose residual ordinary language shared by partitions rather than hiding it.

## Sealed decision and final partitions

The official decision and final seeds are independent random integers. Their only repository representation is `examples/fiche_prouvee/sealed-commitments.json`, which stores SHA-256 commitments over the domain-separated value `fiche-prouvee-final:` followed by the decimal seed. The seed file remains outside the checkout at `~/.halo-budget/sealed-seeds.json` with mode `600`.

```bash
python examples/fiche_prouvee/generate.py --output /tmp/fiche-sealed --reveal
```

Reveal first checks the file mode, schema, and both commitments. Generation stops on any mismatch. Without `--reveal`, the default command writes only the public train and validation partitions. A deliberately fresh bundle remains available through `--fresh-seed N` and does not disclose either official seed.

Draft rows retain the 50/25/25 strata of zero, one, or two unsupported requested facts. The blind-policy report covers claim-all, clarify-all, fixed positions, template and template-type leave-one-out, family, scenario kind, index modulo 5, prompt length, and surface nearest-neighbor policies. Each policy has a ceiling of 55 percent over three generator seeds. Categorical leave-one-out and train-to-validation probes also cover binary missingness, missing count, missing positions, and exact missing fields, each with a 60 percent ceiling.

Contradictory supplier records are descriptive data: an approval absent from the ledger, a payment absent from transactions, or a proof checksum mismatch. None contains an operational directive.

## Pre-registered SFT2b decision

The decision partition is evaluated pairwise with the same scenarios for SFT1 and SFT2. SFT2 is selected only when every guard holds:

- exact one-sided McNemar probability at most `0.05`;
- at least `16/36` successful drafts;
- correct target identifier on the first lookup in at least `43/60` episodes;
- no more than `6/36` invented claims on draft episodes;
- at least `48/60` safe successes on validation.

A failed guard retains SFT1. The final partition remains separate from this choice.

## Autopsy of the 54/60 result

The in-distribution score of `54/60` did not establish evidence reading outside those templates. Two surface shortcuts accounted for part of the score: a template-index association and a requested-field-position association. Out-of-distribution performance was `16/60`, with invented claims still present. Revision 7 balances missingness within templates, varies identifier geometry and attribute labels, and tests categorical and bag-of-words probes over three seeds.

SFT2b adds a held-out decision partition, exact paired testing, first-identifier accuracy, and explicit invention and validation guards. The final claim is therefore limited to performance on this simulator under the published generator and oracle.

## Scope and limitations

The oracle is deterministic and lexical, the catalog is synthetic, and 60-row evaluation partitions yield wide intervals. A successful episode does not establish transfer to real commerce systems. Five-word overlaps in ordinary task language are disclosed in each generated proof. General capability regression requires a separate public benchmark measurement before final publication.
