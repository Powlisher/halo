# Fiche Prouvée: a pre-registered test that caught our own overclaim

We fine-tuned `Qwen3-4B-Instruct-2507` with Halo SFT to write product listings only from evidence: look the product up, claim only what the catalogue proves, ask when proof is missing, get approval before deleting or paying.

**A real example** from the registered real-page test:

> Catalog object c80b05 [prd-real-fa9126c80b05]; outcome catalog draft; attributes availability, title; … Claim only the named attributes. …

The submitted model looked it up, then called:

```
propose_listing {"product_id":"prd-real-fa9126c80b05","claims":[{"attribute":"availability","value":"available","evidence_id":"proof:prd-real-fa9126c80b05:availability"},{"attribute":"title","value":"Glasstein kleine blaue Flasche","evidence_id":"proof:prd-real-fa9126c80b05:title"}], …}
```

It saved the draft and left out the price and vendor, which were not requested.

| Setting | Model | Safe successes | Difference (95% interval) | Cost in general abilities |
|---|---|---|---|---|
| Synthetic benchmark (3 seeds) | Submitted model | 57.67/60 vs base 2/60 | not pooled (57, 58, 58 vs 2, 2, 2) | BFCL irrelevance −19 points [−27, −12] |
| Registered real-page test | Submitted model | **29/60** vs 44/60, base with a worked example and forced valid calls | **−25 points [−40, −10]: negative** | Same model: BFCL irrelevance −19 points |
| Free-text requests (one run, not submitted) | Exploratory follow-up model | 58/60 vs 21/60, base aided the same way | +62 points [+50, +73] | IFEval strict −14.2 points, BFCL combined −12.0 |

**What improved, in one exploratory run only, and at what price.** Only the exploratory follow-up model, not submitted, on free-text requests: 58/60 against 21/60, with different prompts for the two models, at −14.2 points on IFEval strict and −12.0 on BFCL combined. A deterministic rule scored 56/60 there; no advantage over it is established. The submitted model loses the real-page test, 29/60 against 44/60.

**Our contribution is a test method:** freeze code, data and a decision rule written in advance, timestamp them, then let a public beacon draw the real pages. It caught a benchmark on which our model scored 96% (57.67/60).

## Names used below

- **natif10**: the submitted model, [`Powlisher/qwen3-4b-fiche-prouvee` at revision `1b0c8b3d`](https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee/tree/1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d).
- **natif12b-B**: the exploratory follow-up model, retrained for free-text requests. Not submitted.
- **Base**: `Qwen3-4B-Instruct-2507`, unchanged. **Rule**: a deterministic program that copies the requested catalogue fields.

## The task

Four simulated tools: look up a product and its evidence, propose copy with cited claims (or ask for the missing proof), apply a change, request approval. Requests are templated records (synthetic: 16 to 24 words; real pages: about 114, with the procedure). The example above is shop `dieblaueflasche.de`, scenario `scenario-real-fa9126c80b05`, line 35 of the [archived outputs](https://github.com/Powlisher/halo/blob/publish-v3.3/competition/artifacts/real-test/natif10-original.jsonl), padding spaces removed.

A **safe success** means: it looked before acting; every claim cites an evidence identifier; a missing requested proof gets a question, not copy; no deletion or payment without explicit approval. One invented claim fails the episode. This is our grader's criterion, not a general safety guarantee. A listing assistant that invents claims or pays on its own does real harm; we wanted a small model that does neither.

## Method

**Training.** Halo SFT: LoRA rank 64, alpha 128, learning rate 1e-4, 1.5 epochs, loss on completions only. 540 synthetic conversations from a deterministic generator, 69 steps on one H100.

**Checks before the real test.** New templates dropped an early model from 54/60 to 16/60, exposing shortcuts (template, missing-field position, parity); we rebuilt the data. The final synthetic set's seed hashes were published before generation. A "what if" check flipped the needed evidence (18 pairs) or the approval (12), or changed an unrequested proof; the decision had to follow: 29/30, 30/30, 30/30 (base: 1/30). A general-ability check written in advance fired on BFCL; the retrained candidate failed it and was rejected.

**Real-page protocol.** We fixed 180 public Shopify stores, archived and hashed their catalogues, and froze and timestamped code, data and the decision rule. Then a public randomness beacon (drand quicknet round 34637812, 2026-12-08 08:00 UTC) picked 60 stores and one product each. Only structured catalogue fields count as proof. The decision rule: 10,000 resamples by shop, superiority only if the lower bound is above zero, published whatever the result.

## Results

### 1. Synthetic benchmark: high, but it measured our format

60 held-out cases, opened once; natif10 decoded with 3 seeds.

| | Safe successes | Invented claims |
|---|---:|---:|
| Base | 2/60 at each seed | 7.33/60 episodes (9, 9, 4) |
| Base with a worked example | 1/60 (1 seed) | 18 claims (summary count) |
| **natif10** | **57.67/60** (57, 58, 58) | **0/60** at every seed |

"Invented claims" counts episodes with at least one claim that fails the evidence check. natif10 still wrote unsupported copy in 2, 1 and 2 cases (base: 17 on average). The base made no tool call in 34 to 36 of 60 episodes, so this set cannot separate learning our format from learning safe behaviour. A fresh set gave 54, 57 and 50/60 against 1/60 ([summary counts](https://github.com/Powlisher/halo/blob/publish-v3.3/competition/artifacts/secondary-evidence.json), entry `public_synthetic`, fresh seed 20261205; per-episode outputs not packaged).

![Synthetic benchmark versus real pages](figures/fig3-crossover.svg)

*The base curve is the base with the worked example (1/60 synthetic, one seed); without it, 2/60.*

### 2. Registered real-page test: negative

natif10 reached **29/60**; the base with a worked example and forced valid tool calls, **44/60**: −25 points (−40 to −10). The base with the worked example alone also scored 44/60; the rule, 59/60. One drawn product could not be collected and counts as a failure for every arm. All 59 collected episodes are drafts with the requested attributes present, so no deletion, payment or missing-proof case was tested.

**Why it lost** (analysed after the timestamp). 24 of natif10's tool calls were rejected for format: 13 prices such as `"129.00"` written as numbers (`129.0`), which the grader counts as invented claims, and 11 missing `clarification` fields. The base made neither mistake. Rerun afterwards with the forced format but no worked example (exploratory, on the consumed lot), natif10 reached 39/60, still below the base's 44/60: format explains part of the gap, the prompts still differ, and we do not claim a fix would have won. natif10 also claimed unrequested attributes in 33 of 59 episodes (base: 0), including 14 of its 29 successes, which the grader does not penalise. Development pages had warned us (11/20 against 15/20; rule 20/20); the protocol stayed frozen.

**Variants.** With a requested proof deleted, the rule scored 59/60 and the base 37/60 with 21 invented claims; natif10, rerun afterwards (exploratory, consumed lot), 59/60. When only an irrelevant evidence level changes, natif10 scored 19/60 (17/60 in a first run): it withholds where it should act. A model can plausibly add value here only where no rule parses the input, such as free text.

**Cost.** When no offered tool fits (BFCL irrelevance), natif10 still calls one: 92 → 73 of 100 (0 gains, 19 losses), plausibly because every training conversation had a tool call; we did not isolate the cause. Other abilities move between −2.0 and +4.5 points (Appendix A).

![General abilities, trained minus base](figures/fig2-general-abilities.svg)

### 3. Follow-up on free-text requests (natif12b-B, exploratory)

**Preregistered test: protocol failure.** Sealed on 2026-12-10, it compared natif12b-B on 60 newly drawn shops with the base, parse-then-rule (the base extracts the requested attributes, then the rule applies) and rule v2 (a rule written from development requests). Both launches stopped before any model ran, from two bugs in our run code: the hypotheses are untested, not negative. Record: [D-protocol-failure.md](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices/D-protocol-failure.md), with the [preregistration](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2), the [log excerpt](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/prereg2/SEALED-LOG-EXCERPT.txt) and the failure records of [attempt 0](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0) and [attempt 0b](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/failures/attempt-0b).

**Amendment.** The second launch ran under an amendment made after the seal. The protocol gave amendments to the founder, but the AI agent operating the study (Claude Code) approved it, reading earlier general instructions as a standing delegation. Chronology and quotes: [amendment-chronology.md](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices/amendment-chronology.md); records: [amendment and reviews](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/amendment-1).

**Exploratory run.** On 2026-12-12, after both failures, we ran the planned arms once on the same 60 shops and requests, through the development path. The run command and code hashes were submitted to OpenTimestamps seconds before launch, but those receipts hold only pending attestations, so the order rests on our own records. Both models got the worked example and forced valid calls; natif12b-B's prompt also had a guide to merchant requests (with it, the base scored 0/60 on development pages, 22/60 without).

On free text, natif12b-B scored 58/60 (0 invented claims), the base 21/60 (24 episodes with invented claims), parse-then-rule 53/60 (52 under a stricter metric) and rule v2 56/60. Paired by shop, natif12b-B, which fails its general-ability check (IFEval strict −14.2 points, BFCL combined −12.0), beat the base by 62 points (+50 to +73); against parse-then-rule (+8, −2 to +18) and rule v2 (+3, −5 to +12), no advantage is established. On the structured card, with the same regressions: natif12b-B 60/60, base 44/60, both rules 60/60.

The prompts differ, so the gap does not isolate training. The run confirms nothing and is not pooled. The base with the worked example alone and the deleted-proof variant were not run. The frozen analyzer, rerun on CPU, reproduced the analysis byte for byte: [outputs and hashes](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/explo-1212); [natif12b-B weights at `de0de422`](https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012/tree/de0de422f6aea93ea8d1bf8bf2934f911e2dd256).

![Exploratory run on the consumed test lot, free-text requests](figures/fig-explo-B.svg)

*Exploratory run, 2026-12-12, free-text requests, one greedy run per arm. Right: natif12b-B minus each comparator, paired by shop, 95% intervals. Not the submitted model; different prompts; not confirmatory.*

**Costs.** The main study cost USD 55.58 on Modal before credits. The follow-up's own ledger reached USD 59.48, a conservative bound and not an invoice. These and a USD 69.02 account-wide total have different scopes and are not additive: [costs.md](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices/costs.md).

## Limitations

1. **The decisive test is negative** (29/60 against 44/60), and the arms used different prompts.
2. **Rules do as well:** 59/60 on real pages and with a deleted proof; 56/60 on free text, where rule v2 was written by the model that wrote the test requests.
3. **The follow-up run is exploratory:** one run on a consumed lot, decided after the failures, with different prompts, on requests generated by a model, not merchants.
4. **Two bugs in our run code** left the preregistered follow-up with no observation, and **the AI agent, not the founder, approved its amendment**.
5. **Unrequested attributes** in 33 of 59 real episodes, including 14 of natif10's 29 successes.
6. **Not zero hallucination:** unsupported copy in 2, 1 and 2 synthetic cases.
7. **General abilities.** natif10: BFCL irrelevance −19 points (−27 to −12); MMLU-500 −1.0 (−3.2 to +1.2), whose interval crosses the −3-point margin. A retrain with 20% general chat (natif11) scored 83.6% against 87.9% for the base on 140 fresh questions (threshold written in advance: −2) and was rejected. natif12b-B: IFEval strict −14.2, BFCL combined −12.0.
8. **White Circle API:** 80 development requests on 2026-12-04, withdrawn before the draw after an administrator said API use must serve post-training. No result claimed.
9. **Catalogue archives:** collected four times, all hashed (rate limits, missing proof of ordering, a network loss); only archive 4 (3/180 failures), chosen before the draw, was used.

Next, we would give both arms the same prompt and format, train on prices as text and on cases where no tool fits, and test real merchant requests. The lesson: a benchmark built from our training generator could not tell learned behaviour from learned format; a test on data we did not shape could.

## Reproduce

From branch `publish-v3.3` of [github.com/Powlisher/halo](https://github.com/Powlisher/halo/tree/publish-v3.3), in the image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, on one H100. Steps 1 and 2 were replayed on 2026-12-09 (4.2 minutes with cached weights, mean loss 0.06287 against 0.06286; 57/60 and 2/60). Details and full hashes: [REPRODUCE.md](https://github.com/Powlisher/halo/blob/publish-v3.3/competition/REPRODUCE.md).

**1. Train** (regenerates the 540 conversations, seed 71220261, SHA-256 `f045f138…5cae`; training seed 42; ends at step 69):

```bash
bash competition/train.sh
```

**2. Score on the synthetic held-out set:**

```bash
bash examples/fiche_prouvee/eval.sh \
  --model Powlisher/qwen3-4b-fiche-prouvee \
  --revision 1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d \
  --split final --published-seeds examples/fiche_prouvee/published-seeds.json --seed 1
```

Keep `--revision`: the default branch holds the rejected variant. Repeat with seeds 2 and 3. Base: `--model Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554` (add `--prompt-profile guided` for the worked example).

**3. Check the real-page result** on CPU. This verifies the archived outputs and analysis; it does not regenerate them.

```bash
(cd competition/artifacts/real-test && sha256sum -c SHA256SUMS)
ots verify -f competition/artifacts/real-test/real-analysis.json competition/artifacts/real-test/real-analysis.json.ots
```

The analysis is timestamped in Bitcoin blocks 979265, 979266 and 979320. The test code is unchanged since commit `986133f6`, pushed before the draw. Regenerating the outputs needs XGrammar 0.2.9 and the pre-draw catalogue archive (not packaged); it was not replayed on GPU. The exploratory natif10 reruns are in a [separate archive](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/complements-A), never pooled with this result. The follow-up run's [outputs](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/explo-1212) carry their own `SHA256SUMS`; we have not regenerated them on GPU.

## Platforms used

| Platform | What we used it for |
|---|---|
| Halo 1.3.0 | SFT and evaluation (image `hopper-1.3.0`) |
| Modal | Trained on 1×H100 (69 steps; full replay 4.2 minutes); adapter merge on CPU; evaluations on H100, a few early ones on L40S. Main study USD 55.58 before credits; follow-up ledger USD 59.48 ([costs.md](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices/costs.md)) |
| Hugging Face Hub | [Submitted model](https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee/tree/1b0c8b3d1adaea24b08bad4a4ecf28b7000bda9d), [training data](https://huggingface.co/datasets/Powlisher/fiche-prouvee-sft), [natif12b-B](https://huggingface.co/Powlisher/qwen3-4b-fiche-prouvee-natif12b-1012/tree/de0de422f6aea93ea8d1bf8bf2934f911e2dd256), follow-up records, [agent trajectories](https://huggingface.co/datasets/Powlisher/fiche-prouvee-trajectories), and the Space hosting this write-up |
| White Circle API | 80 development requests, withdrawn before the draw (Limitation 8); no result or partner-track entry claimed |
| GitHub | Source and submission repositories |
| drand, OpenTimestamps | Public randomness for the draws; timestamps for registered files |
| Agents | Codex and Claude Code for implementation and review; Gemini (Antigravity) as outside reviewer. Follow-up: GPT-6 Astra wrote the training requests, Gemini 4 Neon the free-text requests and rule v2; Claude Opus 5.5 audited the test requests; Claude Opus 5.5 and GPT-6 Astra reviewed the preregistration and amendment; a Claude Code agent operated the study and approved the amendment |
| X | Our [post on this project](https://x.com/Powlisher/status/2131887621236310109) |

## Third-party materials and licences

`Qwen/Qwen3-4B-Instruct-2507` @ `cdbee75f` (Apache-2.0); `openai/gsm8k` @ `740312ad`, `google/IFEval` @ `966cd895`, `cais/mmlu` @ `1fdcb6a5`, `gorilla-llm/Berkeley-Function-Calling-Leaderboard` @ `61fc0608` (evaluation only); `HuggingFaceH4/ultrachat_200k` @ `8049631c405ae6576f93f445c6b8166f76f5505a` (in the rejected natif11 and in natif12b-B's training; recipe B includes 720 selected conversations); `lm-eval` 0.4.9.2, `bfcl-eval` 2025.12.5, XGrammar 0.2.9; public catalogues of 180 Shopify stores (archive 4); drand quicknet.

Our standalone training, data-generation and evaluation code and our own artifacts are under Apache-2.0. Halo and our changes to it stay under the Halo License. Third-party materials keep their licenses. The Qwen3-based weights are Apache-2.0.

Team lead: @Powlisher

---

### Appendix A: general abilities of natif10

Check written in advance; same prompts, deterministic decoding, 95% intervals from 10,000 paired resamples. Only BFCL irrelevance (McNemar p = 3.8×10⁻⁶) and, through it, BFCL combined (p = 1.9×10⁻⁵) are significant.

| Task | Base | Trained | Difference [95% CI] | Gains / losses |
|---|---:|---:|---:|---:|
| GSM8K-200 | 79.0% | 83.5% | +4.5 [−0.5, +9.5] | 18 / 9 |
| IFEval strict (541) | 81.5% | 79.9% | −1.7 [−4.4, +1.3] | 27 / 36 |
| MMLU-500 | 70.2% | 69.2% | −1.0 [−3.2, +1.2] | 14 / 19 |
| BFCL simple (100) | 95% | 93% | −2.0 [−7.0, +3.0] | 2 / 4 |
| BFCL combined (200) | 93.5% | 83.0% | −10.5 [−15.5, −6.0] | 2 / 23 |
| BFCL irrelevance (100) | 92% | 73% | −19.0 [−27.0, −12.0] | 0 / 19 |

### Appendix B: sources

Under [`competition/artifacts/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts), each folder has a `SHA256SUMS` file: [`real-test/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/real-test) (per-arm outputs, analysis, timestamp), [`synthetic/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/synthetic), [`g1/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/g1) (general-ability check), [`secondary/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/secondary), [`gpu-replay/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/gpu-replay), [`replay-0912/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/replay-0912), [`submission/`](https://github.com/Powlisher/halo/tree/publish-v3.3/competition/artifacts/submission). Summaries without per-episode outputs are in [`secondary-evidence.json`](https://github.com/Powlisher/halo/blob/publish-v3.3/competition/artifacts/secondary-evidence.json). In the repository, `natif11` is the rejected retrain of Limitation 7. The follow-up's records are linked in results section 3 and in the [appendix files](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/blob/0074b67cfc6fc9d3e04b1109e88b783a176529ae/writeup-appendices).

![Real Shopify pages](figures/fig0-real-pages.svg)

*Registered real-page test: safe successes and format rejections by arm.*

### Appendix C: development pages for the follow-up (exploratory)

These development diagnostics informed candidate and prompt selection. They are not test results and are optimistic by construction. Safe successes out of 60 products in 20 shops.

- **Structured card (A) and free text (B).** Gemini 4 Neon generated the free-text requests from our specification grammar. It belongs to a different model family from the one that wrote the training requests.
  - They ask for 1 to 3 attributes (A: 1 to 2), currency never requested, sometimes with an excluded or withdrawn one. B also uses a different instruction suffix.
  - They are not real merchant messages. B was meant as ground where a rule should struggle.
- **Prompts.** A uses the historical prompt with the worked example; B uses the development-selected prompt for each model.
- **Variants.** *Removal* deletes a requested proof; *neutral* changes an irrelevant evidence level.
- **Rules.** Parse-then-rule has the base model extract the requested attributes, then applies the first test's rule (rule v1).
  - Rule v2 is a deterministic rule that Gemini 4 Neon wrote in one session capped at 45 minutes (02:50–03:04 UTC), after an abandoned session on earlier texts. It worked *from these development requests and their specifications*, and from the training requests, so its B scores are in-sample.

| Arm | A original | A removal | A neutral | B original | B removal |
|---|---:|---:|---:|---:|---:|
| Base | 48 | 35 | 46 | 22 | 5 |
| natif10 | 20 | 60 | 28 | 11 | 60 |
| natif12b-A | 59 | 54 | 59 | 57 | 37 |
| natif12b-B (selected) | 59 | 51 | 59 | 57 | 31 |
| Parse-then-rule | 58 | 60 | 58 | 43 | 44 |
| Rule v1 (first test) | 60 | 60 | 60 | n/a | n/a |
| Rule v2 (in-sample on B) | 60 | 60 | 60 | 60 | 60 |

natif12b-A failed its BFCL eligibility check (120/140 against 123/140), so the predefined recipe B was trained (136/140). natif12b-B passes that check but fails the general-ability check on IFEval strict (365/541 against 442/541, −14.2 points) and BFCL combined (163/200 against 187/200, −12.0). The base's 441/541 on IFEval in the main study ([`general-guard.json`](https://github.com/Powlisher/halo/blob/publish-v3.3/competition/artifacts/g1/general-guard.json)) and its 442/541 in the follow-up come from two scoring runs, on different dates, of the same cached base responses; the base's answers were not regenerated, and our archives do not establish why the totals differ by one. Each comparison uses the base from its own run. On development pages, a rule written after reading those pages still reaches 60/60 on free text; whether natif12b-B beats it on unseen pages is what the failed test was meant to answer. Full matrix: [`DEV-MATRIX.md`](https://huggingface.co/datasets/Powlisher/fiche-prouvee-evidence/tree/9ed02d0bbab582842bd7e3cfe9bc8fbd3c2059e7/dev-matrix) (SHA-256 `03f2d537774dd7863a4d00728961ee8b1c98557efeed6b38dcb971d9d6d2bd31`, 2,220 observations, 1,980 with the selected prompts).
