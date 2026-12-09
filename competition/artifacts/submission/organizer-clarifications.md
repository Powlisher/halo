# Organizer clarifications for post-training

These excerpts are transcribed from the competition Discord/FAQ; no private link.
They are preserved here from `FAQ-NOTES-0412.md`, consulted on December 4, 2026,
with SHA-256 `c85cb2ff923845d34d4a8e5acb190aa1f1aac6d1e5804cdcdd2d37b37858d0e2`.
The source notes are not a primary Discord export. The exact quoted English text
below is retained; missing metadata has not been reconstructed.

## Training and evaluation commands

- Date: recorded on December 4, 2026; original message timestamp not preserved.
- Author or role: competition Discord administrator; name not preserved.
- Channel: competition Discord; channel name not preserved.
- Exact text:

> Run command is finetuning run and eval is eval

The official template at commit
`db5cca3f2f529557a50dc9c76d116469dfbbdb32`, `competition/submission.yaml`,
lines 48-49, states (comment prefixes and the line break removed):

> Apart from retraining and evaluating a model, the whole rerun has 30 minutes. In that time your command runs at least twice on the base commit and twice on yours, so keep it to a few minutes.

The same text is present at commit
`f46dfdbb0bd1217101ed308fd449485d0602d01e`, `competition/submission.yaml`,
lines 49-50. That template labels section 2 "every track" at line 45 and
also states at lines 51-52:

> The same command runs on the base commit, so use only scripts and config keys that exist there: Halo refuses a config key no config declares.

The latter sentence also appears at `db5cca3`, lines 50-51. At `f46dfdbb`,
`AGENTS.md`, line 211, the final-submission checklist says:

> The reproduce command works from a clean checkout, on the base commit and on the change.

## Evaluation checkout and models

- Date: FAQ updated December 3, 2026; consulted December 4, 2026.
- Author or role: competition organizers, FAQ; individual author not preserved.
- Channel: competition Discord FAQ; exact channel name not preserved.
- Exact excerpt:

> your eval runs from your submission, on the base model and on your checkpoint

## Scope of these statements

The first statement assigns training to `run.command` and evaluation to
`finetune.eval_command`. The second places evaluation in the submission checkout
and names the base model and submitted checkpoint as its two targets.
The template's "Apart from retraining and evaluating a model" and "In that time"
support reading the repeated base-commit runs as the 30-minute measurement,
separate from retraining and evaluation. Together with the administrator's
distinction, this is the textual basis for using the submission checkout for
ft-hf training. It is an interpretation: the generic same-command sentence,
"every track" heading and checklist do not state that qualification.

Training replay succeeds from the submission revision. Whether ft-hf
`run.command` must also execute at `base_commit` remains unresolved; the archived
organizer excerpts specify the evaluation checkout only. The training script
is absent at `base_commit`. No explicit organizer retraining waiver is claimed.
