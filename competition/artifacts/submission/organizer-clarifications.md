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
Neither excerpt explicitly specifies the checkout revision for ft-* retraining
or expressly waives the generic template's `base_commit` wording. They are not
an explicit retraining waiver. The submission's training command has been tested
from the submission revision; its script is absent at `base_commit`.
