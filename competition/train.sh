#!/usr/bin/env bash
set -euo pipefail
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"
output=$(mktemp -d /tmp/fiche-prouvee-retrain.XXXXXX)
python -m examples.fiche_prouvee.generate --output "$output/data"
python -m examples.fiche_prouvee.prepare_training_data --mode natif10 \
  --source "$output/data/train.sft.jsonl" --output /tmp/fiche-prouvee-train.sft.jsonl
halo launch sft examples/sft/qwen3/qwen3-4b-fiche-prouvee-lora.yaml -n 1 \
  --report_to=none --seed=42 --model_revision=cdbee75f17c01a7cc42f958dc650907174af0554 \
  --output_dir="$output/adapter"
# The recorded recipe finishes at step 69; a different step count is a replay failure.
halo run merge-peft-adapters --adapter_dir "$output/adapter/checkpoint-69" \
  --output_dir "$output/merged" --dtype bfloat16 --max_shard_size 2GB \
  --base_revision=cdbee75f17c01a7cc42f958dc650907174af0554
printf 'Merged checkpoint: %s/merged\n' "$output"
