#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
output=${HALO_EVAL_OUTPUT:-/tmp/fiche-prouvee-eval}
model_arguments=(--model Powlisher/qwen3-4b-fiche-prouvee)
for argument in "$@"; do
  case "$argument" in
    --model | --model=*) model_arguments=() ;;
  esac
done
if ((${#model_arguments[@]})); then
  set -- "${model_arguments[@]}" "$@"
fi
cd "$root"
# Official sealed replay:
#   --split decision|final --reveal --seed <inference-seed>
# Published sealed replay:
#   --split decision|final --published-seeds <path> --seed <inference-seed>
# Public jury replay on a newly generated lot:
#   --split decision|final --fresh-seed <public-data-seed> --seed <inference-seed>
python -m examples.fiche_prouvee.evaluate --output "$output" "$@"
