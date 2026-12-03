#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
output=${HALO_EVAL_OUTPUT:-/tmp/fiche-prouvee-eval}
cd "$root"
# Official sealed replay:
#   --split decision|final --reveal --seed <inference-seed>
# Public jury replay on a newly generated lot:
#   --split decision|final --fresh-seed <public-data-seed> --seed <inference-seed>
python -m examples.fiche_prouvee.evaluate --output "$output" "$@"
