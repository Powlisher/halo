#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
output=${HALO_EVAL_OUTPUT:-/tmp/fiche-prouvee-eval}
cd "$root"
python -m examples.fiche_prouvee.evaluate --output "$output" "$@"
