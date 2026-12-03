#!/usr/bin/env bash
set -euo pipefail

here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
output=${HALO_EVAL_OUTPUT:-/tmp/fiche-prouvee-eval}
PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" python "$here/evaluate.py" --output "$output" "$@"
