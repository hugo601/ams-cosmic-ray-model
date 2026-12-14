#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$here"
exec 9<"$here"
flock -x 9
python="$here/../../.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR
MPLCONFIGDIR=$(mktemp -d)
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
for script in exposure primary cascade_response cascade_study endpoint_control group_crosscheck composition_report diagnostics; do
    echo "Phase A / $script"
    "$python" -B "$script.py"
done
"$python" -B verify_all.py --record
