#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
python="$repo/.venv/bin/python"
cd "$here"
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
scratch="$(mktemp -d "$here/.runtime.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
export MPLCONFIGDIR="$scratch/matplotlib" XDG_CACHE_HOME="$scratch/cache" TMPDIR="$scratch"
for script in 01_build_p_he_primary.py 02_run_baseline_cascade.py 03_site_atmosphere_separation.py; do
    "$python" -B "$here/$script"
done
"$python" -B "$here/verify_all.py" | tee "$here/results/verification.log"
