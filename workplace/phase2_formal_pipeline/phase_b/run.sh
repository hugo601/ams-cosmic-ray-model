#!/usr/bin/env bash
set -euo pipefail
folder=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$folder/.."
exec 9<"$folder"
flock -x 9
python="../../.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR
MPLCONFIGDIR=$(mktemp -d)
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
catalog=() era5=() benchmark=()
while (( $# )); do
    case "$1" in
        --honda-config)
            catalog+=("$1" "$2")
            benchmark+=(--primary-config "$2")
            shift 2
            ;;
        --era5-profiles)
            era5+=(--profiles "$2")
            shift 2
            ;;
        --era5-netcdf)
            era5+=(--netcdf "$2" "$3" "$4")
            shift 4
            ;;
        --honda-benchmark)
            benchmark+=("$1" "$2")
            shift 2
            ;;
        *)
            echo "Unknown Phase B option: $1" >&2
            exit 2
            ;;
    esac
done
"$python" -B verify_all.py
"$python" -B -m phase_b.primary_catalog "${catalog[@]}"
"$python" -B -m phase_b.site_study
"$python" -B -m phase_b.ams_uncertainty
"$python" -B -m phase_b.hadronic
"$python" -B -m phase_b.era5 "${era5[@]}"
"$python" -B -m phase_b.honda_benchmark "${benchmark[@]}"
"$python" -B -m phase_b.report
"$python" -B -m phase_b.verify --record
"$python" -B verify_all.py --phase-b
