#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=.venv/bin/python
phase=workplace/phase2_formal_pipeline
phe=workplace/p_he_site_atmosphere
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
if [[ ! -x "$py" ]]; then
    echo 'Create .venv and install requirement.txt first. See README.md.' >&2
    exit 1
fi
check_db() {
    "$py" scripts/repository/fetch_mceq_database.py --check-only
}
case "${1:-help}" in
    spectra)
        "$py" "$phase/exposure.py"
        "$py" "$phase/primary.py"
        ;;
    honda)
        "$py" scripts/test_honda_2014_primary.py
        "$py" scripts/build_honda_2014_primary.py
        "$py" scripts/build_honda_2014_primary.py --verify
        ;;
    phe)
        check_db
        "$py" "$phe/01_build_p_he_primary.py"
        ;;
    phase-a)
        check_db
        bash "$phase/run_all.sh"
        ;;
    phase-b)
        check_db
        shift
        bash "$phase/phase_b/run.sh" "$@"
        ;;
    all)
        check_db
        "$py" "$phe/01_build_p_he_primary.py"
        bash "$phase/run_all.sh"
        bash "$phase/phase_b/run.sh"
        ;;
    *)
        echo 'Usage: bash run.sh {spectra|honda|phe|phase-a|phase-b|all}'
        exit 2
        ;;
esac
