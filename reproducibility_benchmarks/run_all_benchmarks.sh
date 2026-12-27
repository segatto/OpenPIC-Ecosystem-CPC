#!/usr/bin/env bash
set -euo pipefail
NP="${1:-12}"
PY="${2:-/home/segatto/miniforge3/envs/photonic/bin/python}"
MPIRUN="$(dirname "${PY}")/mpirun"
[ -x "${MPIRUN}" ] || MPIRUN="$(command -v mpirun)"
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== OpenPIC-Ecosystem Rigorous 10-Benchmark Suite (MPI ranks=${NP}) ==="
date

# FEM-only benchmarks (single process)
for d in 01_Pfeiffer2016_SiN 03_Cong2018_MZM_Rib 05_Gao2022_LNOI 10_Yang2014_SiN_MDM; do
    echo "--- Running ${d} (Open-Source FEM) ---"
    "${PY}" "${BASE_DIR}/${d}/run_opensource.py"
    if [ -d "/home/segatto/lumerical/v261/api/python" ]; then
        echo "--- Running ${d} (Ansys Lumerical MODE) ---"
        "${PY}" "${BASE_DIR}/${d}/run_lumerical.py"
    fi
done

# MPI-parallel 2D/3D FDTD benchmarks
for d in 07_Qian2006_TIR_Bend 08_Zhang2024_ADMRR 04_Zhu2018_ADC_WDM 02_Guan2014_SWG_Pol 06_Ma2013_Crossing 09_Yi2023_DualBand_MMI; do
    echo "--- Running ${d} (Open-Source MPI-${NP}) ---"
    "${MPIRUN}" -np "${NP}" "${PY}" "${BASE_DIR}/${d}/run_opensource.py"
    if [ -d "/home/segatto/lumerical/v261/api/python" ]; then
        echo "--- Running ${d} (Ansys Lumerical FDTD) ---"
        "${PY}" "${BASE_DIR}/${d}/run_lumerical.py"
    fi
done

echo "=== ALL 10 RIGOROUS BENCHMARKS COMPLETED ==="
date
