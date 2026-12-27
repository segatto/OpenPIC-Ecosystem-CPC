#!/usr/bin/env bash
set -euo pipefail
PY=/home/segatto/miniforge3/envs/photonic/bin/python
MPI=/home/segatto/miniforge3/envs/photonic/bin/mpirun
BASE=/home/segatto/Projetos/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks
LOG="${BASE}/fdtd_fix0609.log"
echo "=== START FIX 06 & 09 $(date) ===" > "${LOG}"
for d in 06_Ma2013_Crossing 09_Yi2023_DualBand_MMI; do
    echo "--- $(date) | ${d} Open-Source MPI-12 (fixed mp.Prism) ---" >> "${LOG}"
    "${MPI}" -np 12 "${PY}" -u "${BASE}/${d}/run_opensource.py" >> "${LOG}" 2>&1
done
echo "=== FIX 06 & 09 DONE $(date) ===" >> "${LOG}"
