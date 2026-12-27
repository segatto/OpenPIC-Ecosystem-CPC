#!/usr/bin/env bash
set -euo pipefail
PY=/home/segatto/miniforge3/envs/photonic/bin/python
MPI=/home/segatto/miniforge3/envs/photonic/bin/mpirun
BASE=/home/segatto/Projetos/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks
LOG="${BASE}/fdtd_remaining_3d.log"
echo "=== START REMAINING 3D $(date) ===" > "${LOG}"
for d in 02_Guan2014_SWG_Pol 06_Ma2013_Crossing 09_Yi2023_DualBand_MMI; do
    echo "--- $(date) | ${d} Open-Source MPI-12 ---" >> "${LOG}"
    "${MPI}" -np 12 "${PY}" -u "${BASE}/${d}/run_opensource.py" >> "${LOG}" 2>&1
    echo "--- $(date) | ${d} Ansys Lumerical ---" >> "${LOG}"
    "${PY}" -u "${BASE}/${d}/run_lumerical.py" >> "${LOG}" 2>&1
done
echo "=== ALL 10 BENCHMARKS 100% DONE $(date) ===" >> "${LOG}"
