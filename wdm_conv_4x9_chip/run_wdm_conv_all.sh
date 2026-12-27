#!/usr/bin/env bash
set -euo pipefail
PY=/home/segatto/miniforge3/envs/photonic/bin/python
MPI=/home/segatto/miniforge3/envs/photonic/bin/mpirun
BASE=/home/segatto/Projetos/OpenPIC-Ecosystem-CPC/wdm_conv_4x9_chip
LOG="${BASE}/wdm_conv36.log"

echo "=== START WDM 4x(3x3) PHOTONIC CONV CHIP $(date) ===" > "${LOG}"

echo "--- STEP 1: Open-Source FEM + 3D-FDTD (MPI-12) ---" >> "${LOG}"
/usr/bin/time -v "${MPI}" -np 12 "${PY}" -u "${BASE}/step1_modal_and_mmi_3d.py" >> "${LOG}" 2>&1

echo "--- STEP 2: Ansys Lumerical MODE + 3D-FDTD ---" >> "${LOG}"
/usr/bin/time -v "${PY}" -u "${BASE}/step2_lumerical_3d_paired.py" >> "${LOG}" 2>&1

echo "--- STEP 3: MNIST 10,000-Test JAX + 36-Ring GDSII + KLayout DRC ---" >> "${LOG}"
/usr/bin/time -v "${PY}" -u "${BASE}/step3_mnist_conv_jax_and_gds.py" >> "${LOG}" 2>&1

echo "=== ALL WDM 4x(3x3) CONV CHIP STAGES DONE $(date) ===" >> "${LOG}"
