#!/usr/bin/env bash
# ==============================================================================
# OpenPIC-Ecosystem Automated Installer for Debian / Ubuntu (x86_64)
# Installs Miniforge3 + isolated Conda environment `photonic` containing:
#   - femwell + scikit-fem + gmsh (2D vectorial modal FEM)
#   - pymeep + OpenMPI (2D/3D MPI-parallel FDTD)
#   - sax + jax (differentiable circuit modeling & photonic AI)
#   - gdsfactory + klayout (parametric GDSII layout & native C++ DRC)
#   - mcp / fastmcp + pydantic (typed Model Context Protocol bus)
# ==============================================================================
set -euo pipefail

ENV_NAME="${1:-photonic}"
MINIFORGE_DIR="${HOME}/miniforge3"

echo "=================================================================="
echo " OpenPIC-Ecosystem Installer (Debian/Ubuntu x86_64)"
echo " Target Conda environment: ${ENV_NAME}"
echo "=================================================================="

# 1. System build & MPI libraries (requires sudo only if missing)
if command -v apt-get >/dev/null 2>&1; then
    echo "[1/5] Checking Debian/Ubuntu system libraries..."
    MISSING_PKGS=()
    for pkg in curl wget git build-essential libopenmpi-dev openmpi-bin libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1; do
        dpkg -s "$pkg" >/dev/null 2>&1 || MISSING_PKGS+=("$pkg")
    done
    if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
        echo "  Installing missing apt packages: ${MISSING_PKGS[*]}"
        sudo apt-get update -qq
        sudo apt-get install -y "${MISSING_PKGS[@]}"
    else
        echo "  All required system libraries are already installed."
    fi
fi

# 2. Install Miniforge3 (conda + mamba) if not present
if [ ! -x "${MINIFORGE_DIR}/bin/conda" ]; then
    echo "[2/5] Installing Miniforge3 into ${MINIFORGE_DIR}..."
    INSTALLER="/tmp/Miniforge3-Linux-x86_64.sh"
    curl -fsSL "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" -o "${INSTALLER}"
    bash "${INSTALLER}" -b -p "${MINIFORGE_DIR}"
    rm -f "${INSTALLER}"
else
    echo "[2/5] Miniforge3 already present at ${MINIFORGE_DIR}."
fi

# shellcheck disable=SC1091
source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
SOLVER="conda"
command -v mamba >/dev/null 2>&1 && SOLVER="mamba"

# 3. Create isolated Conda environment with MPI-enabled PyMeep & scientific stack
echo "[3/5] Creating/updating Conda environment '${ENV_NAME}' (Python 3.12 + MPI PyMeep)..."
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "  Environment '${ENV_NAME}' already exists; updating core packages..."
    ${SOLVER} install -y -n "${ENV_NAME}" -c conda-forge \
        "python=3.12" "pymeep=*=mpi_openmpi_*" openmpi gmsh python-gmsh \
        numpy scipy matplotlib shapely h5py
else
    ${SOLVER} create -y -n "${ENV_NAME}" -c conda-forge \
        "python=3.12" "pymeep=*=mpi_openmpi_*" openmpi gmsh python-gmsh \
        numpy scipy matplotlib shapely h5py
fi

# 4. Install Python photonic packages inside the isolated Conda environment
echo "[4/5] Installing femwell, scikit-fem, SAX, JAX, gdsfactory, KLayout, and MCP SDK..."
conda activate "${ENV_NAME}"
python -m pip install --upgrade pip
python -m pip install \
    femwell scikit-fem meshio \
    jax jaxlib sax \
    gdsfactory klayout \
    mcp pydantic

# 5. Automated verification test across all five open-source engines
echo "[5/5] Verifying imports across all 5 open-source photonic engines..."
python - <<'PYEOF'
import importlib
mods = [
    ("femwell", "2D Vectorial Modal FEM"),
    ("skfem", "Finite Element Assembly"),
    ("meep", "MPI-Parallel FDTD"),
    ("sax", "S-Parameter Circuit Modeling"),
    ("jax", "Reverse-Mode Autodiff"),
    ("gdsfactory", "Parametric GDSII Layout"),
    ("klayout.db", "Native C++ KLayout DRC"),
    ("mcp", "Model Context Protocol SDK"),
]
for mod, desc in mods:
    m = importlib.import_module(mod)
    ver = getattr(m, "__version__", "OK")
    print(f"  [PASS] {mod:<12s} ({ver:<10s}) — {desc}")
PYEOF

echo "=================================================================="
echo " Installation complete! Activate with: conda activate ${ENV_NAME}"
echo " Run MPI FDTD example: mpirun -np 12 python run_opensource.py"
echo "=================================================================="
