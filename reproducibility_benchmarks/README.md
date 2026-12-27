# OpenPIC-Ecosystem: Independent Reproducibility Benchmarks

This directory contains all open-source Python scripts (`femwell`, `PyMeep` MPI, `SAX`/`JAX`, `gdsfactory`, `KLayout`), headless Ansys Lumerical verification scripts (`lumapi`), exported `.fsp`/`.lms` project files, extracted literature reference targets, and automated installation tools accompanying the *Computer Physics Communications* manuscript:

> **Unifying Open-Source Tools for Photonic Integrated Circuit Design via Agentic AI**  
> Marcelo E. V. Segatto — IN-FOTON / Federal University of Espírito Santo (UFES), Brazil

## 1. Quick Installation on Debian / Ubuntu (x86_64)

Run the automated installer to create an isolated Conda environment (`photonic`) with MPI-enabled `PyMeep`, `femwell`, `scikit-fem`, `SAX`, `JAX`, `gdsfactory`, `KLayout`, and the Python `MCP` SDK:

```bash
chmod +x install_openpic_ubuntu.sh
./install_openpic_ubuntu.sh photonic
conda activate photonic
```

## 2. Directory Structure (10 Literature Topologies)

Each subfolder `01_...` through `10_...` is completely self-contained:
- `run_opensource.py` — Open-source solver (`femwell` FEM or `PyMeep` MPI-parallel 2D/3D FDTD)
- `run_lumerical.py` — Paired headless Ansys Lumerical MODE / FDTD script (also saves `.lms`/`.fsp`)
- `literature_reference.json` — Exact geometry and published metrics extracted verbatim from the source paper
- `results_comparison.json` — Paired numerical outputs, relative discrepancies, and wall-clock runtimes

| # | Folder | Platform & Topology | Method |
|---|---|---|---|
| 01 | `01_Pfeiffer2016_SiN` | Thick Si3N4 Damascene WG (`1.5 x 1.35 um`, `R=238 um`) | 2D FEM + Mesh Convergence |
| 02 | `02_Guan2014_SWG_Pol` | SOI SWG TM-Pass Polarizer (`N=20`, `L_p=440 nm`) | 2D FEM + Full 3D-FDTD |
| 03 | `03_Cong2018_MZM_Rib` | SOI Traveling-Wave MZM Rib (`600/110 nm`) & Strip (`430 nm`) | 2D FEM + Mesh Convergence |
| 04 | `04_Zhu2018_ADC_WDM` | SOI Asymmetric DC WDM + S-Bend (`L_x=6 um`, `L_y=1.6 um`) | 2D FEM + Full 3D-FDTD |
| 05 | `05_Gao2022_LNOI` | Thin-Film Lithium Niobate Microring (`R=100 um`) | 2D FEM (Sellmeier LN) |
| 06 | `06_Ma2013_Crossing` | SOI 13-Point Spline-Tapered Crossing (`9 x 9 um`) | Full 3D-FDTD (`1500-1600 nm`) |
| 07 | `07_Qian2006_TIR_Bend` | SOI Rib 90-deg Bend with Air/SU-8 TIR Trench (`D=-70 nm`) | 2D-FDTD + `D` Sweep |
| 08 | `08_Zhang2024_ADMRR` | Neuromorphic Passive SOI Add-Drop Microring | 2D-FDTD + JAX Rate Eqs. |
| 09 | `09_Yi2023_DualBand_MMI` | Dual-Band 1.55 / 2.0 um SOI MMI Splitter (`3.1 x 42.7 um`) | 2D FEM + Full 3D-FDTD |
| 10 | `10_Yang2014_SiN_MDM` | 400 nm Si3N4 3-Mode MDM-WDM Coupler (`1.0 / 2.25 / 3.5 um`) | 2D FEM + 2D-FDTD |

## 3. Running All Benchmarks

```bash
conda activate photonic
chmod +x run_all_benchmarks.sh
./run_all_benchmarks.sh 12   # 12 MPI ranks for PyMeep
```

Ansys Lumerical verification scripts require a valid local Lumerical installation (`lumapi` on `PYTHONPATH`); if absent, `run_all_benchmarks.sh` runs all open-source solvers and compares directly against the archived `literature_reference.json` targets.
