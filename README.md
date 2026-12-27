# OpenPIC-Ecosystem-CPC

Open-source photonic integrated circuit (PIC) design automation workflow orchestrated via Agentic AI and the Model Context Protocol (MCP), accompanying the *Computer Physics Communications* manuscript:

> **Unifying Open-Source Tools for Photonic Integrated Circuit Design via Agentic AI**  
> Marcelo E. V. Segatto — IN-FOTON: National Institute of Photonics for Digital Transformation, Federal University of Espírito Santo (UFES), Brazil

## Repository Contents

- `reproducibility_benchmarks/` — 10 self-contained exact-geometry literature benchmarks (`01_Pfeiffer2016_SiN/` through `10_Yang2014_SiN_MDM/`), each containing:
  - `run_opensource.py` (`femwell`/`scikit-fem` 2D FEM and `PyMeep` MPI-parallel 2D/3D FDTD)
  - `run_lumerical.py` (paired headless Ansys Lumerical MODE/FDTD scripts via `lumapi`)
  - Native Ansys Lumerical `.lms` / `.fsp` project files for GUI inspection
  - `literature_reference.json`, `results_opensource.json`, and `results_lumerical.json`
  - `install_openpic_ubuntu.sh` — automated one-command Debian/Ubuntu workstation installer
  - `run_all_benchmarks.sh` — full 10-benchmark runner
- `wdm_conv_4x9_chip/` — End-to-end 220 nm SOI 4×(3×3) WDM Photonic Convolutional Tensor Core (36 add-drop microrings):
  - Matched-domain 3D-FDTD scripts (`PyMeep MPI-12` vs. Ansys Lumerical 3D) and `.lms`/`.fsp` files
  - `step3_mnist_conv_jax_and_gds.py` — `JAX` training (12,000 MNIST train images), blind test evaluation (10,000 MNIST test images), 500-chip Monte Carlo retuning, and `gdsfactory` + `KLayout` C++ DRC
  - `wdm_4x9_conv_tensor_core.gds` — zero-DRC 36-ring GDSII mask (`343.00 × 95.68 µm = 0.0328 mm²`, 0 width and 0 spacing violations)
- `mcp_server/` & `knowledge_base/` — Typed JSON-RPC 2.0 MCP server and multi-platform PDK rules (SOI, Si₃N₄, TFLN)
- `figures/` — Publication-grade figure generation scripts and outputs

## Quick Installation (Debian / Ubuntu x86_64)

```bash
chmod +x reproducibility_benchmarks/install_openpic_ubuntu.sh
./reproducibility_benchmarks/install_openpic_ubuntu.sh photonic
conda activate photonic
```

## License

Released under the [MIT License](LICENSE).
