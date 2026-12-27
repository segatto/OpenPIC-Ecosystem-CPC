#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Consolidates all 10 audited reproducibility benchmarks and generates publication-grade
IEEE/CPC comparison figures (white background, Paul Tol palette, STIX/Times serif):
  1. fig_suite10_parity.{pdf,png}      — Log-scale relative discrepancy across all 10 benchmarks
  2. fig_conv_06_crossing.{pdf,png}    — 3D-FDTD broadband crossing (PyMeep vs Lumerical vs Ma et al. 2013)
  3. fig_conv_02_polarizer.{pdf,png}   — 3D-FDTD broadband SWG polarizer (PyMeep vs Lumerical vs Guan et al. 2014)
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE = Path("/home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks")
OUT_DIRS = [
    Path("/home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/figures"),
    Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/04_Artigo_CPC_Elsevier_OpenPIC/figuras"),
]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.9,
})

def load_pair(folder):
    d = BASE / folder
    return (
        json.loads((d / "results_opensource.json").read_text()),
        json.loads((d / "results_lumerical.json").read_text()),
    )

# Load all 10 audited pairs
p01 = load_pair("01_Pfeiffer2016_SiN")
p02 = load_pair("02_Guan2014_SWG_Pol")
p03 = load_pair("03_Cong2018_MZM_Rib")
p04 = load_pair("04_Zhu2018_ADC_WDM")
p05 = load_pair("05_Gao2022_LNOI")
p06 = load_pair("06_Ma2013_Crossing")
p07 = load_pair("07_Qian2006_TIR_Bend")
p08 = load_pair("08_Zhang2024_ADMRR")
p09 = load_pair("09_Yi2023_DualBand_MMI")
p10 = load_pair("10_Yang2014_SiN_MDM")

# Compute exact relative errors (%) between Open-Source and Ansys Lumerical
rows = [
    ("#01", "FEM",    p01[0]["neff_1598nm"],         p01[1]["neff_1598nm"]),
    ("#02", "3D-FDTD",10**(p02[0]["T_TM_1550nm_dB"]/10), 10**(p02[1]["T_TM_1550nm_dB"]/10)),
    ("#03", "FEM",    p03[0]["neff_rib_600_110"],    p03[1]["neff_rib_600_110"]),
    ("#04", "3D-FDTD",p04[0]["sbend_T_3D"],          p04[1]["sbend_T_3D"]),
    ("#05", "FEM",    p05[0]["FSR_nm_R100um"],       p05[1]["FSR_nm_R100um"]),
    ("#06", "3D-FDTD",p06[0]["T_1550nm"],            p06[1]["T_1550nm"]),
    ("#07", "2D-FDTD",p07[0]["eta_2D_SU8"],          p07[1]["eta_2D_SU8"]),
    ("#08", "2D-FDTD",p08[0]["FSR_nm"],              p08[1]["FSR_nm"]),
    ("#09", "3D-FDTD",p09[0]["T_tot_1550nm"],        p09[1]["T_tot_1550nm"]),
    ("#10", "FEM",    p10[0]["neff_TE1_at_2.25um"],  p10[1]["neff_TE1_at_2.25um"]),
]

summary = []
for tag, kind, vo, vl in rows:
    err = abs(vo - vl) / abs(vl) * 100.0
    summary.append({"id": tag, "kind": kind, "open": round(vo, 5), "lum": round(vl, 5), "err_pct": round(err, 4)})
    print(f"  {tag} ({kind:<7s}): Open={vo:.5f} | Lum={vl:.5f} | Err={err:.4f}%")

(BASE / "summary_10_audited.json").write_text(json.dumps(summary, indent=2))

# ------------------------------------------------------------------------------
# Figure A: Log-scale relative discrepancy across all 10 benchmarks
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.625))
colors = {"FEM": "#005A8D", "2D-FDTD": "#117733", "3D-FDTD": "#CC6677"}
xs = np.arange(len(summary))
errs = [max(r["err_pct"], 5e-4) for r in summary]
bar_cols = [colors[r["kind"]] for r in summary]

ax.bar(xs, errs, width=0.62, color=bar_cols, edgecolor="#222222", linewidth=0.6)
ax.set_yscale("log")
ax.set_ylim(3e-4, 30.0)
ax.set_xticks(xs)
ax.set_xticklabels([r["id"] for r in summary], fontsize=7.5)
ax.set_ylabel("Relative Discrepancy vs. Lumerical (%)", fontsize=8.5)
ax.set_xlabel("Audited Literature Benchmark", fontsize=8.5)
ax.tick_params(labelsize=7.5, direction="in", top=True, right=True)
ax.grid(True, axis="y", linestyle="--", alpha=0.35, linewidth=0.5)

from matplotlib.patches import Patch
handles = [
    Patch(facecolor=colors["FEM"], edgecolor="#222222", lw=0.6, label="2D Modal FEM"),
    Patch(facecolor=colors["2D-FDTD"], edgecolor="#222222", lw=0.6, label="2D-FDTD (MPI-12)"),
    Patch(facecolor=colors["3D-FDTD"], edgecolor="#222222", lw=0.6, label="3D-FDTD (MPI-12)"),
]
ax.legend(handles=handles, fontsize=7.0, loc="upper right", ncol=1, frameon=True, framealpha=0.95)
fig.tight_layout()
for d in OUT_DIRS:
    fig.savefig(d / "fig_suite10_parity.pdf", bbox_inches="tight")
    fig.savefig(d / "fig_suite10_parity.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure B: #06 Ma et al. (2013) 3D-FDTD Crossing (PyMeep vs Lumerical vs Paper)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.625))
wl_os = np.array(p06[0]["wl_nm"])
il_os = 10.0 * np.log10(np.clip(p06[0]["T"], 1e-6, 1.0))
wl_lm = np.array(p06[1]["wl_nm"])
il_lm = 10.0 * np.log10(np.clip(p06[1]["T"], 1e-6, 1.0))

ord_os, ord_lm = np.argsort(wl_os), np.argsort(wl_lm)
ax.plot(wl_os[ord_os], il_os[ord_os], color="#004488", lw=1.6, label="Open-Source (PyMeep 3D)")
ax.plot(wl_lm[ord_lm], il_lm[ord_lm], color="#BB5566", lw=1.5, ls="--", label="Ansys Lumerical 3D")
ax.errorbar([1550.0], [-0.028], yerr=[0.009], fmt="o", color="#117733", markersize=5.0,
            capsize=3.0, elinewidth=1.2, zorder=5, label="Ma et al. (2013) [Meas.]")

ax.set_xlim(1500, 1600)
ax.set_ylim(-0.20, 0.02)
ax.set_xlabel("Wavelength (nm)", fontsize=8.8)
ax.set_ylabel("Insertion Loss (dB)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
ax.legend(fontsize=7.2, loc="lower center", frameon=True, framealpha=0.95)
fig.tight_layout()
for d in OUT_DIRS:
    fig.savefig(d / "fig_conv_06_crossing.pdf", bbox_inches="tight")
    fig.savefig(d / "fig_conv_06_crossing.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------------------
# Figure C: #02 Guan et al. (2014) 3D-FDTD SWG Polarizer (PyMeep vs Lumerical vs Paper)
# ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.5, 2.625))
wl2_os = np.array(p02[0]["wl_nm"])
te_os = 10.0 * np.log10(np.clip(p02[0]["T_TE"], 1e-6, 1.0))
tm_os = 10.0 * np.log10(np.clip(p02[0]["T_TM"], 1e-6, 1.0))
wl2_lm = np.array(p02[1]["wl_nm"])
te_lm = 10.0 * np.log10(np.clip(p02[1]["T_TE"], 1e-6, 1.0))
tm_lm = 10.0 * np.log10(np.clip(p02[1]["T_TM"], 1e-6, 1.0))

o1, o2 = np.argsort(wl2_os), np.argsort(wl2_lm)
ax.plot(wl2_os[o1], tm_os[o1], color="#004488", lw=1.6, label="PyMeep 3D (TM / TE)")
ax.plot(wl2_os[o1], te_os[o1], color="#004488", lw=1.6)
ax.plot(wl2_lm[o2], tm_lm[o2], color="#BB5566", lw=1.5, ls="--", label="Lumerical 3D (TM / TE)")
ax.plot(wl2_lm[o2], te_lm[o2], color="#BB5566", lw=1.5, ls="--")
ax.scatter([1550.0, 1550.0], [-0.5, -34.0], color="#117733", marker="D", s=26, zorder=6,
           label="Guan et al. (2014)")

ax.text(1510, -4.2, "TM pass", fontsize=7.5, color="#222222", fontweight="bold")
ax.text(1524, -22.5, "TE stopband", fontsize=7.5, color="#222222", fontweight="bold")
ax.set_xlim(1500, 1600)
ax.set_ylim(-54, 4)
ax.set_xlabel("Wavelength (nm)", fontsize=8.8)
ax.set_ylabel("Transmission (dB)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.5)
ax.legend(fontsize=7.0, loc="lower right", frameon=True, framealpha=0.95)
fig.tight_layout()
for d in OUT_DIRS:
    fig.savefig(d / "fig_conv_02_polarizer.pdf", bbox_inches="tight")
    fig.savefig(d / "fig_conv_02_polarizer.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Generated all 3 comparison figures cleanly!")
