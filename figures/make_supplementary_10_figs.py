#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all 20 Supplementary Material figures (10 comparative plots + 10 exact geometry/GDSII plots)
in canonical IEEE/CPC style (white background, Paul Tol palette, STIX/Times serif, 3.5 x 2.625 in).
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch

BASE = Path("/home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks")
OUT = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/04_Artigo_CPC_Elsevier_OpenPIC/figuras/suplementar")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.9,
})

C_OS  = "#004488"  # Open-Source (Paul Tol dark blue)
C_LUM = "#BB5566"  # Ansys Lumerical (Paul Tol rose)
C_REF = "#117733"  # Literature reference (Paul Tol green)
C_SI  = "#004488"
C_SIN = "#332288"
C_LN  = "#882255"
C_CLAD = "#F2F4F7"


def load_pair(folder):
    d = BASE / folder
    return (
        json.loads((d / "results_opensource.json").read_text()),
        json.loads((d / "results_lumerical.json").read_text()),
    )


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 01: Pfeiffer et al. (2016) — Thick Si3N4 Damascene WG
# ==============================================================================
os1, lm1 = load_pair("01_Pfeiffer2016_SiN")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
cats = ["Open-Source\n(femwell)", "Ansys\nLumerical", "Pfeiffer et al.\n(2016)"]
vals = [os1["FSR_GHz"], lm1["FSR_GHz"], 100.0]
bars = ax.bar(cats, vals, width=0.52, color=[C_OS, C_LUM, C_REF], edgecolor="#222222", lw=0.7)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0, 118)
ax.set_ylabel("Free Spectral Range (GHz)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
save_fig(fig, "sup_01_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
ax.add_patch(Rectangle((-2.5, -1.0), 5.0, 3.4, facecolor=C_CLAD, edgecolor="#666666", lw=0.8))
ax.add_patch(Rectangle((-0.75, 0.0), 1.50, 1.35, facecolor=C_SIN, edgecolor="#111111", lw=1.0))
ax.text(0.0, 0.675, "Si3N4\n1.50 x 1.35 um", color="white", ha="center", va="center", fontsize=7.5, fontweight="bold")
ax.text(0.0, -0.55, "SiO2 Cladding (LTO)", color="#333333", ha="center", va="center", fontsize=7.5)
ax.set_xlim(-2.5, 2.5); ax.set_ylim(-1.0, 2.4); ax.set_aspect("equal")
ax.set_xlabel(r"$y$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$z$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
save_fig(fig, "sup_01_geom")


# ==============================================================================
# 02: Guan et al. (2014) — SOI SWG TM-Pass Polarizer (3D-FDTD)
# ==============================================================================
os2, lm2 = load_pair("02_Guan2014_SWG_Pol")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
w1, w2 = np.array(os2["wl_nm"]), np.array(lm2["wl_nm"])
o1, o2 = np.argsort(w1), np.argsort(w2)
ax.plot(w1[o1], 10*np.log10(np.clip(os2["T_TM"], 1e-6, 1)), color=C_OS, lw=1.5, label="PyMeep 3D (TM / TE)")
ax.plot(w1[o1], 10*np.log10(np.clip(os2["T_TE"], 1e-6, 1)), color=C_OS, lw=1.5)
ax.plot(w2[o2], 10*np.log10(np.clip(lm2["T_TM"], 1e-6, 1)), color=C_LUM, lw=1.5, ls="--", label="Lumerical 3D (TM / TE)")
ax.plot(w2[o2], 10*np.log10(np.clip(lm2["T_TE"], 1e-6, 1)), color=C_LUM, lw=1.5, ls="--")
ax.scatter([1550, 1550], [-0.5, -34.0], color=C_REF, marker="D", s=26, zorder=6, label="Guan et al. (2014)")
ax.text(1510, -4.5, "TM transmission", fontsize=7.2, color="#222222", fontweight="bold")
ax.text(1518, -21.5, "TE transmission", fontsize=7.2, color="#222222", fontweight="bold")
ax.set_xlim(1500, 1600); ax.set_ylim(-54, 4)
ax.set_xlabel("Wavelength (nm)", fontsize=8.8); ax.set_ylabel("Transmission (dB)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=7.0, loc="lower right", frameon=True)
save_fig(fig, "sup_02_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
Lp, Lb, N, wac, wb = 0.44, 0.23, 20, 0.50, 0.15
Lswg = N * Lp
x0 = -Lswg / 2
ax.add_patch(Rectangle((-6.2, -wac/2), 6.2 + x0, wac, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Rectangle((-x0, -wac/2), 6.2 + x0, wac, facecolor=C_SI, edgecolor="none"))
for k in range(N):
    ax.add_patch(Rectangle((x0 + k*Lp, -wb/2), Lb, wb, facecolor=C_SI, edgecolor="none"))
    ax.add_patch(Rectangle((x0 + k*Lp + Lb, -wac/2), Lp - Lb, wac, facecolor=C_SI, edgecolor="none"))
ax.set_xlim(-6.2, 6.2); ax.set_ylim(-1.6, 1.6)
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.25, lw=0.5)
save_fig(fig, "sup_02_geom")


# ==============================================================================
# 03: Cong et al. (2018) — SOI Traveling-Wave MZM Rib (600/110 nm)
# ==============================================================================
os3, lm3 = load_pair("03_Cong2018_MZM_Rib")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
dxs = [20, 12, 8]
v_os = [os3["mesh_convergence"][f"{d}nm"] for d in dxs]
v_lm = [lm3["mesh_convergence"][f"{d}nm"] for d in dxs]
ax.plot(dxs, v_os, "o-", color=C_OS, lw=1.5, markersize=5, label="Open-Source (femwell)")
ax.plot(dxs, v_lm, "s--", color=C_LUM, lw=1.5, markersize=5, label="Ansys Lumerical MODE")
ax.invert_xaxis()
ax.set_ylim(2.658, 2.666)
ax.set_xlabel("Core Mesh Resolution (nm)", fontsize=8.8)
ax.set_ylabel(r"Effective Index $n_{\mathrm{eff}}$ (TE$_0$)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=7.2, loc="lower right", frameon=True)
save_fig(fig, "sup_03_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
ax.add_patch(Rectangle((-1.5, -0.6), 3.0, 1.4, facecolor=C_CLAD, edgecolor="#666666", lw=0.8))
ax.add_patch(Rectangle((-1.5, 0.0), 3.0, 0.11, facecolor=C_SI, edgecolor="#111111", lw=0.7))
ax.add_patch(Rectangle((-0.30, 0.11), 0.60, 0.11, facecolor=C_SI, edgecolor="#111111", lw=0.7))
ax.text(0.0, 0.48, "SOI Rib: w = 600 nm, h = 220 nm, slab = 110 nm", ha="center", va="center", fontsize=7.2, color="#222222")
ax.set_xlim(-1.5, 1.5); ax.set_ylim(-0.6, 0.8)
ax.set_xlabel(r"$y$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$z$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
save_fig(fig, "sup_03_geom")


# ==============================================================================
# 04: Zhu & Sun (2018) — SOI ADC S-Bend (3D-FDTD)
# ==============================================================================
os4, lm4 = load_pair("04_Zhu2018_ADC_WDM")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
cats = ["Open-Source\n(PyMeep 3D)", "Ansys\nLumerical 3D", "Zhu & Sun\n(2018) Target"]
vals = [os4["sbend_T_3D"], lm4["sbend_T_3D"], 0.990]
bars = ax.bar(cats, vals, width=0.52, color=[C_OS, C_LUM, C_REF], edgecolor="#222222", lw=0.7)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.001, f"{v:.4f}", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(0.95, 1.01)
ax.set_ylabel("3D S-Bend Transmission", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
save_fig(fig, "sup_04_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
Lx, Ly, w = 6.0, 1.6, 0.40
xs = np.linspace(-Lx/2, Lx/2, 80)
ys = -Ly/2 + (Ly/2)*(1 - np.cos(np.pi*(xs + Lx/2)/Lx))
dydx = (Ly*np.pi/(2*Lx))*np.sin(np.pi*(xs + Lx/2)/Lx)
ang = np.arctan(dydx); nx, ny = -np.sin(ang), np.cos(ang)
poly_pts = np.vstack([np.column_stack([xs + (w/2)*nx, ys + (w/2)*ny]), np.column_stack([xs[::-1] - (w/2)*nx[::-1], ys[::-1] - (w/2)*ny[::-1]])])
ax.add_patch(Rectangle((-4.5, -Ly/2 - w/2), 1.5, w, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Rectangle((+3.0, +Ly/2 - w/2), 1.5, w, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Polygon(poly_pts, closed=True, facecolor=C_SI, edgecolor="none"))
ax.set_xlim(-4.5, 4.5); ax.set_ylim(-1.8, 1.8); ax.set_aspect("equal")
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.25, lw=0.5)
save_fig(fig, "sup_04_geom")


# ==============================================================================
# 05: Gao et al. (2022) — LNOI CMP Wedge Microring
# ==============================================================================
os5, lm5 = load_pair("05_Gao2022_LNOI")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
cats = ["Open-Source\n(femwell)", "Ansys\nLumerical", "Gao et al.\n(2022) Meas."]
vals = [os5["FSR_nm_R100um"], lm5["FSR_nm_R100um"], 1.690]
bars = ax.bar(cats, vals, width=0.52, color=[C_OS, C_LUM, C_REF], edgecolor="#222222", lw=0.7)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.set_ylim(1.50, 1.75)
ax.set_ylabel("Free Spectral Range (nm)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
save_fig(fig, "sup_05_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
ax.add_patch(Rectangle((-6.5, -1.2), 13.0, 1.2, facecolor=C_CLAD, edgecolor="#666666", lw=0.8))
ax.add_patch(Polygon([(-4.84, 0.0), (4.84, 0.0), (1.055, 0.70), (-1.055, 0.70)], closed=True, facecolor=C_LN, edgecolor="#111111", lw=0.9))
ax.text(0.0, 1.35, "LNOI Ridge: top 2.11 um, bot 9.68 um, h = 0.70 um", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(0.0, -0.60, "SiO2 Substrate", ha="center", va="center", fontsize=7.5, color="#333333")
ax.set_xlim(-6.5, 6.5); ax.set_ylim(-1.2, 2.0)
ax.set_xlabel(r"$y$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$z$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
save_fig(fig, "sup_05_geom")


# ==============================================================================
# 06: Ma et al. (2013) — 13-Point Spline SOI Crossing (3D-FDTD)
# ==============================================================================
os6, lm6 = load_pair("06_Ma2013_Crossing")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
w1, w2 = np.array(os6["wl_nm"]), np.array(lm6["wl_nm"])
o1, o2 = np.argsort(w1), np.argsort(w2)
ax.plot(w1[o1], 10*np.log10(np.clip(os6["T"], 1e-6, 1)), color=C_OS, lw=1.6, label="PyMeep 3D")
ax.plot(w2[o2], 10*np.log10(np.clip(lm6["T"], 1e-6, 1)), color=C_LUM, lw=1.5, ls="--", label="Ansys Lumerical 3D")
ax.errorbar([1550.0], [-0.028], yerr=[0.009], fmt="o", color=C_REF, ms=5, capsize=3, lw=1.2, zorder=6, label="Ma et al. (2013)")
ax.set_xlim(1500, 1600); ax.set_ylim(-0.18, 0.02)
ax.set_xlabel("Wavelength (nm)", fontsize=8.8); ax.set_ylabel("Insertion Loss (dB)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=7.2, loc="lower center", frameon=True)
save_fig(fig, "sup_06_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
W_T1 = [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]
cs = CubicSpline(np.linspace(-4.5, 0.0, 13)[:12], W_T1[:12], bc_type="natural")
xs = np.linspace(-4.5, 0.0, 61); ws = np.clip(cs(xs), 0.50, 2.30)
v = np.vstack([np.column_stack([xs, ws/2]), np.column_stack([xs[::-1], -ws[::-1]/2])])
ax.add_patch(Rectangle((-5.5, -0.25), 11.0, 0.50, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Rectangle((-0.25, -5.5), 0.50, 11.0, facecolor=C_SI, edgecolor="none"))
for vv in [v, np.column_stack([-v[:,0], v[:,1]]), np.column_stack([v[:,1], v[:,0]]), np.column_stack([v[:,1], -v[:,0]])]:
    ax.add_patch(Polygon(vv, closed=True, facecolor=C_SI, edgecolor="none"))
ax.set_xlim(-5.5, 5.5); ax.set_ylim(-5.5, 5.5); ax.set_aspect("equal")
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.25, lw=0.5)
save_fig(fig, "sup_06_geom")


# ==============================================================================
# 07: Qian et al. (2006) — SOI Rib 90-deg TIR Trench Bend
# ==============================================================================
os7, lm7 = load_pair("07_Qian2006_TIR_Bend")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
x = np.arange(2); bw = 0.24
ax.bar(x - bw, [os7["eta_2D_air"], os7["eta_2D_SU8"]], bw, color=C_OS, edgecolor="#222222", lw=0.6, label="PyMeep 2D")
ax.bar(x,      [lm7["eta_2D_air"], lm7["eta_2D_SU8"]], bw, color=C_LUM, edgecolor="#222222", lw=0.6, label="Lumerical 2D")
ax.bar(x + bw, [0.988, 0.995], bw, color=C_REF, edgecolor="#222222", lw=0.6, label="Qian et al. (2006)")
ax.set_xticks(x); ax.set_xticklabels(["Air Trench", "SU-8 Trench"], fontsize=8.2)
ax.set_ylim(0.95, 1.02)
ax.set_ylabel(r"2D Bend Efficiency $\eta_{\mathrm{2D}}$", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=7.0, loc="lower right", frameon=True)
save_fig(fig, "sup_07_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
w = 1.6; hw = w / 2.0; d_off = 0.07  # D = -70 nm -> mirror line x + y = +0.07 um
ax.add_patch(Rectangle((-5.0, -5.0), 10.0, 10.0, facecolor=C_CLAD, edgecolor="none"))
# Cleanly mitered 90-deg SOI rib bend cut flush at the 45-deg TIR mirror plane x + y = d_off
miter_pts = [
    (-5.0, -hw), (-hw, -hw), (-hw, -5.0), (hw, -5.0),
    (hw, d_off - hw), (d_off - hw, hw), (-5.0, hw),
]
ax.add_patch(Polygon(miter_pts, closed=True, facecolor=C_SI, edgecolor="#111111", lw=0.7))
# Flush 45-deg SU-8 TIR trench directly behind the mirror plane
t = 1.4; half_len = 2.0
u = np.array([1.0, -1.0]) / math.sqrt(2.0)   # tangent along 45-deg mirror
n = np.array([1.0,  1.0]) / math.sqrt(2.0)   # outward normal into trench
p0 = (d_off / math.sqrt(2.0)) * n
trench_pts = [
    p0 - half_len * u,
    p0 + half_len * u,
    p0 + half_len * u + t * n,
    p0 - half_len * u + t * n,
]
ax.add_patch(Polygon(trench_pts, closed=True, facecolor="#E69F00", edgecolor="#111111", lw=0.9))
tc = p0 + (t / 2.0) * n
ax.text(tc[0], tc[1], "SU-8\nTIR", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111")
ax.set_xlim(-5.0, 3.8); ax.set_ylim(-5.0, 3.8); ax.set_aspect("equal")
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
save_fig(fig, "sup_07_geom")


# ==============================================================================
# 08: Zhang et al. (2024) — Passive SOI Add-Drop Microring Resonator
# ==============================================================================
os8, lm8 = load_pair("08_Zhang2024_ADMRR")
sp_os = np.load(BASE / "08_Zhang2024_ADMRR" / "spectra_opensource.npz")
sp_lm = np.load(BASE / "08_Zhang2024_ADMRR" / "spectra_lumerical.npz")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
ax.plot(sp_os["wl_nm"], sp_os["T_thr"], color=C_OS, lw=1.4, label="PyMeep Through")
ax.plot(sp_lm["wl_nm"], sp_lm["T_thr"], color=C_LUM, lw=1.3, ls="--", label="Lumerical Through")
ax.plot(sp_os["wl_nm"], sp_os["T_drp"], color=C_OS, lw=1.1, alpha=0.65, ls=":")
ax.plot(sp_lm["wl_nm"], sp_lm["T_drp"], color=C_REF, lw=1.1, ls="-.", label="Drop Port")
ax.set_xlim(1500, 1600); ax.set_ylim(0, 1.08)
ax.set_xlabel("Wavelength (nm)", fontsize=8.8); ax.set_ylabel("Normalized Transmission", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=6.8, loc="center right", frameon=True)
save_fig(fig, "sup_08_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
R, w, g = 5.0, 0.45, 0.16
yb = R + w + g
ax.add_patch(Rectangle((-8.0, -yb - w/2), 16.0, w, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Rectangle((-8.0, +yb - w/2), 16.0, w, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Circle((0, 0), R + w/2, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Circle((0, 0), R - w/2, facecolor="white", edgecolor="none"))
ax.set_xlim(-8.0, 8.0); ax.set_ylim(-7.0, 7.0); ax.set_aspect("equal")
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.25, lw=0.5)
save_fig(fig, "sup_08_geom")


# ==============================================================================
# 09: Yi et al. (2023) — Dual-Band 1.55 / 2.0 um SOI MMI Splitter (3D-FDTD)
# ==============================================================================
os9, lm9 = load_pair("09_Yi2023_DualBand_MMI")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
cats = ["PyMeep 3D\n(1.55 um)", "Lumerical 3D\n(1.55 um)", "Yi et al.\n(1.55 um)", "PyMeep 3D\n(2.00 um)", "Yi et al.\n(2.00 um)"]
vals = [os9["EL_1550nm_dB"], lm9["EL_1550nm_dB"], 0.21, os9["EL_2000nm_dB"], 0.32]
cols = [C_OS, C_LUM, C_REF, C_OS, C_REF]
bars = ax.bar(range(len(cats)), vals, width=0.58, color=cols, edgecolor="#222222", lw=0.6)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=6.6)
ax.set_ylim(0, 0.42)
ax.set_ylabel("Excess Loss (dB)", fontsize=8.8)
ax.tick_params(labelsize=7.5, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
save_fig(fig, "sup_09_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
Lm, Wm, Wg, Wt, Lt, S = 42.7, 3.1, 0.45, 1.4, 15.0, 1.7
xi0, xi1 = -Lm/2 - Lt, -Lm/2
xo0, xo1 = +Lm/2, +Lm/2 + Lt
ax.add_patch(Rectangle((-42, -Wg/2), 42 + xi0, Wg, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Polygon([(xi0,-Wg/2),(xi1,-Wt/2),(xi1,Wt/2),(xi0,Wg/2)], closed=True, facecolor=C_SI, edgecolor="none"))
ax.add_patch(Rectangle((-Lm/2, -Wm/2), Lm, Wm, facecolor=C_SI, edgecolor="none"))
for sgn in (+1, -1):
    yc = sgn * S / 2
    ax.add_patch(Polygon([(xo0,yc-Wt/2),(xo1,yc-Wg/2),(xo1,yc+Wg/2),(xo0,yc+Wt/2)], closed=True, facecolor=C_SI, edgecolor="none"))
    ax.add_patch(Rectangle((xo1, yc-Wg/2), 42 - xo1, Wg, facecolor=C_SI, edgecolor="none"))
ax.set_xlim(-42, 42); ax.set_ylim(-5.0, 5.0)
ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, ls="--", alpha=0.25, lw=0.5)
save_fig(fig, "sup_09_geom")


# ==============================================================================
# 10: Yang et al. (2014) — 400 nm Si3N4 3-Mode MDM Phase-Matching
# ==============================================================================
os10, lm10 = load_pair("10_Yang2014_SiN_MDM")
fig, ax = plt.subplots(figsize=(3.5, 2.625))
x = np.arange(3); bw = 0.30
v_os = [os10["neff_TE0_at_1.00um"], os10["neff_TE1_at_2.25um"], os10["neff_TE2_at_3.50um"]]
v_lm = [lm10["neff_TE0_at_1.00um"], lm10["neff_TE1_at_2.25um"], lm10["neff_TE2_at_3.50um"]]
ax.bar(x - bw/2, v_os, bw, color=C_OS, edgecolor="#222222", lw=0.6, label="Open-Source (femwell)")
ax.bar(x + bw/2, v_lm, bw, color=C_LUM, edgecolor="#222222", lw=0.6, label="Ansys Lumerical MODE")
ax.axhline(np.mean(v_os), color=C_REF, ls="--", lw=1.1, label="Phase-Match Target")
ax.set_xticks(x); ax.set_xticklabels(["TE0\n(1.00 um)", "TE1\n(2.25 um)", "TE2\n(3.50 um)"], fontsize=7.6)
ax.set_ylim(1.620, 1.646)
ax.set_ylabel(r"Effective Index $n_{\mathrm{eff}}$", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
ax.legend(fontsize=6.8, loc="lower right", frameon=True)
save_fig(fig, "sup_10_comp")

fig, ax = plt.subplots(figsize=(3.5, 2.625))
ax.add_patch(Rectangle((-4.8, -0.6), 9.6, 1.6, facecolor=C_CLAD, edgecolor="#666666", lw=0.8))
ax.add_patch(Rectangle((-4.2, 0.0), 1.00, 0.40, facecolor=C_SIN, edgecolor="#111111", lw=0.8))
ax.add_patch(Rectangle((-2.75, 0.0), 2.25, 0.40, facecolor=C_SIN, edgecolor="#111111", lw=0.8))
ax.add_patch(Rectangle((+0.50, 0.0), 3.50, 0.40, facecolor=C_SIN, edgecolor="#111111", lw=0.8))
ax.text(-3.7, 0.65, "1.00 um\n(TE0)", ha="center", va="center", fontsize=6.8)
ax.text(-1.62, 0.65, "2.25 um\n(TE1)", ha="center", va="center", fontsize=6.8)
ax.text(+2.25, 0.65, "3.50 um\n(TE2)", ha="center", va="center", fontsize=6.8)
ax.set_xlim(-4.8, 4.8); ax.set_ylim(-0.6, 1.0)
ax.set_xlabel(r"$y$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$z$ ($\mu$m)", fontsize=8.8)
ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
save_fig(fig, "sup_10_geom")

print("Successfully generated all 20 Supplementary Material figures in", OUT)
