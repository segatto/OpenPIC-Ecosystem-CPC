#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates 3 clean, white-background didactic engineering diagrams locally on the notebook
for `supplementary_material_cpc_EXAMPLE.tex` (for photonics researchers):
  1. ex_fig1_mnist_to_wdm.{pdf,png}         — From 28x28 MNIST image & 3x3 window to 9 WDM wavelengths
  2. ex_fig2_chip_architecture.{pdf,png}    — 220 nm SOI 4x(3x3) WDM Photonic Convolutional Chip (36 MRRs)
  3. ex_fig3_training_and_mc_flow.{pdf,png} — End-to-end EM -> JAX Training -> 10k Test -> Monte Carlo -> GDSII
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

OUT = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/04_Artigo_CPC_Elsevier_OpenPIC/figuras/suplementar")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
})

def rbox(ax, x, y, w, h, ec="#1B365D", lw=1.3, rad=0.9, fc="white"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw)
    ax.add_patch(p)
    return p

def arrow(ax, x0, y0, x1, y1, color="#222222", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=9.5, linewidth=lw, color=color, linestyle=ls))

# ==============================================================================
# Diagram 1: 28x28 MNIST Image -> 3x3 Patch -> 9 WDM Wavelengths on 1 SOI Bus
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.0, 2.75))
ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")

# Left: Stylized 28x28 digit "7" grid
rbox(ax, 1.5, 4.0, 23.0, 32.0, ec="#004488", lw=1.3)
ax.text(13.0, 33.4, "Imagem MNIST", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#004488")
ax.text(13.0, 30.6, "28 x 28 pixels", ha="center", va="center", fontsize=7.2, color="#444444")

# Draw a crisp 9x9 coarse grid depicting digit "7" + highlighted 3x3 window
gx0, gy0, gcell = 4.9, 6.2, 1.8
digit7 = [
    (1,7),(2,7),(3,7),(4,7),(5,7),(6,7),(7,7),
    (6,6),(5,5),(4,4),(4,3),(3,2),(3,1),
]
for i in range(9):
    for j in range(9):
        fc = "#2B4C7E" if (i, j) in digit7 else "#F4F6F8"
        ax.add_patch(Rectangle((gx0 + i*gcell, gy0 + j*gcell), gcell, gcell, facecolor=fc, edgecolor="#CCCCCC", lw=0.35))
# Highlight 3x3 window
ax.add_patch(Rectangle((gx0 + 4*gcell, gy0 + 5*gcell), 3*gcell, 3*gcell, facecolor="none", edgecolor="#CC3311", lw=1.8))
ax.text(13.0, 24.4, "Janela 3x3 deslizante", ha="center", va="center", fontsize=6.9, color="#CC3311", fontweight="bold")

arrow(ax, 24.5, 20.0, 30.5, 20.0, color="#CC3311", lw=1.4)

# Middle: 3x3 patch vector (9 pixels)
rbox(ax, 30.5, 6.5, 21.0, 27.0, ec="#CC3311", lw=1.3)
ax.text(41.0, 30.8, "Vetor de 9 Pixels", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#CC3311")
for r in range(3):
    for c in range(3):
        idx = r*3 + c + 1
        bx = 34.2 + c*4.5
        by = 22.8 - r*4.8
        ax.add_patch(Rectangle((bx, by), 4.0, 4.2, facecolor="white", edgecolor="#CC3311", lw=0.8))
        ax.text(bx + 2.0, by + 2.1, f"$x_{idx}$", ha="center", va="center", fontsize=7.6, color="#222222")
ax.text(41.0, 9.2, "169 janelas por imagem\n(passo stride = 2)", ha="center", va="center", fontsize=6.8, color="#444444")

arrow(ax, 51.5, 20.0, 57.5, 20.0, color="#117733", lw=1.4)

# Right: 9 WDM laser carriers modulated & multiplexed into 1 SOI waveguide
rbox(ax, 57.5, 4.0, 41.0, 32.0, ec="#117733", lw=1.3)
ax.text(78.0, 33.4, "Codificacao WDM em 1 Guia SOI", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#117733")
ax.text(78.0, 30.6, "9 portadoras espacadas em 1,6 nm (200 GHz)", ha="center", va="center", fontsize=7.0, color="#444444")

# Mini WDM comb spectrum inside right box
wx = np.linspace(61.5, 94.5, 9)
wh = [3.5, 7.5, 11.0, 6.0, 12.5, 9.5, 4.0, 10.5, 5.0]
wdm_cols = ["#004488","#0066AA","#117733","#44AA99","#999933","#DDAA33","#CC6677","#882255","#661100"]
ax.plot([60.0, 96.0], [11.5, 11.5], color="#222222", lw=1.0)
for k, (xk, hk, col) in enumerate(zip(wx, wh, wdm_cols)):
    ax.plot([xk, xk], [11.5, 11.5 + hk], color=col, lw=2.2)
    ax.scatter([xk], [11.5 + hk], color=col, s=16, zorder=5)
    ax.text(xk, 9.3, f"$\\lambda_{k+1}$", ha="center", va="center", fontsize=6.9, color="#222222")
ax.text(78.0, 26.8, "Potencia optica proporcional a $x_1 \\dots x_9$", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(78.0, 6.1, "1543,6 nm  <---  Banda C (FSR = 24 nm)  --->  1556,4 nm", ha="center", va="center", fontsize=6.8, color="#333333")

fig.tight_layout(pad=0.1)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"ex_fig1_mnist_to_wdm.{ext}", dpi=240, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Diagram 2: 220 nm SOI 4x(3x3) WDM Photonic Convolutional Chip Architecture
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.3))
ax.set_xlim(0, 100); ax.set_ylim(0, 48); ax.axis("off")

# Input WDM bus
rbox(ax, 1.0, 19.5, 13.0, 9.0, ec="#117733", lw=1.3)
ax.text(7.5, 25.5, "Entrada WDM", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#117733")
ax.text(7.5, 22.0, "$\\lambda_1 \\dots \\lambda_9$", ha="center", va="center", fontsize=7.8, color="#222222")
arrow(ax, 14.0, 24.0, 17.8, 24.0, color="#117733", lw=1.3)

# 1x4 MMI Broadcast Tree
rbox(ax, 17.8, 7.0, 14.2, 34.0, ec="#004488", lw=1.3)
ax.text(24.9, 38.5, "Arvore MMI 1x4", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#004488")
# Draw 3 small 1x2 MMI blocks inside
rbox(ax, 19.2, 21.8, 4.4, 4.4, ec="#004488", lw=0.9, rad=0.3)
ax.text(21.4, 24.0, "1x2", ha="center", va="center", fontsize=6.2, color="#004488")
rbox(ax, 26.2, 30.0, 4.4, 4.4, ec="#004488", lw=0.9, rad=0.3)
ax.text(28.4, 32.2, "1x2", ha="center", va="center", fontsize=6.2, color="#004488")
rbox(ax, 26.2, 13.6, 4.4, 4.4, ec="#004488", lw=0.9, rad=0.3)
ax.text(28.4, 15.8, "1x2", ha="center", va="center", fontsize=6.2, color="#004488")
ax.plot([23.6, 26.2], [25.0, 32.2], color="#004488", lw=1.0)
ax.plot([23.6, 26.2], [23.0, 15.8], color="#004488", lw=1.0)
ax.text(24.9, 9.5, "Divide igualmente\nas 9 portadoras", ha="center", va="center", fontsize=6.5, color="#444444")

# 4 parallel rows (Kernels 1..4), each with 9 add-drop microrings -> Balanced PD
row_ys = [37.5, 28.5, 19.5, 10.5]
row_cols = ["#004488", "#6B2D7A", "#B55D00", "#882255"]
for idx, (ry, col) in enumerate(zip(row_ys, row_cols)):
    # Connection from MMI tree
    arrow(ax, 32.0, ry, 36.0, ry, color=col, lw=1.1)
    # Row container
    rbox(ax, 36.0, ry - 3.6, 42.5, 7.2, ec=col, lw=1.1, rad=0.6)
    ax.text(40.2, ry, f"Kernel {idx+1}", ha="center", va="center", fontsize=7.0, fontweight="bold", color=col)
    # Through & Drop buses
    ax.plot([44.0, 77.5], [ry - 1.5, ry - 1.5], color=col, lw=0.9)
    ax.plot([44.0, 77.5], [ry + 1.5, ry + 1.5], color=col, lw=0.9, ls="--")
    # 9 small hollow microrings
    for k in range(9):
        cx = 46.2 + k * 3.65
        ax.add_patch(Circle((cx, ry), 1.15, facecolor="white", edgecolor=col, lw=1.0))
    # Balanced PD block
    arrow(ax, 78.5, ry + 1.2, 82.0, ry + 1.2, color=col, lw=0.9, ls="--")
    arrow(ax, 78.5, ry - 1.2, 82.0, ry - 1.2, color=col, lw=1.0)
    rbox(ax, 82.0, ry - 3.1, 16.8, 6.2, ec=col, lw=1.1, rad=0.6)
    ax.text(90.4, ry + 1.0, f"BPD {idx+1}: $T_{{thr}}-T_{{drp}}$", ha="center", va="center", fontsize=6.6, fontweight="bold", color=col)
    ax.text(90.4, ry - 1.4, f"Mapa $y_{idx+1} = \\sum w x$", ha="center", va="center", fontsize=6.5, color="#222222")

ax.text(57.2, 2.8, "Total no chip passivo SOI 220 nm:  3 MMIs 1x2  +  36 microaneis add-drop (R1 ... R9)  +  4 detectores balanceados",
        ha="center", va="center", fontsize=7.2, color="#222222", fontweight="bold")

fig.tight_layout(pad=0.1)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"ex_fig2_chip_architecture.{ext}", dpi=240, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# Diagram 3: End-to-End Workflow (EM -> Train/Test Split -> Monte Carlo -> GDSII)
# ==============================================================================
fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

# Stage 1: EM Solvers
rbox(ax, 1.5, 25.0, 21.0, 16.5, ec="#004488", lw=1.3)
ax.text(12.0, 38.5, "1. Eletromagnetismo", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#004488")
ax.text(12.0, 34.5, "femwell + PyMeep 3D\nvs. Lumerical 3D", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(12.0, 28.5, "Extrai S_thr(λ), S_drp(λ),\nMMI 3D, tempo e RAM", ha="center", va="center", fontsize=6.7, color="#444444")

arrow(ax, 22.5, 33.2, 27.0, 33.2, color="#222222", lw=1.3)

# Stage 2: JAX Training (12,000 train images ONLY)
rbox(ax, 27.0, 25.0, 22.5, 16.5, ec="#6B2D7A", lw=1.3)
ax.text(38.25, 38.5, "2. Treinamento (JAX)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#6B2D7A")
ax.text(38.25, 34.2, "12.000 imagens de treino\n(54,5% — sem teste!)", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(38.25, 28.2, "Otimiza 36 detunings Δλ\nvia L-BFGS-B + autograd", ha="center", va="center", fontsize=6.7, color="#444444")

arrow(ax, 49.5, 33.2, 54.0, 33.2, color="#222222", lw=1.3)

# Stage 3: Frozen Test Evaluation (10,000 test images)
rbox(ax, 54.0, 25.0, 21.5, 16.5, ec="#117733", lw=1.3)
ax.text(64.75, 38.5, "3. Teste Cego (MNIST)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#117733")
ax.text(64.75, 34.2, "10.000 imagens de teste\n(45,5% — pesos fixos)", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(64.75, 28.2, "Compara FP32 vs. PyMeep\nvs. Lumerical (0% vazam.)", ha="center", va="center", fontsize=6.7, color="#444444")

arrow(ax, 75.5, 33.2, 80.0, 33.2, color="#222222", lw=1.3)

# Stage 4: GDSII + KLayout DRC
rbox(ax, 80.0, 25.0, 18.5, 16.5, ec="#B55D00", lw=1.3)
ax.text(89.25, 38.5, "4. Layout & DRC", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B55D00")
ax.text(89.25, 34.2, "gdsfactory +\nKLayout C++", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(89.25, 28.2, "Mascara GDSII 36 aneis\n0 violacoes DRC (100 nm)", ha="center", va="center", fontsize=6.7, color="#444444")

# Bottom box: 500-Chip Monte Carlo & Train-Only Recalibration
rbox(ax, 15.0, 3.0, 70.0, 15.0, ec="#882255", lw=1.3)
ax.text(50.0, 15.0, "5. Analise Monte Carlo de Fabricacao (500 Chips) e Recalibracao On-Chip", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#882255")
ax.text(50.0, 10.2, "Injeta desvios aleatorios de ressonancia σ_λ = 0,05 / 0,15 / 0,30 nm nos 36 aneis  ->  Mede queda de acuracia", ha="center", va="center", fontsize=7.0, color="#222222")
ax.text(50.0, 6.0, "Recalibra aquecedores TiN via JAX usando apenas 2.000 imagens de treino  ->  Reavalia nas 10.000 imagens de teste", ha="center", va="center", fontsize=7.0, color="#444444")

# Connect Stage 2 & 3 down to Stage 5
arrow(ax, 38.25, 25.0, 38.25, 18.0, color="#882255", lw=1.1, ls="--")
arrow(ax, 64.75, 18.0, 64.75, 25.0, color="#882255", lw=1.1, ls="--")

fig.tight_layout(pad=0.1)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"ex_fig3_training_and_mc_flow.{ext}", dpi=240, bbox_inches="tight")
plt.close(fig)

print("Generated all 3 didactic diagrams locally on notebook!")
