#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean engineering block diagram for Figure 1 (CPC manuscript):
Pure white boxes with colored borders, minimal text, crisp technical arrows
illustrating open-source tool I/O formats and AI-agent Python orchestration.
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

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
})

fig, ax = plt.subplots(figsize=(7.2, 2.85))
ax.set_xlim(0, 100)
ax.set_ylim(0, 41)
ax.axis("off")

# Top block: AI Agent Orchestrator & MCP Bus (white fill, crisp navy border, rounded corners)
top_box = FancyBboxPatch(
    (1.5, 32.0), 97.0, 7.2,
    boxstyle="round,pad=0.0,rounding_size=1.2",
    facecolor="white", edgecolor="#1B365D", linewidth=1.6
)
ax.add_patch(top_box)
ax.text(50.0, 36.8, "AI Agent Orchestrator & MCP Bus (JSON-RPC 2.0 + PDK Rules)",
        ha="center", va="center", color="#1B365D", fontsize=9.2, fontweight="bold")
ax.text(50.0, 33.7, "Python Adapter Synthesis  |  Schema Translation  |  Diagnostic Loop",
        ha="center", va="center", color="#333333", fontsize=7.6)

# 5 Open-Source Tools: pure white boxes, colored borders, minimal I/O text
tools = [
    {
        "x": 1.5, "w": 16.8, "color": "#005A8D",
        "title": "femwell + skfem",
        "role": "2D Modal FEM",
        "in_txt": "In: .msh, n(λ)",
        "out_txt": "Out: neff, ng",
    },
    {
        "x": 21.55, "w": 16.8, "color": "#117733",
        "title": "PyMeep (MPI)",
        "role": "2D / 3D FDTD",
        "in_txt": "In: Yee grid, src",
        "out_txt": "Out: S(λ) .npz",
    },
    {
        "x": 41.6, "w": 16.8, "color": "#6B2D7A",
        "title": "SAX + JAX",
        "role": "Circuit Autodiff",
        "in_txt": "In: S(λ), netlist",
        "out_txt": "Out: ∇L, Δφ/Δλ",
    },
    {
        "x": 61.65, "w": 16.8, "color": "#B55D00",
        "title": "gdsfactory",
        "role": "Parametric Layout",
        "in_txt": "In: dims, layers",
        "out_txt": "Out: GDSII (.gds)",
    },
    {
        "x": 81.7, "w": 16.8, "color": "#882255",
        "title": "KLayout C++",
        "role": "Foundry DRC",
        "in_txt": "In: .gds, rules",
        "out_txt": "Out: DRC flags",
    },
]

for idx, t in enumerate(tools):
    x, w = t["x"], t["w"]
    cx = x + w / 2.0

    # Pure white rounded rectangle with colored outline
    card = FancyBboxPatch(
        (x, 7.2), w, 18.6,
        boxstyle="round,pad=0.0,rounding_size=1.1",
        facecolor="white", edgecolor=t["color"], linewidth=1.4
    )
    ax.add_patch(card)

    # Thin colored divider under tool title
    ax.plot([x, x + w], [19.8, 19.8], color=t["color"], lw=0.9)

    # Tool title & role (minimal, dark serif)
    ax.text(cx, 23.8, t["title"], ha="center", va="center",
            color=t["color"], fontsize=8.0, fontweight="bold")
    ax.text(cx, 21.3, t["role"], ha="center", va="center",
            color="#444444", fontsize=7.0)

    # Compact In / Out lines
    ax.text(cx, 16.3, t["in_txt"], ha="center", va="center",
            color="#222222", fontsize=7.1)
    ax.plot([x + 1.5, x + w - 1.5], [13.5, 13.5], color="#CCCCCC", lw=0.7, ls="--")
    ax.text(cx, 10.6, t["out_txt"], ha="center", va="center",
            color="#111111", fontsize=7.1, fontweight="bold")

    # Bidirectional vertical arrows between Orchestrator and each tool
    ax.add_patch(FancyArrowPatch(
        (cx - 1.4, 32.0), (cx - 1.4, 25.8),
        arrowstyle="-|>", mutation_scale=8.5, linewidth=1.0, color="#1B365D"
    ))
    ax.add_patch(FancyArrowPatch(
        (cx + 1.4, 25.8), (cx + 1.4, 32.0),
        arrowstyle="-|>", mutation_scale=8.5, linewidth=0.9, color="#666666", linestyle="--"
    ))

    # Horizontal data handoff arrow between adjacent tools
    if idx < len(tools) - 1:
        nx = tools[idx + 1]["x"]
        ax.add_patch(FancyArrowPatch(
            (x + w, 13.5), (nx, 13.5),
            arrowstyle="-|>", mutation_scale=10, linewidth=1.2, color="#222222"
        ))

# Clean orthogonal DRC / diagnostic feedback rail strictly below the boxes
rail_y = 2.4
ax.plot([90.1, 90.1], [7.2, rail_y], color="#882255", lw=1.1, ls="--")
ax.plot([90.1, 9.9], [rail_y, rail_y], color="#882255", lw=1.1, ls="--")
ax.add_patch(FancyArrowPatch(
    (9.9, rail_y), (9.9, 7.2),
    arrowstyle="-|>", mutation_scale=9.5, linewidth=1.1, color="#882255", linestyle="--"
))
ax.text(50.0, 4.0, "Diagnostic Feedback (DRC / PDK / Target Mismatch)",
        ha="center", va="center", color="#882255", fontsize=7.3)

fig.tight_layout(pad=0.1)
for d in OUT_DIRS:
    fig.savefig(d / "fig_cpc_ecosystem.pdf", bbox_inches="tight")
    fig.savefig(d / "fig_cpc_ecosystem.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved white-background technical Figure 1")
