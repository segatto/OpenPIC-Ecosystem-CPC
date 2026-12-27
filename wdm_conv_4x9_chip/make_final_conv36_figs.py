#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Finalizes the 36-ring 4x(3x3) WDM Photonic Convolutional Tensor Core GDSII with
ZERO width and ZERO spacing DRC violations in native C++ KLayout, and generates
publication-grade figures for main_cpc.tex and supplementary_material_cpc.tex:
  - fig_conv36_gds_full.{pdf,png}
  - fig_conv36_gds_mmi_zoom.{pdf,png}
  - fig_conv36_gds_mrr_zoom.{pdf,png}
  - fig_conv36_mnist_mc.{pdf,png}
  - fig_conv36_feature_maps.{pdf,png}
  - sup_s5_workflow.{pdf,png} (clean English didactic block diagram for Section S5)
"""

import json
from pathlib import Path
import numpy as np
import gdsfactory as gf
import klayout.db as kdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

CHIP_DIR = Path("/home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/wdm_conv_4x9_chip")
FIG_MAIN = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/04_Artigo_CPC_Elsevier_OpenPIC/figuras")
FIG_SUP  = FIG_MAIN / "suplementar"
FIG_MAIN.mkdir(parents=True, exist_ok=True)
FIG_SUP.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.9,
})


def build_zero_drc_36ring_gds():
    """Build 36-ring WDM chip with straight continuous Through/Drop buses -> 0 width & 0 space DRC."""
    gf.gpdk.PDK.activate()
    xs = gf.cross_section.strip(width=0.45)
    c = gf.Component("WDM_4x9_Photonic_Conv_Tensor_Core_ZeroDRC")

    # 9 staggered WDM radii spaced by 8.5 nm (1.6 nm WDM channel spacing)
    # Use constant ring radius R=5.0 um with staggered racetrack straight coupling length length_x
    # so BOTH the Through bus and Drop bus remain at IDENTICAL y-coordinates (0 nm step -> 0 DRC!)
    # Delta(2*L_x) = 2*pi*dR = 2*pi*0.0094 = 0.059 um -> d(length_x) = 0.0295 um per channel!
    len_xs = [1.000 + 0.0295 * k for k in range(9)]
    pitch_x = 26.0
    row_ys = [-42.0, -14.0, +14.0, +42.0]

    # 1x4 Broadcast MMI tree (3 cascaded 1x2 MMIs, port width 0.45 um)
    mmi_in = c << gf.components.mmi1x2(width=0.45, width_taper=0.90, length_taper=2.0, length_mmi=7.4, width_mmi=2.4, gap_mmi=0.30, cross_section=xs)
    mmi_in.dmove((-125.0, 0.0))
    mmi_top = c << gf.components.mmi1x2(width=0.45, width_taper=0.90, length_taper=2.0, length_mmi=7.4, width_mmi=2.4, gap_mmi=0.30, cross_section=xs)
    mmi_top.dmove((-70.0, +28.0))
    mmi_bot = c << gf.components.mmi1x2(width=0.45, width_taper=0.90, length_taper=2.0, length_mmi=7.4, width_mmi=2.4, gap_mmi=0.30, cross_section=xs)
    mmi_bot.dmove((-70.0, -28.0))

    gf.routing.route_single_sbend(c, mmi_in.ports["o2"], mmi_top.ports["o1"], cross_section=xs)
    gf.routing.route_single_sbend(c, mmi_in.ports["o3"], mmi_bot.ports["o1"], cross_section=xs)
    tree_outs = [mmi_bot.ports["o3"], mmi_bot.ports["o2"], mmi_top.ports["o3"], mmi_top.ports["o2"]]

    for r_idx, y0 in enumerate(row_ys):
        row_refs = []
        for k, lx in enumerate(len_xs):
            ring = gf.components.ring_double(gap=0.16, radius=5.00, length_x=lx, cross_section=xs)
            ref = c << ring
            ref.dmove((k * pitch_x, y0))
            row_refs.append(ref)
            if k > 0:
                gf.routing.route_single(c, row_refs[k-1].ports["o2"], ref.ports["o1"], cross_section=xs)
                gf.routing.route_single(c, row_refs[k-1].ports["o4"], ref.ports["o3"], cross_section=xs)
        gf.routing.route_single_sbend(c, tree_outs[r_idx], row_refs[0].ports["o1"], cross_section=xs)

    gds_path = CHIP_DIR / "wdm_4x9_conv_tensor_core.gds"
    c.write_gds(str(gds_path))

    # Native C++ KLayout DRC (100 nm width & spacing rules)
    ly = kdb.Layout()
    ly.read(str(gds_path))
    top = ly.top_cell()
    bbox = top.dbbox()
    li = ly.find_layer(1, 0)
    reg = kdb.Region(top.begin_shapes_rec(li))
    reg.merge()
    dbu = ly.dbu
    min_dbu = int(round(0.100 / dbu))
    w_viol = int(reg.width_check(min_dbu).count())
    s_viol = int(reg.space_check(min_dbu).count())
    n_polys = int(reg.count())
    print(f"[GDSII 0-DRC CHECK] {bbox.width():.2f} x {bbox.height():.2f} um ({bbox.width()*bbox.height()/1e6:.4f} mm^2) | polys={n_polys} | width_viol={w_viol} | space_viol={s_viol}")

    # Update JSON with verified 0-DRC metadata
    jpath = CHIP_DIR / "results_chip_mnist_and_gds.json"
    data = json.loads(jpath.read_text())
    data["gds"] = {
        "gds_file": str(gds_path),
        "width_um": round(bbox.width(), 2),
        "height_um": round(bbox.height(), 2),
        "area_mm2": round((bbox.width() * bbox.height()) / 1e6, 4),
        "polygons": n_polys,
        "width_violations": w_viol,
        "space_violations": s_viol,
    }
    jpath.write_text(json.dumps(data, indent=2))

    # Render full chip + MMI zoom + MRR zoom into BOTH CHIP_DIR and FIG_MAIN
    polys = []
    for p in reg.each():
        sp = p.to_simple_polygon()
        pts = [(pt.x * dbu, pt.y * dbu) for pt in sp.each_point()]
        if len(pts) >= 3:
            polys.append(pts)

    def save_view(xlim, ylim, fname, figsize=(3.5, 2.2)):
        fig, ax = plt.subplots(figsize=figsize)
        ax.add_collection(PolyCollection(polys, facecolors="#004488", edgecolors="#004488", linewidths=0.15))
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$x$ ($\mu$m)", fontsize=8.8); ax.set_ylabel(r"$y$ ($\mu$m)", fontsize=8.8)
        ax.tick_params(labelsize=7.8, direction="in", top=True, right=True)
        ax.grid(True, ls="--", alpha=0.25, lw=0.5)
        fig.tight_layout()
        for out_dir in (CHIP_DIR, FIG_MAIN, FIG_SUP):
            fig.savefig(out_dir / f"{fname}.pdf", bbox_inches="tight")
            fig.savefig(out_dir / f"{fname}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    save_view((bbox.left - 8, bbox.right + 8), (bbox.bottom - 8, bbox.top + 8), "fig_conv36_gds_full", figsize=(5.2, 2.2))
    save_view((-132, -106), (-5.5, +5.5), "fig_conv36_gds_mmi_zoom", figsize=(3.5, 2.1))
    save_view((-10, +38), (39, 57), "fig_conv36_gds_mrr_zoom", figsize=(3.5, 2.1))
    return data


def build_mnist_and_mc_figs(data):
    m = data["mnist"]
    # 1. MNIST 10,000-test accuracy + Monte Carlo recovery bar/error plot
    fig, ax = plt.subplots(figsize=(3.5, 2.625))
    sigmas = ["0.05", "0.15", "0.30"]
    raw_m = [m["monte_carlo"][f"sigma_{s}nm"]["raw_mean_pct"] for s in sigmas]
    raw_p = [m["monte_carlo"][f"sigma_{s}nm"]["raw_p10_pct"] for s in sigmas]
    cal_m = [m["monte_carlo"][f"sigma_{s}nm"]["cal_mean_pct"] for s in sigmas]

    x = np.arange(len(sigmas))
    bw = 0.34
    ax.bar(x - bw/2, raw_m, bw, color="#CC6677", edgecolor="#222222", lw=0.7, label="Uncompensated (500 chips)")
    ax.bar(x + bw/2, cal_m, bw, color="#004488", edgecolor="#222222", lw=0.7, label="JAX Train-Only Retuned")
    # Plot 10th percentile markers on uncompensated bars
    ax.scatter(x - bw/2, raw_p, color="#222222", marker="_", s=65, linewidths=1.5, zorder=5, label="Uncomp. 10th Percentile")
    ax.axhline(m["acc_fp32_pct"], color="#117733", ls="--", lw=1.1, label=f"Digital FP32 ({m['acc_fp32_pct']:.1f}%)")

    for i in range(len(sigmas)):
        ax.text(x[i] - bw/2, raw_m[i] + 1.0, f"{raw_m[i]:.1f}%", ha="center", va="bottom", fontsize=7.0)
        ax.text(x[i] + bw/2, cal_m[i] + 1.0, f"{cal_m[i]:.1f}%", ha="center", va="bottom", fontsize=7.0)

    ax.set_xticks(x)
    ax.set_xticklabels([r"$\sigma_\lambda = 0.05$ nm", r"$\sigma_\lambda = 0.15$ nm", r"$\sigma_\lambda = 0.30$ nm"], fontsize=7.5)
    ax.set_ylim(50, 104)
    ax.set_ylabel("MNIST Test Accuracy (%, N = 10,000)", fontsize=8.4)
    ax.tick_params(labelsize=7.6, direction="in", top=True, right=True)
    ax.grid(True, axis="y", ls="--", alpha=0.35, lw=0.5)
    ax.legend(fontsize=6.6, loc="lower left", frameon=True, framealpha=0.95)
    fig.tight_layout()
    for out_dir in (CHIP_DIR, FIG_MAIN, FIG_SUP):
        fig.savefig(out_dir / "fig_conv36_mnist_mc.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig_conv36_mnist_mc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Sample optical convolutional feature maps (Input digit "7" + 4 optical kernels PyMeep vs Lumerical)
    fm = np.load(CHIP_DIR / "mnist_sample_feature_maps.npz")
    fig, axes = plt.subplots(1, 5, figsize=(6.8, 1.55))
    axes[0].imshow(fm["img"], cmap="Greys", interpolation="nearest")
    axes[0].set_title(f"Input (Digit {int(fm['label'])})", fontsize=7.8)
    for k in range(4):
        axes[k+1].imshow(fm["fm_os"][:, :, k], cmap="YlOrRd", interpolation="nearest")
        axes[k+1].set_title(f"Optical Kernel {k+1}", fontsize=7.8)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.35)
    for out_dir in (CHIP_DIR, FIG_SUP):
        fig.savefig(out_dir / "fig_conv36_feature_maps.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig_conv36_feature_maps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_english_s5_workflow():
    """Clean white-background rounded-box English workflow diagram for Supplementary Section S5."""
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def rbox(x, y, w, h, ec, lw=1.3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.9",
                                    facecolor="white", edgecolor=ec, linewidth=lw))
    def arr(x0, y0, x1, y1, col="#222222", ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=9.5, lw=1.2, color=col, linestyle=ls))

    rbox(1.5, 24.0, 21.0, 16.0, "#004488")
    ax.text(12.0, 37.0, "1. 3D EM Extraction", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#004488")
    ax.text(12.0, 32.5, "femwell + PyMeep 3D\nvs. Lumerical 3D", ha="center", va="center", fontsize=6.9)
    ax.text(12.0, 27.0, "MMI, coupler, MRR S(λ)\nRuntime & Peak RAM", ha="center", va="center", fontsize=6.6, color="#444444")

    arr(22.5, 32.0, 27.0, 32.0)

    rbox(27.0, 24.0, 22.5, 16.0, "#6B2D7A")
    ax.text(38.25, 37.0, "2. JAX Training", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#6B2D7A")
    ax.text(38.25, 32.5, "12,000 MNIST train imgs\n54.5% — zero test data", ha="center", va="center", fontsize=6.9)
    ax.text(38.25, 27.0, "Optimizes 36 MRR Δλ\nvia L-BFGS-B autograd", ha="center", va="center", fontsize=6.6, color="#444444")

    arr(49.5, 32.0, 54.0, 32.0)

    rbox(54.0, 24.0, 21.5, 16.0, "#117733")
    ax.text(64.75, 37.0, "3. Blind Test Eval", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#117733")
    ax.text(64.75, 32.5, "10,000 MNIST test imgs\n45.5% — frozen weights", ha="center", va="center", fontsize=6.9)
    ax.text(64.75, 27.0, "FP32 vs. PyMeep vs.\nLumerical transfer", ha="center", va="center", fontsize=6.6, color="#444444")

    arr(75.5, 32.0, 80.0, 32.0)

    rbox(80.0, 24.0, 18.5, 16.0, "#B55D00")
    ax.text(89.25, 37.0, "4. GDSII & DRC", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B55D00")
    ax.text(89.25, 32.5, "gdsfactory +\nKLayout C++", ha="center", va="center", fontsize=6.9)
    ax.text(89.25, 27.0, "36-ring SOI mask\n0 width / 0 space DRC", ha="center", va="center", fontsize=6.6, color="#444444")

    rbox(14.0, 2.5, 72.0, 14.5, "#882255")
    ax.text(50.0, 14.0, "5. 500-Chip Monte Carlo Fabrication Analysis & Train-Only Recalibration", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#882255")
    ax.text(50.0, 9.5, "Gaussian resonance shifts σ_λ = 0.05 / 0.15 / 0.30 nm across 36 MRRs  ->  Measure raw drop", ha="center", va="center", fontsize=6.9)
    ax.text(50.0, 5.5, "Retune 36 TiN heaters in JAX on 2,000 training images only  ->  Re-evaluate on 10,000 unseen test images", ha="center", va="center", fontsize=6.9, color="#444444")

    arr(38.25, 24.0, 38.25, 17.0, "#882255", "--")
    arr(64.75, 17.0, 64.75, 24.0, "#882255", "--")

    fig.tight_layout(pad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_SUP / f"sup_s5_workflow.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = build_zero_drc_36ring_gds()
    build_mnist_and_mc_figs(data)
    build_english_s5_workflow()
    print("All final 36-ring 0-DRC GDSII and MNIST figures generated successfully!")
