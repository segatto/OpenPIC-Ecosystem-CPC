#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenPIC-Ecosystem-CPC — Multi-Platform Modal FEM Suite (#01-#05)
Strictly paired 2D vectorial modal analysis comparing open-source `femwell`
against headless Ansys Lumerical MODE on identical workstation hardware.

Platforms covered: Thick Si3N4, SOI TM0, SOI PN-Modulator Rib,
SOI Asymmetric MDM Coupler, and Thin-Film Lithium Niobate (TFLN).
"""

import json
import os
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from shapely.geometry import box, Polygon
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

WL = 1.550  # um
N_SI = 3.4777
N_SIO2 = 1.4440
N_SIN = 1.9960
N_LN = 2.1380
N_AIR = 1.0000


def solve_femwell_case(polygons: dict, eps_map: dict, resolutions: dict, pol: str = "TE"):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        msh = os.path.join(tmpdir, "m.msh")
        mesh_from_OrderedDict(polygons, resolutions, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    epsilon = basis0.zeros()
    for name, n_val in eps_map.items():
        epsilon[basis0.get_dofs(elements=name)] = n_val ** 2
    modes = compute_modes(basis0, epsilon, wavelength=WL, num_modes=4, order=1)
    # Select fundamental TE or TM mode
    best = None
    for m in modes:
        te_frac = float(m.te_fraction)
        if pol == "TE" and te_frac > 0.65:
            best = float(np.real(m.n_eff))
            break
        if pol == "TM" and te_frac < 0.35:
            best = float(np.real(m.n_eff))
            break
    if best is None:
        best = float(np.real(modes[0].n_eff))
    dt = time.perf_counter() - t0
    return best, dt


def solve_lumerical_all(cases):
    """Run all 5 cross-sections in one persistent headless Ansys Lumerical MODE session."""
    out = {}
    with lumapi.MODE(hide=True) as mode:
        for c in cases:
            mode.newproject()
            t0 = time.perf_counter()
            dx = c["lum_dx_um"] * 1e-6
            mode.addfde()
            mode.set("solver type", "2D X normal")
            mode.set("x", 0.0)
            mode.set("y", 0.0)
            mode.set("y span", c["dom_w"] * 1e-6)
            mode.set("z", 0.0)
            mode.set("z span", c["dom_h"] * 1e-6)
            mode.set("background index", c["bg_n"])
            mode.set("define y mesh by", "maximum mesh step")
            mode.set("dy", dx)
            mode.set("define z mesh by", "maximum mesh step")
            mode.set("dz", dx)
            mode.set("wavelength", WL * 1e-6)
            mode.set("number of trial modes", 6)

            for r in c["lum_rects"]:
                mode.addrect()
                mode.set("name", r["name"])
                mode.set("x", 0.0)
                mode.set("x span", 1.0e-6)
                mode.set("y min", r["y0"] * 1e-6)
                mode.set("y max", r["y1"] * 1e-6)
                mode.set("z min", r["z0"] * 1e-6)
                mode.set("z max", r["z1"] * 1e-6)
                mode.set("index", r["n"])
                mode.set("override mesh order from material database", 1)
                mode.set("mesh order", r.get("order", 2))

            mode.findmodes()
            best = None
            for k in range(1, 7):
                neff = float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
                te_f = float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction")))
                if c["pol"] == "TE" and te_f > 0.65:
                    best = neff
                    break
                if c["pol"] == "TM" and te_f < 0.35:
                    best = neff
                    break
            if best is None:
                best = float(np.real(mode.getdata("FDE::data::mode1", "neff")).item())
            dt = time.perf_counter() - t0
            out[c["id"]] = (best, dt)
            print(f"  [Lumerical MODE #{c['id']}] {c['name']}: n_eff={best:.5f} ({dt:.2f}s)", flush=True)
    return out


def main():
    cases = [
        # #01: Thick Si3N4 1500x800 nm in SiO2 (Pfeiffer Optica 2016)
        {
            "id": "01", "ref": "B01_SiN_thick", "name": "Thick Si3N4 WG (1500x800 nm)", "pol": "TE",
            "dom_w": 5.0, "dom_h": 3.6, "bg_n": N_SIO2, "lum_dx_um": 0.025,
            "polys": OrderedDict(core=box(-0.75, -0.40, 0.75, 0.40), clad=box(-2.5, -1.8, 2.5, 1.8)),
            "eps": {"core": N_SIN, "clad": N_SIO2},
            "res": {"core": {"resolution": 0.035, "distance": 0.4}},
            "lum_rects": [{"name": "core", "y0": -0.75, "y1": 0.75, "z0": -0.40, "z1": 0.40, "n": N_SIN, "order": 1}],
        },
        # #02: SOI TM0 Strip WG 400x220 nm in SiO2 (Guan OL 2014)
        {
            "id": "02", "ref": "B02_SOI_TM", "name": "SOI Strip WG TM0 (400x220 nm)", "pol": "TM",
            "dom_w": 3.0, "dom_h": 2.4, "bg_n": N_SIO2, "lum_dx_um": 0.015,
            "polys": OrderedDict(core=box(-0.20, -0.11, 0.20, 0.11), clad=box(-1.5, -1.2, 1.5, 1.2)),
            "eps": {"core": N_SI, "clad": N_SIO2},
            "res": {"core": {"resolution": 0.018, "distance": 0.3}},
            "lum_rects": [{"name": "core", "y0": -0.20, "y1": 0.20, "z0": -0.11, "z1": 0.11, "n": N_SI, "order": 1}],
        },
        # #03: SOI PN-Modulator Rib WG 500x220 nm, 90 nm slab in SiO2
        {
            "id": "03", "ref": "B03_PN_Mod", "name": "SOI PN-Modulator Rib (500/90 nm)", "pol": "TE",
            "dom_w": 3.4, "dom_h": 2.4, "bg_n": N_SIO2, "lum_dx_um": 0.015,
            "polys": OrderedDict(
                rib=box(-0.25, -0.11, 0.25, 0.11),
                slab=box(-1.70, -0.11, 1.70, -0.02),
                clad=box(-1.70, -1.20, 1.70, 1.20),
            ),
            "eps": {"rib": N_SI, "slab": N_SI, "clad": N_SIO2},
            "res": {"rib": {"resolution": 0.018, "distance": 0.3}, "slab": {"resolution": 0.030, "distance": 0.2}},
            "lum_rects": [
                {"name": "slab", "y0": -1.70, "y1": 1.70, "z0": -0.11, "z1": -0.02, "n": N_SI, "order": 2},
                {"name": "rib", "y0": -0.25, "y1": 0.25, "z0": -0.11, "z1": 0.11, "n": N_SI, "order": 1},
            ],
        },
        # #04: SOI Asymmetric MDM Coupler (450 nm + 930 nm, gap 200 nm)
        {
            "id": "04", "ref": "B04_MDM_Asym", "name": "SOI MDM Asym Coupler (450/930 nm)", "pol": "TE",
            "dom_w": 4.2, "dom_h": 2.4, "bg_n": N_SIO2, "lum_dx_um": 0.018,
            "polys": OrderedDict(
                wg1=box(-0.79, -0.11, -0.34, 0.11),
                wg2=box(-0.14, -0.11, 0.79, 0.11),
                clad=box(-2.1, -1.2, 2.1, 1.2),
            ),
            "eps": {"wg1": N_SI, "wg2": N_SI, "clad": N_SIO2},
            "res": {"wg1": {"resolution": 0.020, "distance": 0.3}, "wg2": {"resolution": 0.020, "distance": 0.3}},
            "lum_rects": [
                {"name": "wg1", "y0": -0.79, "y1": -0.34, "z0": -0.11, "z1": 0.11, "n": N_SI, "order": 1},
                {"name": "wg2", "y0": -0.14, "y1": 0.79, "z0": -0.11, "z1": 0.11, "n": N_SI, "order": 1},
            ],
        },
        # #05: Thin-Film Lithium Niobate (TFLN) Ridge WG (1200x600 nm, 300 nm slab, SiO2 BOX, air top)
        {
            "id": "05", "ref": "B05_TFLN", "name": "TFLN Ridge WG (1200/300 nm)", "pol": "TE",
            "dom_w": 5.0, "dom_h": 3.4, "bg_n": N_AIR, "lum_dx_um": 0.025,
            "polys": OrderedDict(
                rib=box(-0.60, 0.00, 0.60, 0.60),
                slab=box(-2.50, 0.00, 2.50, 0.30),
                box_sio2=box(-2.50, -1.70, 2.50, 0.00),
                air=box(-2.50, 0.00, 2.50, 1.70),
            ),
            "eps": {"rib": N_LN, "slab": N_LN, "box_sio2": N_SIO2, "air": N_AIR},
            "res": {"rib": {"resolution": 0.030, "distance": 0.4}, "slab": {"resolution": 0.045, "distance": 0.2}},
            "lum_rects": [
                {"name": "box_sio2", "y0": -2.50, "y1": 2.50, "z0": -1.70, "z1": 0.00, "n": N_SIO2, "order": 3},
                {"name": "slab", "y0": -2.50, "y1": 2.50, "z0": 0.00, "z1": 0.30, "n": N_LN, "order": 2},
                {"name": "rib", "y0": -0.60, "y1": 0.60, "z0": 0.00, "z1": 0.60, "n": N_LN, "order": 1},
            ],
        },
    ]

    print("=== Running Multi-Platform FEM Suite (#01-#05): femwell vs. Lumerical MODE ===", flush=True)
    lum_res = solve_lumerical_all(cases)
    rows = []
    for c in cases:
        neff_fw, t_fw = solve_femwell_case(c["polys"], c["eps"], c["res"], pol=c["pol"])
        neff_lm, t_lm = lum_res[c["id"]]
        err_pct = abs(neff_fw - neff_lm) / abs(neff_lm) * 100.0
        rows.append({
            "id": c["id"], "ref": c["ref"], "name": c["name"], "metric": f"{c['pol']}0 n_eff",
            "os_val": round(neff_fw, 5), "lum_val": round(neff_lm, 5),
            "t_os_s": round(t_fw, 2), "t_lum_s": round(t_lm, 2), "err_pct": round(err_pct, 4),
        })
        print(f"  [#{c['id']}] {c['name']:34s} | fw={neff_fw:.5f} ({t_fw:.2f}s) | lum={neff_lm:.5f} ({t_lm:.2f}s) | err={err_pct:.4f}%", flush=True)

    out_path = RES_DIR / "suite10_fem_results.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved FEM results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
