#!/usr/bin/env python3
"""01_Pfeiffer2016_SiN — Open-Source 2D Vectorial FEM (femwell + scikit-fem)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
C0 = 299792458.0

def n_sin_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 3.0249 * l2 / (l2 - 0.1353406**2) + 40314.0 * l2 / (l2 - 1239.842**2)))

def n_sio2_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def solve_neff(wl_um, res_core_um=0.020):
    w, h = 1.50, 1.35
    polys = OrderedDict(core=box(-w/2, 0.0, w/2, h), clad=box(-4.0, -3.0, 4.0, 4.5))
    res = {"core": {"resolution": res_core_um, "distance": 0.4}, "clad": {"resolution": 0.18, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "sin.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = n_sio2_sellmeier(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_sin_sellmeier(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    # Mesh convergence at 1.598 um
    conv = {}
    for dx_nm in [30, 20, 12]:
        conv[f"{dx_nm}nm"] = round(solve_neff(1.598, dx_nm * 1e-3), 6)
    # Group index & FSR for R = 238 um
    wl0, dw = 1.598, 0.010
    n_m = solve_neff(wl0 - dw, 0.015)
    n_0 = solve_neff(wl0, 0.015)
    n_p = solve_neff(wl0 + dw, 0.015)
    ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
    fsr_ghz = (C0 / (2.0 * np.pi * 238.0e-6 * ng)) * 1e-9
    dt = time.perf_counter() - t0
    out = {
        "solver": "femwell", "neff_1598nm": round(n_0, 5), "ng_1598nm": round(ng, 5),
        "FSR_GHz": round(fsr_ghz, 3), "mesh_convergence": conv, "elapsed_s": round(dt, 2),
    }
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[01 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
