#!/usr/bin/env python3
"""05_Gao2022_LNOI — Open-Source 2D FEM (femwell) of CMP-Etched Trapezoidal LNOI Ridge."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box, Polygon
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent

def n_ln_ord(wl_um):
    # Zelmon (1997) Sellmeier for congruent LiNbO3 (ordinary index n_o)
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 2.6734*l2/(l2 - 0.01764) + 1.2290*l2/(l2 - 0.05914) + 12.614*l2/(l2 - 474.60)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def solve_neff(wl_um):
    # Exact CMP coupling ridge from Gao et al. p. 3: top 2.11 um, bottom 9.68 um, height 0.700 um
    core = Polygon([(-4.84, 0.0), (4.84, 0.0), (1.055, 0.70), (-1.055, 0.70)])
    polys = OrderedDict(core=core, sub=box(-7.5, -2.5, 7.5, 0.0), air=box(-7.5, 0.0, 7.5, 2.5))
    res = {"core": {"resolution": 0.045, "distance": 0.5}, "sub": {"resolution": 0.25, "distance": 1.0}, "air": {"resolution": 0.25, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "lnoi.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.30)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="air")] = 1.0
    eps[basis0.get_dofs(elements="sub")] = n_sio2(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_ln_ord(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    wl0, dw = 1.568, 0.010
    n_m, n_0, n_p = solve_neff(wl0 - dw), solve_neff(wl0), solve_neff(wl0 + dw)
    ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
    fsr_nm = (wl0 ** 2 / (2.0 * np.pi * 100.0 * ng)) * 1000.0
    dt = time.perf_counter() - t0
    out = {"solver": "femwell", "neff_1568nm": round(n_0, 5), "ng_1568nm": round(ng, 5), "FSR_nm_R100um": round(fsr_nm, 3), "elapsed_s": round(dt, 2)}
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[05 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
