#!/usr/bin/env python3
"""10_Yang2014_SiN_MDM — Open-Source 2D FEM Dispersion Curve (Fig. 4a: 400 nm Si3N4 TE0-TE2)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SIN, N_SIO2 = 1.996, 1.444

def solve_modes(w_um):
    polys = OrderedDict(core=box(-w_um/2, 0.0, w_um/2, 0.40), clad=box(-3.5, -2.0, 3.5, 2.4))
    res = {"core": {"resolution": 0.025, "distance": 0.35}, "clad": {"resolution": 0.18, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "mdm.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SIN ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=6, order=1)
    return [round(float(np.real(m.n_eff)), 5) for m in modes if float(m.te_fraction) > 0.60][:3]

def main():
    t0 = time.perf_counter()
    # Phase-matching check at exact Yang et al. bus widths: 1.00 (TE0), 2.25 (TE1), 3.50 (TE2)
    m_100 = solve_modes(1.00)
    m_225 = solve_modes(2.25)
    m_350 = solve_modes(3.50)
    dt = time.perf_counter() - t0
    out = {
        "solver": "femwell",
        "neff_TE0_at_1.00um": m_100[0],
        "neff_TE1_at_2.25um": m_225[1] if len(m_225) > 1 else None,
        "neff_TE2_at_3.50um": m_350[2] if len(m_350) > 2 else None,
        "elapsed_s": round(dt, 2),
    }
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[10 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
