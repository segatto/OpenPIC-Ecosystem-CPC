#!/usr/bin/env python3
"""03_Cong2018_MZM_Rib — Open-Source 2D FEM (femwell) with Mesh Convergence."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def solve_rib(res_um=0.012):
    polys = OrderedDict(core=box(-0.30, 0.11, 0.30, 0.22), slab=box(-2.0, 0.0, 2.0, 0.11), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": res_um, "distance": 0.25}, "slab": {"resolution": res_um*1.3, "distance": 0.25}, "clad": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "rib.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="slab")] = N_SI ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def solve_strip(res_um=0.012):
    polys = OrderedDict(core=box(-0.215, 0.0, 0.215, 0.22), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": res_um, "distance": 0.25}, "clad": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "str.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    conv = {f"{d}nm": round(solve_rib(d*1e-3), 5) for d in [20, 12, 8]}
    n_rib = conv["12nm"]
    n_strip = round(solve_strip(0.012), 5)
    dt = time.perf_counter() - t0
    out = {"solver": "femwell", "neff_rib_600_110": n_rib, "neff_strip_430": n_strip, "mesh_convergence": conv, "elapsed_s": round(dt, 2)}
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[03 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
