#!/usr/bin/env python3
"""04_Zhu2018_ADC_WDM — Open-Source 2D FEM Phase-Matching + 3D-FDTD S-Bend (PyMeep MPI)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import meep as mp
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def solve_neff_modes(w_um):
    polys = OrderedDict(core=box(-w_um/2, 0.0, w_um/2, 0.22), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": 0.015, "distance": 0.25}, "clad": {"resolution": 0.14, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "adc.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.16)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    te = [float(np.real(m.n_eff)) for m in modes if float(m.te_fraction) > 0.65]
    return te[:2]

def run_sbend_3d(res_px=40):
    w, h, Lx, Ly = 0.400, 0.220, 6.0, 1.6
    sx, sy, sz = Lx + 4.4, Ly + 3.4, 2.2
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen = 1.0 / 1.550
    x_src, x_mon = -(sx/2 - 1.1), +(sx/2 - 1.1)
    src_ref = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(x_src, -Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0), eig_band=1, eig_parity=mp.EVEN_Z, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -Ly/2, 0), material=si)],
        default_material=sio2, sources=src_ref, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, -Ly/2, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Smooth cosine S-bend polygon extruded in Z
    xs = np.linspace(-Lx/2, Lx/2, 65)
    ys = -Ly/2 + (Ly/2) * (1.0 - np.cos(np.pi * (xs + Lx/2) / Lx))
    dydx = (Ly * np.pi / (2.0 * Lx)) * np.sin(np.pi * (xs + Lx/2) / Lx)
    ang = np.arctan(dydx)
    nx, ny = -np.sin(ang), np.cos(ang)
    top_pts = [mp.Vector3(x + (w/2)*nxi, y + (w/2)*nyi) for x, y, nxi, nyi in zip(xs, ys, nx, ny)]
    bot_pts = [mp.Vector3(x - (w/2)*nxi, y - (w/2)*nyi) for x, y, nxi, nyi in zip(xs[::-1], ys[::-1], nx[::-1], ny[::-1])]
    geom = [
        mp.Block(size=mp.Vector3(sx/2 - Lx/2 + 0.2, w, h), center=mp.Vector3((-sx/2 - Lx/2)/2, -Ly/2, 0), material=si),
        mp.Block(size=mp.Vector3(sx/2 - Lx/2 + 0.2, w, h), center=mp.Vector3((+sx/2 + Lx/2)/2, +Ly/2, 0), material=si),
        mp.Prism(vertices=top_pts + bot_pts, height=h, center=mp.Vector3(0, 0, 0), material=si),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src_ref, resolution=res_px, eps_averaging=True,
    )
    md = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, +Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, +Ly/2, 0), 1e-4))
    T = float(mp.get_fluxes(md)[0]) / f_ref
    sim.reset_meep()
    t_dev = time.perf_counter() - t1
    return T, t_dev, t_norm

def main():
    neff_400 = solve_neff_modes(0.400)[0] if mp.am_master() else 0.0
    T_sb, t_dev, t_norm = run_sbend_3d(res_px=40)
    if mp.am_master():
        out = {"solver": "femwell + PyMeep 3D MPI", "neff_TE0_400nm": round(neff_400, 5), "sbend_T_3D": round(T_sb, 4), "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[04 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
