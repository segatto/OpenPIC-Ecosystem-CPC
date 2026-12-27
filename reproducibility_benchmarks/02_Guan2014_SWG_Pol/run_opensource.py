#!/usr/bin/env python3
"""02_Guan2014_SWG_Pol — Open-Source 2D FEM (femwell) + Full 3D-FDTD (PyMeep MPI-12)."""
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
N_SI, N_SIO2, N_PMMA = 3.455, 1.445, 1.481

def solve_fem_te(w_um):
    h = 0.220
    polys = OrderedDict(
        core=box(-w_um/2, 0.0, w_um/2, h),
        box_sub=box(-2.0, -1.5, 2.0, 0.0),
        pmma=box(-2.0, 0.0, 2.0, 1.5),
    )
    res = {"core": {"resolution": 0.010, "distance": 0.25}, "box_sub": {"resolution": 0.12, "distance": 1.0}, "pmma": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "swg.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="box_sub")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="pmma")] = N_PMMA ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def run_3d_fdtd(pol="TE", res_px=40):
    """Full 3D-FDTD (dx=25 nm) of Guan et al. N=20 SWG polarizer."""
    h, w_ac, w_b, Lp, Lb, N = 0.220, 0.500, 0.150, 0.440, 0.230, 20
    L_swg = N * Lp  # 8.80 um
    sx, sy, sz = L_swg + 6.0, 3.0, 2.4
    si, sio2, pmma = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2), mp.Medium(index=N_PMMA)
    fcen, df, nfreq = 1.0 / 1.550, 0.042, 21  # 1500-1600 nm
    x_src, x_mon = -(sx/2 - 1.3), +(sx/2 - 1.3)
    eig_par = mp.ODD_Y if pol == "TE" else mp.EVEN_Y
    sym = [mp.Mirror(mp.Y, phase=-1 if pol == "TE" else +1)]

    # Background substrate + PMMA upper cladding
    bg = [
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, sz), center=mp.Vector3(0, 0, -sz/2), material=sio2),
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, sz), center=mp.Vector3(0, 0, +sz/2), material=pmma),
    ]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.10),
        center=mp.Vector3(x_src, 0, h/2), size=mp.Vector3(0, 1.4, 1.0),
        eig_band=1, eig_parity=eig_par, eig_match_freq=True,
    )]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=bg + [mp.Block(size=mp.Vector3(mp.inf, w_ac, h), center=mp.Vector3(0, 0, h/2), material=si)],
        sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_ref = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, h/2), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey if pol == "TE" else mp.Ez, mp.Vector3(x_mon, 0, h/2), 1e-4))
    f_ref = np.array(mp.get_fluxes(m_ref))
    freqs = np.array(mp.get_flux_freqs(m_ref))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Device: access waveguides + 20-period SWG (w_ac=500nm / w_b=150nm)
    geom = list(bg)
    x0 = -L_swg / 2.0
    geom.append(mp.Block(size=mp.Vector3(sx/2 + x0, w_ac, h), center=mp.Vector3((-sx/2 + x0)/2, 0, h/2), material=si))
    geom.append(mp.Block(size=mp.Vector3(sx/2 + x0, w_ac, h), center=mp.Vector3((+sx/2 - x0)/2, 0, h/2), material=si))
    for k in range(N):
        xc_b = x0 + k * Lp + Lb / 2.0
        xc_w = x0 + k * Lp + Lb + (Lp - Lb) / 2.0
        geom.append(mp.Block(size=mp.Vector3(Lb, w_b, h), center=mp.Vector3(xc_b, 0, h/2), material=si))
        geom.append(mp.Block(size=mp.Vector3(Lp - Lb, w_ac, h), center=mp.Vector3(xc_w, 0, h/2), material=si))

    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_dev = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, h/2), size=mp.Vector3(0, 1.4, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(35, mp.Ey if pol == "TE" else mp.Ez, mp.Vector3(x_mon, 0, h/2), 1e-4))
    f_dev = np.array(mp.get_fluxes(m_dev))
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    T = np.clip(f_dev / np.maximum(f_ref, 1e-18), 1e-7, 1.0)
    wl_nm = 1000.0 / freqs
    idx_1550 = int(np.argmin(np.abs(wl_nm - 1550.0)))
    return wl_nm.tolist(), T.tolist(), float(10.0 * np.log10(T[idx_1550])), t_dev, t_norm

def main():
    n_b, n_ac = (solve_fem_te(0.150), solve_fem_te(0.500)) if mp.am_master() else (0.0, 0.0)
    wl_te, T_te, T_te_dB, t_te, tn_te = run_3d_fdtd("TE", res_px=40)
    wl_tm, T_tm, T_tm_dB, t_tm, tn_tm = run_3d_fdtd("TM", res_px=40)
    if mp.am_master():
        out = {
            "solver": "femwell + PyMeep 3D MPI", "n_TE_narrow_150nm": round(n_b, 4), "n_TE_wide_500nm": round(n_ac, 4),
            "T_TE_1550nm_dB": round(T_te_dB, 2), "T_TM_1550nm_dB": round(T_tm_dB, 2),
            "wl_nm": [round(x, 2) for x in wl_te], "T_TE": [round(x, 6) for x in T_te], "T_TM": [round(x, 6) for x in T_tm],
            "t_dev_s": round(t_te + t_tm, 2), "t_norm_s": round(tn_te + tn_tm, 2),
        }
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[02 Open-Source]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
