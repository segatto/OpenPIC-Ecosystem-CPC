#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 (Open-Source): Novel 220 nm SOI 4x(3x3) WDM Photonic Convolutional Tensor Core
  1. femwell 2D vectorial FEM: 450 x 220 nm SOI waveguide dispersion (n_eff, n_g, dn_eff/dw)
     and exact synthesis of 9 WDM microring radii R_1..R_9 spaced by 1.6 nm (200 GHz).
  2. PyMeep 3D MPI-12 (dx = 25 nm): Full 3D-FDTD of the compact 1x2 broadcast MMI splitter
     (W_mmi = 2.4 um, L_mmi = 7.4 um, taper 2.0 um, S = 1.2 um) across 1535-1565 nm.
  3. PyMeep 3D MPI-12 (dx = 25 nm): Full 3D-FDTD of the 220 nm SOI bus-ring coupling region
     (w = 450 nm, gap = 160 nm, L_c = 3.0 um) at 1550 nm.
Logs wall-clock runtime and peak RSS memory (GB).
"""

import json
import os
import resource
import tempfile
import time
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


def n_si_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 10.6684293*l2/(l2 - 0.301516485**2)
                         + 0.0030434748*l2/(l2 - 1.13475115**2)
                         + 1.54133408*l2/(l2 - 1104.0**2)))


def n_sio2_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2)
                         + 0.4079426*l2/(l2 - 0.1162414**2)
                         + 0.8974794*l2/(l2 - 9.896161**2)))


def solve_fem_soi(w_um=0.450, wl_um=1.550):
    polys = OrderedDict(core=box(-w_um/2, 0.0, w_um/2, 0.220), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": 0.012, "distance": 0.25}, "clad": {"resolution": 0.14, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "wg.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.16)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = n_sio2_sellmeier(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_si_sellmeier(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))


def run_mmi1x2_3d(res_px=40):
    """Full 3D-FDTD (dx = 25 nm) of our compact 1x2 SOI broadcast MMI splitter."""
    h, W_mmi, L_mmi, W_g, W_t, L_t, S = 0.220, 2.40, 7.40, 0.450, 0.90, 2.00, 1.20
    sx, sy, sz = L_mmi + 2*L_t + 5.0, W_mmi + 3.0, 2.0
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen, df, nfreq = 1.0/1.550, 0.014, 15  # 1533 - 1567 nm
    x_src, x_mon = -(sx/2 - 1.2), +(sx/2 - 1.2)
    sym = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.06),
        center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.4, 1.0),
        eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True,
    )]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_g, h), center=mp.Vector3(0, 0, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Compact 1x2 MMI with clean tapers (no center shift bug in mp.Prism!)
    xi0, xi1 = -L_mmi/2 - L_t, -L_mmi/2
    xo0, xo1 = +L_mmi/2, +L_mmi/2 + L_t
    yo = S / 2.0
    geom = [
        mp.Block(size=mp.Vector3(sx/2 + xi0, W_g, h), center=mp.Vector3((-sx/2 + xi0)/2, 0, 0), material=si),
        mp.Prism([mp.Vector3(xi0, -W_g/2, -h/2), mp.Vector3(xi1, -W_t/2, -h/2),
                  mp.Vector3(xi1, +W_t/2, -h/2), mp.Vector3(xi0, +W_g/2, -h/2)],
                 height=h, axis=mp.Vector3(0, 0, 1), material=si),
        mp.Block(size=mp.Vector3(L_mmi, W_mmi, h), center=mp.Vector3(0, 0, 0), material=si),
    ]
    for sgn in (+1, -1):
        yc = sgn * yo
        geom.append(mp.Prism([mp.Vector3(xo0, yc-W_t/2, -h/2), mp.Vector3(xo1, yc-W_g/2, -h/2),
                              mp.Vector3(xo1, yc+W_g/2, -h/2), mp.Vector3(xo0, yc+W_t/2, -h/2)],
                             height=h, axis=mp.Vector3(0, 0, 1), material=si))
        geom.append(mp.Block(size=mp.Vector3(sx/2 - xo1, W_g, h), center=mp.Vector3((xo1 + sx/2)/2, yc, 0), material=si))

    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_up = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, +yo, 0), size=mp.Vector3(0, 1.1, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, +yo, 0), 1e-4))
    T_one = np.clip(np.array(mp.get_fluxes(m_up)) / f_ref, 1e-6, 0.55)
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    wl_nm = 1000.0 / freqs
    idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
    el_dB = -(3.0 + 10.0 * np.log10(float(T_one[idx])))
    return {
        "T_tot_1550nm": round(float(2.0 * T_one[idx]), 4),
        "EL_1550nm_dB": round(float(el_dB), 3),
        "wl_nm": [round(float(x), 2) for x in wl_nm],
        "T_tot": [round(float(2.0 * x), 5) for x in T_one],
        "t_dev_s": round(t_dev, 2),
        "t_norm_s": round(t_norm, 2),
    }


def run_coupler_3d(res_px=40):
    """Full 3D-FDTD (dx = 25 nm) of the 220 nm SOI bus-ring directional coupler (w=450 nm, gap=160 nm, Lc=3.0 um)."""
    h, w, gap, Lc = 0.220, 0.450, 0.160, 3.0
    yc = (w + gap) / 2.0
    sx, sy, sz = Lc + 5.6, 3.4, 2.0
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen = 1.0 / 1.550
    x_src, x_mon = -(sx/2 - 1.1), +(sx/2 - 1.1)
    sym = [mp.Mirror(mp.Z, phase=+1)]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.08),
        center=mp.Vector3(x_src, -yc, 0), size=mp.Vector3(0, 1.0, 1.0),
        eig_band=1, eig_parity=mp.EVEN_Z, eig_match_freq=True,
    )]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -yc, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -yc, 0), size=mp.Vector3(0, 1.0, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, -yc, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -yc, 0), material=si),
        mp.Block(size=mp.Vector3(Lc, w, h), center=mp.Vector3(0, +yc, 0), material=si),
    ]
    # Add short angled output bend for cross port
    geom.append(mp.Block(size=mp.Vector3(sx/2 - Lc/2, w, h), center=mp.Vector3((Lc/2 + sx/2)/2, +yc, 0), material=si))
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_thr = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -yc, 0), size=mp.Vector3(0, 0.60, 1.0)))
    m_crs = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, +yc, 0), size=mp.Vector3(0, 0.60, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, -yc, 0), 1e-4))
    T_thr = float(mp.get_fluxes(m_thr)[0]) / f_ref
    T_crs = float(mp.get_fluxes(m_crs)[0]) / f_ref
    sim.reset_meep()
    t_dev = time.perf_counter() - t1
    return {"T_thr_3D": round(T_thr, 4), "T_crs_3D": round(T_crs, 4), "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def main():
    t_fem0 = time.perf_counter()
    if mp.am_master():
        n_m = solve_fem_soi(0.450, 1.540)
        n_0 = solve_fem_soi(0.450, 1.550)
        n_p = solve_fem_soi(0.450, 1.560)
        n_w = solve_fem_soi(0.460, 1.550)
        ng = n_0 - 1.550 * (n_p - n_m) / 0.020
        dndw = (n_w - n_0) / 0.010  # per um
        # Design 9 WDM microring radii around R=5.0 um for dlam = 1.6 nm spacing:
        # dR / R = (ng / neff) * (dlam / lam0) -> actually dlam/lam = dL/L * (neff/ng) => dR = R * (ng/neff) * (dlam/lam)
        R0 = 5.00
        dR = R0 * (ng / n_0) * (0.0016 / 1.550)
        radii = [round(R0 + k * dR, 4) for k in range(9)]
        t_fem = time.perf_counter() - t_fem0
        fem_out = {"neff_1550nm": round(n_0, 5), "ng_1550nm": round(ng, 5), "dndw_per_um": round(dndw, 3), "radii_9ch_um": radii, "t_fem_s": round(t_fem, 2)}
    else:
        fem_out = {}

    mmi_out = run_mmi1x2_3d(res_px=40)
    cpl_out = run_coupler_3d(res_px=40)

    # Peak RSS per MPI rank (KB -> GB), summed across 12 ranks
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    total_rss_gb = (rss_kb * mp.count_processors()) / (1024.0 * 1024.0)

    if mp.am_master():
        out = {
            "solver": "femwell + PyMeep 3D MPI-12",
            "mpi_ranks": mp.count_processors(),
            "peak_ram_est_gb": round(total_rss_gb, 2),
            "fem": fem_out,
            "mmi1x2_3d": mmi_out,
            "coupler_3d": cpl_out,
        }
        (HERE / "results_chip_opensource.json").write_text(json.dumps(out, indent=2))
        print("[STEP 1 Open-Source DONE]", json.dumps({k: v for k, v in out.items() if k != "mmi1x2_3d"}, indent=2), flush=True)
        print("  MMI 1x2 3D:", {k: v for k, v in mmi_out.items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    main()
