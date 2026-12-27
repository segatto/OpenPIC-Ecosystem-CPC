#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenPIC-Ecosystem-CPC — Compact 3D-FDTD Cross-Solver Check (SOI Bus-Ring Coupler)
Validates 3D-FDTD power coupling kappa^2 of the 220 nm SOI WDM weight-bank
coupling section (w=450 nm, gap=160 nm, L_eff=4.0 um, dx=25 nm) in BOTH
PyMeep 3D MPI-12 and Ansys Lumerical 3D-FDTD.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

N_SI = 3.4777
N_SIO2 = 1.4440
H_SI = 0.220
W_WG = 0.450
GAP = 0.160
L_CPL = 4.000
Y_OFF = 0.5 * (W_WG + GAP)  # 0.305 um


def run_meep_3d():
    import meep as mp
    res_px = 40  # dx = 25 nm
    sx, sy, sz = 8.4, 4.0, 1.6
    pml = 0.7
    x_src, x_mon = -3.0, +3.0
    fcen = 1.0 / 1.550
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    sym = [mp.Mirror(mp.Z, phase=+1)]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.10),
        center=mp.Vector3(x_src, -Y_OFF, 0),
        size=mp.Vector3(0, 1.0, 0.9),
        eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True,
    )]

    t0 = time.perf_counter()
    sim_r = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(pml)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_WG, H_SI), center=mp.Vector3(0, -Y_OFF, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    fr_r = sim_r.add_flux(fcen, 0.04, 5, mp.FluxRegion(center=mp.Vector3(x_mon, -Y_OFF, 0), size=mp.Vector3(0, 0.9, 0.9)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(12, mp.Ey, mp.Vector3(x_mon, -Y_OFF, 0), 1e-3))
    f_ref = np.array(mp.get_fluxes(fr_r))[2]
    sim_r.reset_meep()
    t_norm = time.perf_counter() - t0

    t1 = time.perf_counter()
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, W_WG, H_SI), center=mp.Vector3(0, -Y_OFF, 0), material=si),
        mp.Block(size=mp.Vector3(L_CPL + 3.0, W_WG, H_SI), center=mp.Vector3(+1.5, +Y_OFF, 0), material=si),
    ]
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(pml)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    fr_thr = sim.add_flux(fcen, 0.04, 5, mp.FluxRegion(center=mp.Vector3(x_mon, -Y_OFF, 0), size=mp.Vector3(0, 0.55, 0.9)))
    fr_crs = sim.add_flux(fcen, 0.04, 5, mp.FluxRegion(center=mp.Vector3(x_mon, +Y_OFF, 0), size=mp.Vector3(0, 0.55, 0.9)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(15, mp.Ey, mp.Vector3(x_mon, -Y_OFF, 0), 1e-3))
    t_dev = time.perf_counter() - t1
    t_thr = float(np.array(mp.get_fluxes(fr_thr))[2] / f_ref)
    t_crs = float(np.array(mp.get_fluxes(fr_crs))[2] / f_ref)
    sim.reset_meep()

    if mp.am_master():
        out = {"t_thr": round(t_thr, 4), "t_crs": round(t_crs, 4), "t_norm_s": round(t_norm, 2), "t_dev_s": round(t_dev, 2)}
        (RES_DIR / "coupler_3d_meep.json").write_text(json.dumps(out, indent=2))
        print(f"  [3D Meep Coupler dx=25nm] T_thr={t_thr:.4f}, T_crs={t_crs:.4f} (dev={t_dev:.2f}s, norm={t_norm:.2f}s)", flush=True)


def run_lumerical_3d():
    sys.path.append("/home/segatto/lumerical/v261/api/python")
    import lumapi
    dx = 25e-9
    with lumapi.FDTD(hide=True) as fdtd:
        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x", 0.0); fdtd.set("x span", 7.0e-6)
        fdtd.set("y", 0.0); fdtd.set("y span", 2.8e-6)
        fdtd.set("z", 0.0); fdtd.set("z span", 1.4e-6)
        fdtd.set("z min bc", "Symmetric")
        fdtd.set("background index", N_SIO2)
        fdtd.set("mesh type", "uniform")
        fdtd.set("dx", dx); fdtd.set("dy", dx); fdtd.set("dz", dx)
        fdtd.set("simulation time", 400e-15)
        fdtd.set("auto shutoff min", 1e-4)

        fdtd.addrect(); fdtd.set("x", 0.0); fdtd.set("x span", 10.0e-6); fdtd.set("y", -Y_OFF * 1e-6); fdtd.set("y span", W_WG * 1e-6); fdtd.set("z", 0.0); fdtd.set("z span", H_SI * 1e-6); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("x", 1.5e-6); fdtd.set("x span", (L_CPL + 3.0) * 1e-6); fdtd.set("y", +Y_OFF * 1e-6); fdtd.set("y span", W_WG * 1e-6); fdtd.set("z", 0.0); fdtd.set("z span", H_SI * 1e-6); fdtd.set("index", N_SI)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -3.0e-6); fdtd.set("y", -Y_OFF * 1e-6); fdtd.set("y span", 1.0e-6); fdtd.set("z", 0.0); fdtd.set("z span", 0.9e-6)
        fdtd.set("wavelength start", 1.53e-6); fdtd.set("wavelength stop", 1.57e-6); fdtd.set("mode selection", "fundamental TE mode")

        for name, yc in (("m_thr", -Y_OFF), ("m_crs", +Y_OFF)):
            fdtd.addpower(); fdtd.set("name", name); fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", 3.0e-6); fdtd.set("y", yc * 1e-6); fdtd.set("y span", 0.55e-6); fdtd.set("z", 0.0); fdtd.set("z span", 0.9e-6)
            fdtd.set("override global monitor settings", 1); fdtd.set("frequency points", 5)

        fsp = str(RES_DIR / "lumerical_fsp_10" / "coupler_3d_dx25nm.fsp")
        fdtd.save(fsp)
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        t_thr = float(np.squeeze(fdtd.transmission("m_thr"))[2])
        t_crs = float(np.squeeze(fdtd.transmission("m_crs"))[2])
    out = {"t_thr": round(t_thr, 4), "t_crs": round(t_crs, 4), "t_run_s": round(dt, 2), "fsp_file": fsp}
    (RES_DIR / "coupler_3d_lumerical.json").write_text(json.dumps(out, indent=2))
    print(f"  [3D Lumerical Coupler dx=25nm] T_thr={t_thr:.4f}, T_crs={t_crs:.4f} (run={dt:.2f}s)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "lumerical":
        run_lumerical_3d()
    else:
        run_meep_3d()
