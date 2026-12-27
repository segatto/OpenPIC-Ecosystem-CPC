#!/usr/bin/env python3
"""07_Qian2006_TIR_Bend — Open-Source 2D-FDTD (PyMeep MPI-12) Matching Table 1 (Air & SU-8)."""
import json, math, time
from pathlib import Path
import numpy as np
import meep as mp

HERE = Path(__file__).resolve().parent
# Effective slab/rib indices for 0.75 um Si rib with 0.10 um etch at 1.55 um
N_RIB, N_SLAB = 3.438, 3.412

def run_tir(n_trench=1.57, D_um=-0.070, res_px=50):
    w = 1.60
    sx, sy = 14.0, 14.0
    rib, slab, trench = mp.Medium(index=N_RIB), mp.Medium(index=N_SLAB), mp.Medium(index=n_trench)
    fcen = 1.0 / 1.550
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(-5.2, 0, 0), size=mp.Vector3(0, 4.5, 0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, 0, 0), material=rib)],
        default_material=slab, sources=src, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(+5.2, 0, 0), size=mp.Vector3(0, 4.5, 0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(+5.2, 0, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # 45-deg TIR mirror diagonal x + y = 0 passing through origin, shifted by Goos-Hanchen D
    shift = -D_um
    t_thick = 2.0
    cx = (shift + t_thick/2.0) / math.sqrt(2.0)
    cy = cx
    geom = [
        mp.Block(size=mp.Vector3(sx/2 + w/2, w, mp.inf), center=mp.Vector3((-sx/2 + w/2)/2, 0, 0), material=rib),
        mp.Block(size=mp.Vector3(w, sy/2 + w/2, mp.inf), center=mp.Vector3(0, (-sy/2 + w/2)/2, 0), material=rib),
        mp.Block(size=mp.Vector3(8.0, t_thick, mp.inf), center=mp.Vector3(cx, cy, 0), e1=mp.Vector3(1, -1, 0), e2=mp.Vector3(1, 1, 0), material=trench),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=geom, default_material=slab, sources=src, resolution=res_px, eps_averaging=True,
    )
    md = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(0, -5.2, 0), size=mp.Vector3(4.5, 0, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(0, -5.2, 0), 1e-4))
    eta = -float(mp.get_fluxes(md)[0]) / f_ref
    sim.reset_meep()
    return eta, time.perf_counter() - t1, t_norm

def main():
    eta_air, t1, tn1 = run_tir(1.00, -0.070)
    eta_su8, t2, tn2 = run_tir(1.57, -0.070)
    if mp.am_master():
        out = {"solver": "PyMeep 2D MPI-12", "eta_2D_air": round(eta_air, 4), "eta_2D_SU8": round(eta_su8, 4), "t_dev_s": round(t1+t2, 2), "t_norm_s": round(tn1, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[07 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
