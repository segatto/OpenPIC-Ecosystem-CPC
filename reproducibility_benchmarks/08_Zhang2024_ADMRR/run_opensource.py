#!/usr/bin/env python3
"""08_Zhang2024_ADMRR — Open-Source 2D-FDTD (PyMeep MPI-12) Add-Drop MRR Transfer."""
import json, time
from pathlib import Path
import numpy as np
import meep as mp

HERE = Path(__file__).resolve().parent
N_CORE, N_CLAD = 2.840, 1.444

def main():
    R, w, gap = 5.0, 0.45, 0.16
    y_bus = R + w + gap
    sx, sy, res_px = 16.0, 16.0, 50  # dx = 20 nm
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    fcen, df, nfreq = 1.0/1.550, 0.042, 401
    x_src, x_mon = -6.2, +6.2
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.10), center=mp.Vector3(x_src, -y_bus, 0), size=mp.Vector3(0, 1.4, 0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, -y_bus, 0), material=core)],
        default_material=clad, sources=src, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, -y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, -y_bus, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, -y_bus, 0), material=core),
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, +y_bus, 0), material=core),
        mp.Cylinder(radius=R + w/2, center=mp.Vector3(0, 0, 0), height=mp.inf, material=core),
        mp.Cylinder(radius=R - w/2, center=mp.Vector3(0, 0, 0), height=mp.inf, material=clad),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=geom, default_material=clad, sources=src, resolution=res_px, eps_averaging=True,
    )
    m_thr = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, -y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    m_drp = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_src, +y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    sim.run(until=1350)  # 4500 fs
    T_thr = np.clip(np.array(mp.get_fluxes(m_thr)) / f_ref, 0.0, 1.0)
    T_drp = np.clip(-np.array(mp.get_fluxes(m_drp)) / f_ref, 0.0, 1.0)
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    if mp.am_master():
        wl_nm = 1000.0 / freqs
        ord_i = np.argsort(wl_nm)
        wl_nm, T_thr, T_drp = wl_nm[ord_i], T_thr[ord_i], T_drp[ord_i]
        # Peak detection
        peaks = [wl_nm[i] for i in range(1, len(T_drp)-1) if T_drp[i] > 0.2 and T_drp[i] > T_drp[i-1] and T_drp[i] > T_drp[i+1]]
        fsr = float(np.mean(np.diff(peaks))) if len(peaks) >= 2 else 0.0
        out = {"solver": "PyMeep 2D MPI-12", "FSR_nm": round(fsr, 3), "peaks_nm": [round(float(p), 3) for p in peaks], "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        np.savez(HERE / "spectra_opensource.npz", wl_nm=wl_nm, T_thr=T_thr, T_drp=T_drp)
        print("[08 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
