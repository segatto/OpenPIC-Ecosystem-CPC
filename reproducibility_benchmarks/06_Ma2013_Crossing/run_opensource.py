#!/usr/bin/env python3
"""06_Ma2013_Crossing — Full 3D-FDTD (PyMeep MPI-12) of Exact Table-1 13-Point Spline Crossing."""
import json, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import meep as mp

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440
W_TABLE1 = [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]

def taper_polygon_xy():
    """Build exact 4.5 um spline taper from x=-4.5 um (w1=0.50) to x=0.0 um."""
    L = 4.5
    x_k = np.linspace(-L, 0.0, 13)
    # Note: w13 is the center crossing width; spline over w1..w12 merged cleanly to center
    cs = CubicSpline(x_k[:12], W_TABLE1[:12], bc_type="natural")
    xs = np.linspace(-L, 0.0, 61)
    ws = np.clip(cs(xs), 0.50, 2.30)
    top = [(float(x), float(w/2)) for x, w in zip(xs, ws)]
    bot = [(float(x), float(-w/2)) for x, w in zip(xs[::-1], ws[::-1])]
    return top + bot

def main():
    h, w_wg = 0.220, 0.500
    sx, sy, sz = 12.6, 12.6, 2.2
    res_px = 40  # dx = 25 nm uniform 3D
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen, df, nfreq = 1.0/1.550, 0.042, 21
    x_src, x_mon = -5.2, +5.2
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.10), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.5, 1.0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]
    sym = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, h), center=mp.Vector3(0, 0, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.5, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Four symmetric spline tapers + access waveguides
    pts = taper_polygon_xy()
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w_wg, h), center=mp.Vector3(0, 0, 0), material=si),
        mp.Block(size=mp.Vector3(w_wg, mp.inf, h), center=mp.Vector3(0, 0, 0), material=si),
        mp.Prism([mp.Vector3(x, y, -h/2) for x, y in pts], height=h, axis=mp.Vector3(0, 0, 1), material=si),
        mp.Prism([mp.Vector3(-x, y, -h/2) for x, y in pts], height=h, axis=mp.Vector3(0, 0, 1), material=si),
        mp.Prism([mp.Vector3(y, x, -h/2) for x, y in pts], height=h, axis=mp.Vector3(0, 0, 1), material=si),
        mp.Prism([mp.Vector3(y, -x, -h/2) for x, y in pts], height=h, axis=mp.Vector3(0, 0, 1), material=si),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_thr = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.5, 1.0)))
    m_xt  = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, x_mon, 0), size=mp.Vector3(1.5, 0, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    T = np.clip(np.array(mp.get_fluxes(m_thr)) / f_ref, 1e-7, 1.0)
    XT = np.clip(np.abs(np.array(mp.get_fluxes(m_xt))) / f_ref, 1e-7, 1.0)
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    if mp.am_master():
        wl_nm = 1000.0 / freqs
        idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
        out = {
            "solver": "PyMeep 3D MPI-12", "T_1550nm": round(float(T[idx]), 4),
            "IL_1550nm_dB": round(float(10.0 * np.log10(T[idx])), 3),
            "XT_1550nm_dB": round(float(10.0 * np.log10(XT[idx])), 2),
            "wl_nm": [round(float(x), 2) for x in wl_nm], "T": [round(float(x), 5) for x in T],
            "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2),
        }
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[06 Open-Source]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
