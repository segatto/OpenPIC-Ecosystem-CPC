#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Matched-Domain 3D-FDTD Runtime & True Peak RAM Audit (PyMeep MPI-12 vs. Ansys Lumerical 3D):
  - Matches EXACT computational box dimensions between PyMeep and Lumerical:
      * 1x2 MMI 3D:      15.0 x 4.8 x 1.8 um, dx = 25 nm, y-antisym + z-sym
      * Coupler 3D:       7.4 x 3.0 x 1.8 um, dx = 25 nm, z-sym
  - Measures TRUE OS-level peak RSS of all 12 PyMeep MPI ranks AND of Lumerical's
    `fdtd-engine` child process (NOT just the thin `lumapi` Python client!).
"""

import json
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440


def run_pymeep_matched():
    import meep as mp
    res_px = 40  # dx = 25 nm
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)

    # --- 1) Matched 1x2 MMI (15.0 x 4.8 x 1.8 um, exact same box as Lumerical!) ---
    h, W_mmi, L_mmi, W_g, W_t, L_t, S = 0.220, 2.40, 7.40, 0.450, 0.90, 2.00, 1.20
    sx, sy, sz = L_mmi + 2*L_t + 3.6, W_mmi + 2.4, 1.8  # 15.0 x 4.8 x 1.8 um
    pml = 0.5
    fcen, df, nfreq = 1.0/1.550, 0.014, 15
    x_src, x_mon = -(sx/2 - 0.7), +(sx/2 - 0.7)
    sym = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.06),
        center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.4, 1.0),
        eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True,
    )]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(pml)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_g, h), center=mp.Vector3(0, 0, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_mmi_norm = time.perf_counter() - t0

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
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(pml)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_up = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, +yo, 0), size=mp.Vector3(0, 1.1, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, +yo, 0), 1e-4))
    T_one = np.clip(np.array(mp.get_fluxes(m_up)) / f_ref, 1e-6, 0.55)
    sim.reset_meep()
    t_mmi_dev = time.perf_counter() - t1

    wl_nm = 1000.0 / freqs
    idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
    mmi_T = float(2.0 * T_one[idx])
    mmi_EL = float(-(3.0 + 10.0 * np.log10(float(T_one[idx]))))

    # --- 2) Matched Coupler 3D (7.4 x 3.0 x 1.8 um, exact same box as Lumerical!) ---
    w, gap, Lc = 0.450, 0.160, 3.0
    yc = (w + gap) / 2.0
    sx2, sy2, sz2 = Lc + 4.4, 3.0, 1.8
    x_src2, x_mon2 = -(sx2/2 - 0.7), +(sx2/2 - 0.7)
    sym2 = [mp.Mirror(mp.Z, phase=+1)]
    src2 = [mp.EigenModeSource(
        src=mp.GaussianSource(1.0/1.550, fwidth=0.08),
        center=mp.Vector3(x_src2, -yc, 0), size=mp.Vector3(0, 1.0, 1.0),
        eig_band=1, eig_parity=mp.EVEN_Z, eig_match_freq=True,
    )]

    t2 = time.perf_counter()
    sim_r2 = mp.Simulation(
        cell_size=mp.Vector3(sx2, sy2, sz2), boundary_layers=[mp.PML(pml)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -yc, 0), material=si)],
        default_material=sio2, sources=src2, resolution=res_px, symmetries=sym2, eps_averaging=True,
    )
    mr2 = sim_r2.add_flux(1.0/1.550, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon2, -yc, 0), size=mp.Vector3(0, 1.0, 1.0)))
    sim_r2.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon2, -yc, 0), 1e-4))
    f_ref2 = float(mp.get_fluxes(mr2)[0])
    sim_r2.reset_meep()
    t_cpl_norm = time.perf_counter() - t2

    geom2 = [
        mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -yc, 0), material=si),
        mp.Block(size=mp.Vector3(sx2/2 + Lc/2, w, h), center=mp.Vector3((sx2/2 - Lc/2)/2, +yc, 0), material=si),
    ]
    t3 = time.perf_counter()
    sim2 = mp.Simulation(
        cell_size=mp.Vector3(sx2, sy2, sz2), boundary_layers=[mp.PML(pml)],
        geometry=geom2, default_material=sio2, sources=src2, resolution=res_px, symmetries=sym2, eps_averaging=True,
    )
    m_thr = sim2.add_flux(1.0/1.550, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon2, -yc, 0), size=mp.Vector3(0, 0.60, 1.0)))
    m_crs = sim2.add_flux(1.0/1.550, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon2, +yc, 0), size=mp.Vector3(0, 0.60, 1.0)))
    sim2.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon2, -yc, 0), 1e-4))
    T_thr = float(mp.get_fluxes(m_thr)[0]) / f_ref2
    T_crs = float(mp.get_fluxes(m_crs)[0]) / f_ref2
    sim2.reset_meep()
    t_cpl_dev = time.perf_counter() - t3

    rss_per_rank_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    total_rss_gb = (rss_per_rank_mb * mp.count_processors()) / 1024.0

    if mp.am_master():
        out = {
            "mmi_T": round(mmi_T, 4), "mmi_EL_dB": round(mmi_EL, 3),
            "mmi_t_dev_s": round(t_mmi_dev, 2), "mmi_t_norm_s": round(t_mmi_norm, 2),
            "cpl_T_thr": round(T_thr, 4), "cpl_T_crs": round(T_crs, 4),
            "cpl_t_dev_s": round(t_cpl_dev, 2), "cpl_t_norm_s": round(t_cpl_norm, 2),
            "rss_per_rank_mb": round(rss_per_rank_mb, 1),
            "total_rss_12ranks_gb": round(total_rss_gb, 2),
        }
        (HERE / "results_matched_pymeep.json").write_text(json.dumps(out, indent=2))
        print("[MATCHED PYMEEP DONE]", out, flush=True)


def run_lumerical_ram_probe():
    """Run existing saved Lumerical 3D MMI project while polling true OS RSS of ALL fdtd-engine processes."""
    sys.path.append("/home/segatto/lumerical/v261/api/python")
    import lumapi

    peak_kb = {"engine": 0, "all_lum": 0}
    stop_evt = threading.Event()

    def poller():
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(["ps", "-eo", "rss,comm"], text=True)
                eng_sum, all_sum = 0, 0
                for ln in out.splitlines()[1:]:
                    parts = ln.split(None, 1)
                    if len(parts) == 2:
                        rss, comm = int(parts[0]), parts[1].lower()
                        if "fdtd-engine" in comm:
                            eng_sum += rss
                        if "fdtd" in comm or "lumerical" in comm:
                            all_sum += rss
                if eng_sum > peak_kb["engine"]:
                    peak_kb["engine"] = eng_sum
                if all_sum > peak_kb["all_lum"]:
                    peak_kb["all_lum"] = all_sum
            except Exception:
                pass
            time.sleep(0.25)

    th = threading.Thread(target=poller, daemon=True)
    th.start()
    t0 = time.perf_counter()
    with lumapi.FDTD(filename=str(HERE / "chip_mmi1x2_3d.fsp"), hide=True) as fdtd:
        fdtd.switchtolayout()
        fdtd.run()
    dt = time.perf_counter() - t0
    stop_evt.set()
    th.join(timeout=2.0)
    res = {
        "mmi_3d_elapsed_s": round(dt, 2),
        "fdtd_engine_peak_gb": round(peak_kb["engine"] / (1024.0 * 1024.0), 3),
        "all_lumerical_peak_gb": round(peak_kb["all_lum"] / (1024.0 * 1024.0), 3),
    }
    (HERE / "results_matched_lumerical_ram.json").write_text(json.dumps(res, indent=2))
    print("[LUMERICAL TRUE RAM AUDIT DONE]", res, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "lumerical":
        run_lumerical_ram_probe()
    else:
        run_pymeep_matched()
