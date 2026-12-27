#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenPIC-Ecosystem-CPC — Full-Wave 2D-FDTD Suite (#06-#10) via PyMeep MPI-12
5 brand-new photonic AI accelerator building blocks (dx = 20 nm, n_core = 2.84, n_clad = 1.444):
  #06: Compact SOI Waveguide Crossing (1.2 x 6.0 um MMI crossing) -> Through T
  #07: Compact 90-deg SOI Bend (R = 4.0 um, w = 500 nm)           -> Bend T
  #08: SOI Add-Drop Microring Weight Cell (R = 5.0 um, gap 160nm) -> FSR (nm) & S_through/S_drop
  #09: 1x4 MMI Broadcast Power Splitter (8.0 x 32.0 um)           -> Total 4-port T
  #10: Asymmetric DC TE0->TE1 Mode Converter (450/930nm, L=14um)  -> Cross T
"""

import json
import math
import time
from pathlib import Path

import meep as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
if mp.am_master():
    RES_DIR.mkdir(parents=True, exist_ok=True)

N_CORE = 2.8400
N_CLAD = 1.4440
RES_PX = 50  # dx = 20 nm
FCEN = 1.0 / 1.550
DF_NARROW = 0.04


def log(msg):
    if mp.am_master():
        print(msg, flush=True)


def run_norm(sx, sy, w_wg, y_pos=0.0, fcen=FCEN, df=DF_NARROW, n_freq=11, fwidth=0.10):
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    x_src = -(sx / 2.0 - 1.6)
    x_mon = +(sx / 2.0 - 1.6)
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=fwidth),
        center=mp.Vector3(x_src, y_pos, 0),
        size=mp.Vector3(0, max(1.3, w_wg * 2.5), 0),
        eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True,
    )]
    t0 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_pos, 0), material=core)],
        default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True,
    )
    mon = sim.add_flux(fcen, df, n_freq, mp.FluxRegion(center=mp.Vector3(x_mon, y_pos, 0), size=mp.Vector3(0, max(1.3, w_wg * 2.5), 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, y_pos, 0), 1e-4))
    flux = np.array(mp.get_fluxes(mon))
    freqs = np.array(mp.get_flux_freqs(mon))
    sim.reset_meep()
    return freqs, flux, time.perf_counter() - t0


def case_06_crossing():
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    sx, sy = 12.0, 12.0
    freqs, f_ref, t_norm = run_norm(sx, sy, 0.50)
    x_src, x_mon = -(sx / 2.0 - 1.6), +(sx / 2.0 - 1.6)
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, 0.50, mp.inf), center=mp.Vector3(0, 0, 0), material=core),
        mp.Block(size=mp.Vector3(0.50, mp.inf, mp.inf), center=mp.Vector3(0, 0, 0), material=core),
        mp.Block(size=mp.Vector3(6.0, 1.20, mp.inf), center=mp.Vector3(0, 0, 0), material=core),
        mp.Block(size=mp.Vector3(1.20, 6.0, mp.inf), center=mp.Vector3(0, 0, 0), material=core),
    ]
    src = [mp.EigenModeSource(src=mp.GaussianSource(FCEN, fwidth=0.10), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]
    t0 = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)], geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True)
    mon = sim.add_flux(FCEN, DF_NARROW, 11, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.3, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    t_dev = time.perf_counter() - t0
    T = np.array(mp.get_fluxes(mon)) / f_ref
    val = float(T[5])  # center 1.55 um
    sim.reset_meep()
    log(f"  [#06 Crossing] T={val:.4f} (dev={t_dev:.2f}s, norm={t_norm:.2f}s)")
    return {"id": "06", "ref": "B06_Crossing", "name": "SOI Waveguide Crossing (1.2x6.0 um)", "metric": "Through T", "os_val": round(val, 4), "t_os_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def case_07_bend90():
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    R, w = 4.0, 0.50
    sx, sy = 10.0, 10.0
    freqs, f_ref, t_norm = run_norm(sx, sy, w)
    # Center of bend arc at (-2.0, -2.0); input along x at y=+2.0 from left, output along y at x=+2.0 downward
    cx, cy = -2.0, -2.0
    geom = [
        mp.Block(size=mp.Vector3(4.0, w, mp.inf), center=mp.Vector3(-4.0, cy + R, 0), material=core),
        mp.Cylinder(radius=R + w / 2.0, center=mp.Vector3(cx, cy, 0), height=mp.inf, material=core),
        mp.Cylinder(radius=R - w / 2.0, center=mp.Vector3(cx, cy, 0), height=mp.inf, material=clad),
        mp.Block(size=mp.Vector3(10.0, 10.0, mp.inf), center=mp.Vector3(cx - 5.0, cy, 0), material=clad),
        mp.Block(size=mp.Vector3(10.0, 10.0, mp.inf), center=mp.Vector3(cx, cy - 5.0, 0), material=clad),
        mp.Block(size=mp.Vector3(4.0, w, mp.inf), center=mp.Vector3(-4.0, cy + R, 0), material=core),
        mp.Block(size=mp.Vector3(w, 4.0, mp.inf), center=mp.Vector3(cx + R, -4.0, 0), material=core),
    ]
    src = [mp.EigenModeSource(src=mp.GaussianSource(FCEN, fwidth=0.10), center=mp.Vector3(-3.4, cy + R, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]
    t0 = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)], geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True)
    mon = sim.add_flux(FCEN, DF_NARROW, 11, mp.FluxRegion(center=mp.Vector3(cx + R, -3.4, 0), size=mp.Vector3(1.3, 0, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(cx + R, -3.4, 0), 1e-4))
    t_dev = time.perf_counter() - t0
    T = -np.array(mp.get_fluxes(mon)) / f_ref  # downward -y flux
    val = float(T[5])
    sim.reset_meep()
    log(f"  [#07 Bend90] T={val:.4f} (dev={t_dev:.2f}s, norm={t_norm:.2f}s)")
    return {"id": "07", "ref": "B07_EulerBend", "name": "SOI 90-deg Compact Bend (R=4.0 um)", "metric": "Bend T", "os_val": round(val, 4), "t_os_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def case_08_add_drop_mrr():
    """SOI Add-Drop MRR (R=5.0 um, w=450 nm, symmetric gap=160 nm) — also saves full S_through/S_drop for 4x4 WDM PNN!"""
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    R, w, gap = 5.0, 0.45, 0.16
    y_bus = R + w + gap
    sx, sy = 16.0, 16.0
    fcen_bb = 0.5 * (1.0 / 1.50 + 1.0 / 1.60)
    df_bb = (1.0 / 1.50 - 1.0 / 1.60)
    n_f = 201
    freqs, f_ref, t_norm = run_norm(sx, sy, w, y_pos=-y_bus, fcen=fcen_bb, df=df_bb, n_freq=n_f, fwidth=0.10)
    x_src, x_mon = -(sx / 2.0 - 1.6), +(sx / 2.0 - 1.6)
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, -y_bus, 0), material=core),
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, +y_bus, 0), material=core),
        mp.Cylinder(radius=R + w / 2.0, center=mp.Vector3(0, 0, 0), height=mp.inf, material=core),
        mp.Cylinder(radius=R - w / 2.0, center=mp.Vector3(0, 0, 0), height=mp.inf, material=clad),
    ]
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen_bb, fwidth=0.10), center=mp.Vector3(x_src, -y_bus, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]
    t0 = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)], geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True)
    mon_thr = sim.add_flux(fcen_bb, df_bb, n_f, mp.FluxRegion(center=mp.Vector3(x_mon, -y_bus, 0), size=mp.Vector3(0, 1.3, 0)))
    mon_drp = sim.add_flux(fcen_bb, df_bb, n_f, mp.FluxRegion(center=mp.Vector3(x_src + 0.3, +y_bus, 0), size=mp.Vector3(0, 1.3, 0)))
    sim.run(until=1350.0)  # 4500 fs physical duration
    t_dev = time.perf_counter() - t0
    T_thr = np.array(mp.get_fluxes(mon_thr)) / f_ref
    T_drp = -np.array(mp.get_fluxes(mon_drp)) / f_ref  # backward -x drop port
    wl_nm = (1.0 / freqs) * 1e3
    order = np.argsort(wl_nm)
    wl_nm, T_thr, T_drp = wl_nm[order], T_thr[order], T_drp[order]

    # Find drop-port resonance peaks to compute exact FSR
    peaks = [i for i in range(2, len(T_drp) - 2) if T_drp[i] > 0.35 and T_drp[i] == max(T_drp[i - 2:i + 3])]
    fsr_nm = float(np.mean(np.diff(wl_nm[peaks]))) if len(peaks) >= 2 else 0.0

    # Capture steady-state field at resonant wavelength for paper figure
    if mp.am_master():
        np.savez(RES_DIR / "add_drop_mrr_meep.npz", wl_nm=wl_nm, T_thr=T_thr, T_drp=T_drp, peaks_nm=wl_nm[peaks], fsr_nm=fsr_nm)
    sim.reset_meep()
    log(f"  [#08 Add-Drop MRR] FSR={fsr_nm:.3f} nm, peaks={np.round(wl_nm[peaks], 2)} (dev={t_dev:.2f}s)")
    return {"id": "08", "ref": "B08_AddDropMRR", "name": "SOI Add-Drop MRR (R=5.0 um, g=160 nm)", "metric": "FSR (nm)", "os_val": round(fsr_nm, 3), "t_os_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def case_09_mmi1x4():
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    w_mmi, l_mmi, w_wg = 8.0, 32.0, 0.50
    sx, sy = l_mmi + 8.0, w_mmi + 4.0
    freqs, f_ref, t_norm = run_norm(sx, sy, w_wg)
    x_src, x_mon = -(l_mmi / 2.0 + 2.2), +(l_mmi / 2.0 + 2.0)
    y_ports = [-3.0, -1.0, +1.0, +3.0]
    geom = [
        mp.Block(size=mp.Vector3(l_mmi, w_mmi, mp.inf), center=mp.Vector3(0, 0, 0), material=core),
        mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(-(l_mmi / 2.0 + 3.0), 0, 0), material=core),
    ]
    for yp in y_ports:
        geom.append(mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(+(l_mmi / 2.0 + 3.0), yp, 0), material=core))
    src = [mp.EigenModeSource(src=mp.GaussianSource(FCEN, fwidth=0.10), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]
    t0 = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)], geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True)
    mons = [sim.add_flux(FCEN, DF_NARROW, 11, mp.FluxRegion(center=mp.Vector3(x_mon, yp, 0), size=mp.Vector3(0, 1.3, 0))) for yp in y_ports]
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, 1.0, 0), 1e-4))
    t_dev = time.perf_counter() - t0
    T_tot = sum(np.array(mp.get_fluxes(m))[5] for m in mons) / float(f_ref[5])
    sim.reset_meep()
    log(f"  [#09 MMI 1x4] Total T={T_tot:.4f} (dev={t_dev:.2f}s, norm={t_norm:.2f}s)")
    return {"id": "09", "ref": "B09_MMI1x4", "name": "SOI 1x4 Broadcast MMI (8x32 um)", "metric": "Total T", "os_val": round(float(T_tot), 4), "t_os_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def case_10_mode_conv():
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    w1, w2, gap, L = 0.45, 0.93, 0.18, 14.0
    y1 = -(gap / 2.0 + w1 / 2.0)
    y2 = +(gap / 2.0 + w2 / 2.0)
    sx, sy = L + 8.0, 6.0
    freqs, f_ref, t_norm = run_norm(sx, sy, w1, y_pos=y1)
    x_src, x_mon = -(L / 2.0 + 2.2), +(L / 2.0 + 2.0)
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w1, mp.inf), center=mp.Vector3(0, y1, 0), material=core),
        mp.Block(size=mp.Vector3(L + 5.0, w2, mp.inf), center=mp.Vector3(+2.5, y2, 0), material=core),
    ]
    src = [mp.EigenModeSource(src=mp.GaussianSource(FCEN, fwidth=0.10), center=mp.Vector3(x_src, y1, 0), size=mp.Vector3(0, 1.1, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]
    t0 = time.perf_counter()
    sim = mp.Simulation(cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)], geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True)
    mon_cross = sim.add_flux(FCEN, DF_NARROW, 11, mp.FluxRegion(center=mp.Vector3(x_mon, y2, 0), size=mp.Vector3(0, 1.6, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, y2, 0), 1e-4))
    t_dev = time.perf_counter() - t0
    T_cross = float(np.array(mp.get_fluxes(mon_cross))[5] / f_ref[5])
    sim.reset_meep()
    log(f"  [#10 Mode Conv] Cross T={T_cross:.4f} (dev={t_dev:.2f}s, norm={t_norm:.2f}s)")
    return {"id": "10", "ref": "B10_ModeConv", "name": "SOI TE0-TE1 Mode Converter (L=14 um)", "metric": "Cross T", "os_val": round(T_cross, 4), "t_os_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}


def main():
    log("=== Running Full-Wave 2D-FDTD Suite (#06-#10) via PyMeep MPI-12 ===")
    rows = [
        case_06_crossing(),
        case_07_bend90(),
        case_08_add_drop_mrr(),
        case_09_mmi1x4(),
        case_10_mode_conv(),
    ]
    if mp.am_master():
        out_path = RES_DIR / "suite10_fdtd_meep.json"
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        log(f"Saved PyMeep FDTD results to {out_path}")


if __name__ == "__main__":
    main()
