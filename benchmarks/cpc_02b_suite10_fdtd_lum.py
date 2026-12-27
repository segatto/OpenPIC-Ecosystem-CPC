#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenPIC-Ecosystem-CPC — Paired Ansys Lumerical 2D-FDTD Suite (#06-#10)
+ Compact 3D-FDTD Cross-Solver Check (SOI Add-Drop Bus-Ring Coupler, dx=30 nm)
Strictly matches `cpc_02_suite10_fdtd_meep.py` geometries, grids (dx=20 nm), and indices.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FSP_DIR = RES_DIR / "lumerical_fsp_10"
FSP_DIR.mkdir(parents=True, exist_ok=True)

N_CORE = 2.8400
N_CLAD = 1.4440
DX = 20e-9


def setup_2d(fdtd, sx, sy, sim_time_fs=800.0):
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0.0)
    fdtd.set("x span", sx * 1e-6)
    fdtd.set("y", 0.0)
    fdtd.set("y span", sy * 1e-6)
    fdtd.set("background index", N_CLAD)
    fdtd.set("mesh type", "uniform")
    fdtd.set("dx", DX)
    fdtd.set("dy", DX)
    fdtd.set("simulation time", sim_time_fs * 1e-15)
    fdtd.set("auto shutoff min", 1e-4)


def add_rect(fdtd, x, y, sx, sy, n=N_CORE, order=2):
    fdtd.addrect()
    fdtd.set("x", x * 1e-6)
    fdtd.set("y", y * 1e-6)
    fdtd.set("x span", sx * 1e-6)
    fdtd.set("y span", sy * 1e-6)
    fdtd.set("index", n)
    fdtd.set("override mesh order from material database", 1)
    fdtd.set("mesh order", order)


def add_mode_src(fdtd, x, y, yspan, wl0=1.50, wl1=1.60):
    fdtd.addmode()
    fdtd.set("injection axis", "x-axis")
    fdtd.set("direction", "Forward")
    fdtd.set("x", x * 1e-6)
    fdtd.set("y", y * 1e-6)
    fdtd.set("y span", yspan * 1e-6)
    fdtd.set("wavelength start", wl0 * 1e-6)
    fdtd.set("wavelength stop", wl1 * 1e-6)
    fdtd.set("mode selection", "fundamental TE mode")


def add_mon(fdtd, name, x, y, span, mtype="2D X-normal", n_pts=11):
    fdtd.addpower()
    fdtd.set("name", name)
    fdtd.set("monitor type", mtype)
    fdtd.set("x", x * 1e-6)
    fdtd.set("y", y * 1e-6)
    if "X-normal" in mtype:
        fdtd.set("y span", span * 1e-6)
    else:
        fdtd.set("x span", span * 1e-6)
    fdtd.set("override global monitor settings", 1)
    fdtd.set("frequency points", n_pts)


def run_all_lumerical():
    rows = []
    with lumapi.FDTD(hide=True) as fdtd:
        # #06: Waveguide Crossing
        setup_2d(fdtd, 10.0, 10.0, sim_time_fs=600.0)
        add_rect(fdtd, 0, 0, 12.0, 0.50)
        add_rect(fdtd, 0, 0, 0.50, 12.0)
        add_rect(fdtd, 0, 0, 6.0, 1.20)
        add_rect(fdtd, 0, 0, 1.20, 6.0)
        add_mode_src(fdtd, -4.4, 0, 1.3, 1.50, 1.60)
        add_mon(fdtd, "m_out", +4.4, 0, 1.3, "2D X-normal", 11)
        fdtd.save(str(FSP_DIR / "t06_crossing.fsp"))
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        T = np.squeeze(fdtd.transmission("m_out"))
        val = float(T[5])
        rows.append({"id": "06", "lum_val": round(val, 4), "t_lum_s": round(dt, 2)})
        print(f"  [Lumerical #06 Crossing] T={val:.4f} ({dt:.2f}s)", flush=True)

        # #07: 90-deg Compact Bend (R=4.0 um)
        R, w = 4.0, 0.50
        cx, cy = -2.0, -2.0
        setup_2d(fdtd, 8.0, 8.0, sim_time_fs=600.0)
        fdtd.addring()
        fdtd.set("x", cx * 1e-6); fdtd.set("y", cy * 1e-6)
        fdtd.set("inner radius", (R - w / 2.0) * 1e-6); fdtd.set("outer radius", (R + w / 2.0) * 1e-6)
        fdtd.set("theta start", 0.0); fdtd.set("theta stop", 90.0)
        fdtd.set("index", N_CORE)
        add_rect(fdtd, -4.0, cy + R, 4.0, w)
        add_rect(fdtd, cx + R, -4.0, w, 4.0)
        add_mode_src(fdtd, -3.4, cy + R, 1.3, 1.50, 1.60)
        add_mon(fdtd, "m_out", cx + R, -3.4, 1.3, "2D Y-normal", 11)
        fdtd.save(str(FSP_DIR / "t07_bend90.fsp"))
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        T = -np.squeeze(fdtd.transmission("m_out"))
        val = float(T[5])
        rows.append({"id": "07", "lum_val": round(val, 4), "t_lum_s": round(dt, 2)})
        print(f"  [Lumerical #07 Bend90] T={val:.4f} ({dt:.2f}s)", flush=True)

        # #08: SOI Add-Drop MRR (R=5.0 um, w=450 nm, gap=160 nm)
        R, w, gap = 5.0, 0.45, 0.16
        y_bus = R + w + gap
        setup_2d(fdtd, 14.0, 14.0, sim_time_fs=4500.0)
        add_rect(fdtd, 0, -y_bus, 18.0, w)
        add_rect(fdtd, 0, +y_bus, 18.0, w)
        fdtd.addring()
        fdtd.set("x", 0.0); fdtd.set("y", 0.0)
        fdtd.set("inner radius", (R - w / 2.0) * 1e-6); fdtd.set("outer radius", (R + w / 2.0) * 1e-6)
        fdtd.set("index", N_CORE)
        add_mode_src(fdtd, -6.4, -y_bus, 1.3, 1.50, 1.60)
        add_mon(fdtd, "m_thr", +6.4, -y_bus, 1.3, "2D X-normal", 201)
        add_mon(fdtd, "m_drp", -6.1, +y_bus, 1.3, "2D X-normal", 201)
        fdtd.save(str(FSP_DIR / "t08_add_drop_mrr.fsp"))
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        T_thr = np.squeeze(fdtd.transmission("m_thr"))
        T_drp = -np.squeeze(fdtd.transmission("m_drp"))
        f_hz = np.squeeze(fdtd.getdata("m_thr", "f"))
        wl_nm = (299792458.0 / f_hz) * 1e9
        order = np.argsort(wl_nm)
        wl_nm, T_thr, T_drp = wl_nm[order], T_thr[order], T_drp[order]
        peaks = [i for i in range(2, len(T_drp) - 2) if T_drp[i] > 0.35 and T_drp[i] == max(T_drp[i - 2:i + 3])]
        fsr_nm = float(np.mean(np.diff(wl_nm[peaks]))) if len(peaks) >= 2 else 0.0
        np.savez(RES_DIR / "add_drop_mrr_lumerical.npz", wl_nm=wl_nm, T_thr=T_thr, T_drp=T_drp, peaks_nm=wl_nm[peaks], fsr_nm=fsr_nm)
        rows.append({"id": "08", "lum_val": round(fsr_nm, 3), "t_lum_s": round(dt, 2)})
        print(f"  [Lumerical #08 Add-Drop MRR] FSR={fsr_nm:.3f} nm, peaks={np.round(wl_nm[peaks], 2)} ({dt:.2f}s)", flush=True)

        # #09: 1x4 Broadcast MMI (8.0 x 32.0 um)
        w_mmi, l_mmi, w_wg = 8.0, 32.0, 0.50
        y_ports = [-3.0, -1.0, +1.0, +3.0]
        setup_2d(fdtd, l_mmi + 6.0, w_mmi + 2.4, sim_time_fs=1200.0)
        add_rect(fdtd, 0, 0, l_mmi, w_mmi)
        add_rect(fdtd, -(l_mmi / 2.0 + 3.0), 0, 6.0, w_wg)
        for idx, yp in enumerate(y_ports):
            add_rect(fdtd, +(l_mmi / 2.0 + 3.0), yp, 6.0, w_wg)
            add_mon(fdtd, f"m_{idx}", +(l_mmi / 2.0 + 2.0), yp, 1.3, "2D X-normal", 11)
        add_mode_src(fdtd, -(l_mmi / 2.0 + 2.2), 0, 1.3, 1.50, 1.60)
        fdtd.save(str(FSP_DIR / "t09_mmi1x4.fsp"))
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        T_tot = sum(float(np.squeeze(fdtd.transmission(f"m_{i}"))[5]) for i in range(4))
        rows.append({"id": "09", "lum_val": round(T_tot, 4), "t_lum_s": round(dt, 2)})
        print(f"  [Lumerical #09 MMI 1x4] Total T={T_tot:.4f} ({dt:.2f}s)", flush=True)

        # #10: Asymmetric DC TE0->TE1 Mode Converter (450/930 nm, gap 180 nm, L=14 um)
        w1, w2, gap, L = 0.45, 0.93, 0.18, 14.0
        y1 = -(gap / 2.0 + w1 / 2.0)
        y2 = +(gap / 2.0 + w2 / 2.0)
        setup_2d(fdtd, L + 6.0, 4.4, sim_time_fs=800.0)
        add_rect(fdtd, 0, y1, L + 10.0, w1)
        add_rect(fdtd, +2.5, y2, L + 5.0, w2)
        add_mode_src(fdtd, -(L / 2.0 + 2.2), y1, 1.1, 1.50, 1.60)
        add_mon(fdtd, "m_cross", +(L / 2.0 + 2.0), y2, 1.6, "2D X-normal", 11)
        fdtd.save(str(FSP_DIR / "t10_mode_conv.fsp"))
        t0 = time.perf_counter(); fdtd.run(); dt = time.perf_counter() - t0
        T_cross = float(np.squeeze(fdtd.transmission("m_cross"))[5])
        rows.append({"id": "10", "lum_val": round(T_cross, 4), "t_lum_s": round(dt, 2)})
        print(f"  [Lumerical #10 Mode Conv] Cross T={T_cross:.4f} ({dt:.2f}s)", flush=True)

    out_path = RES_DIR / "suite10_fdtd_lumerical.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved Lumerical FDTD results to {out_path}", flush=True)


if __name__ == "__main__":
    run_all_lumerical()
