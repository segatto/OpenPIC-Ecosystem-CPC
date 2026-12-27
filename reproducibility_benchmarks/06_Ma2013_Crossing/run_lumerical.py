#!/usr/bin/env python3
"""06_Ma2013_Crossing — Paired Ansys Lumerical 3D-FDTD Verification."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440
W_TABLE1 = [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]

def taper_verts_m():
    x_k = np.linspace(-4.5, 0.0, 13)
    cs = CubicSpline(x_k[:12], W_TABLE1[:12], bc_type="natural")
    xs = np.linspace(-4.5, 0.0, 61)
    ws = np.clip(cs(xs), 0.50, 2.30)
    return np.vstack([np.column_stack([xs, ws/2]), np.column_stack([xs[::-1], -ws[::-1]/2])]) * 1e-6

def main():
    t0 = time.perf_counter()
    with lumapi.FDTD(hide=True) as fdtd:
        h, w_wg = 0.22e-6, 0.50e-6
        sx, sy, sz = 11.4e-6, 11.4e-6, 2.0e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
        fdtd.set("background index", N_SIO2); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
        fdtd.set("y min bc", "Anti-Symmetric"); fdtd.set("z min bc", "Symmetric")
        fdtd.set("simulation time", 1000e-15); fdtd.set("auto shutoff min", 1e-5)

        fdtd.addrect(); fdtd.set("name", "wg_x"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6); fdtd.set("y", 0); fdtd.set("y span", w_wg); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("name", "wg_y"); fdtd.set("x", 0); fdtd.set("x span", w_wg); fdtd.set("y", 0); fdtd.set("y span", sy+2e-6); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        v = taper_verts_m()
        for nm, vv in [("tW", v), ("tE", np.column_stack([-v[:,0], v[:,1]])), ("tS", np.column_stack([v[:,1], v[:,0]])), ("tN", np.column_stack([v[:,1], -v[:,0]]))]:
            fdtd.addpoly(); fdtd.set("name", nm); fdtd.set("vertices", vv); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 1.5e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", +5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 1.5e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.addpower(); fdtd.set("name", "XT_mon"); fdtd.set("monitor type", "2D Y-normal")
        fdtd.set("x", 0); fdtd.set("x span", 1.5e-6); fdtd.set("y", +5.0e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.setglobalmonitor("frequency points", 21)
        fdtd.save(str(HERE / "lumerical_project.fsp"))
        fdtd.run()
        T = np.clip(np.abs(np.squeeze(fdtd.transmission("T_mon"))), 1e-7, 1.0)
        XT = np.clip(np.abs(np.squeeze(fdtd.transmission("XT_mon"))), 1e-7, 1.0)
        wl_nm = 299792458.0 / np.squeeze(fdtd.getdata("T_mon", "f")) * 1e9
    dt = time.perf_counter() - t0
    idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
    out = {
        "solver": "Ansys Lumerical 3D-FDTD", "T_1550nm": round(float(T[idx]), 4),
        "IL_1550nm_dB": round(float(10.0 * np.log10(T[idx])), 3),
        "XT_1550nm_dB": round(float(10.0 * np.log10(XT[idx])), 2),
        "wl_nm": [round(float(x), 2) for x in wl_nm], "T": [round(float(x), 5) for x in T], "elapsed_s": round(dt, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[06 Lumerical]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
