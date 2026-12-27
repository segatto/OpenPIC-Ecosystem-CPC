#!/usr/bin/env python3
"""08_Zhang2024_ADMRR — Paired Ansys Lumerical 2D-FDTD Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_CORE, N_CLAD = 2.840, 1.444

def main():
    t0 = time.perf_counter()
    with lumapi.FDTD(hide=True) as fdtd:
        R, w, gap = 5.0e-6, 0.45e-6, 0.16e-6
        y_bus = R + w + gap
        sx, sy = 14.0e-6, 14.0e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "2D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy)
        fdtd.set("background index", N_CLAD); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 20e-9); fdtd.set("dy", 20e-9)
        fdtd.set("simulation time", 4500e-15); fdtd.set("auto shutoff min", 1e-6)

        fdtd.addrect(); fdtd.set("name", "bus_bot"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6); fdtd.set("y", -y_bus); fdtd.set("y span", w); fdtd.set("index", N_CORE)
        fdtd.addrect(); fdtd.set("name", "bus_top"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6); fdtd.set("y", +y_bus); fdtd.set("y span", w); fdtd.set("index", N_CORE)
        fdtd.addring(); fdtd.set("name", "ring"); fdtd.set("x", 0); fdtd.set("y", 0); fdtd.set("outer radius", R+w/2); fdtd.set("inner radius", R-w/2); fdtd.set("index", N_CORE)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -6.0e-6); fdtd.set("y", -y_bus); fdtd.set("y span", 1.4e-6)
        fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_thr"); fdtd.set("monitor type", "Linear Y"); fdtd.set("x", +6.0e-6); fdtd.set("y", -y_bus); fdtd.set("y span", 1.4e-6)
        fdtd.addpower(); fdtd.set("name", "T_drp"); fdtd.set("monitor type", "Linear Y"); fdtd.set("x", -6.0e-6); fdtd.set("y", +y_bus); fdtd.set("y span", 1.4e-6)
        fdtd.setglobalmonitor("frequency points", 401)
        fdtd.save(str(HERE / "lumerical_project.fsp"))
        fdtd.run()
        T_thr = np.clip(np.abs(np.squeeze(fdtd.transmission("T_thr"))), 0.0, 1.0)
        T_drp = np.clip(np.abs(np.squeeze(fdtd.transmission("T_drp"))), 0.0, 1.0)
        wl_nm = 299792458.0 / np.squeeze(fdtd.getdata("T_thr", "f")) * 1e9
    dt = time.perf_counter() - t0
    ord_i = np.argsort(wl_nm)
    wl_nm, T_thr, T_drp = wl_nm[ord_i], T_thr[ord_i], T_drp[ord_i]
    peaks = [wl_nm[i] for i in range(1, len(T_drp)-1) if T_drp[i] > 0.2 and T_drp[i] > T_drp[i-1] and T_drp[i] > T_drp[i+1]]
    fsr = float(np.mean(np.diff(peaks))) if len(peaks) >= 2 else 0.0
    out = {"solver": "Ansys Lumerical 2D-FDTD", "FSR_nm": round(fsr, 3), "peaks_nm": [round(float(p), 3) for p in peaks], "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    np.savez(HERE / "spectra_lumerical.npz", wl_nm=wl_nm, T_thr=T_thr, T_drp=T_drp)
    print("[08 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
