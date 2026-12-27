#!/usr/bin/env python3
"""07_Qian2006_TIR_Bend — Paired Ansys Lumerical 2D-FDTD Verification."""
import json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_RIB, N_SLAB = 3.438, 3.412

def main():
    t0 = time.perf_counter()
    res = {}
    with lumapi.FDTD(hide=True) as fdtd:
        for label, n_tr in [("air", 1.00), ("SU8", 1.57)]:
            w, D_um = 1.60e-6, -0.070e-6
            sx, sy = 12.0e-6, 12.0e-6
            fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "2D")
            fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy)
            fdtd.set("background index", N_SLAB); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 20e-9); fdtd.set("dy", 20e-9)
            fdtd.set("simulation time", 1000e-15); fdtd.set("auto shutoff min", 1e-5)

            fdtd.addrect(); fdtd.set("name", "wg_in"); fdtd.set("x min", -sx/2-1e-6); fdtd.set("x max", w/2); fdtd.set("y", 0); fdtd.set("y span", w); fdtd.set("index", N_RIB)
            fdtd.addrect(); fdtd.set("name", "wg_out"); fdtd.set("x", 0); fdtd.set("x span", w); fdtd.set("y min", -sy/2-1e-6); fdtd.set("y max", w/2); fdtd.set("index", N_RIB)
            shift = -D_um
            t_thick = 2.0e-6
            cx = (shift + t_thick/2.0) / math.sqrt(2.0)
            fdtd.addrect(); fdtd.set("name", "trench"); fdtd.set("x", cx); fdtd.set("y", cx); fdtd.set("x span", 8.0e-6); fdtd.set("y span", t_thick)
            fdtd.set("first axis", "z"); fdtd.set("rotation 1", -45); fdtd.set("index", n_tr); fdtd.set("override mesh order from material database", 1); fdtd.set("mesh order", 1)

            fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
            fdtd.set("x", -5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 4.5e-6)
            fdtd.set("wavelength start", 1.55e-6); fdtd.set("wavelength stop", 1.55e-6); fdtd.set("mode selection", "fundamental TE mode")
            fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "Linear X")
            fdtd.set("x", 0); fdtd.set("x span", 4.5e-6); fdtd.set("y", -5.0e-6)
            fdtd.save(str(HERE / f"lumerical_project_{label}.fsp"))
            fdtd.run()
            res[label] = float(np.abs(np.squeeze(fdtd.transmission("T_mon"))))
    dt = time.perf_counter() - t0
    out = {"solver": "Ansys Lumerical 2D-FDTD", "eta_2D_air": round(res["air"], 4), "eta_2D_SU8": round(res["SU8"], 4), "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[07 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
