#!/usr/bin/env python3
"""04_Zhu2018_ADC_WDM — Paired Ansys Lumerical MODE + 3D-FDTD S-Bend Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def main():
    with lumapi.MODE(hide=True) as mode:
        mode.newproject(); mode.addfde(); mode.set("solver type", "2D X normal")
        mode.set("x", 0); mode.set("y", 0); mode.set("y span", 4e-6); mode.set("z", 0.11e-6); mode.set("z span", 3.3e-6)
        mode.set("background index", N_SIO2); mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", 15e-9)
        mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", 15e-9); mode.set("wavelength", 1.55e-6)
        mode.addrect(); mode.set("name", "core"); mode.set("x", 0); mode.set("x span", 1e-6)
        mode.set("y", 0); mode.set("y span", 0.40e-6); mode.set("z min", 0); mode.set("z max", 0.22e-6); mode.set("index", N_SI)
        mode.findmodes()
        neff_400 = float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))

    t0 = time.perf_counter()
    with lumapi.FDTD(hide=True) as fdtd:
        w, h, Lx, Ly = 0.40e-6, 0.22e-6, 6.0e-6, 1.6e-6
        sx, sy, sz = Lx + 3.2e-6, Ly + 2.6e-6, 2.0e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
        fdtd.set("background index", N_SIO2); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
        fdtd.set("simulation time", 800e-15); fdtd.set("auto shutoff min", 1e-5)

        xs = np.linspace(-Lx/2, Lx/2, 65)
        ys = -Ly/2 + (Ly/2) * (1.0 - np.cos(np.pi * (xs + Lx/2) / Lx))
        dydx = (Ly * np.pi / (2.0 * Lx)) * np.sin(np.pi * (xs + Lx/2) / Lx)
        ang = np.arctan(dydx); nx, ny = -np.sin(ang), np.cos(ang)
        verts = np.vstack([
            np.column_stack([xs + (w/2)*nx, ys + (w/2)*ny]),
            np.column_stack([xs[::-1] - (w/2)*nx[::-1], ys[::-1] - (w/2)*ny[::-1]]),
        ])
        fdtd.addrect(); fdtd.set("name", "in_wg"); fdtd.set("x min", -sx/2-1e-6); fdtd.set("x max", -Lx/2)
        fdtd.set("y", -Ly/2); fdtd.set("y span", w); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("name", "out_wg"); fdtd.set("x min", +Lx/2); fdtd.set("x max", sx/2+1e-6)
        fdtd.set("y", +Ly/2); fdtd.set("y span", w); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addpoly(); fdtd.set("name", "sbend"); fdtd.set("vertices", verts); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -(sx/2 - 0.5e-6)); fdtd.set("y", -Ly/2); fdtd.set("y span", 1.4e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.set("wavelength start", 1.55e-6); fdtd.set("wavelength stop", 1.55e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", +(sx/2 - 0.5e-6)); fdtd.set("y", +Ly/2); fdtd.set("y span", 1.4e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.save(str(HERE / "lumerical_project.fsp"))
        fdtd.run()
        T_sb = float(np.abs(np.squeeze(fdtd.transmission("T_mon"))))
    dt = time.perf_counter() - t0
    out = {"solver": "Ansys Lumerical MODE + 3D-FDTD", "neff_TE0_400nm": round(neff_400, 5), "sbend_T_3D": round(T_sb, 4), "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[04 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
