#!/usr/bin/env python3
"""02_Guan2014_SWG_Pol — Paired Ansys Lumerical MODE + 3D-FDTD Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2, N_PMMA = 3.455, 1.445, 1.481

def main():
    # 1. Modal FEM check (n_TE narrow 150 nm & wide 500 nm)
    with lumapi.MODE(hide=True) as mode:
        def solve_m(w_um):
            mode.newproject()
            mode.addfde()
            mode.set("solver type", "2D X normal")
            mode.set("x", 0.0); mode.set("y", 0.0); mode.set("y span", 4.0e-6)
            mode.set("z", 0.0); mode.set("z span", 3.0e-6)
            mode.set("background index", N_PMMA)
            mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", 10e-9)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", 10e-9)
            mode.set("wavelength", 1.55e-6); mode.set("number of trial modes", 6)
            mode.addrect(); mode.set("name", "BOX"); mode.set("x", 0); mode.set("x span", 1e-6)
            mode.set("y", 0); mode.set("y span", 5e-6); mode.set("z min", -2e-6); mode.set("z max", 0.0); mode.set("index", N_SIO2)
            mode.addrect(); mode.set("name", "Si"); mode.set("x", 0); mode.set("x span", 1e-6)
            mode.set("y", 0); mode.set("y span", w_um*1e-6); mode.set("z min", 0.0); mode.set("z max", 0.22e-6); mode.set("index", N_SI)
            mode.findmodes()
            for k in range(1, 7):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.65:
                    return float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
            return float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))
        n_b, n_ac = solve_m(0.150), solve_m(0.500)

    # 2. Full 3D-FDTD for TE and TM
    res_fdtd = {}
    t_tot = 0.0
    with lumapi.FDTD(hide=True) as fdtd:
        for pol in ("TE", "TM"):
            fdtd.newproject()
            h, w_ac, w_b, Lp, Lb, N = 0.22e-6, 0.50e-6, 0.15e-6, 0.44e-6, 0.23e-6, 20
            L_swg = N * Lp
            sx, sy, sz = L_swg + 4.4e-6, 2.4e-6, 2.0e-6
            fdtd.addfdtd()
            fdtd.set("dimension", "3D")
            fdtd.set("x", 0.0); fdtd.set("x span", sx)
            fdtd.set("y", 0.0); fdtd.set("y span", sy)
            fdtd.set("z", h/2); fdtd.set("z span", sz)
            fdtd.set("background index", N_PMMA)
            fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
            fdtd.set("y min bc", "Anti-Symmetric" if pol == "TE" else "Symmetric")
            fdtd.set("simulation time", 1500e-15); fdtd.set("auto shutoff min", 1e-5)

            fdtd.addrect(); fdtd.set("name", "BOX"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6)
            fdtd.set("y", 0); fdtd.set("y span", sy+2e-6); fdtd.set("z min", -2e-6); fdtd.set("z max", 0.0); fdtd.set("index", N_SIO2)
            x0 = -L_swg / 2.0
            fdtd.addrect(); fdtd.set("name", "in_wg"); fdtd.set("x min", -sx/2-1e-6); fdtd.set("x max", x0)
            fdtd.set("y", 0); fdtd.set("y span", w_ac); fdtd.set("z min", 0); fdtd.set("z max", h); fdtd.set("index", N_SI)
            fdtd.addrect(); fdtd.set("name", "out_wg"); fdtd.set("x min", -x0); fdtd.set("x max", sx/2+1e-6)
            fdtd.set("y", 0); fdtd.set("y span", w_ac); fdtd.set("z min", 0); fdtd.set("z max", h); fdtd.set("index", N_SI)
            for k in range(N):
                fdtd.addrect(); fdtd.set("name", f"b_{k}"); fdtd.set("x min", x0 + k*Lp); fdtd.set("x max", x0 + k*Lp + Lb)
                fdtd.set("y", 0); fdtd.set("y span", w_b); fdtd.set("z min", 0); fdtd.set("z max", h); fdtd.set("index", N_SI)
                fdtd.addrect(); fdtd.set("name", f"w_{k}"); fdtd.set("x min", x0 + k*Lp + Lb); fdtd.set("x max", x0 + (k+1)*Lp)
                fdtd.set("y", 0); fdtd.set("y span", w_ac); fdtd.set("z min", 0); fdtd.set("z max", h); fdtd.set("index", N_SI)

            fdtd.addmode()
            fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
            fdtd.set("x", -(sx/2 - 0.6e-6)); fdtd.set("y", 0); fdtd.set("y span", 1.4e-6); fdtd.set("z", h/2); fdtd.set("z span", 1.0e-6)
            fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
            fdtd.set("mode selection", "fundamental TE mode" if pol == "TE" else "fundamental TM mode")

            fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", +(sx/2 - 0.6e-6)); fdtd.set("y", 0); fdtd.set("y span", 1.4e-6); fdtd.set("z", h/2); fdtd.set("z span", 1.0e-6)
            fdtd.setglobalmonitor("frequency points", 21)

            fdtd.save(str(HERE / f"lumerical_project_{pol}.fsp"))
            t0 = time.perf_counter()
            fdtd.run()
            t_tot += time.perf_counter() - t0
            T = np.clip(np.abs(np.squeeze(fdtd.transmission("T_mon"))), 1e-7, 1.0)
            f = np.squeeze(fdtd.getdata("T_mon", "f"))
            wl_nm = 299792458.0 / f * 1e9
            idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
            res_fdtd[pol] = (wl_nm.tolist(), T.tolist(), float(10.0 * np.log10(T[idx])))

    out = {
        "solver": "Ansys Lumerical MODE + 3D-FDTD", "n_TE_narrow_150nm": round(n_b, 4), "n_TE_wide_500nm": round(n_ac, 4),
        "T_TE_1550nm_dB": round(res_fdtd["TE"][2], 2), "T_TM_1550nm_dB": round(res_fdtd["TM"][2], 2),
        "wl_nm": [round(x, 2) for x in res_fdtd["TE"][0]], "T_TE": [round(x, 6) for x in res_fdtd["TE"][1]], "T_TM": [round(x, 6) for x in res_fdtd["TM"][1]],
        "elapsed_s": round(t_tot, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[02 Lumerical]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
