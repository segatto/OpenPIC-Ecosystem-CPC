#!/usr/bin/env python3
"""09_Yi2023_DualBand_MMI — Paired Ansys Lumerical MODE + 3D-FDTD Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent

def n_si(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 10.6684293*l2/(l2 - 0.301516485**2) + 0.0030434748*l2/(l2 - 1.13475115**2) + 1.54133408*l2/(l2 - 1104.0**2)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def main():
    t0 = time.perf_counter()
    res = {}
    with lumapi.FDTD(hide=True) as fdtd:
        for lbl, wl_um in [("1550", 1.55), ("2000", 2.00)]:
            h, W_mmi, L_mmi, W_g, W_t, L_t, S = 0.22e-6, 3.1e-6, 42.7e-6, 0.45e-6, 1.4e-6, 15.0e-6, 1.7e-6
            sx, sy, sz = L_mmi + 2*L_t + 3.6e-6, W_mmi + 2.4e-6, 1.8e-6
            ni, nc = n_si(wl_um), n_sio2(wl_um)
            fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
            fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
            fdtd.set("background index", nc); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 30e-9); fdtd.set("dy", 30e-9); fdtd.set("dz", 30e-9)
            fdtd.set("y min bc", "Anti-Symmetric"); fdtd.set("z min bc", "Symmetric")
            fdtd.set("simulation time", 2500e-15); fdtd.set("auto shutoff min", 1e-5)

            x_in0, x_in1 = -L_mmi/2 - L_t, -L_mmi/2
            x_out0, x_out1 = +L_mmi/2, +L_mmi/2 + L_t
            y_o = S / 2.0
            fdtd.addrect(); fdtd.set("name", "in_wg"); fdtd.set("x min", -sx/2-1e-6); fdtd.set("x max", x_in0); fdtd.set("y", 0); fdtd.set("y span", W_g); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", ni)
            fdtd.addpoly(); fdtd.set("name", "in_taper"); fdtd.set("vertices", np.array([[x_in0,-W_g/2],[x_in1,-W_t/2],[x_in1,W_t/2],[x_in0,W_g/2]])); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", ni)
            fdtd.addrect(); fdtd.set("name", "mmi"); fdtd.set("x", 0); fdtd.set("x span", L_mmi); fdtd.set("y", 0); fdtd.set("y span", W_mmi); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", ni)
            for sgn, tag in [(+1, "up"), (-1, "dn")]:
                yc = sgn * y_o
                fdtd.addpoly(); fdtd.set("name", f"t_{tag}"); fdtd.set("vertices", np.array([[x_out0,yc-W_t/2],[x_out1,yc-W_g/2],[x_out1,yc+W_g/2],[x_out0,yc+W_t/2]])); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", ni)
                fdtd.addrect(); fdtd.set("name", f"o_{tag}"); fdtd.set("x min", x_out1); fdtd.set("x max", sx/2+1e-6); fdtd.set("y", yc); fdtd.set("y span", W_g); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", ni)

            fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
            fdtd.set("x", -(sx/2 - 0.6e-6)); fdtd.set("y", 0); fdtd.set("y span", 1.4e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
            fdtd.set("wavelength start", wl_um*1e-6); fdtd.set("wavelength stop", wl_um*1e-6); fdtd.set("mode selection", "fundamental TE mode")
            fdtd.addpower(); fdtd.set("name", "T_up"); fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", +(sx/2 - 0.6e-6)); fdtd.set("y", +y_o); fdtd.set("y span", 1.2e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
            fdtd.save(str(HERE / f"lumerical_project_{lbl}.fsp"))
            fdtd.run()
            T_one = float(np.abs(np.squeeze(fdtd.transmission("T_up"))))
            res[lbl] = (T_one * 2.0, -(3.0 + 10.0 * np.log10(max(T_one, 1e-6))))
    dt = time.perf_counter() - t0
    out = {
        "solver": "Ansys Lumerical 3D-FDTD",
        "T_tot_1550nm": round(res["1550"][0], 4), "EL_1550nm_dB": round(res["1550"][1], 3),
        "T_tot_2000nm": round(res["2000"][0], 4), "EL_2000nm_dB": round(res["2000"][1], 3),
        "elapsed_s": round(dt, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[09 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
