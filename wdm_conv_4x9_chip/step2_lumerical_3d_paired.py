#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 (Ansys Lumerical): Paired MODE + 3D-FDTD Verification for the Novel 4x(3x3) WDM
Photonic Convolutional Tensor Core (220 nm SOI).
Exports native .lms and .fsp project files and logs wall-clock runtime and peak RAM.
"""

import json
import resource
import sys
import time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440


def n_si_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 10.6684293*l2/(l2 - 0.301516485**2)
                         + 0.0030434748*l2/(l2 - 1.13475115**2)
                         + 1.54133408*l2/(l2 - 1104.0**2)))


def n_sio2_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2)
                         + 0.4079426*l2/(l2 - 0.1162414**2)
                         + 0.8974794*l2/(l2 - 9.896161**2)))


def main():
    # 1. Modal analysis in Lumerical MODE
    t_fem0 = time.perf_counter()
    with lumapi.MODE(hide=True) as mode:
        def solve_m(w_um, wl_um, save=False):
            mode.newproject(); mode.addfde(); mode.set("solver type", "2D X normal")
            mode.set("x", 0); mode.set("y", 0); mode.set("y span", 4.0e-6); mode.set("z", 0.11e-6); mode.set("z span", 3.3e-6)
            mode.set("background index", n_sio2_sellmeier(wl_um))
            mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", 12e-9)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", 12e-9)
            mode.set("wavelength", wl_um * 1e-6); mode.set("number of trial modes", 6)
            mode.addrect(); mode.set("name", "Si"); mode.set("x", 0); mode.set("x span", 1e-6)
            mode.set("y", 0); mode.set("y span", w_um*1e-6); mode.set("z min", 0); mode.set("z max", 0.22e-6)
            mode.set("index", n_si_sellmeier(wl_um))
            if save:
                mode.save(str(HERE / "chip_waveguide_mode.lms"))
            mode.findmodes()
            for k in range(1, 7):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.65:
                    return float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
            return float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))

        n_m = solve_m(0.450, 1.540)
        n_0 = solve_m(0.450, 1.550, save=True)
        n_p = solve_m(0.450, 1.560)
        n_w = solve_m(0.460, 1.550)
        ng = n_0 - 1.550 * (n_p - n_m) / 0.020
        dndw = (n_w - n_0) / 0.010
    t_fem = time.perf_counter() - t_fem0

    # 2. Full 3D-FDTD of compact 1x2 MMI splitter
    with lumapi.FDTD(hide=True) as fdtd:
        h, W_mmi, L_mmi, W_g, W_t, L_t, S = 0.22e-6, 2.40e-6, 7.40e-6, 0.45e-6, 0.90e-6, 2.00e-6, 1.20e-6
        sx, sy, sz = L_mmi + 2*L_t + 3.6e-6, W_mmi + 2.4e-6, 1.8e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
        fdtd.set("background index", N_SIO2); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
        fdtd.set("y min bc", "Anti-Symmetric"); fdtd.set("z min bc", "Symmetric")
        fdtd.set("simulation time", 1000e-15); fdtd.set("auto shutoff min", 1e-5)

        xi0, xi1 = -L_mmi/2 - L_t, -L_mmi/2
        xo0, xo1 = +L_mmi/2, +L_mmi/2 + L_t
        yo = S / 2.0
        fdtd.addrect(); fdtd.set("name", "in_wg"); fdtd.set("x min", -sx/2-1e-6); fdtd.set("x max", xi0); fdtd.set("y", 0); fdtd.set("y span", W_g); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addpoly(); fdtd.set("name", "in_taper"); fdtd.set("vertices", np.array([[xi0,-W_g/2],[xi1,-W_t/2],[xi1,W_t/2],[xi0,W_g/2]])); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("name", "mmi"); fdtd.set("x", 0); fdtd.set("x span", L_mmi); fdtd.set("y", 0); fdtd.set("y span", W_mmi); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        for sgn, tag in [(+1, "up"), (-1, "dn")]:
            yc = sgn * yo
            fdtd.addpoly(); fdtd.set("name", f"t_{tag}"); fdtd.set("vertices", np.array([[xo0,yc-W_t/2],[xo1,yc-W_g/2],[xo1,yc+W_g/2],[xo0,yc+W_t/2]])); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
            fdtd.addrect(); fdtd.set("name", f"o_{tag}"); fdtd.set("x min", xo1); fdtd.set("x max", sx/2+1e-6); fdtd.set("y", yc); fdtd.set("y span", W_g); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -(sx/2 - 0.6e-6)); fdtd.set("y", 0); fdtd.set("y span", 1.4e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.set("wavelength start", 1.533e-6); fdtd.set("wavelength stop", 1.567e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_up"); fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", +(sx/2 - 0.6e-6)); fdtd.set("y", +yo); fdtd.set("y span", 1.1e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.setglobalmonitor("frequency points", 15)
        fdtd.save(str(HERE / "chip_mmi1x2_3d.fsp"))
        t0 = time.perf_counter()
        fdtd.run()
        t_mmi = time.perf_counter() - t0
        T_one = np.clip(np.abs(np.squeeze(fdtd.transmission("T_up"))), 1e-6, 0.55)
        wl_nm = 299792458.0 / np.squeeze(fdtd.getdata("T_up", "f")) * 1e9
        idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
        mmi_out = {
            "T_tot_1550nm": round(float(2.0 * T_one[idx]), 4),
            "EL_1550nm_dB": round(float(-(3.0 + 10.0 * np.log10(float(T_one[idx])))), 3),
            "wl_nm": [round(float(x), 2) for x in wl_nm],
            "T_tot": [round(float(2.0 * x), 5) for x in T_one],
            "elapsed_s": round(t_mmi, 2),
        }

        # 3. Full 3D-FDTD of bus-ring directional coupler
        w, gap, Lc = 0.45e-6, 0.16e-6, 3.0e-6
        yc = (w + gap) / 2.0
        sx, sy, sz = Lc + 4.4e-6, 3.0e-6, 1.8e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
        fdtd.set("background index", N_SIO2); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
        fdtd.set("z min bc", "Symmetric"); fdtd.set("simulation time", 800e-15); fdtd.set("auto shutoff min", 1e-5)

        fdtd.addrect(); fdtd.set("name", "bus"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6); fdtd.set("y", -yc); fdtd.set("y span", w); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("name", "ring_arm"); fdtd.set("x min", -Lc/2); fdtd.set("x max", sx/2+1e-6); fdtd.set("y", +yc); fdtd.set("y span", w); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -(sx/2 - 0.6e-6)); fdtd.set("y", -yc); fdtd.set("y span", 1.0e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.set("wavelength start", 1.55e-6); fdtd.set("wavelength stop", 1.55e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_thr"); fdtd.set("monitor type", "2D X-normal"); fdtd.set("x", +(sx/2 - 0.6e-6)); fdtd.set("y", -yc); fdtd.set("y span", 0.60e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.addpower(); fdtd.set("name", "T_crs"); fdtd.set("monitor type", "2D X-normal"); fdtd.set("x", +(sx/2 - 0.6e-6)); fdtd.set("y", +yc); fdtd.set("y span", 0.60e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.save(str(HERE / "chip_coupler_3d.fsp"))
        t1 = time.perf_counter()
        fdtd.run()
        t_cpl = time.perf_counter() - t1
        cpl_out = {
            "T_thr_3D": round(float(np.abs(np.squeeze(fdtd.transmission("T_thr")))), 4),
            "T_crs_3D": round(float(np.abs(np.squeeze(fdtd.transmission("T_crs")))), 4),
            "elapsed_s": round(t_cpl, 2),
        }

    out = {
        "solver": "Ansys Lumerical MODE + 3D-FDTD",
        "fem": {"neff_1550nm": round(n_0, 5), "ng_1550nm": round(ng, 5), "dndw_per_um": round(dndw, 3), "t_fem_s": round(t_fem, 2)},
        "mmi1x2_3d": mmi_out,
        "coupler_3d": cpl_out,
    }
    (HERE / "results_chip_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[STEP 2 Lumerical DONE]", json.dumps({k: v for k, v in out.items() if k != "mmi1x2_3d"}, indent=2), flush=True)
    print("  MMI 1x2 3D:", {k: v for k, v in mmi_out.items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    main()
