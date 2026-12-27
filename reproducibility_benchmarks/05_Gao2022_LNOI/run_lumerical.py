#!/usr/bin/env python3
"""05_Gao2022_LNOI — Paired Ansys Lumerical MODE Verification of Trapezoidal LNOI Ridge."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent

def n_ln_ord(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 2.6734*l2/(l2 - 0.01764) + 1.2290*l2/(l2 - 0.05914) + 12.614*l2/(l2 - 474.60)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def main():
    t0 = time.perf_counter()
    with lumapi.MODE(hide=True) as mode:
        def run_pt(wl_um, save=False):
            mode.newproject(); mode.addfde(); mode.set("solver type", "2D X normal")
            mode.set("x", 0); mode.set("y", 0); mode.set("y span", 15.0e-6); mode.set("z", 0.0); mode.set("z span", 5.0e-6)
            mode.set("background index", 1.0)
            mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", 45e-9)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", 35e-9)
            mode.set("wavelength", wl_um * 1e-6); mode.set("number of trial modes", 6)
            mode.addrect(); mode.set("name", "BOX"); mode.set("x", 0); mode.set("x span", 1e-6)
            mode.set("y", 0); mode.set("y span", 16e-6); mode.set("z min", -3e-6); mode.set("z max", 0.0); mode.set("index", n_sio2(wl_um))
            # Trapezoidal CMP ridge via polygon in YZ (extruded in X -> rotate 90 deg)
            verts = np.array([[-4.84e-6, 0.0], [4.84e-6, 0.0], [1.055e-6, 0.70e-6], [-1.055e-6, 0.70e-6]])
            mode.addpoly(); mode.set("name", "LNOI_ridge"); mode.set("vertices", verts)
            mode.set("z", 0.0); mode.set("z span", 1.0e-6)
            mode.set("first axis", "y"); mode.set("rotation 1", 90)
            mode.set("second axis", "x"); mode.set("rotation 2", 90)
            mode.set("index", n_ln_ord(wl_um))
            if save:
                mode.save(str(HERE / "lumerical_project.lms"))
            mode.findmodes()
            for k in range(1, 7):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.65:
                    return float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
            return float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))
        wl0, dw = 1.568, 0.010
        n_m, n_0, n_p = run_pt(wl0 - dw), run_pt(wl0, save=True), run_pt(wl0 + dw)
        ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
        fsr_nm = (wl0 ** 2 / (2.0 * np.pi * 100.0 * ng)) * 1000.0
    dt = time.perf_counter() - t0
    out = {"solver": "Ansys Lumerical MODE", "neff_1568nm": round(n_0, 5), "ng_1568nm": round(ng, 5), "FSR_nm_R100um": round(fsr_nm, 3), "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[05 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
