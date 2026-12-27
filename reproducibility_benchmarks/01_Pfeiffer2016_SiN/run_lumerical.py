#!/usr/bin/env python3
"""01_Pfeiffer2016_SiN — Paired Headless Ansys Lumerical MODE Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
C0 = 299792458.0

def n_sin(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 3.0249 * l2 / (l2 - 0.1353406**2) + 40314.0 * l2 / (l2 - 1239.842**2)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def main():
    t0 = time.perf_counter()
    with lumapi.MODE(hide=True) as mode:
        def run_pt(wl_um, dx_um=0.015, save_lms=False):
            mode.newproject()
            mode.addfde()
            mode.set("solver type", "2D X normal")
            mode.set("x", 0.0); mode.set("y", 0.0); mode.set("y span", 8.0e-6)
            mode.set("z", 0.675e-6); mode.set("z span", 7.5e-6)
            mode.set("background index", n_sio2(wl_um))
            mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", dx_um * 1e-6)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", dx_um * 1e-6)
            mode.set("wavelength", wl_um * 1e-6)
            mode.set("number of trial modes", 6)
            mode.addrect()
            mode.set("name", "SiN_core")
            mode.set("x", 0.0); mode.set("x span", 1.0e-6)
            mode.set("y", 0.0); mode.set("y span", 1.50e-6)
            mode.set("z min", 0.0); mode.set("z max", 1.35e-6)
            mode.set("index", n_sin(wl_um))
            if save_lms:
                mode.save(str(HERE / "lumerical_project.lms"))
            mode.findmodes()
            for k in range(1, 7):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.65:
                    return float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
            return float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))

        conv = {f"{d}nm": round(run_pt(1.598, d * 1e-3), 6) for d in [30, 20, 12]}
        wl0, dw = 1.598, 0.010
        n_m = run_pt(wl0 - dw, 0.015)
        n_0 = run_pt(wl0, 0.015, save_lms=True)
        n_p = run_pt(wl0 + dw, 0.015)
        ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
        fsr_ghz = (C0 / (2.0 * np.pi * 238.0e-6 * ng)) * 1e-9
    dt = time.perf_counter() - t0
    out = {
        "solver": "Ansys Lumerical MODE", "neff_1598nm": round(n_0, 5), "ng_1598nm": round(ng, 5),
        "FSR_GHz": round(fsr_ghz, 3), "mesh_convergence": conv, "elapsed_s": round(dt, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[01 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
