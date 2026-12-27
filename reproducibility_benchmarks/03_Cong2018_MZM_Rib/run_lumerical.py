#!/usr/bin/env python3
"""03_Cong2018_MZM_Rib — Paired Ansys Lumerical MODE Verification."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def main():
    t0 = time.perf_counter()
    with lumapi.MODE(hide=True) as mode:
        def run_case(rib=True, dx_nm=12, save=False):
            mode.newproject()
            mode.addfde()
            mode.set("solver type", "2D X normal")
            mode.set("x", 0.0); mode.set("y", 0.0); mode.set("y span", 4.0e-6)
            mode.set("z", 0.11e-6); mode.set("z span", 3.3e-6)
            mode.set("background index", N_SIO2)
            mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", dx_nm*1e-9)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", dx_nm*1e-9)
            mode.set("wavelength", 1.55e-6); mode.set("number of trial modes", 6)
            if rib:
                mode.addrect(); mode.set("name", "slab"); mode.set("x", 0); mode.set("x span", 1e-6)
                mode.set("y", 0); mode.set("y span", 5e-6); mode.set("z min", 0.0); mode.set("z max", 0.11e-6); mode.set("index", N_SI)
                mode.addrect(); mode.set("name", "core"); mode.set("x", 0); mode.set("x span", 1e-6)
                mode.set("y", 0); mode.set("y span", 0.60e-6); mode.set("z min", 0.0); mode.set("z max", 0.22e-6); mode.set("index", N_SI)
            else:
                mode.addrect(); mode.set("name", "core"); mode.set("x", 0); mode.set("x span", 1e-6)
                mode.set("y", 0); mode.set("y span", 0.43e-6); mode.set("z min", 0.0); mode.set("z max", 0.22e-6); mode.set("index", N_SI)
            if save:
                mode.save(str(HERE / "lumerical_project.lms"))
            mode.findmodes()
            for k in range(1, 7):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.65:
                    return float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff"))))
            return float(np.real(np.squeeze(mode.getdata("FDE::data::mode1", "neff"))))
        conv = {f"{d}nm": round(run_case(True, d, save=(d==12)), 5) for d in [20, 12, 8]}
        n_strip = round(run_case(False, 12), 5)
    dt = time.perf_counter() - t0
    out = {"solver": "Ansys Lumerical MODE", "neff_rib_600_110": conv["12nm"], "neff_strip_430": n_strip, "mesh_convergence": conv, "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[03 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
