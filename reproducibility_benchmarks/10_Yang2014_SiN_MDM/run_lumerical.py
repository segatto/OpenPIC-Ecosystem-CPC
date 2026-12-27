#!/usr/bin/env python3
"""10_Yang2014_SiN_MDM — Paired Ansys Lumerical MODE Verification (400 nm Si3N4 TE0-TE2)."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SIN, N_SIO2 = 1.996, 1.444

def main():
    t0 = time.perf_counter()
    with lumapi.MODE(hide=True) as mode:
        def run_w(w_um, save=False):
            mode.newproject(); mode.addfde(); mode.set("solver type", "2D X normal")
            mode.set("x", 0); mode.set("y", 0); mode.set("y span", 7.0e-6); mode.set("z", 0.2e-6); mode.set("z span", 4.4e-6)
            mode.set("background index", N_SIO2); mode.set("define y mesh by", "maximum mesh step"); mode.set("dy", 25e-9)
            mode.set("define z mesh by", "maximum mesh step"); mode.set("dz", 20e-9)
            mode.set("wavelength", 1.55e-6); mode.set("number of trial modes", 8)
            mode.addrect(); mode.set("name", "SiN"); mode.set("x", 0); mode.set("x span", 1e-6)
            mode.set("y", 0); mode.set("y span", w_um*1e-6); mode.set("z min", 0); mode.set("z max", 0.40e-6); mode.set("index", N_SIN)
            if save:
                mode.save(str(HERE / "lumerical_project.lms"))
            mode.findmodes()
            te = []
            for k in range(1, 9):
                if float(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "TE polarization fraction"))) > 0.60:
                    te.append(round(float(np.real(np.squeeze(mode.getdata(f"FDE::data::mode{k}", "neff")))), 5))
            return te[:3]
        m_100 = run_w(1.00)
        m_225 = run_w(2.25, save=True)
        m_350 = run_w(3.50)
    dt = time.perf_counter() - t0
    out = {
        "solver": "Ansys Lumerical MODE",
        "neff_TE0_at_1.00um": m_100[0],
        "neff_TE1_at_2.25um": m_225[1] if len(m_225) > 1 else None,
        "neff_TE2_at_3.50um": m_350[2] if len(m_350) > 2 else None,
        "elapsed_s": round(dt, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[10 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
