#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates the 10 self-contained reproducibility benchmark folders inside:
  /home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks/

Each folder contains:
  - literature_reference.json  (exact geometry & published targets from PDF)
  - run_opensource.py          (femwell FEM and/or PyMeep MPI-12 2D/3D FDTD)
  - run_lumerical.py           (paired headless Ansys Lumerical MODE/FDTD + .lms/.fsp export)
"""

import json
import os
import py_compile
from pathlib import Path

BASE = Path("/home/segatto/Projetos/pesquisa/OpenPIC-Ecosystem-CPC/reproducibility_benchmarks")
BASE.mkdir(parents=True, exist_ok=True)


def write_pkg(folder: str, ref_dict: dict, os_code: str, lum_code: str):
    d = BASE / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "literature_reference.json").write_text(json.dumps(ref_dict, indent=2))
    os_path = d / "run_opensource.py"
    lum_path = d / "run_lumerical.py"
    os_path.write_text(os_code.lstrip("\n"))
    lum_path.write_text(lum_code.lstrip("\n"))
    py_compile.compile(str(os_path), doraise=True)
    py_compile.compile(str(lum_path), doraise=True)
    print(f"  [OK] {folder} (verified syntax)")


# ==============================================================================
# 01: Pfeiffer et al., Optica 3(1), 20 (2016) — Thick Si3N4 Damascene WG
# ==============================================================================
write_pkg(
    "01_Pfeiffer2016_SiN",
    {
        "id": "01",
        "citation": "Pfeiffer et al., Optica 3(1), 20 (2016)",
        "doi": "10.1364/optica.3.000020",
        "platform": "Thick Si3N4 Photonic Damascene",
        "geometry_um": {"width": 1.50, "height": 1.35, "ring_radius": 238.0, "wavelength": 1.598},
        "published_target": {"FSR_GHz": 100.0, "implied_ng": 2.0049, "source": "Fig. 4(b), p. 23"},
    },
    '''
#!/usr/bin/env python3
"""01_Pfeiffer2016_SiN — Open-Source 2D Vectorial FEM (femwell + scikit-fem)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
C0 = 299792458.0

def n_sin_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 3.0249 * l2 / (l2 - 0.1353406**2) + 40314.0 * l2 / (l2 - 1239.842**2)))

def n_sio2_sellmeier(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def solve_neff(wl_um, res_core_um=0.020):
    w, h = 1.50, 1.35
    polys = OrderedDict(core=box(-w/2, 0.0, w/2, h), clad=box(-4.0, -3.0, 4.0, 4.5))
    res = {"core": {"resolution": res_core_um, "distance": 0.4}, "clad": {"resolution": 0.18, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "sin.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = n_sio2_sellmeier(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_sin_sellmeier(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    # Mesh convergence at 1.598 um
    conv = {}
    for dx_nm in [30, 20, 12]:
        conv[f"{dx_nm}nm"] = round(solve_neff(1.598, dx_nm * 1e-3), 6)
    # Group index & FSR for R = 238 um
    wl0, dw = 1.598, 0.010
    n_m = solve_neff(wl0 - dw, 0.015)
    n_0 = solve_neff(wl0, 0.015)
    n_p = solve_neff(wl0 + dw, 0.015)
    ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
    fsr_ghz = (C0 / (2.0 * np.pi * 238.0e-6 * ng)) * 1e-9
    dt = time.perf_counter() - t0
    out = {
        "solver": "femwell", "neff_1598nm": round(n_0, 5), "ng_1598nm": round(ng, 5),
        "FSR_GHz": round(fsr_ghz, 3), "mesh_convergence": conv, "elapsed_s": round(dt, 2),
    }
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[01 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)


# ==============================================================================
# 02: Guan et al., Opt. Lett. 39(15), 4514 (2014) — SOI SWG TM-Pass Polarizer
# ==============================================================================
write_pkg(
    "02_Guan2014_SWG_Pol",
    {
        "id": "02",
        "citation": "Guan et al., Opt. Lett. 39(15), 4514 (2014)",
        "doi": "10.1364/ol.39.004514",
        "platform": "220 nm SOI with PMMA Upper Cladding",
        "geometry_um": {"h": 0.220, "w_ac": 0.500, "w_b": 0.150, "L_p": 0.440, "L_b": 0.230, "N": 20, "L_t": 2.0, "w_t": 0.260, "n_Si": 3.455, "n_SiO2": 1.445, "n_PMMA": 1.481},
        "published_target": {"n_TE_narrow_150nm": 1.447, "n_TE_wide_500nm": 2.354, "T_TE_1550nm_dB": -34.0, "T_TM_1550nm_dB": -0.2, "source": "p. 4515 & Fig. 3(a)"},
    },
    '''
#!/usr/bin/env python3
"""02_Guan2014_SWG_Pol — Open-Source 2D FEM (femwell) + Full 3D-FDTD (PyMeep MPI-12)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import meep as mp
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2, N_PMMA = 3.455, 1.445, 1.481

def solve_fem_te(w_um):
    h = 0.220
    polys = OrderedDict(
        core=box(-w_um/2, 0.0, w_um/2, h),
        box_sub=box(-2.0, -1.5, 2.0, 0.0),
        pmma=box(-2.0, 0.0, 2.0, 1.5),
    )
    res = {"core": {"resolution": 0.010, "distance": 0.25}, "box_sub": {"resolution": 0.12, "distance": 1.0}, "pmma": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "swg.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="box_sub")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="pmma")] = N_PMMA ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def run_3d_fdtd(pol="TE", res_px=40):
    """Full 3D-FDTD (dx=25 nm) of Guan et al. N=20 SWG polarizer."""
    h, w_ac, w_b, Lp, Lb, N = 0.220, 0.500, 0.150, 0.440, 0.230, 20
    L_swg = N * Lp  # 8.80 um
    sx, sy, sz = L_swg + 6.0, 3.0, 2.4
    si, sio2, pmma = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2), mp.Medium(index=N_PMMA)
    fcen, df, nfreq = 1.0 / 1.550, 0.042, 21  # 1500-1600 nm
    x_src, x_mon = -(sx/2 - 1.3), +(sx/2 - 1.3)
    eig_par = mp.ODD_Y if pol == "TE" else mp.EVEN_Y
    sym = [mp.Mirror(mp.Y, phase=-1 if pol == "TE" else +1)]

    # Background substrate + PMMA upper cladding
    bg = [
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, sz), center=mp.Vector3(0, 0, -sz/2), material=sio2),
        mp.Block(size=mp.Vector3(mp.inf, mp.inf, sz), center=mp.Vector3(0, 0, +sz/2), material=pmma),
    ]
    src = [mp.EigenModeSource(
        src=mp.GaussianSource(fcen, fwidth=0.10),
        center=mp.Vector3(x_src, 0, h/2), size=mp.Vector3(0, 1.4, 1.0),
        eig_band=1, eig_parity=eig_par, eig_match_freq=True,
    )]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=bg + [mp.Block(size=mp.Vector3(mp.inf, w_ac, h), center=mp.Vector3(0, 0, h/2), material=si)],
        sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_ref = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, h/2), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey if pol == "TE" else mp.Ez, mp.Vector3(x_mon, 0, h/2), 1e-4))
    f_ref = np.array(mp.get_fluxes(m_ref))
    freqs = np.array(mp.get_flux_freqs(m_ref))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Device: access waveguides + 20-period SWG (w_ac=500nm / w_b=150nm)
    geom = list(bg)
    x0 = -L_swg / 2.0
    geom.append(mp.Block(size=mp.Vector3(sx/2 + x0, w_ac, h), center=mp.Vector3((-sx/2 + x0)/2, 0, h/2), material=si))
    geom.append(mp.Block(size=mp.Vector3(sx/2 + x0, w_ac, h), center=mp.Vector3((+sx/2 - x0)/2, 0, h/2), material=si))
    for k in range(N):
        xc_b = x0 + k * Lp + Lb / 2.0
        xc_w = x0 + k * Lp + Lb + (Lp - Lb) / 2.0
        geom.append(mp.Block(size=mp.Vector3(Lb, w_b, h), center=mp.Vector3(xc_b, 0, h/2), material=si))
        geom.append(mp.Block(size=mp.Vector3(Lp - Lb, w_ac, h), center=mp.Vector3(xc_w, 0, h/2), material=si))

    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_dev = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, h/2), size=mp.Vector3(0, 1.4, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(35, mp.Ey if pol == "TE" else mp.Ez, mp.Vector3(x_mon, 0, h/2), 1e-4))
    f_dev = np.array(mp.get_fluxes(m_dev))
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    T = np.clip(f_dev / np.maximum(f_ref, 1e-18), 1e-7, 1.0)
    wl_nm = 1000.0 / freqs
    idx_1550 = int(np.argmin(np.abs(wl_nm - 1550.0)))
    return wl_nm.tolist(), T.tolist(), float(10.0 * np.log10(T[idx_1550])), t_dev, t_norm

def main():
    n_b, n_ac = (solve_fem_te(0.150), solve_fem_te(0.500)) if mp.am_master() else (0.0, 0.0)
    wl_te, T_te, T_te_dB, t_te, tn_te = run_3d_fdtd("TE", res_px=40)
    wl_tm, T_tm, T_tm_dB, t_tm, tn_tm = run_3d_fdtd("TM", res_px=40)
    if mp.am_master():
        out = {
            "solver": "femwell + PyMeep 3D MPI", "n_TE_narrow_150nm": round(n_b, 4), "n_TE_wide_500nm": round(n_ac, 4),
            "T_TE_1550nm_dB": round(T_te_dB, 2), "T_TM_1550nm_dB": round(T_tm_dB, 2),
            "wl_nm": [round(x, 2) for x in wl_te], "T_TE": [round(x, 6) for x in T_te], "T_TM": [round(x, 6) for x in T_tm],
            "t_dev_s": round(t_te + t_tm, 2), "t_norm_s": round(tn_te + tn_tm, 2),
        }
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[02 Open-Source]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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

            if pol == "TE":
                fdtd.save(str(HERE / "lumerical_project.fsp"))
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
''',
)


# ==============================================================================
# 03: Cong et al., Opt. Lett. 43(3), 403 (2018) — SOI MZM Rib (600/110) & Strip (430)
# ==============================================================================
write_pkg(
    "03_Cong2018_MZM_Rib",
    {
        "id": "03",
        "citation": "Cong et al., Opt. Lett. 43(3), 403 (2018)",
        "doi": "10.1364/ol.43.000403",
        "platform": "220 nm SOI (3 um BOX)",
        "geometry_um": {"rib_w": 0.600, "h": 0.220, "slab": 0.110, "strip_w": 0.430, "wavelength": 1.550},
        "published_target": {"description": "Single-mode TE0 rib (600/110 nm) and access channel (430 nm) at 1550 nm", "source": "p. 404"},
    },
    '''
#!/usr/bin/env python3
"""03_Cong2018_MZM_Rib — Open-Source 2D FEM (femwell) with Mesh Convergence."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def solve_rib(res_um=0.012):
    polys = OrderedDict(core=box(-0.30, 0.11, 0.30, 0.22), slab=box(-2.0, 0.0, 2.0, 0.11), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": res_um, "distance": 0.25}, "slab": {"resolution": res_um*1.3, "distance": 0.25}, "clad": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "rib.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="slab")] = N_SI ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def solve_strip(res_um=0.012):
    polys = OrderedDict(core=box(-0.215, 0.0, 0.215, 0.22), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": res_um, "distance": 0.25}, "clad": {"resolution": 0.12, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "str.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.14)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    conv = {f"{d}nm": round(solve_rib(d*1e-3), 5) for d in [20, 12, 8]}
    n_rib = conv["12nm"]
    n_strip = round(solve_strip(0.012), 5)
    dt = time.perf_counter() - t0
    out = {"solver": "femwell", "neff_rib_600_110": n_rib, "neff_strip_430": n_strip, "mesh_convergence": conv, "elapsed_s": round(dt, 2)}
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[03 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)


# ==============================================================================
# 04: Zhu & Sun, OSA Continuum 1(1), 92 (2018) — SOI ADC Phase Matching + 3D S-Bend
# ==============================================================================
write_pkg(
    "04_Zhu2018_ADC_WDM",
    {
        "id": "04",
        "citation": "Zhu and Sun, OSA Continuum 1(1), 92 (2018)",
        "doi": "10.1364/osac.1.000092",
        "platform": "220 nm SOI",
        "geometry_um": {"h": 0.220, "w1": 0.400, "gap": 0.200, "Ly": 1.60, "Lx": 6.00, "wavelength": 1.550},
        "published_target": {"sbend_T_at_Lx6um": 0.99, "source": "Fig. 2(b), p. 94"},
    },
    '''
#!/usr/bin/env python3
"""04_Zhu2018_ADC_WDM — Open-Source 2D FEM Phase-Matching + 3D-FDTD S-Bend (PyMeep MPI)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import meep as mp
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440

def solve_neff_modes(w_um):
    polys = OrderedDict(core=box(-w_um/2, 0.0, w_um/2, 0.22), clad=box(-2.0, -1.5, 2.0, 1.8))
    res = {"core": {"resolution": 0.015, "distance": 0.25}, "clad": {"resolution": 0.14, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "adc.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.16)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SI ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=4, order=1)
    te = [float(np.real(m.n_eff)) for m in modes if float(m.te_fraction) > 0.65]
    return te[:2]

def run_sbend_3d(res_px=40):
    w, h, Lx, Ly = 0.400, 0.220, 6.0, 1.6
    sx, sy, sz = Lx + 4.4, Ly + 3.4, 2.2
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen = 1.0 / 1.550
    x_src, x_mon = -(sx/2 - 1.1), +(sx/2 - 1.1)
    src_ref = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(x_src, -Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0), eig_band=1, eig_parity=mp.EVEN_Z, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, h), center=mp.Vector3(0, -Ly/2, 0), material=si)],
        default_material=sio2, sources=src_ref, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, -Ly/2, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Smooth cosine S-bend polygon extruded in Z
    xs = np.linspace(-Lx/2, Lx/2, 65)
    ys = -Ly/2 + (Ly/2) * (1.0 - np.cos(np.pi * (xs + Lx/2) / Lx))
    dydx = (Ly * np.pi / (2.0 * Lx)) * np.sin(np.pi * (xs + Lx/2) / Lx)
    ang = np.arctan(dydx)
    nx, ny = -np.sin(ang), np.cos(ang)
    top_pts = [mp.Vector3(x + (w/2)*nxi, y + (w/2)*nyi) for x, y, nxi, nyi in zip(xs, ys, nx, ny)]
    bot_pts = [mp.Vector3(x - (w/2)*nxi, y - (w/2)*nyi) for x, y, nxi, nyi in zip(xs[::-1], ys[::-1], nx[::-1], ny[::-1])]
    geom = [
        mp.Block(size=mp.Vector3(sx/2 - Lx/2 + 0.2, w, h), center=mp.Vector3((-sx/2 - Lx/2)/2, -Ly/2, 0), material=si),
        mp.Block(size=mp.Vector3(sx/2 - Lx/2 + 0.2, w, h), center=mp.Vector3((+sx/2 + Lx/2)/2, +Ly/2, 0), material=si),
        mp.Prism(vertices=top_pts + bot_pts, height=h, center=mp.Vector3(0, 0, 0), material=si),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src_ref, resolution=res_px, eps_averaging=True,
    )
    md = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, +Ly/2, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ey, mp.Vector3(x_mon, +Ly/2, 0), 1e-4))
    T = float(mp.get_fluxes(md)[0]) / f_ref
    sim.reset_meep()
    t_dev = time.perf_counter() - t1
    return T, t_dev, t_norm

def main():
    neff_400 = solve_neff_modes(0.400)[0] if mp.am_master() else 0.0
    T_sb, t_dev, t_norm = run_sbend_3d(res_px=40)
    if mp.am_master():
        out = {"solver": "femwell + PyMeep 3D MPI", "neff_TE0_400nm": round(neff_400, 5), "sbend_T_3D": round(T_sb, 4), "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[04 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)


# ==============================================================================
# 05: Gao et al., Chin. Opt. Lett. 20(1), 011902 (2022) — LNOI Microring FSR=1.69nm
# ==============================================================================
write_pkg(
    "05_Gao2022_LNOI",
    {
        "id": "05",
        "citation": "Gao et al., Chin. Opt. Lett. 20(1), 011902 (2022)",
        "doi": "10.3788/col202220.011902",
        "platform": "Thin-Film Lithium Niobate (LNOI, CMP Wedge)",
        "geometry_um": {"R": 100.0, "h": 0.720, "wedge_deg": 9.0, "ridge_top": 2.11, "ridge_bot": 9.68, "ridge_h": 0.700, "wavelength": 1.568},
        "published_target": {"FSR_nm": 1.69, "source": "Section 3, p. 3 & Fig. 3(c) (TE_12,736 - TE_12,737)"},
    },
    '''
#!/usr/bin/env python3
"""05_Gao2022_LNOI — Open-Source 2D FEM (femwell) of CMP-Etched Trapezoidal LNOI Ridge."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box, Polygon
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent

def n_ln_ord(wl_um):
    # Zelmon (1997) Sellmeier for congruent LiNbO3 (ordinary index n_o)
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 2.6734*l2/(l2 - 0.01764) + 1.2290*l2/(l2 - 0.05914) + 12.614*l2/(l2 - 474.60)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def solve_neff(wl_um):
    # Exact CMP coupling ridge from Gao et al. p. 3: top 2.11 um, bottom 9.68 um, height 0.700 um
    core = Polygon([(-4.84, 0.0), (4.84, 0.0), (1.055, 0.70), (-1.055, 0.70)])
    polys = OrderedDict(core=core, sub=box(-7.5, -2.5, 7.5, 0.0), air=box(-7.5, 0.0, 7.5, 2.5))
    res = {"core": {"resolution": 0.045, "distance": 0.5}, "sub": {"resolution": 0.25, "distance": 1.0}, "air": {"resolution": 0.25, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "lnoi.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.30)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="air")] = 1.0
    eps[basis0.get_dofs(elements="sub")] = n_sio2(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_ln_ord(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    for m in modes:
        if float(m.te_fraction) > 0.65:
            return float(np.real(m.n_eff))
    return float(np.real(modes[0].n_eff))

def main():
    t0 = time.perf_counter()
    wl0, dw = 1.568, 0.010
    n_m, n_0, n_p = solve_neff(wl0 - dw), solve_neff(wl0), solve_neff(wl0 + dw)
    ng = n_0 - wl0 * (n_p - n_m) / (2.0 * dw)
    fsr_nm = (wl0 ** 2 / (2.0 * np.pi * 100.0 * ng)) * 1000.0
    dt = time.perf_counter() - t0
    out = {"solver": "femwell", "neff_1568nm": round(n_0, 5), "ng_1568nm": round(ng, 5), "FSR_nm_R100um": round(fsr_nm, 3), "elapsed_s": round(dt, 2)}
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[05 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)


# ==============================================================================
# 06: Ma et al., Opt. Express 21(24), 29374 (2013) — 13-Point Spline 3D SOI Crossing
# ==============================================================================
write_pkg(
    "06_Ma2013_Crossing",
    {
        "id": "06",
        "citation": "Ma et al., Opt. Express 21(24), 29374 (2013)",
        "doi": "10.1364/oe.21.029374",
        "platform": "220 nm SOI (2 um BOX, 2.3 um SiO2 clad)",
        "geometry_um": {"h": 0.220, "L_taper": 4.5, "w_spline_1550": [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]},
        "published_target": {"IL_1550nm_dB": -0.028, "T_1550nm": 0.9936, "crosstalk_dB_max": -37.0, "source": "Table 1 & Fig. 2(a)"},
    },
    '''
#!/usr/bin/env python3
"""06_Ma2013_Crossing — Full 3D-FDTD (PyMeep MPI-12) of Exact Table-1 13-Point Spline Crossing."""
import json, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
import meep as mp

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440
W_TABLE1 = [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]

def taper_polygon_xy():
    """Build exact 4.5 um spline taper from x=-4.5 um (w1=0.50) to x=0.0 um."""
    L = 4.5
    x_k = np.linspace(-L, 0.0, 13)
    # Note: w13 is the center crossing width; spline over w1..w12 merged cleanly to center
    cs = CubicSpline(x_k[:12], W_TABLE1[:12], bc_type="natural")
    xs = np.linspace(-L, 0.0, 61)
    ws = np.clip(cs(xs), 0.50, 2.30)
    top = [(float(x), float(w/2)) for x, w in zip(xs, ws)]
    bot = [(float(x), float(-w/2)) for x, w in zip(xs[::-1], ws[::-1])]
    return top + bot

def main():
    h, w_wg = 0.220, 0.500
    sx, sy, sz = 12.6, 12.6, 2.2
    res_px = 40  # dx = 25 nm uniform 3D
    si, sio2 = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen, df, nfreq = 1.0/1.550, 0.042, 21
    x_src, x_mon = -5.2, +5.2
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.10), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.5, 1.0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]
    sym = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, h), center=mp.Vector3(0, 0, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.5, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Four symmetric spline tapers + access waveguides
    pts = taper_polygon_xy()
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w_wg, h), center=mp.Vector3(0, 0, 0), material=si),
        mp.Block(size=mp.Vector3(w_wg, mp.inf, h), center=mp.Vector3(0, 0, 0), material=si),
        mp.Prism([mp.Vector3(x, y) for x, y in pts], height=h, center=mp.Vector3(0, 0, 0), material=si),
        mp.Prism([mp.Vector3(-x, y) for x, y in pts], height=h, center=mp.Vector3(0, 0, 0), material=si),
        mp.Prism([mp.Vector3(y, x) for x, y in pts], height=h, center=mp.Vector3(0, 0, 0), material=si),
        mp.Prism([mp.Vector3(y, -x) for x, y in pts], height=h, center=mp.Vector3(0, 0, 0), material=si),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_thr = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.5, 1.0)))
    m_xt  = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(0, x_mon, 0), size=mp.Vector3(1.5, 0, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    T = np.clip(np.array(mp.get_fluxes(m_thr)) / f_ref, 1e-7, 1.0)
    XT = np.clip(np.abs(np.array(mp.get_fluxes(m_xt))) / f_ref, 1e-7, 1.0)
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    if mp.am_master():
        wl_nm = 1000.0 / freqs
        idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
        out = {
            "solver": "PyMeep 3D MPI-12", "T_1550nm": round(float(T[idx]), 4),
            "IL_1550nm_dB": round(float(10.0 * np.log10(T[idx])), 3),
            "XT_1550nm_dB": round(float(10.0 * np.log10(XT[idx])), 2),
            "wl_nm": [round(float(x), 2) for x in wl_nm], "T": [round(float(x), 5) for x in T],
            "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2),
        }
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[06 Open-Source]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
#!/usr/bin/env python3
"""06_Ma2013_Crossing — Paired Ansys Lumerical 3D-FDTD Verification."""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

HERE = Path(__file__).resolve().parent
N_SI, N_SIO2 = 3.4777, 1.4440
W_TABLE1 = [0.50, 0.60, 0.95, 1.32, 1.44, 1.46, 1.466, 1.52, 1.58, 1.62, 1.76, 2.15, 0.50]

def taper_verts_m():
    x_k = np.linspace(-4.5, 0.0, 13)
    cs = CubicSpline(x_k[:12], W_TABLE1[:12], bc_type="natural")
    xs = np.linspace(-4.5, 0.0, 61)
    ws = np.clip(cs(xs), 0.50, 2.30)
    return np.vstack([np.column_stack([xs, ws/2]), np.column_stack([xs[::-1], -ws[::-1]/2])]) * 1e-6

def main():
    t0 = time.perf_counter()
    with lumapi.FDTD(hide=True) as fdtd:
        h, w_wg = 0.22e-6, 0.50e-6
        sx, sy, sz = 11.4e-6, 11.4e-6, 2.0e-6
        fdtd.newproject(); fdtd.addfdtd(); fdtd.set("dimension", "3D")
        fdtd.set("x", 0); fdtd.set("x span", sx); fdtd.set("y", 0); fdtd.set("y span", sy); fdtd.set("z", 0); fdtd.set("z span", sz)
        fdtd.set("background index", N_SIO2); fdtd.set("mesh type", "uniform"); fdtd.set("dx", 25e-9); fdtd.set("dy", 25e-9); fdtd.set("dz", 25e-9)
        fdtd.set("y min bc", "Anti-Symmetric"); fdtd.set("z min bc", "Symmetric")
        fdtd.set("simulation time", 1000e-15); fdtd.set("auto shutoff min", 1e-5)

        fdtd.addrect(); fdtd.set("name", "wg_x"); fdtd.set("x", 0); fdtd.set("x span", sx+2e-6); fdtd.set("y", 0); fdtd.set("y span", w_wg); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        fdtd.addrect(); fdtd.set("name", "wg_y"); fdtd.set("x", 0); fdtd.set("x span", w_wg); fdtd.set("y", 0); fdtd.set("y span", sy+2e-6); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)
        v = taper_verts_m()
        for nm, vv in [("tW", v), ("tE", np.column_stack([-v[:,0], v[:,1]])), ("tS", np.column_stack([v[:,1], v[:,0]])), ("tN", np.column_stack([v[:,1], -v[:,0]]))]:
            fdtd.addpoly(); fdtd.set("name", nm); fdtd.set("vertices", vv); fdtd.set("z", 0); fdtd.set("z span", h); fdtd.set("index", N_SI)

        fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
        fdtd.set("x", -5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 1.5e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6); fdtd.set("mode selection", "fundamental TE mode")
        fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", +5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 1.5e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.addpower(); fdtd.set("name", "XT_mon"); fdtd.set("monitor type", "2D Y-normal")
        fdtd.set("x", 0); fdtd.set("x span", 1.5e-6); fdtd.set("y", +5.0e-6); fdtd.set("z", 0); fdtd.set("z span", 1.0e-6)
        fdtd.setglobalmonitor("frequency points", 21)
        fdtd.save(str(HERE / "lumerical_project.fsp"))
        fdtd.run()
        T = np.clip(np.abs(np.squeeze(fdtd.transmission("T_mon"))), 1e-7, 1.0)
        XT = np.clip(np.abs(np.squeeze(fdtd.transmission("XT_mon"))), 1e-7, 1.0)
        wl_nm = 299792458.0 / np.squeeze(fdtd.getdata("T_mon", "f")) * 1e9
    dt = time.perf_counter() - t0
    idx = int(np.argmin(np.abs(wl_nm - 1550.0)))
    out = {
        "solver": "Ansys Lumerical 3D-FDTD", "T_1550nm": round(float(T[idx]), 4),
        "IL_1550nm_dB": round(float(10.0 * np.log10(T[idx])), 3),
        "XT_1550nm_dB": round(float(10.0 * np.log10(XT[idx])), 2),
        "wl_nm": [round(float(x), 2) for x in wl_nm], "T": [round(float(x), 5) for x in T], "elapsed_s": round(dt, 2),
    }
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[06 Lumerical]", {k: v for k, v in out.items() if not isinstance(v, list)}, flush=True)

if __name__ == "__main__":
    main()
''',
)


# ==============================================================================
# 07: Qian et al., Opt. Express 14(13), 6020 (2006) — SOI Rib 90-deg TIR Trench Bend
# ==============================================================================
write_pkg(
    "07_Qian2006_TIR_Bend",
    {
        "id": "07",
        "citation": "Qian et al., Opt. Express 14(13), 6020 (2006)",
        "doi": "10.1364/oe.14.006020",
        "platform": "0.75 um SOI Rib (0.10 um etch, w=1.6 um) + Air/SU-8 TIR Trench",
        "geometry_um": {"w": 1.60, "h": 0.75, "etch": 0.10, "D_offset": -0.070, "n_SU8": 1.57, "wavelength": 1.550},
        "published_target": {"eta_2D_air": 0.988, "eta_2D_SU8": 0.995, "source": "Table 1, p. 6023"},
    },
    '''
#!/usr/bin/env python3
"""07_Qian2006_TIR_Bend — Open-Source 2D-FDTD (PyMeep MPI-12) Matching Table 1 (Air & SU-8)."""
import json, math, time
from pathlib import Path
import numpy as np
import meep as mp

HERE = Path(__file__).resolve().parent
# Effective slab/rib indices for 0.75 um Si rib with 0.10 um etch at 1.55 um
N_RIB, N_SLAB = 3.438, 3.412

def run_tir(n_trench=1.57, D_um=-0.070, res_px=50):
    w = 1.60
    sx, sy = 14.0, 14.0
    rib, slab, trench = mp.Medium(index=N_RIB), mp.Medium(index=N_SLAB), mp.Medium(index=n_trench)
    fcen = 1.0 / 1.550
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(-5.2, 0, 0), size=mp.Vector3(0, 4.5, 0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, 0, 0), material=rib)],
        default_material=slab, sources=src, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(+5.2, 0, 0), size=mp.Vector3(0, 4.5, 0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(+5.2, 0, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # Input along +x (y=0, x<=w/2), output along -y (x=0, y<=w/2), 45-deg TIR mirror trench offset by D
    # Mirror normal is (+1, +1)/sqrt(2); mirror face passes through (D/sqrt(2), D/sqrt(2)) relative to diagonal (x+y=w)
    shift = (w/2.0) * math.sqrt(2.0) + D_um
    t_thick = 2.0
    cx = (shift + t_thick/2.0) / math.sqrt(2.0)
    cy = cx
    geom = [
        mp.Block(size=mp.Vector3(sx/2 + w/2, w, mp.inf), center=mp.Vector3((-sx/2 + w/2)/2, 0, 0), material=rib),
        mp.Block(size=mp.Vector3(w, sy/2 + w/2, mp.inf), center=mp.Vector3(0, (-sy/2 + w/2)/2, 0), material=rib),
        mp.Block(size=mp.Vector3(8.0, t_thick, mp.inf), center=mp.Vector3(cx, cy, 0), e1=mp.Vector3(1, -1, 0), e2=mp.Vector3(1, 1, 0), material=trench),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=geom, default_material=slab, sources=src, resolution=res_px, eps_averaging=True,
    )
    md = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(0, -5.2, 0), size=mp.Vector3(4.5, 0, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(0, -5.2, 0), 1e-4))
    eta = -float(mp.get_fluxes(md)[0]) / f_ref
    sim.reset_meep()
    return eta, time.perf_counter() - t1, t_norm

def main():
    eta_air, t1, tn1 = run_tir(1.00, -0.070)
    eta_su8, t2, tn2 = run_tir(1.57, -0.070)
    if mp.am_master():
        out = {"solver": "PyMeep 2D MPI-12", "eta_2D_air": round(eta_air, 4), "eta_2D_SU8": round(eta_su8, 4), "t_dev_s": round(t1+t2, 2), "t_norm_s": round(tn1, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[07 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
            shift = (w/2.0) * math.sqrt(2.0) + D_um
            t_thick = 2.0e-6
            cx = (shift + t_thick/2.0) / math.sqrt(2.0)
            fdtd.addrect(); fdtd.set("name", "trench"); fdtd.set("x", cx); fdtd.set("y", cx); fdtd.set("x span", 8.0e-6); fdtd.set("y span", t_thick)
            fdtd.set("first axis", "z"); fdtd.set("rotation 1", -45); fdtd.set("index", n_tr); fdtd.set("override mesh order from material database", 1); fdtd.set("mesh order", 1)

            fdtd.addmode(); fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "Forward")
            fdtd.set("x", -5.0e-6); fdtd.set("y", 0); fdtd.set("y span", 4.5e-6)
            fdtd.set("wavelength start", 1.55e-6); fdtd.set("wavelength stop", 1.55e-6); fdtd.set("mode selection", "fundamental TE mode")
            fdtd.addpower(); fdtd.set("name", "T_mon"); fdtd.set("monitor type", "Linear X")
            fdtd.set("x", 0); fdtd.set("x span", 4.5e-6); fdtd.set("y", -5.0e-6)
            if label == "SU8":
                fdtd.save(str(HERE / "lumerical_project.fsp"))
            fdtd.run()
            res[label] = float(np.abs(np.squeeze(fdtd.transmission("T_mon"))))
    dt = time.perf_counter() - t0
    out = {"solver": "Ansys Lumerical 2D-FDTD", "eta_2D_air": round(res["air"], 4), "eta_2D_SU8": round(res["SU8"], 4), "elapsed_s": round(dt, 2)}
    (HERE / "results_lumerical.json").write_text(json.dumps(out, indent=2))
    print("[07 Lumerical]", out, flush=True)

if __name__ == "__main__":
    main()
''',
)


# ==============================================================================
# 08: Zhang et al., Opt. Lett. (2024), 10.1364/ol.518392 — Passive SOI Add-Drop MRR
# ==============================================================================
write_pkg(
    "08_Zhang2024_ADMRR",
    {
        "id": "08",
        "citation": "Zhang et al., Opt. Lett. (2024)",
        "doi": "10.1364/ol.518392",
        "platform": "220 nm SOI Passive Add-Drop Microring Resonator",
        "geometry_um": {"R": 5.0, "w": 0.450, "gap": 0.160, "n_core_2d": 2.840, "n_clad": 1.444},
        "published_target": {"description": "Passive SOI ADMRR through/drop transfer & spiking neuron FSR/FWHM", "source": "Fig. 1 & Eqs. (1)-(4)"},
    },
    '''
#!/usr/bin/env python3
"""08_Zhang2024_ADMRR — Open-Source 2D-FDTD (PyMeep MPI-12) Add-Drop MRR Transfer."""
import json, time
from pathlib import Path
import numpy as np
import meep as mp

HERE = Path(__file__).resolve().parent
N_CORE, N_CLAD = 2.840, 1.444

def main():
    R, w, gap = 5.0, 0.45, 0.16
    y_bus = R + w + gap
    sx, sy, res_px = 16.0, 16.0, 50  # dx = 20 nm
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    fcen, df, nfreq = 1.0/1.550, 0.042, 401
    x_src, x_mon = -6.2, +6.2
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.10), center=mp.Vector3(x_src, -y_bus, 0), size=mp.Vector3(0, 1.4, 0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]

    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, -y_bus, 0), material=core)],
        default_material=clad, sources=src, resolution=res_px, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, -y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, -y_bus, 0), 1e-4))
    f_ref = np.array(mp.get_fluxes(mr))
    freqs = np.array(mp.get_flux_freqs(mr))
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, -y_bus, 0), material=core),
        mp.Block(size=mp.Vector3(mp.inf, w, mp.inf), center=mp.Vector3(0, +y_bus, 0), material=core),
        mp.Cylinder(radius=R + w/2, center=mp.Vector3(0, 0, 0), height=mp.inf, material=core),
        mp.Cylinder(radius=R - w/2, center=mp.Vector3(0, 0, 0), height=mp.inf, material=clad),
    ]
    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, 0), boundary_layers=[mp.PML(1.0)],
        geometry=geom, default_material=clad, sources=src, resolution=res_px, eps_averaging=True,
    )
    m_thr = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_mon, -y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    m_drp = sim.add_flux(fcen, df, nfreq, mp.FluxRegion(center=mp.Vector3(x_src, +y_bus, 0), size=mp.Vector3(0, 1.4, 0)))
    sim.run(until=1350)  # 4500 fs
    T_thr = np.clip(np.array(mp.get_fluxes(m_thr)) / f_ref, 0.0, 1.0)
    T_drp = np.clip(-np.array(mp.get_fluxes(m_drp)) / f_ref, 0.0, 1.0)
    sim.reset_meep()
    t_dev = time.perf_counter() - t1

    if mp.am_master():
        wl_nm = 1000.0 / freqs
        ord_i = np.argsort(wl_nm)
        wl_nm, T_thr, T_drp = wl_nm[ord_i], T_thr[ord_i], T_drp[ord_i]
        # Peak detection
        peaks = [wl_nm[i] for i in range(1, len(T_drp)-1) if T_drp[i] > 0.2 and T_drp[i] > T_drp[i-1] and T_drp[i] > T_drp[i+1]]
        fsr = float(np.mean(np.diff(peaks))) if len(peaks) >= 2 else 0.0
        out = {"solver": "PyMeep 2D MPI-12", "FSR_nm": round(fsr, 3), "peaks_nm": [round(float(p), 3) for p in peaks], "t_dev_s": round(t_dev, 2), "t_norm_s": round(t_norm, 2)}
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        np.savez(HERE / "spectra_opensource.npz", wl_nm=wl_nm, T_thr=T_thr, T_drp=T_drp)
        print("[08 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)


# ==============================================================================
# 09: Yi et al., Opt. Lett. (2023), 10.1364/ol.486428 — Dual-Band 1.55 / 2.0 um SOI MMI
# ==============================================================================
write_pkg(
    "09_Yi2023_DualBand_MMI",
    {
        "id": "09",
        "citation": "Yi et al., Opt. Lett. (2023)",
        "doi": "10.1364/ol.486428",
        "platform": "220 nm SOI Dual-Band 1.55 / 2.0 um MMI Splitter",
        "geometry_um": {"h": 0.220, "W_MMI": 3.1, "L_MMI": 42.7, "W_g": 0.45, "W_t": 1.4, "L_taper": 15.0, "S": 1.7},
        "published_target": {"EL_1550nm_dB": 0.21, "EL_2000nm_dB": 0.32, "source": "Table 2 & Fig. 4"},
    },
    '''
#!/usr/bin/env python3
"""09_Yi2023_DualBand_MMI — Open-Source 2D FEM Beat-Length Curve + Full 3D-FDTD (PyMeep MPI-12)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import meep as mp
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent

def n_si(wl_um):
    # Salzberg & Villa Sellmeier (1.2-2.2 um)
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 10.6684293*l2/(l2 - 0.301516485**2) + 0.0030434748*l2/(l2 - 1.13475115**2) + 1.54133408*l2/(l2 - 1104.0**2)))

def n_sio2(wl_um):
    l2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663*l2/(l2 - 0.0684043**2) + 0.4079426*l2/(l2 - 0.1162414**2) + 0.8974794*l2/(l2 - 9.896161**2)))

def solve_Lpi(W_um, wl_um):
    polys = OrderedDict(core=box(-W_um/2, 0.0, W_um/2, 0.22), clad=box(-3.5, -1.5, 3.5, 1.8))
    res = {"core": {"resolution": 0.025, "distance": 0.3}, "clad": {"resolution": 0.18, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "mmi.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = n_sio2(wl_um) ** 2
    eps[basis0.get_dofs(elements="core")] = n_si(wl_um) ** 2
    modes = compute_modes(basis0, eps, wavelength=wl_um, num_modes=4, order=1)
    te = [float(np.real(m.n_eff)) for m in modes if float(m.te_fraction) > 0.65]
    return te[0], wl_um / (2.0 * (te[0] - te[1]))

def run_mmi_3d(wl_um, res_px=34):
    """Full 3D-FDTD (dx ~ 29.4 nm) of Yi et al. Table-2 MMI (W=3.1, L=42.7, Lt=15, Wt=1.4, S=1.7 um)."""
    h, W_mmi, L_mmi, W_g, W_t, L_t, S = 0.220, 3.1, 42.7, 0.45, 1.4, 15.0, 1.7
    L_tot = L_mmi + 2.0 * L_t  # 72.7 um
    sx, sy, sz = L_tot + 5.0, W_mmi + 3.0, 2.0
    si, sio2 = mp.Medium(index=n_si(wl_um)), mp.Medium(index=n_sio2(wl_um))
    fcen = 1.0 / wl_um
    x_src, x_mon = -(sx/2 - 1.2), +(sx/2 - 1.2)
    sym = [mp.Mirror(mp.Y, phase=-1), mp.Mirror(mp.Z, phase=+1)]
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.06), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.4, 1.0), eig_band=1, eig_parity=mp.EVEN_Z+mp.ODD_Y, eig_match_freq=True)]

    # Reference straight waveguide
    t0 = time.perf_counter()
    sim_ref = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_g, h), center=mp.Vector3(0, 0, 0), material=si)],
        default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    mr = sim_ref.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.4, 1.0)))
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, 0, 0), 1e-4))
    f_ref = float(mp.get_fluxes(mr)[0])
    sim_ref.reset_meep()
    t_norm = time.perf_counter() - t0

    # MMI core + input taper + 2 output tapers + access waveguides
    x_in0, x_in1 = -L_mmi/2 - L_t, -L_mmi/2
    x_out0, x_out1 = +L_mmi/2, +L_mmi/2 + L_t
    y_o = S / 2.0
    geom = [
        mp.Block(size=mp.Vector3(sx/2 + x_in0, W_g, h), center=mp.Vector3((-sx/2 + x_in0)/2, 0, 0), material=si),
        mp.Prism([mp.Vector3(x_in0, -W_g/2), mp.Vector3(x_in1, -W_t/2), mp.Vector3(x_in1, +W_t/2), mp.Vector3(x_in0, +W_g/2)], height=h, center=mp.Vector3(0,0,0), material=si),
        mp.Block(size=mp.Vector3(L_mmi, W_mmi, h), center=mp.Vector3(0, 0, 0), material=si),
    ]
    for sgn in (+1, -1):
        yc = sgn * y_o
        geom.append(mp.Prism([mp.Vector3(x_out0, yc-W_t/2), mp.Vector3(x_out1, yc-W_g/2), mp.Vector3(x_out1, yc+W_g/2), mp.Vector3(x_out0, yc+W_t/2)], height=h, center=mp.Vector3(0,0,0), material=si))
        geom.append(mp.Block(size=mp.Vector3(sx/2 - x_out1, W_g, h), center=mp.Vector3((x_out1 + sx/2)/2, yc, 0), material=si))

    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=mp.Vector3(sx, sy, sz), boundary_layers=[mp.PML(0.8)],
        geometry=geom, default_material=sio2, sources=src, resolution=res_px, symmetries=sym, eps_averaging=True,
    )
    m_up = sim.add_flux(fcen, 0.0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, +y_o, 0), size=mp.Vector3(0, 1.2, 1.0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, +y_o, 0), 1e-4))
    T_one = float(mp.get_fluxes(m_up)[0]) / f_ref
    sim.reset_meep()
    t_dev = time.perf_counter() - t1
    el_dB = -(3.0 + 10.0 * np.log10(max(T_one, 1e-6)))
    return float(T_one * 2.0), float(el_dB), t_dev, t_norm

def main():
    Lpi_155, Lpi_200 = (solve_Lpi(3.1, 1.55)[1], solve_Lpi(3.1, 2.00)[1]) if mp.am_master() else (0.0, 0.0)
    T155, el155, td1, tn1 = run_mmi_3d(1.55)
    T200, el200, td2, tn2 = run_mmi_3d(2.00)
    if mp.am_master():
        out = {
            "solver": "femwell + PyMeep 3D MPI-12", "Lpi_1550nm_um": round(Lpi_155, 3), "Lpi_2000nm_um": round(Lpi_200, 3),
            "T_tot_1550nm": round(T155, 4), "EL_1550nm_dB": round(el155, 3),
            "T_tot_2000nm": round(T200, 4), "EL_2000nm_dB": round(el200, 3),
            "t_dev_s": round(td1+td2, 2), "t_norm_s": round(tn1+tn2, 2),
        }
        (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
        print("[09 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
            if lbl == "1550":
                fdtd.save(str(HERE / "lumerical_project.fsp"))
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
''',
)


# ==============================================================================
# 10: Yang et al., Opt. Express 22(18), 22172 (2014) — 400 nm Si3N4 3-Mode MDM
# ==============================================================================
write_pkg(
    "10_Yang2014_SiN_MDM",
    {
        "id": "10",
        "citation": "Yang et al., Opt. Express 22(18), 22172 (2014)",
        "doi": "10.1364/oe.22.022172",
        "platform": "400 nm-Thick Si3N4 3-Mode MDM-WDM",
        "geometry_um": {"h": 0.400, "w_TE0": 1.00, "w_TE1": 2.25, "w_TE2": 3.50, "gaps_nm": [500, 450, 400], "wavelength": 1.550},
        "published_target": {"phase_matching_widths_um": [1.00, 2.25, 3.50], "designed_kappa": 0.8, "source": "Fig. 4(a) & Table 1"},
    },
    '''
#!/usr/bin/env python3
"""10_Yang2014_SiN_MDM — Open-Source 2D FEM Dispersion Curve (Fig. 4a: 400 nm Si3N4 TE0-TE2)."""
import json, os, tempfile, time
from collections import OrderedDict
from pathlib import Path
import numpy as np
from shapely.geometry import box
from femwell.maxwell.waveguide import compute_modes
from femwell.mesh import mesh_from_OrderedDict
from skfem import Basis, ElementTriP0, Mesh

HERE = Path(__file__).resolve().parent
N_SIN, N_SIO2 = 1.996, 1.444

def solve_modes(w_um):
    polys = OrderedDict(core=box(-w_um/2, 0.0, w_um/2, 0.40), clad=box(-3.5, -2.0, 3.5, 2.4))
    res = {"core": {"resolution": 0.025, "distance": 0.35}, "clad": {"resolution": 0.18, "distance": 1.0}}
    with tempfile.TemporaryDirectory() as td:
        msh = os.path.join(td, "mdm.msh")
        mesh_from_OrderedDict(polys, res, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    eps = basis0.zeros()
    eps[basis0.get_dofs(elements="clad")] = N_SIO2 ** 2
    eps[basis0.get_dofs(elements="core")] = N_SIN ** 2
    modes = compute_modes(basis0, eps, wavelength=1.550, num_modes=6, order=1)
    return [round(float(np.real(m.n_eff)), 5) for m in modes if float(m.te_fraction) > 0.60][:3]

def main():
    t0 = time.perf_counter()
    # Phase-matching check at exact Yang et al. bus widths: 1.00 (TE0), 2.25 (TE1), 3.50 (TE2)
    m_100 = solve_modes(1.00)
    m_225 = solve_modes(2.25)
    m_350 = solve_modes(3.50)
    dt = time.perf_counter() - t0
    out = {
        "solver": "femwell",
        "neff_TE0_at_1.00um": m_100[0],
        "neff_TE1_at_2.25um": m_225[1] if len(m_225) > 1 else None,
        "neff_TE2_at_3.50um": m_350[2] if len(m_350) > 2 else None,
        "elapsed_s": round(dt, 2),
    }
    (HERE / "results_opensource.json").write_text(json.dumps(out, indent=2))
    print("[10 Open-Source]", out, flush=True)

if __name__ == "__main__":
    main()
''',
    '''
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
''',
)

# Master runner script
runner = BASE / "run_all_benchmarks.sh"
runner.write_text('''#!/usr/bin/env bash
set -euo pipefail
NP="${1:-12}"
PY="${2:-/home/segatto/miniforge3/envs/photonic/bin/python}"
BASE_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== OpenPIC-Ecosystem Rigorous 10-Benchmark Suite (MPI ranks=${NP}) ==="
date

# FEM-only benchmarks (single process)
for d in 01_Pfeiffer2016_SiN 03_Cong2018_MZM_Rib 05_Gao2022_LNOI 10_Yang2014_SiN_MDM; do
    echo "--- Running ${d} (Open-Source FEM) ---"
    "${PY}" "${BASE_DIR}/${d}/run_opensource.py"
    if [ -d "/home/segatto/lumerical/v261/api/python" ]; then
        echo "--- Running ${d} (Ansys Lumerical MODE) ---"
        "${PY}" "${BASE_DIR}/${d}/run_lumerical.py"
    fi
done

# MPI-parallel 2D/3D FDTD benchmarks
for d in 07_Qian2006_TIR_Bend 08_Zhang2024_ADMRR 04_Zhu2018_ADC_WDM 02_Guan2014_SWG_Pol 06_Ma2013_Crossing 09_Yi2023_DualBand_MMI; do
    echo "--- Running ${d} (Open-Source MPI-${NP}) ---"
    mpirun -np "${NP}" "${PY}" "${BASE_DIR}/${d}/run_opensource.py"
    if [ -d "/home/segatto/lumerical/v261/api/python" ]; then
        echo "--- Running ${d} (Ansys Lumerical FDTD) ---"
        "${PY}" "${BASE_DIR}/${d}/run_lumerical.py"
    fi
done

echo "=== ALL 10 RIGOROUS BENCHMARKS COMPLETED ==="
date
''')
os.chmod(runner, 0o755)
print("Generated all 10 reproducibility benchmark folders + run_all_benchmarks.sh!")
