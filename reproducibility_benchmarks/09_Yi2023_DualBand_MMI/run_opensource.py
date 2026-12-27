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
        mp.Prism([mp.Vector3(x_in0, -W_g/2, -h/2), mp.Vector3(x_in1, -W_t/2, -h/2), mp.Vector3(x_in1, +W_t/2, -h/2), mp.Vector3(x_in0, +W_g/2, -h/2)], height=h, axis=mp.Vector3(0, 0, 1), material=si),
        mp.Block(size=mp.Vector3(L_mmi, W_mmi, h), center=mp.Vector3(0, 0, 0), material=si),
    ]
    for sgn in (+1, -1):
        yc = sgn * y_o
        geom.append(mp.Prism([mp.Vector3(x_out0, yc-W_t/2, -h/2), mp.Vector3(x_out1, yc-W_g/2, -h/2), mp.Vector3(x_out1, yc+W_g/2, -h/2), mp.Vector3(x_out0, yc+W_t/2, -h/2)], height=h, axis=mp.Vector3(0, 0, 1), material=si))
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
