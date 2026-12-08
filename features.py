"""
Pure-Python physics-informed feature engineering for hydride superconductivity.
Operates exclusively on the 35 input_columns provided by the qei-repro/1 sandbox
contract (zero external databases, zero pymatgen dependency, fully deterministic).
"""
import math
import re
import numpy as np
import pandas as pd

# Periodic table lookup: symbol -> (Z, mass, pauling_X, group, period, cov_radius_A, block_code, mendeleev)
# block_code: 0=s, 1=p, 2=d, 3=f
PT = {
    "H":  (1,  1.008,  2.20,  1, 1, 0.31, 0, 92),
    "He": (2,  4.003,  np.nan,18,1, 0.28, 0, 98),
    "Li": (3,  6.941,  0.98,  1, 2, 1.28, 0,  1),
    "Be": (4,  9.012,  1.57,  2, 2, 0.96, 0, 67),
    "B":  (5, 10.811,  2.04, 13, 2, 0.84, 1, 72),
    "C":  (6, 12.011,  2.55, 14, 2, 0.76, 1, 77),
    "N":  (7, 14.007,  3.04, 15, 2, 0.71, 1, 82),
    "O":  (8, 15.999,  3.44, 16, 2, 0.66, 1, 87),
    "F":  (9, 18.998,  3.98, 17, 2, 0.57, 1, 93),
    "Ne": (10,20.180,  np.nan,18,2, 0.58, 1, 99),
    "Na": (11,22.990,  0.93,  1, 3, 1.66, 0,  2),
    "Mg": (12,24.305,  1.31,  2, 3, 1.41, 0, 68),
    "Al": (13,26.982,  1.61, 13, 3, 1.21, 1, 73),
    "Si": (14,28.086,  1.90, 14, 3, 1.11, 1, 78),
    "P":  (15,30.974,  2.19, 15, 3, 1.07, 1, 83),
    "S":  (16,32.065,  2.58, 16, 3, 1.05, 1, 88),
    "Cl": (17,35.453,  3.16, 17, 3, 1.02, 1, 94),
    "Ar": (18,39.948,  np.nan,18,3, 1.06, 1,100),
    "K":  (19,39.098,  0.82,  1, 4, 2.03, 0,  3),
    "Ca": (20,40.078,  1.00,  2, 4, 1.76, 0,  7),
    "Sc": (21,44.956,  1.36,  3, 4, 1.70, 2, 11),
    "Ti": (22,47.867,  1.54,  4, 4, 1.60, 2, 43),
    "V":  (23,50.942,  1.63,  5, 4, 1.53, 2, 46),
    "Cr": (24,51.996,  1.66,  6, 4, 1.39, 2, 49),
    "Mn": (25,54.938,  1.55,  7, 4, 1.39, 2, 52),
    "Fe": (26,55.845,  1.83,  8, 4, 1.32, 2, 55),
    "Co": (27,58.933,  1.88,  9, 4, 1.26, 2, 58),
    "Ni": (28,58.693,  1.91, 10, 4, 1.24, 2, 61),
    "Cu": (29,63.546,  1.90, 11, 4, 1.32, 2, 64),
    "Zn": (30,65.380,  1.65, 12, 4, 1.22, 2, 69),
    "Ga": (31,69.723,  1.81, 13, 4, 1.22, 1, 74),
    "Ge": (32,72.640,  2.01, 14, 4, 1.20, 1, 79),
    "As": (33,74.922,  2.18, 15, 4, 1.19, 1, 84),
    "Se": (34,78.960,  2.55, 16, 4, 1.20, 1, 89),
    "Br": (35,79.904,  2.96, 17, 4, 1.20, 1, 95),
    "Kr": (36,83.798,  3.00, 18, 4, 1.16, 1,101),
    "Rb": (37,85.468,  0.82,  1, 5, 2.20, 0,  4),
    "Sr": (38,87.620,  0.95,  2, 5, 1.95, 0,  8),
    "Y":  (39,88.906,  1.22,  3, 5, 1.90, 2, 12),
    "Zr": (40,91.224,  1.33,  4, 5, 1.75, 2, 44),
    "Nb": (41,92.906,  1.60,  5, 5, 1.64, 2, 47),
    "Mo": (42,95.950,  2.16,  6, 5, 1.54, 2, 50),
    "Tc": (43,98.000,  1.90,  7, 5, 1.47, 2, 53),
    "Ru": (44,101.07,  2.20,  8, 5, 1.46, 2, 56),
    "Rh": (45,102.91,  2.28,  9, 5, 1.42, 2, 59),
    "Pd": (46,106.42,  2.20, 10, 5, 1.39, 2, 62),
    "Ag": (47,107.87,  1.93, 11, 5, 1.45, 2, 65),
    "Cd": (48,112.41,  1.69, 12, 5, 1.44, 2, 70),
    "In": (49,114.82,  1.78, 13, 5, 1.42, 1, 75),
    "Sn": (50,118.71,  1.96, 14, 5, 1.39, 1, 80),
    "Sb": (51,121.76,  2.05, 15, 5, 1.39, 1, 85),
    "Te": (52,127.60,  2.10, 16, 5, 1.38, 1, 90),
    "I":  (53,126.90,  2.66, 17, 5, 1.39, 1, 96),
    "Xe": (54,131.29,  2.60, 18, 5, 1.40, 1,102),
    "Cs": (55,132.91,  0.79,  1, 6, 2.44, 0,  5),
    "Ba": (56,137.33,  0.89,  2, 6, 2.15, 0,  9),
    "La": (57,138.91,  1.10,  3, 6, 2.07, 3, 13),
    "Ce": (58,140.12,  1.12,  3, 6, 2.04, 3, 15),
    "Pr": (59,140.91,  1.13,  3, 6, 2.03, 3, 17),
    "Nd": (60,144.24,  1.14,  3, 6, 2.01, 3, 19),
    "Pm": (61,145.00,  1.13,  3, 6, 1.99, 3, 21),
    "Sm": (62,150.36,  1.17,  3, 6, 1.98, 3, 23),
    "Eu": (63,151.96,  1.20,  3, 6, 1.98, 3, 25),
    "Gd": (64,157.25,  1.20,  3, 6, 1.96, 3, 27),
    "Tb": (65,158.93,  1.20,  3, 6, 1.94, 3, 29),
    "Dy": (66,162.50,  1.22,  3, 6, 1.92, 3, 31),
    "Ho": (67,164.93,  1.23,  3, 6, 1.92, 3, 33),
    "Er": (68,167.26,  1.24,  3, 6, 1.89, 3, 35),
    "Tm": (69,168.93,  1.25,  3, 6, 1.90, 3, 37),
    "Yb": (70,173.05,  1.10,  3, 6, 1.87, 3, 39),
    "Lu": (71,174.97,  1.27,  3, 6, 1.87, 3, 41),
    "Hf": (72,178.49,  1.30,  4, 6, 1.75, 2, 45),
    "Ta": (73,180.95,  1.50,  5, 6, 1.70, 2, 48),
    "W":  (74,183.84,  2.36,  6, 6, 1.62, 2, 51),
    "Re": (75,186.21,  1.90,  7, 6, 1.51, 2, 54),
    "Os": (76,190.23,  2.20,  8, 6, 1.44, 2, 57),
    "Ir": (77,192.22,  2.20,  9, 6, 1.41, 2, 60),
    "Pt": (78,195.08,  2.28, 10, 6, 1.36, 2, 63),
    "Au": (79,196.97,  2.54, 11, 6, 1.36, 2, 66),
    "Hg": (80,200.59,  2.00, 12, 6, 1.32, 2, 71),
    "Tl": (81,204.38,  1.62, 13, 6, 1.45, 1, 76),
    "Pb": (82,207.20,  2.33, 14, 6, 1.46, 1, 81),
    "Bi": (83,208.98,  2.02, 15, 6, 1.48, 1, 86),
    "Po": (84,209.00,  2.00, 16, 6, 1.40, 1, 91),
    "At": (85,210.00,  2.20, 17, 6, 1.50, 1, 97),
    "Rn": (86,222.00,  2.20, 18, 6, 1.50, 1,103),
    "Fr": (87,223.00,  0.70,  1, 7, 2.60, 0,  6),
    "Ra": (88,226.00,  0.90,  2, 7, 2.21, 0, 10),
    "Ac": (89,227.00,  1.10,  3, 7, 2.15, 3, 14),
    "Th": (90,232.04,  1.30,  3, 7, 2.06, 3, 16),
    "Pa": (91,231.04,  1.50,  3, 7, 2.00, 3, 18),
    "U":  (92,238.03,  1.38,  3, 7, 1.96, 3, 20),
    "Np": (93,237.00,  1.36,  3, 7, 1.90, 3, 22),
    "Pu": (94,244.00,  1.28,  3, 7, 1.87, 3, 24),
    "Am": (95,243.00,  1.30,  3, 7, 1.80, 3, 26),
}

_EL_RE = re.compile(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)")

def _parse_formula(formula: str):
    """Parse chemical formula (including simple parentheses) into {symbol: amount}."""
    s = str(formula or "").strip()
    # Expand one level of parentheses e.g. Al(CH4)2
    while "(" in s:
        m = re.search(r"\(([^()]+)\)([0-9]*\.?[0-9]*)", s)
        if not m:
            break
        inner, mult_s = m.group(1), m.group(2)
        mult = float(mult_s) if mult_s else 1.0
        parts = []
        for el, cnt_s in _EL_RE.findall(inner):
            c = (float(cnt_s) if cnt_s else 1.0) * mult
            parts.append(f"{el}{c:g}")
        s = s[:m.start()] + "".join(parts) + s[m.end():]
    out = {}
    for el, cnt_s in _EL_RE.findall(s):
        if el in PT:
            out[el] = out.get(el, 0.0) + (float(cnt_s) if cnt_s else 1.0)
    return out


def _comp_features_row(formula: str):
    d = _parse_formula(formula)
    if not d:
        return {}
    tot_n = sum(d.values())
    n_h = d.get("H", 0.0)
    non_h = {k: v for k, v in d.items() if k != "H"}
    tot_nh = sum(non_h.values())

    # Reduce to primitive formula unit by gcd of integer-like counts
    ints = [int(round(v)) for v in d.values() if abs(v - round(v)) < 1e-4 and v > 0]
    g_red = math.gcd(*ints) if ints else 1
    if g_red <= 0:
        g_red = 1
    n_h_fu = n_h / g_red

    # Active VEC (H=1, f-block=3, group<=12 -> group, group>=13 -> group-10)
    ve_tot = 0.0
    for el, amt in d.items():
        z, mass, x, grp, per, rcov, blk, mend = PT[el]
        if el == "H":
            v = 1.0
        elif blk == 3:
            v = 3.0
        elif grp <= 12:
            v = float(grp)
        else:
            v = float(grp - 10)
        ve_tot += v * amt
    ve_fu = ve_tot / g_red
    ve_pa = ve_tot / tot_n if tot_n > 0 else np.nan
    ve_per_nh = ve_tot / tot_nh if tot_nh > 0 else np.nan

    # Distance to closed-shell electron counts (8, 16, 18, 24)
    closed_shells = (8.0, 16.0, 18.0, 24.0)
    d_shell = min(abs(ve_fu - cs) for cs in closed_shells)
    is_pm1_shell = 1.0 if abs(d_shell - 1.0) < 0.25 else 0.0
    is_closed_shell = 1.0 if d_shell < 0.25 else 0.0

    # Non-H weighted chemical statistics
    if tot_nh > 0:
        xs, xw, masses, mw, rcovs, periods, mends, zs, grps = [], [], [], [], [], [], [], [], []
        f_alk = f_ae = f_re = f_p = f_etm = f_ltm = f_pt = f_light_p = 0.0
        for el, amt in non_h.items():
            w = amt / tot_nh
            z, mass, x, grp, per, rcov, blk, mend = PT[el]
            masses.append(mass); mw.append(w)
            rcovs.append(rcov); periods.append(per); mends.append(mend); zs.append(z); grps.append(grp)
            if np.isfinite(x):
                xs.append(x); xw.append(w)
            if grp == 1: f_alk += w
            elif grp == 2: f_ae += w
            elif blk == 3 or el in ("Sc", "Y"): f_re += w
            elif blk == 1:
                f_p += w
                if per <= 3: f_light_p += w
            elif blk == 2:
                if grp <= 7: f_etm += w
                else: f_ltm += w
                if el in ("Ru", "Rh", "Pd", "Os", "Ir", "Pt", "Ni", "Au"): f_pt += w

        mw_arr = np.asarray(mw)
        mean_z = float(np.sum(np.asarray(zs) * mw_arr))
        max_mass = float(max(masses))
        min_mass = float(min(masses))
        mean_rcov = float(np.sum(np.asarray(rcovs) * mw_arr))
        max_rcov = float(max(rcovs))
        min_rcov = float(min(rcovs))
        std_rcov = float(np.sqrt(np.sum(mw_arr * (np.asarray(rcovs) - mean_rcov) ** 2)))
        mean_per = float(np.sum(np.asarray(periods) * mw_arr))
        mean_mend = float(np.sum(np.asarray(mends) * mw_arr))
        min_mend = float(min(mends))
        max_mend = float(max(mends))
        mean_grp = float(np.sum(np.asarray(grps) * mw_arr))
        if xs:
            xw_arr = np.asarray(xw) / np.sum(xw)
            x_arr = np.asarray(xs)
            chi_host = float(np.max(x_arr))
            chi_donor = float(np.min(x_arr))
            chi_mean = float(np.sum(x_arr * xw_arr))
            chi_std = float(np.sqrt(np.sum(xw_arr * (x_arr - chi_mean) ** 2)))
            delta_chi = chi_host - chi_donor
            min_abs_chi_H = float(np.min(np.abs(x_arr - 2.20)))
            host_abs_chi_H = abs(chi_host - 2.20)
            chi_geom = float(np.exp(np.sum(xw_arr * np.log(np.clip(x_arr, 0.5, 4.5)))))
        else:
            chi_host = chi_donor = chi_mean = chi_std = delta_chi = min_abs_chi_H = host_abs_chi_H = chi_geom = np.nan
    else:
        mean_z = max_mass = min_mass = 1.0
        mean_rcov = max_rcov = min_rcov = 0.31; std_rcov = 0.0
        mean_per = 1.0; mean_mend = min_mend = max_mend = 92.0; mean_grp = 1.0
        chi_host = chi_donor = chi_mean = chi_geom = 2.20
        chi_std = delta_chi = min_abs_chi_H = host_abs_chi_H = 0.0
        f_alk = f_ae = f_re = f_p = f_etm = f_ltm = f_pt = f_light_p = 0.0

    # Weighted harmonic/mean atomic mass including H
    tot_mass = sum(PT[el][1] * amt for el, amt in d.items())
    mean_mass_all = tot_mass / tot_n if tot_n > 0 else np.nan
    h_wt_frac = (n_h * 1.008) / tot_mass if tot_mass > 0 else np.nan

    return {
        "n_elements": float(len(d)),
        "n_nonH_elements": float(len(non_h)),
        "H_to_M_ratio": n_h / max(tot_nh, 1e-6),
        "n_H_fu": n_h_fu,
        "ve_fu": ve_fu,
        "ve_pa": ve_pa,
        "ve_per_nh": ve_per_nh,
        "dist_closed_shell": d_shell,
        "is_pm1_shell": is_pm1_shell,
        "is_closed_shell": is_closed_shell,
        "mean_z_nonH": mean_z,
        "max_mass_nonH": max_mass,
        "min_mass_nonH": min_mass,
        "mean_mass_all": mean_mass_all,
        "h_wt_frac": h_wt_frac,
        "chi_host": chi_host,
        "chi_donor": chi_donor,
        "chi_std_nonH": chi_std,
        "delta_chi": delta_chi,
        "min_abs_chi_H": min_abs_chi_H,
        "host_abs_chi_H": host_abs_chi_H,
        "chi_geom_nonH": chi_geom,
        "mean_rcov_nonH": mean_rcov,
        "max_rcov_nonH": max_rcov,
        "min_rcov_nonH": min_rcov,
        "std_rcov_nonH": std_rcov,
        "mean_period_nonH": mean_per,
        "mean_mend_nonH": mean_mend,
        "min_mend_nonH": min_mend,
        "max_mend_nonH": max_mend,
        "mean_grp_nonH": mean_grp,
        "f_alkali": f_alk,
        "f_alk_earth": f_ae,
        "f_rare_earth": f_re,
        "f_p_block": f_p,
        "f_light_p": f_light_p,
        "f_early_tm": f_etm,
        "f_late_tm": f_ltm,
        "f_pt_group": f_pt,
    }


FAMILY_LIST = ["alkali", "alkaline earth", "early TM", "late TM", "p-block", "rare earth", "actinide", "noble/other"]

BASE_NUMERIC_COLS = [
    "pressure_gpa", "space_group", "x_H", "log_P",
    "mean_mass_nonH", "mean_en_nonH", "frac_d_block", "src_superhydra",
    "vol_per_atom", "density_gcc", "d_HH_min", "d_XH_min",
    "nH_within_1p3", "nH_within_2p0", "deg_mean_1p6", "deg_std_2p0",
    "dim_1p6", "largest_comp_frac_1p6", "H2_dimer_frac", "cage_H_frac",
    "nX_near_H", "n_distinct_H_sites",
    "N_EF_total_per_atom", "N_EF_H_per_atom", "N_EF_nonH_per_atom", "H_frac_EF",
    "dHH_nn_mean", "dHH_nn_cv", "log_NEF_per_vol", "H_DOS_frac", "phi_star", "phi",
]


def build_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build deterministic physics-informed feature matrix strictly from the 35
    qei-repro/1 input_columns. Preserves row order identically.
    """
    out = pd.DataFrame(index=df.index)
    for col in BASE_NUMERIC_COLS:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            out[col] = np.nan

    # Family one-hot encoding (deterministic fixed list)
    fam_s = df["family"].astype(str).str.strip() if "family" in df.columns else pd.Series("", index=df.index)
    for fam in FAMILY_LIST:
        out[f"fam_{fam.replace(' ', '_').replace('/', '_')}"] = (fam_s == fam).astype(float)

    # Pure-Python periodic-table & closed-shell VEC composition features
    comp_rows = [_comp_features_row(f) for f in df["formula"].astype(str)]
    comp_df = pd.DataFrame(comp_rows, index=df.index)
    out = pd.concat([out, comp_df], axis=1)

    # --- 1. Space-group crystal symmetry physics ---
    spg = out["space_group"].fillna(1.0)
    out["is_cubic"] = (spg >= 195).astype(float)
    out["is_hex_trig"] = ((spg >= 143) & (spg < 195)).astype(float)
    out["is_tetrag"] = ((spg >= 75) & (spg < 143)).astype(float)
    out["is_highsym_cubic"] = spg.isin([221, 225, 229, 227, 223]).astype(float)

    # --- 2. Volumetric normalization & Two-Channel Hopfield DOS ---
    vol = out["vol_per_atom"].clip(lower=1.0)
    rho_at = 1.0 / vol
    x_h = out["x_H"].clip(lower=0.0)
    out["rho_at"] = rho_at
    out["rho_H"] = x_h * rho_at
    out["log_rho_at"] = np.log(rho_at)

    n_tot_pa = out["N_EF_total_per_atom"].clip(lower=0.0)
    n_h_pa = out["N_EF_H_per_atom"].clip(lower=0.0)
    n_m_pa = out["N_EF_nonH_per_atom"].clip(lower=0.0)
    h_dos = out["H_DOS_frac"].clip(lower=0.0, upper=1.0)

    n_tot_pv = n_tot_pa * rho_at
    n_h_pv = n_h_pa * rho_at
    n_m_pv = n_m_pa * rho_at
    out["N_tot_pv"] = n_tot_pv
    out["N_H_pv"] = n_h_pv
    out["N_M_pv"] = n_m_pv
    out["log1p_NH_pv"] = np.log1p(n_h_pv * 100.0)
    out["D_bar_pa"] = np.sqrt((n_tot_pa * n_h_pa).clip(lower=0.0))
    out["D_bar_pv"] = np.sqrt((n_tot_pv * n_h_pv).clip(lower=0.0))

    # Double-dissociation two-channel Hopfield volumetric DOS
    c_hh_pv = (n_h_pv ** 2) / (n_tot_pv + 1e-8)
    c_mh_pv = (2.0 * n_h_pv * n_m_pv) / (n_tot_pv + 1e-8)
    out["C_HH_pv"] = c_hh_pv
    out["C_MH_pv"] = c_mh_pv
    out["C_tot_H_pv"] = c_hh_pv + c_mh_pv
    out["log1p_CHH_pv"] = np.log1p(c_hh_pv * 100.0)
    out["log1p_CMH_pv"] = np.log1p(c_mh_pv * 100.0)
    out["frac_CMH_of_H"] = c_mh_pv / (c_hh_pv + c_mh_pv + 1e-8)
    out["N_H_per_H_atom"] = n_h_pa / (x_h + 1e-6)
    out["N_M_per_M_atom"] = n_m_pa / ((1.0 - x_h).clip(lower=0.05))
    out["N_tot_is_metal"] = (n_tot_pa >= 0.05).astype(float)

    # --- 3. First-Principles Hopfield Scaling & Screening Cancellation ---
    d_hh = out["d_HH_min"].clip(lower=0.65)
    d_xh = out["d_XH_min"].clip(lower=0.80)
    m_nh = out["mean_mass_nonH"].clip(lower=1.0)
    out["host_mass_inv025"] = m_nh ** (-0.25)
    out["host_mass_inv050"] = m_nh ** (-0.50)
    out["all_mass_inv050"] = out["mean_mass_all"].clip(lower=1.0) ** (-0.50)

    out["A0_H_hopfield"] = (rho_at ** 0.68) * (d_hh ** (-0.97)) * np.cbrt(h_dos)
    out["log1p_A0_H_hopfield"] = np.log1p(out["A0_H_hopfield"].clip(lower=0.0))
    out["eta_H_hopfield"] = (rho_at ** 1.22) * (d_hh ** (-0.80)) * (h_dos ** 0.28)
    out["d_HH_over_d_XH"] = d_hh / d_xh
    out["cov_compress_MH"] = d_xh / (out["mean_rcov_nonH"].fillna(1.5) + 0.31)
    out["inv_d_HH"] = 1.0 / d_hh
    out["inv_d_XH"] = 1.0 / d_xh
    out["debye_MH_proxy"] = (m_nh ** (-0.5)) / d_xh

    # --- 4. Calibrated Local-ELF & Low-Pressure Regime-Inversion Physics ---
    phi = out["phi"].clip(lower=0.0, upper=1.0)
    phi_s = out["phi_star"].clip(lower=0.0, upper=1.0)
    dphi = phi_s - phi
    mol_gate = 6.75 * (phi_s ** 2 - phi_s ** 3).clip(lower=0.0)
    out["dphi"] = dphi
    out["phi_over_phistar"] = phi / (phi_s + 1e-4)
    out["mol_gate"] = mol_gate
    out["is_H2_mol"] = ((phi_s > 0.85) | (d_hh < 1.02) | (out["H2_dimer_frac"].fillna(0) > 0.5)).astype(float)
    out["Belli2021"] = phi * x_h * np.cbrt(h_dos)
    out["Belli2025"] = mol_gate * (x_h ** 3) * np.cbrt((phi * h_dos).clip(lower=0.0))
    out["S_MH_vol_mass"] = np.cbrt((c_mh_pv * mol_gate).clip(lower=0.0)) * (m_nh ** (-0.25))
    out["S_AllP_board"] = np.cbrt(((c_mh_pv + c_hh_pv) * mol_gate).clip(lower=0.0)) * (rho_at ** 0.33)
    out["S_AllP_mass"] = out["S_AllP_board"] * (m_nh ** (-0.25))

    # Smooth regime-inversion interaction terms across the ~75-100 GPa crossover
    p_gpa = out["pressure_gpa"].fillna(0.0).clip(lower=0.0)
    low_p_w = 1.0 / (1.0 + np.exp(np.clip((p_gpa - 75.0) / 25.0, -30.0, 30.0)))
    out["lowP_weight"] = low_p_w
    out["is_ambient_P"] = (p_gpa <= 1.5).astype(float)
    out["lowP_x_CMH_pv"] = low_p_w * c_mh_pv
    out["highP_x_CHH_pv"] = (1.0 - low_p_w) * c_hh_pv
    out["lowP_x_inv_dXH"] = low_p_w / d_xh
    out["highP_x_phi"] = (1.0 - low_p_w) * phi
    out["lowP_x_phistar"] = low_p_w * phi_s
    out["lowP_x_dphi"] = low_p_w * dphi
    out["lowP_x_chi_match"] = low_p_w * out["min_abs_chi_H"]
    out["highP_x_chi_match"] = (1.0 - low_p_w) * out["min_abs_chi_H"]
    out["lowP_x_host_mass_inv"] = low_p_w * (m_nh ** (-0.25))

    # --- 5. Ambient Phonon Subclass Geometric Flags ---
    out["sub_IIa_kubas"] = ((d_hh >= 0.98) & (d_hh <= 1.25)).astype(float)
    out["sub_IIb_compact_MH"] = ((d_hh > 1.25) & (d_hh <= 2.60) & (d_xh <= 1.90)).astype(float)
    out["sub_IIc_dilute"] = (d_hh > 2.60).astype(float)

    # Clean infinities -> NaN (tree models handle NaN natively; linear models impute)
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    return out
