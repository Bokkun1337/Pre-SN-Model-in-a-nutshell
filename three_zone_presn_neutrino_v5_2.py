from pathlib import Path
import re

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


# ============================================================
# 3-zone pre-SN toy model, v5.2
# ------------------------------------------------------------
# Main upgrades over v3:
#   1. MESA-based EOS lookup table is used for P, e, s, cv, gamma1, eta_e
#   2. Weak-process rates are read from MESA-derived weak tables
#   3. Strong-route scales are read from MESA/ReacLib-derived approx21 routes
#   4. The iron-group ash reservoir is split into explicit weak parents/daughters
#
# v5.2 keeps the v5 microphysics but changes the thermodynamic
# coordinates of the quasi-static branch:
#   1. the preferred initial inputs are (rho, s, Ye)
#   2. quasi-static temperatures are obtained from EOS inversion
#   3. Ye is carried as an independent state variable
#
# The same microphysics is reused in three solver modes:
#   1. quasi_static
#   2. dynamic_from_start
#   3. dynamic_switch
# ============================================================


# ------------------------------------------------------------
# Constants
# ------------------------------------------------------------
G = 6.67430e-8
k_B = 1.380649e-16
m_u = 1.66053906660e-24
sigma_SB = 5.670374419e-5
MEV_TO_ERG = 1.602176634e-6
R_sun = 6.957e10
WEINBERG_THETA = 0.2319

NU_CON1 = 1.0 / 5.9302
NU_CV = 0.5 + 2.0 * WEINBERG_THETA
NU_CVP = 1.0 - NU_CV
NU_CA = 0.5
NU_CAP = 1.0 - NU_CA
NU_NUM_FAM = 3.0
NU_TFAC1 = NU_CV * NU_CV + NU_CA * NU_CA + (NU_NUM_FAM - 1.0) * (NU_CVP * NU_CVP + NU_CAP * NU_CAP)
NU_TFAC2 = NU_CV * NU_CV - NU_CA * NU_CA + (NU_NUM_FAM - 1.0) * (NU_CVP * NU_CVP - NU_CAP * NU_CAP)
NU_TFAC3 = NU_TFAC2 / NU_TFAC1
NU_TFAC4 = 0.5 * NU_TFAC1
NU_FAC1 = 5.0 * np.pi / 3.0
NU_FAC2 = 10.0 * np.pi

ROOT = Path("/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si")
EOS_TABLE_PATH = ROOT / "data" / "mesa_eos_tables_v1.npz"
WEAK_ASSET_PATH = ROOT / "data" / "mesa_weak_minimal_v1.npz"
REACLIB_ASSET_PATH = ROOT / "data" / "reaclib_approx21_minimal_v1.npz"


params = {
    # Reference thermodynamic scales
    "T_ref": 3.0e9,
    "rho_thermal_ref": 1.0e7,
    # Zone masses
    "M_core": 1.40 * 1.989e33,
    "M_burn": 0.80 * 1.989e33,
    "M_env": 10.0 * 1.989e33,
    # Composition / EOS
    "A_si": 28.0,
    "A_fe": 56.0,
    "A_co": 55.0,
    "A_ni": 56.0,
    "A_co56": 56.0,
    "A_fe55": 55.0,
    "A_other_core": 16.0,
    "A_other_burn": 16.0,
    "Ye_floor": 0.44,
    "Ye_ceiling": 0.50,
    "Ye_fe": 26.0 / 56.0,
    "Ye_co": 27.0 / 55.0,
    "Ye_ni": 28.0 / 56.0,
    "Ye_co56": 27.0 / 56.0,
    "Ye_fe55": 26.0 / 55.0,
    "eos_table_path": str(EOS_TABLE_PATH),
    "weak_table_path": str(WEAK_ASSET_PATH),
    "reaclib_path": str(REACLIB_ASSET_PATH),
    # Burning
    "q_eff": 4.0e17,
    "tau_core_ref": 1.5e6,
    "tau_burn_ref": 2.5e6,
    "burn_n_core": 14.0,
    "burn_n_burn": 10.0,
    "burn_zone_factor": 0.04,
    "shell_mix_factor": 0.05,
    "burn_route_si_ref": None,
    "burn_route_fe_ref": None,
    "burn_route_co_ref": None,
    # Thermal neutrinos
    "eps_pair_ref": 1.4e11,
    "eps_photo_ref": 4.0e8,
    "eps_plasma_ref": 1.2e9,
    "thermal_nu_model": "toy",
    "n_pair": 9.0,
    "n_photo": 8.0,
    "n_plasma": 4.0,
    "nu_factor_burn": 0.10,
    "photo_eta_suppress": 0.35,
    "plasma_eta_turnon": 0.35,
    # Thermal average energies [MeV]
    "E_pair_base_MeV": 1.2,
    "E_pair_temp_MeV": 1.8,
    "E_photo_base_MeV": 0.6,
    "E_photo_temp_MeV": 1.0,
    "E_plasma_base_MeV": 0.3,
    "E_plasma_temp_MeV": 0.8,
    "E_thermal_max_MeV": 12.0,
    "thermal_nue_frac": 1.0 / 6.0,
    "thermal_anue_frac": 1.0 / 6.0,
    # Weak processes
    "ec_factor_burn": 0.25,
    "beta_factor_burn": 0.12,
    # Coupling / structure
    "C_cpl_cb": 5.0e32,
    "C_cpl_be": 2.0e32,
    "virial_alpha_core": 0.25,
    "virial_alpha_burn": 0.20,
    # Fixed envelope
    "T_env_fixed": 4.0e3,
    "R_env_fixed": 800.0 * R_sun,
    # Finish conditions
    "T_ceiling": 5.5e9,
    "T_clip_max": 9.0e9,
    "Xsi_finish": 0.05,
    "tau_nu_to_tau_dyn_trigger": 10.0,
    "enable_timescale_event": False,
    "enable_quasistatic_event": True,
    "tau_R_to_tau_dyn_trigger": 5.0,
    "enable_gamma1_event": True,
    "gamma1_floor": 1.345,
    "enable_ye_timescale_event": True,
    "tau_ye_to_tau_dyn_trigger": 3.0,
    "enable_fuel_finish_event": False,
    "enable_ceiling_event": False,
    "post_fin_step": 300.0,
    "tail_steps_after_fin": 0,
    # Temperature bounds:
    # - T_clip_max limits the temperature seen by tabulated microphysics.
    # - T_state_max limits the integrated dynamic temperature state itself.
    #   Set to None (or inf) to let the raw state evolve above the table edge.
    "T_state_max": "clip",
    # Solver modes
    "solver_mode": "quasi_static",
    "dynamic_velocity_init": "inherit",
    "dynamic_switch_tauR_ratio": 1.0e3,
    "dynamic_switch_chi_hse": 0.10,
    "dynamic_switch_gamma1": 1.355,
    "dynamic_rho_stop": 1.0e10,
    "dynamic_T_stop": 8.0e9,
    "dynamic_v_stop": 1.0e8,
    "dynamic_raw_T_stop": "state",
    "enable_bounce_event": False,
    "dynamic_bounce_rho_min": 1.0e12,
    "dynamic_bounce_v_eps": 0.0,
    "qs_ivp_method": "Radau",
    "dyn_ivp_method": "Radau",
    "dynamic_max_step": 5.0,
    # Solver tolerances
    "qs_rtol": 5.0e-8,
    "qs_atol_logrho": 1.0e-9,
    "qs_atol_lns": 1.0e-9,
    "qs_atol_ye": 5.0e-11,
    "qs_atol_structure": 1.0e-9,
    "qs_atol_comp": 5.0e-12,
    "dyn_rtol": 5.0e-8,
    "dyn_atol_logR": 1.0e-8,
    "dyn_atol_v": 1.0e-2,
    "dyn_atol_logT": 1.0e-8,
    "dyn_atol_ye": 5.0e-11,
    "dyn_atol_comp": 5.0e-12,
    # Event-neighborhood reintegration
    "enable_event_refine": True,
    "qs_refine_window": 2.0e4,
    "qs_refine_rtol": 1.0e-9,
    "qs_refine_max_step": 60.0,
    "dyn_refine_window": 2.0e2,
    "dyn_refine_rtol": 1.0e-9,
    "dyn_refine_max_step": 0.5,
    # Postprocessed diagnostic smoothing
    "diag_smooth_window": 7,
    "diag_tail_drop_points": 3,
    "sample_tail_points": 1200,
    "sample_tail_min_dt": 1.0,
    # Numerical floors
    "T_floor": 5.0e8,
    "rho_floor": 1.0e-12,
    "tau_floor": 1.0e-3,
    "R_floor": 1.0e7,
    "dR_floor": 1.0e7,
    "hse_floor": 1.0e-30,
}


y0 = {
    "rho_core_init": 1.42234077043583e7,
    "s_core_init": 1.7714618043003562e8,
    "Ye_core_init": 0.4996850649350649,
    "T_core": 2.90e9,
    "Xsi_core": 0.85,
    "Xfe_core": 0.005,
    "Xco_core": 0.015,
    "Xni_core": 0.080,
    "Xco56_core": 0.0,
    "Xfe55_core": 0.0,
    "rho_burn_init": 4.172273315233487e6,
    "s_burn_init": 2.2150825334110582e8,
    "Ye_burn_init": 0.4968506493506494,
    "T_burn": 2.10e9,
    "Xsi_burn": 0.35,
    "Xfe_burn": 0.05,
    "Xco_burn": 0.15,
    "Xni_burn": 0.25,
    "Xco56_burn": 0.0,
    "Xfe55_burn": 0.0,
}

t_start = 0.0
t_end = 10.0 * 86400.0

QS_STATE_SIZE = 18
DYN_STATE_SIZE = 20


class MesaEOSLookup:
    def __init__(self, npz_path):
        data = np.load(npz_path)
        self.logRho = data["logRho"]
        self.logT = data["logT"]
        self.Xsi = data["Xsi"]
        self.Ye = data["Ye"]
        grid = (self.logRho, self.logT, self.Xsi, self.Ye)
        self.interp = {}
        for zone in ("core", "burn"):
            for key in ("lnPgas", "lnE", "lnS", "Cv", "gamma1", "eta"):
                self.interp[(zone, key)] = RegularGridInterpolator(
                    grid,
                    data[f"{zone}_{key}"],
                    bounds_error=False,
                    fill_value=None,
                )

    def query(self, zone, logRho, logT, Xsi, Ye):
        logRho_c = np.clip(np.asarray(logRho), self.logRho[0], self.logRho[-1])
        logT_c = np.clip(np.asarray(logT), self.logT[0], self.logT[-1])
        Xsi_c = np.clip(np.asarray(Xsi), self.Xsi[0], self.Xsi[-1])
        Ye_c = np.clip(np.asarray(Ye), self.Ye[0], self.Ye[-1])
        pts = np.stack([logRho_c, logT_c, Xsi_c, Ye_c], axis=-1)

        def q(key):
            val = self.interp[(zone, key)](pts)
            if np.ndim(val) == 0 or np.size(val) == 1:
                return np.asarray(val).reshape(-1)[0].item()
            return val

        return {
            "lnPgas": q("lnPgas"),
            "lnE": q("lnE"),
            "lnS": q("lnS"),
            "Cv": q("Cv"),
            "gamma1": q("gamma1"),
            "eta": q("eta"),
        }

    def invert_logT_from_entropy(self, zone, logRho, lnS_target, Xsi, Ye, logT_hint=None):
        logRho_c = float(np.clip(logRho, self.logRho[0], self.logRho[-1]))
        Xsi_c = float(np.clip(Xsi, self.Xsi[0], self.Xsi[-1]))
        Ye_c = float(np.clip(Ye, self.Ye[0], self.Ye[-1]))
        lo = float(self.logT[0])
        hi = float(self.logT[-1])

        def f(logT):
            eos = self.query(zone, logRho_c, logT, Xsi_c, Ye_c)
            return float(eos["lnS"] - lnS_target)

        flo = f(lo)
        fhi = f(hi)
        if abs(flo) < 1.0e-12:
            return lo
        if abs(fhi) < 1.0e-12:
            return hi

        if flo * fhi > 0.0:
            sample_logT = self.logT
            sample_lnS = self.query(
                zone,
                np.full_like(sample_logT, logRho_c, dtype=float),
                sample_logT,
                np.full_like(sample_logT, Xsi_c, dtype=float),
                np.full_like(sample_logT, Ye_c, dtype=float),
            )["lnS"]
            sample_lnS = np.asarray(sample_lnS, dtype=float)
            idx = int(np.argmin(np.abs(sample_lnS - lnS_target)))
            if logT_hint is not None:
                hinted = float(np.clip(logT_hint, lo, hi))
                idx_hint = int(np.argmin(np.abs(sample_logT - hinted)))
                if abs(sample_lnS[idx_hint] - lnS_target) <= abs(sample_lnS[idx] - lnS_target):
                    idx = idx_hint
            return float(sample_logT[idx])

        if logT_hint is not None:
            hinted = float(np.clip(logT_hint, lo, hi))
            fh = f(hinted)
            if abs(fh) < 1.0e-12:
                return hinted
            if flo * fh <= 0.0:
                hi = hinted
                fhi = fh
            elif fh * fhi <= 0.0:
                lo = hinted
                flo = fh

        for _ in range(56):
            mid = 0.5 * (lo + hi)
            fmid = f(mid)
            if abs(fmid) < 1.0e-10:
                return mid
            if flo * fmid <= 0.0:
                hi = mid
                fhi = fmid
            else:
                lo = mid
                flo = fmid
        return 0.5 * (lo + hi)


class MesaWeakRateLookup:
    def __init__(self, table_path, reactions):
        self.reactions = {}
        path = Path(table_path)
        if path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            reaction_keys = list(data["reaction_keys"])
            for key in reaction_keys:
                forward = str(data[f"{key}_forward_name"].item())
                if forward not in reactions:
                    continue
                reverse = str(data[f"{key}_reverse_name"].item())
                t9_grid = data[f"{key}_t9_grid"]
                lYeRho = data[f"{key}_lYeRho"]
                interp = {}
                for name in ("lbeta+", "leps-", "lnu", "lbeta-", "leps+", "lnubar"):
                    interp[name] = RegularGridInterpolator(
                        (lYeRho, t9_grid),
                        data[f"{key}_{name}"],
                        bounds_error=False,
                        fill_value=None,
                    )
                self.reactions[forward] = {
                    "reverse_name": reverse,
                    "t9_grid": t9_grid,
                    "interp": interp,
                }
            return

        lines = path.read_text().splitlines()
        i = 0
        while i < len(lines):
            header = lines[i].strip()
            if not header:
                i += 1
                continue
            if header in reactions:
                forward = header
                reverse = lines[i + 1].strip()
                t9_line = lines[i + 3].split()
                t9_grid = np.array([float(x) for x in t9_line[1:]], dtype=float)
                j = i + 4
                sections = {}
                while len(sections) < 6 and j < len(lines):
                    if not lines[j].strip() or lines[j].startswith("="):
                        j += 1
                        continue
                    sec_header = lines[j].split()
                    if len(sec_header) < 2:
                        j += 1
                        continue
                    name = sec_header[1]
                    rows = []
                    ye_rho = []
                    for k in range(11):
                        parts = lines[j + 1 + k].split()
                        ye_rho.append(float(parts[0]))
                        rows.append([float(x) for x in parts[1:]])
                    sections[name] = {
                        "lYeRho": np.array(ye_rho, dtype=float),
                        "values": np.array(rows, dtype=float),
                    }
                    j += 12
                interp = {}
                for name, data in sections.items():
                    interp[name] = RegularGridInterpolator(
                        (data["lYeRho"], t9_grid),
                        data["values"],
                        bounds_error=False,
                        fill_value=None,
                    )
                self.reactions[forward] = {
                    "reverse_name": reverse,
                    "t9_grid": t9_grid,
                    "interp": interp,
                }
                i = j
            else:
                i += 1

    def query(self, forward_name, rho, Ye, T):
        rec = self.reactions[forward_name]
        lYeRho = np.log10(np.maximum(rho * Ye, 1.0e-99))
        T9 = np.maximum(T, 1.0e6) / 1.0e9
        pt = np.stack([np.asarray(lYeRho), np.asarray(T9)], axis=-1)

        def q(name):
            val = rec["interp"][name](pt)
            if np.ndim(val) == 0 or np.size(val) == 1:
                return np.asarray(val).reshape(-1)[0].item()
            return val

        lbeta_plus = q("lbeta+")
        leps_minus = q("leps-")
        lnu = q("lnu")
        lbeta_minus = q("lbeta-")
        leps_plus = q("leps+")
        lnubar = q("lnubar")

        rate_forward = 10.0**lbeta_plus + 10.0**leps_minus
        rate_reverse = 10.0**lbeta_minus + 10.0**leps_plus
        eps_nu_mev = 10.0**lnu
        eps_anu_mev = 10.0**lnubar
        return {
            "lambda_forward": rate_forward,
            "lambda_reverse": rate_reverse,
            "eps_forward_MeV_per_nucleus_s": eps_nu_mev,
            "eps_reverse_MeV_per_nucleus_s": eps_anu_mev,
        }


class ReaclibRateLibrary:
    def __init__(self, path, target_reactions):
        self.entries = {}
        targets = {
            (tuple(reactants), tuple(products))
            for reactants, products in target_reactions
        }
        path = Path(path)
        if path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            for key in data["reaction_keys"]:
                reactants = tuple(data[f"{key}_reactants"])
                products = tuple(data[f"{key}_products"])
                pair = (reactants, products)
                if pair in targets:
                    self.entries[pair] = data[f"{key}_coeffs"]
            return

        lines = path.read_text().splitlines()
        i = 0
        while i + 3 < len(lines):
            chapter_line = lines[i].strip()
            if not chapter_line:
                i += 1
                continue
            try:
                chapter = int(chapter_line)
            except ValueError:
                i += 1
                continue
            meta = lines[i + 1].split()
            coeff_text = lines[i + 2] + " " + lines[i + 3]
            coeff_tokens = re.findall(r"[+-]?\d+\.\d+e[+-]\d+", coeff_text, flags=re.IGNORECASE)
            coeffs = [float(x) for x in coeff_tokens[:7]]
            if len(coeffs) != 7:
                raise ValueError(f"Unexpected ReacLib coefficient count for entry: {meta}")
            species = tuple(meta[:-2])
            if chapter == 4:
                lhs = species[:2]
                rhs = species[2:3]
            elif chapter == 5:
                lhs = species[:2]
                rhs = species[2:4]
            else:
                i += 4
                continue
            key = (lhs, rhs)
            if key in targets:
                self.entries.setdefault(key, []).append(coeffs)
            i += 4

    def _match_entry(self, entry, reactants, products):
        meta = entry["meta"]
        # last 2 tokens are label and Q
        species = meta[:-2]
        if entry["chapter"] == 4:
            lhs = tuple(species[:2])
            rhs = tuple(species[2:3])
        elif entry["chapter"] == 5:
            lhs = tuple(species[:2])
            rhs = tuple(species[2:4])
        else:
            return False
        return lhs == tuple(reactants) and rhs == tuple(products)

    def rate(self, reactants, products, T9):
        T9 = np.maximum(np.asarray(T9, dtype=float), 1.0e-6)
        total = np.zeros_like(T9, dtype=float)
        for coeffs in self.entries.get((tuple(reactants), tuple(products)), []):
            a0, a1, a2, a3, a4, a5, a6 = coeffs
            ln_rate = (
                a0
                + a1 / T9
                + a2 / np.cbrt(T9)
                + a3 * np.cbrt(T9)
                + a4 * T9
                + a5 * T9 ** (5.0 / 3.0)
                + a6 * np.log(T9)
            )
            total = total + np.exp(ln_rate)
        return total


_EOS_CACHE = {}
_WEAK_CACHE = {}
_REACLIB_CACHE = {}


def get_eos_lookup(p):
    path = str(p["eos_table_path"])
    if path not in _EOS_CACHE:
        _EOS_CACHE[path] = MesaEOSLookup(path)
    return _EOS_CACHE[path]


def get_weak_lookup(p):
    path = str(p["weak_table_path"])
    if path not in _WEAK_CACHE:
        _WEAK_CACHE[path] = MesaWeakRateLookup(
            path,
            reactions={
                "ni56 co56   by positron emission and electron capture; LMP",
                "co55 fe55   by positron emission and electron capture; LMP",
            },
        )
    return _WEAK_CACHE[path]


def get_reaclib_lookup(p):
    path = str(p["reaclib_path"])
    if path not in _REACLIB_CACHE:
        _REACLIB_CACHE[path] = ReaclibRateLibrary(
            path,
            target_reactions=[
                (("he4", "si28"), ("p", "p31")),
                (("p", "p31"), ("s32",)),
                (("he4", "fe52"), ("p", "co55")),
                (("p", "co55"), ("ni56",)),
            ],
        )
    return _REACLIB_CACHE[path]


def clipped_temperature(T, p):
    return np.clip(T, p["T_floor"], p.get("T_clip_max", p["T_ceiling"]))


def temperature_state_ceiling(p):
    upper = p.get("T_state_max", "clip")
    if isinstance(upper, str):
        if upper == "clip":
            upper = p.get("T_clip_max", p["T_ceiling"])
        else:
            raise ValueError(f"Unknown T_state_max mode: {upper}")
    elif upper is None:
        return np.inf
    upper = float(upper)
    return upper if np.isfinite(upper) else np.inf


def zone_entropy_from_eos(zone, rho, T, Xsi, Ye, p):
    eos = get_eos_lookup(p)
    q = eos.query(zone, np.log10(np.maximum(rho, p["rho_floor"])), np.log10(clipped_temperature(T, p)), Xsi, clipped_ye(Ye, p))
    return np.exp(q["lnS"])


def temperature_from_rho_entropy(zone, rho, s_target, Xsi, Ye, p, T_hint=None):
    eos = get_eos_lookup(p)

    def solve_scalar(rho_i, s_i, Xsi_i, Ye_i, T_hint_i):
        rho_i = float(np.maximum(rho_i, p["rho_floor"]))
        s_i = float(np.maximum(s_i, 1.0e-99))
        Ye_i = float(clipped_ye(Ye_i, p))
        logT_hint = None if T_hint_i is None else np.log10(clipped_temperature(T_hint_i, p))
        logT = eos.invert_logT_from_entropy(
            zone,
            np.log10(rho_i),
            np.log(s_i),
            float(Xsi_i),
            Ye_i,
            logT_hint=logT_hint,
        )
        return 10.0**logT

    if np.ndim(rho) == 0 and np.ndim(s_target) == 0 and np.ndim(Xsi) == 0 and np.ndim(Ye) == 0:
        return solve_scalar(rho, s_target, Xsi, Ye, T_hint)

    rho_a, s_a, Xsi_a, Ye_a = np.broadcast_arrays(rho, s_target, Xsi, Ye)
    if T_hint is None:
        T_hint_a = np.full_like(rho_a, np.nan, dtype=float)
        hint_mask = np.zeros_like(rho_a, dtype=bool)
    else:
        T_hint_a = np.broadcast_to(np.asarray(T_hint, dtype=float), rho_a.shape)
        hint_mask = np.isfinite(T_hint_a)

    out = np.empty_like(rho_a, dtype=float)
    it = np.ndindex(rho_a.shape)
    for idx in it:
        hint_val = T_hint_a[idx] if hint_mask[idx] else None
        out[idx] = solve_scalar(rho_a[idx], s_a[idx], Xsi_a[idx], Ye_a[idx], hint_val)
    return out


def raw_dynamic_temperature_stop(p):
    upper = p.get("dynamic_raw_T_stop", "state")
    if isinstance(upper, str):
        if upper == "state":
            upper = temperature_state_ceiling(p)
        else:
            raise ValueError(f"Unknown dynamic_raw_T_stop mode: {upper}")
    elif upper is None:
        return np.inf
    upper = float(upper)
    return upper if np.isfinite(upper) else np.inf


def finite_event_threshold(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def get_ivp_method(p, key, fallback):
    method = p.get(key, fallback)
    if method is None:
        return fallback
    method = str(method)
    if method not in {"Radau", "BDF", "LSODA", "RK45", "DOP853"}:
        raise ValueError(f"Unsupported solve_ivp method for {key}: {method}")
    return method


def clipped_ye(Ye, p):
    return np.clip(Ye, p["Ye_floor"], p["Ye_ceiling"])


def clip_species(Xsi, Xfe, Xco, Xni, Xco56, Xfe55):
    Xsi_c = np.clip(Xsi, 0.0, 1.0)
    remaining = np.maximum(1.0 - Xsi_c, 0.0)
    raw = np.stack(
        [
            np.clip(Xfe, 0.0, None),
            np.clip(Xco, 0.0, None),
            np.clip(Xni, 0.0, None),
            np.clip(Xco56, 0.0, None),
            np.clip(Xfe55, 0.0, None),
        ],
        axis=0,
    )
    raw_sum = np.sum(raw, axis=0)
    scale = np.where(raw_sum > remaining, remaining / np.maximum(raw_sum, 1.0e-99), 1.0)
    scaled = raw * scale
    Xother = np.clip(1.0 - Xsi_c - np.sum(scaled, axis=0), 0.0, 1.0)
    return Xsi_c, scaled[0], scaled[1], scaled[2], scaled[3], scaled[4], Xother


def Xige_total(Xfe, Xco, Xni, Xco56, Xfe55):
    return (
        np.clip(Xfe, 0.0, None)
        + np.clip(Xco, 0.0, None)
        + np.clip(Xni, 0.0, None)
        + np.clip(Xco56, 0.0, None)
        + np.clip(Xfe55, 0.0, None)
    )


def ye_from_composition(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Xother, p):
    return (
        0.5 * np.clip(Xsi, 0.0, None)
        + p["Ye_fe"] * np.clip(Xfe, 0.0, None)
        + p["Ye_co"] * np.clip(Xco, 0.0, None)
        + p["Ye_ni"] * np.clip(Xni, 0.0, None)
        + p["Ye_co56"] * np.clip(Xco56, 0.0, None)
        + p["Ye_fe55"] * np.clip(Xfe55, 0.0, None)
        + 0.5 * np.clip(Xother, 0.0, None)
    )


def mean_molecular_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Ye, A_other, p):
    Xsi_c, Xfe_c, Xco_c, Xni_c, Xco56_c, Xfe55_c, Xother = clip_species(Xsi, Xfe, Xco, Xni, Xco56, Xfe55)
    Ye_c = clipped_ye(Ye, p)
    particles_per_baryon = (
        Xsi_c / p["A_si"]
        + Xfe_c / p["A_fe"]
        + Xco_c / p["A_co"]
        + Xni_c / p["A_ni"]
        + Xco56_c / p["A_co56"]
        + Xfe55_c / p["A_fe55"]
        + Xother / A_other
        + Ye_c
    )
    return 1.0 / np.maximum(particles_per_baryon, 1.0e-20)


def mean_atomic_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, A_other, p):
    Xsi_c, Xfe_c, Xco_c, Xni_c, Xco56_c, Xfe55_c, Xother = clip_species(Xsi, Xfe, Xco, Xni, Xco56, Xfe55)
    nuclei_per_baryon = (
        Xsi_c / p["A_si"]
        + Xfe_c / p["A_fe"]
        + Xco_c / p["A_co"]
        + Xni_c / p["A_ni"]
        + Xco56_c / p["A_co56"]
        + Xfe55_c / p["A_fe55"]
        + Xother / A_other
    )
    return 1.0 / np.maximum(nuclei_per_baryon, 1.0e-20)


def mean_charge(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Ye, A_other, p):
    abar = mean_atomic_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, A_other, p)
    return clipped_ye(Ye, p) * abar


def thermal_nu_model(p):
    return str(p.get("thermal_nu_model", "toy")).strip().lower()


def thermal_nu_inputs(T, rho, abar, zbar):
    T = np.asarray(T, dtype=float)
    rho = np.asarray(rho, dtype=float)
    abar = np.asarray(abar, dtype=float)
    zbar = np.asarray(zbar, dtype=float)
    temp = np.maximum(T, 1.0e7)
    den = np.maximum(rho, 1.0e-99)
    abar = np.maximum(abar, 1.0e-99)
    zbar = np.maximum(zbar, 1.0e-99)
    ye = zbar / abar
    t9 = temp * 1.0e-9
    xl = t9 * NU_CON1
    xlp5 = np.sqrt(xl)
    xlm1 = 1.0 / xl
    a0 = den * ye * 1.0e-9
    a1 = np.cbrt(a0)
    zeta = a1 * xlm1
    return {
        "temp": temp,
        "logtemp": np.log10(temp),
        "den": den,
        "ye": ye,
        "t9": t9,
        "xl": xl,
        "xlp5": xlp5,
        "xl2": xl * xl,
        "xl3": xl * xl * xl,
        "xl4": xl**4,
        "xl5": xl**5,
        "xl6": xl**6,
        "xl7": xl**7,
        "xl8": xl**8,
        "xl9": xl**9,
        "xlm1": xlm1,
        "xlm2": xlm1**2,
        "xlm3": xlm1**3,
        "xlm4": xlm1**4,
        "rm": den * ye,
        "zeta": zeta,
        "zeta2": zeta * zeta,
        "zeta3": zeta * zeta * zeta,
    }


def itoh_pair_loss(T, rho, abar, zbar):
    inp = thermal_nu_inputs(T, rho, abar, zbar)
    gl = 1.0 - 13.04 * inp["xl2"] + 133.5 * inp["xl4"] + 1534.0 * inp["xl6"] + 918.6 * inp["xl8"]
    xnum = (6.002e19 + 2.084e20 * inp["zeta"] + 1.872e21 * inp["zeta2"])
    if np.ndim(inp["t9"]) == 0:
        if inp["t9"] < 10.0:
            expo = np.exp(-5.5924 * inp["zeta"])
            a1 = 9.383e-1 * inp["xlm1"] - 4.141e-1 * inp["xlm2"] + 5.829e-2 * inp["xlm3"]
        else:
            expo = np.exp(-4.9924 * inp["zeta"])
            a1 = 1.2383 * inp["xlm1"] - 8.141e-1 * inp["xlm2"]
    else:
        cool = inp["t9"] < 10.0
        expo = np.where(cool, np.exp(-5.5924 * inp["zeta"]), np.exp(-4.9924 * inp["zeta"]))
        a1 = np.where(
            cool,
            9.383e-1 * inp["xlm1"] - 4.141e-1 * inp["xlm2"] + 5.829e-2 * inp["xlm3"],
            1.2383 * inp["xlm1"] - 8.141e-1 * inp["xlm2"],
        )
    fpair = xnum * expo / np.maximum(inp["zeta3"] + a1, 1.0e-99)
    qpair = (
        1.0 / np.maximum(10.7480 * inp["xl2"] + 0.3967 * inp["xlp5"] + 1.0050, 1.0e-99)
        * np.power(
            1.0
            + inp["rm"]
            / np.maximum(7.692e7 * inp["xl3"] + 9.715e6 * inp["xlp5"], 1.0e-99),
            -0.3,
        )
    )
    spair = np.exp(-2.0 * inp["xlm1"]) * fpair
    spair = gl * spair
    spair = NU_TFAC4 * (1.0 + NU_TFAC3 * qpair) * spair
    return np.where(inp["temp"] <= 1.0e7, 0.0, np.maximum(spair, 0.0))


def _phot_coeff_block(logT):
    if logT < 8.0:
        tau = logT - 7.0
        cc = 0.5654 + tau
        c0 = (1.008e11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        c1 = (8.156e10, 9.728e8, -3.806e9, -4.384e9, -5.774e9, -5.249e9, -5.153e9)
        c2 = (1.067e11, -9.782e9, -7.193e9, -6.936e9, -6.893e9, -7.041e9, -7.193e9)
        d1 = (-1.879e10, -9.667e9, -5.602e9, -3.370e9, -1.825e9)
        d2 = (-2.919e10, -1.185e10, -7.270e9, -4.222e9, -1.560e9)
    elif logT < 9.0:
        tau = logT - 8.0
        cc = 1.5654
        c0 = (9.889e10, -4.524e8, -6.088e6, 4.269e7, 5.172e7, 4.910e7, 4.388e7)
        c1 = (1.813e11, -7.556e9, -3.304e9, -1.031e9, -1.764e9, -1.851e9, -1.928e9)
        c2 = (9.750e10, 3.484e10, 5.199e9, -1.695e9, -2.865e9, -3.395e9, -3.418e9)
        d1 = (1.652e9, -3.119e9, -1.839e9, -1.458e9, -8.956e8)
        d2 = (-1.548e10, -9.338e9, -5.899e9, -3.035e9, -1.598e9)
    else:
        tau = logT - 9.0
        cc = 1.5654
        c0 = (9.581e10, 4.107e8, 2.305e8, 2.236e8, 1.580e8, 2.165e8, 1.721e8)
        c1 = (1.459e12, 1.314e11, -1.169e11, -1.765e11, -1.867e11, -1.983e11, -1.896e11)
        c2 = (2.424e11, -3.669e9, -8.691e9, -7.967e9, -7.932e9, -7.987e9, -8.333e9)
        d1 = (-7.094e11, -3.697e11, -2.189e11, -1.273e11, -5.705e10)
        d2 = (-2.254e10, -1.551e10, -7.793e9, -4.489e9, -2.185e9)
    return tau, cc, c0, c1, c2, d1, d2


def _phot_series(coeffs, ds, tau):
    cos1 = np.cos(NU_FAC1 * tau)
    sin1 = np.sin(NU_FAC1 * tau)
    sin2 = 2.0 * sin1 * cos1
    cos2 = 2.0 * cos1 * cos1 - 1.0
    sin3 = sin1 * (3.0 - 4.0 * sin1 * sin1)
    cos3 = cos1 * (4.0 * cos1 * cos1 - 3.0)
    sin4 = 2.0 * sin2 * cos2
    cos4 = 2.0 * cos2 * cos2 - 1.0
    sin5 = sin1 * (5.0 - sin1 * sin1 * (20.0 - 16.0 * sin1 * sin1))
    cos5 = cos1 * (cos1 * cos1 * (16.0 * cos1 * cos1 - 20.0) + 5.0)
    last = np.cos(NU_FAC2 * tau)
    c0, c1, c2, c3, c4, c5, c6 = coeffs
    d1, d2, d3, d4, d5 = ds
    return (
        0.5 * c0
        + c1 * cos1 + d1 * sin1
        + c2 * cos2 + d2 * sin2
        + c3 * cos3 + d3 * sin3
        + c4 * cos4 + d4 * sin4
        + c5 * cos5 + d5 * sin5
        + 0.5 * c6 * last
    )


def itoh_photo_loss(T, rho, abar, zbar):
    inp = thermal_nu_inputs(T, rho, abar, zbar)
    logT = inp["logtemp"]
    if np.ndim(logT) != 0:
        return np.vectorize(itoh_photo_loss, otypes=[float])(inp["temp"], inp["den"], abar, zbar)
    tau, cc, c0, c1, c2, d1, d2 = _phot_coeff_block(float(logT))
    a0 = _phot_series(c0, (0.0, 0.0, 0.0, 0.0, 0.0), tau)
    a1 = _phot_series(c1, d1, tau)
    a2 = _phot_series(c2, d2, tau)
    dum = (a0 + a1 * inp["zeta"] + a2 * inp["zeta2"]) * np.exp(-cc * inp["zeta"])
    fphot = dum / np.maximum(inp["zeta3"] + 6.290e-3 * inp["xlm1"] + 7.483e-3 * inp["xlm2"] + 3.061e-4 * inp["xlm3"], 1.0e-99)
    qphot = (
        0.666
        * np.power(1.0 + 2.045 * inp["xl"], -2.066)
        / (
            1.0
            + inp["rm"] / np.maximum(
                1.875e8 * inp["xl"] + 1.653e8 * inp["xl2"] + 8.499e8 * inp["xl3"] - 1.604e8 * inp["xl4"],
                1.0e-99,
            )
        )
    )
    sphot = inp["xl5"] * fphot
    sphot = inp["rm"] * sphot
    sphot = NU_TFAC4 * (1.0 - NU_TFAC3 * qphot) * sphot
    return 0.0 if inp["temp"] <= 1.0e7 else max(float(sphot), 0.0)


def itoh_plasma_loss(T, rho, abar, zbar):
    inp = thermal_nu_inputs(T, rho, abar, zbar)
    if np.ndim(inp["temp"]) != 0:
        return np.vectorize(itoh_plasma_loss, otypes=[float])(inp["temp"], inp["den"], abar, zbar)
    a1 = 1.019e-6 * inp["rm"]
    a2 = np.power(a1, 2.0 / 3.0)
    b1 = np.sqrt(1.0 + a2)
    c00 = 1.0 / (inp["temp"] * inp["temp"] * b1)
    gl2 = 1.1095e11 * inp["rm"] * c00
    gl = np.sqrt(gl2)
    gl12 = np.sqrt(gl)
    gl32 = gl * gl12
    gl72 = gl2 * gl32
    gl6 = gl2 ** 3
    ft = 2.4 + 0.6 * gl12 + 0.51 * gl + 1.25 * gl32
    fl = (8.6 * gl2 + 1.35 * gl72) / np.maximum(225.0 - 17.0 * gl + gl2, 1.0e-99)
    xnum = (17.5 + np.log10(2.0 * inp["rm"]) - 3.0 * inp["logtemp"]) / 6.0
    xden = (-24.5 + np.log10(2.0 * inp["rm"]) + 3.0 * inp["logtemp"]) / 6.0
    if np.abs(xnum) > 0.7 or xden < 0.0:
        fxy = 1.0
    else:
        a = 0.39 - 1.25 * xnum - 0.35 * np.sin(4.5 * xnum)
        b = 0.3 * np.exp(-((4.5 * xnum + 0.9) ** 2))
        c = min(0.0, xden - 1.6 + 1.25 * xnum)
        d = 0.57 - 0.25 * xnum
        fxy = 1.05 + (a - b) * np.exp(-((c / d) ** 2))
    splas = (ft + fl) * fxy
    splas = np.exp(-gl) * splas
    splas = gl6 * splas
    splas = 0.93153 * 3.0e21 * inp["xl9"] * splas
    return max(float(splas), 0.0)


def invR_from_T(T, M_enclosed, mu, virial_alpha):
    return k_B * T / (virial_alpha * G * M_enclosed * mu * m_u)


def shell_mid_radius(R_inner, R_outer):
    return (0.5 * (R_inner**3 + R_outer**3)) ** (1.0 / 3.0)


def temperature_from_radius(R_eff, M_enclosed, mu, virial_alpha, p):
    return clipped_temperature(virial_alpha * G * M_enclosed * mu * m_u / (k_B * R_eff), p)


def tau_burn(T, tau_ref, burn_n, p):
    Tc = clipped_temperature(T, p)
    return np.maximum(tau_ref * (Tc / p["T_ref"]) ** (-burn_n), p["tau_floor"])


def epsilon_pair(T, rho, zone_factor, p, abar=None, zbar=None):
    if thermal_nu_model(p) == "itoh1996":
        if abar is None or zbar is None:
            raise ValueError("Itoh1996 thermal neutrino model requires abar and zbar")
        return zone_factor * itoh_pair_loss(clipped_temperature(T, p), rho, abar, zbar)
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return p["eps_pair_ref"] * zone_factor * rho_factor * (Tc / p["T_ref"]) ** p["n_pair"]


def epsilon_photo(T, rho, eta_e, zone_factor, p, abar=None, zbar=None):
    if thermal_nu_model(p) == "itoh1996":
        if abar is None or zbar is None:
            raise ValueError("Itoh1996 thermal neutrino model requires abar and zbar")
        return zone_factor * itoh_photo_loss(clipped_temperature(T, p), rho, abar, zbar)
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return (
        p["eps_photo_ref"]
        * zone_factor
        * rho_factor**0.5
        * (Tc / p["T_ref"]) ** p["n_photo"]
        * np.exp(-p["photo_eta_suppress"] * np.maximum(eta_e, 0.0))
    )


def epsilon_plasma(T, rho, eta_e, zone_factor, p, abar=None, zbar=None):
    if thermal_nu_model(p) == "itoh1996":
        if abar is None or zbar is None:
            raise ValueError("Itoh1996 thermal neutrino model requires abar and zbar")
        return zone_factor * itoh_plasma_loss(clipped_temperature(T, p), rho, abar, zbar)
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return (
        p["eps_plasma_ref"]
        * zone_factor
        * rho_factor
        * (Tc / p["T_ref"]) ** p["n_plasma"]
        * (1.0 - np.exp(-p["plasma_eta_turnon"] * np.maximum(eta_e, 0.0)))
    )


def mean_energy_pair_MeV(T, p):
    Tc = clipped_temperature(T, p)
    return np.clip(p["E_pair_base_MeV"] + p["E_pair_temp_MeV"] * (Tc / p["T_ref"]), 0.5, p["E_thermal_max_MeV"])


def mean_energy_photo_MeV(T, p):
    Tc = clipped_temperature(T, p)
    return np.clip(p["E_photo_base_MeV"] + p["E_photo_temp_MeV"] * (Tc / p["T_ref"]), 0.2, p["E_thermal_max_MeV"])


def mean_energy_plasma_MeV(T, p):
    Tc = clipped_temperature(T, p)
    return np.clip(p["E_plasma_base_MeV"] + p["E_plasma_temp_MeV"] * (Tc / p["T_ref"]), 0.1, p["E_thermal_max_MeV"])


def number_emissivity_from_energy(epsilon_E, E_MeV):
    return epsilon_E / np.maximum(E_MeV * MEV_TO_ERG, 1.0e-99)

def weak_number_emissivity(rate_nucleus, X_group, A_group):
    return rate_nucleus * np.clip(X_group, 0.0, 1.0) / A_group / m_u


def approx21_route_rates(T, p):
    reaclib = get_reaclib_lookup(p)
    T9 = np.maximum(np.asarray(T, dtype=float) / 1.0e9, 1.0e-6)
    k_si_ap = reaclib.rate(("he4", "si28"), ("p", "p31"), T9)
    k_p31_pg = reaclib.rate(("p", "p31"), ("s32",), T9)
    k_fe_ap = reaclib.rate(("he4", "fe52"), ("p", "co55"), T9)
    k_co_pg = reaclib.rate(("p", "co55"), ("ni56",), T9)

    if p["burn_route_si_ref"] is None:
        T9_ref = p["T_ref"] / 1.0e9
        p["burn_route_si_ref"] = float(np.sqrt(np.maximum(reaclib.rate(("he4", "si28"), ("p", "p31"), T9_ref), 1.0e-99) * np.maximum(reaclib.rate(("p", "p31"), ("s32",), T9_ref), 1.0e-99)))
        p["burn_route_fe_ref"] = float(np.maximum(reaclib.rate(("he4", "fe52"), ("p", "co55"), T9_ref), 1.0e-99))
        p["burn_route_co_ref"] = float(np.maximum(reaclib.rate(("p", "co55"), ("ni56",), T9_ref), 1.0e-99))

    k_si_eff = np.sqrt(np.maximum(k_si_ap, 1.0e-99) * np.maximum(k_p31_pg, 1.0e-99))
    return {
        "k_si_eff": k_si_eff,
        "k_fe52_ap_co55": k_fe_ap,
        "k_co55_pg_ni56": k_co_pg,
        "si_scale": k_si_eff / np.maximum(p["burn_route_si_ref"], 1.0e-99),
        "fe_scale": k_fe_ap / np.maximum(p["burn_route_fe_ref"], 1.0e-99),
        "co_scale": k_co_pg / np.maximum(p["burn_route_co_ref"], 1.0e-99),
    }


def epsilon_nuc(T, Xsi, tau_ref, burn_n, zone_burn_factor, p):
    return p["q_eff"] * zone_burn_factor * np.clip(Xsi, 0.0, 1.0) / tau_burn(T, tau_ref, burn_n, p)


def core_radius_from_density(rho, M_core, p):
    rho_c = np.maximum(rho, p["rho_floor"])
    return np.maximum((3.0 * M_core / (4.0 * np.pi * rho_c)) ** (1.0 / 3.0), p["R_floor"])


def burn_outer_radius_from_density(R_core, rho_burn, M_burn, p):
    rho_c = np.maximum(rho_burn, p["rho_floor"])
    outer_cubed = R_core**3 + 3.0 * M_burn / (4.0 * np.pi * rho_c)
    return np.maximum(np.cbrt(np.maximum(outer_cubed, p["R_floor"]**3)), R_core + p["dR_floor"])


def is_dynamic_state(y):
    return np.asarray(y).shape[0] == DYN_STATE_SIZE


def is_quasi_static_thermo_state(y):
    return np.asarray(y).shape[0] == QS_STATE_SIZE


def unpack_state(y, p):
    y_arr = np.asarray(y)

    if is_dynamic_state(y_arr):
        (
            logR_core,
            v_core,
            logdR_burn,
            v_burn,
            logT_core_in,
            logT_burn_in,
            Ye_core_in,
            Ye_burn_in,
            Xsi_core,
            Xfe_core,
            Xco_core,
            Xni_core,
            Xco56_core,
            Xfe55_core,
            Xsi_burn,
            Xfe_burn,
            Xco_burn,
            Xni_burn,
            Xco56_burn,
            Xfe55_burn,
        ) = y_arr
        logR_core_c = np.clip(logR_core, np.log(p["R_floor"]), np.log(np.maximum(p["R_env_fixed"], p["R_floor"])))
        logdR_burn_c = np.clip(logdR_burn, np.log(p["dR_floor"]), np.log(np.maximum(p["R_env_fixed"], p["dR_floor"])))
        logT_floor = np.log(p["T_floor"])
        T_state_max = temperature_state_ceiling(p)
        if np.isfinite(T_state_max):
            logT_max = np.log(np.maximum(T_state_max, p["T_floor"]))
            logT_core_c = np.clip(logT_core_in, logT_floor, logT_max)
            logT_burn_c = np.clip(logT_burn_in, logT_floor, logT_max)
        else:
            logT_core_c = np.maximum(logT_core_in, logT_floor)
            logT_burn_c = np.maximum(logT_burn_in, logT_floor)
        R_core = np.maximum(np.exp(logR_core_c), p["R_floor"])
        dR_burn = np.maximum(np.exp(logdR_burn_c), p["dR_floor"])
        R_burn = R_core + dR_burn
        R_env = np.maximum(p["R_env_fixed"], R_burn + p["dR_floor"])
        T_core_state = clipped_temperature(np.exp(np.minimum(logT_core_c, np.log(np.finfo(float).max))), p)
        T_burn_state = clipped_temperature(np.exp(np.minimum(logT_burn_c, np.log(np.finfo(float).max))), p)
        v_core_state = v_core
        v_burn_state = v_burn
        rho_core_state = None
        rho_burn_state = None
        s_core_state = None
        s_burn_state = None
        Ye_core_raw = Ye_core_in
        Ye_burn_raw = Ye_burn_in
    elif is_quasi_static_thermo_state(y_arr):
        (
            logRho_core,
            logRho_burn,
            lnS_core,
            lnS_burn,
            Ye_core_in,
            Ye_burn_in,
            Xsi_core,
            Xfe_core,
            Xco_core,
            Xni_core,
            Xco56_core,
            Xfe55_core,
            Xsi_burn,
            Xfe_burn,
            Xco_burn,
            Xni_burn,
            Xco56_burn,
            Xfe55_burn,
        ) = y_arr

        rho_core_state = np.maximum(np.exp(logRho_core), p["rho_floor"])
        rho_burn_state = np.maximum(np.exp(logRho_burn), p["rho_floor"])
        R_core = core_radius_from_density(rho_core_state, p["M_core"], p)
        R_burn = burn_outer_radius_from_density(R_core, rho_burn_state, p["M_burn"], p)
        dR_burn = np.maximum(R_burn - R_core, p["dR_floor"])
        R_env = np.maximum(p["R_env_fixed"], R_burn + p["dR_floor"])
        s_core_state = np.maximum(np.exp(lnS_core), 1.0e-99)
        s_burn_state = np.maximum(np.exp(lnS_burn), 1.0e-99)
        T_core_state = None
        T_burn_state = None
        v_core_state = None
        v_burn_state = None
        Ye_core_raw = Ye_core_in
        Ye_burn_raw = Ye_burn_in
    else:
        raise ValueError(f"Unsupported state size: {y_arr.shape[0]}")

    Xsi_core_c, Xfe_core_c, Xco_core_c, Xni_core_c, Xco56_core_c, Xfe55_core_c, Xother_core = clip_species(
        Xsi_core, Xfe_core, Xco_core, Xni_core, Xco56_core, Xfe55_core
    )
    Xsi_burn_c, Xfe_burn_c, Xco_burn_c, Xni_burn_c, Xco56_burn_c, Xfe55_burn_c, Xother_burn = clip_species(
        Xsi_burn, Xfe_burn, Xco_burn, Xni_burn, Xco56_burn, Xfe55_burn
    )
    Ye_core_c = clipped_ye(Ye_core_raw, p)
    Ye_burn_c = clipped_ye(Ye_burn_raw, p)

    if s_core_state is not None:
        T_core_state = temperature_from_rho_entropy("core", rho_core_state, s_core_state, Xsi_core_c, Ye_core_c, p)
        T_burn_state = temperature_from_rho_entropy("burn", rho_burn_state, s_burn_state, Xsi_burn_c, Ye_burn_c, p)

    return {
        "R_core": R_core,
        "R_burn": R_burn,
        "R_env": R_env,
        "dR_burn": dR_burn,
        "dynamic_state": is_dynamic_state(y_arr),
        "quasi_static_thermo_state": is_quasi_static_thermo_state(y_arr),
        "v_core": v_core_state,
        "v_burn": v_burn_state,
        "rho_core_state": rho_core_state,
        "rho_burn_state": rho_burn_state,
        "s_core_state": s_core_state,
        "s_burn_state": s_burn_state,
        "T_core_state": T_core_state,
        "T_burn_state": T_burn_state,
        "Xsi_core": Xsi_core_c,
        "Xfe_core": Xfe_core_c,
        "Xco_core": Xco_core_c,
        "Xni_core": Xni_core_c,
        "Xco56_core": Xco56_core_c,
        "Xfe55_core": Xfe55_core_c,
        "Xother_core": Xother_core,
        "Ye_core": Ye_core_c,
        "Xige_core": Xige_total(Xfe_core_c, Xco_core_c, Xni_core_c, Xco56_core_c, Xfe55_core_c),
        "Xsi_burn": Xsi_burn_c,
        "Xfe_burn": Xfe_burn_c,
        "Xco_burn": Xco_burn_c,
        "Xni_burn": Xni_burn_c,
        "Xco56_burn": Xco56_burn_c,
        "Xfe55_burn": Xfe55_burn_c,
        "Xother_burn": Xother_burn,
        "Ye_burn": Ye_burn_c,
        "Xige_burn": Xige_total(Xfe_burn_c, Xco_burn_c, Xni_burn_c, Xco56_burn_c, Xfe55_burn_c),
    }


def zone_neutrino_luminosities(T, rho, Ye, eta_e, Xsi, Xfe, Xco, Xni, Xco56, Xfe55, A_other, M_zone, zone_th_factor, zone_ec_factor, zone_beta_factor, p):
    weak = get_weak_lookup(p)
    abar = mean_atomic_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, A_other, p)
    zbar = mean_charge(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Ye, A_other, p)
    eps_pair_E = epsilon_pair(T, rho, zone_th_factor, p, abar=abar, zbar=zbar)
    eps_photo_E = epsilon_photo(T, rho, eta_e, zone_th_factor, p, abar=abar, zbar=zbar)
    eps_plasma_E = epsilon_plasma(T, rho, eta_e, zone_th_factor, p, abar=abar, zbar=zbar)

    E_pair = mean_energy_pair_MeV(T, p)
    E_photo = mean_energy_photo_MeV(T, p)
    E_plasma = mean_energy_plasma_MeV(T, p)

    eps_pair_N = number_emissivity_from_energy(eps_pair_E, E_pair)
    eps_photo_N = number_emissivity_from_energy(eps_photo_E, E_photo)
    eps_plasma_N = number_emissivity_from_energy(eps_plasma_E, E_plasma)

    weak_ni56 = weak.query("ni56 co56   by positron emission and electron capture; LMP", rho, Ye, T)
    weak_co55 = weak.query("co55 fe55   by positron emission and electron capture; LMP", rho, Ye, T)

    r_ec_ni = zone_ec_factor * weak_ni56["lambda_forward"]
    r_beta_co56 = zone_beta_factor * weak_ni56["lambda_reverse"]
    r_ec_co55 = zone_ec_factor * weak_co55["lambda_forward"]
    r_beta_fe55 = zone_beta_factor * weak_co55["lambda_reverse"]

    eps_ec_N = (
        weak_number_emissivity(r_ec_ni, Xni, p["A_ni"])
        + weak_number_emissivity(r_ec_co55, Xco, p["A_co"])
    )
    eps_beta_N = (
        weak_number_emissivity(r_beta_co56, Xco56, p["A_co56"])
        + weak_number_emissivity(r_beta_fe55, Xfe55, p["A_fe55"])
    )

    eps_ec_E = (
        zone_ec_factor
        * weak_ni56["eps_forward_MeV_per_nucleus_s"] * np.clip(Xni, 0.0, 1.0) / p["A_ni"] / m_u
        + zone_ec_factor
        * weak_co55["eps_forward_MeV_per_nucleus_s"] * np.clip(Xco, 0.0, 1.0) / p["A_co"] / m_u
    ) * MEV_TO_ERG
    eps_beta_E = (
        zone_beta_factor
        * weak_ni56["eps_reverse_MeV_per_nucleus_s"] * np.clip(Xco56, 0.0, 1.0) / p["A_co56"] / m_u
        + zone_beta_factor
        * weak_co55["eps_reverse_MeV_per_nucleus_s"] * np.clip(Xfe55, 0.0, 1.0) / p["A_fe55"] / m_u
    ) * MEV_TO_ERG

    lam_ec = 0.5 * (r_ec_ni + r_ec_co55)
    lam_beta = 0.5 * (r_beta_co56 + r_beta_fe55)

    L_pair_E = M_zone * eps_pair_E
    L_photo_E = M_zone * eps_photo_E
    L_plasma_E = M_zone * eps_plasma_E
    L_ec_E = M_zone * eps_ec_E
    L_beta_E = M_zone * eps_beta_E

    L_pair_N = M_zone * eps_pair_N
    L_photo_N = M_zone * eps_photo_N
    L_plasma_N = M_zone * eps_plasma_N
    L_ec_N = M_zone * eps_ec_N
    L_beta_N = M_zone * eps_beta_N

    L_th_total_E = L_pair_E + L_photo_E + L_plasma_E
    L_th_total_N = L_pair_N + L_photo_N + L_plasma_N
    L_thermal_nue_E = p["thermal_nue_frac"] * L_th_total_E
    L_thermal_anue_E = p["thermal_anue_frac"] * L_th_total_E
    L_thermal_nue_N = p["thermal_nue_frac"] * L_th_total_N
    L_thermal_anue_N = p["thermal_anue_frac"] * L_th_total_N
    L_weak_nue_E = L_ec_E
    L_weak_anue_E = L_beta_E
    L_weak_nue_N = L_ec_N
    L_weak_anue_N = L_beta_N

    L_nue_E = L_thermal_nue_E + L_weak_nue_E
    L_anue_E = L_thermal_anue_E + L_weak_anue_E
    L_nue_N = L_thermal_nue_N + L_weak_nue_N
    L_anue_N = L_thermal_anue_N + L_weak_anue_N

    return {
        "lam_ec": lam_ec,
        "lam_beta": lam_beta,
        "r_ec_co55": r_ec_co55,
        "r_ec_ni56": r_ec_ni,
        "r_beta_fe55": r_beta_fe55,
        "r_beta_co56": r_beta_co56,
        "L_pair_E": L_pair_E,
        "L_photo_E": L_photo_E,
        "L_plasma_E": L_plasma_E,
        "L_ec_E": L_ec_E,
        "L_beta_E": L_beta_E,
        "L_pair_N": L_pair_N,
        "L_photo_N": L_photo_N,
        "L_plasma_N": L_plasma_N,
        "L_ec_N": L_ec_N,
        "L_beta_N": L_beta_N,
        "L_th_total_E": L_th_total_E,
        "L_th_total_N": L_th_total_N,
        "L_weak_total_E": L_ec_E + L_beta_E,
        "L_weak_total_N": L_ec_N + L_beta_N,
        "L_thermal_nue_E": L_thermal_nue_E,
        "L_thermal_anue_E": L_thermal_anue_E,
        "L_thermal_nue_N": L_thermal_nue_N,
        "L_thermal_anue_N": L_thermal_anue_N,
        "L_weak_nue_E": L_weak_nue_E,
        "L_weak_anue_E": L_weak_anue_E,
        "L_weak_nue_N": L_weak_nue_N,
        "L_weak_anue_N": L_weak_anue_N,
        "L_nue_E": L_nue_E,
        "L_anue_E": L_anue_E,
        "L_nue_N": L_nue_N,
        "L_anue_N": L_anue_N,
        "L_total_E": L_th_total_E + L_ec_E + L_beta_E,
        "L_total_N": L_th_total_N + L_ec_N + L_beta_N,
    }


def diagnostics(y, p):
    s = unpack_state(y, p)
    eos = get_eos_lookup(p)

    R_core = s["R_core"]
    R_burn = s["R_burn"]
    R_env = s["R_env"]
    R_mid_burn = shell_mid_radius(R_core, R_burn)

    M_enc_core = p["M_core"]
    M_enc_burn_mid = p["M_core"] + 0.5 * p["M_burn"]
    M_enc_burn_outer = p["M_core"] + p["M_burn"]

    mu_core = mean_molecular_weight(s["Xsi_core"], s["Xfe_core"], s["Xco_core"], s["Xni_core"], s["Xco56_core"], s["Xfe55_core"], s["Ye_core"], p["A_other_core"], p)
    mu_burn = mean_molecular_weight(s["Xsi_burn"], s["Xfe_burn"], s["Xco_burn"], s["Xni_burn"], s["Xco56_burn"], s["Xfe55_burn"], s["Ye_burn"], p["A_other_burn"], p)

    T_core = s["T_core_state"]
    T_burn = s["T_burn_state"]
    T_env = np.full_like(np.asarray(T_core), p["T_env_fixed"], dtype=float)
    route_core = approx21_route_rates(T_core, p)
    route_burn = approx21_route_rates(T_burn, p)

    if s["rho_core_state"] is None:
        rho_core = np.maximum(p["rho_floor"], 3.0 * p["M_core"] / (4.0 * np.pi * R_core**3))
        rho_burn = np.maximum(p["rho_floor"], 3.0 * p["M_burn"] / (4.0 * np.pi * (R_burn**3 - R_core**3)))
    else:
        rho_core = s["rho_core_state"]
        rho_burn = s["rho_burn_state"]
    rho_env = np.maximum(p["rho_floor"], 3.0 * p["M_env"] / (4.0 * np.pi * (R_env**3 - R_burn**3)))

    eos_core = eos.query("core", np.log10(rho_core), np.log10(T_core), s["Xsi_core"], s["Ye_core"])
    eos_burn = eos.query("burn", np.log10(rho_burn), np.log10(T_burn), s["Xsi_burn"], s["Ye_burn"])
    Pgas_core = np.exp(eos_core["lnPgas"])
    Pgas_burn = np.exp(eos_burn["lnPgas"])

    eps_nuc_core = epsilon_nuc(T_core, s["Xsi_core"], p["tau_core_ref"], p["burn_n_core"], 1.0, p)
    eps_nuc_burn = epsilon_nuc(T_burn, s["Xsi_burn"], p["tau_burn_ref"], p["burn_n_burn"], p["burn_zone_factor"], p)

    nu_core = zone_neutrino_luminosities(
        T_core, rho_core, s["Ye_core"], eos_core["eta"],
        s["Xsi_core"], s["Xfe_core"], s["Xco_core"], s["Xni_core"], s["Xco56_core"], s["Xfe55_core"], p["A_other_core"],
        p["M_core"], 1.0, 1.0, 1.0, p
    )
    nu_burn = zone_neutrino_luminosities(
        T_burn, rho_burn, s["Ye_burn"], eos_burn["eta"],
        s["Xsi_burn"], s["Xfe_burn"], s["Xco_burn"], s["Xni_burn"], s["Xco56_burn"], s["Xfe55_burn"], p["A_other_burn"],
        p["M_burn"], p["nu_factor_burn"], p["ec_factor_burn"], p["beta_factor_burn"], p
    )

    L_nuc_core = p["M_core"] * eps_nuc_core
    L_nuc_burn = p["M_burn"] * eps_nuc_burn
    L_cpl_cb = p["C_cpl_cb"] * (T_core - T_burn)
    L_cpl_be = p["C_cpl_be"] * np.maximum(T_burn - p["T_env_fixed"], 0.0)

    L_loss_core = nu_core["L_total_E"] + L_cpl_cb - L_nuc_core
    L_loss_burn = nu_burn["L_total_E"] + L_cpl_be - L_cpl_cb - L_nuc_burn

    if s["dynamic_state"]:
        dR_core_dt = s["v_core"]
        dR_burn_outer_dt = s["v_burn"]
        ddR_burn_dt = dR_burn_outer_dt - dR_core_dt
    else:
        dInvR_core = 10.0 * L_loss_core / (3.0 * G * M_enc_core**2)
        dInvR_burn = 10.0 * (L_loss_core + L_loss_burn) / (3.0 * G * M_enc_burn_outer**2)
        dR_core_dt = -R_core**2 * dInvR_core
        dR_burn_outer_dt = -R_burn**2 * dInvR_burn
        ddR_burn_dt = dR_burn_outer_dt - dR_core_dt

    tau_dyn_core = 1.0 / np.sqrt(G * rho_core)
    tau_dyn_burn = 1.0 / np.sqrt(G * rho_burn)

    W_core = (3.0 / 5.0) * G * p["M_core"]**2 / R_core
    W_burn = (3.0 / 5.0) * G * M_enc_burn_outer**2 / R_burn
    tau_nu_core = W_core / np.maximum(nu_core["L_total_E"], 1.0e-99)
    tau_nu_burn = W_burn / np.maximum(nu_burn["L_total_E"], 1.0e-99)

    burn_rate_core = (
        route_core["si_scale"]
        * s["Xsi_core"]
        / tau_burn(T_core, p["tau_core_ref"], p["burn_n_core"], p)
    )
    burn_rate_burn = (
        p["shell_mix_factor"]
        * route_burn["si_scale"]
        * s["Xsi_burn"]
        / tau_burn(T_burn, p["tau_burn_ref"], p["burn_n_burn"], p)
    )
    lam_fe_core = route_core["fe_scale"] / tau_burn(T_core, p["tau_core_ref"], p["burn_n_core"], p)
    lam_co_core = route_core["co_scale"] / tau_burn(T_core, p["tau_core_ref"], p["burn_n_core"], p)
    lam_fe_burn = route_burn["fe_scale"] / tau_burn(T_burn, p["tau_burn_ref"], p["burn_n_burn"], p)
    lam_co_burn = route_burn["co_scale"] / tau_burn(T_burn, p["tau_burn_ref"], p["burn_n_burn"], p)

    dXfe_core_dt = burn_rate_core - lam_fe_core * s["Xfe_core"]
    dXco_core_dt = (
        lam_fe_core * s["Xfe_core"]
        - lam_co_core * s["Xco_core"]
        - nu_core["r_ec_co55"] * s["Xco_core"]
        + nu_core["r_beta_fe55"] * s["Xfe55_core"]
    )
    dXni_core_dt = (
        lam_co_core * s["Xco_core"]
        - nu_core["r_ec_ni56"] * s["Xni_core"]
        + nu_core["r_beta_co56"] * s["Xco56_core"]
    )
    dXco56_core_dt = nu_core["r_ec_ni56"] * s["Xni_core"] - nu_core["r_beta_co56"] * s["Xco56_core"]
    dXfe55_core_dt = nu_core["r_ec_co55"] * s["Xco_core"] - nu_core["r_beta_fe55"] * s["Xfe55_core"]

    dXfe_burn_dt = burn_rate_burn - lam_fe_burn * s["Xfe_burn"]
    dXco_burn_dt = (
        lam_fe_burn * s["Xfe_burn"]
        - lam_co_burn * s["Xco_burn"]
        - nu_burn["r_ec_co55"] * s["Xco_burn"]
        + nu_burn["r_beta_fe55"] * s["Xfe55_burn"]
    )
    dXni_burn_dt = (
        lam_co_burn * s["Xco_burn"]
        - nu_burn["r_ec_ni56"] * s["Xni_burn"]
        + nu_burn["r_beta_co56"] * s["Xco56_burn"]
    )
    dXco56_burn_dt = nu_burn["r_ec_ni56"] * s["Xni_burn"] - nu_burn["r_beta_co56"] * s["Xco56_burn"]
    dXfe55_burn_dt = nu_burn["r_ec_co55"] * s["Xco_burn"] - nu_burn["r_beta_fe55"] * s["Xfe55_burn"]

    dYe_core_dt = (
        -nu_core["r_ec_ni56"] * s["Xni_core"] / p["A_ni"]
        - nu_core["r_ec_co55"] * s["Xco_core"] / p["A_co"]
        + nu_core["r_beta_co56"] * s["Xco56_core"] / p["A_co56"]
        + nu_core["r_beta_fe55"] * s["Xfe55_core"] / p["A_fe55"]
    )
    dYe_burn_dt = (
        -nu_burn["r_ec_ni56"] * s["Xni_burn"] / p["A_ni"]
        - nu_burn["r_ec_co55"] * s["Xco_burn"] / p["A_co"]
        + nu_burn["r_beta_co56"] * s["Xco56_burn"] / p["A_co56"]
        + nu_burn["r_beta_fe55"] * s["Xfe55_burn"] / p["A_fe55"]
    )

    tau_R_core = np.maximum(R_core / np.maximum(np.abs(dR_core_dt), 1.0e-99), 1.0e-99)
    tau_R_burn = np.maximum(R_burn / np.maximum(np.abs(dR_burn_outer_dt), 1.0e-99), 1.0e-99)
    tau_ye_core = np.maximum(s["Ye_core"] / np.maximum(np.abs(dYe_core_dt), 1.0e-99), 1.0e-99)
    tau_ye_burn = np.maximum(s["Ye_burn"] / np.maximum(np.abs(dYe_burn_dt), 1.0e-99), 1.0e-99)

    # A minimal hydrostatic-balance diagnostic using zone-to-zone pressure differences.
    # This is only a proxy because the model is not fully radial, but it is useful
    # for identifying when the quasi-static virial closure starts to fail.
    dR_core_hse = np.maximum(R_mid_burn - R_core, p["dR_floor"])
    dPdr_core = (Pgas_burn - Pgas_core) / dR_core_hse
    a_press_core = -dPdr_core / np.maximum(rho_core, p["rho_floor"])
    a_grav_core = G * M_enc_core / np.maximum(R_core**2, p["R_floor"]**2)
    a_res_core = a_press_core - a_grav_core
    chi_HSE_core = np.abs(a_res_core) / np.maximum(np.abs(a_grav_core), p["hse_floor"])

    mu_env = mean_molecular_weight(
        s["Xsi_burn"], s["Xfe_burn"], s["Xco_burn"], s["Xni_burn"], s["Xco56_burn"], s["Xfe55_burn"],
        s["Ye_burn"], p["A_other_burn"], p
    )
    Pgas_env = np.maximum(
        rho_env * k_B * p["T_env_fixed"] / np.maximum(mu_env * m_u, 1.0e-99),
        p["hse_floor"],
    )
    dR_burn_hse = np.maximum(R_env - R_mid_burn, p["dR_floor"])
    dPdr_burn = (Pgas_env - Pgas_burn) / dR_burn_hse
    a_press_burn = -dPdr_burn / np.maximum(rho_burn, p["rho_floor"])
    a_grav_burn = G * M_enc_burn_outer / np.maximum(R_burn**2, p["R_floor"]**2)
    a_res_burn = a_press_burn - a_grav_burn
    chi_HSE_burn = np.abs(a_res_burn) / np.maximum(np.abs(a_grav_burn), p["hse_floor"])

    gamma1_minus_4third_core = eos_core["gamma1"] - 4.0 / 3.0
    gamma1_minus_4third_burn = eos_burn["gamma1"] - 4.0 / 3.0
    tau_R_over_tau_dyn_core = tau_R_core / np.maximum(tau_dyn_core, 1.0e-99)
    tau_R_over_tau_dyn_burn = tau_R_burn / np.maximum(tau_dyn_burn, 1.0e-99)
    tau_ye_over_tau_dyn_core = tau_ye_core / np.maximum(tau_dyn_core, 1.0e-99)
    tau_ye_over_tau_dyn_burn = tau_ye_burn / np.maximum(tau_dyn_burn, 1.0e-99)
    tau_nu_over_tau_dyn_core = tau_nu_core / np.maximum(tau_dyn_core, 1.0e-99)
    tau_nu_over_tau_dyn_burn = tau_nu_burn / np.maximum(tau_dyn_burn, 1.0e-99)

    return {
        **s,
        **{f"{k}_core": v for k, v in nu_core.items()},
        **{f"{k}_burn": v for k, v in nu_burn.items()},
        "mu_core": mu_core,
        "mu_burn": mu_burn,
        "T_core": T_core,
        "T_burn": T_burn,
        "T_env": T_env,
        "rho_core": rho_core,
        "rho_burn": rho_burn,
        "rho_env": rho_env,
        "Pgas_core": Pgas_core,
        "Pgas_burn": Pgas_burn,
        "e_core": np.exp(eos_core["lnE"]),
        "e_burn": np.exp(eos_burn["lnE"]),
        "s_core": np.exp(eos_core["lnS"]),
        "s_burn": np.exp(eos_burn["lnS"]),
        "cv_core": eos_core["Cv"],
        "cv_burn": eos_burn["Cv"],
        "gamma1_core": eos_core["gamma1"],
        "gamma1_burn": eos_burn["gamma1"],
        "eta_e_core": eos_core["eta"],
        "eta_e_burn": eos_burn["eta"],
        "eps_nuc_core": eps_nuc_core,
        "eps_nuc_burn": eps_nuc_burn,
        "route_si_scale_core": route_core["si_scale"],
        "route_fe_scale_core": route_core["fe_scale"],
        "route_co_scale_core": route_core["co_scale"],
        "route_si_scale_burn": route_burn["si_scale"],
        "route_fe_scale_burn": route_burn["fe_scale"],
        "route_co_scale_burn": route_burn["co_scale"],
        "L_nuc_core": L_nuc_core,
        "L_nuc_burn": L_nuc_burn,
        "L_cpl_cb": L_cpl_cb,
        "L_cpl_be": L_cpl_be,
        "L_loss_core": L_loss_core,
        "L_loss_burn": L_loss_burn,
        "dR_core_dt": dR_core_dt,
        "dR_burn_outer_dt": dR_burn_outer_dt,
        "ddR_burn_dt": ddR_burn_dt,
        "tau_dyn_core": tau_dyn_core,
        "tau_dyn_burn": tau_dyn_burn,
        "tau_nu_core": tau_nu_core,
        "tau_nu_burn": tau_nu_burn,
        "dYe_core_dt": dYe_core_dt,
        "dYe_burn_dt": dYe_burn_dt,
        "tau_R_core": tau_R_core,
        "tau_R_burn": tau_R_burn,
        "tau_ye_core": tau_ye_core,
        "tau_ye_burn": tau_ye_burn,
        "chi_HSE_core": chi_HSE_core,
        "chi_HSE_burn": chi_HSE_burn,
        "a_press_core": a_press_core,
        "a_grav_core": a_grav_core,
        "a_res_core": a_res_core,
        "a_press_burn": a_press_burn,
        "a_grav_burn": a_grav_burn,
        "a_res_burn": a_res_burn,
        "Pgas_env": Pgas_env,
        "gamma1_minus_4third_core": gamma1_minus_4third_core,
        "gamma1_minus_4third_burn": gamma1_minus_4third_burn,
        "tau_R_over_tau_dyn_core": tau_R_over_tau_dyn_core,
        "tau_R_over_tau_dyn_burn": tau_R_over_tau_dyn_burn,
        "tau_ye_over_tau_dyn_core": tau_ye_over_tau_dyn_core,
        "tau_ye_over_tau_dyn_burn": tau_ye_over_tau_dyn_burn,
        "tau_nu_over_tau_dyn_core": tau_nu_over_tau_dyn_core,
        "tau_nu_over_tau_dyn_burn": tau_nu_over_tau_dyn_burn,
    }


def rhs(t, y, p):
    d = diagnostics(y, p)

    burn_rate_core = (
        d["route_si_scale_core"]
        * d["Xsi_core"]
        / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    )
    burn_rate_burn = (
        p["shell_mix_factor"]
        * d["route_si_scale_burn"]
        * d["Xsi_burn"]
        / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)
    )

    # MESA approx21-inspired strong routes:
    #   Si28 --(alpha/proton link)--> Fe-group proxy
    #   Fe proxy --(fe52(a,p)co55)--> Co55 --(co55(p,g)ni56)--> Ni56
    lam_fe_core = d["route_fe_scale_core"] / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    lam_co_core = d["route_co_scale_core"] / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    lam_fe_burn = d["route_fe_scale_burn"] / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)
    lam_co_burn = d["route_co_scale_burn"] / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)

    shell_volume = 4.0 * np.pi / 3.0 * np.maximum(d["R_burn"]**3 - d["R_core"]**3, p["dR_floor"]**3)
    shell_dVdt = 4.0 * np.pi * (
        d["R_burn"]**2 * d["dR_burn_outer_dt"] - d["R_core"]**2 * d["dR_core_dt"]
    )
    dlogrho_core_dt = -3.0 * d["dR_core_dt"] / np.maximum(d["R_core"], p["R_floor"])
    dlogrho_burn_dt = -shell_dVdt / np.maximum(shell_volume, 1.0e-99)

    ds_core_dt = (d["L_nuc_core"] - d["L_total_E_core"] - d["L_cpl_cb"]) / np.maximum(p["M_core"] * d["T_core"], 1.0e-99)
    ds_burn_dt = (d["L_nuc_burn"] - d["L_total_E_burn"] + d["L_cpl_cb"] - d["L_cpl_be"]) / np.maximum(p["M_burn"] * d["T_burn"], 1.0e-99)
    dlns_core_dt = ds_core_dt / np.maximum(d["s_core"], 1.0e-99)
    dlns_burn_dt = ds_burn_dt / np.maximum(d["s_burn"], 1.0e-99)

    dYe_core_dt = d["dYe_core_dt"]
    dYe_burn_dt = d["dYe_burn_dt"]
    if d["Ye_core"] <= p["Ye_floor"] and dYe_core_dt < 0.0:
        dYe_core_dt = 0.0
    if d["Ye_core"] >= p["Ye_ceiling"] and dYe_core_dt > 0.0:
        dYe_core_dt = 0.0
    if d["Ye_burn"] <= p["Ye_floor"] and dYe_burn_dt < 0.0:
        dYe_burn_dt = 0.0
    if d["Ye_burn"] >= p["Ye_ceiling"] and dYe_burn_dt > 0.0:
        dYe_burn_dt = 0.0

    dXsi_core_dt = -burn_rate_core
    dXfe_core_dt = burn_rate_core - lam_fe_core * d["Xfe_core"]
    dXco_core_dt = (
        lam_fe_core * d["Xfe_core"]
        - lam_co_core * d["Xco_core"]
        - d["r_ec_co55_core"] * d["Xco_core"]
        + d["r_beta_fe55_core"] * d["Xfe55_core"]
    )
    dXni_core_dt = (
        lam_co_core * d["Xco_core"]
        - d["r_ec_ni56_core"] * d["Xni_core"]
        + d["r_beta_co56_core"] * d["Xco56_core"]
    )
    dXco56_core_dt = d["r_ec_ni56_core"] * d["Xni_core"] - d["r_beta_co56_core"] * d["Xco56_core"]
    dXfe55_core_dt = d["r_ec_co55_core"] * d["Xco_core"] - d["r_beta_fe55_core"] * d["Xfe55_core"]

    dXsi_burn_dt = -burn_rate_burn
    dXfe_burn_dt = burn_rate_burn - lam_fe_burn * d["Xfe_burn"]
    dXco_burn_dt = (
        lam_fe_burn * d["Xfe_burn"]
        - lam_co_burn * d["Xco_burn"]
        - d["r_ec_co55_burn"] * d["Xco_burn"]
        + d["r_beta_fe55_burn"] * d["Xfe55_burn"]
    )
    dXni_burn_dt = (
        lam_co_burn * d["Xco_burn"]
        - d["r_ec_ni56_burn"] * d["Xni_burn"]
        + d["r_beta_co56_burn"] * d["Xco56_burn"]
    )
    dXco56_burn_dt = d["r_ec_ni56_burn"] * d["Xni_burn"] - d["r_beta_co56_burn"] * d["Xco56_burn"]
    dXfe55_burn_dt = d["r_ec_co55_burn"] * d["Xco_burn"] - d["r_beta_fe55_burn"] * d["Xfe55_burn"]

    return [
        dlogrho_core_dt,
        dlogrho_burn_dt,
        dlns_core_dt,
        dlns_burn_dt,
        dYe_core_dt,
        dYe_burn_dt,
        dXsi_core_dt,
        dXfe_core_dt,
        dXco_core_dt,
        dXni_core_dt,
        dXco56_core_dt,
        dXfe55_core_dt,
        dXsi_burn_dt,
        dXfe_burn_dt,
        dXco_burn_dt,
        dXni_burn_dt,
        dXco56_burn_dt,
        dXfe55_burn_dt,
    ]


def dynamic_rhs(t, y, p):
    d = diagnostics(y, p)
    raw_logT_floor = np.log(p["T_floor"])
    raw_T_state_max = temperature_state_ceiling(p)
    raw_logT_state_max = np.log(np.maximum(raw_T_state_max, p["T_floor"])) if np.isfinite(raw_T_state_max) else np.inf

    shell_volume = 4.0 * np.pi / 3.0 * np.maximum(d["R_burn"]**3 - d["R_core"]**3, p["dR_floor"]**3)
    shell_dVdt = 4.0 * np.pi * (d["R_burn"]**2 * d["v_burn"] - d["R_core"]**2 * d["v_core"])
    div_core = 3.0 * d["v_core"] / np.maximum(d["R_core"], p["R_floor"])
    div_burn = shell_dVdt / np.maximum(shell_volume, 1.0e-99)

    heat_core = (d["L_nuc_core"] - d["L_total_E_core"] - d["L_cpl_cb"]) / np.maximum(p["M_core"] * d["cv_core"], 1.0e-99)
    heat_burn = (d["L_nuc_burn"] - d["L_total_E_burn"] + d["L_cpl_cb"] - d["L_cpl_be"]) / np.maximum(p["M_burn"] * d["cv_burn"], 1.0e-99)

    compress_core = -(d["Pgas_core"] / np.maximum(d["rho_core"], p["rho_floor"])) * div_core / np.maximum(d["cv_core"], 1.0e-99)
    compress_burn = -(d["Pgas_burn"] / np.maximum(d["rho_burn"], p["rho_floor"])) * div_burn / np.maximum(d["cv_burn"], 1.0e-99)

    dT_core_dt = compress_core + heat_core
    dT_burn_dt = compress_burn + heat_burn

    if y[4] <= raw_logT_floor and dT_core_dt < 0.0:
        dT_core_dt = 0.0
    if y[5] <= raw_logT_floor and dT_burn_dt < 0.0:
        dT_burn_dt = 0.0
    if np.isfinite(raw_logT_state_max) and y[4] >= raw_logT_state_max and dT_core_dt > 0.0:
        dT_core_dt = 0.0
    if np.isfinite(raw_logT_state_max) and y[5] >= raw_logT_state_max and dT_burn_dt > 0.0:
        dT_burn_dt = 0.0

    burn_rate_core = (
        d["route_si_scale_core"]
        * d["Xsi_core"]
        / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    )
    burn_rate_burn = (
        p["shell_mix_factor"]
        * d["route_si_scale_burn"]
        * d["Xsi_burn"]
        / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)
    )
    lam_fe_core = d["route_fe_scale_core"] / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    lam_co_core = d["route_co_scale_core"] / tau_burn(d["T_core"], p["tau_core_ref"], p["burn_n_core"], p)
    lam_fe_burn = d["route_fe_scale_burn"] / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)
    lam_co_burn = d["route_co_scale_burn"] / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)

    dXsi_core_dt = -burn_rate_core
    dXfe_core_dt = burn_rate_core - lam_fe_core * d["Xfe_core"]
    dXco_core_dt = (
        lam_fe_core * d["Xfe_core"]
        - lam_co_core * d["Xco_core"]
        - d["r_ec_co55_core"] * d["Xco_core"]
        + d["r_beta_fe55_core"] * d["Xfe55_core"]
    )
    dXni_core_dt = (
        lam_co_core * d["Xco_core"]
        - d["r_ec_ni56_core"] * d["Xni_core"]
        + d["r_beta_co56_core"] * d["Xco56_core"]
    )
    dXco56_core_dt = d["r_ec_ni56_core"] * d["Xni_core"] - d["r_beta_co56_core"] * d["Xco56_core"]
    dXfe55_core_dt = d["r_ec_co55_core"] * d["Xco_core"] - d["r_beta_fe55_core"] * d["Xfe55_core"]

    dXsi_burn_dt = -burn_rate_burn
    dXfe_burn_dt = burn_rate_burn - lam_fe_burn * d["Xfe_burn"]
    dXco_burn_dt = (
        lam_fe_burn * d["Xfe_burn"]
        - lam_co_burn * d["Xco_burn"]
        - d["r_ec_co55_burn"] * d["Xco_burn"]
        + d["r_beta_fe55_burn"] * d["Xfe55_burn"]
    )
    dXni_burn_dt = (
        lam_co_burn * d["Xco_burn"]
        - d["r_ec_ni56_burn"] * d["Xni_burn"]
        + d["r_beta_co56_burn"] * d["Xco56_burn"]
    )
    dXco56_burn_dt = d["r_ec_ni56_burn"] * d["Xni_burn"] - d["r_beta_co56_burn"] * d["Xco56_burn"]
    dXfe55_burn_dt = d["r_ec_co55_burn"] * d["Xco_burn"] - d["r_beta_fe55_burn"] * d["Xfe55_burn"]

    dYe_core_dt = d["dYe_core_dt"]
    dYe_burn_dt = d["dYe_burn_dt"]
    if d["Ye_core"] <= p["Ye_floor"] and dYe_core_dt < 0.0:
        dYe_core_dt = 0.0
    if d["Ye_core"] >= p["Ye_ceiling"] and dYe_core_dt > 0.0:
        dYe_core_dt = 0.0
    if d["Ye_burn"] <= p["Ye_floor"] and dYe_burn_dt < 0.0:
        dYe_burn_dt = 0.0
    if d["Ye_burn"] >= p["Ye_ceiling"] and dYe_burn_dt > 0.0:
        dYe_burn_dt = 0.0

    dlogR_core_dt = d["v_core"] / np.maximum(d["R_core"], p["R_floor"])
    dlogdR_burn_dt = (d["v_burn"] - d["v_core"]) / np.maximum(d["dR_burn"], p["dR_floor"])
    dlogT_core_dt = dT_core_dt / np.maximum(d["T_core"], p["T_floor"])
    dlogT_burn_dt = dT_burn_dt / np.maximum(d["T_burn"], p["T_floor"])

    return [
        dlogR_core_dt,
        d["a_res_core"],
        dlogdR_burn_dt,
        d["a_res_burn"],
        dlogT_core_dt,
        dlogT_burn_dt,
        dYe_core_dt,
        dYe_burn_dt,
        dXsi_core_dt,
        dXfe_core_dt,
        dXco_core_dt,
        dXni_core_dt,
        dXco56_core_dt,
        dXfe55_core_dt,
        dXsi_burn_dt,
        dXfe_burn_dt,
        dXco_burn_dt,
        dXni_burn_dt,
        dXco56_burn_dt,
        dXfe55_burn_dt,
    ]


def _resolve_core_initial_thermo(init, p, Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Xother):
    Ye_guess = float(clipped_ye(init.get("Ye_core_init", ye_from_composition(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Xother, p)), p))
    rho = init.get("rho_core_init")
    s_val = init.get("s_core_init")
    T_in = init.get("T_core")

    if rho is None:
        if T_in is None:
            raise ValueError("Core initial condition requires rho_core_init or T_core.")
        mu = mean_molecular_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Ye_guess, p["A_other_core"], p)
        R_core = 1.0 / invR_from_T(T_in, p["M_core"], mu, p["virial_alpha_core"])
        rho = 3.0 * p["M_core"] / (4.0 * np.pi * R_core**3)
    rho = float(max(rho, p["rho_floor"]))

    if s_val is None:
        if T_in is None:
            T_in = temperature_from_rho_entropy("core", rho, 1.0e8, Xsi, Ye_guess, p)
        s_val = zone_entropy_from_eos("core", rho, T_in, Xsi, Ye_guess, p)

    return rho, float(max(s_val, 1.0e-99)), Ye_guess


def _resolve_burn_initial_thermo(init, p, R_core, Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Xother):
    Ye_guess = float(clipped_ye(init.get("Ye_burn_init", ye_from_composition(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Xother, p)), p))
    rho = init.get("rho_burn_init")
    s_val = init.get("s_burn_init")
    T_in = init.get("T_burn")

    if rho is None:
        if T_in is None:
            raise ValueError("Burn-shell initial condition requires rho_burn_init or T_burn.")
        mu = mean_molecular_weight(Xsi, Xfe, Xco, Xni, Xco56, Xfe55, Ye_guess, p["A_other_burn"], p)
        R_burn = 1.0 / invR_from_T(T_in, p["M_core"] + 0.5 * p["M_burn"], mu, p["virial_alpha_burn"])
        rho = 3.0 * p["M_burn"] / (4.0 * np.pi * np.maximum(R_burn**3 - R_core**3, p["dR_floor"]**3))
    rho = float(max(rho, p["rho_floor"]))

    if s_val is None:
        if T_in is None:
            T_in = temperature_from_rho_entropy("burn", rho, 1.0e8, Xsi, Ye_guess, p)
        s_val = zone_entropy_from_eos("burn", rho, T_in, Xsi, Ye_guess, p)

    return rho, float(max(s_val, 1.0e-99)), Ye_guess


def build_initial_state(p, init):
    Xsi_core_0, Xfe_core_0, Xco_core_0, Xni_core_0, Xco56_core_0, Xfe55_core_0, Xother_core_0 = clip_species(
        init["Xsi_core"], init["Xfe_core"], init["Xco_core"], init["Xni_core"], init["Xco56_core"], init["Xfe55_core"]
    )
    Xsi_burn_0, Xfe_burn_0, Xco_burn_0, Xni_burn_0, Xco56_burn_0, Xfe55_burn_0, Xother_burn_0 = clip_species(
        init["Xsi_burn"], init["Xfe_burn"], init["Xco_burn"], init["Xni_burn"], init["Xco56_burn"], init["Xfe55_burn"]
    )
    rho_core_0, s_core_0, Ye_core_0 = _resolve_core_initial_thermo(
        init, p, Xsi_core_0, Xfe_core_0, Xco_core_0, Xni_core_0, Xco56_core_0, Xfe55_core_0, Xother_core_0
    )
    R_core_0 = core_radius_from_density(rho_core_0, p["M_core"], p)
    rho_burn_0, s_burn_0, Ye_burn_0 = _resolve_burn_initial_thermo(
        init, p, R_core_0, Xsi_burn_0, Xfe_burn_0, Xco_burn_0, Xni_burn_0, Xco56_burn_0, Xfe55_burn_0, Xother_burn_0
    )
    R_burn_0 = burn_outer_radius_from_density(R_core_0, rho_burn_0, p["M_burn"], p)
    if not (R_core_0 < R_burn_0 < p["R_env_fixed"]):
        raise RuntimeError("Initial radii are not properly ordered.")
    return np.array([
        np.log(rho_core_0),
        np.log(rho_burn_0),
        np.log(s_core_0),
        np.log(s_burn_0),
        Ye_core_0,
        Ye_burn_0,
        Xsi_core_0,
        Xfe_core_0,
        Xco_core_0,
        Xni_core_0,
        Xco56_core_0,
        Xfe55_core_0,
        Xsi_burn_0,
        Xfe_burn_0,
        Xco_burn_0,
        Xni_burn_0,
        Xco56_burn_0,
        Xfe55_burn_0,
    ], dtype=float)


def build_dynamic_initial_state_from_init(p, init):
    qs_state = build_initial_state(p, init)
    d = diagnostics(qs_state, p)
    velocity_mode = p.get("dynamic_velocity_init", "inherit")
    if velocity_mode == "zero":
        v_core_0 = 0.0
        v_burn_0 = 0.0
    else:
        v_core_0 = d["dR_core_dt"]
        v_burn_0 = d["dR_core_dt"] + d["ddR_burn_dt"]
    return np.array([
        np.log(d["R_core"]),
        v_core_0,
        np.log(d["dR_burn"]),
        v_burn_0,
        np.log(d["T_core"]),
        np.log(d["T_burn"]),
        d["Ye_core"],
        d["Ye_burn"],
        d["Xsi_core"],
        d["Xfe_core"],
        d["Xco_core"],
        d["Xni_core"],
        d["Xco56_core"],
        d["Xfe55_core"],
        d["Xsi_burn"],
        d["Xfe_burn"],
        d["Xco_burn"],
        d["Xni_burn"],
        d["Xco56_burn"],
        d["Xfe55_burn"],
    ], dtype=float)


def build_dynamic_initial_state_from_qs(y_qs, p):
    d = diagnostics(y_qs, p)
    velocity_mode = p.get("dynamic_velocity_init", "inherit")
    if velocity_mode == "zero":
        v_core_0 = 0.0
        v_burn_0 = 0.0
    else:
        v_core_0 = d["dR_core_dt"]
        v_burn_0 = d["dR_core_dt"] + d["ddR_burn_dt"]
    return np.array([
        np.log(d["R_core"]),
        v_core_0,
        np.log(d["dR_burn"]),
        v_burn_0,
        np.log(d["T_core"]),
        np.log(d["T_burn"]),
        d["Ye_core"],
        d["Ye_burn"],
        d["Xsi_core"],
        d["Xfe_core"],
        d["Xco_core"],
        d["Xni_core"],
        d["Xco56_core"],
        d["Xfe55_core"],
        d["Xsi_burn"],
        d["Xfe_burn"],
        d["Xco_burn"],
        d["Xni_burn"],
        d["Xco56_burn"],
        d["Xfe55_burn"],
    ], dtype=float)


def convert_qs_trajectory_to_dynamic_like(y_qs_matrix, p):
    cols = []
    for i in range(y_qs_matrix.shape[1]):
        cols.append(build_dynamic_initial_state_from_qs(y_qs_matrix[:, i], p))
    return np.column_stack(cols) if cols else np.empty((DYN_STATE_SIZE, 0))


def solve_quasi_static_branch(p, init, t0=t_start, t1=t_end, y_init=None):
    qs_method = get_ivp_method(p, "qs_ivp_method", "Radau")
    def core_timescale_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_nu_core"] - p["tau_nu_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    def quasistatic_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_R_core"] - p["tau_R_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    def gamma1_event(t, y):
        d = diagnostics(y, p)
        return float(d["gamma1_core"] - p["gamma1_floor"])

    def ye_timescale_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_ye_core"] - p["tau_ye_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    def fuel_finish_event(t, y):
        d = diagnostics(y, p)
        return float(d["Xsi_core"] - p["Xsi_finish"])

    def ceiling_event(t, y):
        d = diagnostics(y, p)
        return float(d["T_core"] - p["T_ceiling"])

    def dynamic_switch_tauR_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_R_over_tau_dyn_core"] - p["dynamic_switch_tauR_ratio"])

    def dynamic_switch_chi_event(t, y):
        d = diagnostics(y, p)
        return float(d["chi_HSE_core"] - p["dynamic_switch_chi_hse"])

    def dynamic_switch_gamma_event(t, y):
        d = diagnostics(y, p)
        return float(d["gamma1_core"] - p["dynamic_switch_gamma1"])

    core_timescale_event.terminal = True
    core_timescale_event.direction = -1
    quasistatic_event.terminal = True
    quasistatic_event.direction = -1
    gamma1_event.terminal = True
    gamma1_event.direction = -1
    ye_timescale_event.terminal = True
    ye_timescale_event.direction = -1
    fuel_finish_event.terminal = True
    fuel_finish_event.direction = -1
    ceiling_event.terminal = True
    ceiling_event.direction = 1
    dynamic_switch_tauR_event.terminal = True
    dynamic_switch_tauR_event.direction = -1
    dynamic_switch_chi_event.terminal = True
    dynamic_switch_chi_event.direction = 1
    dynamic_switch_gamma_event.terminal = True
    dynamic_switch_gamma_event.direction = -1

    if y_init is None:
        y_init = build_initial_state(p, init)
    events = []
    event_names = []
    if p.get("enable_timescale_event", True):
        events.append(core_timescale_event)
        event_names.append("tau_nu/tau_dyn trigger")
    if p.get("enable_quasistatic_event", True):
        events.append(quasistatic_event)
        event_names.append("quasi-static breakdown trigger")
    if p.get("enable_gamma1_event", True):
        events.append(gamma1_event)
        event_names.append("gamma1 stability trigger")
    if p.get("enable_ye_timescale_event", True):
        events.append(ye_timescale_event)
        event_names.append("Ye timescale trigger")
    if p.get("enable_fuel_finish_event", False):
        events.append(fuel_finish_event)
        event_names.append("Xsi core finish trigger")
    if p.get("enable_ceiling_event", True):
        events.append(ceiling_event)
        event_names.append("temperature ceiling safety")
    if p.get("solver_mode", "quasi_static") == "dynamic_switch":
        events.append(dynamic_switch_tauR_event)
        event_names.append("dynamic switch tauR trigger")
        events.append(dynamic_switch_chi_event)
        event_names.append("dynamic switch chiHSE trigger")
        events.append(dynamic_switch_gamma_event)
        event_names.append("dynamic switch gamma1 trigger")

    sol_pre = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(t0, t1),
        y0=y_init,
        method=qs_method,
        dense_output=True,
        events=events if events else None,
        rtol=p["qs_rtol"],
        atol=qs_atol_vector(p),
        max_step=1800.0,
    )
    if not sol_pre.success:
        raise RuntimeError(sol_pre.message)

    t_fin, t_fin_mode = earliest_event_hit(sol_pre, event_names)
    if t_fin is None:
        t_fin = float(sol_pre.t[-1])
        t_fin_mode = "provisional end time"
    ceiling_reached = (t_fin_mode == "temperature ceiling safety")

    sol_active = sol_pre
    t_refine_start = None
    if p.get("enable_event_refine", True) and t_fin_mode != "provisional end time":
        t_refine_start = max(t0, t_fin - p["qs_refine_window"])
        if t_refine_start < t_fin:
            y_refine_start = sol_pre.sol(t_refine_start)
            sol_ref = solve_ivp(
                fun=lambda t, y: rhs(t, y, p),
                t_span=(t_refine_start, t_fin),
                y0=y_refine_start,
                method=qs_method,
                dense_output=True,
                events=events if events else None,
                rtol=p["qs_refine_rtol"],
                atol=qs_atol_vector(p),
                max_step=p["qs_refine_max_step"],
            )
            if sol_ref.success:
                t_ref_hit, t_ref_mode = earliest_event_hit(sol_ref, event_names)
                if t_ref_hit is not None:
                    t_fin = t_ref_hit
                    t_fin_mode = t_ref_mode
                    ceiling_reached = (t_fin_mode == "temperature ceiling safety")
                sol_active = sol_ref

    t_model = build_sample_times(t_start, t_fin, p)
    if sol_active is sol_pre or t_refine_start is None:
        y_model = sol_pre.sol(t_model)
    else:
        t_model_pre = t_model[t_model < t_refine_start]
        t_model_tail = t_model[t_model >= t_refine_start]
        y_pre = sol_pre.sol(t_model_pre) if t_model_pre.size else np.empty((QS_STATE_SIZE, 0))
        y_tail = sol_active.sol(t_model_tail) if t_model_tail.size else np.empty((QS_STATE_SIZE, 0))
        y_model = np.concatenate([y_pre, y_tail], axis=1)

    return {
        "sol_pre": sol_pre,
        "sol_pre_active": sol_active,
        "t_fin": float(t_fin),
        "t_fin_mode": t_fin_mode,
        "ceiling_reached": ceiling_reached,
        "t_model": t_model,
        "y_model": y_model,
        "y_fin": sol_active.sol(t_fin),
    }


def build_sample_times(t0, t_fin, p=None):
    p = {} if p is None else p
    pre_linear_end = max(t_fin - 2.0 * 86400.0, t0)
    t_linear = np.linspace(t0, pre_linear_end, 800, endpoint=False) if pre_linear_end > t0 else np.array([], dtype=float)
    tail_min_dt = float(max(1.0e-12, p.get("sample_tail_min_dt", 1.0)))
    tail_points = int(max(16, p.get("sample_tail_points", 1200)))
    span_dense = max(t_fin - pre_linear_end, tail_min_dt)
    tau_dense = np.geomspace(span_dense, tail_min_dt, tail_points)
    t_dense = np.sort(t_fin - tau_dense)
    t_model = np.unique(np.concatenate([t_linear, t_dense, [t_fin]]))
    return t_model[(t_model >= t0) & (t_model <= t_fin)]


def qs_atol_vector(p):
    return [
        p["qs_atol_logrho"],
        p["qs_atol_logrho"],
        p["qs_atol_lns"],
        p["qs_atol_lns"],
        p["qs_atol_ye"],
        p["qs_atol_ye"],
    ] + [p["qs_atol_comp"]] * 12


def dyn_atol_vector(p):
    return [
        p["dyn_atol_logR"],
        p["dyn_atol_v"],
        p["dyn_atol_logR"],
        p["dyn_atol_v"],
        p["dyn_atol_logT"],
        p["dyn_atol_logT"],
        p["dyn_atol_ye"],
        p["dyn_atol_ye"],
    ] + [p["dyn_atol_comp"]] * 12


def earliest_event_hit(sol, event_names):
    t_events = sol.t_events if sol.t_events is not None else []
    hits = [(arr[0], name) for arr, name in zip(t_events, event_names) if len(arr) > 0]
    if not hits:
        return None, None
    hits.sort(key=lambda x: x[0])
    return float(hits[0][0]), hits[0][1]


def smooth_time_derivative(t, x, window=7):
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(t)
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.zeros(1, dtype=float)
    w = int(max(3, window))
    if w % 2 == 0:
        w += 1
    dxdt = np.zeros(n, dtype=float)
    for i in range(n):
        i0 = max(0, i - w // 2)
        i1 = min(n, i + w // 2 + 1)
        if i1 - i0 < 3:
            if i == 0:
                dt = max(t[1] - t[0], 1.0e-99)
                dxdt[i] = (x[1] - x[0]) / dt
            elif i == n - 1:
                dt = max(t[-1] - t[-2], 1.0e-99)
                dxdt[i] = (x[-1] - x[-2]) / dt
            else:
                dt = max(t[i + 1] - t[i - 1], 1.0e-99)
                dxdt[i] = (x[i + 1] - x[i - 1]) / dt
            continue
        tt = t[i0:i1] - t[i]
        xx = x[i0:i1]
        try:
            coeff = np.polyfit(tt, xx, deg=1)
            dxdt[i] = coeff[0]
        except np.linalg.LinAlgError:
            if i == 0:
                dt = max(t[1] - t[0], 1.0e-99)
                dxdt[i] = (x[1] - x[0]) / dt
            elif i == n - 1:
                dt = max(t[-1] - t[-2], 1.0e-99)
                dxdt[i] = (x[-1] - x[-2]) / dt
            else:
                dt = max(t[i + 1] - t[i - 1], 1.0e-99)
                dxdt[i] = (x[i + 1] - x[i - 1]) / dt
    return dxdt


def build_dynamic_events(p):
    events = []
    event_names = []

    def add_event(name, func, direction):
        func.terminal = True
        func.direction = direction
        events.append(func)
        event_names.append(name)

    rho_stop = finite_event_threshold(p.get("dynamic_rho_stop"))
    if rho_stop is not None:
        def rho_stop_event(t, y):
            d = diagnostics(y, p)
            return float(d["rho_core"] - rho_stop)
        add_event("dynamic rho stop", rho_stop_event, 1)

    temp_stop = finite_event_threshold(p.get("dynamic_T_stop"))
    if temp_stop is not None:
        def temp_stop_event(t, y):
            d = diagnostics(y, p)
            return float(d["T_core"] - temp_stop)
        add_event("dynamic temperature stop", temp_stop_event, 1)

    def shell_order_event(t, y):
        d = diagnostics(y, p)
        return float(d["dR_burn"] - p["dR_floor"])
    add_event("dynamic shell-order stop", shell_order_event, -1)

    velocity_stop = finite_event_threshold(p.get("dynamic_v_stop"))
    if velocity_stop is not None:
        def velocity_stop_event(t, y):
            d = diagnostics(y, p)
            vmax = np.maximum(np.abs(d["v_core"]), np.abs(d["v_burn"]))
            return float(velocity_stop - vmax)
        add_event("dynamic velocity stop", velocity_stop_event, -1)

    raw_T_stop = raw_dynamic_temperature_stop(p)
    if np.isfinite(raw_T_stop):
        logT_max = np.log(np.maximum(raw_T_stop, p["T_floor"]))

        def raw_logT_core_stop_event(t, y):
            return float(logT_max - y[4])

        def raw_logT_burn_stop_event(t, y):
            return float(logT_max - y[5])

        add_event("dynamic raw logT_core stop", raw_logT_core_stop_event, -1)
        add_event("dynamic raw logT_burn stop", raw_logT_burn_stop_event, -1)

    logR_min = np.log(p["R_floor"])
    logdR_min = np.log(p["dR_floor"])

    def raw_logR_core_stop_event(t, y):
        return float(y[0] - logR_min)

    def raw_logdR_burn_stop_event(t, y):
        return float(y[2] - logdR_min)

    add_event("dynamic raw logR_core stop", raw_logR_core_stop_event, -1)
    add_event("dynamic raw logdR_burn stop", raw_logdR_burn_stop_event, -1)

    if p.get("enable_bounce_event", False):
        bounce_rho_min = float(p.get("dynamic_bounce_rho_min", 1.0e12))
        bounce_v_eps = float(p.get("dynamic_bounce_v_eps", 0.0))

        def core_bounce_event(t, y):
            d = diagnostics(y, p)
            if d["rho_core"] < bounce_rho_min:
                return -1.0
            return float(d["v_core"] - bounce_v_eps)

        add_event("dynamic core bounce", core_bounce_event, 1)

    return events, event_names


def solve_dynamic_branch(p, y_init_dyn, t0, t1):
    dyn_method = get_ivp_method(p, "dyn_ivp_method", "Radau")
    events, event_names = build_dynamic_events(p)

    sol_dyn = solve_ivp(
        fun=lambda t, y: dynamic_rhs(t, y, p),
        t_span=(t0, t1),
        y0=y_init_dyn,
        method=dyn_method,
        dense_output=True,
        events=events if events else None,
        rtol=p["dyn_rtol"],
        atol=dyn_atol_vector(p),
        max_step=p["dynamic_max_step"],
    )
    if not sol_dyn.success:
        raise RuntimeError(sol_dyn.message)

    t_fin, t_fin_mode = earliest_event_hit(sol_dyn, event_names)
    if t_fin is None:
        t_fin = float(sol_dyn.t[-1])
        t_fin_mode = "dynamic end time"

    sol_active = sol_dyn
    t_refine_start = None
    if p.get("enable_event_refine", True) and t_fin_mode != "dynamic end time":
        t_refine_start = max(t0, t_fin - p["dyn_refine_window"])
        if t_refine_start < t_fin:
            y_refine_start = sol_dyn.sol(t_refine_start)
            sol_ref = solve_ivp(
                fun=lambda t, y: dynamic_rhs(t, y, p),
                t_span=(t_refine_start, t_fin),
                y0=y_refine_start,
                method=dyn_method,
                dense_output=True,
                events=events if events else None,
                rtol=p["dyn_refine_rtol"],
                atol=dyn_atol_vector(p),
                max_step=p["dyn_refine_max_step"],
            )
            if sol_ref.success:
                t_ref_hit, t_ref_mode = earliest_event_hit(sol_ref, event_names)
                if t_ref_hit is not None:
                    t_fin = t_ref_hit
                    t_fin_mode = t_ref_mode
                sol_active = sol_ref

    t_model = build_sample_times(t0, t_fin, p)
    if sol_active is sol_dyn or t_refine_start is None:
        y_model = sol_dyn.sol(t_model)
    else:
        t_model_pre = t_model[t_model < t_refine_start]
        t_model_tail = t_model[t_model >= t_refine_start]
        y_pre = sol_dyn.sol(t_model_pre) if t_model_pre.size else np.empty((DYN_STATE_SIZE, 0))
        y_tail = sol_active.sol(t_model_tail) if t_model_tail.size else np.empty((DYN_STATE_SIZE, 0))
        y_model = np.concatenate([y_pre, y_tail], axis=1)
    return {
        "sol_dyn": sol_dyn,
        "sol_dyn_active": sol_active,
        "t_fin": float(t_fin),
        "t_fin_mode": t_fin_mode,
        "ceiling_reached": False,
        "t_model": t_model,
        "y_model": y_model,
        "y_fin": sol_active.sol(t_fin),
    }


def solve_model(p, init):
    mode = p.get("solver_mode", "quasi_static")
    if mode == "quasi_static":
        return solve_quasi_static_branch(p, init)
    if mode == "dynamic_from_start":
        y_init_dyn = build_dynamic_initial_state_from_init(p, init)
        return solve_dynamic_branch(p, y_init_dyn, t_start, t_end)
    if mode == "dynamic_switch":
        qs = solve_quasi_static_branch(p, init)
        y_switch = qs["y_fin"]
        y_init_dyn = build_dynamic_initial_state_from_qs(y_switch, p)
        dyn = solve_dynamic_branch(p, y_init_dyn, qs["t_fin"], t_end)
        t_model = np.unique(np.concatenate([qs["t_model"], dyn["t_model"]]))
        y_qs_raw = qs["sol_pre"].sol(t_model[t_model <= qs["t_fin"]])
        y_qs_part = convert_qs_trajectory_to_dynamic_like(y_qs_raw, p)
        dyn_solver = dyn.get("sol_dyn_active", dyn["sol_dyn"])
        y_dyn_part = dyn_solver.sol(t_model[t_model > qs["t_fin"]]) if np.any(t_model > qs["t_fin"]) else np.empty((DYN_STATE_SIZE, 0))
        y_model = np.concatenate([y_qs_part, y_dyn_part], axis=1)
        return {
            "sol_pre": qs["sol_pre"],
            "sol_dyn": dyn["sol_dyn"],
            "sol_dyn_active": dyn_solver,
            "t_switch": qs["t_fin"],
            "t_switch_mode": qs["t_fin_mode"],
            "t_fin": dyn["t_fin"],
            "t_fin_mode": dyn["t_fin_mode"],
            "ceiling_reached": False,
            "t_model": t_model,
            "y_model": y_model,
        }
    raise ValueError(f"Unknown solver_mode: {mode}")


def summarize(result, p):
    d = diagnostics(result["y_model"], p)
    t_model = np.asarray(result["t_model"], dtype=float)
    window = p.get("diag_smooth_window", 7)
    dR_core_dt_smooth = smooth_time_derivative(t_model, d["R_core"], window=window)
    dYe_core_dt_smooth = smooth_time_derivative(t_model, d["Ye_core"], window=window)
    tau_R_core_smooth = np.maximum(
        d["R_core"] / np.maximum(np.abs(dR_core_dt_smooth), 1.0e-99),
        1.0e-99,
    )
    tau_ye_core_smooth = np.maximum(
        d["Ye_core"] / np.maximum(np.abs(dYe_core_dt_smooth), 1.0e-99),
        1.0e-99,
    )
    tau_R_over_tau_dyn_core_smooth = tau_R_core_smooth / np.maximum(d["tau_dyn_core"], 1.0e-99)
    tau_ye_over_tau_dyn_core_smooth = tau_ye_core_smooth / np.maximum(d["tau_dyn_core"], 1.0e-99)
    diag_valid_mask = np.ones_like(t_model, dtype=bool)
    tail_drop = int(max(0, p.get("diag_tail_drop_points", 3)))
    if tail_drop > 0 and len(diag_valid_mask) > tail_drop:
        diag_valid_mask[-tail_drop:] = False

    L_th_E_total = d["L_th_total_E_core"] + d["L_th_total_E_burn"]
    L_th_N_total = d["L_th_total_N_core"] + d["L_th_total_N_burn"]
    L_weak_E_total = d["L_weak_total_E_core"] + d["L_weak_total_E_burn"]
    L_weak_N_total = d["L_weak_total_N_core"] + d["L_weak_total_N_burn"]
    L_thermal_nue_E_total = d["L_thermal_nue_E_core"] + d["L_thermal_nue_E_burn"]
    L_thermal_anue_E_total = d["L_thermal_anue_E_core"] + d["L_thermal_anue_E_burn"]
    L_thermal_nue_N_total = d["L_thermal_nue_N_core"] + d["L_thermal_nue_N_burn"]
    L_thermal_anue_N_total = d["L_thermal_anue_N_core"] + d["L_thermal_anue_N_burn"]
    L_weak_nue_E_total = d["L_weak_nue_E_core"] + d["L_weak_nue_E_burn"]
    L_weak_anue_E_total = d["L_weak_anue_E_core"] + d["L_weak_anue_E_burn"]
    L_weak_nue_N_total = d["L_weak_nue_N_core"] + d["L_weak_nue_N_burn"]
    L_weak_anue_N_total = d["L_weak_anue_N_core"] + d["L_weak_anue_N_burn"]
    L_nue_N_total = d["L_nue_N_core"] + d["L_nue_N_burn"]
    L_anue_N_total = d["L_anue_N_core"] + d["L_anue_N_burn"]
    L_total_N = d["L_total_N_core"] + d["L_total_N_burn"]
    L_nue_E_total = d["L_nue_E_core"] + d["L_nue_E_burn"]
    L_anue_E_total = d["L_anue_E_core"] + d["L_anue_E_burn"]
    L_total_E = d["L_total_E_core"] + d["L_total_E_burn"]
    Eavg_nue_total = L_nue_E_total / np.maximum(L_nue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_anue_total = L_anue_E_total / np.maximum(L_anue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_weak_nue_total = L_weak_nue_E_total / np.maximum(L_weak_nue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_weak_anue_total = L_weak_anue_E_total / np.maximum(L_weak_anue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_thermal_nue_total = L_thermal_nue_E_total / np.maximum(L_thermal_nue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_thermal_anue_total = L_thermal_anue_E_total / np.maximum(L_thermal_anue_N_total, 1.0e-99) / MEV_TO_ERG
    weak_frac_nue = L_weak_nue_N_total / np.maximum(L_nue_N_total, 1.0e-99)
    weak_frac_anue = L_weak_anue_N_total / np.maximum(L_anue_N_total, 1.0e-99)
    return {
        "diag": d,
        "t_days": result["t_model"] / 86400.0,
        "diag_valid_mask": diag_valid_mask,
        "dR_core_dt_smooth": dR_core_dt_smooth,
        "dYe_core_dt_smooth": dYe_core_dt_smooth,
        "tau_R_core_smooth": tau_R_core_smooth,
        "tau_ye_core_smooth": tau_ye_core_smooth,
        "tau_R_over_tau_dyn_core_smooth": tau_R_over_tau_dyn_core_smooth,
        "tau_ye_over_tau_dyn_core_smooth": tau_ye_over_tau_dyn_core_smooth,
        "L_thermal_E_total": L_th_E_total,
        "L_thermal_N_total": L_th_N_total,
        "L_weak_E_total": L_weak_E_total,
        "L_weak_N_total": L_weak_N_total,
        "L_thermal_nue_E_total": L_thermal_nue_E_total,
        "L_thermal_anue_E_total": L_thermal_anue_E_total,
        "L_thermal_nue_N_total": L_thermal_nue_N_total,
        "L_thermal_anue_N_total": L_thermal_anue_N_total,
        "L_weak_nue_E_total": L_weak_nue_E_total,
        "L_weak_anue_E_total": L_weak_anue_E_total,
        "L_weak_nue_N_total": L_weak_nue_N_total,
        "L_weak_anue_N_total": L_weak_anue_N_total,
        "L_nue_N_total": L_nue_N_total,
        "L_anue_N_total": L_anue_N_total,
        "L_total_N": L_total_N,
        "L_nue_E_total": L_nue_E_total,
        "L_anue_E_total": L_anue_E_total,
        "L_total_E": L_total_E,
        "Eavg_nue_total": Eavg_nue_total,
        "Eavg_anue_total": Eavg_anue_total,
        "Eavg_weak_nue_total": Eavg_weak_nue_total,
        "Eavg_weak_anue_total": Eavg_weak_anue_total,
        "Eavg_thermal_nue_total": Eavg_thermal_nue_total,
        "Eavg_thermal_anue_total": Eavg_thermal_anue_total,
        "weak_frac_nue": weak_frac_nue,
        "weak_frac_anue": weak_frac_anue,
    }


def main():
    import matplotlib.pyplot as plt

    result = solve_model(params, y0)
    s = summarize(result, params)
    d = s["diag"]
    pre_fin_mask = result["t_model"] <= result["t_fin"] + 1.0e-9
    tau_to_fin_sec = np.maximum(result["t_fin"] - result["t_model"][pre_fin_mask], 1.0)

    print("===== 3-zone pre-SN neutrino v5.2 summary =====")
    print(f"solver mode         = {params.get('solver_mode', 'quasi_static')}")
    if "t_switch" in result:
        print(f"t_switch            = {result['t_switch'] / 86400.0:.6f} day")
        print(f"t_switch mode       = {result['t_switch_mode']}")
    print(f"t_fin mode          = {result['t_fin_mode']}")
    print(f"t_fin               = {result['t_fin'] / 86400.0:.6f} day")
    print(f"ceiling reached     = {result['ceiling_reached']}")
    print(f"EOS table           = {params['eos_table_path']}")
    print()
    print(f"Initial T_core      = {d['T_core'][0]:.4e} K")
    print(f"Final T_core        = {d['T_core'][-1]:.4e} K")
    print(f"Initial Xsi_core    = {d['Xsi_core'][0]:.4f}")
    print(f"Final Xsi_core      = {d['Xsi_core'][-1]:.4f}")
    print(f"Initial Ye_core     = {d['Ye_core'][0]:.4f}")
    print(f"Final Ye_core       = {d['Ye_core'][-1]:.4f}")
    print(f"Final eta_e_core    = {d['eta_e_core'][-1]:.3f}")
    print(f"Final gamma1_core   = {d['gamma1_core'][-1]:.3f}")
    print(f"Final cv_core       = {d['cv_core'][-1]:.4e} erg g^-1 K^-1")
    print()
    print(f"Final L_nue_N       = {s['L_nue_N_total'][-1]:.4e} 1/s")
    print(f"Final L_anue_N      = {s['L_anue_N_total'][-1]:.4e} 1/s")
    print(f"Final weak nue N    = {s['L_weak_nue_N_total'][-1]:.4e} 1/s")
    print(f"Final weak anue N   = {s['L_weak_anue_N_total'][-1]:.4e} 1/s")
    print(f"Final thermal nue N = {s['L_thermal_nue_N_total'][-1]:.4e} 1/s")
    print(f"Final thermal anue N= {s['L_thermal_anue_N_total'][-1]:.4e} 1/s")
    print(f"Final Eavg_nue      = {s['Eavg_nue_total'][-1]:.3f} MeV")
    print(f"Final Eavg_anue     = {s['Eavg_anue_total'][-1]:.3f} MeV")
    print(f"Final L_total_E     = {s['L_total_E'][-1]:.4e} erg/s")

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(s["t_days"], d["T_core"] / 1.0e9, lw=2.2, label="core")
    ax.plot(s["t_days"], d["T_burn"] / 1.0e9, lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("T [1e9 K]")
    ax.set_title("Temperature")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(s["t_days"], d["rho_core"], lw=2.2, label="core")
    ax.plot(s["t_days"], d["rho_burn"], lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("density [g/cm^3]")
    ax.set_yscale("log")
    ax.set_title("Density")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(s["t_days"], s["L_total_E"], lw=2.5, color="k", label="all-flavor total")
    ax.plot(s["t_days"], s["L_nue_E_total"], lw=2.2, label=r"$L^E_{\nu_e}$")
    ax.plot(s["t_days"], s["L_anue_E_total"], lw=2.2, label=r"$L^E_{\bar{\nu}_e}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("energy luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Energy Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(s["t_days"], s["L_total_N"], lw=2.5, color="k", label="all-flavor total")
    ax.plot(s["t_days"], s["L_nue_N_total"], lw=2.2, label=r"$L^N_{\nu_e}$")
    ax.plot(s["t_days"], s["L_anue_N_total"], lw=2.2, label=r"$L^N_{\bar{\nu}_e}$")
    ax.plot(s["t_days"], s["L_weak_nue_N_total"], lw=1.8, ls="--", label=r"$L^N_{\nu_e,\ weak}$")
    ax.plot(s["t_days"], s["L_weak_anue_N_total"], lw=1.8, ls="--", label=r"$L^N_{\bar{\nu}_e,\ weak}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("number luminosity [1/s]")
    ax.set_yscale("log")
    ax.set_title("Number Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend(ncol=2)

    ax = axes[2, 0]
    ax.plot(tau_to_fin_sec, s["L_nue_N_total"][pre_fin_mask], lw=2.2, label=r"$L^N_{\nu_e}$")
    ax.plot(tau_to_fin_sec, s["L_anue_N_total"][pre_fin_mask], lw=2.2, label=r"$L^N_{\bar{\nu}_e}$")
    ax.plot(tau_to_fin_sec, s["Eavg_nue_total"][pre_fin_mask], lw=2.2, label=r"$\langle E_{\nu_e}\rangle$")
    ax.plot(tau_to_fin_sec, s["Eavg_anue_total"][pre_fin_mask], lw=2.2, label=r"$\langle E_{\bar{\nu}_e}\rangle$")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
    ax.set_ylabel("mixed units panel")
    ax.set_title("Toward t_fin")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(s["t_days"], d["Xsi_core"], lw=2.2, label="Xsi core")
    ax.plot(s["t_days"], d["Xfe_core"], lw=2.2, label="Xfe core")
    ax.plot(s["t_days"], d["Xco_core"], lw=2.2, label="Xco55 core")
    ax.plot(s["t_days"], d["Xni_core"], lw=2.2, label="Xni56 core")
    ax.plot(s["t_days"], d["Xco56_core"], lw=2.2, label="Xco56 core")
    ax.plot(s["t_days"], d["Xfe55_core"], lw=2.2, label="Xfe55 core")
    ax.plot(s["t_days"], d["Ye_core"], lw=2.2, ls="--", label="Ye core")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("mass fraction / Ye")
    ax.set_title("Core Composition")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)

    plt.show()


if __name__ == "__main__":
    main()
