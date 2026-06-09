from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator


# ============================================================
# 3-zone pre-SN toy model, v4
# ------------------------------------------------------------
# Main upgrades over v3:
#   1. MESA-based EOS lookup table is used for P, e, s, cv, gamma1, eta_e
#   2. Weak-process rates are read from MESA-derived weak tables
#   3. Strong-route scales are read from MESA/ReacLib-derived approx21 routes
#   4. The iron-group ash reservoir is split into explicit weak parents/daughters
#
# This is still a controlled pre-collapse toy model.
# The structure remains virial / quasi-static, but the thermodynamics
# and weak-rate gates are substantially improved.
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
    # Numerical floors
    "T_floor": 5.0e8,
    "rho_floor": 1.0e-12,
    "tau_floor": 1.0e-3,
    "R_floor": 1.0e7,
    "dR_floor": 1.0e7,
    "hse_floor": 1.0e-30,
}


y0 = {
    "T_core": 2.90e9,
    "Xsi_core": 0.85,
    "Xfe_core": 0.005,
    "Xco_core": 0.015,
    "Xni_core": 0.080,
    "Xco56_core": 0.0,
    "Xfe55_core": 0.0,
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


def invR_from_T(T, M_enclosed, mu, virial_alpha):
    return k_B * T / (virial_alpha * G * M_enclosed * mu * m_u)


def shell_mid_radius(R_inner, R_outer):
    return (0.5 * (R_inner**3 + R_outer**3)) ** (1.0 / 3.0)


def temperature_from_radius(R_eff, M_enclosed, mu, virial_alpha, p):
    return clipped_temperature(virial_alpha * G * M_enclosed * mu * m_u / (k_B * R_eff), p)


def tau_burn(T, tau_ref, burn_n, p):
    Tc = clipped_temperature(T, p)
    return np.maximum(tau_ref * (Tc / p["T_ref"]) ** (-burn_n), p["tau_floor"])


def epsilon_pair(T, rho, zone_factor, p):
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return p["eps_pair_ref"] * zone_factor * rho_factor * (Tc / p["T_ref"]) ** p["n_pair"]


def epsilon_photo(T, rho, eta_e, zone_factor, p):
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return (
        p["eps_photo_ref"]
        * zone_factor
        * rho_factor**0.5
        * (Tc / p["T_ref"]) ** p["n_photo"]
        * np.exp(-p["photo_eta_suppress"] * np.maximum(eta_e, 0.0))
    )


def epsilon_plasma(T, rho, eta_e, zone_factor, p):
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


def unpack_state(y, p):
    (
        logR_core,
        logdR_burn,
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
    ) = y

    R_core = np.maximum(np.exp(logR_core), p["R_floor"])
    dR_burn = np.maximum(np.exp(logdR_burn), p["dR_floor"])
    R_burn = R_core + dR_burn
    R_env = np.maximum(p["R_env_fixed"], R_burn + p["dR_floor"])

    Xsi_core_c, Xfe_core_c, Xco_core_c, Xni_core_c, Xco56_core_c, Xfe55_core_c, Xother_core = clip_species(
        Xsi_core, Xfe_core, Xco_core, Xni_core, Xco56_core, Xfe55_core
    )
    Xsi_burn_c, Xfe_burn_c, Xco_burn_c, Xni_burn_c, Xco56_burn_c, Xfe55_burn_c, Xother_burn = clip_species(
        Xsi_burn, Xfe_burn, Xco_burn, Xni_burn, Xco56_burn, Xfe55_burn
    )
    Ye_core_c = clipped_ye(ye_from_composition(Xsi_core_c, Xfe_core_c, Xco_core_c, Xni_core_c, Xco56_core_c, Xfe55_core_c, Xother_core, p), p)
    Ye_burn_c = clipped_ye(ye_from_composition(Xsi_burn_c, Xfe_burn_c, Xco_burn_c, Xni_burn_c, Xco56_burn_c, Xfe55_burn_c, Xother_burn, p), p)

    return {
        "R_core": R_core,
        "R_burn": R_burn,
        "R_env": R_env,
        "dR_burn": dR_burn,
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


def zone_neutrino_luminosities(T, rho, Ye, eta_e, Xfe, Xco, Xni, Xco56, Xfe55, M_zone, zone_th_factor, zone_ec_factor, zone_beta_factor, p):
    weak = get_weak_lookup(p)
    eps_pair_E = epsilon_pair(T, rho, zone_th_factor, p)
    eps_photo_E = epsilon_photo(T, rho, eta_e, zone_th_factor, p)
    eps_plasma_E = epsilon_plasma(T, rho, eta_e, zone_th_factor, p)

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

    T_core = temperature_from_radius(R_core, M_enc_core, mu_core, p["virial_alpha_core"], p)
    T_burn = temperature_from_radius(R_mid_burn, M_enc_burn_mid, mu_burn, p["virial_alpha_burn"], p)
    T_env = np.full_like(np.asarray(T_core), p["T_env_fixed"], dtype=float)
    route_core = approx21_route_rates(T_core, p)
    route_burn = approx21_route_rates(T_burn, p)

    rho_core = np.maximum(p["rho_floor"], 3.0 * p["M_core"] / (4.0 * np.pi * R_core**3))
    rho_burn = np.maximum(p["rho_floor"], 3.0 * p["M_burn"] / (4.0 * np.pi * (R_burn**3 - R_core**3)))
    rho_env = np.maximum(p["rho_floor"], 3.0 * p["M_env"] / (4.0 * np.pi * (R_env**3 - R_burn**3)))

    eos_core = eos.query("core", np.log10(rho_core), np.log10(T_core), s["Xsi_core"], s["Ye_core"])
    eos_burn = eos.query("burn", np.log10(rho_burn), np.log10(T_burn), s["Xsi_burn"], s["Ye_burn"])
    Pgas_core = np.exp(eos_core["lnPgas"])
    Pgas_burn = np.exp(eos_burn["lnPgas"])

    eps_nuc_core = epsilon_nuc(T_core, s["Xsi_core"], p["tau_core_ref"], p["burn_n_core"], 1.0, p)
    eps_nuc_burn = epsilon_nuc(T_burn, s["Xsi_burn"], p["tau_burn_ref"], p["burn_n_burn"], p["burn_zone_factor"], p)

    nu_core = zone_neutrino_luminosities(
        T_core, rho_core, s["Ye_core"], eos_core["eta"],
        s["Xfe_core"], s["Xco_core"], s["Xni_core"], s["Xco56_core"], s["Xfe55_core"],
        p["M_core"], 1.0, 1.0, 1.0, p
    )
    nu_burn = zone_neutrino_luminosities(
        T_burn, rho_burn, s["Ye_burn"], eos_burn["eta"],
        s["Xfe_burn"], s["Xco_burn"], s["Xni_burn"], s["Xco56_burn"], s["Xfe55_burn"],
        p["M_burn"], p["nu_factor_burn"], p["ec_factor_burn"], p["beta_factor_burn"], p
    )

    L_nuc_core = p["M_core"] * eps_nuc_core
    L_nuc_burn = p["M_burn"] * eps_nuc_burn
    L_cpl_cb = p["C_cpl_cb"] * (T_core - T_burn)
    L_cpl_be = p["C_cpl_be"] * np.maximum(T_burn - p["T_env_fixed"], 0.0)

    L_loss_core = nu_core["L_total_E"] + L_cpl_cb - L_nuc_core
    L_loss_burn = nu_burn["L_total_E"] + L_cpl_be - L_cpl_cb - L_nuc_burn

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
        (p["Ye_fe"] - 0.5) * dXfe_core_dt
        + (p["Ye_co"] - 0.5) * dXco_core_dt
        + (p["Ye_ni"] - 0.5) * dXni_core_dt
        + (p["Ye_co56"] - 0.5) * dXco56_core_dt
        + (p["Ye_fe55"] - 0.5) * dXfe55_core_dt
    )
    dYe_burn_dt = (
        (p["Ye_fe"] - 0.5) * dXfe_burn_dt
        + (p["Ye_co"] - 0.5) * dXco_burn_dt
        + (p["Ye_ni"] - 0.5) * dXni_burn_dt
        + (p["Ye_co56"] - 0.5) * dXco56_burn_dt
        + (p["Ye_fe55"] - 0.5) * dXfe55_burn_dt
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
        "a_press_core": a_press_core,
        "a_grav_core": a_grav_core,
        "a_res_core": a_res_core,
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

    dlogR_core_dt = d["dR_core_dt"] / np.maximum(d["R_core"], p["R_floor"])
    dlogdR_burn_dt = d["ddR_burn_dt"] / np.maximum(d["dR_burn"], p["dR_floor"])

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
        dlogR_core_dt,
        dlogdR_burn_dt,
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

def build_initial_state(p, init):
    Xsi_core_0, Xfe_core_0, Xco_core_0, Xni_core_0, Xco56_core_0, Xfe55_core_0, Xother_core_0 = clip_species(
        init["Xsi_core"], init["Xfe_core"], init["Xco_core"], init["Xni_core"], init["Xco56_core"], init["Xfe55_core"]
    )
    Xsi_burn_0, Xfe_burn_0, Xco_burn_0, Xni_burn_0, Xco56_burn_0, Xfe55_burn_0, Xother_burn_0 = clip_species(
        init["Xsi_burn"], init["Xfe_burn"], init["Xco_burn"], init["Xni_burn"], init["Xco56_burn"], init["Xfe55_burn"]
    )
    Ye_core_0 = ye_from_composition(Xsi_core_0, Xfe_core_0, Xco_core_0, Xni_core_0, Xco56_core_0, Xfe55_core_0, Xother_core_0, p)
    Ye_burn_0 = ye_from_composition(Xsi_burn_0, Xfe_burn_0, Xco_burn_0, Xni_burn_0, Xco56_burn_0, Xfe55_burn_0, Xother_burn_0, p)
    mu_core_0 = mean_molecular_weight(Xsi_core_0, Xfe_core_0, Xco_core_0, Xni_core_0, Xco56_core_0, Xfe55_core_0, Ye_core_0, p["A_other_core"], p)
    mu_burn_0 = mean_molecular_weight(Xsi_burn_0, Xfe_burn_0, Xco_burn_0, Xni_burn_0, Xco56_burn_0, Xfe55_burn_0, Ye_burn_0, p["A_other_burn"], p)
    R_core_0 = 1.0 / invR_from_T(init["T_core"], p["M_core"], mu_core_0, p["virial_alpha_core"])
    R_burn_0 = 1.0 / invR_from_T(init["T_burn"], p["M_core"] + 0.5 * p["M_burn"], mu_burn_0, p["virial_alpha_burn"])
    if not (R_core_0 < R_burn_0 < p["R_env_fixed"]):
        raise RuntimeError("Initial radii are not properly ordered.")
    return np.array([
        np.log(R_core_0),
        np.log(R_burn_0 - R_core_0),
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


def solve_model(p, init):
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

    sol_pre = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(t_start, t_end),
        y0=y_init,
        method="Radau",
        dense_output=True,
        events=events if events else None,
        rtol=5.0e-8,
        atol=[1.0e-9, 1.0e-9] + [5.0e-12] * 12,
        max_step=1800.0,
    )
    if not sol_pre.success:
        raise RuntimeError(sol_pre.message)

    t_events = sol_pre.t_events if sol_pre.t_events is not None else []
    hits = [(arr[0], name) for arr, name in zip(t_events, event_names) if len(arr) > 0]
    if hits:
        hits.sort(key=lambda x: x[0])
        t_fin, t_fin_mode = hits[0]
        ceiling_reached = (t_fin_mode == "temperature ceiling safety")
    else:
        t_fin = float(sol_pre.t[-1])
        t_fin_mode = "provisional end time"
        ceiling_reached = False

    pre_linear_end = max(t_fin - 2.0 * 86400.0, 0.0)
    t_linear = np.linspace(0.0, pre_linear_end, 800, endpoint=False) if pre_linear_end > 0.0 else np.array([], dtype=float)
    span_dense = max(t_fin - pre_linear_end, 1.0)
    tau_dense = np.geomspace(span_dense, 1.0, 1200)
    t_dense = np.sort(t_fin - tau_dense)
    t_model = np.unique(np.concatenate([t_linear, t_dense, [t_fin]]))
    t_model = t_model[(t_model >= t_start) & (t_model <= t_fin)]
    y_model = sol_pre.sol(t_model)

    return {
        "sol_pre": sol_pre,
        "t_fin": float(t_fin),
        "t_fin_mode": t_fin_mode,
        "ceiling_reached": ceiling_reached,
        "t_model": t_model,
        "y_model": y_model,
    }


def summarize(result, p):
    d = diagnostics(result["y_model"], p)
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
    return {
        "diag": d,
        "t_days": result["t_model"] / 86400.0,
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
    }


def main():
    result = solve_model(params, y0)
    s = summarize(result, params)
    d = s["diag"]
    pre_fin_mask = result["t_model"] <= result["t_fin"] + 1.0e-9
    tau_to_fin_sec = np.maximum(result["t_fin"] - result["t_model"][pre_fin_mask], 1.0)

    print("===== 3-zone pre-SN neutrino v4 summary =====")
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
