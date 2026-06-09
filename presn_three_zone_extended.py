import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from presn_config import apply_section, build_override_sections, load_inlist

# ============================================================
# Extended 3-zone toy model for pre-SN Si burning
# ------------------------------------------------------------
# Active zones:
#   1. Si-burning core
#   2. Hot burning shell
#
# Fixed outer reservoir:
#   3. Envelope / photosphere
#
# Main upgrades relative to the earlier toy model:
#   - thermal neutrinos are separated into pair / photo / plasma
#   - electron capture is modeled as a distinct weak process
#   - composition now tracks X_Si, X_IGE, and Y_e in each active zone
#   - the virial temperature closure uses a composition-dependent mu
#
# This is still a toy model. The point is to make the bookkeeping more
# physical and more transparent, not to replace a full stellar-evolution
# calculation with a large network.
# ============================================================


# ------------------------------------------------------------
# Constants
# ------------------------------------------------------------
G = 6.67430e-8              # [cm^3 / g / s^2]
k_B = 1.380649e-16          # [erg / K]
m_u = 1.66053906660e-24     # [g]
m_e = 9.1093837015e-28      # [g]
c_light = 2.99792458e10     # [cm / s]
hbar = 1.054571817e-27      # [erg s]
sigma_SB = 5.670374419e-5   # [erg / cm^2 / s / K^4]
L_sun = 3.828e33            # [erg / s]
MEV_TO_ERG = 1.602176634e-6


DEFAULT_PARAMS = {
    # --------------------------------------------------------
    # Reference scales
    # --------------------------------------------------------
    "T_ref": 3.0e9,               # [K]
    "rho_thermal_ref": 1.0e7,     # [g / cm^3]
    "rho_ec_ref": 3.0e8,          # [g / cm^3]

    # --------------------------------------------------------
    # Zone masses
    # --------------------------------------------------------
    "M_core": 1.4 * 1.989e33,     # [g]
    "M_burn": 0.8 * 1.989e33,     # [g]
    "M_env": 10.0 * 1.989e33,     # [g]

    # --------------------------------------------------------
    # Composition bookkeeping
    # --------------------------------------------------------
    "A_si": 28.0,
    "A_ige": 56.0,
    "A_other_core": 28.0,
    "A_other_burn": 16.0,
    "Ye_floor": 0.40,
    "Ye_ceiling": 0.50,

    # --------------------------------------------------------
    # Nuclear burning
    # --------------------------------------------------------
    "q_eff": 4.0e17,              # [erg / g]
    "tau_core_ref": 2.0e6,        # [s]
    "tau_burn_ref": 3.0e6,        # [s]
    "burn_n_core": 14.0,
    "burn_n_burn": 10.0,
    "burn_zone_factor": 0.03,
    "shell_mix_factor": 0.03,

    # --------------------------------------------------------
    # Thermal neutrinos: pair / photo / plasma
    # --------------------------------------------------------
    # These are still toy fits, but now the processes are split and each
    # has a temperature-density-degeneracy trend chosen to mimic the
    # broad regimes discussed by Itoh et al. and Patton et al.
    "eps_pair_ref": 1.4e10,       # [erg / g / s]
    "eps_photo_ref": 2.5e8,       # [erg / g / s]
    "eps_plasma_ref": 8.0e8,      # [erg / g / s]
    "n_pair": 9.0,
    "n_photo": 8.0,
    "n_plasma": 4.0,
    "nu_factor_burn": 0.08,
    "photo_eta_suppress": 0.35,
    "plasma_eta_turnon": 0.35,

    # --------------------------------------------------------
    # Electron capture as a separate weak channel
    # --------------------------------------------------------
    # lambda_ec is interpreted as a capture rate per baryon [1/s].
    "lambda_ec_ref": 8.0e-8,      # [1 / s]
    "n_ec_rho": 1.2,
    "n_ec_T": 3.0,
    "eta_ec_center": 2.0,
    "eta_ec_width": 0.8,
    "ec_factor_burn": 0.15,
    "deltaYe_per_capture": 1.0 / 56.0,
    "E_nu_ec_base_MeV": 3.0,
    "E_nu_ec_temp_MeV": 2.0,
    "E_nu_ec_eta_MeV": 0.3,

    # --------------------------------------------------------
    # Thermal coupling
    # --------------------------------------------------------
    "C_cpl_cb": 5.0e32,           # [erg / s / K]
    "C_cpl_be": 2.0e32,           # [erg / s / K]

    # --------------------------------------------------------
    # Virial closure
    # --------------------------------------------------------
    "virial_alpha_core": 0.25,
    "virial_alpha_burn": 0.20,

    # --------------------------------------------------------
    # Fixed envelope reservoir
    # --------------------------------------------------------
    "T_env_fixed": 4.0e3,         # [K]
    "R_env_fixed": 800.0 * 6.957e10,  # [cm]

    # --------------------------------------------------------
    # Numerical floors
    # --------------------------------------------------------
    "T_floor": 5.0e8,
    "T_ceiling": 4.5e9,
    "rho_floor": 1.0e-12,
    "tau_floor": 1.0e-3,
    "R_floor": 1.0e7,
    "dR_floor": 1.0e7,
    # --------------------------------------------------------
    # Finish conditions
    # --------------------------------------------------------
    "Xsi_finish": 0.05,
    "rho_stop": 1.0e9,
    "enable_xsi_stop": True,
    "enable_temperature_stop": True,
    "enable_density_stop": False,
    "enable_tau_nu_stop": True,
    "tau_nu_to_tau_dyn_trigger": 10.0,
    "enable_tau_R_stop": True,
    "tau_R_to_tau_dyn_trigger": 5.0,
    "enable_tau_ye_stop": False,
    "tau_ye_to_tau_dyn_trigger": 3.0,
}


DEFAULT_Y0 = {
    "T_core": 2.90e9,
    "Xsi_core": 0.85,
    "Xige_core": 0.10,
    "Ye_core": 0.490,
    "T_burn": 2.10e9,
    "Xsi_burn": 0.35,
    "Xige_burn": 0.45,
    "Ye_burn": 0.495,
}

DEFAULT_RUN = {
    "t_start_days": 0.0,
    "t_end_days": 10.0,
    "output_points": 1800,
    "max_step": 3600.0,
    "dt_internal": 10.0,
    "csv_path": "outputs/presn_three_zone_extended_cpp.csv",
    "tail_window_days": 2.0,
    "linear_points": 800,
    "tail_points": 1200,
}

DEFAULT_PLOT = {
    "show": True,
    "figure_path": "",
    "result_path": "",
}


def clipped_temperature(T, p):
    return np.clip(T, p["T_floor"], p["T_ceiling"])


def clipped_ye(Ye, p):
    return np.clip(Ye, p["Ye_floor"], p["Ye_ceiling"])


def clip_composition(X_si, X_ige):
    X_si_c = np.clip(X_si, 0.0, 1.0)
    X_ige_c = np.clip(X_ige, 0.0, 1.0 - X_si_c)
    X_other = np.clip(1.0 - X_si_c - X_ige_c, 0.0, 1.0)
    return X_si_c, X_ige_c, X_other


def mean_molecular_weight(X_si, X_ige, Ye, A_other, p):
    X_si_c, X_ige_c, X_other = clip_composition(X_si, X_ige)
    Ye_c = clipped_ye(Ye, p)
    particles_per_baryon = (
        X_si_c / p["A_si"]
        + X_ige_c / p["A_ige"]
        + X_other / A_other
        + Ye_c
    )
    return 1.0 / np.maximum(particles_per_baryon, 1.0e-12)


def invR_from_T(T, M_enclosed, mu, virial_alpha):
    return k_B * T / (virial_alpha * G * M_enclosed * mu * m_u)


def shell_mid_radius(R_inner, R_outer):
    return (0.5 * (R_inner**3 + R_outer**3)) ** (1.0 / 3.0)


def temperature_from_radius(R_eff, M_enclosed, mu, virial_alpha, p):
    T = virial_alpha * G * M_enclosed * mu * m_u / (k_B * R_eff)
    return clipped_temperature(T, p)


def tau_burn(T, tau_ref, burn_n, p):
    Tc = clipped_temperature(T, p)
    tau = tau_ref * (Tc / p["T_ref"]) ** (-burn_n)
    return np.maximum(tau, p["tau_floor"])


def electron_degeneracy_proxy(rho, Ye, T):
    ne = np.maximum(rho * Ye / m_u, 1.0e-30)
    pF = hbar * (3.0 * np.pi**2 * ne) ** (1.0 / 3.0)
    EF = np.sqrt((pF * c_light) ** 2 + (m_e * c_light**2) ** 2)
    eta = EF / (k_B * np.maximum(T, 1.0))
    return np.maximum(eta, 0.0)


def epsilon_pair(T, rho, zone_factor, p):
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    return p["eps_pair_ref"] * zone_factor * rho_factor * (Tc / p["T_ref"]) ** p["n_pair"]


def epsilon_photo(T, rho, Ye, zone_factor, p):
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    return (
        p["eps_photo_ref"]
        * zone_factor
        * rho_factor**0.5
        * (Tc / p["T_ref"]) ** p["n_photo"]
        * np.exp(-p["photo_eta_suppress"] * eta)
    )


def epsilon_plasma(T, rho, Ye, zone_factor, p):
    Tc = clipped_temperature(T, p)
    rho_factor = np.maximum(rho / p["rho_thermal_ref"], 1.0e-20)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    return (
        p["eps_plasma_ref"]
        * zone_factor
        * rho_factor
        * (Tc / p["T_ref"]) ** p["n_plasma"]
        * (1.0 - np.exp(-p["plasma_eta_turnon"] * eta))
    )


def lambda_ec(T, rho, Ye, X_ige, zone_factor, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    degeneracy_gate = 1.0 / (
        1.0 + np.exp(-(eta - p["eta_ec_center"]) / p["eta_ec_width"])
    )
    rho_factor = np.maximum(rho / p["rho_ec_ref"], 1.0e-20)
    return (
        p["lambda_ec_ref"]
        * zone_factor
        * np.clip(X_ige, 0.0, 1.0)
        * rho_factor ** p["n_ec_rho"]
        * (Tc / p["T_ref"]) ** p["n_ec_T"]
        * degeneracy_gate
    )


def mean_ec_neutrino_energy_MeV(T, rho, Ye, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    E = (
        p["E_nu_ec_base_MeV"]
        + p["E_nu_ec_temp_MeV"] * (Tc / p["T_ref"])
        + p["E_nu_ec_eta_MeV"] * np.maximum(eta - 1.0, 0.0)
    )
    return np.clip(E, 2.0, 12.0)


def epsilon_ec(T, rho, Ye, X_ige, zone_factor, p):
    lam = lambda_ec(T, rho, Ye, X_ige, zone_factor, p)
    E_MeV = mean_ec_neutrino_energy_MeV(T, rho, Ye, p)
    return lam * E_MeV * MEV_TO_ERG / m_u


def epsilon_nuc(T, X_si, tau_ref, burn_n, zone_burn_factor, p):
    X_si_c = np.clip(X_si, 0.0, 1.0)
    return p["q_eff"] * zone_burn_factor * X_si_c / tau_burn(T, tau_ref, burn_n, p)


def unpack_state(y, p):
    (
        logR_core,
        logdR_burn,
        Xsi_core,
        Xige_core,
        Ye_core,
        Xsi_burn,
        Xige_burn,
        Ye_burn,
    ) = y

    R_core = np.maximum(np.exp(logR_core), p["R_floor"])
    dR_burn = np.maximum(np.exp(logdR_burn), p["dR_floor"])
    R_burn = R_core + dR_burn
    R_env = np.maximum(p["R_env_fixed"], R_burn + p["dR_floor"])

    Xsi_core_c, Xige_core_c, Xother_core = clip_composition(Xsi_core, Xige_core)
    Xsi_burn_c, Xige_burn_c, Xother_burn = clip_composition(Xsi_burn, Xige_burn)
    Ye_core_c = clipped_ye(Ye_core, p)
    Ye_burn_c = clipped_ye(Ye_burn, p)

    return {
        "R_core": R_core,
        "R_burn": R_burn,
        "R_env": R_env,
        "dR_burn": dR_burn,
        "Xsi_core": Xsi_core_c,
        "Xige_core": Xige_core_c,
        "Xother_core": Xother_core,
        "Ye_core": Ye_core_c,
        "Xsi_burn": Xsi_burn_c,
        "Xige_burn": Xige_burn_c,
        "Xother_burn": Xother_burn,
        "Ye_burn": Ye_burn_c,
    }


def diagnostics(y, p):
    s = unpack_state(y, p)

    R_core = s["R_core"]
    R_burn = s["R_burn"]
    R_env = s["R_env"]
    R_mid_burn = shell_mid_radius(R_core, R_burn)

    M_enc_core = p["M_core"]
    M_enc_burn_mid = p["M_core"] + 0.5 * p["M_burn"]
    M_enc_burn_outer = p["M_core"] + p["M_burn"]

    mu_core = mean_molecular_weight(
        s["Xsi_core"], s["Xige_core"], s["Ye_core"], p["A_other_core"], p
    )
    mu_burn = mean_molecular_weight(
        s["Xsi_burn"], s["Xige_burn"], s["Ye_burn"], p["A_other_burn"], p
    )

    T_core = temperature_from_radius(
        R_core, M_enc_core, mu_core, p["virial_alpha_core"], p
    )
    T_burn = temperature_from_radius(
        R_mid_burn, M_enc_burn_mid, mu_burn, p["virial_alpha_burn"], p
    )
    T_env = np.full_like(np.asarray(T_core), p["T_env_fixed"], dtype=float)

    rho_core = np.maximum(
        p["rho_floor"], 3.0 * p["M_core"] / (4.0 * np.pi * R_core**3)
    )
    rho_burn = np.maximum(
        p["rho_floor"],
        3.0 * p["M_burn"] / (4.0 * np.pi * (R_burn**3 - R_core**3)),
    )
    rho_env = np.maximum(
        p["rho_floor"],
        3.0 * p["M_env"] / (4.0 * np.pi * (R_env**3 - R_burn**3)),
    )

    eps_nuc_core = epsilon_nuc(
        T_core, s["Xsi_core"], p["tau_core_ref"], p["burn_n_core"], 1.0, p
    )
    eps_nuc_burn = epsilon_nuc(
        T_burn,
        s["Xsi_burn"],
        p["tau_burn_ref"],
        p["burn_n_burn"],
        p["burn_zone_factor"],
        p,
    )

    zone_factor_burn = p["nu_factor_burn"]
    eps_pair_core = epsilon_pair(T_core, rho_core, 1.0, p)
    eps_photo_core = epsilon_photo(T_core, rho_core, s["Ye_core"], 1.0, p)
    eps_plasma_core = epsilon_plasma(T_core, rho_core, s["Ye_core"], 1.0, p)

    eps_pair_burn = epsilon_pair(T_burn, rho_burn, zone_factor_burn, p)
    eps_photo_burn = epsilon_photo(T_burn, rho_burn, s["Ye_burn"], zone_factor_burn, p)
    eps_plasma_burn = epsilon_plasma(T_burn, rho_burn, s["Ye_burn"], zone_factor_burn, p)

    eps_ec_core = epsilon_ec(T_core, rho_core, s["Ye_core"], s["Xige_core"], 1.0, p)
    eps_ec_burn = epsilon_ec(
        T_burn, rho_burn, s["Ye_burn"], s["Xige_burn"], p["ec_factor_burn"], p
    )

    eps_th_core = eps_pair_core + eps_photo_core + eps_plasma_core
    eps_th_burn = eps_pair_burn + eps_photo_burn + eps_plasma_burn

    L_nuc_core = p["M_core"] * eps_nuc_core
    L_nuc_burn = p["M_burn"] * eps_nuc_burn

    L_pair_core = p["M_core"] * eps_pair_core
    L_photo_core = p["M_core"] * eps_photo_core
    L_plasma_core = p["M_core"] * eps_plasma_core
    L_ec_core = p["M_core"] * eps_ec_core

    L_pair_burn = p["M_burn"] * eps_pair_burn
    L_photo_burn = p["M_burn"] * eps_photo_burn
    L_plasma_burn = p["M_burn"] * eps_plasma_burn
    L_ec_burn = p["M_burn"] * eps_ec_burn

    L_th_core = p["M_core"] * eps_th_core
    L_th_burn = p["M_burn"] * eps_th_burn
    L_nu_core = L_th_core + L_ec_core
    L_nu_burn = L_th_burn + L_ec_burn

    L_cpl_cb = p["C_cpl_cb"] * (T_core - T_burn)
    L_cpl_be = p["C_cpl_be"] * np.maximum(T_burn - p["T_env_fixed"], 0.0)

    L_loss_core = L_nu_core + L_cpl_cb - L_nuc_core
    L_loss_burn = L_nu_burn + L_cpl_be - L_cpl_cb - L_nuc_burn

    dInvR_core = 10.0 * L_loss_core / (3.0 * G * M_enc_core**2)
    dInvR_burn = 10.0 * (L_loss_core + L_loss_burn) / (3.0 * G * M_enc_burn_outer**2)

    dR_core_dt = -R_core**2 * dInvR_core
    dR_burn_outer_dt = -R_burn**2 * dInvR_burn
    ddR_burn_dt = dR_burn_outer_dt - dR_core_dt

    L_env_phot = 4.0 * np.pi * sigma_SB * R_env**2 * T_env**4

    eta_core = electron_degeneracy_proxy(rho_core, s["Ye_core"], T_core)
    eta_burn = electron_degeneracy_proxy(rho_burn, s["Ye_burn"], T_burn)
    tau_dyn_core = 1.0 / np.sqrt(G * rho_core)
    tau_dyn_burn = 1.0 / np.sqrt(G * rho_burn)
    W_core = (3.0 / 5.0) * G * p["M_core"] ** 2 / R_core
    W_burn = (3.0 / 5.0) * G * (M_enc_burn_outer ** 2) / R_burn
    tau_nu_core = W_core / np.maximum(L_nu_core, 1.0e-99)
    tau_nu_burn = W_burn / np.maximum(L_nu_burn, 1.0e-99)
    tau_R_core = R_core / np.maximum(np.abs(dR_core_dt), 1.0e-99)
    tau_R_burn = np.maximum(s["dR_burn"], p["dR_floor"]) / np.maximum(np.abs(ddR_burn_dt), 1.0e-99)
    lam_ec_core = lambda_ec(T_core, rho_core, s["Ye_core"], s["Xige_core"], 1.0, p)
    lam_ec_burn = lambda_ec(T_burn, rho_burn, s["Ye_burn"], s["Xige_burn"], p["ec_factor_burn"], p)
    dYe_core_dt = -p["deltaYe_per_capture"] * lam_ec_core
    dYe_burn_dt = -p["deltaYe_per_capture"] * lam_ec_burn
    tau_ye_core = s["Ye_core"] / np.maximum(np.abs(dYe_core_dt), 1.0e-99)
    tau_ye_burn = s["Ye_burn"] / np.maximum(np.abs(dYe_burn_dt), 1.0e-99)

    return {
        **s,
        "mu_core": mu_core,
        "mu_burn": mu_burn,
        "T_core": T_core,
        "T_burn": T_burn,
        "T_env": T_env,
        "rho_core": rho_core,
        "rho_burn": rho_burn,
        "rho_env": rho_env,
        "eta_core": eta_core,
        "eta_burn": eta_burn,
        "eps_nuc_core": eps_nuc_core,
        "eps_nuc_burn": eps_nuc_burn,
        "eps_pair_core": eps_pair_core,
        "eps_photo_core": eps_photo_core,
        "eps_plasma_core": eps_plasma_core,
        "eps_pair_burn": eps_pair_burn,
        "eps_photo_burn": eps_photo_burn,
        "eps_plasma_burn": eps_plasma_burn,
        "eps_ec_core": eps_ec_core,
        "eps_ec_burn": eps_ec_burn,
        "L_nuc_core": L_nuc_core,
        "L_nuc_burn": L_nuc_burn,
        "L_pair_core": L_pair_core,
        "L_photo_core": L_photo_core,
        "L_plasma_core": L_plasma_core,
        "L_pair_burn": L_pair_burn,
        "L_photo_burn": L_photo_burn,
        "L_plasma_burn": L_plasma_burn,
        "L_ec_core": L_ec_core,
        "L_ec_burn": L_ec_burn,
        "L_th_core": L_th_core,
        "L_th_burn": L_th_burn,
        "L_nu_core": L_nu_core,
        "L_nu_burn": L_nu_burn,
        "L_cpl_cb": L_cpl_cb,
        "L_cpl_be": L_cpl_be,
        "L_loss_core": L_loss_core,
        "L_loss_burn": L_loss_burn,
        "dR_core_dt": dR_core_dt,
        "ddR_burn_dt": ddR_burn_dt,
        "L_env_phot": L_env_phot,
        "tau_dyn_core": tau_dyn_core,
        "tau_dyn_burn": tau_dyn_burn,
        "tau_nu_core": tau_nu_core,
        "tau_nu_burn": tau_nu_burn,
        "tau_R_core": tau_R_core,
        "tau_R_burn": tau_R_burn,
        "tau_ye_core": tau_ye_core,
        "tau_ye_burn": tau_ye_burn,
        "tau_nu_over_tau_dyn_core": tau_nu_core / np.maximum(tau_dyn_core, 1.0e-99),
        "tau_R_over_tau_dyn_core": tau_R_core / np.maximum(tau_dyn_core, 1.0e-99),
        "tau_ye_over_tau_dyn_core": tau_ye_core / np.maximum(tau_dyn_core, 1.0e-99),
    }


def rhs(t, y, p):
    d = diagnostics(y, p)

    burn_rate_core = d["Xsi_core"] / tau_burn(
        d["T_core"], p["tau_core_ref"], p["burn_n_core"], p
    )
    burn_rate_burn = (
        p["shell_mix_factor"] * d["Xsi_burn"]
        / tau_burn(d["T_burn"], p["tau_burn_ref"], p["burn_n_burn"], p)
    )

    lam_ec_core = lambda_ec(
        d["T_core"], d["rho_core"], d["Ye_core"], d["Xige_core"], 1.0, p
    )
    lam_ec_burn = lambda_ec(
        d["T_burn"], d["rho_burn"], d["Ye_burn"], d["Xige_burn"], p["ec_factor_burn"], p
    )

    dlogR_core_dt = d["dR_core_dt"] / np.maximum(d["R_core"], p["R_floor"])
    dlogdR_burn_dt = d["ddR_burn_dt"] / np.maximum(d["dR_burn"], p["dR_floor"])

    dXsi_core_dt = -burn_rate_core
    dXige_core_dt = burn_rate_core
    dYe_core_dt = -p["deltaYe_per_capture"] * lam_ec_core

    dXsi_burn_dt = -burn_rate_burn
    dXige_burn_dt = burn_rate_burn
    dYe_burn_dt = -p["deltaYe_per_capture"] * lam_ec_burn

    if d["Ye_core"] <= p["Ye_floor"] and dYe_core_dt < 0.0:
        dYe_core_dt = 0.0
    if d["Ye_burn"] <= p["Ye_floor"] and dYe_burn_dt < 0.0:
        dYe_burn_dt = 0.0

    return [
        dlogR_core_dt,
        dlogdR_burn_dt,
        dXsi_core_dt,
        dXige_core_dt,
        dYe_core_dt,
        dXsi_burn_dt,
        dXige_burn_dt,
        dYe_burn_dt,
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the Python extended pre-SN toy model with inlist-style overrides."
    )
    parser.add_argument(
        "--config",
        help="Path to an inlist-style config file.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a single config value from the command line.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open the matplotlib window.",
    )
    return parser.parse_args()


def build_configs(args):
    params = dict(DEFAULT_PARAMS)
    y0 = dict(DEFAULT_Y0)
    run = dict(DEFAULT_RUN)
    plot = dict(DEFAULT_PLOT)

    if args.config:
        config = load_inlist(args.config)
        if "params" in config:
            params = apply_section(params, config["params"], "params")
        if "y0" in config:
            y0 = apply_section(y0, config["y0"], "y0")
        if "run" in config:
            run = apply_section(run, config["run"], "run")
        if "plot" in config:
            plot = apply_section(plot, config["plot"], "plot")

    overrides = build_override_sections(args.set)
    if "params" in overrides:
        params = apply_section(params, overrides["params"], "params")
    if "y0" in overrides:
        y0 = apply_section(y0, overrides["y0"], "y0")
    if "run" in overrides:
        run = apply_section(run, overrides["run"], "run")
    if "plot" in overrides:
        plot = apply_section(plot, overrides["plot"], "plot")

    if args.no_show:
        plot["show"] = False

    return params, y0, run, plot


def build_initial_state(p, y0):
    mu_core_0 = mean_molecular_weight(
        y0["Xsi_core"], y0["Xige_core"], y0["Ye_core"], p["A_other_core"], p
    )
    mu_burn_0 = mean_molecular_weight(
        y0["Xsi_burn"], y0["Xige_burn"], y0["Ye_burn"], p["A_other_burn"], p
    )

    R_core_0 = 1.0 / invR_from_T(
        y0["T_core"], p["M_core"], mu_core_0, p["virial_alpha_core"]
    )
    R_burn_0 = 1.0 / invR_from_T(
        y0["T_burn"],
        p["M_core"] + 0.5 * p["M_burn"],
        mu_burn_0,
        p["virial_alpha_burn"],
    )
    R_env_0 = p["R_env_fixed"]

    if not (R_core_0 < R_burn_0 < R_env_0):
        raise RuntimeError("Initial radii are not properly ordered.")

    return [
        np.log(R_core_0),
        np.log(R_burn_0 - R_core_0),
        y0["Xsi_core"],
        y0["Xige_core"],
        y0["Ye_core"],
        y0["Xsi_burn"],
        y0["Xige_burn"],
        y0["Ye_burn"],
    ]


def build_sample_times(t0, t_fin, run):
    tail_window = max(run["tail_window_days"] * 86400.0, 1.0)
    linear_end = max(t0, t_fin - tail_window)
    t_linear = (
        np.linspace(t0, linear_end, run["linear_points"], endpoint=False)
        if linear_end > t0 and run["linear_points"] > 0
        else np.array([], dtype=float)
    )
    span_dense = max(t_fin - linear_end, 1.0)
    tau_dense = np.geomspace(span_dense, 1.0, run["tail_points"])
    t_dense = np.sort(t_fin - tau_dense)
    t_model = np.unique(np.concatenate([t_linear, t_dense, [t_fin]]))
    return t_model[(t_model >= t0) & (t_model <= t_fin)]


def earliest_event_hit(sol, event_names):
    t_events = sol.t_events if sol.t_events is not None else []
    hits = [(arr[0], name) for arr, name in zip(t_events, event_names) if len(arr) > 0]
    if not hits:
        return None, None
    hits.sort(key=lambda item: item[0])
    return float(hits[0][0]), hits[0][1]


def solve_model(p, y0, run):
    t_start = run["t_start_days"] * 86400.0
    t_end = run["t_end_days"] * 86400.0
    y_init = build_initial_state(p, y0)

    def xsi_finish_event(t, y):
        d = diagnostics(y, p)
        return float(d["Xsi_core"] - p["Xsi_finish"])

    def temperature_stop_event(t, y):
        d = diagnostics(y, p)
        return float(d["T_core"] - p["T_ceiling"])

    def density_stop_event(t, y):
        d = diagnostics(y, p)
        return float(d["rho_core"] - p["rho_stop"])

    def tau_nu_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_nu_core"] - p["tau_nu_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    def tau_R_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_R_core"] - p["tau_R_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    def tau_ye_event(t, y):
        d = diagnostics(y, p)
        return float(d["tau_ye_core"] - p["tau_ye_to_tau_dyn_trigger"] * d["tau_dyn_core"])

    event_specs = [
        ("enable_xsi_stop", xsi_finish_event, "Xsi core finish trigger", -1),
        ("enable_temperature_stop", temperature_stop_event, "temperature ceiling safety", 1),
        ("enable_density_stop", density_stop_event, "density stop trigger", 1),
        ("enable_tau_nu_stop", tau_nu_event, "tau_nu/tau_dyn trigger", -1),
        ("enable_tau_R_stop", tau_R_event, "tau_R/tau_dyn trigger", -1),
        ("enable_tau_ye_stop", tau_ye_event, "tau_ye/tau_dyn trigger", -1),
    ]

    events = []
    event_names = []
    for enable_key, fn, name, direction in event_specs:
        if p.get(enable_key, False):
            fn.terminal = True
            fn.direction = direction
            events.append(fn)
            event_names.append(name)

    sol = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(t_start, t_end),
        y0=y_init,
        method="Radau",
        dense_output=True,
        events=events if events else None,
        rtol=1.0e-6,
        atol=[1.0e-8, 1.0e-8, 1.0e-10, 1.0e-10, 1.0e-11, 1.0e-10, 1.0e-10, 1.0e-11],
        max_step=run["max_step"],
    )
    if not sol.success:
        raise RuntimeError(sol.message)

    t_fin, t_fin_mode = earliest_event_hit(sol, event_names)
    if t_fin is None:
        t_fin = float(sol.t[-1])
        t_fin_mode = "end time"

    t_model = build_sample_times(t_start, t_fin, run)
    y_model = sol.sol(t_model)
    return {
        "sol": sol,
        "t_start": t_start,
        "t_fin": t_fin,
        "t_fin_mode": t_fin_mode,
        "t_model": t_model,
        "y_model": y_model,
        "y_fin": sol.sol(t_fin),
    }


def format_summary_lines(result, d, t_days, p, run):
    L_nu_total = d["L_nu_core"] + d["L_nu_burn"]
    L_th_total = d["L_th_core"] + d["L_th_burn"]
    L_ec_total = d["L_ec_core"] + d["L_ec_burn"]
    peak_idx = int(np.argmax(L_nu_total))

    lines = [
        "===== Extended 3-zone toy model summary =====",
        f"t_start            = {run['t_start_days']:.6f} day",
        f"t_end              = {run['t_end_days']:.6f} day",
        f"output_points      = {run['output_points']}",
        f"max_step           = {run['max_step']:.4e} s",
        f"t_fin mode         = {result['t_fin_mode']}",
        f"t_fin              = {result['t_fin'] / 86400.0:.6f} day",
        "",
        f"Initial T_core      = {d['T_core'][0]:.4e} K",
        f"Final T_core        = {d['T_core'][-1]:.4e} K",
        f"Initial Ye_core     = {d['Ye_core'][0]:.4f}",
        f"Final Ye_core       = {d['Ye_core'][-1]:.4f}",
        f"Initial Xsi_core    = {d['Xsi_core'][0]:.4f}",
        f"Final Xsi_core      = {d['Xsi_core'][-1]:.4f}",
        f"Initial Xige_core   = {d['Xige_core'][0]:.4f}",
        f"Final Xige_core     = {d['Xige_core'][-1]:.4f}",
        "",
        f"Initial T_burn      = {d['T_burn'][0]:.4e} K",
        f"Final T_burn        = {d['T_burn'][-1]:.4e} K",
        f"Initial Ye_burn     = {d['Ye_burn'][0]:.4f}",
        f"Final Ye_burn       = {d['Ye_burn'][-1]:.4f}",
        "",
        f"Initial L_nu_total  = {L_nu_total[0]:.4e} erg/s",
        f"Final L_nu_total    = {L_nu_total[-1]:.4e} erg/s",
        f"Peak L_nu_total     = {L_nu_total[peak_idx]:.4e} erg/s",
        f"Peak L_nu time      = {t_days[peak_idx]:.4f} day",
        f"Initial L_ec_total  = {L_ec_total[0]:.4e} erg/s",
        f"Final L_ec_total    = {L_ec_total[-1]:.4e} erg/s",
        f"Initial L_th_total  = {L_th_total[0]:.4e} erg/s",
        f"Final L_th_total    = {L_th_total[-1]:.4e} erg/s",
    ]
    return lines, L_nu_total, L_th_total, L_ec_total


def main():
    args = parse_args()
    params, y0, run, plot = build_configs(args)

    result = solve_model(params, y0, run)
    t_days = result["t_model"] / 86400.0
    d = diagnostics(result["y_model"], params)
    summary_lines, L_nu_total, L_th_total, L_ec_total = format_summary_lines(
        result, d, t_days, params, run
    )
    print("\n".join(summary_lines))

    pre_fin_mask = result["t_model"] <= result["t_fin"] + 1.0e-9
    tau_to_fin_sec = np.maximum(result["t_fin"] - result["t_model"][pre_fin_mask], 1.0)

    fig, axes = plt.subplots(5, 2, figsize=(14, 17), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t_days, d["T_core"] / 1.0e9, lw=2.2, label="core")
    ax.plot(t_days, d["T_burn"] / 1.0e9, lw=2.2, label="burn shell")
    ax.plot(t_days, np.full_like(t_days, params["T_env_fixed"]) / 1.0e9, lw=2.2, label="envelope")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("T [1e9 K]")
    ax.set_title("Temperature")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t_days, d["Xsi_core"], lw=2.2, label="Xsi core")
    ax.plot(t_days, d["Xige_core"], lw=2.2, label="Xige core")
    ax.plot(t_days, d["Xsi_burn"], lw=2.2, label="Xsi burn")
    ax.plot(t_days, d["Xige_burn"], lw=2.2, label="Xige burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("mass fraction")
    ax.set_title("Composition")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t_days, d["Ye_core"], lw=2.2, label="Ye core")
    ax.plot(t_days, d["Ye_burn"], lw=2.2, label="Ye burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("Ye")
    ax.set_title("Electron Fraction")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t_days, d["L_pair_core"] + d["L_pair_burn"], lw=2.2, label="pair")
    ax.plot(t_days, d["L_photo_core"] + d["L_photo_burn"], lw=2.2, label="photo")
    ax.plot(t_days, d["L_plasma_core"] + d["L_plasma_burn"], lw=2.2, label="plasma")
    ax.plot(t_days, L_ec_total, lw=2.4, label="electron capture")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Neutrino Channels")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 0]
    ax.plot(t_days, L_nu_total, lw=2.5, color="k", label="total")
    ax.plot(t_days, L_th_total, lw=2.2, label="thermal total")
    ax.plot(t_days, L_ec_total, lw=2.2, label="EC total")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Total Neutrino Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(t_days, d["L_nuc_core"] + d["L_nuc_burn"], lw=2.5, color="k", label="nuclear total")
    ax.plot(t_days, d["L_nuc_core"], lw=2.2, label="core")
    ax.plot(t_days, d["L_nuc_burn"], lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Nuclear Power")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[3, 0]
    ax.plot(t_days, d["rho_core"], lw=2.2, label="rho core")
    ax.plot(t_days, d["rho_burn"], lw=2.2, label="rho burn")
    ax.plot(t_days, d["rho_env"], lw=2.2, label="rho env")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("density [g/cm^3]")
    ax.set_yscale("log")
    ax.set_title("Density")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[3, 1]
    ax.plot(t_days, d["eta_core"], lw=2.2, label="eta_e core")
    ax.plot(t_days, d["eta_burn"], lw=2.2, label="eta_e burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("degeneracy proxy")
    ax.set_title("Electron Degeneracy Proxy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[4, 0]
    ax.plot(tau_to_fin_sec, L_nu_total[pre_fin_mask], lw=2.4, label="L_nu total")
    ax.plot(tau_to_fin_sec, L_ec_total[pre_fin_mask], lw=2.2, label="L_ec total")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_title("Toward t_fin")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[4, 1]
    ax.axis("off")
    ax.set_title("Finish Diagnostics")
    finish_block = "\n".join(
        [
            f"t_fin mode = {result['t_fin_mode']}",
            f"t_fin [day] = {result['t_fin'] / 86400.0:.6f}",
            f"Xsi_core(fin) = {d['Xsi_core'][-1]:.6f}",
            f"T_core(fin) = {d['T_core'][-1]:.4e} K",
            f"rho_core(fin) = {d['rho_core'][-1]:.4e} g/cm^3",
            f"tau_nu/tau_dyn(fin) = {d['tau_nu_over_tau_dyn_core'][-1]:.6f}",
            f"tau_R/tau_dyn(fin) = {d['tau_R_over_tau_dyn_core'][-1]:.6f}",
            f"tau_ye/tau_dyn(fin) = {d['tau_ye_over_tau_dyn_core'][-1]:.6f}",
        ]
    )
    ax.text(0.0, 1.0, finish_block, va="top", ha="left", family="monospace")

    if plot["result_path"]:
        Path(plot["result_path"]).parent.mkdir(parents=True, exist_ok=True)
        with open(plot["result_path"], "w") as fh:
            fh.write("\n".join(summary_lines) + "\n")

    if plot["figure_path"]:
        Path(plot["figure_path"]).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot["figure_path"], dpi=160)

    if plot["show"]:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
