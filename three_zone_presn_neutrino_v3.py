import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ============================================================
# 3-zone pre-SN toy model, v3
# ------------------------------------------------------------
# Active zones:
#   1. Si-burning core
#   2. Hot burning shell
#
# Passive outer reservoir:
#   3. Envelope / photosphere
#
# Main upgrades in v3:
#   - thermal neutrino processes split into pair/photo/plasma
#   - weak processes include electron capture and beta decay
#   - neutrino outputs tracked in both number and energy luminosity
#   - toy nu_e and anti-nu_e average energies are computed explicitly
#   - t_fin is defined by physics-based events, not only by temperature
#
# This remains a controlled toy model, not a replacement for MESA or a
# reaction-network code. The goal is to keep the structure readable while
# making the neutrino source model much closer to what is discussed in
# pre-SN neutrino papers.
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


params = {
    # --------------------------------------------------------
    # Reference thermodynamic scales
    # --------------------------------------------------------
    "T_ref": 3.0e9,               # [K]
    "rho_thermal_ref": 1.0e7,     # [g / cm^3]
    "rho_weak_ref": 3.0e8,        # [g / cm^3]

    # --------------------------------------------------------
    # Zone masses
    # --------------------------------------------------------
    "M_core": 1.40 * 1.989e33,    # [g]
    "M_burn": 0.80 * 1.989e33,    # [g]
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
    # Burning
    # --------------------------------------------------------
    "q_eff": 4.0e17,              # [erg / g]
    "tau_core_ref": 1.5e6,        # [s]
    "tau_burn_ref": 2.5e6,        # [s]
    "burn_n_core": 14.0,
    "burn_n_burn": 10.0,
    "burn_zone_factor": 0.04,
    "shell_mix_factor": 0.05,

    # --------------------------------------------------------
    # Thermal neutrino emissivities [erg / g / s]
    # --------------------------------------------------------
    "eps_pair_ref": 8.0e10,
    "eps_photo_ref": 4.0e8,
    "eps_plasma_ref": 1.2e9,
    "n_pair": 9.0,
    "n_photo": 8.0,
    "n_plasma": 4.0,
    "nu_factor_burn": 0.10,
    "photo_eta_suppress": 0.35,
    "plasma_eta_turnon": 0.35,

    # --------------------------------------------------------
    # Thermal-process average energies [MeV]
    # These are toy source-spectrum summaries, not microphysical fits.
    # --------------------------------------------------------
    "E_pair_base_MeV": 1.2,
    "E_pair_temp_MeV": 1.8,
    "E_photo_base_MeV": 0.6,
    "E_photo_temp_MeV": 1.0,
    "E_plasma_base_MeV": 0.3,
    "E_plasma_temp_MeV": 0.8,
    "E_thermal_max_MeV": 12.0,

    # Thermal flavor partition: each of nu_e and anti-nu_e gets a
    # fraction of the all-flavor thermal number and energy luminosity.
    "thermal_nue_frac": 1.0 / 6.0,
    "thermal_anue_frac": 1.0 / 6.0,

    # --------------------------------------------------------
    # Weak processes
    # --------------------------------------------------------
    # Rates are interpreted as per-nucleus capture/decay rates [1/s]
    # acting on the toy iron-group reservoir X_IGE.
    "lambda_ec_ref": 5.0e-7,
    "lambda_beta_ref": 1.5e-8,
    "n_ec_rho": 2.0,
    "n_ec_T": 4.0,
    "n_beta_rho": 0.5,
    "n_beta_T": 2.0,
    "eta_ec_center": 1.1,
    "eta_ec_width": 0.35,
    "eta_beta_center": 1.0,
    "eta_beta_width": 0.8,
    "ec_trigger_power": 2.5,
    "ec_density_turnon_power": 1.5,
    "ec_factor_burn": 0.25,
    "beta_factor_burn": 0.12,
    "beta_ye_center": 0.47,
    "beta_ye_width": 0.015,

    # Weak-process average energies [MeV]
    "E_nu_ec_base_MeV": 4.5,
    "E_nu_ec_temp_MeV": 2.0,
    "E_nu_ec_eta_MeV": 0.8,
    "E_nu_beta_base_MeV": 2.5,
    "E_nu_beta_temp_MeV": 1.0,
    "E_nu_beta_eta_MeV": 0.2,
    "E_weak_max_MeV": 18.0,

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
    # Finishing conditions
    # --------------------------------------------------------
    "T_ceiling": 5.5e9,           # [K]
    "Xsi_finish": 0.05,
    "tau_nu_to_tau_dyn_trigger": 10.0,
    "post_fin_step": 300.0,       # [s]
    "tail_steps_after_fin": 0,

    # --------------------------------------------------------
    # Numerical floors
    # --------------------------------------------------------
    "T_floor": 5.0e8,
    "rho_floor": 1.0e-12,
    "tau_floor": 1.0e-3,
    "R_floor": 1.0e7,
    "dR_floor": 1.0e7,
}


y0 = {
    "T_core": 2.90e9,
    "Xsi_core": 0.85,
    "Xige_core": 0.10,
    "Ye_core": 0.490,
    "T_burn": 2.10e9,
    "Xsi_burn": 0.35,
    "Xige_burn": 0.45,
    "Ye_burn": 0.495,
}

t_start = 0.0
t_end = 10.0 * 86400.0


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
    return 1.0 / np.maximum(particles_per_baryon, 1.0e-20)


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


def mean_energy_pair_MeV(T, p):
    Tc = clipped_temperature(T, p)
    E = p["E_pair_base_MeV"] + p["E_pair_temp_MeV"] * (Tc / p["T_ref"])
    return np.clip(E, 0.5, p["E_thermal_max_MeV"])


def mean_energy_photo_MeV(T, p):
    Tc = clipped_temperature(T, p)
    E = p["E_photo_base_MeV"] + p["E_photo_temp_MeV"] * (Tc / p["T_ref"])
    return np.clip(E, 0.2, p["E_thermal_max_MeV"])


def mean_energy_plasma_MeV(T, p):
    Tc = clipped_temperature(T, p)
    E = p["E_plasma_base_MeV"] + p["E_plasma_temp_MeV"] * (Tc / p["T_ref"])
    return np.clip(E, 0.1, p["E_thermal_max_MeV"])


def number_emissivity_from_energy(epsilon_E, E_MeV):
    return epsilon_E / np.maximum(E_MeV * MEV_TO_ERG, 1.0e-99)


def lambda_ec_nucleus(T, rho, Ye, X_ige, zone_factor, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    degeneracy_gate = 1.0 / (
        1.0 + np.exp(-(eta - p["eta_ec_center"]) / p["eta_ec_width"])
    )
    rho_factor = np.maximum(rho / p["rho_weak_ref"], 1.0e-20)
    density_gate = 1.0 - np.exp(-(rho_factor ** p["ec_density_turnon_power"]))
    return (
        p["lambda_ec_ref"]
        * zone_factor
        * rho_factor ** p["n_ec_rho"]
        * (Tc / p["T_ref"]) ** p["n_ec_T"]
        * density_gate
        * degeneracy_gate ** p["ec_trigger_power"]
    )


def lambda_beta_nucleus(T, rho, Ye, X_ige, zone_factor, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    low_deg_gate = 1.0 / (
        1.0 + np.exp((eta - p["eta_beta_center"]) / p["eta_beta_width"])
    )
    neutron_rich_gate = 1.0 / (
        1.0 + np.exp((Ye - p["beta_ye_center"]) / p["beta_ye_width"])
    )
    rho_factor = np.maximum(rho / p["rho_weak_ref"], 1.0e-20)
    return (
        p["lambda_beta_ref"]
        * zone_factor
        * rho_factor ** p["n_beta_rho"]
        * (Tc / p["T_ref"]) ** p["n_beta_T"]
        * low_deg_gate
        * neutron_rich_gate
    )


def mean_energy_ec_MeV(T, rho, Ye, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    E = (
        p["E_nu_ec_base_MeV"]
        + p["E_nu_ec_temp_MeV"] * (Tc / p["T_ref"])
        + p["E_nu_ec_eta_MeV"] * np.maximum(eta - 1.0, 0.0)
    )
    return np.clip(E, 1.0, p["E_weak_max_MeV"])


def mean_energy_beta_MeV(T, rho, Ye, p):
    Tc = clipped_temperature(T, p)
    eta = electron_degeneracy_proxy(rho, Ye, Tc)
    E = (
        p["E_nu_beta_base_MeV"]
        + p["E_nu_beta_temp_MeV"] * (Tc / p["T_ref"])
        + p["E_nu_beta_eta_MeV"] * np.maximum(eta, 0.0)
    )
    return np.clip(E, 0.5, p["E_weak_max_MeV"])


def weak_number_emissivity(lambda_nucleus, X_ige, A_ige):
    return lambda_nucleus * np.clip(X_ige, 0.0, 1.0) / A_ige / m_u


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


def zone_channel_luminosities(T, rho, Ye, X_ige, M_zone, zone_th_factor, zone_ec_factor, zone_beta_factor, p):
    # Thermal energy emissivities.
    eps_pair_E = epsilon_pair(T, rho, zone_th_factor, p)
    eps_photo_E = epsilon_photo(T, rho, Ye, zone_th_factor, p)
    eps_plasma_E = epsilon_plasma(T, rho, Ye, zone_th_factor, p)

    # Thermal mean energies.
    E_pair = mean_energy_pair_MeV(T, p)
    E_photo = mean_energy_photo_MeV(T, p)
    E_plasma = mean_energy_plasma_MeV(T, p)

    # Thermal number emissivities.
    eps_pair_N = number_emissivity_from_energy(eps_pair_E, E_pair)
    eps_photo_N = number_emissivity_from_energy(eps_photo_E, E_photo)
    eps_plasma_N = number_emissivity_from_energy(eps_plasma_E, E_plasma)

    # Weak processes.
    lam_ec = lambda_ec_nucleus(T, rho, Ye, X_ige, zone_ec_factor, p)
    lam_beta = lambda_beta_nucleus(T, rho, Ye, X_ige, zone_beta_factor, p)

    eps_ec_N = weak_number_emissivity(lam_ec, X_ige, p["A_ige"])
    eps_beta_N = weak_number_emissivity(lam_beta, X_ige, p["A_ige"])

    E_ec = mean_energy_ec_MeV(T, rho, Ye, p)
    E_beta = mean_energy_beta_MeV(T, rho, Ye, p)
    eps_ec_E = eps_ec_N * E_ec * MEV_TO_ERG
    eps_beta_E = eps_beta_N * E_beta * MEV_TO_ERG

    # Convert to luminosities.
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

    # Flavor split.
    L_th_total_E = L_pair_E + L_photo_E + L_plasma_E
    L_th_total_N = L_pair_N + L_photo_N + L_plasma_N

    L_nue_E = p["thermal_nue_frac"] * L_th_total_E + L_ec_E
    L_anue_E = p["thermal_anue_frac"] * L_th_total_E + L_beta_E

    L_nue_N = p["thermal_nue_frac"] * L_th_total_N + L_ec_N
    L_anue_N = p["thermal_anue_frac"] * L_th_total_N + L_beta_N

    Eavg_nue = L_nue_E / np.maximum(L_nue_N, 1.0e-99) / MEV_TO_ERG
    Eavg_anue = L_anue_E / np.maximum(L_anue_N, 1.0e-99) / MEV_TO_ERG

    # All-flavor totals kept for structural cooling.
    L_total_E = L_th_total_E + L_ec_E + L_beta_E
    L_total_N = L_th_total_N + L_ec_N + L_beta_N
    Eavg_total = L_total_E / np.maximum(L_total_N, 1.0e-99) / MEV_TO_ERG

    return {
        "lam_ec": lam_ec,
        "lam_beta": lam_beta,
        "eps_pair_E": eps_pair_E,
        "eps_photo_E": eps_photo_E,
        "eps_plasma_E": eps_plasma_E,
        "eps_ec_E": eps_ec_E,
        "eps_beta_E": eps_beta_E,
        "eps_pair_N": eps_pair_N,
        "eps_photo_N": eps_photo_N,
        "eps_plasma_N": eps_plasma_N,
        "eps_ec_N": eps_ec_N,
        "eps_beta_N": eps_beta_N,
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
        "L_nue_E": L_nue_E,
        "L_anue_E": L_anue_E,
        "L_nue_N": L_nue_N,
        "L_anue_N": L_anue_N,
        "Eavg_nue": Eavg_nue,
        "Eavg_anue": Eavg_anue,
        "L_total_E": L_total_E,
        "L_total_N": L_total_N,
        "Eavg_total": Eavg_total,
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
        T_burn, s["Xsi_burn"], p["tau_burn_ref"], p["burn_n_burn"], p["burn_zone_factor"], p
    )

    weak_core = zone_channel_luminosities(
        T_core, rho_core, s["Ye_core"], s["Xige_core"], p["M_core"], 1.0, 1.0, 1.0, p
    )
    weak_burn = zone_channel_luminosities(
        T_burn,
        rho_burn,
        s["Ye_burn"],
        s["Xige_burn"],
        p["M_burn"],
        p["nu_factor_burn"],
        p["ec_factor_burn"],
        p["beta_factor_burn"],
        p,
    )

    L_nuc_core = p["M_core"] * eps_nuc_core
    L_nuc_burn = p["M_burn"] * eps_nuc_burn

    L_cpl_cb = p["C_cpl_cb"] * (T_core - T_burn)
    L_cpl_be = p["C_cpl_be"] * np.maximum(T_burn - p["T_env_fixed"], 0.0)

    # Use all-flavor energy luminosity for structural cooling.
    L_loss_core = weak_core["L_total_E"] + L_cpl_cb - L_nuc_core
    L_loss_burn = weak_burn["L_total_E"] + L_cpl_be - L_cpl_cb - L_nuc_burn

    dInvR_core = 10.0 * L_loss_core / (3.0 * G * M_enc_core**2)
    dInvR_burn = 10.0 * (L_loss_core + L_loss_burn) / (3.0 * G * M_enc_burn_outer**2)

    dR_core_dt = -R_core**2 * dInvR_core
    dR_burn_outer_dt = -R_burn**2 * dInvR_burn
    ddR_burn_dt = dR_burn_outer_dt - dR_core_dt

    tau_dyn_core = 1.0 / np.sqrt(G * rho_core)
    tau_dyn_burn = 1.0 / np.sqrt(G * rho_burn)

    W_core = (3.0 / 5.0) * G * p["M_core"]**2 / R_core
    W_burn = (3.0 / 5.0) * G * M_enc_burn_outer**2 / R_burn
    tau_nu_core = W_core / np.maximum(weak_core["L_total_E"], 1.0e-99)
    tau_nu_burn = W_burn / np.maximum(weak_burn["L_total_E"], 1.0e-99)

    L_env_phot = 4.0 * np.pi * sigma_SB * R_env**2 * T_env**4

    return {
        **s,
        **{f"{k}_core": v for k, v in weak_core.items()},
        **{f"{k}_burn": v for k, v in weak_burn.items()},
        "mu_core": mu_core,
        "mu_burn": mu_burn,
        "T_core": T_core,
        "T_burn": T_burn,
        "T_env": T_env,
        "rho_core": rho_core,
        "rho_burn": rho_burn,
        "rho_env": rho_env,
        "eps_nuc_core": eps_nuc_core,
        "eps_nuc_burn": eps_nuc_burn,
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
        "L_env_phot": L_env_phot,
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

    dlogR_core_dt = d["dR_core_dt"] / np.maximum(d["R_core"], p["R_floor"])
    dlogdR_burn_dt = d["ddR_burn_dt"] / np.maximum(d["dR_burn"], p["dR_floor"])

    dXsi_core_dt = -burn_rate_core
    dXige_core_dt = burn_rate_core
    dYe_core_dt = (
        -d["lam_ec_core"] * d["Xige_core"] / p["A_ige"]
        + d["lam_beta_core"] * d["Xige_core"] / p["A_ige"]
    )

    dXsi_burn_dt = -burn_rate_burn
    dXige_burn_dt = burn_rate_burn
    dYe_burn_dt = (
        -d["lam_ec_burn"] * d["Xige_burn"] / p["A_ige"]
        + d["lam_beta_burn"] * d["Xige_burn"] / p["A_ige"]
    )

    if d["Ye_core"] <= p["Ye_floor"] and dYe_core_dt < 0.0:
        dYe_core_dt = 0.0
    if d["Ye_burn"] <= p["Ye_floor"] and dYe_burn_dt < 0.0:
        dYe_burn_dt = 0.0
    if d["Ye_core"] >= p["Ye_ceiling"] and dYe_core_dt > 0.0:
        dYe_core_dt = 0.0
    if d["Ye_burn"] >= p["Ye_ceiling"] and dYe_burn_dt > 0.0:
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


def core_timescale_event(t, y):
    d = diagnostics(y, params)
    return float(d["tau_nu_core"] - params["tau_nu_to_tau_dyn_trigger"] * d["tau_dyn_core"])


def fuel_finish_event(t, y):
    d = diagnostics(y, params)
    return float(d["Xsi_core"] - params["Xsi_finish"])


def ceiling_event(t, y):
    d = diagnostics(y, params)
    return float(d["T_core"] - params["T_ceiling"])


core_timescale_event.terminal = True
core_timescale_event.direction = -1
fuel_finish_event.terminal = True
fuel_finish_event.direction = -1
ceiling_event.terminal = True
ceiling_event.direction = 1


def build_initial_state(p, init):
    mu_core_0 = mean_molecular_weight(
        init["Xsi_core"], init["Xige_core"], init["Ye_core"], p["A_other_core"], p
    )
    mu_burn_0 = mean_molecular_weight(
        init["Xsi_burn"], init["Xige_burn"], init["Ye_burn"], p["A_other_burn"], p
    )

    R_core_0 = 1.0 / invR_from_T(
        init["T_core"], p["M_core"], mu_core_0, p["virial_alpha_core"]
    )
    R_burn_0 = 1.0 / invR_from_T(
        init["T_burn"], p["M_core"] + 0.5 * p["M_burn"], mu_burn_0, p["virial_alpha_burn"]
    )

    if not (R_core_0 < R_burn_0 < p["R_env_fixed"]):
        raise RuntimeError("Initial radii are not properly ordered.")

    return np.array([
        np.log(R_core_0),
        np.log(R_burn_0 - R_core_0),
        init["Xsi_core"],
        init["Xige_core"],
        init["Ye_core"],
        init["Xsi_burn"],
        init["Xige_burn"],
        init["Ye_burn"],
    ], dtype=float)


def solve_model(p, init):
    y_init = build_initial_state(p, init)

    sol_pre = solve_ivp(
        fun=lambda t, y: rhs(t, y, p),
        t_span=(t_start, t_end),
        y0=y_init,
        method="Radau",
        dense_output=True,
        events=[core_timescale_event, fuel_finish_event, ceiling_event],
        rtol=5.0e-8,
        atol=[1.0e-9, 1.0e-9, 5.0e-12, 5.0e-12, 5.0e-13, 5.0e-12, 5.0e-12, 5.0e-13],
        max_step=1800.0,
    )
    if not sol_pre.success:
        raise RuntimeError(sol_pre.message)

    event_names = [
        "tau_nu/tau_dyn trigger",
        "Xsi core finish trigger",
        "temperature ceiling safety",
    ]
    hits = [(arr[0], name) for arr, name in zip(sol_pre.t_events, event_names) if len(arr) > 0]
    if hits:
        hits.sort(key=lambda x: x[0])
        t_fin, t_fin_mode = hits[0]
        ceiling_reached = (t_fin_mode == "temperature ceiling safety")
    else:
        t_fin = float(sol_pre.t[-1])
        t_fin_mode = "provisional end time"
        ceiling_reached = False

    # Optional very short post-finish tail.
    post_step = p["post_fin_step"]
    post_steps = int(p["tail_steps_after_fin"])
    sol_post = None
    t_stop = t_fin
    if post_steps > 0:
        y_fin = sol_pre.sol(t_fin)
        t_stop = min(t_fin + post_step * post_steps, t_end)
        if t_stop > t_fin:
            sol_post = solve_ivp(
                fun=lambda t, y: rhs(t, y, p),
                t_span=(t_fin, t_stop),
                y0=y_fin,
                method="Radau",
                dense_output=True,
                rtol=1.0e-8,
                atol=[1.0e-10, 1.0e-10, 1.0e-12, 1.0e-12, 1.0e-13, 1.0e-12, 1.0e-12, 1.0e-13],
                max_step=post_step,
            )
            if not sol_post.success:
                raise RuntimeError(sol_post.message)

    # Custom output grid with high resolution near t_fin.
    pre_linear_end = max(t_fin - 2.0 * 86400.0, 0.0)
    if pre_linear_end > 0.0:
        t_linear = np.linspace(0.0, pre_linear_end, 800, endpoint=False)
    else:
        t_linear = np.array([], dtype=float)

    span_dense = max(t_fin - pre_linear_end, 1.0)
    tau_dense = np.geomspace(span_dense, 1.0, 1200)
    t_dense = np.sort(t_fin - tau_dense)
    t_pre_eval = np.unique(np.concatenate([t_linear, t_dense, [t_fin]]))
    t_pre_eval = t_pre_eval[(t_pre_eval >= t_start) & (t_pre_eval <= t_fin)]

    y_pre = sol_pre.sol(t_pre_eval)
    if sol_post is not None:
        t_post_eval = t_fin + post_step * np.arange(1, post_steps + 1, dtype=float)
        t_post_eval = t_post_eval[t_post_eval <= t_stop + 1.0e-9]
        if len(t_post_eval) > 0:
            y_post = sol_post.sol(t_post_eval)
            t_model = np.concatenate([t_pre_eval, t_post_eval])
            y_model = np.concatenate([y_pre, y_post], axis=1)
        else:
            t_model = t_pre_eval
            y_model = y_pre
    else:
        t_model = t_pre_eval
        y_model = y_pre

    return {
        "sol_pre": sol_pre,
        "sol_post": sol_post,
        "t_fin": float(t_fin),
        "t_stop": float(t_stop),
        "t_fin_mode": t_fin_mode,
        "ceiling_reached": ceiling_reached,
        "t_model": t_model,
        "y_model": y_model,
    }


def summarize(result, p):
    t_model = result["t_model"]
    y_model = result["y_model"]
    d = diagnostics(y_model, p)

    L_nue_N_total = d["L_nue_N_core"] + d["L_nue_N_burn"]
    L_anue_N_total = d["L_anue_N_core"] + d["L_anue_N_burn"]
    L_total_N = d["L_total_N_core"] + d["L_total_N_burn"]

    L_nue_E_total = d["L_nue_E_core"] + d["L_nue_E_burn"]
    L_anue_E_total = d["L_anue_E_core"] + d["L_anue_E_burn"]
    L_total_E = d["L_total_E_core"] + d["L_total_E_burn"]

    Eavg_nue_total = L_nue_E_total / np.maximum(L_nue_N_total, 1.0e-99) / MEV_TO_ERG
    Eavg_anue_total = L_anue_E_total / np.maximum(L_anue_N_total, 1.0e-99) / MEV_TO_ERG

    return {
        "t_days": t_model / 86400.0,
        "diag": d,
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

    t_days = s["t_days"]
    pre_fin_mask = result["t_model"] <= result["t_fin"] + 1.0e-9
    tau_to_fin_sec = np.maximum(result["t_fin"] - result["t_model"][pre_fin_mask], 1.0)

    print("===== 3-zone pre-SN neutrino v3 summary =====")
    print(f"t_fin mode          = {result['t_fin_mode']}")
    print(f"t_fin               = {result['t_fin'] / 86400.0:.6f} day")
    print(f"ceiling reached     = {result['ceiling_reached']}")
    print()
    print(f"Initial T_core      = {d['T_core'][0]:.4e} K")
    print(f"Final T_core        = {d['T_core'][-1]:.4e} K")
    print(f"Initial Xsi_core    = {d['Xsi_core'][0]:.4f}")
    print(f"Final Xsi_core      = {d['Xsi_core'][-1]:.4f}")
    print(f"Initial Ye_core     = {d['Ye_core'][0]:.4f}")
    print(f"Final Ye_core       = {d['Ye_core'][-1]:.4f}")
    print()
    print(f"Final L_nue_N       = {s['L_nue_N_total'][-1]:.4e} 1/s")
    print(f"Final L_anue_N      = {s['L_anue_N_total'][-1]:.4e} 1/s")
    print(f"Final Eavg_nue      = {s['Eavg_nue_total'][-1]:.3f} MeV")
    print(f"Final Eavg_anue     = {s['Eavg_anue_total'][-1]:.3f} MeV")
    print(f"Final L_total_E     = {s['L_total_E'][-1]:.4e} erg/s")

    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t_days, d["T_core"] / 1.0e9, lw=2.2, label="core")
    ax.plot(t_days, d["T_burn"] / 1.0e9, lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("T [1e9 K]")
    ax.set_title("Temperature")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t_days, d["Xsi_core"], lw=2.2, label="Xsi core")
    ax.plot(t_days, d["Xige_core"], lw=2.2, label="Xige core")
    ax.plot(t_days, d["Ye_core"], lw=2.2, label="Ye core")
    ax.plot(t_days, d["Xsi_burn"], lw=2.2, ls="--", label="Xsi burn")
    ax.plot(t_days, d["Xige_burn"], lw=2.2, ls="--", label="Xige burn")
    ax.plot(t_days, d["Ye_burn"], lw=2.2, ls="--", label="Ye burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("composition / Ye")
    ax.set_title("Composition")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2)

    ax = axes[1, 0]
    ax.plot(t_days, s["L_total_E"], lw=2.5, color="k", label="all-flavor total")
    ax.plot(t_days, s["L_nue_E_total"], lw=2.2, label=r"$L^E_{\nu_e}$")
    ax.plot(t_days, s["L_anue_E_total"], lw=2.2, label=r"$L^E_{\bar{\nu}_e}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("energy luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Energy Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t_days, s["L_total_N"], lw=2.5, color="k", label="all-flavor total")
    ax.plot(t_days, s["L_nue_N_total"], lw=2.2, label=r"$L^N_{\nu_e}$")
    ax.plot(t_days, s["L_anue_N_total"], lw=2.2, label=r"$L^N_{\bar{\nu}_e}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("number luminosity [1/s]")
    ax.set_yscale("log")
    ax.set_title("Number Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 0]
    ax.plot(t_days, s["Eavg_nue_total"], lw=2.2, label=r"$\langle E_{\nu_e}\rangle$")
    ax.plot(t_days, s["Eavg_anue_total"], lw=2.2, label=r"$\langle E_{\bar{\nu}_e}\rangle$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("average energy [MeV]")
    ax.set_title("Average Energies")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2, 1]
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

    plt.show()


if __name__ == "__main__":
    main()
