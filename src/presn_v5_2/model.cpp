#include "presn_v5_2/presn.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace presn_v5_2 {

double clipped_temperature(double T, const Params& p) {
    return clip(T, p.T_floor, p.T_clip_max);
}

double clipped_ye(double Ye, const Params& p) {
    return clip(Ye, p.Ye_floor, p.Ye_ceiling);
}

double finite_event_threshold(double value) {
    if (std::isfinite(value)) {
        return value;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

double temperature_state_ceiling(const Params& p) {
    if (p.T_state_max == "clip") {
        return p.T_clip_max;
    }
    if (p.T_state_max.empty() || p.T_state_max == "none") {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return std::stod(p.T_state_max);
    } catch (const std::exception&) {
        throw std::runtime_error("Unknown T_state_max mode: " + p.T_state_max);
    }
}

double raw_dynamic_temperature_stop(const Params& p) {
    if (p.dynamic_raw_T_stop == "state") {
        return temperature_state_ceiling(p);
    }
    if (p.dynamic_raw_T_stop.empty() || p.dynamic_raw_T_stop == "none") {
        return std::numeric_limits<double>::infinity();
    }
    try {
        return std::stod(p.dynamic_raw_T_stop);
    } catch (const std::exception&) {
        throw std::runtime_error("Unknown dynamic_raw_T_stop mode: " + p.dynamic_raw_T_stop);
    }
}

bool is_dynamic_state(const State& y) {
    return y.size() == 20;
}

bool is_quasi_static_thermo_state(const State& y) {
    return y.size() == 18;
}

SpeciesPack clip_species(double Xsi, double Xfe, double Xco, double Xni, double Xco56, double Xfe55, double Ye, const Params& p) {
    SpeciesPack species;
    species.Xsi = clip(Xsi, 0.0, 1.0);
    const double remaining = std::max(1.0 - species.Xsi, 0.0);
    const double raw_fe = std::max(Xfe, 0.0);
    const double raw_co = std::max(Xco, 0.0);
    const double raw_ni = std::max(Xni, 0.0);
    const double raw_co56 = std::max(Xco56, 0.0);
    const double raw_fe55 = std::max(Xfe55, 0.0);
    const double raw_sum = raw_fe + raw_co + raw_ni + raw_co56 + raw_fe55;
    const double scale = raw_sum > remaining ? remaining / std::max(raw_sum, 1.0e-99) : 1.0;
    species.Xfe = raw_fe * scale;
    species.Xco = raw_co * scale;
    species.Xni = raw_ni * scale;
    species.Xco56 = raw_co56 * scale;
    species.Xfe55 = raw_fe55 * scale;
    species.Xother = clip(1.0 - species.Xsi - species.Xfe - species.Xco - species.Xni - species.Xco56 - species.Xfe55, 0.0, 1.0);
    species.Xige = Xige_total(species.Xfe, species.Xco, species.Xni, species.Xco56, species.Xfe55);
    species.Ye = clipped_ye(Ye, p);
    return species;
}

double Xige_total(double Xfe, double Xco, double Xni, double Xco56, double Xfe55) {
    return std::max(Xfe, 0.0) + std::max(Xco, 0.0) + std::max(Xni, 0.0) + std::max(Xco56, 0.0) + std::max(Xfe55, 0.0);
}

double mean_molecular_weight(const SpeciesPack& species, double A_other, const Params& p) {
    const double particles_per_baryon =
        species.Xsi / p.A_si +
        species.Xfe / p.A_fe +
        species.Xco / p.A_co +
        species.Xni / p.A_ni +
        species.Xco56 / p.A_co56 +
        species.Xfe55 / p.A_fe55 +
        species.Xother / A_other +
        species.Ye;
    return 1.0 / std::max(particles_per_baryon, 1.0e-20);
}

double mean_atomic_weight(const SpeciesPack& species, double A_other, const Params& p) {
    const double nuclei_per_baryon =
        species.Xsi / p.A_si +
        species.Xfe / p.A_fe +
        species.Xco / p.A_co +
        species.Xni / p.A_ni +
        species.Xco56 / p.A_co56 +
        species.Xfe55 / p.A_fe55 +
        species.Xother / A_other;
    return 1.0 / std::max(nuclei_per_baryon, 1.0e-20);
}

double mean_charge(const SpeciesPack& species, double A_other, const Params& p) {
    return species.Ye * mean_atomic_weight(species, A_other, p);
}

double mean_energy_pair_MeV(double T, const Params& p) {
    return std::min(p.E_pair_base_MeV + p.E_pair_temp_MeV * (T / p.T_ref), p.E_thermal_max_MeV);
}

double mean_energy_photo_MeV(double T, const Params& p) {
    return std::min(p.E_photo_base_MeV + p.E_photo_temp_MeV * (T / p.T_ref), p.E_thermal_max_MeV);
}

double mean_energy_plasma_MeV(double T, const Params& p) {
    return std::min(p.E_plasma_base_MeV + p.E_plasma_temp_MeV * (T / p.T_ref), p.E_thermal_max_MeV);
}

double number_emissivity_from_energy(double epsilon_E, double E_MeV) {
    return epsilon_E / std::max(E_MeV * MEV_TO_ERG, 1.0e-99);
}

double weak_number_emissivity(double rate_nucleus, double X_group, double A_group) {
    return rate_nucleus * std::max(X_group, 0.0) / std::max(A_group * m_u, 1.0e-99);
}

double invR_from_T(double T, double M_enclosed, double mu, double virial_alpha) {
    return k_B * T / std::max(virial_alpha * mu * m_u * G * M_enclosed, 1.0e-99);
}

double shell_mid_radius(double R_inner, double R_outer) {
    return std::pow(0.5 * (std::pow(R_inner, 3.0) + std::pow(R_outer, 3.0)), 1.0 / 3.0);
}

double tau_burn(double T, double tau_ref, double burn_n, const Params& p) {
    return tau_ref * std::pow(std::max(T / p.T_ref, 1.0e-20), -burn_n);
}

double epsilon_pair(double T, double rho, double zone_factor, const Params& p) {
    return zone_factor * p.eps_pair_ref *
           std::pow(std::max(T / p.T_ref, 1.0e-20), p.n_pair) *
           std::pow(std::max(rho / p.rho_thermal_ref, 1.0e-20), -1.0);
}

double epsilon_photo(double T, double rho, double eta_e, double zone_factor, const Params& p) {
    return zone_factor * p.eps_photo_ref *
           std::pow(std::max(T / p.T_ref, 1.0e-20), p.n_photo) *
           std::pow(std::max(rho / p.rho_thermal_ref, 1.0e-20), -0.5) *
           std::exp(-p.photo_eta_suppress * std::max(eta_e, 0.0));
}

double epsilon_plasma(double T, double rho, double eta_e, double zone_factor, const Params& p) {
    return zone_factor * p.eps_plasma_ref *
           std::pow(std::max(T / p.T_ref, 1.0e-20), p.n_plasma) *
           std::pow(std::max(rho / p.rho_thermal_ref, 1.0e-20), 1.0) *
           (1.0 - std::exp(-p.plasma_eta_turnon * std::max(eta_e, 0.0)));
}

double epsilon_nuc(double T, double Xsi, double tau_ref, double burn_n, double zone_burn_factor, const Params& p) {
    return p.q_eff * zone_burn_factor * clip(Xsi, 0.0, 1.0) / tau_burn(T, tau_ref, burn_n, p);
}

double core_radius_from_density(double rho, double M_core, const Params& p) {
    return std::pow(3.0 * M_core / (4.0 * M_PI * std::max(rho, p.rho_floor)), 1.0 / 3.0);
}

double burn_outer_radius_from_density(double R_core, double rho_burn, double M_burn, const Params& p) {
    return std::pow(
        std::pow(R_core, 3.0) + 3.0 * M_burn / (4.0 * M_PI * std::max(rho_burn, p.rho_floor)),
        1.0 / 3.0
    );
}

double zone_entropy_from_eos(
    const std::string& zone,
    double rho,
    double T,
    double Xsi,
    double Ye,
    const Params& p,
    const Resources& res
) {
    const EosQuery eos = res.eos.query(zone, std::log10(std::max(rho, p.rho_floor)), std::log10(clipped_temperature(T, p)), Xsi, clipped_ye(Ye, p));
    return std::exp(eos.lnS);
}

double temperature_from_rho_entropy(
    const std::string& zone,
    double rho,
    double s_target,
    double Xsi,
    double Ye,
    double T_hint,
    const Params& p,
    const Resources& res
) {
    const double rho_c = std::max(rho, p.rho_floor);
    const double s_c = std::max(s_target, 1.0e-99);
    const double logT_hint = std::isfinite(T_hint) ? std::log10(clipped_temperature(T_hint, p)) : std::numeric_limits<double>::quiet_NaN();
    const double logT = res.eos.invert_logT_from_entropy(
        zone,
        std::log10(rho_c),
        std::log(s_c),
        Xsi,
        clipped_ye(Ye, p),
        logT_hint
    );
    return std::pow(10.0, logT);
}

RouteRates approx21_route_rates(double T, const Params& p, const Resources& res) {
    const double T9 = std::max(T / 1.0e9, 1.0e-6);
    const double k_si_ap = res.reaclib.rate({"he4", "si28"}, {"p", "p31"}, T9);
    const double k_p31_pg = res.reaclib.rate({"p", "p31"}, {"s32"}, T9);
    const double k_fe_ap = res.reaclib.rate({"he4", "fe52"}, {"p", "co55"}, T9);
    const double k_co_pg = res.reaclib.rate({"p", "co55"}, {"ni56"}, T9);
    const double k_si_eff = std::sqrt(std::max(k_si_ap, 1.0e-99) * std::max(k_p31_pg, 1.0e-99));
    return {
        k_si_eff / std::max(p.burn_route_si_ref, 1.0e-99),
        k_fe_ap / std::max(p.burn_route_fe_ref, 1.0e-99),
        k_co_pg / std::max(p.burn_route_co_ref, 1.0e-99),
    };
}

ZoneLuminosities zone_neutrino_luminosities(
    double T,
    double rho,
    const SpeciesPack& species,
    double A_other,
    double M_zone,
    double eta_e,
    double zone_th_factor,
    double zone_ec_factor,
    double zone_beta_factor,
    const Params& p,
    const Resources& res
) {
    const double abar = mean_atomic_weight(species, A_other, p);
    const double eps_pair_E = epsilon_pair(T, rho, zone_th_factor, p);
    const double eps_photo_E = epsilon_photo(T, rho, eta_e, zone_th_factor, p);
    const double eps_plasma_E = epsilon_plasma(T, rho, eta_e, zone_th_factor, p);
    const double E_pair = mean_energy_pair_MeV(T, p);
    const double E_photo = mean_energy_photo_MeV(T, p);
    const double E_plasma = mean_energy_plasma_MeV(T, p);
    const double eps_pair_N = number_emissivity_from_energy(eps_pair_E, E_pair);
    const double eps_photo_N = number_emissivity_from_energy(eps_photo_E, E_photo);
    const double eps_plasma_N = number_emissivity_from_energy(eps_plasma_E, E_plasma);

    const WeakQuery weak_ni56 = res.weak.query("ni56 co56   by positron emission and electron capture; LMP", rho, species.Ye, T);
    const WeakQuery weak_co55 = res.weak.query("co55 fe55   by positron emission and electron capture; LMP", rho, species.Ye, T);

    const double r_ec_ni = zone_ec_factor * weak_ni56.lambda_forward;
    const double r_beta_co56 = zone_beta_factor * weak_ni56.lambda_reverse;
    const double r_ec_co55 = zone_ec_factor * weak_co55.lambda_forward;
    const double r_beta_fe55 = zone_beta_factor * weak_co55.lambda_reverse;

    const double eps_ec_N =
        weak_number_emissivity(r_ec_ni, species.Xni, p.A_ni) +
        weak_number_emissivity(r_ec_co55, species.Xco, p.A_co);
    const double eps_beta_N =
        weak_number_emissivity(r_beta_co56, species.Xco56, p.A_co56) +
        weak_number_emissivity(r_beta_fe55, species.Xfe55, p.A_fe55);

    const double eps_ec_E = (
        zone_ec_factor * weak_ni56.eps_forward_MeV_per_nucleus_s * species.Xni / p.A_ni / m_u +
        zone_ec_factor * weak_co55.eps_forward_MeV_per_nucleus_s * species.Xco / p.A_co / m_u
    ) * MEV_TO_ERG;
    const double eps_beta_E = (
        zone_beta_factor * weak_ni56.eps_reverse_MeV_per_nucleus_s * species.Xco56 / p.A_co56 / m_u +
        zone_beta_factor * weak_co55.eps_reverse_MeV_per_nucleus_s * species.Xfe55 / p.A_fe55 / m_u
    ) * MEV_TO_ERG;

    ZoneLuminosities lum;
    lum.lam_ec = 0.5 * (r_ec_ni + r_ec_co55);
    lum.lam_beta = 0.5 * (r_beta_co56 + r_beta_fe55);
    lum.r_ec_co55 = r_ec_co55;
    lum.r_ec_ni56 = r_ec_ni;
    lum.r_beta_fe55 = r_beta_fe55;
    lum.r_beta_co56 = r_beta_co56;
    lum.L_pair_E = M_zone * eps_pair_E;
    lum.L_photo_E = M_zone * eps_photo_E;
    lum.L_plasma_E = M_zone * eps_plasma_E;
    lum.L_ec_E = M_zone * eps_ec_E;
    lum.L_beta_E = M_zone * eps_beta_E;
    lum.L_pair_N = M_zone * eps_pair_N;
    lum.L_photo_N = M_zone * eps_photo_N;
    lum.L_plasma_N = M_zone * eps_plasma_N;
    lum.L_ec_N = M_zone * eps_ec_N;
    lum.L_beta_N = M_zone * eps_beta_N;
    lum.L_th_total_E = lum.L_pair_E + lum.L_photo_E + lum.L_plasma_E;
    lum.L_th_total_N = lum.L_pair_N + lum.L_photo_N + lum.L_plasma_N;
    lum.L_weak_total_E = lum.L_ec_E + lum.L_beta_E;
    lum.L_weak_total_N = lum.L_ec_N + lum.L_beta_N;
    lum.L_thermal_nue_E = p.thermal_nue_frac * lum.L_th_total_E;
    lum.L_thermal_anue_E = p.thermal_anue_frac * lum.L_th_total_E;
    lum.L_thermal_nue_N = p.thermal_nue_frac * lum.L_th_total_N;
    lum.L_thermal_anue_N = p.thermal_anue_frac * lum.L_th_total_N;
    lum.L_weak_nue_E = lum.L_ec_E;
    lum.L_weak_anue_E = lum.L_beta_E;
    lum.L_weak_nue_N = lum.L_ec_N;
    lum.L_weak_anue_N = lum.L_beta_N;
    lum.L_nue_E = lum.L_thermal_nue_E + lum.L_weak_nue_E;
    lum.L_anue_E = lum.L_thermal_anue_E + lum.L_weak_anue_E;
    lum.L_nue_N = lum.L_thermal_nue_N + lum.L_weak_nue_N;
    lum.L_anue_N = lum.L_thermal_anue_N + lum.L_weak_anue_N;
    lum.L_total_E = lum.L_th_total_E + lum.L_weak_total_E;
    lum.L_total_N = lum.L_th_total_N + lum.L_weak_total_N;
    (void)abar;
    return lum;
}

UnpackedState unpack_state(const State& y, const Params& p, const Resources& res) {
    UnpackedState out;
    out.dynamic_state = is_dynamic_state(y);
    out.quasi_static_thermo_state = is_quasi_static_thermo_state(y);

    if (out.dynamic_state) {
        const double logR_core = clip(y[0], std::log(p.R_floor), std::log(std::max(p.R_env_fixed, p.R_floor)));
        const double logdR_burn = clip(y[2], std::log(p.dR_floor), std::log(std::max(p.R_env_fixed, p.dR_floor)));
        out.R_core = std::max(std::exp(logR_core), p.R_floor);
        out.dR_burn = std::max(std::exp(logdR_burn), p.dR_floor);
        out.R_burn = out.R_core + out.dR_burn;
        out.R_env = std::max(p.R_env_fixed, out.R_burn + p.dR_floor);
        out.v_core = y[1];
        out.v_burn = y[3];
        out.rho_core_state = std::max(p.rho_floor, 3.0 * p.M_core / (4.0 * M_PI * std::pow(out.R_core, 3.0)));
        out.rho_burn_state = std::max(p.rho_floor, 3.0 * p.M_burn / (4.0 * M_PI * (std::pow(out.R_burn, 3.0) - std::pow(out.R_core, 3.0))));
        out.s_core_state = std::max(std::exp(y[4]), 1.0e-99);
        out.s_burn_state = std::max(std::exp(y[5]), 1.0e-99);
        out.core = clip_species(y[8], y[9], y[10], y[11], y[12], y[13], y[6], p);
        out.burn = clip_species(y[14], y[15], y[16], y[17], y[18], y[19], y[7], p);
        out.T_core_state = temperature_from_rho_entropy("core", out.rho_core_state, out.s_core_state, out.core.Xsi, out.core.Ye, std::numeric_limits<double>::quiet_NaN(), p, res);
        out.T_burn_state = temperature_from_rho_entropy("burn", out.rho_burn_state, out.s_burn_state, out.burn.Xsi, out.burn.Ye, std::numeric_limits<double>::quiet_NaN(), p, res);
        return out;
    }

    if (out.quasi_static_thermo_state) {
        out.rho_core_state = std::max(std::exp(y[0]), p.rho_floor);
        out.rho_burn_state = std::max(std::exp(y[1]), p.rho_floor);
        out.R_core = core_radius_from_density(out.rho_core_state, p.M_core, p);
        out.R_burn = burn_outer_radius_from_density(out.R_core, out.rho_burn_state, p.M_burn, p);
        out.dR_burn = std::max(out.R_burn - out.R_core, p.dR_floor);
        out.R_env = std::max(p.R_env_fixed, out.R_burn + p.dR_floor);
        out.s_core_state = std::max(std::exp(y[2]), 1.0e-99);
        out.s_burn_state = std::max(std::exp(y[3]), 1.0e-99);
        out.core = clip_species(y[6], y[7], y[8], y[9], y[10], y[11], y[4], p);
        out.burn = clip_species(y[12], y[13], y[14], y[15], y[16], y[17], y[5], p);
        out.T_core_state = temperature_from_rho_entropy("core", out.rho_core_state, out.s_core_state, out.core.Xsi, out.core.Ye, std::numeric_limits<double>::quiet_NaN(), p, res);
        out.T_burn_state = temperature_from_rho_entropy("burn", out.rho_burn_state, out.s_burn_state, out.burn.Xsi, out.burn.Ye, std::numeric_limits<double>::quiet_NaN(), p, res);
        return out;
    }

    throw std::runtime_error("Unsupported state size: " + std::to_string(y.size()));
}

Diagnostics diagnostics(const State& y, const Params& p, const Resources& res) {
    Diagnostics d;
    d.s = unpack_state(y, p, res);

    const double R_mid_burn = shell_mid_radius(d.s.R_core, d.s.R_burn);
    const double M_enc_core = p.M_core;
    const double M_enc_burn_outer = p.M_core + p.M_burn;

    d.mu_core = mean_molecular_weight(d.s.core, p.A_other_core, p);
    d.mu_burn = mean_molecular_weight(d.s.burn, p.A_other_burn, p);
    d.T_core = d.s.T_core_state;
    d.T_burn = d.s.T_burn_state;
    d.T_env = p.T_env_fixed;
    d.route_core = approx21_route_rates(d.T_core, p, res);
    d.route_burn = approx21_route_rates(d.T_burn, p, res);

    d.rho_core = d.s.rho_core_state;
    d.rho_burn = d.s.rho_burn_state;
    d.rho_env = std::max(p.rho_floor, 3.0 * p.M_env / (4.0 * M_PI * (std::pow(d.s.R_env, 3.0) - std::pow(d.s.R_burn, 3.0))));

    const EosQuery eos_core = res.eos.query("core", std::log10(d.rho_core), std::log10(d.T_core), d.s.core.Xsi, d.s.core.Ye);
    const EosQuery eos_burn = res.eos.query("burn", std::log10(d.rho_burn), std::log10(d.T_burn), d.s.burn.Xsi, d.s.burn.Ye);
    d.Pgas_core = std::exp(eos_core.lnPgas);
    d.Pgas_burn = std::exp(eos_burn.lnPgas);
    d.e_core = std::exp(eos_core.lnE);
    d.e_burn = std::exp(eos_burn.lnE);
    d.s_core = std::exp(eos_core.lnS);
    d.s_burn = std::exp(eos_burn.lnS);
    d.cv_core = eos_core.Cv;
    d.cv_burn = eos_burn.Cv;
    d.gamma1_core = eos_core.gamma1;
    d.gamma1_burn = eos_burn.gamma1;
    d.eta_e_core = eos_core.eta;
    d.eta_e_burn = eos_burn.eta;

    d.eps_nuc_core = epsilon_nuc(d.T_core, d.s.core.Xsi, p.tau_core_ref, p.burn_n_core, 1.0, p);
    d.eps_nuc_burn = epsilon_nuc(d.T_burn, d.s.burn.Xsi, p.tau_burn_ref, p.burn_n_burn, p.burn_zone_factor, p);

    d.nu_core = zone_neutrino_luminosities(d.T_core, d.rho_core, d.s.core, p.A_other_core, p.M_core, d.eta_e_core, 1.0, 1.0, 1.0, p, res);
    d.nu_burn = zone_neutrino_luminosities(d.T_burn, d.rho_burn, d.s.burn, p.A_other_burn, p.M_burn, d.eta_e_burn, p.nu_factor_burn, p.ec_factor_burn, p.beta_factor_burn, p, res);

    d.L_nuc_core = p.M_core * d.eps_nuc_core;
    d.L_nuc_burn = p.M_burn * d.eps_nuc_burn;
    d.L_cpl_cb = p.C_cpl_cb * (d.T_core - d.T_burn);
    d.L_cpl_be = p.C_cpl_be * std::max(d.T_burn - p.T_env_fixed, 0.0);
    d.L_loss_core = d.nu_core.L_total_E + d.L_cpl_cb - d.L_nuc_core;
    d.L_loss_burn = d.nu_burn.L_total_E + d.L_cpl_be - d.L_cpl_cb - d.L_nuc_burn;

    if (d.s.dynamic_state) {
        d.dR_core_dt = d.s.v_core;
        d.dR_burn_outer_dt = d.s.v_burn;
        d.ddR_burn_dt = d.dR_burn_outer_dt - d.dR_core_dt;
    } else {
        const double dInvR_core = 10.0 * d.L_loss_core / (3.0 * G * M_enc_core * M_enc_core);
        const double dInvR_burn = 10.0 * (d.L_loss_core + d.L_loss_burn) / (3.0 * G * M_enc_burn_outer * M_enc_burn_outer);
        d.dR_core_dt = -std::pow(d.s.R_core, 2.0) * dInvR_core;
        d.dR_burn_outer_dt = -std::pow(d.s.R_burn, 2.0) * dInvR_burn;
        d.ddR_burn_dt = d.dR_burn_outer_dt - d.dR_core_dt;
    }

    d.tau_dyn_core = 1.0 / std::sqrt(G * d.rho_core);
    d.tau_dyn_burn = 1.0 / std::sqrt(G * d.rho_burn);
    const double W_core = (3.0 / 5.0) * G * p.M_core * p.M_core / d.s.R_core;
    const double W_burn = (3.0 / 5.0) * G * M_enc_burn_outer * M_enc_burn_outer / d.s.R_burn;
    d.tau_nu_core = W_core / std::max(d.nu_core.L_total_E, 1.0e-99);
    d.tau_nu_burn = W_burn / std::max(d.nu_burn.L_total_E, 1.0e-99);

    const double burn_rate_core = d.route_core.si_scale * d.s.core.Xsi / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.route_burn.si_scale * d.s.burn.Xsi / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = d.route_core.fe_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = d.route_core.co_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = d.route_burn.fe_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = d.route_burn.co_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);

    const double dXfe_core_dt = burn_rate_core - lam_fe_core * d.s.core.Xfe;
    const double dXco_core_dt = lam_fe_core * d.s.core.Xfe - lam_co_core * d.s.core.Xco - d.nu_core.r_ec_co55 * d.s.core.Xco + d.nu_core.r_beta_fe55 * d.s.core.Xfe55;
    const double dXni_core_dt = lam_co_core * d.s.core.Xco - d.nu_core.r_ec_ni56 * d.s.core.Xni + d.nu_core.r_beta_co56 * d.s.core.Xco56;
    const double dXco56_core_dt = d.nu_core.r_ec_ni56 * d.s.core.Xni - d.nu_core.r_beta_co56 * d.s.core.Xco56;
    const double dXfe55_core_dt = d.nu_core.r_ec_co55 * d.s.core.Xco - d.nu_core.r_beta_fe55 * d.s.core.Xfe55;

    const double dXfe_burn_dt = burn_rate_burn - lam_fe_burn * d.s.burn.Xfe;
    const double dXco_burn_dt = lam_fe_burn * d.s.burn.Xfe - lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_co55 * d.s.burn.Xco + d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55;
    const double dXni_burn_dt = lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_ni56 * d.s.burn.Xni + d.nu_burn.r_beta_co56 * d.s.burn.Xco56;
    const double dXco56_burn_dt = d.nu_burn.r_ec_ni56 * d.s.burn.Xni - d.nu_burn.r_beta_co56 * d.s.burn.Xco56;
    const double dXfe55_burn_dt = d.nu_burn.r_ec_co55 * d.s.burn.Xco - d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55;

    d.dYe_core_dt =
        -d.nu_core.r_ec_ni56 * d.s.core.Xni / p.A_ni -
        d.nu_core.r_ec_co55 * d.s.core.Xco / p.A_co +
        d.nu_core.r_beta_co56 * d.s.core.Xco56 / p.A_co56 +
        d.nu_core.r_beta_fe55 * d.s.core.Xfe55 / p.A_fe55;
    d.dYe_burn_dt =
        -d.nu_burn.r_ec_ni56 * d.s.burn.Xni / p.A_ni -
        d.nu_burn.r_ec_co55 * d.s.burn.Xco / p.A_co +
        d.nu_burn.r_beta_co56 * d.s.burn.Xco56 / p.A_co56 +
        d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55 / p.A_fe55;

    (void)dXfe_core_dt;
    (void)dXco_core_dt;
    (void)dXni_core_dt;
    (void)dXco56_core_dt;
    (void)dXfe55_core_dt;
    (void)dXfe_burn_dt;
    (void)dXco_burn_dt;
    (void)dXni_burn_dt;
    (void)dXco56_burn_dt;
    (void)dXfe55_burn_dt;

    d.tau_R_core = std::max(d.s.R_core / std::max(std::abs(d.dR_core_dt), 1.0e-99), 1.0e-99);
    d.tau_R_burn = std::max(d.s.R_burn / std::max(std::abs(d.dR_burn_outer_dt), 1.0e-99), 1.0e-99);
    d.tau_ye_core = std::max(d.s.core.Ye / std::max(std::abs(d.dYe_core_dt), 1.0e-99), 1.0e-99);
    d.tau_ye_burn = std::max(d.s.burn.Ye / std::max(std::abs(d.dYe_burn_dt), 1.0e-99), 1.0e-99);

    const double dR_core_hse = std::max(R_mid_burn - d.s.R_core, p.dR_floor);
    const double dPdr_core = (d.Pgas_burn - d.Pgas_core) / dR_core_hse;
    d.a_press_core = -dPdr_core / std::max(d.rho_core, p.rho_floor);
    d.a_grav_core = G * M_enc_core / std::max(d.s.R_core * d.s.R_core, p.R_floor * p.R_floor);
    d.a_res_core = d.a_press_core - d.a_grav_core;
    d.chi_HSE_core = std::abs(d.a_res_core) / std::max(std::abs(d.a_grav_core), p.hse_floor);

    const double mu_env = mean_molecular_weight(d.s.burn, p.A_other_burn, p);
    d.Pgas_env = std::max(d.rho_env * k_B * p.T_env_fixed / std::max(mu_env * m_u, 1.0e-99), p.hse_floor);
    const double dR_burn_hse = std::max(d.s.R_env - R_mid_burn, p.dR_floor);
    const double dPdr_burn = (d.Pgas_env - d.Pgas_burn) / dR_burn_hse;
    d.a_press_burn = -dPdr_burn / std::max(d.rho_burn, p.rho_floor);
    d.a_grav_burn = G * M_enc_burn_outer / std::max(d.s.R_burn * d.s.R_burn, p.R_floor * p.R_floor);
    d.a_res_burn = d.a_press_burn - d.a_grav_burn;
    d.chi_HSE_burn = std::abs(d.a_res_burn) / std::max(std::abs(d.a_grav_burn), p.hse_floor);

    d.gamma1_minus_4third_core = d.gamma1_core - 4.0 / 3.0;
    d.gamma1_minus_4third_burn = d.gamma1_burn - 4.0 / 3.0;
    d.tau_R_over_tau_dyn_core = d.tau_R_core / std::max(d.tau_dyn_core, 1.0e-99);
    d.tau_R_over_tau_dyn_burn = d.tau_R_burn / std::max(d.tau_dyn_burn, 1.0e-99);
    d.tau_ye_over_tau_dyn_core = d.tau_ye_core / std::max(d.tau_dyn_core, 1.0e-99);
    d.tau_ye_over_tau_dyn_burn = d.tau_ye_burn / std::max(d.tau_dyn_burn, 1.0e-99);
    d.tau_nu_over_tau_dyn_core = d.tau_nu_core / std::max(d.tau_dyn_core, 1.0e-99);
    d.tau_nu_over_tau_dyn_burn = d.tau_nu_burn / std::max(d.tau_dyn_burn, 1.0e-99);

    return d;
}

State rhs_quasi_static(const State& y, const Params& p, const Resources& res) {
    const Diagnostics d = diagnostics(y, p, res);
    const double burn_rate_core = d.route_core.si_scale * d.s.core.Xsi / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.route_burn.si_scale * d.s.burn.Xsi / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = d.route_core.fe_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = d.route_core.co_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = d.route_burn.fe_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = d.route_burn.co_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);

    const double shell_volume = 4.0 * M_PI / 3.0 * std::max(std::pow(d.s.R_burn, 3.0) - std::pow(d.s.R_core, 3.0), std::pow(p.dR_floor, 3.0));
    const double shell_dVdt = 4.0 * M_PI * (std::pow(d.s.R_burn, 2.0) * d.dR_burn_outer_dt - std::pow(d.s.R_core, 2.0) * d.dR_core_dt);
    const double dlogrho_core_dt = -3.0 * d.dR_core_dt / std::max(d.s.R_core, p.R_floor);
    const double dlogrho_burn_dt = -shell_dVdt / std::max(shell_volume, 1.0e-99);

    const double ds_core_dt = (d.L_nuc_core - d.nu_core.L_total_E - d.L_cpl_cb) / std::max(p.M_core * d.T_core, 1.0e-99);
    const double ds_burn_dt = (d.L_nuc_burn - d.nu_burn.L_total_E + d.L_cpl_cb - d.L_cpl_be) / std::max(p.M_burn * d.T_burn, 1.0e-99);
    const double dlns_core_dt = ds_core_dt / std::max(d.s_core, 1.0e-99);
    const double dlns_burn_dt = ds_burn_dt / std::max(d.s_burn, 1.0e-99);

    double dYe_core_dt = d.dYe_core_dt;
    double dYe_burn_dt = d.dYe_burn_dt;
    if (d.s.core.Ye <= p.Ye_floor && dYe_core_dt < 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.core.Ye >= p.Ye_ceiling && dYe_core_dt > 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.burn.Ye <= p.Ye_floor && dYe_burn_dt < 0.0) {
        dYe_burn_dt = 0.0;
    }
    if (d.s.burn.Ye >= p.Ye_ceiling && dYe_burn_dt > 0.0) {
        dYe_burn_dt = 0.0;
    }

    return {
        dlogrho_core_dt,
        dlogrho_burn_dt,
        dlns_core_dt,
        dlns_burn_dt,
        dYe_core_dt,
        dYe_burn_dt,
        -burn_rate_core,
        burn_rate_core - lam_fe_core * d.s.core.Xfe,
        lam_fe_core * d.s.core.Xfe - lam_co_core * d.s.core.Xco - d.nu_core.r_ec_co55 * d.s.core.Xco + d.nu_core.r_beta_fe55 * d.s.core.Xfe55,
        lam_co_core * d.s.core.Xco - d.nu_core.r_ec_ni56 * d.s.core.Xni + d.nu_core.r_beta_co56 * d.s.core.Xco56,
        d.nu_core.r_ec_ni56 * d.s.core.Xni - d.nu_core.r_beta_co56 * d.s.core.Xco56,
        d.nu_core.r_ec_co55 * d.s.core.Xco - d.nu_core.r_beta_fe55 * d.s.core.Xfe55,
        -burn_rate_burn,
        burn_rate_burn - lam_fe_burn * d.s.burn.Xfe,
        lam_fe_burn * d.s.burn.Xfe - lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_co55 * d.s.burn.Xco + d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55,
        lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_ni56 * d.s.burn.Xni + d.nu_burn.r_beta_co56 * d.s.burn.Xco56,
        d.nu_burn.r_ec_ni56 * d.s.burn.Xni - d.nu_burn.r_beta_co56 * d.s.burn.Xco56,
        d.nu_burn.r_ec_co55 * d.s.burn.Xco - d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55,
    };
}

State rhs_dynamic(const State& y, const Params& p, const Resources& res) {
    const Diagnostics d = diagnostics(y, p, res);
    const double shell_dVdt = 4.0 * M_PI * (std::pow(d.s.R_burn, 2.0) * d.s.v_burn - std::pow(d.s.R_core, 2.0) * d.s.v_core);

    const double ds_core_dt = (d.L_nuc_core - d.nu_core.L_total_E - d.L_cpl_cb) / std::max(p.M_core * d.T_core, 1.0e-99);
    const double ds_burn_dt = (d.L_nuc_burn - d.nu_burn.L_total_E + d.L_cpl_cb - d.L_cpl_be) / std::max(p.M_burn * d.T_burn, 1.0e-99);
    double dlns_core_dt = ds_core_dt / std::max(d.s_core, 1.0e-99);
    double dlns_burn_dt = ds_burn_dt / std::max(d.s_burn, 1.0e-99);
    const double raw_lns_floor = std::log(1.0e-99);

    if (y[4] <= raw_lns_floor && dlns_core_dt < 0.0) {
        dlns_core_dt = 0.0;
    }
    if (y[5] <= raw_lns_floor && dlns_burn_dt < 0.0) {
        dlns_burn_dt = 0.0;
    }

    const double burn_rate_core = d.route_core.si_scale * d.s.core.Xsi / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.route_burn.si_scale * d.s.burn.Xsi / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = d.route_core.fe_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = d.route_core.co_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = d.route_burn.fe_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = d.route_burn.co_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);

    double dYe_core_dt = d.dYe_core_dt;
    double dYe_burn_dt = d.dYe_burn_dt;
    if (d.s.core.Ye <= p.Ye_floor && dYe_core_dt < 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.core.Ye >= p.Ye_ceiling && dYe_core_dt > 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.burn.Ye <= p.Ye_floor && dYe_burn_dt < 0.0) {
        dYe_burn_dt = 0.0;
    }
    if (d.s.burn.Ye >= p.Ye_ceiling && dYe_burn_dt > 0.0) {
        dYe_burn_dt = 0.0;
    }

    (void)shell_dVdt;
    return {
        d.s.v_core / std::max(d.s.R_core, p.R_floor),
        d.a_res_core,
        (d.s.v_burn - d.s.v_core) / std::max(d.s.dR_burn, p.dR_floor),
        d.a_res_burn,
        dlns_core_dt,
        dlns_burn_dt,
        dYe_core_dt,
        dYe_burn_dt,
        -burn_rate_core,
        burn_rate_core - lam_fe_core * d.s.core.Xfe,
        lam_fe_core * d.s.core.Xfe - lam_co_core * d.s.core.Xco - d.nu_core.r_ec_co55 * d.s.core.Xco + d.nu_core.r_beta_fe55 * d.s.core.Xfe55,
        lam_co_core * d.s.core.Xco - d.nu_core.r_ec_ni56 * d.s.core.Xni + d.nu_core.r_beta_co56 * d.s.core.Xco56,
        d.nu_core.r_ec_ni56 * d.s.core.Xni - d.nu_core.r_beta_co56 * d.s.core.Xco56,
        d.nu_core.r_ec_co55 * d.s.core.Xco - d.nu_core.r_beta_fe55 * d.s.core.Xfe55,
        -burn_rate_burn,
        burn_rate_burn - lam_fe_burn * d.s.burn.Xfe,
        lam_fe_burn * d.s.burn.Xfe - lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_co55 * d.s.burn.Xco + d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55,
        lam_co_burn * d.s.burn.Xco - d.nu_burn.r_ec_ni56 * d.s.burn.Xni + d.nu_burn.r_beta_co56 * d.s.burn.Xco56,
        d.nu_burn.r_ec_ni56 * d.s.burn.Xni - d.nu_burn.r_beta_co56 * d.s.burn.Xco56,
        d.nu_burn.r_ec_co55 * d.s.burn.Xco - d.nu_burn.r_beta_fe55 * d.s.burn.Xfe55,
    };
}

State state_add_scaled(const State& a, const State& b, double scale) {
    State out(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i] = a[i] + scale * b[i];
    }
    return out;
}

State rk4_step(const State& y, double dt, const std::function<State(const State&)>& rhs) {
    const State k1 = rhs(y);
    const State k2 = rhs(state_add_scaled(y, k1, 0.5 * dt));
    const State k3 = rhs(state_add_scaled(y, k2, 0.5 * dt));
    const State k4 = rhs(state_add_scaled(y, k3, dt));
    State out(y.size(), 0.0);
    for (std::size_t i = 0; i < y.size(); ++i) {
        out[i] = y[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
    }
    return out;
}

std::vector<EventSpec> evaluate_qs_events(const Diagnostics& d, const Params& p) {
    std::vector<EventSpec> events;
    if (p.enable_timescale_event) {
        events.push_back({"tau_nu/tau_dyn trigger", d.tau_nu_core - p.tau_nu_to_tau_dyn_trigger * d.tau_dyn_core, -1});
    }
    if (p.enable_quasistatic_event) {
        events.push_back({"quasi-static breakdown trigger", d.tau_R_core - p.tau_R_to_tau_dyn_trigger * d.tau_dyn_core, -1});
    }
    if (p.enable_gamma1_event) {
        events.push_back({"gamma1 stability trigger", d.gamma1_core - p.gamma1_floor, -1});
    }
    if (p.enable_ye_timescale_event) {
        events.push_back({"Ye timescale trigger", d.tau_ye_core - p.tau_ye_to_tau_dyn_trigger * d.tau_dyn_core, -1});
    }
    if (p.enable_fuel_finish_event) {
        events.push_back({"Xsi core finish trigger", d.s.core.Xsi - p.Xsi_finish, -1});
    }
    if (p.enable_ceiling_event) {
        events.push_back({"temperature ceiling safety", d.T_core - p.T_ceiling, 1});
    }
    if (p.solver_mode == "dynamic_switch") {
        events.push_back({"dynamic switch tauR trigger", d.tau_R_over_tau_dyn_core - p.dynamic_switch_tauR_ratio, -1});
        events.push_back({"dynamic switch chiHSE trigger", d.chi_HSE_core - p.dynamic_switch_chi_hse, 1});
        events.push_back({"dynamic switch gamma1 trigger", d.gamma1_core - p.dynamic_switch_gamma1, -1});
    }
    return events;
}

std::vector<EventSpec> evaluate_dynamic_events(const Diagnostics& d, const Params& p) {
    std::vector<EventSpec> events;
    if (std::isfinite(finite_event_threshold(p.dynamic_rho_stop))) {
        events.push_back({"dynamic rho stop", d.rho_core - p.dynamic_rho_stop, 1});
    }
    if (std::isfinite(finite_event_threshold(p.dynamic_T_stop))) {
        events.push_back({"dynamic temperature stop", d.T_core - p.dynamic_T_stop, 1});
    }
    events.push_back({"dynamic shell-order stop", d.s.dR_burn - p.dR_floor, -1});
    if (std::isfinite(finite_event_threshold(p.dynamic_v_stop))) {
        events.push_back({"dynamic velocity stop", p.dynamic_v_stop - std::max(std::abs(d.s.v_core), std::abs(d.s.v_burn)), -1});
    }
    const double raw_T_stop = raw_dynamic_temperature_stop(p);
    if (std::isfinite(raw_T_stop)) {
        events.push_back({"dynamic raw logT_core stop", std::log(std::max(raw_T_stop, p.T_floor)) - std::log(std::max(d.T_core, p.T_floor)), -1});
        events.push_back({"dynamic raw logT_burn stop", std::log(std::max(raw_T_stop, p.T_floor)) - std::log(std::max(d.T_burn, p.T_floor)), -1});
    }
    events.push_back({"dynamic raw logR_core stop", std::log(std::max(d.s.R_core, p.R_floor)) - std::log(p.R_floor), -1});
    events.push_back({"dynamic raw logdR_burn stop", std::log(std::max(d.s.dR_burn, p.dR_floor)) - std::log(p.dR_floor), -1});
    if (p.enable_bounce_event) {
        const double bounce_value = d.rho_core < p.dynamic_bounce_rho_min ? -1.0 : d.s.v_core - p.dynamic_bounce_v_eps;
        events.push_back({"dynamic core bounce", bounce_value, 1});
    }
    return events;
}

bool crossed_event(const EventSpec& prev, const EventSpec& next) {
    if (prev.direction < 0) {
        return prev.value > 0.0 && next.value <= 0.0;
    }
    return prev.value < 0.0 && next.value >= 0.0;
}

State advance_state(const State& y0, double dt, bool dynamic_mode, const Params& p, const Resources& res) {
    if (dynamic_mode) {
        return rk4_step(y0, dt, [&](const State& s) { return rhs_dynamic(s, p, res); });
    }
    return rk4_step(y0, dt, [&](const State& s) { return rhs_quasi_static(s, p, res); });
}

BranchResult refine_branch(
    const std::vector<TimeSample>& coarse,
    std::size_t restart_index,
    double t_end,
    double dt_refine,
    bool dynamic_mode,
    const Params& p,
    const Resources& res
) {
    const TimeSample& restart = coarse[restart_index];
    BranchResult refined = integrate_branch(restart.y, restart.t, t_end, std::max(dt_refine, 1.0e-6), dynamic_mode, p, res, false);
    std::vector<TimeSample> merged;
    merged.reserve(restart_index + refined.series.size());
    for (std::size_t i = 0; i < restart_index; ++i) {
        merged.push_back(coarse[i]);
    }
    for (const TimeSample& sample : refined.series) {
        if (!merged.empty() && std::abs(merged.back().t - sample.t) < 1.0e-12) {
            merged.back() = sample;
        } else {
            merged.push_back(sample);
        }
    }
    refined.series = std::move(merged);
    return refined;
}

BranchResult integrate_branch(
    const State& y_init,
    double t0,
    double t1,
    double dt_internal,
    bool dynamic_mode,
    const Params& p,
    const Resources& res,
    bool allow_refine
) {
    std::vector<TimeSample> series;
    State y = y_init;
    double t = t0;
    Diagnostics d = diagnostics(y, p, res);
    series.push_back({t, y, d});
    auto events_prev = dynamic_mode ? evaluate_dynamic_events(d, p) : evaluate_qs_events(d, p);
    for (const EventSpec& event : events_prev) {
        if ((event.direction < 0 && event.value <= 0.0) || (event.direction > 0 && event.value >= 0.0)) {
            return {series, t, event.name, event.name == "temperature ceiling safety", y};
        }
    }

    while (t < t1 - 1.0e-12) {
        const double dt_limit = dynamic_mode ? std::min(dt_internal, p.dynamic_max_step) : dt_internal;
        const double dt = std::min(dt_limit, t1 - t);
        const State y_next = advance_state(y, dt, dynamic_mode, p, res);
        const double t_next = t + dt;
        const Diagnostics d_next = diagnostics(y_next, p, res);
        const auto events_next = dynamic_mode ? evaluate_dynamic_events(d_next, p) : evaluate_qs_events(d_next, p);

        bool hit = false;
        double best_t = std::numeric_limits<double>::infinity();
        std::string best_name;
        State best_state;
        Diagnostics best_diag = d_next;

        for (std::size_t i = 0; i < events_prev.size(); ++i) {
            if (!crossed_event(events_prev[i], events_next[i])) {
                continue;
            }
            double lo = 0.0;
            double hi = dt;
            State hi_state = y_next;
            for (int iter = 0; iter < 24; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const State mid_state = advance_state(y, mid, dynamic_mode, p, res);
                const Diagnostics mid_diag = diagnostics(mid_state, p, res);
                const auto mid_events = dynamic_mode ? evaluate_dynamic_events(mid_diag, p) : evaluate_qs_events(mid_diag, p);
                const bool is_crossed =
                    crossed_event(events_prev[i], mid_events[i]) ||
                    ((events_prev[i].direction < 0) ? (mid_events[i].value <= 0.0) : (mid_events[i].value >= 0.0));
                if (is_crossed) {
                    hi = mid;
                    hi_state = mid_state;
                } else {
                    lo = mid;
                }
            }
            const double t_event = t + hi;
            if (t_event < best_t) {
                hit = true;
                best_t = t_event;
                best_name = events_prev[i].name;
                best_state = hi_state;
                best_diag = diagnostics(best_state, p, res);
            }
        }

        if (hit) {
            series.push_back({best_t, best_state, best_diag});
            BranchResult provisional{series, best_t, best_name, best_name == "temperature ceiling safety", best_state};
            if (!p.enable_event_refine || !allow_refine) {
                return provisional;
            }
            const double refine_window = dynamic_mode ? p.dyn_refine_window : p.qs_refine_window;
            const double refine_step = dynamic_mode ? p.dyn_refine_max_step : p.qs_refine_max_step;
            const double t_refine_start = std::max(t0, best_t - refine_window);
            std::size_t restart_index = 0;
            for (std::size_t i = 0; i < provisional.series.size(); ++i) {
                if (provisional.series[i].t <= t_refine_start) {
                    restart_index = i;
                } else {
                    break;
                }
            }
            if (provisional.series[restart_index].t < best_t) {
                return refine_branch(provisional.series, restart_index, t1, std::min(dt_internal, refine_step), dynamic_mode, p, res);
            }
            return provisional;
        }

        t = t_next;
        y = y_next;
        d = d_next;
        series.push_back({t, y, d});
        events_prev = events_next;
    }

    return {series, series.back().t, dynamic_mode ? "dynamic end time" : "provisional end time", false, series.back().y};
}

namespace {

void resolve_core_initial_thermo(
    const InitialState& init,
    const Params& p,
    const SpeciesPack& species,
    const Resources& res,
    double& rho_out,
    double& s_out,
    double& Ye_out
) {
    Ye_out = clipped_ye(init.Ye_core_init, p);
    rho_out = std::max(init.rho_core_init, p.rho_floor);
    s_out = std::max(init.s_core_init, 1.0e-99);

    if (!std::isfinite(rho_out)) {
        const double mu = mean_molecular_weight(species, p.A_other_core, p);
        const double R_core = 1.0 / invR_from_T(init.T_core, p.M_core, mu, p.virial_alpha_core);
        rho_out = 3.0 * p.M_core / (4.0 * M_PI * std::pow(R_core, 3.0));
    }
    if (!std::isfinite(s_out)) {
        s_out = zone_entropy_from_eos("core", rho_out, init.T_core, species.Xsi, species.Ye, p, res);
    }
}

void resolve_burn_initial_thermo(
    const InitialState& init,
    const Params& p,
    const SpeciesPack& species,
    const Resources& res,
    double R_core,
    double& rho_out,
    double& s_out,
    double& Ye_out
) {
    Ye_out = clipped_ye(init.Ye_burn_init, p);
    rho_out = std::max(init.rho_burn_init, p.rho_floor);
    s_out = std::max(init.s_burn_init, 1.0e-99);

    if (!std::isfinite(rho_out)) {
        const double mu = mean_molecular_weight(species, p.A_other_burn, p);
        const double R_burn = 1.0 / invR_from_T(init.T_burn, p.M_core + 0.5 * p.M_burn, mu, p.virial_alpha_burn);
        rho_out = 3.0 * p.M_burn / (4.0 * M_PI * std::max(std::pow(R_burn, 3.0) - std::pow(R_core, 3.0), std::pow(p.dR_floor, 3.0)));
    }
    if (!std::isfinite(s_out)) {
        s_out = zone_entropy_from_eos("burn", rho_out, init.T_burn, species.Xsi, species.Ye, p, res);
    }
}

}  // namespace

State build_initial_state(const Params& p, const InitialState& init, const Resources& res) {
    const SpeciesPack core = clip_species(init.Xsi_core, init.Xfe_core, init.Xco_core, init.Xni_core, init.Xco56_core, init.Xfe55_core, init.Ye_core_init, p);
    const SpeciesPack burn = clip_species(init.Xsi_burn, init.Xfe_burn, init.Xco_burn, init.Xni_burn, init.Xco56_burn, init.Xfe55_burn, init.Ye_burn_init, p);

    double rho_core = 0.0;
    double s_core = 0.0;
    double Ye_core = 0.0;
    resolve_core_initial_thermo(init, p, core, res, rho_core, s_core, Ye_core);
    const double R_core = core_radius_from_density(rho_core, p.M_core, p);

    double rho_burn = 0.0;
    double s_burn = 0.0;
    double Ye_burn = 0.0;
    resolve_burn_initial_thermo(init, p, burn, res, R_core, rho_burn, s_burn, Ye_burn);
    const double R_burn = burn_outer_radius_from_density(R_core, rho_burn, p.M_burn, p);
    if (!(R_core < R_burn && R_burn < p.R_env_fixed)) {
        throw std::runtime_error("Initial radii are not properly ordered.");
    }

    return {
        std::log(rho_core),
        std::log(rho_burn),
        std::log(s_core),
        std::log(s_burn),
        Ye_core,
        Ye_burn,
        core.Xsi,
        core.Xfe,
        core.Xco,
        core.Xni,
        core.Xco56,
        core.Xfe55,
        burn.Xsi,
        burn.Xfe,
        burn.Xco,
        burn.Xni,
        burn.Xco56,
        burn.Xfe55,
    };
}

State build_dynamic_initial_state_from_qs(const State& y_qs, const Params& p, const Resources& res) {
    const Diagnostics d = diagnostics(y_qs, p, res);
    const double v_core = p.dynamic_velocity_init == "zero" ? 0.0 : d.dR_core_dt;
    const double v_burn = p.dynamic_velocity_init == "zero" ? 0.0 : d.dR_core_dt + d.ddR_burn_dt;
    return {
        std::log(d.s.R_core),
        v_core,
        std::log(d.s.dR_burn),
        v_burn,
        std::log(d.s_core),
        std::log(d.s_burn),
        d.s.core.Ye,
        d.s.burn.Ye,
        d.s.core.Xsi,
        d.s.core.Xfe,
        d.s.core.Xco,
        d.s.core.Xni,
        d.s.core.Xco56,
        d.s.core.Xfe55,
        d.s.burn.Xsi,
        d.s.burn.Xfe,
        d.s.burn.Xco,
        d.s.burn.Xni,
        d.s.burn.Xco56,
        d.s.burn.Xfe55,
    };
}

State build_dynamic_initial_state_from_init(const Params& p, const InitialState& init, const Resources& res) {
    return build_dynamic_initial_state_from_qs(build_initial_state(p, init, res), p, res);
}

std::vector<TimeSample> merge_series(const std::vector<TimeSample>& prefix, const std::vector<TimeSample>& suffix) {
    std::vector<TimeSample> merged = prefix;
    for (const TimeSample& sample : suffix) {
        if (!merged.empty() && std::abs(merged.back().t - sample.t) < 1.0e-12) {
            merged.back() = sample;
        } else {
            merged.push_back(sample);
        }
    }
    return merged;
}

SolveResult solve_model(const Params& p, const InitialState& init, const Resources& res, const RunConfig& run) {
    const double t0 = run.t_start_days * seconds_per_day;
    const double t1 = run.t_end_days * seconds_per_day;
    if (p.solver_mode == "quasi_static") {
        const BranchResult qs = integrate_branch(build_initial_state(p, init, res), t0, t1, run.dt_internal, false, p, res, true);
        return {qs.series, qs.t_fin, qs.t_fin_mode, qs.ceiling_reached, false, 0.0, ""};
    }
    if (p.solver_mode == "dynamic_from_start") {
        const BranchResult dyn = integrate_branch(build_dynamic_initial_state_from_init(p, init, res), t0, t1, run.dt_internal, true, p, res, true);
        return {dyn.series, dyn.t_fin, dyn.t_fin_mode, dyn.ceiling_reached, false, 0.0, ""};
    }
    if (p.solver_mode == "dynamic_switch") {
        const BranchResult qs = integrate_branch(build_initial_state(p, init, res), t0, t1, run.dt_internal, false, p, res, true);
        const BranchResult dyn = integrate_branch(build_dynamic_initial_state_from_qs(qs.y_fin, p, res), qs.t_fin, t1, run.dt_internal, true, p, res, true);
        return {merge_series(qs.series, dyn.series), dyn.t_fin, dyn.t_fin_mode, false, true, qs.t_fin, qs.t_fin_mode};
    }
    throw std::runtime_error("Unknown solver mode: " + p.solver_mode);
}

void prepare_reference_scales(Params& p, const Resources& res) {
    if (p.burn_route_si_ref > 0.0 && p.burn_route_fe_ref > 0.0 && p.burn_route_co_ref > 0.0) {
        return;
    }
    const double T9_ref = p.T_ref / 1.0e9;
    p.burn_route_si_ref = std::sqrt(
        std::max(res.reaclib.rate({"he4", "si28"}, {"p", "p31"}, T9_ref), 1.0e-99) *
        std::max(res.reaclib.rate({"p", "p31"}, {"s32"}, T9_ref), 1.0e-99)
    );
    p.burn_route_fe_ref = std::max(res.reaclib.rate({"he4", "fe52"}, {"p", "co55"}, T9_ref), 1.0e-99);
    p.burn_route_co_ref = std::max(res.reaclib.rate({"p", "co55"}, {"ni56"}, T9_ref), 1.0e-99);
}

}  // namespace presn_v5_2
