#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double G = 6.67430e-8;
constexpr double k_B = 1.380649e-16;
constexpr double m_u = 1.66053906660e-24;
constexpr double m_e = 9.1093837015e-28;
constexpr double c_light = 2.99792458e10;
constexpr double hbar = 1.054571817e-27;
constexpr double sigma_SB = 5.670374419e-5;
constexpr double MEV_TO_ERG = 1.602176634e-6;
constexpr double seconds_per_day = 86400.0;

struct Params {
    double T_ref = 3.0e9;
    double rho_thermal_ref = 1.0e7;
    double rho_ec_ref = 3.0e8;

    double M_core = 1.4 * 1.989e33;
    double M_burn = 0.8 * 1.989e33;
    double M_env = 10.0 * 1.989e33;

    double A_si = 28.0;
    double A_ige = 56.0;
    double A_other_core = 28.0;
    double A_other_burn = 16.0;
    double Ye_floor = 0.40;
    double Ye_ceiling = 0.50;

    double q_eff = 4.0e17;
    double tau_core_ref = 2.0e6;
    double tau_burn_ref = 3.0e6;
    double burn_n_core = 14.0;
    double burn_n_burn = 10.0;
    double burn_zone_factor = 0.03;
    double shell_mix_factor = 0.03;

    double eps_pair_ref = 1.4e10;
    double eps_photo_ref = 2.5e8;
    double eps_plasma_ref = 8.0e8;
    double n_pair = 9.0;
    double n_photo = 8.0;
    double n_plasma = 4.0;
    double pair_factor_core = 1.0;
    double pair_factor_burn = 0.08;
    double photo_factor_core = 1.0;
    double photo_factor_burn = 0.08;
    double plasma_factor_core = 1.0;
    double plasma_factor_burn = 0.08;
    double nu_factor_burn = 0.08;
    double photo_eta_suppress = 0.35;
    double plasma_eta_turnon = 0.35;

    double lambda_ec_ref = 8.0e-8;
    double n_ec_rho = 1.2;
    double n_ec_T = 3.0;
    double eta_ec_center = 2.0;
    double eta_ec_width = 0.8;
    double ec_factor_burn = 0.15;
    double lambda_beta_ref = 2.0e-8;
    double n_beta_rho = 0.5;
    double n_beta_T = 2.0;
    double eta_beta_center = 2.0;
    double eta_beta_width = 0.8;
    double beta_factor_core = 1.0;
    double beta_factor_burn = 0.25;
    double deltaYe_per_capture = 1.0 / 56.0;
    double E_nu_ec_base_MeV = 3.0;
    double E_nu_ec_temp_MeV = 2.0;
    double E_nu_ec_eta_MeV = 0.3;
    double E_nu_beta_base_MeV = 2.0;
    double E_nu_beta_temp_MeV = 1.0;
    double E_nu_beta_eta_MeV = 0.2;

    double C_cpl_cb = 5.0e32;
    double C_cpl_be = 2.0e32;

    double virial_alpha_core = 0.25;
    double virial_alpha_burn = 0.20;

    double T_env_fixed = 4.0e3;
    double R_env_fixed = 800.0 * 6.957e10;

    double T_floor = 5.0e8;
    double T_ceiling = 4.5e9;
    double rho_floor = 1.0e-12;
    double tau_floor = 1.0e-3;
    double R_floor = 1.0e7;
    double dR_floor = 1.0e7;

    double Xsi_finish = 0.05;
    double rho_stop = 1.0e9;
    double enable_xsi_stop = 1.0;
    double enable_temperature_stop = 1.0;
    double enable_density_stop = 0.0;
    double enable_tau_nu_stop = 1.0;
    double tau_nu_to_tau_dyn_trigger = 10.0;
    double enable_tau_R_stop = 1.0;
    double tau_R_to_tau_dyn_trigger = 5.0;
    double enable_tau_ye_stop = 0.0;
    double tau_ye_to_tau_dyn_trigger = 3.0;
};

struct InitialState {
    double T_core = 2.90e9;
    double Xsi_core = 0.85;
    double Xige_core = 0.10;
    double Ye_core = 0.490;
    double T_burn = 2.10e9;
    double Xsi_burn = 0.35;
    double Xige_burn = 0.45;
    double Ye_burn = 0.495;
};

struct RunConfig {
    double t_start_days = 0.0;
    double t_end_days = 10.0;
    int output_points = 1800;
    double max_step = 3600.0;
    double dt_internal = 10.0;
    std::string csv_path = "outputs/presn_three_zone_extended_cpp.csv";
};

using State = std::array<double, 8>;

struct Composition {
    double X_si;
    double X_ige;
    double X_other;
};

struct UnpackedState {
    double R_core;
    double R_burn;
    double R_env;
    double dR_burn;
    double Xsi_core;
    double Xige_core;
    double Xother_core;
    double Ye_core;
    double Xsi_burn;
    double Xige_burn;
    double Xother_burn;
    double Ye_burn;
};

struct Diagnostics {
    UnpackedState s;
    double mu_core;
    double mu_burn;
    double T_core;
    double T_burn;
    double T_env;
    double rho_core;
    double rho_burn;
    double rho_env;
    double eta_core;
    double eta_burn;
    double eps_nuc_core;
    double eps_nuc_burn;
    double eps_pair_core;
    double eps_photo_core;
    double eps_plasma_core;
    double eps_pair_burn;
    double eps_photo_burn;
    double eps_plasma_burn;
    double eps_ec_core;
    double eps_ec_burn;
    double eps_beta_core;
    double eps_beta_burn;
    double L_nuc_core;
    double L_nuc_burn;
    double L_pair_core;
    double L_photo_core;
    double L_plasma_core;
    double L_pair_burn;
    double L_photo_burn;
    double L_plasma_burn;
    double L_ec_core;
    double L_ec_burn;
    double L_beta_core;
    double L_beta_burn;
    double L_th_core;
    double L_th_burn;
    double L_nu_core;
    double L_nu_burn;
    double L_cpl_cb;
    double L_cpl_be;
    double L_loss_core;
    double L_loss_burn;
    double dR_core_dt;
    double ddR_burn_dt;
    double L_env_phot;
    double tau_dyn_core;
    double tau_dyn_burn;
    double tau_nu_core;
    double tau_nu_burn;
    double tau_R_core;
    double tau_R_burn;
    double tau_ye_core;
    double tau_ye_burn;
    double tau_nu_over_tau_dyn_core;
    double tau_R_over_tau_dyn_core;
    double tau_ye_over_tau_dyn_core;
};

struct TimeSample {
    double t;
    State y;
    Diagnostics d;
};

struct IntegrationResult {
    std::vector<TimeSample> series;
    double t_fin;
    std::string t_fin_mode;
};

std::string trim(const std::string& text) {
    const std::size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const std::size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::string strip_comments(const std::string& text) {
    std::string out = text;
    const std::size_t hash_pos = out.find('#');
    if (hash_pos != std::string::npos) {
        out = out.substr(0, hash_pos);
    }
    const std::size_t bang_pos = out.find('!');
    if (bang_pos != std::string::npos) {
        out = out.substr(0, bang_pos);
    }
    return trim(out);
}

std::string unquote(std::string value) {
    value = trim(value);
    if (value.size() >= 2) {
        const char first = value.front();
        const char last = value.back();
        if ((first == '"' && last == '"') || (first == '\'' && last == '\'')) {
            return value.substr(1, value.size() - 2);
        }
    }
    return value;
}

double parse_numeric_token(std::string value) {
    value = trim(value);
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (value == "true" || value == ".true." || value == "yes" || value == "on") {
        return 1.0;
    }
    if (value == "false" || value == ".false." || value == "no" || value == "off") {
        return 0.0;
    }
    return std::stod(value);
}

bool assign_param(Params& p, const std::string& key, double value) {
#define SET_PARAM(name) if (key == #name) { p.name = value; return true; }
    SET_PARAM(T_ref)
    SET_PARAM(rho_thermal_ref)
    SET_PARAM(rho_ec_ref)
    SET_PARAM(M_core)
    SET_PARAM(M_burn)
    SET_PARAM(M_env)
    SET_PARAM(A_si)
    SET_PARAM(A_ige)
    SET_PARAM(A_other_core)
    SET_PARAM(A_other_burn)
    SET_PARAM(Ye_floor)
    SET_PARAM(Ye_ceiling)
    SET_PARAM(q_eff)
    SET_PARAM(tau_core_ref)
    SET_PARAM(tau_burn_ref)
    SET_PARAM(burn_n_core)
    SET_PARAM(burn_n_burn)
    SET_PARAM(burn_zone_factor)
    SET_PARAM(shell_mix_factor)
    SET_PARAM(eps_pair_ref)
    SET_PARAM(eps_photo_ref)
    SET_PARAM(eps_plasma_ref)
    SET_PARAM(n_pair)
    SET_PARAM(n_photo)
    SET_PARAM(n_plasma)
    SET_PARAM(pair_factor_core)
    SET_PARAM(pair_factor_burn)
    SET_PARAM(photo_factor_core)
    SET_PARAM(photo_factor_burn)
    SET_PARAM(plasma_factor_core)
    SET_PARAM(plasma_factor_burn)
    SET_PARAM(nu_factor_burn)
    SET_PARAM(photo_eta_suppress)
    SET_PARAM(plasma_eta_turnon)
    SET_PARAM(lambda_ec_ref)
    SET_PARAM(n_ec_rho)
    SET_PARAM(n_ec_T)
    SET_PARAM(eta_ec_center)
    SET_PARAM(eta_ec_width)
    SET_PARAM(ec_factor_burn)
    SET_PARAM(lambda_beta_ref)
    SET_PARAM(n_beta_rho)
    SET_PARAM(n_beta_T)
    SET_PARAM(eta_beta_center)
    SET_PARAM(eta_beta_width)
    SET_PARAM(beta_factor_core)
    SET_PARAM(beta_factor_burn)
    SET_PARAM(deltaYe_per_capture)
    SET_PARAM(E_nu_ec_base_MeV)
    SET_PARAM(E_nu_ec_temp_MeV)
    SET_PARAM(E_nu_ec_eta_MeV)
    SET_PARAM(E_nu_beta_base_MeV)
    SET_PARAM(E_nu_beta_temp_MeV)
    SET_PARAM(E_nu_beta_eta_MeV)
    SET_PARAM(C_cpl_cb)
    SET_PARAM(C_cpl_be)
    SET_PARAM(virial_alpha_core)
    SET_PARAM(virial_alpha_burn)
    SET_PARAM(T_env_fixed)
    SET_PARAM(R_env_fixed)
    SET_PARAM(T_floor)
    SET_PARAM(T_ceiling)
    SET_PARAM(rho_floor)
    SET_PARAM(tau_floor)
    SET_PARAM(R_floor)
    SET_PARAM(dR_floor)
    SET_PARAM(Xsi_finish)
    SET_PARAM(rho_stop)
    SET_PARAM(enable_xsi_stop)
    SET_PARAM(enable_temperature_stop)
    SET_PARAM(enable_density_stop)
    SET_PARAM(enable_tau_nu_stop)
    SET_PARAM(tau_nu_to_tau_dyn_trigger)
    SET_PARAM(enable_tau_R_stop)
    SET_PARAM(tau_R_to_tau_dyn_trigger)
    SET_PARAM(enable_tau_ye_stop)
    SET_PARAM(tau_ye_to_tau_dyn_trigger)
#undef SET_PARAM
    return false;
}

bool assign_y0(InitialState& y0, const std::string& key, double value) {
#define SET_Y0(name) if (key == #name) { y0.name = value; return true; }
    SET_Y0(T_core)
    SET_Y0(Xsi_core)
    SET_Y0(Xige_core)
    SET_Y0(Ye_core)
    SET_Y0(T_burn)
    SET_Y0(Xsi_burn)
    SET_Y0(Xige_burn)
    SET_Y0(Ye_burn)
#undef SET_Y0
    return false;
}

bool assign_run_numeric(RunConfig& run, const std::string& key, double value) {
    if (key == "t_start_days") {
        run.t_start_days = value;
        return true;
    }
    if (key == "t_end_days") {
        run.t_end_days = value;
        return true;
    }
    if (key == "output_points") {
        run.output_points = static_cast<int>(value);
        return true;
    }
    if (key == "max_step") {
        run.max_step = value;
        return true;
    }
    if (key == "dt_internal") {
        run.dt_internal = value;
        return true;
    }
    return false;
}

void load_inlist(
    const std::string& path,
    Params& params,
    InitialState& y0,
    RunConfig& run
) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Failed to open config file: " + path);
    }

    std::string section;
    std::string line;
    while (std::getline(in, line)) {
        const std::string text = strip_comments(line);
        if (text.empty()) {
            continue;
        }
        if (text.front() == '&') {
            section = trim(text.substr(1));
            continue;
        }
        if (text == "/") {
            section.clear();
            continue;
        }
        const std::size_t eq_pos = text.find('=');
        if (eq_pos == std::string::npos || section.empty()) {
            continue;
        }

        const std::string key = trim(text.substr(0, eq_pos));
        const std::string raw_value = trim(text.substr(eq_pos + 1));

        if (section == "params") {
            if (!assign_param(params, key, parse_numeric_token(raw_value))) {
                throw std::runtime_error("Unknown params key in config: " + key);
            }
            continue;
        }
        if (section == "y0") {
            if (!assign_y0(y0, key, parse_numeric_token(raw_value))) {
                throw std::runtime_error("Unknown y0 key in config: " + key);
            }
            continue;
        }
        if (section == "run") {
            if (key == "csv_path") {
                run.csv_path = unquote(raw_value);
                continue;
            }
            if (!assign_run_numeric(run, key, parse_numeric_token(raw_value))) {
                throw std::runtime_error("Unknown run key in config: " + key);
            }
        }
    }
}

void apply_override(
    const std::string& token,
    Params& params,
    InitialState& y0,
    RunConfig& run
) {
    const std::size_t eq_pos = token.find('=');
    const std::size_t dot_pos = token.find('.');
    if (eq_pos == std::string::npos || dot_pos == std::string::npos || dot_pos > eq_pos) {
        throw std::runtime_error("Override must look like section.key=value: " + token);
    }

    const std::string section = trim(token.substr(0, dot_pos));
    const std::string key = trim(token.substr(dot_pos + 1, eq_pos - dot_pos - 1));
    const std::string raw_value = trim(token.substr(eq_pos + 1));

    if (section == "params") {
        if (!assign_param(params, key, parse_numeric_token(raw_value))) {
            throw std::runtime_error("Unknown params override key: " + key);
        }
        return;
    }
    if (section == "y0") {
        if (!assign_y0(y0, key, parse_numeric_token(raw_value))) {
            throw std::runtime_error("Unknown y0 override key: " + key);
        }
        return;
    }
    if (section == "run") {
        if (key == "csv_path") {
            run.csv_path = unquote(raw_value);
            return;
        }
        if (!assign_run_numeric(run, key, parse_numeric_token(raw_value))) {
            throw std::runtime_error("Unknown run override key: " + key);
        }
        return;
    }

    throw std::runtime_error("Unknown override section: " + section);
}

void synchronize_legacy_thermal_factors(Params& params) {
    const double legacy_default = 0.08;
    const bool burn_factors_untouched =
        std::abs(params.pair_factor_burn - legacy_default) < 1.0e-15 &&
        std::abs(params.photo_factor_burn - legacy_default) < 1.0e-15 &&
        std::abs(params.plasma_factor_burn - legacy_default) < 1.0e-15;
    if (burn_factors_untouched && std::abs(params.nu_factor_burn - legacy_default) > 1.0e-15) {
        params.pair_factor_burn = params.nu_factor_burn;
        params.photo_factor_burn = params.nu_factor_burn;
        params.plasma_factor_burn = params.nu_factor_burn;
    }
}

double clip(double x, double lo, double hi) {
    return std::min(std::max(x, lo), hi);
}

double clipped_temperature(double T, const Params& p) {
    return clip(T, p.T_floor, p.T_ceiling);
}

double clipped_ye(double Ye, const Params& p) {
    return clip(Ye, p.Ye_floor, p.Ye_ceiling);
}

Composition clip_composition(double X_si, double X_ige) {
    const double X_si_c = clip(X_si, 0.0, 1.0);
    const double X_ige_c = clip(X_ige, 0.0, 1.0 - X_si_c);
    const double X_other = clip(1.0 - X_si_c - X_ige_c, 0.0, 1.0);
    return {X_si_c, X_ige_c, X_other};
}

double mean_molecular_weight(double X_si, double X_ige, double Ye, double A_other, const Params& p) {
    const Composition c = clip_composition(X_si, X_ige);
    const double Ye_c = clipped_ye(Ye, p);
    const double particles_per_baryon =
        c.X_si / p.A_si + c.X_ige / p.A_ige + c.X_other / A_other + Ye_c;
    return 1.0 / std::max(particles_per_baryon, 1.0e-12);
}

double invR_from_T(double T, double M_enclosed, double mu, double virial_alpha) {
    return k_B * T / (virial_alpha * G * M_enclosed * mu * m_u);
}

double shell_mid_radius(double R_inner, double R_outer) {
    return std::cbrt(0.5 * (R_inner * R_inner * R_inner + R_outer * R_outer * R_outer));
}

double temperature_from_radius(double R_eff, double M_enclosed, double mu, double virial_alpha, const Params& p) {
    const double T = virial_alpha * G * M_enclosed * mu * m_u / (k_B * R_eff);
    return clipped_temperature(T, p);
}

double tau_burn(double T, double tau_ref, double burn_n, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double tau = tau_ref * std::pow(Tc / p.T_ref, -burn_n);
    return std::max(tau, p.tau_floor);
}

double electron_degeneracy_proxy(double rho, double Ye, double T) {
    const double ne = std::max(rho * Ye / m_u, 1.0e-30);
    const double pF = hbar * std::cbrt(3.0 * M_PI * M_PI * ne);
    const double EF = std::sqrt((pF * c_light) * (pF * c_light) + std::pow(m_e * c_light * c_light, 2.0));
    const double eta = EF / (k_B * std::max(T, 1.0));
    return std::max(eta, 0.0);
}

double epsilon_pair(double T, double rho, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    return p.eps_pair_ref * zone_factor * rho_factor * std::pow(Tc / p.T_ref, p.n_pair);
}

double epsilon_photo(double T, double rho, double Ye, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    return p.eps_photo_ref * zone_factor * std::sqrt(rho_factor) *
           std::pow(Tc / p.T_ref, p.n_photo) *
           std::exp(-p.photo_eta_suppress * eta);
}

double epsilon_plasma(double T, double rho, double Ye, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    return p.eps_plasma_ref * zone_factor * rho_factor *
           std::pow(Tc / p.T_ref, p.n_plasma) *
           (1.0 - std::exp(-p.plasma_eta_turnon * eta));
}

double lambda_ec(double T, double rho, double Ye, double X_ige, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    const double degeneracy_gate = 1.0 / (1.0 + std::exp(-(eta - p.eta_ec_center) / p.eta_ec_width));
    const double rho_factor = std::max(rho / p.rho_ec_ref, 1.0e-20);
    return p.lambda_ec_ref * zone_factor * clip(X_ige, 0.0, 1.0) *
           std::pow(rho_factor, p.n_ec_rho) * std::pow(Tc / p.T_ref, p.n_ec_T) * degeneracy_gate;
}

double mean_ec_neutrino_energy_MeV(double T, double rho, double Ye, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    const double E = p.E_nu_ec_base_MeV + p.E_nu_ec_temp_MeV * (Tc / p.T_ref) +
                     p.E_nu_ec_eta_MeV * std::max(eta - 1.0, 0.0);
    return clip(E, 2.0, 12.0);
}

double epsilon_ec(double T, double rho, double Ye, double X_ige, double zone_factor, const Params& p) {
    const double lam = lambda_ec(T, rho, Ye, X_ige, zone_factor, p);
    const double E_MeV = mean_ec_neutrino_energy_MeV(T, rho, Ye, p);
    return lam * E_MeV * MEV_TO_ERG / m_u;
}

double lambda_beta(double T, double rho, double Ye, double X_ige, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    const double beta_gate = 1.0 / (1.0 + std::exp((eta - p.eta_beta_center) / p.eta_beta_width));
    const double rho_factor = std::max(rho / p.rho_ec_ref, 1.0e-20);
    return p.lambda_beta_ref * zone_factor * clip(X_ige, 0.0, 1.0) *
           std::pow(rho_factor, p.n_beta_rho) * std::pow(Tc / p.T_ref, p.n_beta_T) * beta_gate;
}

double mean_beta_neutrino_energy_MeV(double T, double rho, double Ye, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double eta = electron_degeneracy_proxy(rho, Ye, Tc);
    const double E = p.E_nu_beta_base_MeV + p.E_nu_beta_temp_MeV * (Tc / p.T_ref) +
                     p.E_nu_beta_eta_MeV * std::max(1.0 - eta, 0.0);
    return clip(E, 1.0, 10.0);
}

double epsilon_beta(double T, double rho, double Ye, double X_ige, double zone_factor, const Params& p) {
    const double lam = lambda_beta(T, rho, Ye, X_ige, zone_factor, p);
    const double E_MeV = mean_beta_neutrino_energy_MeV(T, rho, Ye, p);
    return lam * E_MeV * MEV_TO_ERG / m_u;
}

double epsilon_nuc(double T, double X_si, double tau_ref, double burn_n, double zone_burn_factor, const Params& p) {
    return p.q_eff * zone_burn_factor * clip(X_si, 0.0, 1.0) / tau_burn(T, tau_ref, burn_n, p);
}

UnpackedState unpack_state(const State& y, const Params& p) {
    const double R_core = std::max(std::exp(y[0]), p.R_floor);
    const double dR_burn = std::max(std::exp(y[1]), p.dR_floor);
    const double R_burn = R_core + dR_burn;
    const double R_env = std::max(p.R_env_fixed, R_burn + p.dR_floor);

    const Composition core = clip_composition(y[2], y[3]);
    const Composition burn = clip_composition(y[5], y[6]);

    return {
        R_core,
        R_burn,
        R_env,
        dR_burn,
        core.X_si,
        core.X_ige,
        core.X_other,
        clipped_ye(y[4], p),
        burn.X_si,
        burn.X_ige,
        burn.X_other,
        clipped_ye(y[7], p),
    };
}

Diagnostics diagnostics(const State& y, const Params& p) {
    const UnpackedState s = unpack_state(y, p);

    const double R_mid_burn = shell_mid_radius(s.R_core, s.R_burn);
    const double M_enc_core = p.M_core;
    const double M_enc_burn_mid = p.M_core + 0.5 * p.M_burn;
    const double M_enc_burn_outer = p.M_core + p.M_burn;

    const double mu_core = mean_molecular_weight(s.Xsi_core, s.Xige_core, s.Ye_core, p.A_other_core, p);
    const double mu_burn = mean_molecular_weight(s.Xsi_burn, s.Xige_burn, s.Ye_burn, p.A_other_burn, p);

    const double T_core = temperature_from_radius(s.R_core, M_enc_core, mu_core, p.virial_alpha_core, p);
    const double T_burn = temperature_from_radius(R_mid_burn, M_enc_burn_mid, mu_burn, p.virial_alpha_burn, p);
    const double T_env = p.T_env_fixed;

    const double rho_core = std::max(p.rho_floor, 3.0 * p.M_core / (4.0 * M_PI * std::pow(s.R_core, 3.0)));
    const double rho_burn = std::max(
        p.rho_floor,
        3.0 * p.M_burn / (4.0 * M_PI * (std::pow(s.R_burn, 3.0) - std::pow(s.R_core, 3.0)))
    );
    const double rho_env = std::max(
        p.rho_floor,
        3.0 * p.M_env / (4.0 * M_PI * (std::pow(s.R_env, 3.0) - std::pow(s.R_burn, 3.0)))
    );

    const double eps_nuc_core = epsilon_nuc(T_core, s.Xsi_core, p.tau_core_ref, p.burn_n_core, 1.0, p);
    const double eps_nuc_burn = epsilon_nuc(T_burn, s.Xsi_burn, p.tau_burn_ref, p.burn_n_burn, p.burn_zone_factor, p);

    const double pair_factor_core = p.pair_factor_core;
    const double pair_factor_burn = p.pair_factor_burn;
    const double photo_factor_core = p.photo_factor_core;
    const double photo_factor_burn = p.photo_factor_burn;
    const double plasma_factor_core = p.plasma_factor_core;
    const double plasma_factor_burn = p.plasma_factor_burn;

    const double eps_pair_core = epsilon_pair(T_core, rho_core, pair_factor_core, p);
    const double eps_photo_core = epsilon_photo(T_core, rho_core, s.Ye_core, photo_factor_core, p);
    const double eps_plasma_core = epsilon_plasma(T_core, rho_core, s.Ye_core, plasma_factor_core, p);

    const double eps_pair_burn = epsilon_pair(T_burn, rho_burn, pair_factor_burn, p);
    const double eps_photo_burn = epsilon_photo(T_burn, rho_burn, s.Ye_burn, photo_factor_burn, p);
    const double eps_plasma_burn = epsilon_plasma(T_burn, rho_burn, s.Ye_burn, plasma_factor_burn, p);

    const double eps_ec_core = epsilon_ec(T_core, rho_core, s.Ye_core, s.Xige_core, 1.0, p);
    const double eps_ec_burn = epsilon_ec(T_burn, rho_burn, s.Ye_burn, s.Xige_burn, p.ec_factor_burn, p);
    const double eps_beta_core = epsilon_beta(T_core, rho_core, s.Ye_core, s.Xige_core, p.beta_factor_core, p);
    const double eps_beta_burn = epsilon_beta(T_burn, rho_burn, s.Ye_burn, s.Xige_burn, p.beta_factor_burn, p);

    const double eps_th_core = eps_pair_core + eps_photo_core + eps_plasma_core;
    const double eps_th_burn = eps_pair_burn + eps_photo_burn + eps_plasma_burn;

    const double L_nuc_core = p.M_core * eps_nuc_core;
    const double L_nuc_burn = p.M_burn * eps_nuc_burn;

    const double L_pair_core = p.M_core * eps_pair_core;
    const double L_photo_core = p.M_core * eps_photo_core;
    const double L_plasma_core = p.M_core * eps_plasma_core;
    const double L_pair_burn = p.M_burn * eps_pair_burn;
    const double L_photo_burn = p.M_burn * eps_photo_burn;
    const double L_plasma_burn = p.M_burn * eps_plasma_burn;
    const double L_ec_core = p.M_core * eps_ec_core;
    const double L_ec_burn = p.M_burn * eps_ec_burn;
    const double L_beta_core = p.M_core * eps_beta_core;
    const double L_beta_burn = p.M_burn * eps_beta_burn;

    const double L_th_core = p.M_core * eps_th_core;
    const double L_th_burn = p.M_burn * eps_th_burn;
    const double L_nu_core = L_th_core + L_ec_core + L_beta_core;
    const double L_nu_burn = L_th_burn + L_ec_burn + L_beta_burn;

    const double L_cpl_cb = p.C_cpl_cb * (T_core - T_burn);
    const double L_cpl_be = p.C_cpl_be * std::max(T_burn - p.T_env_fixed, 0.0);

    const double L_loss_core = L_nu_core + L_cpl_cb - L_nuc_core;
    const double L_loss_burn = L_nu_burn + L_cpl_be - L_cpl_cb - L_nuc_burn;

    const double dInvR_core = 10.0 * L_loss_core / (3.0 * G * M_enc_core * M_enc_core);
    const double dInvR_burn = 10.0 * (L_loss_core + L_loss_burn) / (3.0 * G * M_enc_burn_outer * M_enc_burn_outer);

    const double dR_core_dt = -s.R_core * s.R_core * dInvR_core;
    const double dR_burn_outer_dt = -s.R_burn * s.R_burn * dInvR_burn;
    const double ddR_burn_dt = dR_burn_outer_dt - dR_core_dt;

    const double L_env_phot = 4.0 * M_PI * sigma_SB * s.R_env * s.R_env * std::pow(T_env, 4.0);
    const double tau_dyn_core = 1.0 / std::sqrt(G * rho_core);
    const double tau_dyn_burn = 1.0 / std::sqrt(G * rho_burn);
    const double W_core = (3.0 / 5.0) * G * p.M_core * p.M_core / s.R_core;
    const double W_burn = (3.0 / 5.0) * G * M_enc_burn_outer * M_enc_burn_outer / s.R_burn;
    const double tau_nu_core = W_core / std::max(L_nu_core, 1.0e-99);
    const double tau_nu_burn = W_burn / std::max(L_nu_burn, 1.0e-99);
    const double tau_R_core = s.R_core / std::max(std::abs(dR_core_dt), 1.0e-99);
    const double tau_R_burn = std::max(s.dR_burn, p.dR_floor) / std::max(std::abs(ddR_burn_dt), 1.0e-99);
    const double lam_ec_core = lambda_ec(T_core, rho_core, s.Ye_core, s.Xige_core, 1.0, p);
    const double lam_ec_burn = lambda_ec(T_burn, rho_burn, s.Ye_burn, s.Xige_burn, p.ec_factor_burn, p);
    const double lam_beta_core = lambda_beta(T_core, rho_core, s.Ye_core, s.Xige_core, p.beta_factor_core, p);
    const double lam_beta_burn = lambda_beta(T_burn, rho_burn, s.Ye_burn, s.Xige_burn, p.beta_factor_burn, p);
    const double dYe_core_dt = p.deltaYe_per_capture * (lam_beta_core - lam_ec_core);
    const double dYe_burn_dt = p.deltaYe_per_capture * (lam_beta_burn - lam_ec_burn);
    const double tau_ye_core = s.Ye_core / std::max(std::abs(dYe_core_dt), 1.0e-99);
    const double tau_ye_burn = s.Ye_burn / std::max(std::abs(dYe_burn_dt), 1.0e-99);

    return {
        s,
        mu_core,
        mu_burn,
        T_core,
        T_burn,
        T_env,
        rho_core,
        rho_burn,
        rho_env,
        electron_degeneracy_proxy(rho_core, s.Ye_core, T_core),
        electron_degeneracy_proxy(rho_burn, s.Ye_burn, T_burn),
        eps_nuc_core,
        eps_nuc_burn,
        eps_pair_core,
        eps_photo_core,
        eps_plasma_core,
        eps_pair_burn,
        eps_photo_burn,
        eps_plasma_burn,
        eps_ec_core,
        eps_ec_burn,
        eps_beta_core,
        eps_beta_burn,
        L_nuc_core,
        L_nuc_burn,
        L_pair_core,
        L_photo_core,
        L_plasma_core,
        L_pair_burn,
        L_photo_burn,
        L_plasma_burn,
        L_ec_core,
        L_ec_burn,
        L_beta_core,
        L_beta_burn,
        L_th_core,
        L_th_burn,
        L_nu_core,
        L_nu_burn,
        L_cpl_cb,
        L_cpl_be,
        L_loss_core,
        L_loss_burn,
        dR_core_dt,
        ddR_burn_dt,
        L_env_phot,
        tau_dyn_core,
        tau_dyn_burn,
        tau_nu_core,
        tau_nu_burn,
        tau_R_core,
        tau_R_burn,
        tau_ye_core,
        tau_ye_burn,
        tau_nu_core / std::max(tau_dyn_core, 1.0e-99),
        tau_R_core / std::max(tau_dyn_core, 1.0e-99),
        tau_ye_core / std::max(tau_dyn_core, 1.0e-99),
    };
}

State rhs(const State& y, const Params& p) {
    const Diagnostics d = diagnostics(y, p);

    const double burn_rate_core = d.s.Xsi_core / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.s.Xsi_burn /
                                  tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);

    const double lam_ec_core = lambda_ec(d.T_core, d.rho_core, d.s.Ye_core, d.s.Xige_core, 1.0, p);
    const double lam_ec_burn = lambda_ec(d.T_burn, d.rho_burn, d.s.Ye_burn, d.s.Xige_burn, p.ec_factor_burn, p);
    const double lam_beta_core = lambda_beta(d.T_core, d.rho_core, d.s.Ye_core, d.s.Xige_core, p.beta_factor_core, p);
    const double lam_beta_burn = lambda_beta(d.T_burn, d.rho_burn, d.s.Ye_burn, d.s.Xige_burn, p.beta_factor_burn, p);

    double dYe_core_dt = p.deltaYe_per_capture * (lam_beta_core - lam_ec_core);
    double dYe_burn_dt = p.deltaYe_per_capture * (lam_beta_burn - lam_ec_burn);

    if (d.s.Ye_core <= p.Ye_floor && dYe_core_dt < 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.Ye_core >= p.Ye_ceiling && dYe_core_dt > 0.0) {
        dYe_core_dt = 0.0;
    }
    if (d.s.Ye_burn <= p.Ye_floor && dYe_burn_dt < 0.0) {
        dYe_burn_dt = 0.0;
    }
    if (d.s.Ye_burn >= p.Ye_ceiling && dYe_burn_dt > 0.0) {
        dYe_burn_dt = 0.0;
    }

    return {
        d.dR_core_dt / std::max(d.s.R_core, p.R_floor),
        d.ddR_burn_dt / std::max(d.s.dR_burn, p.dR_floor),
        -burn_rate_core,
        burn_rate_core,
        dYe_core_dt,
        -burn_rate_burn,
        burn_rate_burn,
        dYe_burn_dt,
    };
}

State state_add_scaled(const State& a, const State& b, double scale) {
    State out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = a[i] + scale * b[i];
    }
    return out;
}

State rk4_step(const State& y, double dt, const Params& p) {
    const State k1 = rhs(y, p);
    const State k2 = rhs(state_add_scaled(y, k1, 0.5 * dt), p);
    const State k3 = rhs(state_add_scaled(y, k2, 0.5 * dt), p);
    const State k4 = rhs(state_add_scaled(y, k3, dt), p);

    State out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = y[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0;
    }
    return out;
}

std::string check_stop_condition(const Diagnostics& d, const Params& p) {
    if (p.enable_xsi_stop > 0.5 && d.s.Xsi_core <= p.Xsi_finish) {
        return "Xsi core finish trigger";
    }
    if (p.enable_temperature_stop > 0.5 && d.T_core >= p.T_ceiling) {
        return "temperature ceiling safety";
    }
    if (p.enable_density_stop > 0.5 && d.rho_core >= p.rho_stop) {
        return "density stop trigger";
    }
    if (p.enable_tau_nu_stop > 0.5 && d.tau_nu_core <= p.tau_nu_to_tau_dyn_trigger * d.tau_dyn_core) {
        return "tau_nu/tau_dyn trigger";
    }
    if (p.enable_tau_R_stop > 0.5 && d.tau_R_core <= p.tau_R_to_tau_dyn_trigger * d.tau_dyn_core) {
        return "tau_R/tau_dyn trigger";
    }
    if (p.enable_tau_ye_stop > 0.5 && d.tau_ye_core <= p.tau_ye_to_tau_dyn_trigger * d.tau_dyn_core) {
        return "tau_ye/tau_dyn trigger";
    }
    return "";
}

State build_initial_state(const Params& p, const InitialState& y0) {
    const double mu_core_0 = mean_molecular_weight(y0.Xsi_core, y0.Xige_core, y0.Ye_core, p.A_other_core, p);
    const double mu_burn_0 = mean_molecular_weight(y0.Xsi_burn, y0.Xige_burn, y0.Ye_burn, p.A_other_burn, p);

    const double R_core_0 = 1.0 / invR_from_T(y0.T_core, p.M_core, mu_core_0, p.virial_alpha_core);
    const double R_burn_0 = 1.0 / invR_from_T(y0.T_burn, p.M_core + 0.5 * p.M_burn, mu_burn_0, p.virial_alpha_burn);

    if (!(R_core_0 < R_burn_0 && R_burn_0 < p.R_env_fixed)) {
        throw std::runtime_error("Initial radii are not properly ordered.");
    }

    return {
        std::log(R_core_0),
        std::log(R_burn_0 - R_core_0),
        y0.Xsi_core,
        y0.Xige_core,
        y0.Ye_core,
        y0.Xsi_burn,
        y0.Xige_burn,
        y0.Ye_burn,
    };
}

IntegrationResult integrate(
    const Params& p,
    const InitialState& y0,
    double t_start,
    double t_end,
    double dt_internal,
    int output_points
) {
    if (dt_internal <= 0.0) {
        throw std::invalid_argument("dt_internal must be positive.");
    }
    if (output_points < 2) {
        throw std::invalid_argument("output_points must be at least 2.");
    }
    if (t_end <= t_start) {
        throw std::invalid_argument("t_end must be larger than t_start.");
    }

    State y = build_initial_state(p, y0);
    double t = t_start;
    const double dt_output = (t_end - t_start) / static_cast<double>(output_points - 1);

    std::vector<TimeSample> series;
    series.reserve(static_cast<std::size_t>(output_points));
    Diagnostics d0 = diagnostics(y, p);
    series.push_back({t, y, d0});
    std::string t_fin_mode = check_stop_condition(d0, p);
    double t_fin = t;
    if (!t_fin_mode.empty()) {
        return {series, t_fin, t_fin_mode};
    }

    for (int i = 1; i < output_points; ++i) {
        const double t_target = t_start + dt_output * static_cast<double>(i);
        while (t + 1.0e-12 < t_target) {
            const double dt = std::min(dt_internal, t_target - t);
            y = rk4_step(y, dt, p);
            t += dt;
            const Diagnostics d_step = diagnostics(y, p);
            t_fin_mode = check_stop_condition(d_step, p);
            if (!t_fin_mode.empty()) {
                series.push_back({t, y, d_step});
                return {series, t, t_fin_mode};
            }
        }
        series.push_back({t, y, diagnostics(y, p)});
    }

    t_fin = series.back().t;
    return {series, t_fin, "end time"};
}

void write_csv(const std::string& path, const IntegrationResult& result) {
    const std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output: " + path);
    }

    out << "t_s,t_day,T_core,T_burn,Ye_core,Ye_burn,Xsi_core,Xige_core,Xsi_burn,Xige_burn,"
           "L_nu_total,L_th_total,L_ec_total,L_beta_total,L_pair_total,L_photo_total,L_plasma_total,L_nuc_total,"
           "rho_core,rho_burn,rho_env,eta_core,eta_burn,"
           "tau_dyn_core,tau_nu_core,tau_R_core,tau_ye_core,tau_nu_over_tau_dyn_core,"
           "tau_R_over_tau_dyn_core,tau_ye_over_tau_dyn_core,t_fin_s,tau_to_fin_s\n";
    out << std::setprecision(16);

    for (const TimeSample& sample : result.series) {
        const Diagnostics& d = sample.d;
        const double L_nu_total = d.L_nu_core + d.L_nu_burn;
        const double L_th_total = d.L_th_core + d.L_th_burn;
        const double L_ec_total = d.L_ec_core + d.L_ec_burn;
        const double L_beta_total = d.L_beta_core + d.L_beta_burn;
        const double L_pair_total = d.L_pair_core + d.L_pair_burn;
        const double L_photo_total = d.L_photo_core + d.L_photo_burn;
        const double L_plasma_total = d.L_plasma_core + d.L_plasma_burn;
        const double L_nuc_total = d.L_nuc_core + d.L_nuc_burn;
        const double tau_to_fin = std::max(result.t_fin - sample.t, 0.0);
        out << sample.t << ','
            << sample.t / seconds_per_day << ','
            << d.T_core << ','
            << d.T_burn << ','
            << d.s.Ye_core << ','
            << d.s.Ye_burn << ','
            << d.s.Xsi_core << ','
            << d.s.Xige_core << ','
            << d.s.Xsi_burn << ','
            << d.s.Xige_burn << ','
            << L_nu_total << ','
            << L_th_total << ','
            << L_ec_total << ','
            << L_beta_total << ','
            << L_pair_total << ','
            << L_photo_total << ','
            << L_plasma_total << ','
            << L_nuc_total << ','
            << d.rho_core << ','
            << d.rho_burn << ','
            << d.rho_env << ','
            << d.eta_core << ','
            << d.eta_burn << ','
            << d.tau_dyn_core << ','
            << d.tau_nu_core << ','
            << d.tau_R_core << ','
            << d.tau_ye_core << ','
            << d.tau_nu_over_tau_dyn_core << ','
            << d.tau_R_over_tau_dyn_core << ','
            << d.tau_ye_over_tau_dyn_core << ','
            << result.t_fin << ','
            << tau_to_fin << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Params params;
        InitialState y0;
        RunConfig run;

        std::vector<std::string> positional;
        std::vector<std::string> override_tokens;
        std::string config_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--config") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--config requires a path");
                }
                config_path = argv[++i];
                continue;
            }
            if (arg == "--set") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--set requires section.key=value");
                }
                override_tokens.push_back(argv[++i]);
                continue;
            }
            positional.push_back(arg);
        }

        if (!config_path.empty()) {
            load_inlist(config_path, params, y0, run);
        }
        for (const std::string& token : override_tokens) {
            apply_override(token, params, y0, run);
        }
        synchronize_legacy_thermal_factors(params);

        if (positional.size() >= 1) {
            run.dt_internal = std::stod(positional[0]);
        }
        if (positional.size() >= 2) {
            run.output_points = std::stoi(positional[1]);
        }
        if (positional.size() >= 3) {
            run.csv_path = positional[2];
        }

        const auto result = integrate(
            params,
            y0,
            run.t_start_days * seconds_per_day,
            run.t_end_days * seconds_per_day,
            run.dt_internal,
            run.output_points
        );
        write_csv(run.csv_path, result);

        const Diagnostics& first = result.series.front().d;
        const Diagnostics& last = result.series.back().d;

        double peak_L_nu_total = -std::numeric_limits<double>::infinity();
        double peak_time_days = 0.0;
        for (const TimeSample& sample : result.series) {
            const double L_nu_total = sample.d.L_nu_core + sample.d.L_nu_burn;
            if (L_nu_total > peak_L_nu_total) {
                peak_L_nu_total = L_nu_total;
                peak_time_days = sample.t / seconds_per_day;
            }
        }

        const double initial_L_nu_total = first.L_nu_core + first.L_nu_burn;
        const double final_L_nu_total = last.L_nu_core + last.L_nu_burn;
        const double initial_L_th_total = first.L_th_core + first.L_th_burn;
        const double final_L_th_total = last.L_th_core + last.L_th_burn;
        const double initial_L_ec_total = first.L_ec_core + first.L_ec_burn;
        const double final_L_ec_total = last.L_ec_core + last.L_ec_burn;
        const double initial_L_beta_total = first.L_beta_core + first.L_beta_burn;
        const double final_L_beta_total = last.L_beta_core + last.L_beta_burn;

        std::cout << std::scientific << std::setprecision(4);
        std::cout << "===== Extended 3-zone toy model summary (C++) =====\n";
        std::cout << "t_start            = " << run.t_start_days << " day\n";
        std::cout << "t_end              = " << run.t_end_days << " day\n";
        std::cout << "output_points      = " << run.output_points << "\n";
        std::cout << "dt_internal        = " << run.dt_internal << " s\n";
        std::cout << "t_fin mode         = " << result.t_fin_mode << "\n";
        std::cout << "t_fin              = " << result.t_fin / seconds_per_day << " day\n";
        if (!config_path.empty()) {
            std::cout << "config             = " << config_path << "\n";
        }
        std::cout << '\n';
        std::cout << "Initial T_core       = " << first.T_core << " K\n";
        std::cout << "Final T_core         = " << last.T_core << " K\n";
        std::cout << "Initial Ye_core      = " << first.s.Ye_core << "\n";
        std::cout << "Final Ye_core        = " << last.s.Ye_core << "\n";
        std::cout << "Initial Xsi_core     = " << first.s.Xsi_core << "\n";
        std::cout << "Final Xsi_core       = " << last.s.Xsi_core << "\n";
        std::cout << "Initial Xige_core    = " << first.s.Xige_core << "\n";
        std::cout << "Final Xige_core      = " << last.s.Xige_core << "\n\n";
        std::cout << "Initial T_burn       = " << first.T_burn << " K\n";
        std::cout << "Final T_burn         = " << last.T_burn << " K\n";
        std::cout << "Initial Ye_burn      = " << first.s.Ye_burn << "\n";
        std::cout << "Final Ye_burn        = " << last.s.Ye_burn << "\n\n";
        std::cout << "Initial L_nu_total   = " << initial_L_nu_total << " erg/s\n";
        std::cout << "Final L_nu_total     = " << final_L_nu_total << " erg/s\n";
        std::cout << "Peak L_nu_total      = " << peak_L_nu_total << " erg/s\n";
        std::cout << "Peak L_nu time       = " << peak_time_days << " day\n";
        std::cout << "Initial L_ec_total   = " << initial_L_ec_total << " erg/s\n";
        std::cout << "Final L_ec_total     = " << final_L_ec_total << " erg/s\n";
        std::cout << "Initial L_beta_total = " << initial_L_beta_total << " erg/s\n";
        std::cout << "Final L_beta_total   = " << final_L_beta_total << " erg/s\n";
        std::cout << "Initial L_th_total   = " << initial_L_th_total << " erg/s\n";
        std::cout << "Final L_th_total     = " << final_L_th_total << " erg/s\n";
        std::cout << "Final tau_nu/tau_dyn = " << last.tau_nu_over_tau_dyn_core << "\n";
        std::cout << "Final tau_R/tau_dyn  = " << last.tau_R_over_tau_dyn_core << "\n";
        std::cout << "Final tau_ye/tau_dyn = " << last.tau_ye_over_tau_dyn_core << "\n";
        std::cout << "\nCSV output: " << run.csv_path << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return EXIT_FAILURE;
    }
}
