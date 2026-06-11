#pragma once

#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace presn_v5_2 {

constexpr double G = 6.67430e-8;
constexpr double k_B = 1.380649e-16;
constexpr double m_u = 1.66053906660e-24;
constexpr double MEV_TO_ERG = 1.602176634e-6;
constexpr double R_sun = 6.957e10;
constexpr double seconds_per_day = 86400.0;

using State = std::vector<double>;

struct Params {
    double T_ref = 3.0e9;
    double rho_thermal_ref = 1.0e7;
    double M_core = 1.40 * 1.989e33;
    double M_burn = 0.80 * 1.989e33;
    double M_env = 10.0 * 1.989e33;

    double A_si = 28.0;
    double A_fe = 56.0;
    double A_co = 55.0;
    double A_ni = 56.0;
    double A_co56 = 56.0;
    double A_fe55 = 55.0;
    double A_other_core = 16.0;
    double A_other_burn = 16.0;
    double Ye_floor = 0.44;
    double Ye_ceiling = 0.50;
    double Ye_fe = 26.0 / 56.0;
    double Ye_co = 27.0 / 55.0;
    double Ye_ni = 28.0 / 56.0;
    double Ye_co56 = 27.0 / 56.0;
    double Ye_fe55 = 26.0 / 55.0;

    std::string eos_table_path = "data/mesa_eos_tables_v1.npz";
    std::string eos_core_table_path = "data/mesa_eos_core_table.csv";
    std::string eos_burn_table_path = "data/mesa_eos_burn_table.csv";
    std::string weak_table_path = "data/mesa_weak_minimal_v1_cpp.txt";
    std::string reaclib_path = "data/reaclib_approx21_minimal_v1_cpp.csv";

    double q_eff = 4.0e17;
    double tau_core_ref = 1.5e6;
    double tau_burn_ref = 2.5e6;
    double burn_n_core = 14.0;
    double burn_n_burn = 10.0;
    double burn_zone_factor = 0.04;
    double shell_mix_factor = 0.05;
    double burn_route_si_ref = -1.0;
    double burn_route_fe_ref = -1.0;
    double burn_route_co_ref = -1.0;

    double eps_pair_ref = 1.4e11;
    double eps_photo_ref = 4.0e8;
    double eps_plasma_ref = 1.2e9;
    std::string thermal_nu_model = "toy";
    double n_pair = 9.0;
    double n_photo = 8.0;
    double n_plasma = 4.0;
    double nu_factor_burn = 0.10;
    double photo_eta_suppress = 0.35;
    double plasma_eta_turnon = 0.35;
    double E_pair_base_MeV = 1.2;
    double E_pair_temp_MeV = 1.8;
    double E_photo_base_MeV = 0.6;
    double E_photo_temp_MeV = 1.0;
    double E_plasma_base_MeV = 0.3;
    double E_plasma_temp_MeV = 0.8;
    double E_thermal_max_MeV = 12.0;
    double thermal_nue_frac = 1.0 / 6.0;
    double thermal_anue_frac = 1.0 / 6.0;

    double ec_factor_burn = 0.25;
    double beta_factor_burn = 0.12;

    double C_cpl_cb = 5.0e32;
    double C_cpl_be = 2.0e32;
    double virial_alpha_core = 0.25;
    double virial_alpha_burn = 0.20;

    double T_env_fixed = 4.0e3;
    double R_env_fixed = 800.0 * R_sun;

    double T_ceiling = 5.5e9;
    double T_clip_max = 9.0e9;
    double Xsi_finish = 0.05;
    double tau_nu_to_tau_dyn_trigger = 10.0;
    bool enable_timescale_event = false;
    bool enable_quasistatic_event = true;
    double tau_R_to_tau_dyn_trigger = 5.0;
    bool enable_gamma1_event = true;
    double gamma1_floor = 1.345;
    bool enable_ye_timescale_event = true;
    double tau_ye_to_tau_dyn_trigger = 3.0;
    bool enable_fuel_finish_event = false;
    bool enable_ceiling_event = false;
    double post_fin_step = 300.0;
    int tail_steps_after_fin = 0;
    std::string T_state_max = "clip";

    std::string solver_mode = "quasi_static";
    std::string dynamic_velocity_init = "inherit";
    double dynamic_switch_tauR_ratio = 1.0e3;
    double dynamic_switch_chi_hse = 0.10;
    double dynamic_switch_gamma1 = 1.355;
    double dynamic_rho_stop = 1.0e10;
    double dynamic_T_stop = 8.0e9;
    double dynamic_v_stop = 1.0e8;
    std::string dynamic_raw_T_stop = "state";
    bool enable_bounce_event = false;
    double dynamic_bounce_rho_min = 1.0e12;
    double dynamic_bounce_v_eps = 0.0;
    std::string qs_ivp_method = "Radau";
    std::string dyn_ivp_method = "Radau";
    double dynamic_max_step = 5.0;

    double qs_rtol = 5.0e-8;
    double qs_atol_logrho = 1.0e-9;
    double qs_atol_lns = 1.0e-9;
    double qs_atol_ye = 5.0e-11;
    double qs_atol_structure = 1.0e-9;
    double qs_atol_comp = 5.0e-12;
    double dyn_rtol = 5.0e-8;
    double dyn_atol_logR = 1.0e-8;
    double dyn_atol_v = 1.0e-2;
    double dyn_atol_logT = 1.0e-8;
    double dyn_atol_lns = 1.0e-8;
    double dyn_atol_ye = 5.0e-11;
    double dyn_atol_comp = 5.0e-12;

    bool enable_event_refine = true;
    double qs_refine_window = 2.0e4;
    double qs_refine_rtol = 1.0e-9;
    double qs_refine_max_step = 60.0;
    double dyn_refine_window = 2.0e2;
    double dyn_refine_rtol = 1.0e-9;
    double dyn_refine_max_step = 0.5;

    int diag_smooth_window = 7;
    int diag_tail_drop_points = 3;
    int sample_tail_points = 1200;
    double sample_tail_min_dt = 1.0;

    double T_floor = 5.0e8;
    double rho_floor = 1.0e-12;
    double tau_floor = 1.0e-3;
    double R_floor = 1.0e7;
    double dR_floor = 1.0e7;
    double hse_floor = 1.0e-30;
};

struct InitialState {
    double rho_core_init = 1.42234077043583e7;
    double s_core_init = 1.7714618043003562e8;
    double Ye_core_init = 0.4996850649350649;
    double T_core = 2.90e9;
    double Xsi_core = 0.85;
    double Xfe_core = 0.005;
    double Xco_core = 0.015;
    double Xni_core = 0.080;
    double Xco56_core = 0.0;
    double Xfe55_core = 0.0;

    double rho_burn_init = 4.172273315233487e6;
    double s_burn_init = 2.2150825334110582e8;
    double Ye_burn_init = 0.4968506493506494;
    double T_burn = 2.10e9;
    double Xsi_burn = 0.35;
    double Xfe_burn = 0.05;
    double Xco_burn = 0.15;
    double Xni_burn = 0.25;
    double Xco56_burn = 0.0;
    double Xfe55_burn = 0.0;
};

struct RunConfig {
    double t_start_days = 0.0;
    double t_end_days = 10.0;
    int output_points = 2000;
    double dt_internal = 300.0;
    std::string csv_path = "outputs/three_zone_presn_neutrino_v5_2_cpp.csv";
};

struct SpeciesPack {
    double Xsi = 0.0;
    double Xfe = 0.0;
    double Xco = 0.0;
    double Xni = 0.0;
    double Xco56 = 0.0;
    double Xfe55 = 0.0;
    double Xother = 0.0;
    double Xige = 0.0;
    double Ye = 0.5;
};

struct UnpackedState {
    bool dynamic_state = false;
    bool quasi_static_thermo_state = false;
    double R_core = 0.0;
    double R_burn = 0.0;
    double R_env = 0.0;
    double dR_burn = 0.0;
    double v_core = 0.0;
    double v_burn = 0.0;
    double rho_core_state = 0.0;
    double rho_burn_state = 0.0;
    double s_core_state = 0.0;
    double s_burn_state = 0.0;
    double T_core_state = 0.0;
    double T_burn_state = 0.0;
    SpeciesPack core;
    SpeciesPack burn;
};

struct WeakQuery {
    double lambda_forward = 0.0;
    double lambda_reverse = 0.0;
    double eps_forward_MeV_per_nucleus_s = 0.0;
    double eps_reverse_MeV_per_nucleus_s = 0.0;
};

struct ZoneLuminosities {
    double lam_ec = 0.0;
    double lam_beta = 0.0;
    double r_ec_co55 = 0.0;
    double r_ec_ni56 = 0.0;
    double r_beta_fe55 = 0.0;
    double r_beta_co56 = 0.0;
    double L_pair_E = 0.0;
    double L_photo_E = 0.0;
    double L_plasma_E = 0.0;
    double L_ec_E = 0.0;
    double L_beta_E = 0.0;
    double L_pair_N = 0.0;
    double L_photo_N = 0.0;
    double L_plasma_N = 0.0;
    double L_ec_N = 0.0;
    double L_beta_N = 0.0;
    double L_th_total_E = 0.0;
    double L_th_total_N = 0.0;
    double L_weak_total_E = 0.0;
    double L_weak_total_N = 0.0;
    double L_thermal_nue_E = 0.0;
    double L_thermal_anue_E = 0.0;
    double L_thermal_nue_N = 0.0;
    double L_thermal_anue_N = 0.0;
    double L_weak_nue_E = 0.0;
    double L_weak_anue_E = 0.0;
    double L_weak_nue_N = 0.0;
    double L_weak_anue_N = 0.0;
    double L_nue_E = 0.0;
    double L_anue_E = 0.0;
    double L_nue_N = 0.0;
    double L_anue_N = 0.0;
    double L_total_E = 0.0;
    double L_total_N = 0.0;
};

struct RouteRates {
    double si_scale = 0.0;
    double fe_scale = 0.0;
    double co_scale = 0.0;
};

struct EosRecord {
    double logRho = 0.0;
    double logT = 0.0;
    double Xsi = 0.0;
    double Ye = 0.0;
    double lnPgas = 0.0;
    double lnE = 0.0;
    double lnS = 0.0;
    double Cv = 0.0;
    double gamma1 = 0.0;
    double eta = 0.0;
};

struct EosQuery {
    double lnPgas = 0.0;
    double lnE = 0.0;
    double lnS = 0.0;
    double Cv = 0.0;
    double gamma1 = 0.0;
    double eta = 0.0;
};

struct Diagnostics {
    UnpackedState s;
    double mu_core = 0.0;
    double mu_burn = 0.0;
    double T_core = 0.0;
    double T_burn = 0.0;
    double T_env = 0.0;
    double rho_core = 0.0;
    double rho_burn = 0.0;
    double rho_env = 0.0;
    double Pgas_core = 0.0;
    double Pgas_burn = 0.0;
    double Pgas_env = 0.0;
    double e_core = 0.0;
    double e_burn = 0.0;
    double s_core = 0.0;
    double s_burn = 0.0;
    double cv_core = 0.0;
    double cv_burn = 0.0;
    double gamma1_core = 0.0;
    double gamma1_burn = 0.0;
    double eta_e_core = 0.0;
    double eta_e_burn = 0.0;
    double gamma1_minus_4third_core = 0.0;
    double gamma1_minus_4third_burn = 0.0;
    RouteRates route_core;
    RouteRates route_burn;
    ZoneLuminosities nu_core;
    ZoneLuminosities nu_burn;
    double eps_nuc_core = 0.0;
    double eps_nuc_burn = 0.0;
    double L_nuc_core = 0.0;
    double L_nuc_burn = 0.0;
    double L_cpl_cb = 0.0;
    double L_cpl_be = 0.0;
    double L_loss_core = 0.0;
    double L_loss_burn = 0.0;
    double dR_core_dt = 0.0;
    double dR_burn_outer_dt = 0.0;
    double ddR_burn_dt = 0.0;
    double tau_dyn_core = 0.0;
    double tau_dyn_burn = 0.0;
    double tau_nu_core = 0.0;
    double tau_nu_burn = 0.0;
    double dYe_core_dt = 0.0;
    double dYe_burn_dt = 0.0;
    double tau_R_core = 0.0;
    double tau_R_burn = 0.0;
    double tau_ye_core = 0.0;
    double tau_ye_burn = 0.0;
    double chi_HSE_core = 0.0;
    double chi_HSE_burn = 0.0;
    double a_press_core = 0.0;
    double a_grav_core = 0.0;
    double a_res_core = 0.0;
    double a_press_burn = 0.0;
    double a_grav_burn = 0.0;
    double a_res_burn = 0.0;
    double tau_R_over_tau_dyn_core = 0.0;
    double tau_R_over_tau_dyn_burn = 0.0;
    double tau_ye_over_tau_dyn_core = 0.0;
    double tau_ye_over_tau_dyn_burn = 0.0;
    double tau_nu_over_tau_dyn_core = 0.0;
    double tau_nu_over_tau_dyn_burn = 0.0;
};

struct TimeSample {
    double t = 0.0;
    State y;
    Diagnostics d;
};

struct BranchResult {
    std::vector<TimeSample> series;
    double t_fin = 0.0;
    std::string t_fin_mode;
    bool ceiling_reached = false;
    State y_fin;
};

struct SolveResult {
    std::vector<TimeSample> series;
    double t_fin = 0.0;
    std::string t_fin_mode;
    bool ceiling_reached = false;
    bool has_switch = false;
    double t_switch = 0.0;
    std::string t_switch_mode;
};

struct EventSpec {
    std::string name;
    double value = 0.0;
    int direction = 0;
};

class MesaEOSZoneTable {
  public:
    void load(const std::string& path);
    EosQuery query(double logRho_q, double logT_q, double Xsi_q, double Ye_q) const;
    double invert_logT_from_entropy(double logRho_q, double lnS_target, double Xsi_q, double Ye_q, double logT_hint) const;

  private:
    std::vector<double> logRho_;
    std::vector<double> logT_;
    std::vector<double> xsi_;
    std::vector<double> ye_;
    std::vector<double> lnPgas_;
    std::vector<double> lnE_;
    std::vector<double> lnS_;
    std::vector<double> cv_;
    std::vector<double> gamma1_;
    std::vector<double> eta_;

    std::size_t flatten(std::size_t ir, std::size_t it, std::size_t ix, std::size_t iy) const;
    double interp_field(const std::vector<double>& field, double logRho_q, double logT_q, double Xsi_q, double Ye_q) const;
};

class MesaEOSLookup {
  public:
    void load(const Params& p);
    EosQuery query(const std::string& zone, double logRho_q, double logT_q, double Xsi_q, double Ye_q) const;
    double invert_logT_from_entropy(
        const std::string& zone,
        double logRho_q,
        double lnS_target,
        double Xsi_q,
        double Ye_q,
        double logT_hint
    ) const;

  private:
    MesaEOSZoneTable core_;
    MesaEOSZoneTable burn_;
};

struct WeakReactionTable {
    std::string key;
    std::string forward_name;
    std::string reverse_name;
    std::vector<double> t9_grid;
    std::vector<double> lYeRho;
    std::map<std::string, std::vector<double>> fields;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

class MesaWeakRateLookup {
  public:
    void load(const std::string& path);
    WeakQuery query(const std::string& forward_name, double rho_q, double Ye_q, double T_q) const;

  private:
    std::map<std::string, WeakReactionTable> reactions_;
    static double interp2(const WeakReactionTable& table, const std::string& field_name, double x, double y);
};

class ReaclibRateLibrary {
  public:
    void load(const std::string& path);
    double rate(const std::vector<std::string>& reactants, const std::vector<std::string>& products, double T9) const;

  private:
    struct Entry {
        std::vector<std::string> reactants;
        std::vector<std::string> products;
        std::vector<double> coeffs;
    };
    std::vector<Entry> entries_;
};

struct Resources {
    MesaEOSLookup eos;
    MesaWeakRateLookup weak;
    ReaclibRateLibrary reaclib;
};

std::string trim(const std::string& text);
std::string unquote(std::string value);
std::string strip_comments(const std::string& text);
std::vector<std::string> split_csv(const std::string& line);
bool parse_bool_token(std::string value, bool& out);
double parse_numeric_token(const std::string& value);
double clip(double value, double lo, double hi);
bool file_exists(const std::string& path);
std::string sibling_path(const std::string& base_path, const std::string& filename);
void resolve_cpp_asset_paths(Params& params);

void load_inlist(const std::string& path, Params& params, InitialState& y0, RunConfig& run);
void apply_override(const std::string& token, Params& params, InitialState& y0, RunConfig& run);

double clipped_temperature(double T, const Params& p);
double clipped_ye(double Ye, const Params& p);
double finite_event_threshold(double value);
double temperature_state_ceiling(const Params& p);
double raw_dynamic_temperature_stop(const Params& p);
bool is_dynamic_state(const State& y);
bool is_quasi_static_thermo_state(const State& y);

SpeciesPack clip_species(double Xsi, double Xfe, double Xco, double Xni, double Xco56, double Xfe55, double Ye, const Params& p);
double Xige_total(double Xfe, double Xco, double Xni, double Xco56, double Xfe55);
double mean_molecular_weight(const SpeciesPack& species, double A_other, const Params& p);
double mean_atomic_weight(const SpeciesPack& species, double A_other, const Params& p);
double mean_charge(const SpeciesPack& species, double A_other, const Params& p);
double mean_energy_pair_MeV(double T, const Params& p);
double mean_energy_photo_MeV(double T, const Params& p);
double mean_energy_plasma_MeV(double T, const Params& p);
double number_emissivity_from_energy(double epsilon_E, double E_MeV);
double weak_number_emissivity(double rate_nucleus, double X_group, double A_group);
double invR_from_T(double T, double M_enclosed, double mu, double virial_alpha);
double shell_mid_radius(double R_inner, double R_outer);
double tau_burn(double T, double tau_ref, double burn_n, const Params& p);
double epsilon_pair(double T, double rho, double zone_factor, const Params& p);
double epsilon_photo(double T, double rho, double eta_e, double zone_factor, const Params& p);
double epsilon_plasma(double T, double rho, double eta_e, double zone_factor, const Params& p);
double epsilon_nuc(double T, double Xsi, double tau_ref, double burn_n, double zone_burn_factor, const Params& p);
double core_radius_from_density(double rho, double M_core, const Params& p);
double burn_outer_radius_from_density(double R_core, double rho_burn, double M_burn, const Params& p);
double zone_entropy_from_eos(
    const std::string& zone,
    double rho,
    double T,
    double Xsi,
    double Ye,
    const Params& p,
    const Resources& res
);
double temperature_from_rho_entropy(
    const std::string& zone,
    double rho,
    double s_target,
    double Xsi,
    double Ye,
    double T_hint,
    const Params& p,
    const Resources& res
);
RouteRates approx21_route_rates(double T, const Params& p, const Resources& res);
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
);
UnpackedState unpack_state(const State& y, const Params& p, const Resources& res);
Diagnostics diagnostics(const State& y, const Params& p, const Resources& res);

State rhs_quasi_static(const State& y, const Params& p, const Resources& res);
State rhs_dynamic(const State& y, const Params& p, const Resources& res);
State state_add_scaled(const State& a, const State& b, double scale);
State rk4_step(const State& y, double dt, const std::function<State(const State&)>& rhs);
std::vector<EventSpec> evaluate_qs_events(const Diagnostics& d, const Params& p);
std::vector<EventSpec> evaluate_dynamic_events(const Diagnostics& d, const Params& p);
bool crossed_event(const EventSpec& prev, const EventSpec& next);
State advance_state(const State& y0, double dt, bool dynamic_mode, const Params& p, const Resources& res);
BranchResult integrate_branch(
    const State& y_init,
    double t0,
    double t1,
    double dt_internal,
    bool dynamic_mode,
    const Params& p,
    const Resources& res,
    bool allow_refine
);
BranchResult refine_branch(
    const std::vector<TimeSample>& coarse,
    std::size_t restart_index,
    double t_end,
    double dt_refine,
    bool dynamic_mode,
    const Params& p,
    const Resources& res
);
State build_initial_state(const Params& p, const InitialState& init, const Resources& res);
State build_dynamic_initial_state_from_qs(const State& y_qs, const Params& p, const Resources& res);
State build_dynamic_initial_state_from_init(const Params& p, const InitialState& init, const Resources& res);
std::vector<TimeSample> merge_series(const std::vector<TimeSample>& prefix, const std::vector<TimeSample>& suffix);
SolveResult solve_model(const Params& p, const InitialState& init, const Resources& res, const RunConfig& run);
void prepare_reference_scales(Params& p, const Resources& res);

void write_csv(const std::string& path, const SolveResult& result, int output_points);

}  // namespace presn_v5_2
