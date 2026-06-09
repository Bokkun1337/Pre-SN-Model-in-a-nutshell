#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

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

    std::string solver_mode = "quasi_static";
    std::string dynamic_velocity_init = "inherit";
    double dynamic_switch_tauR_ratio = 1.0e3;
    double dynamic_switch_chi_hse = 0.10;
    double dynamic_switch_gamma1 = 1.355;
    bool enable_dynamic_tauR_event = true;
    double dynamic_tauR_to_tau_dyn_trigger = 10.0;
    bool enable_dynamic_nu_timescale_event = true;
    double dynamic_tau_nu_to_tau_dyn_trigger = 10.0;
    bool enable_dynamic_ye_timescale_event = true;
    double dynamic_tau_ye_to_tau_dyn_trigger = 10.0;
    double dynamic_rho_stop = 1.0e10;
    double dynamic_T_stop = 8.0e9;
    double dynamic_v_stop = 1.0e8;
    double dynamic_max_step = 5.0;

    double qs_rtol = 5.0e-8;
    double qs_atol_structure = 1.0e-9;
    double qs_atol_comp = 5.0e-12;
    double dyn_rtol = 5.0e-8;
    double dyn_atol_logR = 1.0e-8;
    double dyn_atol_v = 1.0e-2;
    double dyn_atol_logT = 1.0e-8;
    double dyn_atol_comp = 5.0e-12;

    bool enable_event_refine = true;
    double qs_refine_window = 2.0e4;
    double qs_refine_max_step = 60.0;
    double dyn_refine_window = 2.0e2;
    double dyn_refine_max_step = 0.5;

    int diag_smooth_window = 7;
    int diag_tail_drop_points = 3;
    double T_floor = 5.0e8;
    double rho_floor = 1.0e-12;
    double tau_floor = 1.0e-3;
    double R_floor = 1.0e7;
    double dR_floor = 1.0e7;
    double hse_floor = 1.0e-30;
};

struct InitialState {
    double T_core = 2.90e9;
    double Xsi_core = 0.85;
    double Xfe_core = 0.005;
    double Xco_core = 0.015;
    double Xni_core = 0.080;
    double Xco56_core = 0.0;
    double Xfe55_core = 0.0;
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
    std::string csv_path = "outputs/three_zone_presn_neutrino_v5_cpp.csv";
    bool live_plot = false;
    int live_plot_every = 5;
    std::string live_plot_backend = "gnuplot";
    std::string live_plot_terminal = "qt size 1400,900";
    std::string live_plot_data_path = "outputs/three_zone_presn_neutrino_v5_cpp_live.dat";
};

struct SpeciesPack {
    double Xsi;
    double Xfe;
    double Xco;
    double Xni;
    double Xco56;
    double Xfe55;
    double Xother;
    double Xige;
    double Ye;
};

struct UnpackedState {
    bool dynamic_state;
    double R_core;
    double R_burn;
    double R_env;
    double dR_burn;
    double v_core;
    double v_burn;
    double T_core_state;
    double T_burn_state;
    SpeciesPack core;
    SpeciesPack burn;
};

struct WeakQuery {
    double lambda_forward;
    double lambda_reverse;
    double eps_forward_MeV_per_nucleus_s;
    double eps_reverse_MeV_per_nucleus_s;
};

struct ZoneLuminosities {
    double lam_ec;
    double lam_beta;
    double r_ec_co55;
    double r_ec_ni56;
    double r_beta_fe55;
    double r_beta_co56;
    double L_pair_E;
    double L_photo_E;
    double L_plasma_E;
    double L_ec_E;
    double L_beta_E;
    double L_pair_N;
    double L_photo_N;
    double L_plasma_N;
    double L_ec_N;
    double L_beta_N;
    double L_th_total_E;
    double L_th_total_N;
    double L_weak_total_E;
    double L_weak_total_N;
    double L_thermal_nue_E;
    double L_thermal_anue_E;
    double L_thermal_nue_N;
    double L_thermal_anue_N;
    double L_weak_nue_E;
    double L_weak_anue_E;
    double L_weak_nue_N;
    double L_weak_anue_N;
    double L_nue_E;
    double L_anue_E;
    double L_nue_N;
    double L_anue_N;
    double L_total_E;
    double L_total_N;
};

struct RouteRates {
    double si_scale;
    double fe_scale;
    double co_scale;
};

struct Diagnostics {
    UnpackedState s;
    double mu_core;
    double mu_burn;
    double T_core;
    double T_burn;
    double rho_core;
    double rho_burn;
    double rho_env;
    double Pgas_core;
    double Pgas_burn;
    double cv_core;
    double cv_burn;
    double gamma1_core;
    double gamma1_burn;
    double eta_e_core;
    double eta_e_burn;
    RouteRates route_core;
    RouteRates route_burn;
    ZoneLuminosities nu_core;
    ZoneLuminosities nu_burn;
    double L_nuc_core;
    double L_nuc_burn;
    double L_cpl_cb;
    double L_cpl_be;
    double L_loss_core;
    double L_loss_burn;
    double dR_core_dt;
    double ddR_burn_dt;
    double tau_dyn_core;
    double tau_dyn_burn;
    double tau_nu_core;
    double tau_nu_burn;
    double dYe_core_dt;
    double dYe_burn_dt;
    double tau_R_core;
    double tau_R_burn;
    double tau_ye_core;
    double tau_ye_burn;
    double chi_HSE_core;
    double chi_HSE_burn;
    double a_res_core;
    double a_res_burn;
    double tau_R_over_tau_dyn_core;
    double tau_R_over_tau_dyn_burn;
    double tau_ye_over_tau_dyn_core;
    double tau_ye_over_tau_dyn_burn;
    double tau_nu_over_tau_dyn_core;
    double tau_nu_over_tau_dyn_burn;
};

struct TimeSample {
    double t;
    State y;
    Diagnostics d;
};

struct BranchResult {
    std::vector<TimeSample> series;
    double t_fin;
    std::string t_fin_mode;
    bool ceiling_reached;
    State y_fin;
};

struct SolveResult {
    std::vector<TimeSample> series;
    double t_fin;
    std::string t_fin_mode;
    bool ceiling_reached;
    bool has_switch;
    double t_switch;
    std::string t_switch_mode;
};

using SeriesObserver = std::function<void(const std::vector<TimeSample>&, bool)>;

bool shell_command_exists(const std::string& command) {
    const std::string probe = "command -v " + command + " >/dev/null 2>&1";
    return std::system(probe.c_str()) == 0;
}

class LivePlotter {
public:
    explicit LivePlotter(const RunConfig& run) : run_(run) {
        if (!run_.live_plot) {
            return;
        }
        ensure_parent_dir(run_.live_plot_data_path);
        if (run_.live_plot_backend != "gnuplot") {
            warning_ = "unsupported live_plot_backend=" + run_.live_plot_backend + " (expected gnuplot)";
            write_data({});
            return;
        }
        if (!shell_command_exists("gnuplot")) {
            warning_ = "gnuplot not found in PATH; live data file will still be written";
            write_data({});
            return;
        }
        pipe_ = popen("gnuplot -persist", "w");
        if (!pipe_) {
            warning_ = "failed to launch gnuplot; live data file will still be written";
            write_data({});
            return;
        }
        active_ = true;
        write_data({});
    }

    ~LivePlotter() {
        if (pipe_) {
            pclose(pipe_);
        }
    }

    bool enabled() const { return run_.live_plot; }
    bool active() const { return active_; }
    const std::string& warning() const { return warning_; }

    void publish(const std::vector<TimeSample>& series, bool force) {
        if (!enabled()) {
            return;
        }
        if (!force && series.size() < next_refresh_size_) {
            return;
        }
        write_data(series);
        if (active_) {
            render_gnuplot();
        }
        next_refresh_size_ = series.size() + static_cast<std::size_t>(std::max(run_.live_plot_every, 1));
    }

private:
    static void ensure_parent_dir(const std::string& path) {
        const std::filesystem::path out_path(path);
        if (!out_path.parent_path().empty()) {
            std::filesystem::create_directories(out_path.parent_path());
        }
    }

    std::string gnuplot_path_literal() const {
        std::string quoted;
        quoted.reserve(run_.live_plot_data_path.size() + 8);
        for (char ch : run_.live_plot_data_path) {
            if (ch == '\\') {
                quoted += "\\\\";
            } else if (ch == '\'') {
                quoted += "''";
            } else {
                quoted += ch;
            }
        }
        return quoted;
    }

    void write_data(const std::vector<TimeSample>& series) const {
        std::ofstream out(run_.live_plot_data_path);
        if (!out) {
            throw std::runtime_error("Failed to open live plot data output: " + run_.live_plot_data_path);
        }
        out << "# t_s t_day T_core T_burn rho_core rho_burn Ye_core Ye_burn gamma1_core gamma1_burn chi_HSE_core chi_HSE_burn\n";
        out << std::setprecision(16);
        for (const TimeSample& sample : series) {
            const Diagnostics& d = sample.d;
            out << sample.t << ' '
                << sample.t / seconds_per_day << ' '
                << d.T_core << ' '
                << d.T_burn << ' '
                << d.rho_core << ' '
                << d.rho_burn << ' '
                << d.s.core.Ye << ' '
                << d.s.burn.Ye << ' '
                << d.gamma1_core << ' '
                << d.gamma1_burn << ' '
                << d.chi_HSE_core << ' '
                << d.chi_HSE_burn << '\n';
        }
    }

    void render_gnuplot() {
        const std::string path = gnuplot_path_literal();
        std::fprintf(pipe_, "set term %s\n", run_.live_plot_terminal.c_str());
        std::fprintf(pipe_, "set key outside\n");
        std::fprintf(pipe_, "set grid\n");
        std::fprintf(pipe_, "set multiplot layout 2,2 rowsfirst title '3-zone pre-SN neutrino v5 live'\n");
        std::fprintf(pipe_, "set xlabel 't [day]'\n");
        std::fprintf(pipe_, "set ylabel 'T [K]'\n");
        std::fprintf(pipe_, "set logscale y\n");
        std::fprintf(pipe_, "plot '%s' using 2:3 with lines lw 2 title 'core', '%s' using 2:4 with lines lw 2 title 'burn'\n", path.c_str(), path.c_str());
        std::fprintf(pipe_, "set xlabel 't [day]'\n");
        std::fprintf(pipe_, "set ylabel 'rho [g cm^{-3}]'\n");
        std::fprintf(pipe_, "set logscale y\n");
        std::fprintf(pipe_, "plot '%s' using 2:5 with lines lw 2 title 'core', '%s' using 2:6 with lines lw 2 title 'burn'\n", path.c_str(), path.c_str());
        std::fprintf(pipe_, "unset logscale y\n");
        std::fprintf(pipe_, "set xlabel 't [day]'\n");
        std::fprintf(pipe_, "set ylabel 'Ye'\n");
        std::fprintf(pipe_, "plot '%s' using 2:7 with lines lw 2 title 'core', '%s' using 2:8 with lines lw 2 title 'burn'\n", path.c_str(), path.c_str());
        std::fprintf(pipe_, "set xlabel 'log10 rho [g cm^{-3}]'\n");
        std::fprintf(pipe_, "set ylabel 'log10 T [K]'\n");
        std::fprintf(pipe_, "plot '%s' using (log10($5)):(log10($3)) with lines lw 2 title 'core', '%s' using (log10($6)):(log10($4)) with lines lw 2 title 'burn'\n", path.c_str(), path.c_str());
        std::fprintf(pipe_, "unset multiplot\n");
        std::fflush(pipe_);
    }

    RunConfig run_;
    std::FILE* pipe_ = nullptr;
    bool active_ = false;
    std::size_t next_refresh_size_ = 1;
    std::string warning_;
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

bool parse_bool_token(std::string value, bool& out) {
    value = trim(value);
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    if (value == "true" || value == ".true." || value == "yes" || value == "on" || value == "1") {
        out = true;
        return true;
    }
    if (value == "false" || value == ".false." || value == "no" || value == "off" || value == "0") {
        out = false;
        return true;
    }
    return false;
}

double parse_numeric_token(const std::string& value) {
    try {
        return std::stod(trim(value));
    } catch (const std::exception& ex) {
        throw std::runtime_error("Failed to parse numeric token: [" + value + "]");
    }
}

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string part;
    while (std::getline(ss, part, ',')) {
        parts.push_back(trim(part));
    }
    return parts;
}

std::vector<std::string> split_semicolon(const std::string& text) {
    std::vector<std::string> parts;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ';')) {
        part = trim(part);
        if (!part.empty()) {
            parts.push_back(part);
        }
    }
    return parts;
}

std::vector<double> parse_double_list(const std::string& text) {
    std::vector<double> values;
    std::stringstream ss(text);
    std::string part;
    while (std::getline(ss, part, ',')) {
        const std::string t = trim(part);
        if (!t.empty()) {
            values.push_back(std::stod(t));
        }
    }
    return values;
}

double clip(double x, double lo, double hi) {
    return std::min(std::max(x, lo), hi);
}

double clipped_temperature(double T, const Params& p) {
    return clip(T, p.T_floor, p.T_clip_max);
}

double clipped_ye(double Ye, const Params& p) {
    return clip(Ye, p.Ye_floor, p.Ye_ceiling);
}

bool assign_param_numeric(Params& p, const std::string& key, double value) {
#define SET_PARAM_NUM(name) if (key == #name) { p.name = value; return true; }
    SET_PARAM_NUM(T_ref)
    SET_PARAM_NUM(rho_thermal_ref)
    SET_PARAM_NUM(M_core)
    SET_PARAM_NUM(M_burn)
    SET_PARAM_NUM(M_env)
    SET_PARAM_NUM(A_si)
    SET_PARAM_NUM(A_fe)
    SET_PARAM_NUM(A_co)
    SET_PARAM_NUM(A_ni)
    SET_PARAM_NUM(A_co56)
    SET_PARAM_NUM(A_fe55)
    SET_PARAM_NUM(A_other_core)
    SET_PARAM_NUM(A_other_burn)
    SET_PARAM_NUM(Ye_floor)
    SET_PARAM_NUM(Ye_ceiling)
    SET_PARAM_NUM(Ye_fe)
    SET_PARAM_NUM(Ye_co)
    SET_PARAM_NUM(Ye_ni)
    SET_PARAM_NUM(Ye_co56)
    SET_PARAM_NUM(Ye_fe55)
    SET_PARAM_NUM(q_eff)
    SET_PARAM_NUM(tau_core_ref)
    SET_PARAM_NUM(tau_burn_ref)
    SET_PARAM_NUM(burn_n_core)
    SET_PARAM_NUM(burn_n_burn)
    SET_PARAM_NUM(burn_zone_factor)
    SET_PARAM_NUM(shell_mix_factor)
    SET_PARAM_NUM(burn_route_si_ref)
    SET_PARAM_NUM(burn_route_fe_ref)
    SET_PARAM_NUM(burn_route_co_ref)
    SET_PARAM_NUM(eps_pair_ref)
    SET_PARAM_NUM(eps_photo_ref)
    SET_PARAM_NUM(eps_plasma_ref)
    SET_PARAM_NUM(n_pair)
    SET_PARAM_NUM(n_photo)
    SET_PARAM_NUM(n_plasma)
    SET_PARAM_NUM(nu_factor_burn)
    SET_PARAM_NUM(photo_eta_suppress)
    SET_PARAM_NUM(plasma_eta_turnon)
    SET_PARAM_NUM(E_pair_base_MeV)
    SET_PARAM_NUM(E_pair_temp_MeV)
    SET_PARAM_NUM(E_photo_base_MeV)
    SET_PARAM_NUM(E_photo_temp_MeV)
    SET_PARAM_NUM(E_plasma_base_MeV)
    SET_PARAM_NUM(E_plasma_temp_MeV)
    SET_PARAM_NUM(E_thermal_max_MeV)
    SET_PARAM_NUM(thermal_nue_frac)
    SET_PARAM_NUM(thermal_anue_frac)
    SET_PARAM_NUM(ec_factor_burn)
    SET_PARAM_NUM(beta_factor_burn)
    SET_PARAM_NUM(C_cpl_cb)
    SET_PARAM_NUM(C_cpl_be)
    SET_PARAM_NUM(virial_alpha_core)
    SET_PARAM_NUM(virial_alpha_burn)
    SET_PARAM_NUM(T_env_fixed)
    SET_PARAM_NUM(R_env_fixed)
    SET_PARAM_NUM(T_ceiling)
    SET_PARAM_NUM(T_clip_max)
    SET_PARAM_NUM(Xsi_finish)
    SET_PARAM_NUM(tau_nu_to_tau_dyn_trigger)
    SET_PARAM_NUM(tau_R_to_tau_dyn_trigger)
    SET_PARAM_NUM(gamma1_floor)
    SET_PARAM_NUM(tau_ye_to_tau_dyn_trigger)
    SET_PARAM_NUM(post_fin_step)
    SET_PARAM_NUM(dynamic_switch_tauR_ratio)
    SET_PARAM_NUM(dynamic_switch_chi_hse)
    SET_PARAM_NUM(dynamic_switch_gamma1)
    SET_PARAM_NUM(dynamic_tauR_to_tau_dyn_trigger)
    SET_PARAM_NUM(dynamic_tau_nu_to_tau_dyn_trigger)
    SET_PARAM_NUM(dynamic_tau_ye_to_tau_dyn_trigger)
    SET_PARAM_NUM(dynamic_rho_stop)
    SET_PARAM_NUM(dynamic_T_stop)
    SET_PARAM_NUM(dynamic_v_stop)
    SET_PARAM_NUM(dynamic_max_step)
    SET_PARAM_NUM(qs_rtol)
    SET_PARAM_NUM(qs_atol_structure)
    SET_PARAM_NUM(qs_atol_comp)
    SET_PARAM_NUM(dyn_rtol)
    SET_PARAM_NUM(dyn_atol_logR)
    SET_PARAM_NUM(dyn_atol_v)
    SET_PARAM_NUM(dyn_atol_logT)
    SET_PARAM_NUM(dyn_atol_comp)
    SET_PARAM_NUM(qs_refine_window)
    SET_PARAM_NUM(qs_refine_max_step)
    SET_PARAM_NUM(dyn_refine_window)
    SET_PARAM_NUM(dyn_refine_max_step)
    SET_PARAM_NUM(diag_smooth_window)
    SET_PARAM_NUM(diag_tail_drop_points)
    SET_PARAM_NUM(T_floor)
    SET_PARAM_NUM(rho_floor)
    SET_PARAM_NUM(tau_floor)
    SET_PARAM_NUM(R_floor)
    SET_PARAM_NUM(dR_floor)
    SET_PARAM_NUM(hse_floor)
#undef SET_PARAM_NUM
    return false;
}

bool assign_param_bool(Params& p, const std::string& key, bool value) {
#define SET_PARAM_BOOL(name) if (key == #name) { p.name = value; return true; }
    SET_PARAM_BOOL(enable_timescale_event)
    SET_PARAM_BOOL(enable_quasistatic_event)
    SET_PARAM_BOOL(enable_gamma1_event)
    SET_PARAM_BOOL(enable_ye_timescale_event)
    SET_PARAM_BOOL(enable_fuel_finish_event)
    SET_PARAM_BOOL(enable_ceiling_event)
    SET_PARAM_BOOL(enable_dynamic_tauR_event)
    SET_PARAM_BOOL(enable_dynamic_nu_timescale_event)
    SET_PARAM_BOOL(enable_dynamic_ye_timescale_event)
    SET_PARAM_BOOL(enable_event_refine)
#undef SET_PARAM_BOOL
    return false;
}

bool assign_param_string(Params& p, const std::string& key, const std::string& value) {
    if (key == "solver_mode") {
        p.solver_mode = value;
        return true;
    }
    if (key == "dynamic_velocity_init") {
        p.dynamic_velocity_init = value;
        return true;
    }
    if (key == "eos_table_path") {
        p.eos_table_path = value;
        return true;
    }
    if (key == "eos_core_table_path") {
        p.eos_core_table_path = value;
        return true;
    }
    if (key == "eos_burn_table_path") {
        p.eos_burn_table_path = value;
        return true;
    }
    if (key == "weak_table_path") {
        p.weak_table_path = value;
        return true;
    }
    if (key == "reaclib_path") {
        p.reaclib_path = value;
        return true;
    }
    return false;
}

bool assign_y0_numeric(InitialState& y0, const std::string& key, double value) {
#define SET_Y0(name) if (key == #name) { y0.name = value; return true; }
    SET_Y0(T_core)
    SET_Y0(Xsi_core)
    SET_Y0(Xfe_core)
    SET_Y0(Xco_core)
    SET_Y0(Xni_core)
    SET_Y0(Xco56_core)
    SET_Y0(Xfe55_core)
    SET_Y0(T_burn)
    SET_Y0(Xsi_burn)
    SET_Y0(Xfe_burn)
    SET_Y0(Xco_burn)
    SET_Y0(Xni_burn)
    SET_Y0(Xco56_burn)
    SET_Y0(Xfe55_burn)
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
    if (key == "dt_internal") {
        run.dt_internal = value;
        return true;
    }
    if (key == "live_plot_every") {
        run.live_plot_every = static_cast<int>(value);
        return true;
    }
    return false;
}

void assign_section_value(
    const std::string& section,
    const std::string& key,
    const std::string& raw_value,
    Params& params,
    InitialState& y0,
    RunConfig& run
) {
    bool bool_value = false;
    if (section == "params") {
        if (assign_param_string(params, key, unquote(raw_value))) {
            return;
        }
        if (parse_bool_token(raw_value, bool_value) && assign_param_bool(params, key, bool_value)) {
            return;
        }
        if (assign_param_numeric(params, key, parse_numeric_token(raw_value))) {
            return;
        }
        throw std::runtime_error("Unknown params key: " + key);
    }
    if (section == "y0") {
        if (assign_y0_numeric(y0, key, parse_numeric_token(raw_value))) {
            return;
        }
        throw std::runtime_error("Unknown y0 key: " + key);
    }
    if (section == "run") {
        if (key == "csv_path") {
            run.csv_path = unquote(raw_value);
            return;
        }
        if (key == "live_plot_backend") {
            run.live_plot_backend = unquote(raw_value);
            return;
        }
        if (key == "live_plot_terminal") {
            run.live_plot_terminal = unquote(raw_value);
            return;
        }
        if (key == "live_plot_data_path") {
            run.live_plot_data_path = unquote(raw_value);
            return;
        }
        if (parse_bool_token(raw_value, bool_value) && key == "live_plot") {
            run.live_plot = bool_value;
            return;
        }
        if (key == "module_path") {
            return;
        }
        if (assign_run_numeric(run, key, parse_numeric_token(raw_value))) {
            return;
        }
        return;
    }
    if (section == "plot") {
        return;
    }
}

void load_inlist(const std::string& path, Params& params, InitialState& y0, RunConfig& run) {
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
        if (!text.empty() && text.front() == '&') {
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
        assign_section_value(
            section,
            trim(text.substr(0, eq_pos)),
            trim(text.substr(eq_pos + 1)),
            params,
            y0,
            run
        );
    }
}

void apply_override(const std::string& token, Params& params, InitialState& y0, RunConfig& run) {
    const std::size_t eq_pos = token.find('=');
    const std::size_t dot_pos = token.find('.');
    if (eq_pos == std::string::npos || dot_pos == std::string::npos || dot_pos > eq_pos) {
        throw std::runtime_error("Override must look like section.key=value: " + token);
    }
    assign_section_value(
        trim(token.substr(0, dot_pos)),
        trim(token.substr(dot_pos + 1, eq_pos - dot_pos - 1)),
        trim(token.substr(eq_pos + 1)),
        params,
        y0,
        run
    );
}

std::string sibling_path(const std::string& base_path, const std::string& filename) {
    const std::size_t slash = base_path.find_last_of("/\\");
    if (slash == std::string::npos) {
        return filename;
    }
    return base_path.substr(0, slash + 1) + filename;
}

bool file_exists(const std::string& path) {
    std::ifstream in(path);
    return static_cast<bool>(in);
}

void resolve_cpp_asset_paths(Params& params) {
    if ((params.eos_core_table_path.empty() || !file_exists(params.eos_core_table_path)) &&
        file_exists(sibling_path(params.eos_table_path, "mesa_eos_core_table.csv"))) {
        params.eos_core_table_path = sibling_path(params.eos_table_path, "mesa_eos_core_table.csv");
    }
    if ((params.eos_burn_table_path.empty() || !file_exists(params.eos_burn_table_path)) &&
        file_exists(sibling_path(params.eos_table_path, "mesa_eos_burn_table.csv"))) {
        params.eos_burn_table_path = sibling_path(params.eos_table_path, "mesa_eos_burn_table.csv");
    }
    if (params.weak_table_path.size() > 4 && params.weak_table_path.substr(params.weak_table_path.size() - 4) == ".npz") {
        const std::string alt = params.weak_table_path.substr(0, params.weak_table_path.size() - 4) + "_cpp.txt";
        if (file_exists(alt)) {
            params.weak_table_path = alt;
        }
    }
    if (params.reaclib_path.size() > 4 && params.reaclib_path.substr(params.reaclib_path.size() - 4) == ".npz") {
        const std::string alt = params.reaclib_path.substr(0, params.reaclib_path.size() - 4) + "_cpp.csv";
        if (file_exists(alt)) {
            params.reaclib_path = alt;
        }
    }
}

struct GridBracket {
    std::size_t i0;
    std::size_t i1;
    double frac;
};

GridBracket locate_bracket(const std::vector<double>& axis, double x) {
    if (axis.empty()) {
        throw std::runtime_error("Interpolation axis is empty");
    }
    if (axis.size() == 1) {
        return {0, 0, 0.0};
    }
    const double xc = clip(x, axis.front(), axis.back());
    auto it = std::upper_bound(axis.begin(), axis.end(), xc);
    if (it == axis.begin()) {
        return {0, 1, 0.0};
    }
    if (it == axis.end()) {
        return {axis.size() - 2, axis.size() - 1, 1.0};
    }
    const std::size_t hi = static_cast<std::size_t>(it - axis.begin());
    const std::size_t lo = hi - 1;
    const double denom = std::max(axis[hi] - axis[lo], 1.0e-99);
    return {lo, hi, (xc - axis[lo]) / denom};
}

std::size_t find_exact_index(const std::vector<double>& axis, double value) {
    auto it = std::lower_bound(axis.begin(), axis.end(), value);
    if (it != axis.end() && std::abs(*it - value) < 1.0e-12) {
        return static_cast<std::size_t>(it - axis.begin());
    }
    if (it != axis.begin()) {
        --it;
        if (std::abs(*it - value) < 1.0e-12) {
            return static_cast<std::size_t>(it - axis.begin());
        }
    }
    throw std::runtime_error("Failed to locate exact axis value");
}

struct EosRecord {
    double logRho;
    double logT;
    double Xsi;
    double Ye;
    double lnPgas;
    double lnE;
    double lnS;
    double Cv;
    double gamma1;
    double eta;
};

struct EosQuery {
    double lnPgas;
    double lnE;
    double lnS;
    double Cv;
    double gamma1;
    double eta;
};

class MesaEOSZoneTable {
  public:
    void load(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Failed to open EOS CSV: " + path);
        }
        std::string line;
        std::getline(in, line);
        std::vector<EosRecord> records;
        std::set<double> rho_set;
        std::set<double> temp_set;
        std::set<double> xsi_set;
        std::set<double> ye_set;
        while (std::getline(in, line)) {
            if (trim(line).empty()) {
                continue;
            }
            const auto cols = split_csv(line);
            if (cols.size() != 10) {
                continue;
            }
            EosRecord rec{
                std::stod(cols[0]),
                std::stod(cols[1]),
                std::stod(cols[2]),
                std::stod(cols[3]),
                std::stod(cols[4]),
                std::stod(cols[5]),
                std::stod(cols[6]),
                std::stod(cols[7]),
                std::stod(cols[8]),
                std::stod(cols[9]),
            };
            records.push_back(rec);
            rho_set.insert(rec.logRho);
            temp_set.insert(rec.logT);
            xsi_set.insert(rec.Xsi);
            ye_set.insert(rec.Ye);
        }
        logRho.assign(rho_set.begin(), rho_set.end());
        logT.assign(temp_set.begin(), temp_set.end());
        Xsi.assign(xsi_set.begin(), xsi_set.end());
        Ye.assign(ye_set.begin(), ye_set.end());
        const std::size_t total = logRho.size() * logT.size() * Xsi.size() * Ye.size();
        lnPgas.assign(total, 0.0);
        lnE.assign(total, 0.0);
        lnS.assign(total, 0.0);
        Cv.assign(total, 0.0);
        gamma1.assign(total, 0.0);
        eta.assign(total, 0.0);
        for (const EosRecord& rec : records) {
            const std::size_t ir = find_exact_index(logRho, rec.logRho);
            const std::size_t it = find_exact_index(logT, rec.logT);
            const std::size_t ix = find_exact_index(Xsi, rec.Xsi);
            const std::size_t iy = find_exact_index(Ye, rec.Ye);
            const std::size_t idx = flatten(ir, it, ix, iy);
            lnPgas[idx] = rec.lnPgas;
            lnE[idx] = rec.lnE;
            lnS[idx] = rec.lnS;
            Cv[idx] = rec.Cv;
            gamma1[idx] = rec.gamma1;
            eta[idx] = rec.eta;
        }
    }

    EosQuery query(double logRho_q, double logT_q, double Xsi_q, double Ye_q) const {
        return {
            interp_field(lnPgas, logRho_q, logT_q, Xsi_q, Ye_q),
            interp_field(lnE, logRho_q, logT_q, Xsi_q, Ye_q),
            interp_field(lnS, logRho_q, logT_q, Xsi_q, Ye_q),
            interp_field(Cv, logRho_q, logT_q, Xsi_q, Ye_q),
            interp_field(gamma1, logRho_q, logT_q, Xsi_q, Ye_q),
            interp_field(eta, logRho_q, logT_q, Xsi_q, Ye_q),
        };
    }

  private:
    std::vector<double> logRho;
    std::vector<double> logT;
    std::vector<double> Xsi;
    std::vector<double> Ye;
    std::vector<double> lnPgas;
    std::vector<double> lnE;
    std::vector<double> lnS;
    std::vector<double> Cv;
    std::vector<double> gamma1;
    std::vector<double> eta;

    std::size_t flatten(std::size_t ir, std::size_t it, std::size_t ix, std::size_t iy) const {
        return (((ir * logT.size()) + it) * Xsi.size() + ix) * Ye.size() + iy;
    }

    double interp_field(
        const std::vector<double>& field,
        double logRho_q,
        double logT_q,
        double Xsi_q,
        double Ye_q
    ) const {
        const GridBracket br = locate_bracket(logRho, logRho_q);
        const GridBracket bt = locate_bracket(logT, logT_q);
        const GridBracket bx = locate_bracket(Xsi, Xsi_q);
        const GridBracket by = locate_bracket(Ye, Ye_q);
        double accum = 0.0;
        for (int ar = 0; ar < 2; ++ar) {
            for (int at = 0; at < 2; ++at) {
                for (int ax = 0; ax < 2; ++ax) {
                    for (int ay = 0; ay < 2; ++ay) {
                        const std::size_t ir = ar == 0 ? br.i0 : br.i1;
                        const std::size_t it = at == 0 ? bt.i0 : bt.i1;
                        const std::size_t ix = ax == 0 ? bx.i0 : bx.i1;
                        const std::size_t iy = ay == 0 ? by.i0 : by.i1;
                        const double wr = ar == 0 ? 1.0 - br.frac : br.frac;
                        const double wt = at == 0 ? 1.0 - bt.frac : bt.frac;
                        const double wx = ax == 0 ? 1.0 - bx.frac : bx.frac;
                        const double wy = ay == 0 ? 1.0 - by.frac : by.frac;
                        accum += wr * wt * wx * wy * field[flatten(ir, it, ix, iy)];
                    }
                }
            }
        }
        return accum;
    }
};

class MesaEOSLookup {
  public:
    void load(const Params& p) {
        core.load(p.eos_core_table_path);
        burn.load(p.eos_burn_table_path);
    }

    EosQuery query(const std::string& zone, double logRho, double logT, double Xsi, double Ye) const {
        if (zone == "core") {
            return core.query(logRho, logT, Xsi, Ye);
        }
        return burn.query(logRho, logT, Xsi, Ye);
    }

  private:
    MesaEOSZoneTable core;
    MesaEOSZoneTable burn;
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
    void load(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Failed to open weak table asset: " + path);
        }
        std::string line;
        WeakReactionTable current;
        int line_no = 0;
        while (std::getline(in, line)) {
            ++line_no;
            const std::string text = trim(line);
            if (text.empty() || text.front() == '#') {
                continue;
            }
            if (text == "[reaction]") {
                current = WeakReactionTable{};
                continue;
            }
            if (text == "[/reaction]") {
                reactions[current.forward_name] = current;
                continue;
            }
            const std::size_t eq_pos = text.find('=');
            if (eq_pos == std::string::npos) {
                continue;
            }
            const std::string key = trim(text.substr(0, eq_pos));
            const std::string value = trim(text.substr(eq_pos + 1));
            if (key == "key") {
                current.key = value;
            } else if (key == "forward_name") {
                current.forward_name = value;
            } else if (key == "reverse_name") {
                current.reverse_name = value;
            } else if (key == "t9_grid") {
                current.t9_grid = parse_double_list(value);
            } else if (key == "lYeRho") {
                current.lYeRho = parse_double_list(value);
            } else if (key.size() > 5 && key.substr(key.size() - 5) == "_rows") {
                current.rows = static_cast<std::size_t>(std::stoul(value));
            } else if (key.size() > 5 && key.substr(key.size() - 5) == "_cols") {
                current.cols = static_cast<std::size_t>(std::stoul(value));
            } else {
                try {
                    auto& field = current.fields[key];
                    const std::vector<double> row = parse_double_list(value);
                    field.insert(field.end(), row.begin(), row.end());
                } catch (const std::exception&) {
                    throw std::runtime_error("Failed to parse weak table line " + std::to_string(line_no) + ": " + line);
                }
            }
        }
    }

    WeakQuery query(const std::string& forward_name, double rho, double Ye, double T) const {
        const auto it = reactions.find(forward_name);
        if (it == reactions.end()) {
            throw std::runtime_error("Unknown weak reaction: " + forward_name);
        }
        const WeakReactionTable& rec = it->second;
        const double lYeRho = std::log10(std::max(rho * Ye, 1.0e-99));
        const double T9 = std::max(T / 1.0e9, 1.0e-6);
        const double lbeta_plus = interp2(rec, "lbeta+", lYeRho, T9);
        const double leps_minus = interp2(rec, "leps-", lYeRho, T9);
        const double lnu = interp2(rec, "lnu", lYeRho, T9);
        const double lbeta_minus = interp2(rec, "lbeta-", lYeRho, T9);
        const double leps_plus = interp2(rec, "leps+", lYeRho, T9);
        const double lnubar = interp2(rec, "lnubar", lYeRho, T9);
        return {
            std::pow(10.0, lbeta_plus) + std::pow(10.0, leps_minus),
            std::pow(10.0, lbeta_minus) + std::pow(10.0, leps_plus),
            std::pow(10.0, lnu),
            std::pow(10.0, lnubar),
        };
    }

  private:
    std::map<std::string, WeakReactionTable> reactions;

    double interp2(const WeakReactionTable& rec, const std::string& field_name, double x, double y) const {
        const GridBracket bx = locate_bracket(rec.lYeRho, x);
        const GridBracket by = locate_bracket(rec.t9_grid, y);
        const auto fit = rec.fields.find(field_name);
        if (fit == rec.fields.end()) {
            throw std::runtime_error("Weak field missing: " + field_name);
        }
        const std::vector<double>& field = fit->second;
        auto idx = [&](std::size_t ix, std::size_t iy) {
            return ix * rec.t9_grid.size() + iy;
        };
        const double f00 = field[idx(bx.i0, by.i0)];
        const double f01 = field[idx(bx.i0, by.i1)];
        const double f10 = field[idx(bx.i1, by.i0)];
        const double f11 = field[idx(bx.i1, by.i1)];
        const double fx0 = (1.0 - bx.frac) * f00 + bx.frac * f10;
        const double fx1 = (1.0 - bx.frac) * f01 + bx.frac * f11;
        return (1.0 - by.frac) * fx0 + by.frac * fx1;
    }
};

class ReaclibRateLibrary {
  public:
    void load(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::runtime_error("Failed to open ReacLib asset: " + path);
        }
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            if (trim(line).empty()) {
                continue;
            }
            const auto cols = split_csv(line);
            if (cols.size() != 11) {
                continue;
            }
            const std::string key = reaction_key(split_semicolon(cols[1]), split_semicolon(cols[2]));
            std::array<double, 7> coeffs{};
            for (int i = 0; i < 7; ++i) {
                coeffs[static_cast<std::size_t>(i)] = std::stod(cols[4 + i]);
            }
            entries[key].push_back(coeffs);
        }
    }

    double rate(const std::vector<std::string>& reactants, const std::vector<std::string>& products, double T9) const {
        const auto it = entries.find(reaction_key(reactants, products));
        if (it == entries.end()) {
            return 0.0;
        }
        const double Tc = std::max(T9, 1.0e-6);
        double total = 0.0;
        for (const auto& coeffs : it->second) {
            const double a0 = coeffs[0];
            const double a1 = coeffs[1];
            const double a2 = coeffs[2];
            const double a3 = coeffs[3];
            const double a4 = coeffs[4];
            const double a5 = coeffs[5];
            const double a6 = coeffs[6];
            const double ln_rate =
                a0 +
                a1 / Tc +
                a2 / std::cbrt(Tc) +
                a3 * std::cbrt(Tc) +
                a4 * Tc +
                a5 * std::pow(Tc, 5.0 / 3.0) +
                a6 * std::log(Tc);
            total += std::exp(ln_rate);
        }
        return total;
    }

  private:
    std::map<std::string, std::vector<std::array<double, 7>>> entries;

    static std::string reaction_key(const std::vector<std::string>& reactants, const std::vector<std::string>& products) {
        std::ostringstream out;
        for (const std::string& name : reactants) {
            out << name << ';';
        }
        out << "->";
        for (const std::string& name : products) {
            out << name << ';';
        }
        return out.str();
    }
};

struct Resources {
    MesaEOSLookup eos;
    MesaWeakRateLookup weak;
    ReaclibRateLibrary reaclib;
};

Diagnostics diagnostics(const State& y, const Params& p, const Resources& res);
State rhs_quasi_static(const State& y, const Params& p, const Resources& res);
State rhs_dynamic(const State& y, const Params& p, const Resources& res);

SpeciesPack clip_species(double Xsi, double Xfe, double Xco, double Xni, double Xco56, double Xfe55, const Params& p) {
    const double Xsi_c = clip(Xsi, 0.0, 1.0);
    const double remaining = std::max(1.0 - Xsi_c, 0.0);
    const std::array<double, 5> raw{
        std::max(Xfe, 0.0),
        std::max(Xco, 0.0),
        std::max(Xni, 0.0),
        std::max(Xco56, 0.0),
        std::max(Xfe55, 0.0),
    };
    double raw_sum = 0.0;
    for (double value : raw) {
        raw_sum += value;
    }
    const double scale = raw_sum > remaining ? remaining / std::max(raw_sum, 1.0e-99) : 1.0;
    const double Xfe_c = raw[0] * scale;
    const double Xco_c = raw[1] * scale;
    const double Xni_c = raw[2] * scale;
    const double Xco56_c = raw[3] * scale;
    const double Xfe55_c = raw[4] * scale;
    const double Xother = clip(1.0 - Xsi_c - Xfe_c - Xco_c - Xni_c - Xco56_c - Xfe55_c, 0.0, 1.0);
    const double Ye =
        0.5 * Xsi_c +
        p.Ye_fe * Xfe_c +
        p.Ye_co * Xco_c +
        p.Ye_ni * Xni_c +
        p.Ye_co56 * Xco56_c +
        p.Ye_fe55 * Xfe55_c +
        0.5 * Xother;
    return {
        Xsi_c,
        Xfe_c,
        Xco_c,
        Xni_c,
        Xco56_c,
        Xfe55_c,
        Xother,
        Xfe_c + Xco_c + Xni_c + Xco56_c + Xfe55_c,
        clipped_ye(Ye, p),
    };
}

double mean_molecular_weight(const SpeciesPack& species, double A_other, const Params& p) {
    const double particles =
        species.Xsi / p.A_si +
        species.Xfe / p.A_fe +
        species.Xco / p.A_co +
        species.Xni / p.A_ni +
        species.Xco56 / p.A_co56 +
        species.Xfe55 / p.A_fe55 +
        species.Xother / A_other +
        species.Ye;
    return 1.0 / std::max(particles, 1.0e-20);
}

double invR_from_T(double T, double M_enclosed, double mu, double virial_alpha) {
    return k_B * T / (virial_alpha * G * M_enclosed * mu * m_u);
}

double shell_mid_radius(double R_inner, double R_outer) {
    return std::cbrt(0.5 * (std::pow(R_inner, 3.0) + std::pow(R_outer, 3.0)));
}

double temperature_from_radius(double R_eff, double M_enclosed, double mu, double virial_alpha, const Params& p) {
    return clipped_temperature(virial_alpha * G * M_enclosed * mu * m_u / (k_B * R_eff), p);
}

double tau_burn(double T, double tau_ref, double burn_n, const Params& p) {
    return std::max(tau_ref * std::pow(clipped_temperature(T, p) / p.T_ref, -burn_n), p.tau_floor);
}

double epsilon_pair(double T, double rho, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    return p.eps_pair_ref * zone_factor * rho_factor * std::pow(Tc / p.T_ref, p.n_pair);
}

double epsilon_photo(double T, double rho, double eta_e, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    return p.eps_photo_ref * zone_factor * std::sqrt(rho_factor) *
           std::pow(Tc / p.T_ref, p.n_photo) *
           std::exp(-p.photo_eta_suppress * std::max(eta_e, 0.0));
}

double epsilon_plasma(double T, double rho, double eta_e, double zone_factor, const Params& p) {
    const double Tc = clipped_temperature(T, p);
    const double rho_factor = std::max(rho / p.rho_thermal_ref, 1.0e-20);
    return p.eps_plasma_ref * zone_factor * rho_factor *
           std::pow(Tc / p.T_ref, p.n_plasma) *
           (1.0 - std::exp(-p.plasma_eta_turnon * std::max(eta_e, 0.0)));
}

double mean_energy_pair_MeV(double T, const Params& p) {
    return clip(p.E_pair_base_MeV + p.E_pair_temp_MeV * (clipped_temperature(T, p) / p.T_ref), 0.5, p.E_thermal_max_MeV);
}

double mean_energy_photo_MeV(double T, const Params& p) {
    return clip(p.E_photo_base_MeV + p.E_photo_temp_MeV * (clipped_temperature(T, p) / p.T_ref), 0.2, p.E_thermal_max_MeV);
}

double mean_energy_plasma_MeV(double T, const Params& p) {
    return clip(p.E_plasma_base_MeV + p.E_plasma_temp_MeV * (clipped_temperature(T, p) / p.T_ref), 0.1, p.E_thermal_max_MeV);
}

double number_emissivity_from_energy(double epsilon_E, double E_MeV) {
    return epsilon_E / std::max(E_MeV * MEV_TO_ERG, 1.0e-99);
}

double weak_number_emissivity(double rate_nucleus, double X_group, double A_group) {
    return rate_nucleus * clip(X_group, 0.0, 1.0) / A_group / m_u;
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

double epsilon_nuc(double T, double Xsi, double tau_ref, double burn_n, double zone_burn_factor, const Params& p) {
    return p.q_eff * zone_burn_factor * clip(Xsi, 0.0, 1.0) / tau_burn(T, tau_ref, burn_n, p);
}

bool is_dynamic_state(const State& y) {
    return y.size() == 18;
}

UnpackedState unpack_state(const State& y, const Params& p) {
    if (is_dynamic_state(y)) {
        const double logR_core = clip(y[0], std::log(p.R_floor), std::log(std::max(p.R_env_fixed, p.R_floor)));
        const double logdR_burn = clip(y[2], std::log(p.dR_floor), std::log(std::max(p.R_env_fixed, p.dR_floor)));
        const double R_core = std::max(std::exp(logR_core), p.R_floor);
        const double dR_burn = std::max(std::exp(logdR_burn), p.dR_floor);
        return {
            true,
            R_core,
            R_core + dR_burn,
            std::max(p.R_env_fixed, R_core + dR_burn + p.dR_floor),
            dR_burn,
            y[1],
            y[3],
            clipped_temperature(std::exp(clip(y[4], std::log(p.T_floor), std::log(p.T_clip_max))), p),
            clipped_temperature(std::exp(clip(y[5], std::log(p.T_floor), std::log(p.T_clip_max))), p),
            clip_species(y[6], y[7], y[8], y[9], y[10], y[11], p),
            clip_species(y[12], y[13], y[14], y[15], y[16], y[17], p),
        };
    }
    const double R_core = std::max(std::exp(y[0]), p.R_floor);
    const double dR_burn = std::max(std::exp(y[1]), p.dR_floor);
    return {
        false,
        R_core,
        R_core + dR_burn,
        std::max(p.R_env_fixed, R_core + dR_burn + p.dR_floor),
        dR_burn,
        0.0,
        0.0,
        0.0,
        0.0,
        clip_species(y[2], y[3], y[4], y[5], y[6], y[7], p),
        clip_species(y[8], y[9], y[10], y[11], y[12], y[13], p),
    };
}

ZoneLuminosities zone_neutrino_luminosities(
    double T,
    double rho,
    double Ye,
    double eta_e,
    const SpeciesPack& species,
    double M_zone,
    double zone_th_factor,
    double zone_ec_factor,
    double zone_beta_factor,
    const Params& p,
    const Resources& res
) {
    const double eps_pair_E = epsilon_pair(T, rho, zone_th_factor, p);
    const double eps_photo_E = epsilon_photo(T, rho, eta_e, zone_th_factor, p);
    const double eps_plasma_E = epsilon_plasma(T, rho, eta_e, zone_th_factor, p);
    const double E_pair = mean_energy_pair_MeV(T, p);
    const double E_photo = mean_energy_photo_MeV(T, p);
    const double E_plasma = mean_energy_plasma_MeV(T, p);
    const double eps_pair_N = number_emissivity_from_energy(eps_pair_E, E_pair);
    const double eps_photo_N = number_emissivity_from_energy(eps_photo_E, E_photo);
    const double eps_plasma_N = number_emissivity_from_energy(eps_plasma_E, E_plasma);

    const WeakQuery weak_ni56 = res.weak.query("ni56 co56   by positron emission and electron capture; LMP", rho, Ye, T);
    const WeakQuery weak_co55 = res.weak.query("co55 fe55   by positron emission and electron capture; LMP", rho, Ye, T);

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

    const double L_pair_E = M_zone * eps_pair_E;
    const double L_photo_E = M_zone * eps_photo_E;
    const double L_plasma_E = M_zone * eps_plasma_E;
    const double L_ec_E = M_zone * eps_ec_E;
    const double L_beta_E = M_zone * eps_beta_E;
    const double L_pair_N = M_zone * eps_pair_N;
    const double L_photo_N = M_zone * eps_photo_N;
    const double L_plasma_N = M_zone * eps_plasma_N;
    const double L_ec_N = M_zone * eps_ec_N;
    const double L_beta_N = M_zone * eps_beta_N;
    const double L_th_total_E = L_pair_E + L_photo_E + L_plasma_E;
    const double L_th_total_N = L_pair_N + L_photo_N + L_plasma_N;
    const double L_thermal_nue_E = p.thermal_nue_frac * L_th_total_E;
    const double L_thermal_anue_E = p.thermal_anue_frac * L_th_total_E;
    const double L_thermal_nue_N = p.thermal_nue_frac * L_th_total_N;
    const double L_thermal_anue_N = p.thermal_anue_frac * L_th_total_N;
    const double L_weak_nue_E = L_ec_E;
    const double L_weak_anue_E = L_beta_E;
    const double L_weak_nue_N = L_ec_N;
    const double L_weak_anue_N = L_beta_N;
    return {
        0.5 * (r_ec_ni + r_ec_co55),
        0.5 * (r_beta_co56 + r_beta_fe55),
        r_ec_co55,
        r_ec_ni,
        r_beta_fe55,
        r_beta_co56,
        L_pair_E,
        L_photo_E,
        L_plasma_E,
        L_ec_E,
        L_beta_E,
        L_pair_N,
        L_photo_N,
        L_plasma_N,
        L_ec_N,
        L_beta_N,
        L_th_total_E,
        L_th_total_N,
        L_ec_E + L_beta_E,
        L_ec_N + L_beta_N,
        L_thermal_nue_E,
        L_thermal_anue_E,
        L_thermal_nue_N,
        L_thermal_anue_N,
        L_weak_nue_E,
        L_weak_anue_E,
        L_weak_nue_N,
        L_weak_anue_N,
        L_thermal_nue_E + L_weak_nue_E,
        L_thermal_anue_E + L_weak_anue_E,
        L_thermal_nue_N + L_weak_nue_N,
        L_thermal_anue_N + L_weak_anue_N,
        L_th_total_E + L_ec_E + L_beta_E,
        L_th_total_N + L_ec_N + L_beta_N,
    };
}

Diagnostics diagnostics(const State& y, const Params& p, const Resources& res) {
    const UnpackedState s = unpack_state(y, p);
    const double R_mid_burn = shell_mid_radius(s.R_core, s.R_burn);
    const double M_enc_core = p.M_core;
    const double M_enc_burn_mid = p.M_core + 0.5 * p.M_burn;
    const double M_enc_burn_outer = p.M_core + p.M_burn;
    const double mu_core = mean_molecular_weight(s.core, p.A_other_core, p);
    const double mu_burn = mean_molecular_weight(s.burn, p.A_other_burn, p);
    const double T_core = s.dynamic_state ? s.T_core_state : temperature_from_radius(s.R_core, M_enc_core, mu_core, p.virial_alpha_core, p);
    const double T_burn = s.dynamic_state ? s.T_burn_state : temperature_from_radius(R_mid_burn, M_enc_burn_mid, mu_burn, p.virial_alpha_burn, p);
    const RouteRates route_core = approx21_route_rates(T_core, p, res);
    const RouteRates route_burn = approx21_route_rates(T_burn, p, res);
    const double rho_core = std::max(p.rho_floor, 3.0 * p.M_core / (4.0 * M_PI * std::pow(s.R_core, 3.0)));
    const double rho_burn = std::max(p.rho_floor, 3.0 * p.M_burn / (4.0 * M_PI * (std::pow(s.R_burn, 3.0) - std::pow(s.R_core, 3.0))));
    const double rho_env = std::max(p.rho_floor, 3.0 * p.M_env / (4.0 * M_PI * (std::pow(s.R_env, 3.0) - std::pow(s.R_burn, 3.0))));

    const EosQuery eos_core = res.eos.query("core", std::log10(rho_core), std::log10(T_core), s.core.Xsi, s.core.Ye);
    const EosQuery eos_burn = res.eos.query("burn", std::log10(rho_burn), std::log10(T_burn), s.burn.Xsi, s.burn.Ye);
    const double Pgas_core = std::exp(eos_core.lnPgas);
    const double Pgas_burn = std::exp(eos_burn.lnPgas);

    const double eps_nuc_core = epsilon_nuc(T_core, s.core.Xsi, p.tau_core_ref, p.burn_n_core, 1.0, p);
    const double eps_nuc_burn = epsilon_nuc(T_burn, s.burn.Xsi, p.tau_burn_ref, p.burn_n_burn, p.burn_zone_factor, p);

    const ZoneLuminosities nu_core = zone_neutrino_luminosities(T_core, rho_core, s.core.Ye, eos_core.eta, s.core, p.M_core, 1.0, 1.0, 1.0, p, res);
    const ZoneLuminosities nu_burn = zone_neutrino_luminosities(T_burn, rho_burn, s.burn.Ye, eos_burn.eta, s.burn, p.M_burn, p.nu_factor_burn, p.ec_factor_burn, p.beta_factor_burn, p, res);

    const double L_nuc_core = p.M_core * eps_nuc_core;
    const double L_nuc_burn = p.M_burn * eps_nuc_burn;
    const double L_cpl_cb = p.C_cpl_cb * (T_core - T_burn);
    const double L_cpl_be = p.C_cpl_be * std::max(T_burn - p.T_env_fixed, 0.0);
    const double L_loss_core = nu_core.L_total_E + L_cpl_cb - L_nuc_core;
    const double L_loss_burn = nu_burn.L_total_E + L_cpl_be - L_cpl_cb - L_nuc_burn;

    double dR_core_dt = 0.0;
    double dR_burn_outer_dt = 0.0;
    if (s.dynamic_state) {
        dR_core_dt = s.v_core;
        dR_burn_outer_dt = s.v_burn;
    } else {
        const double dInvR_core = 10.0 * L_loss_core / (3.0 * G * M_enc_core * M_enc_core);
        const double dInvR_burn = 10.0 * (L_loss_core + L_loss_burn) / (3.0 * G * M_enc_burn_outer * M_enc_burn_outer);
        dR_core_dt = -s.R_core * s.R_core * dInvR_core;
        dR_burn_outer_dt = -s.R_burn * s.R_burn * dInvR_burn;
    }
    const double ddR_burn_dt = dR_burn_outer_dt - dR_core_dt;
    const double tau_dyn_core = 1.0 / std::sqrt(G * rho_core);
    const double tau_dyn_burn = 1.0 / std::sqrt(G * rho_burn);
    const double W_core = (3.0 / 5.0) * G * p.M_core * p.M_core / s.R_core;
    const double W_burn = (3.0 / 5.0) * G * M_enc_burn_outer * M_enc_burn_outer / s.R_burn;
    const double tau_nu_core = W_core / std::max(nu_core.L_total_E, 1.0e-99);
    const double tau_nu_burn = W_burn / std::max(nu_burn.L_total_E, 1.0e-99);

    const double burn_rate_core = route_core.si_scale * s.core.Xsi / tau_burn(T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * route_burn.si_scale * s.burn.Xsi / tau_burn(T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = route_core.fe_scale / tau_burn(T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = route_core.co_scale / tau_burn(T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = route_burn.fe_scale / tau_burn(T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = route_burn.co_scale / tau_burn(T_burn, p.tau_burn_ref, p.burn_n_burn, p);

    const double dXfe_core_dt = burn_rate_core - lam_fe_core * s.core.Xfe;
    const double dXco_core_dt = lam_fe_core * s.core.Xfe - lam_co_core * s.core.Xco - nu_core.r_ec_co55 * s.core.Xco + nu_core.r_beta_fe55 * s.core.Xfe55;
    const double dXni_core_dt = lam_co_core * s.core.Xco - nu_core.r_ec_ni56 * s.core.Xni + nu_core.r_beta_co56 * s.core.Xco56;
    const double dXco56_core_dt = nu_core.r_ec_ni56 * s.core.Xni - nu_core.r_beta_co56 * s.core.Xco56;
    const double dXfe55_core_dt = nu_core.r_ec_co55 * s.core.Xco - nu_core.r_beta_fe55 * s.core.Xfe55;

    const double dXfe_burn_dt = burn_rate_burn - lam_fe_burn * s.burn.Xfe;
    const double dXco_burn_dt = lam_fe_burn * s.burn.Xfe - lam_co_burn * s.burn.Xco - nu_burn.r_ec_co55 * s.burn.Xco + nu_burn.r_beta_fe55 * s.burn.Xfe55;
    const double dXni_burn_dt = lam_co_burn * s.burn.Xco - nu_burn.r_ec_ni56 * s.burn.Xni + nu_burn.r_beta_co56 * s.burn.Xco56;
    const double dXco56_burn_dt = nu_burn.r_ec_ni56 * s.burn.Xni - nu_burn.r_beta_co56 * s.burn.Xco56;
    const double dXfe55_burn_dt = nu_burn.r_ec_co55 * s.burn.Xco - nu_burn.r_beta_fe55 * s.burn.Xfe55;

    const double dYe_core_dt =
        (p.Ye_fe - 0.5) * dXfe_core_dt +
        (p.Ye_co - 0.5) * dXco_core_dt +
        (p.Ye_ni - 0.5) * dXni_core_dt +
        (p.Ye_co56 - 0.5) * dXco56_core_dt +
        (p.Ye_fe55 - 0.5) * dXfe55_core_dt;
    const double dYe_burn_dt =
        (p.Ye_fe - 0.5) * dXfe_burn_dt +
        (p.Ye_co - 0.5) * dXco_burn_dt +
        (p.Ye_ni - 0.5) * dXni_burn_dt +
        (p.Ye_co56 - 0.5) * dXco56_burn_dt +
        (p.Ye_fe55 - 0.5) * dXfe55_burn_dt;

    const double tau_R_core = std::max(s.R_core / std::max(std::abs(dR_core_dt), 1.0e-99), 1.0e-99);
    const double tau_R_burn = std::max(s.R_burn / std::max(std::abs(dR_burn_outer_dt), 1.0e-99), 1.0e-99);
    const double tau_ye_core = std::max(s.core.Ye / std::max(std::abs(dYe_core_dt), 1.0e-99), 1.0e-99);
    const double tau_ye_burn = std::max(s.burn.Ye / std::max(std::abs(dYe_burn_dt), 1.0e-99), 1.0e-99);

    const double dR_core_hse = std::max(R_mid_burn - s.R_core, p.dR_floor);
    const double dPdr_core = (Pgas_burn - Pgas_core) / dR_core_hse;
    const double a_press_core = -dPdr_core / std::max(rho_core, p.rho_floor);
    const double a_grav_core = G * M_enc_core / std::max(s.R_core * s.R_core, p.R_floor * p.R_floor);
    const double a_res_core = a_press_core - a_grav_core;
    const double chi_HSE_core = std::abs(a_res_core) / std::max(std::abs(a_grav_core), p.hse_floor);

    const double mu_env = mean_molecular_weight(s.burn, p.A_other_burn, p);
    const double Pgas_env = std::max(rho_env * k_B * p.T_env_fixed / std::max(mu_env * m_u, 1.0e-99), p.hse_floor);
    const double dR_burn_hse = std::max(s.R_env - R_mid_burn, p.dR_floor);
    const double dPdr_burn = (Pgas_env - Pgas_burn) / dR_burn_hse;
    const double a_press_burn = -dPdr_burn / std::max(rho_burn, p.rho_floor);
    const double a_grav_burn = G * M_enc_burn_outer / std::max(s.R_burn * s.R_burn, p.R_floor * p.R_floor);
    const double a_res_burn = a_press_burn - a_grav_burn;
    const double chi_HSE_burn = std::abs(a_res_burn) / std::max(std::abs(a_grav_burn), p.hse_floor);

    return {
        s, mu_core, mu_burn, T_core, T_burn, rho_core, rho_burn, rho_env,
        Pgas_core, Pgas_burn, eos_core.Cv, eos_burn.Cv, eos_core.gamma1, eos_burn.gamma1, eos_core.eta, eos_burn.eta,
        route_core, route_burn, nu_core, nu_burn,
        L_nuc_core, L_nuc_burn, L_cpl_cb, L_cpl_be, L_loss_core, L_loss_burn,
        dR_core_dt, ddR_burn_dt, tau_dyn_core, tau_dyn_burn, tau_nu_core, tau_nu_burn,
        dYe_core_dt, dYe_burn_dt, tau_R_core, tau_R_burn, tau_ye_core, tau_ye_burn,
        chi_HSE_core, chi_HSE_burn, a_res_core, a_res_burn,
        tau_R_core / std::max(tau_dyn_core, 1.0e-99),
        tau_R_burn / std::max(tau_dyn_burn, 1.0e-99),
        tau_ye_core / std::max(tau_dyn_core, 1.0e-99),
        tau_ye_burn / std::max(tau_dyn_burn, 1.0e-99),
        tau_nu_core / std::max(tau_dyn_core, 1.0e-99),
        tau_nu_burn / std::max(tau_dyn_burn, 1.0e-99),
    };
}

State rhs_quasi_static(const State& y, const Params& p, const Resources& res) {
    const Diagnostics d = diagnostics(y, p, res);
    const double burn_rate_core = d.route_core.si_scale * d.s.core.Xsi / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.route_burn.si_scale * d.s.burn.Xsi / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = d.route_core.fe_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = d.route_core.co_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = d.route_burn.fe_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = d.route_burn.co_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    return {
        d.dR_core_dt / std::max(d.s.R_core, p.R_floor),
        d.ddR_burn_dt / std::max(d.s.dR_burn, p.dR_floor),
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
    const double shell_volume = 4.0 * M_PI / 3.0 * std::max(std::pow(d.s.R_burn, 3.0) - std::pow(d.s.R_core, 3.0), std::pow(p.dR_floor, 3.0));
    const double shell_dVdt = 4.0 * M_PI * (d.s.R_burn * d.s.R_burn * d.s.v_burn - d.s.R_core * d.s.R_core * d.s.v_core);
    const double div_core = 3.0 * d.s.v_core / std::max(d.s.R_core, p.R_floor);
    const double div_burn = shell_dVdt / std::max(shell_volume, 1.0e-99);
    const double heat_core = (d.L_nuc_core - d.nu_core.L_total_E - d.L_cpl_cb) / std::max(p.M_core * d.cv_core, 1.0e-99);
    const double heat_burn = (d.L_nuc_burn - d.nu_burn.L_total_E + d.L_cpl_cb - d.L_cpl_be) / std::max(p.M_burn * d.cv_burn, 1.0e-99);
    double dT_core_dt = -(d.Pgas_core / std::max(d.rho_core, p.rho_floor)) * div_core / std::max(d.cv_core, 1.0e-99) + heat_core;
    double dT_burn_dt = -(d.Pgas_burn / std::max(d.rho_burn, p.rho_floor)) * div_burn / std::max(d.cv_burn, 1.0e-99) + heat_burn;
    if (d.T_core <= p.T_floor && dT_core_dt < 0.0) {
        dT_core_dt = 0.0;
    }
    if (d.T_burn <= p.T_floor && dT_burn_dt < 0.0) {
        dT_burn_dt = 0.0;
    }
    if (d.T_core >= p.T_clip_max && dT_core_dt > 0.0) {
        dT_core_dt = 0.0;
    }
    if (d.T_burn >= p.T_clip_max && dT_burn_dt > 0.0) {
        dT_burn_dt = 0.0;
    }
    const double burn_rate_core = d.route_core.si_scale * d.s.core.Xsi / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double burn_rate_burn = p.shell_mix_factor * d.route_burn.si_scale * d.s.burn.Xsi / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_fe_core = d.route_core.fe_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_co_core = d.route_core.co_scale / tau_burn(d.T_core, p.tau_core_ref, p.burn_n_core, p);
    const double lam_fe_burn = d.route_burn.fe_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    const double lam_co_burn = d.route_burn.co_scale / tau_burn(d.T_burn, p.tau_burn_ref, p.burn_n_burn, p);
    return {
        d.s.v_core / std::max(d.s.R_core, p.R_floor),
        d.a_res_core,
        (d.s.v_burn - d.s.v_core) / std::max(d.s.dR_burn, p.dR_floor),
        d.a_res_burn,
        dT_core_dt / std::max(d.T_core, p.T_floor),
        dT_burn_dt / std::max(d.T_burn, p.T_floor),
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

struct EventSpec {
    std::string name;
    double value;
    int direction;
};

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
    if (p.enable_dynamic_tauR_event) {
        events.push_back({"dynamic tauR trigger", d.tau_R_over_tau_dyn_core - p.dynamic_tauR_to_tau_dyn_trigger, -1});
    }
    if (p.enable_dynamic_nu_timescale_event) {
        events.push_back({"dynamic tau_nu trigger", d.tau_nu_over_tau_dyn_core - p.dynamic_tau_nu_to_tau_dyn_trigger, -1});
    }
    if (p.enable_dynamic_ye_timescale_event) {
        events.push_back({"dynamic tau_ye trigger", d.tau_ye_over_tau_dyn_core - p.dynamic_tau_ye_to_tau_dyn_trigger, -1});
    }
    events.push_back({"dynamic rho stop", d.rho_core - p.dynamic_rho_stop, 1});
    events.push_back({"dynamic temperature stop", d.T_core - p.dynamic_T_stop, 1});
    events.push_back({"dynamic shell-order stop", d.s.dR_burn - p.dR_floor, -1});
    events.push_back({"dynamic velocity stop", p.dynamic_v_stop - std::max(std::abs(d.s.v_core), std::abs(d.s.v_burn)), -1});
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
    const Resources& res,
    const SeriesObserver& observer = {}
);

BranchResult integrate_branch(
    const State& y_init,
    double t0,
    double t1,
    double dt_internal,
    bool dynamic_mode,
    const Params& p,
    const Resources& res,
    bool allow_refine = true,
    const SeriesObserver& observer = {}
) {
    std::vector<TimeSample> series;
    State y = y_init;
    double t = t0;
    Diagnostics d = diagnostics(y, p, res);
    series.push_back({t, y, d});
    if (observer) {
        observer(series, true);
    }
    auto events_prev = dynamic_mode ? evaluate_dynamic_events(d, p) : evaluate_qs_events(d, p);
    for (const EventSpec& event : events_prev) {
        if (event.direction < 0 ? event.value <= 0.0 : event.value >= 0.0) {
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
                const Diagnostics d_mid = diagnostics(mid_state, p, res);
                const auto mid_events = dynamic_mode ? evaluate_dynamic_events(d_mid, p) : evaluate_qs_events(d_mid, p);
                const bool is_crossed = crossed_event(events_prev[i], mid_events[i]) ||
                    (events_prev[i].direction < 0 ? mid_events[i].value <= 0.0 : mid_events[i].value >= 0.0);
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
                if (observer) {
                    observer(provisional.series, true);
                }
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
                BranchResult refined = refine_branch(
                    provisional.series,
                    restart_index,
                    t1,
                    std::min(dt_internal, refine_step),
                    dynamic_mode,
                    p,
                    res
                );
                if (observer) {
                    observer(refined.series, true);
                }
                return refined;
            }
            if (observer) {
                observer(provisional.series, true);
            }
            return provisional;
        }

        t = t_next;
        y = y_next;
        d = d_next;
        series.push_back({t, y, d});
        if (observer) {
            observer(series, false);
        }
        events_prev = events_next;
    }

    if (observer) {
        observer(series, true);
    }
    return {series, series.back().t, dynamic_mode ? "dynamic end time" : "provisional end time", false, series.back().y};
}

BranchResult refine_branch(
    const std::vector<TimeSample>& coarse,
    std::size_t restart_index,
    double t_end,
    double dt_refine,
    bool dynamic_mode,
    const Params& p,
    const Resources& res,
    const SeriesObserver& observer
) {
    (void)observer;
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

State build_initial_state(const Params& p, const InitialState& init) {
    const SpeciesPack core = clip_species(init.Xsi_core, init.Xfe_core, init.Xco_core, init.Xni_core, init.Xco56_core, init.Xfe55_core, p);
    const SpeciesPack burn = clip_species(init.Xsi_burn, init.Xfe_burn, init.Xco_burn, init.Xni_burn, init.Xco56_burn, init.Xfe55_burn, p);
    const double mu_core = mean_molecular_weight(core, p.A_other_core, p);
    const double mu_burn = mean_molecular_weight(burn, p.A_other_burn, p);
    const double R_core = 1.0 / invR_from_T(init.T_core, p.M_core, mu_core, p.virial_alpha_core);
    const double R_burn = 1.0 / invR_from_T(init.T_burn, p.M_core + 0.5 * p.M_burn, mu_burn, p.virial_alpha_burn);
    if (!(R_core < R_burn && R_burn < p.R_env_fixed)) {
        throw std::runtime_error("Initial radii are not properly ordered.");
    }
    return {
        std::log(R_core),
        std::log(R_burn - R_core),
        core.Xsi, core.Xfe, core.Xco, core.Xni, core.Xco56, core.Xfe55,
        burn.Xsi, burn.Xfe, burn.Xco, burn.Xni, burn.Xco56, burn.Xfe55,
    };
}

State build_dynamic_initial_state_from_qs(const State& y_qs, const Params& p, const Resources& res) {
    const Diagnostics d = diagnostics(y_qs, p, res);
    const double v_core = p.dynamic_velocity_init == "zero" ? 0.0 : d.dR_core_dt;
    const double v_burn = p.dynamic_velocity_init == "zero" ? 0.0 : d.dR_core_dt + d.ddR_burn_dt;
    return {
        std::log(d.s.R_core), v_core, std::log(d.s.dR_burn), v_burn, std::log(d.T_core), std::log(d.T_burn),
        d.s.core.Xsi, d.s.core.Xfe, d.s.core.Xco, d.s.core.Xni, d.s.core.Xco56, d.s.core.Xfe55,
        d.s.burn.Xsi, d.s.burn.Xfe, d.s.burn.Xco, d.s.burn.Xni, d.s.burn.Xco56, d.s.burn.Xfe55,
    };
}

State build_dynamic_initial_state_from_init(const Params& p, const InitialState& init, const Resources& res) {
    return build_dynamic_initial_state_from_qs(build_initial_state(p, init), p, res);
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

SolveResult solve_model(const Params& p, const InitialState& init, const Resources& res, const RunConfig& run, LivePlotter* live_plotter = nullptr) {
    const double t0 = run.t_start_days * seconds_per_day;
    const double t1 = run.t_end_days * seconds_per_day;
    if (p.solver_mode == "quasi_static") {
        const SeriesObserver observer = [live_plotter](const std::vector<TimeSample>& branch, bool force) {
            if (live_plotter) {
                live_plotter->publish(branch, force);
            }
        };
        const BranchResult qs = integrate_branch(build_initial_state(p, init), t0, t1, run.dt_internal, false, p, res, true, observer);
        return {qs.series, qs.t_fin, qs.t_fin_mode, qs.ceiling_reached, false, 0.0, ""};
    }
    if (p.solver_mode == "dynamic_from_start") {
        const SeriesObserver observer = [live_plotter](const std::vector<TimeSample>& branch, bool force) {
            if (live_plotter) {
                live_plotter->publish(branch, force);
            }
        };
        const BranchResult dyn = integrate_branch(build_dynamic_initial_state_from_init(p, init, res), t0, t1, run.dt_internal, true, p, res, true, observer);
        return {dyn.series, dyn.t_fin, dyn.t_fin_mode, dyn.ceiling_reached, false, 0.0, ""};
    }
    if (p.solver_mode == "dynamic_switch") {
        const SeriesObserver qs_observer = [live_plotter](const std::vector<TimeSample>& branch, bool force) {
            if (live_plotter) {
                live_plotter->publish(branch, force);
            }
        };
        const BranchResult qs = integrate_branch(build_initial_state(p, init), t0, t1, run.dt_internal, false, p, res, true, qs_observer);
        const SeriesObserver dyn_observer = [live_plotter, &qs](const std::vector<TimeSample>& branch, bool force) {
            if (live_plotter) {
                live_plotter->publish(merge_series(qs.series, branch), force);
            }
        };
        const BranchResult dyn = integrate_branch(
            build_dynamic_initial_state_from_qs(qs.y_fin, p, res),
            qs.t_fin,
            t1,
            run.dt_internal,
            true,
            p,
            res,
            true,
            dyn_observer
        );
        std::vector<TimeSample> series = merge_series(qs.series, dyn.series);
        return {series, dyn.t_fin, dyn.t_fin_mode, false, true, qs.t_fin, qs.t_fin_mode};
    }
    throw std::runtime_error("Unknown solver mode: " + p.solver_mode);
}

void decimate_series(const std::vector<TimeSample>& full, int output_points, std::vector<const TimeSample*>& out) {
    out.clear();
    if (full.empty()) {
        return;
    }
    if (output_points <= 0 || static_cast<std::size_t>(output_points) >= full.size()) {
        for (const TimeSample& sample : full) {
            out.push_back(&sample);
        }
        return;
    }
    out.reserve(static_cast<std::size_t>(output_points));
    for (int i = 0; i < output_points; ++i) {
        const double frac = output_points == 1 ? 0.0 : static_cast<double>(i) / static_cast<double>(output_points - 1);
        const std::size_t idx = static_cast<std::size_t>(std::llround(frac * static_cast<double>(full.size() - 1)));
        if (out.empty() || out.back() != &full[idx]) {
            out.push_back(&full[idx]);
        }
    }
    if (out.back() != &full.back()) {
        out.push_back(&full.back());
    }
}

void write_csv(const std::string& path, const SolveResult& result, int output_points) {
    const std::filesystem::path out_path(path);
    if (!out_path.parent_path().empty()) {
        std::filesystem::create_directories(out_path.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output: " + path);
    }
    std::vector<const TimeSample*> samples;
    decimate_series(result.series, output_points, samples);
    out << "t_s,t_day,T_core,T_burn,rho_core,rho_burn,Ye_core,Ye_burn,"
           "Xsi_core,Xfe_core,Xco_core,Xni_core,Xco56_core,Xfe55_core,"
           "Xsi_burn,Xfe_burn,Xco_burn,Xni_burn,Xco56_burn,Xfe55_burn,"
           "gamma1_core,eta_e_core,chi_HSE_core,tau_dyn_core,tau_nu_core,tau_R_core,tau_ye_core,"
           "tau_nu_over_tau_dyn_core,tau_R_over_tau_dyn_core,tau_ye_over_tau_dyn_core,"
           "L_total_E,L_total_N,L_nue_E,L_anue_E,L_nue_N,L_anue_N,"
           "L_weak_nue_N,L_weak_anue_N,L_thermal_nue_N,L_thermal_anue_N,t_fin_s,tau_to_fin_s\n";
    out << std::setprecision(16);
    for (const TimeSample* sample : samples) {
        const Diagnostics& d = sample->d;
        const double L_total_E = d.nu_core.L_total_E + d.nu_burn.L_total_E;
        const double L_total_N = d.nu_core.L_total_N + d.nu_burn.L_total_N;
        const double L_nue_E = d.nu_core.L_nue_E + d.nu_burn.L_nue_E;
        const double L_anue_E = d.nu_core.L_anue_E + d.nu_burn.L_anue_E;
        const double L_nue_N = d.nu_core.L_nue_N + d.nu_burn.L_nue_N;
        const double L_anue_N = d.nu_core.L_anue_N + d.nu_burn.L_anue_N;
        const double L_weak_nue_N = d.nu_core.L_weak_nue_N + d.nu_burn.L_weak_nue_N;
        const double L_weak_anue_N = d.nu_core.L_weak_anue_N + d.nu_burn.L_weak_anue_N;
        const double L_thermal_nue_N = d.nu_core.L_thermal_nue_N + d.nu_burn.L_thermal_nue_N;
        const double L_thermal_anue_N = d.nu_core.L_thermal_anue_N + d.nu_burn.L_thermal_anue_N;
        out << sample->t << ','
            << sample->t / seconds_per_day << ','
            << d.T_core << ','
            << d.T_burn << ','
            << d.rho_core << ','
            << d.rho_burn << ','
            << d.s.core.Ye << ','
            << d.s.burn.Ye << ','
            << d.s.core.Xsi << ',' << d.s.core.Xfe << ',' << d.s.core.Xco << ',' << d.s.core.Xni << ',' << d.s.core.Xco56 << ',' << d.s.core.Xfe55 << ','
            << d.s.burn.Xsi << ',' << d.s.burn.Xfe << ',' << d.s.burn.Xco << ',' << d.s.burn.Xni << ',' << d.s.burn.Xco56 << ',' << d.s.burn.Xfe55 << ','
            << d.gamma1_core << ','
            << d.eta_e_core << ','
            << d.chi_HSE_core << ','
            << d.tau_dyn_core << ','
            << d.tau_nu_core << ','
            << d.tau_R_core << ','
            << d.tau_ye_core << ','
            << d.tau_nu_over_tau_dyn_core << ','
            << d.tau_R_over_tau_dyn_core << ','
            << d.tau_ye_over_tau_dyn_core << ','
            << L_total_E << ','
            << L_total_N << ','
            << L_nue_E << ','
            << L_anue_E << ','
            << L_nue_N << ','
            << L_anue_N << ','
            << L_weak_nue_N << ','
            << L_weak_anue_N << ','
            << L_thermal_nue_N << ','
            << L_thermal_anue_N << ','
            << result.t_fin << ','
            << std::max(result.t_fin - sample->t, 0.0) << '\n';
    }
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

}  // namespace

int main(int argc, char** argv) {
    try {
        Params params;
        InitialState y0;
        RunConfig run;
        std::string config_path;
        std::vector<std::string> override_tokens;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--config") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--config requires a path");
                }
                config_path = argv[++i];
            } else if (arg == "--set") {
                if (i + 1 >= argc) {
                    throw std::runtime_error("--set requires section.key=value");
                }
                override_tokens.push_back(argv[++i]);
            } else {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        if (!config_path.empty()) {
            load_inlist(config_path, params, y0, run);
        }
        for (const std::string& token : override_tokens) {
            apply_override(token, params, y0, run);
        }
        resolve_cpp_asset_paths(params);

        Resources res;
        res.eos.load(params);
        res.weak.load(params.weak_table_path);
        res.reaclib.load(params.reaclib_path);
        prepare_reference_scales(params, res);

        LivePlotter live_plotter(run);
        const SolveResult result = solve_model(params, y0, res, run, &live_plotter);
        write_csv(run.csv_path, result, run.output_points);

        const Diagnostics& last = result.series.back().d;
        const double L_total_E = last.nu_core.L_total_E + last.nu_burn.L_total_E;
        const double L_nue_N = last.nu_core.L_nue_N + last.nu_burn.L_nue_N;
        const double L_anue_N = last.nu_core.L_anue_N + last.nu_burn.L_anue_N;
        const double Eavg_nue = (last.nu_core.L_nue_E + last.nu_burn.L_nue_E) / std::max(L_nue_N, 1.0e-99) / MEV_TO_ERG;
        const double Eavg_anue = (last.nu_core.L_anue_E + last.nu_burn.L_anue_E) / std::max(L_anue_N, 1.0e-99) / MEV_TO_ERG;

        std::cout << std::scientific << std::setprecision(4);
        std::cout << "===== 3-zone pre-SN neutrino v5 summary (C++) =====\n";
        std::cout << "solver mode         = " << params.solver_mode << "\n";
        if (result.has_switch) {
            std::cout << "t_switch            = " << result.t_switch / seconds_per_day << " day\n";
            std::cout << "t_switch mode       = " << result.t_switch_mode << "\n";
        }
        std::cout << "t_fin mode          = " << result.t_fin_mode << "\n";
        std::cout << "t_fin               = " << result.t_fin / seconds_per_day << " day\n";
        std::cout << "EOS core table      = " << params.eos_core_table_path << "\n";
        std::cout << "Weak table          = " << params.weak_table_path << "\n";
        std::cout << "ReacLib asset       = " << params.reaclib_path << "\n\n";
        std::cout << "Final T_core        = " << last.T_core << " K\n";
        std::cout << "Final rho_core      = " << last.rho_core << " g/cm^3\n";
        std::cout << "Final Xsi_core      = " << last.s.core.Xsi << "\n";
        std::cout << "Final Ye_core       = " << last.s.core.Ye << "\n";
        std::cout << "Final gamma1_core   = " << last.gamma1_core << "\n";
        std::cout << "Final eta_e_core    = " << last.eta_e_core << "\n";
        std::cout << "Final chi_HSE_core  = " << last.chi_HSE_core << "\n";
        std::cout << "Final tau_nu/tau_dyn= " << last.tau_nu_over_tau_dyn_core << "\n";
        std::cout << "Final tau_R/tau_dyn = " << last.tau_R_over_tau_dyn_core << "\n";
        std::cout << "Final tau_ye/tau_dyn= " << last.tau_ye_over_tau_dyn_core << "\n";
        std::cout << "Final L_total_E     = " << L_total_E << " erg/s\n";
        std::cout << "Final L_nue_N       = " << L_nue_N << " 1/s\n";
        std::cout << "Final L_anue_N      = " << L_anue_N << " 1/s\n";
        std::cout << "Final Eavg_nue      = " << Eavg_nue << " MeV\n";
        std::cout << "Final Eavg_anue     = " << Eavg_anue << " MeV\n";
        std::cout << "\nCSV output: " << run.csv_path << "\n";
        if (run.live_plot) {
            std::cout << "Live plot data      = " << run.live_plot_data_path << "\n";
            if (!live_plotter.warning().empty()) {
                std::cout << "Live plot note      = " << live_plotter.warning() << "\n";
            }
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return EXIT_FAILURE;
    }
}
