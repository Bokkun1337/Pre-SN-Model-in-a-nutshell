#include "presn_v5_2/presn.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace presn_v5_2 {

std::string trim(const std::string& text) {
    const std::size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return "";
    }
    const std::size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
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

std::vector<std::string> split_csv(const std::string& line) {
    std::vector<std::string> parts;
    std::stringstream ss(line);
    std::string part;
    while (std::getline(ss, part, ',')) {
        parts.push_back(trim(part));
    }
    return parts;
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
    } catch (const std::exception&) {
        throw std::runtime_error("Failed to parse numeric token: [" + value + "]");
    }
}

double clip(double value, double lo, double hi) {
    return std::min(std::max(value, lo), hi);
}

bool file_exists(const std::string& path) {
    std::ifstream in(path);
    return static_cast<bool>(in);
}

std::string sibling_path(const std::string& base_path, const std::string& filename) {
    const std::size_t slash = base_path.find_last_of("/\\");
    if (slash == std::string::npos) {
        return filename;
    }
    return base_path.substr(0, slash + 1) + filename;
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

namespace {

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
    SET_PARAM_NUM(dynamic_rho_stop)
    SET_PARAM_NUM(dynamic_T_stop)
    SET_PARAM_NUM(dynamic_v_stop)
    SET_PARAM_NUM(dynamic_bounce_rho_min)
    SET_PARAM_NUM(dynamic_bounce_v_eps)
    SET_PARAM_NUM(dynamic_max_step)
    SET_PARAM_NUM(qs_rtol)
    SET_PARAM_NUM(qs_atol_logrho)
    SET_PARAM_NUM(qs_atol_lns)
    SET_PARAM_NUM(qs_atol_ye)
    SET_PARAM_NUM(qs_atol_structure)
    SET_PARAM_NUM(qs_atol_comp)
    SET_PARAM_NUM(dyn_rtol)
    SET_PARAM_NUM(dyn_atol_logR)
    SET_PARAM_NUM(dyn_atol_v)
    SET_PARAM_NUM(dyn_atol_logT)
    SET_PARAM_NUM(dyn_atol_lns)
    SET_PARAM_NUM(dyn_atol_ye)
    SET_PARAM_NUM(dyn_atol_comp)
    SET_PARAM_NUM(qs_refine_window)
    SET_PARAM_NUM(qs_refine_rtol)
    SET_PARAM_NUM(qs_refine_max_step)
    SET_PARAM_NUM(dyn_refine_window)
    SET_PARAM_NUM(dyn_refine_rtol)
    SET_PARAM_NUM(dyn_refine_max_step)
    SET_PARAM_NUM(diag_smooth_window)
    SET_PARAM_NUM(diag_tail_drop_points)
    SET_PARAM_NUM(sample_tail_points)
    SET_PARAM_NUM(sample_tail_min_dt)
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
    SET_PARAM_BOOL(enable_event_refine)
    SET_PARAM_BOOL(enable_bounce_event)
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
    if (key == "thermal_nu_model") {
        p.thermal_nu_model = value;
        return true;
    }
    if (key == "T_state_max") {
        p.T_state_max = value;
        return true;
    }
    if (key == "dynamic_raw_T_stop") {
        p.dynamic_raw_T_stop = value;
        return true;
    }
    if (key == "qs_ivp_method") {
        p.qs_ivp_method = value;
        return true;
    }
    if (key == "dyn_ivp_method") {
        p.dyn_ivp_method = value;
        return true;
    }
    return false;
}

bool assign_y0_numeric(InitialState& y0, const std::string& key, double value) {
#define SET_Y0(name) if (key == #name) { y0.name = value; return true; }
    SET_Y0(rho_core_init)
    SET_Y0(s_core_init)
    SET_Y0(Ye_core_init)
    SET_Y0(T_core)
    SET_Y0(Xsi_core)
    SET_Y0(Xfe_core)
    SET_Y0(Xco_core)
    SET_Y0(Xni_core)
    SET_Y0(Xco56_core)
    SET_Y0(Xfe55_core)
    SET_Y0(rho_burn_init)
    SET_Y0(s_burn_init)
    SET_Y0(Ye_burn_init)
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
        if (key == "module_path") {
            return;
        }
        if (assign_run_numeric(run, key, parse_numeric_token(raw_value))) {
            return;
        }
        return;
    }
}

}  // namespace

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

}  // namespace presn_v5_2
