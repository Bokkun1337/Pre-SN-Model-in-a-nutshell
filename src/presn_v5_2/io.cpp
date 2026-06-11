#include "presn_v5_2/presn.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace presn_v5_2 {

namespace {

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

}  // namespace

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

    out << "t_s,t_day,"
           "R_core,R_burn,dR_burn,v_core,v_burn,"
           "rho_core,rho_burn,rho_env,T_core,T_burn,T_env,s_core,s_burn,Ye_core,Ye_burn,"
           "Xsi_core,Xfe_core,Xco_core,Xni_core,Xco56_core,Xfe55_core,Xother_core,Xige_core,"
           "Xsi_burn,Xfe_burn,Xco_burn,Xni_burn,Xco56_burn,Xfe55_burn,Xother_burn,Xige_burn,"
           "Pgas_core,Pgas_burn,Pgas_env,e_core,e_burn,cv_core,cv_burn,gamma1_core,gamma1_burn,eta_e_core,eta_e_burn,"
           "eps_nuc_core,eps_nuc_burn,L_nuc_core,L_nuc_burn,L_cpl_cb,L_cpl_be,L_loss_core,L_loss_burn,"
           "tau_dyn_core,tau_dyn_burn,tau_nu_core,tau_nu_burn,tau_R_core,tau_R_burn,tau_ye_core,tau_ye_burn,"
           "tau_nu_over_tau_dyn_core,tau_nu_over_tau_dyn_burn,tau_R_over_tau_dyn_core,tau_R_over_tau_dyn_burn,tau_ye_over_tau_dyn_core,tau_ye_over_tau_dyn_burn,"
           "chi_HSE_core,chi_HSE_burn,a_press_core,a_grav_core,a_res_core,a_press_burn,a_grav_burn,a_res_burn,dR_core_dt,dR_burn_outer_dt,ddR_burn_dt,dYe_core_dt,dYe_burn_dt,"
           "L_pair_core,L_photo_core,L_plasma_core,L_ec_core,L_beta_core,L_th_total_core,L_weak_total_core,L_total_core,"
           "L_pair_burn,L_photo_burn,L_plasma_burn,L_ec_burn,L_beta_burn,L_th_total_burn,L_weak_total_burn,L_total_burn,"
           "L_th_total,L_weak_total,L_nu_total,L_nue_E,L_anue_E,L_nue_N,L_anue_N,L_weak_nue_N,L_weak_anue_N,L_thermal_nue_N,L_thermal_anue_N,"
           "t_fin_s,tau_to_fin_s\n";

    out << std::setprecision(16);
    for (const TimeSample* sample : samples) {
        const Diagnostics& d = sample->d;
        const double L_th_total = d.nu_core.L_th_total_E + d.nu_burn.L_th_total_E;
        const double L_weak_total = d.nu_core.L_weak_total_E + d.nu_burn.L_weak_total_E;
        const double L_nu_total = d.nu_core.L_total_E + d.nu_burn.L_total_E;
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
            << d.s.R_core << ','
            << d.s.R_burn << ','
            << d.s.dR_burn << ','
            << d.s.v_core << ','
            << d.s.v_burn << ','
            << d.rho_core << ','
            << d.rho_burn << ','
            << d.rho_env << ','
            << d.T_core << ','
            << d.T_burn << ','
            << d.T_env << ','
            << d.s_core << ','
            << d.s_burn << ','
            << d.s.core.Ye << ','
            << d.s.burn.Ye << ','
            << d.s.core.Xsi << ',' << d.s.core.Xfe << ',' << d.s.core.Xco << ',' << d.s.core.Xni << ',' << d.s.core.Xco56 << ',' << d.s.core.Xfe55 << ',' << d.s.core.Xother << ',' << d.s.core.Xige << ','
            << d.s.burn.Xsi << ',' << d.s.burn.Xfe << ',' << d.s.burn.Xco << ',' << d.s.burn.Xni << ',' << d.s.burn.Xco56 << ',' << d.s.burn.Xfe55 << ',' << d.s.burn.Xother << ',' << d.s.burn.Xige << ','
            << d.Pgas_core << ','
            << d.Pgas_burn << ','
            << d.Pgas_env << ','
            << d.e_core << ','
            << d.e_burn << ','
            << d.cv_core << ','
            << d.cv_burn << ','
            << d.gamma1_core << ','
            << d.gamma1_burn << ','
            << d.eta_e_core << ','
            << d.eta_e_burn << ','
            << d.eps_nuc_core << ','
            << d.eps_nuc_burn << ','
            << d.L_nuc_core << ','
            << d.L_nuc_burn << ','
            << d.L_cpl_cb << ','
            << d.L_cpl_be << ','
            << d.L_loss_core << ','
            << d.L_loss_burn << ','
            << d.tau_dyn_core << ','
            << d.tau_dyn_burn << ','
            << d.tau_nu_core << ','
            << d.tau_nu_burn << ','
            << d.tau_R_core << ','
            << d.tau_R_burn << ','
            << d.tau_ye_core << ','
            << d.tau_ye_burn << ','
            << d.tau_nu_over_tau_dyn_core << ','
            << d.tau_nu_over_tau_dyn_burn << ','
            << d.tau_R_over_tau_dyn_core << ','
            << d.tau_R_over_tau_dyn_burn << ','
            << d.tau_ye_over_tau_dyn_core << ','
            << d.tau_ye_over_tau_dyn_burn << ','
            << d.chi_HSE_core << ','
            << d.chi_HSE_burn << ','
            << d.a_press_core << ','
            << d.a_grav_core << ','
            << d.a_res_core << ','
            << d.a_press_burn << ','
            << d.a_grav_burn << ','
            << d.a_res_burn << ','
            << d.dR_core_dt << ','
            << d.dR_burn_outer_dt << ','
            << d.ddR_burn_dt << ','
            << d.dYe_core_dt << ','
            << d.dYe_burn_dt << ','
            << d.nu_core.L_pair_E << ',' << d.nu_core.L_photo_E << ',' << d.nu_core.L_plasma_E << ',' << d.nu_core.L_ec_E << ',' << d.nu_core.L_beta_E << ',' << d.nu_core.L_th_total_E << ',' << d.nu_core.L_weak_total_E << ',' << d.nu_core.L_total_E << ','
            << d.nu_burn.L_pair_E << ',' << d.nu_burn.L_photo_E << ',' << d.nu_burn.L_plasma_E << ',' << d.nu_burn.L_ec_E << ',' << d.nu_burn.L_beta_E << ',' << d.nu_burn.L_th_total_E << ',' << d.nu_burn.L_weak_total_E << ',' << d.nu_burn.L_total_E << ','
            << L_th_total << ','
            << L_weak_total << ','
            << L_nu_total << ','
            << L_nue_E << ','
            << L_anue_E << ','
            << L_nue_N << ','
            << L_anue_N << ','
            << L_weak_nue_N << ','
            << L_weak_anue_N << ','
            << L_thermal_nue_N << ','
            << L_thermal_anue_N << ','
            << result.t_fin << ','
            << std::max(result.t_fin - sample->t, 0.0)
            << '\n';
    }
}

}  // namespace presn_v5_2
