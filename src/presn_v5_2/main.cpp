#include "presn_v5_2/presn.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <vector>

using presn_v5_2::Diagnostics;
using presn_v5_2::InitialState;
using presn_v5_2::Params;
using presn_v5_2::Resources;
using presn_v5_2::RunConfig;
using presn_v5_2::SolveResult;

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
            presn_v5_2::load_inlist(config_path, params, y0, run);
        }
        for (const std::string& token : override_tokens) {
            presn_v5_2::apply_override(token, params, y0, run);
        }
        presn_v5_2::resolve_cpp_asset_paths(params);

        Resources res;
        res.eos.load(params);
        res.weak.load(params.weak_table_path);
        res.reaclib.load(params.reaclib_path);
        presn_v5_2::prepare_reference_scales(params, res);

        const SolveResult result = presn_v5_2::solve_model(params, y0, res, run);
        presn_v5_2::write_csv(run.csv_path, result, run.output_points);

        const Diagnostics& last = result.series.back().d;
        const double L_total_E = last.nu_core.L_total_E + last.nu_burn.L_total_E;
        const double L_nue_N = last.nu_core.L_nue_N + last.nu_burn.L_nue_N;
        const double L_anue_N = last.nu_core.L_anue_N + last.nu_burn.L_anue_N;
        const double Eavg_nue = (last.nu_core.L_nue_E + last.nu_burn.L_nue_E) / std::max(L_nue_N, 1.0e-99) / presn_v5_2::MEV_TO_ERG;
        const double Eavg_anue = (last.nu_core.L_anue_E + last.nu_burn.L_anue_E) / std::max(L_anue_N, 1.0e-99) / presn_v5_2::MEV_TO_ERG;

        std::cout << std::scientific << std::setprecision(4);
        std::cout << "===== 3-zone pre-SN neutrino v5.2 summary (C++) =====\n";
        std::cout << "solver mode         = " << params.solver_mode << "\n";
        if (result.has_switch) {
            std::cout << "t_switch            = " << result.t_switch / presn_v5_2::seconds_per_day << " day\n";
            std::cout << "t_switch mode       = " << result.t_switch_mode << "\n";
        }
        std::cout << "t_fin mode          = " << result.t_fin_mode << "\n";
        std::cout << "t_fin               = " << result.t_fin / presn_v5_2::seconds_per_day << " day\n";
        std::cout << "EOS core table      = " << params.eos_core_table_path << "\n";
        std::cout << "Weak table          = " << params.weak_table_path << "\n";
        std::cout << "ReacLib asset       = " << params.reaclib_path << "\n\n";
        std::cout << "Final T_core        = " << last.T_core << " K\n";
        std::cout << "Final rho_core      = " << last.rho_core << " g/cm^3\n";
        std::cout << "Final s_core        = " << last.s_core << "\n";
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
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }
}
