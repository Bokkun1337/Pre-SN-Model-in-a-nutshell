#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np

from presn_config import apply_section, build_override_sections, load_inlist


DEFAULT_RUN = {
    "module_path": "three_zone_presn_neutrino_v5_2.py",
}

DEFAULT_PLOT = {
    "show": True,
    "figure_path": "outputs/three_zone_presn_neutrino_v5_2_summary.png",
    "result_path": "outputs/three_zone_presn_neutrino_v5_2_result.txt",
}


def as_array(value):
    return np.atleast_1d(np.asarray(value))


def first_value(value) -> float:
    return float(as_array(value)[0])


def last_value(value) -> float:
    return float(as_array(value)[-1])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run three_zone_presn_neutrino_v5_2.py with shared inlist-style overrides."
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


def load_module(module_path: Path):
    if not module_path.exists():
        raise FileNotFoundError(f"Module file not found: {module_path}")
    spec = importlib.util.spec_from_file_location("presn_v5_2_module", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["presn_v5_2_module"] = module
    spec.loader.exec_module(module)
    return module


def resolve_existing_path(candidate: str | Path, base_dirs: list[Path]) -> str:
    path = Path(candidate)
    if path.exists():
        return str(path)

    search_paths = []
    if not path.is_absolute():
        search_paths.extend([base / path for base in base_dirs])
        search_paths.extend([base / "data" / path.name for base in base_dirs])
    else:
        search_paths.extend([base / path.name for base in base_dirs])
        search_paths.extend([base / "data" / path.name for base in base_dirs])

    for trial in search_paths:
        if trial.exists():
            return str(trial)
    return str(path)


def build_configs(args: argparse.Namespace):
    run = dict(DEFAULT_RUN)
    plot = dict(DEFAULT_PLOT)
    config_dir = None

    if args.config:
        config = load_inlist(args.config)
        config_dir = Path(args.config).resolve().parent
        if "run" in config:
            run = apply_section(run, config["run"], "run")
        if "plot" in config:
            plot = apply_section(plot, config["plot"], "plot")

    overrides = build_override_sections(args.set)
    if "run" in overrides:
        run = apply_section(run, overrides["run"], "run")
    if "plot" in overrides:
        plot = apply_section(plot, overrides["plot"], "plot")

    if args.no_show:
        plot["show"] = False

    return run, plot, config_dir


def build_params_and_y0(module, args: argparse.Namespace):
    params = dict(module.params)
    y0 = dict(module.y0)

    if args.config:
        config = load_inlist(args.config)
        if "params" in config:
            params = apply_section(params, config["params"], "params")
        if "y0" in config:
            y0 = apply_section(y0, config["y0"], "y0")

    overrides = build_override_sections(args.set)
    if "params" in overrides:
        params = apply_section(params, overrides["params"], "params")
    if "y0" in overrides:
        y0 = apply_section(y0, overrides["y0"], "y0")

    return params, y0


def auto_resolve_asset_paths(params: dict[str, object], base_dirs: list[Path]) -> dict[str, object]:
    updated = dict(params)
    for key in ("eos_table_path", "weak_table_path", "reaclib_path"):
        if key in updated:
            updated[key] = resolve_existing_path(updated[key], base_dirs)
    return updated


def build_summary_lines(result, summary, params, run, plot, module_path: Path) -> list[str]:
    d = summary["diag"]
    lines = [
        "===== 3-zone pre-SN neutrino v5.2 summary =====",
        f"module path         = {module_path}",
        f"solver mode         = {params.get('solver_mode', 'quasi_static')}",
        f"figure path         = {plot['figure_path']}",
        f"result path         = {plot['result_path']}",
    ]
    if "t_switch" in result:
        lines.append(f"t_switch            = {result['t_switch'] / 86400.0:.6f} day")
        lines.append(f"t_switch mode       = {result['t_switch_mode']}")
    lines.extend(
        [
            f"t_fin mode          = {result['t_fin_mode']}",
            f"t_fin               = {result['t_fin'] / 86400.0:.6f} day",
            f"ceiling reached     = {result['ceiling_reached']}",
            f"EOS table           = {params['eos_table_path']}",
            f"Weak table          = {params['weak_table_path']}",
            f"ReacLib asset       = {params['reaclib_path']}",
            "",
            f"Initial T_core      = {first_value(d['T_core']):.4e} K",
            f"Final T_core        = {last_value(d['T_core']):.4e} K",
            f"Initial Xsi_core    = {first_value(d['Xsi_core']):.4f}",
            f"Final Xsi_core      = {last_value(d['Xsi_core']):.4f}",
            f"Initial Ye_core     = {first_value(d['Ye_core']):.4f}",
            f"Final Ye_core       = {last_value(d['Ye_core']):.4f}",
            f"Final eta_e_core    = {last_value(d['eta_e_core']):.3f}",
            f"Final gamma1_core   = {last_value(d['gamma1_core']):.3f}",
            f"Final cv_core       = {last_value(d['cv_core']):.4e} erg g^-1 K^-1",
            "",
            f"Final L_nue_N       = {last_value(summary['L_nue_N_total']):.4e} 1/s",
            f"Final L_anue_N      = {last_value(summary['L_anue_N_total']):.4e} 1/s",
            f"Final weak nue N    = {last_value(summary['L_weak_nue_N_total']):.4e} 1/s",
            f"Final weak anue N   = {last_value(summary['L_weak_anue_N_total']):.4e} 1/s",
            f"Final thermal nue N = {last_value(summary['L_thermal_nue_N_total']):.4e} 1/s",
            f"Final thermal anue N= {last_value(summary['L_thermal_anue_N_total']):.4e} 1/s",
            f"Final Eavg_nue      = {last_value(summary['Eavg_nue_total']):.3f} MeV",
            f"Final Eavg_anue     = {last_value(summary['Eavg_anue_total']):.3f} MeV",
            f"Final L_total_E     = {last_value(summary['L_total_E']):.4e} erg/s",
        ]
    )
    return lines


def save_summary(path: str, lines: list[str]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def create_figure(module, result, summary, params, show: bool, figure_path: str) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = {key: as_array(value) for key, value in summary["diag"].items()}
    t_days = as_array(summary["t_days"])
    t_model = as_array(result["t_model"])
    pre_fin_mask = t_model <= result["t_fin"] + 1.0e-9
    tau_to_fin_sec = module.np.maximum(result["t_fin"] - t_model[pre_fin_mask], 1.0)
    L_total_E = as_array(summary["L_total_E"])
    L_nue_E_total = as_array(summary["L_nue_E_total"])
    L_anue_E_total = as_array(summary["L_anue_E_total"])
    L_total_N = as_array(summary["L_total_N"])
    L_nue_N_total = as_array(summary["L_nue_N_total"])
    L_anue_N_total = as_array(summary["L_anue_N_total"])
    L_weak_nue_N_total = as_array(summary["L_weak_nue_N_total"])
    L_weak_anue_N_total = as_array(summary["L_weak_anue_N_total"])
    Eavg_nue_total = as_array(summary["Eavg_nue_total"])
    Eavg_anue_total = as_array(summary["Eavg_anue_total"])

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
    ax.plot(t_days, d["rho_core"], lw=2.2, label="core")
    ax.plot(t_days, d["rho_burn"], lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("density [g/cm^3]")
    ax.set_yscale("log")
    ax.set_title("Density")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t_days, L_total_E, lw=2.5, color="k", label="all-flavor total")
    ax.plot(t_days, L_nue_E_total, lw=2.2, label=r"$L^E_{\nu_e}$")
    ax.plot(t_days, L_anue_E_total, lw=2.2, label=r"$L^E_{\bar{\nu}_e}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("energy luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Energy Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t_days, L_total_N, lw=2.5, color="k", label="all-flavor total")
    ax.plot(t_days, L_nue_N_total, lw=2.2, label=r"$L^N_{\nu_e}$")
    ax.plot(t_days, L_anue_N_total, lw=2.2, label=r"$L^N_{\bar{\nu}_e}$")
    ax.plot(t_days, L_weak_nue_N_total, lw=1.8, ls="--", label=r"$L^N_{\nu_e,\ weak}$")
    ax.plot(t_days, L_weak_anue_N_total, lw=1.8, ls="--", label=r"$L^N_{\bar{\nu}_e,\ weak}$")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("number luminosity [1/s]")
    ax.set_yscale("log")
    ax.set_title("Number Luminosity")
    ax.grid(alpha=0.3, which="both")
    ax.legend(ncol=2)

    ax = axes[2, 0]
    ax.plot(tau_to_fin_sec, L_nue_N_total[pre_fin_mask], lw=2.2, label=r"$L^N_{\nu_e}$")
    ax.plot(tau_to_fin_sec, L_anue_N_total[pre_fin_mask], lw=2.2, label=r"$L^N_{\bar{\nu}_e}$")
    ax.plot(tau_to_fin_sec, Eavg_nue_total[pre_fin_mask], lw=2.2, label=r"$\langle E_{\nu_e}\rangle$")
    ax.plot(tau_to_fin_sec, Eavg_anue_total[pre_fin_mask], lw=2.2, label=r"$\langle E_{\bar{\nu}_e}\rangle$")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
    ax.set_ylabel("mixed units panel")
    ax.set_title("Toward t_fin")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(t_days, d["Xsi_core"], lw=2.2, label="Xsi core")
    ax.plot(t_days, d["Xfe_core"], lw=2.2, label="Xfe core")
    ax.plot(t_days, d["Xco_core"], lw=2.2, label="Xco55 core")
    ax.plot(t_days, d["Xni_core"], lw=2.2, label="Xni56 core")
    ax.plot(t_days, d["Xco56_core"], lw=2.2, label="Xco56 core")
    ax.plot(t_days, d["Xfe55_core"], lw=2.2, label="Xfe55 core")
    ax.plot(t_days, d["Ye_core"], lw=2.2, ls="--", label="Ye core")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("mass fraction / Ye")
    ax.set_title("Core Composition")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=9)

    if figure_path:
        Path(figure_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(figure_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    args = parse_args()
    run, plot, config_dir = build_configs(args)

    module_path = Path(run["module_path"]).expanduser()
    if not module_path.is_absolute():
        module_path = (Path.cwd() / module_path).resolve()
    module = load_module(module_path)

    params, y0 = build_params_and_y0(module, args)

    base_dirs = [Path.cwd(), module_path.parent]
    if config_dir is not None:
        base_dirs.append(config_dir)
    params = auto_resolve_asset_paths(params, base_dirs)

    result = module.solve_model(params, y0)
    summary = module.summarize(result, params)
    summary_lines = build_summary_lines(result, summary, params, run, plot, module_path)

    if plot["result_path"]:
        save_summary(plot["result_path"], summary_lines)
    create_figure(module, result, summary, params, plot["show"], plot["figure_path"])

    print("\n".join(summary_lines))
    if plot["result_path"]:
        print(f"\nResult file saved to: {plot['result_path']}")
    if plot["figure_path"]:
        print(f"Figure saved to: {plot['figure_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
