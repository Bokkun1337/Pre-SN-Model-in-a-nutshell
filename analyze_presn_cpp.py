#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

from presn_config import apply_section, build_override_sections, load_inlist


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the C++ pre-SN toy-model output, generate a text result, "
            "and save a figure."
        )
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Path to the C++ output CSV.",
    )
    parser.add_argument(
        "--config",
        help="Path to a shared inlist-style config file.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Override a single config value from the command line.",
    )
    parser.add_argument(
        "--figure-out",
        default=None,
        help="Output path for the summary figure.",
    )
    parser.add_argument(
        "--result-out",
        default=None,
        help="Output path for the text result.",
    )
    parser.add_argument(
        "--run-cpp",
        action="store_true",
        help="Run the C++ executable before analysis.",
    )
    parser.add_argument(
        "--cpp-exe",
        default="./presn_three_zone_extended_cpp",
        help="Path to the C++ executable used with --run-cpp.",
    )
    parser.add_argument(
        "--dt-internal",
        type=float,
        default=10.0,
        help="Internal RK4 step [s] passed to the C++ executable.",
    )
    parser.add_argument(
        "--output-points",
        type=int,
        default=1800,
        help="Number of output points passed to the C++ executable.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show the matplotlib window in addition to saving the figure.",
    )
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    run = {
        "csv_path": "outputs/presn_three_zone_extended_cpp.csv",
    }
    if args.config:
        config = load_inlist(args.config)
        if "run" in config:
            run = apply_section(run, {"csv_path": config["run"].get("csv_path", run["csv_path"])}, "run")
    overrides = build_override_sections(args.set)
    if "run" in overrides and "csv_path" in overrides["run"]:
        run = apply_section(run, {"csv_path": overrides["run"]["csv_path"]}, "run")

    csv_path = Path(args.csv or run["csv_path"])
    default_base = csv_path.with_suffix("")
    figure_path = Path(args.figure_out) if args.figure_out else Path(f"{default_base}_summary.png")
    result_path = Path(args.result_out) if args.result_out else Path(f"{default_base}_result.txt")
    return csv_path, figure_path, result_path


def load_csv(csv_path: Path) -> dict[str, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    with csv_path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"CSV is empty: {csv_path}")

    data: dict[str, np.ndarray] = {}
    for key in reader.fieldnames or []:
        data[key] = np.array([float(row[key]) for row in rows], dtype=float)
    return data


def safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return numerator / np.maximum(denominator, 1.0e-99)


def build_summary_lines(data: dict[str, np.ndarray], csv_path: Path, figure_path: Path) -> list[str]:
    t_day = data["t_day"]
    peak_idx = int(np.argmax(data["L_nu_total"]))
    final_idx = -1
    t_fin_s = data["t_fin_s"][final_idx] if "t_fin_s" in data else data["t_s"][final_idx]

    L_ec_frac_final = data["L_ec_total"][final_idx] / max(data["L_nu_total"][final_idx], 1.0e-99)
    L_th_frac_final = data["L_th_total"][final_idx] / max(data["L_nu_total"][final_idx], 1.0e-99)
    L_beta_frac_final = (
        data["L_beta_total"][final_idx] / max(data["L_nu_total"][final_idx], 1.0e-99)
        if "L_beta_total" in data
        else 0.0
    )

    temp_drop_core = data["T_core"][final_idx] / max(data["T_core"][0], 1.0e-99)
    temp_drop_burn = data["T_burn"][final_idx] / max(data["T_burn"][0], 1.0e-99)
    density_gain_core = data["rho_core"][final_idx] / max(data["rho_core"][0], 1.0e-99)
    density_gain_burn = data["rho_burn"][final_idx] / max(data["rho_burn"][0], 1.0e-99)

    lines = [
        "===== C++ Pre-SN Toy Model Analysis =====",
        f"CSV source          = {csv_path}",
        f"Figure output       = {figure_path}",
        f"Samples             = {len(t_day)}",
        f"Duration            = {t_day[final_idx]:.6f} day",
        f"t_fin               = {t_fin_s / 86400.0:.6f} day",
        "",
        f"Initial T_core      = {data['T_core'][0]:.4e} K",
        f"Final T_core        = {data['T_core'][final_idx]:.4e} K",
        f"Initial T_burn      = {data['T_burn'][0]:.4e} K",
        f"Final T_burn        = {data['T_burn'][final_idx]:.4e} K",
        f"T_core(final/init)  = {temp_drop_core:.6f}",
        f"T_burn(final/init)  = {temp_drop_burn:.6f}",
        "",
        f"Initial Xsi_core    = {data['Xsi_core'][0]:.6f}",
        f"Final Xsi_core      = {data['Xsi_core'][final_idx]:.6f}",
        f"Initial Xige_core   = {data['Xige_core'][0]:.6f}",
        f"Final Xige_core     = {data['Xige_core'][final_idx]:.6f}",
        f"Initial Xsi_burn    = {data['Xsi_burn'][0]:.6f}",
        f"Final Xsi_burn      = {data['Xsi_burn'][final_idx]:.6f}",
        f"Initial Xige_burn   = {data['Xige_burn'][0]:.6f}",
        f"Final Xige_burn     = {data['Xige_burn'][final_idx]:.6f}",
        "",
        f"Initial Ye_core     = {data['Ye_core'][0]:.6f}",
        f"Final Ye_core       = {data['Ye_core'][final_idx]:.6f}",
        f"Initial Ye_burn     = {data['Ye_burn'][0]:.6f}",
        f"Final Ye_burn       = {data['Ye_burn'][final_idx]:.6f}",
        "",
        f"Initial rho_core    = {data['rho_core'][0]:.4e} g/cm^3",
        f"Final rho_core      = {data['rho_core'][final_idx]:.4e} g/cm^3",
        f"Initial rho_burn    = {data['rho_burn'][0]:.4e} g/cm^3",
        f"Final rho_burn      = {data['rho_burn'][final_idx]:.4e} g/cm^3",
        f"rho_core gain       = {density_gain_core:.6f}",
        f"rho_burn gain       = {density_gain_burn:.6f}",
        "",
        f"Initial L_nu_total  = {data['L_nu_total'][0]:.4e} erg/s",
        f"Final L_nu_total    = {data['L_nu_total'][final_idx]:.4e} erg/s",
        f"Peak L_nu_total     = {data['L_nu_total'][peak_idx]:.4e} erg/s",
        f"Peak L_nu time      = {t_day[peak_idx]:.6f} day",
        f"Final L_th_total    = {data['L_th_total'][final_idx]:.4e} erg/s",
        f"Final L_ec_total    = {data['L_ec_total'][final_idx]:.4e} erg/s",
        f"Final L_beta_total  = {data['L_beta_total'][final_idx]:.4e} erg/s" if "L_beta_total" in data else "Final L_beta_total  = n/a",
        f"Final thermal frac  = {L_th_frac_final:.6f}",
        f"Final EC frac       = {L_ec_frac_final:.6f}",
        f"Final beta frac     = {L_beta_frac_final:.6f}",
        "",
        f"Final eta_core      = {data['eta_core'][final_idx]:.6f}",
        f"Final eta_burn      = {data['eta_burn'][final_idx]:.6f}",
    ]
    if "tau_nu_over_tau_dyn_core" in data:
        lines.extend(
            [
                f"Final tau_nu/tau_dyn = {data['tau_nu_over_tau_dyn_core'][final_idx]:.6f}",
                f"Final tau_R/tau_dyn  = {data['tau_R_over_tau_dyn_core'][final_idx]:.6f}",
                f"Final tau_ye/tau_dyn = {data['tau_ye_over_tau_dyn_core'][final_idx]:.6f}",
            ]
        )
    return lines


def write_result(result_path: Path, lines: list[str]) -> None:
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text("\n".join(lines) + "\n")


def create_figure(data: dict[str, np.ndarray], figure_path: Path, result_lines: list[str], show: bool) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t_day = data["t_day"]
    L_ec_fraction = safe_ratio(data["L_ec_total"], data["L_nu_total"])
    L_th_fraction = safe_ratio(data["L_th_total"], data["L_nu_total"])

    fig, axes = plt.subplots(5, 2, figsize=(16, 17), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(t_day, data["T_core"] / 1.0e9, lw=2.2, label="core")
    ax.plot(t_day, data["T_burn"] / 1.0e9, lw=2.2, label="burn shell")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("T [1e9 K]")
    ax.set_title("Temperature")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    ax.plot(t_day, data["rho_core"], lw=2.2, label="rho core")
    ax.plot(t_day, data["rho_burn"], lw=2.2, label="rho burn")
    ax.plot(t_day, data["rho_env"], lw=2.2, label="rho env")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("density [g/cm^3]")
    ax.set_yscale("log")
    ax.set_title("Density")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(t_day, data["Xsi_core"], lw=2.2, label="Xsi core")
    ax.plot(t_day, data["Xige_core"], lw=2.2, label="Xige core")
    ax.plot(t_day, data["Xsi_burn"], lw=2.2, label="Xsi burn")
    ax.plot(t_day, data["Xige_burn"], lw=2.2, label="Xige burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("mass fraction")
    ax.set_title("Composition")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(t_day, data["Ye_core"], lw=2.2, label="Ye core")
    ax.plot(t_day, data["Ye_burn"], lw=2.2, label="Ye burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("Ye")
    ax.set_title("Electron Fraction")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[2, 0]
    if "L_pair_total" in data:
        ax.plot(t_day, data["L_pair_total"], lw=2.0, label="pair")
    if "L_photo_total" in data:
        ax.plot(t_day, data["L_photo_total"], lw=2.0, label="photo")
    if "L_plasma_total" in data:
        ax.plot(t_day, data["L_plasma_total"], lw=2.0, label="plasma")
    ax.plot(t_day, data["L_ec_total"], lw=2.2, label="electron capture")
    if "L_beta_total" in data:
        ax.plot(t_day, data["L_beta_total"], lw=2.2, label="beta decay")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Neutrino Channels")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(t_day, data["L_nu_total"], lw=2.5, color="k", label="nu total")
    ax.plot(t_day, data["L_th_total"], lw=2.2, label="thermal")
    ax.plot(t_day, data["L_ec_total"], lw=2.2, label="electron capture")
    if "L_beta_total" in data:
        ax.plot(t_day, data["L_beta_total"], lw=2.2, label="beta decay")
    if "L_nuc_total" in data:
        ax.plot(t_day, data["L_nuc_total"], lw=2.2, ls="--", label="nuclear")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_yscale("log")
    ax.set_title("Total Power")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[3, 0]
    ax.plot(t_day, data["eta_core"], lw=2.2, label="eta core")
    ax.plot(t_day, data["eta_burn"], lw=2.2, label="eta burn")
    ax.set_xlabel("time [day]")
    ax.set_ylabel("degeneracy proxy")
    ax.set_title("Electron Degeneracy Proxy")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[3, 1]
    if "tau_nu_over_tau_dyn_core" in data:
        ax.plot(t_day, data["tau_nu_over_tau_dyn_core"], lw=2.2, label="tau_nu / tau_dyn")
        ax.plot(t_day, data["tau_R_over_tau_dyn_core"], lw=2.2, label="tau_R / tau_dyn")
        ax.plot(t_day, data["tau_ye_over_tau_dyn_core"], lw=2.2, label="tau_ye / tau_dyn")
        ax.set_yscale("log")
        ax.set_xlabel("time [day]")
        ax.set_ylabel("ratio")
        ax.set_title("Core Timescale Ratios")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    else:
        ax.axis("off")

    tau_to_fin = data.get("tau_to_fin_s")
    if tau_to_fin is None:
        t_fin_s = data["t_s"][-1]
        tau_to_fin = np.maximum(t_fin_s - data["t_s"], 0.0)
    pre_fin_mask = tau_to_fin > 0.0

    ax = axes[4, 0]
    ax.plot(tau_to_fin[pre_fin_mask], data["L_nu_total"][pre_fin_mask], lw=2.4, label="L_nu total")
    ax.plot(tau_to_fin[pre_fin_mask], data["L_ec_total"][pre_fin_mask], lw=2.2, label="L_ec total")
    if "L_beta_total" in data:
        ax.plot(tau_to_fin[pre_fin_mask], data["L_beta_total"][pre_fin_mask], lw=2.2, label="L_beta total")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_yscale("log")
    ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
    ax.set_ylabel("luminosity [erg/s]")
    ax.set_title("Toward t_fin")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[4, 1]
    if "tau_nu_over_tau_dyn_core" in data:
        ax.plot(tau_to_fin[pre_fin_mask], data["tau_nu_over_tau_dyn_core"][pre_fin_mask], lw=2.2, label="tau_nu / tau_dyn")
        ax.plot(tau_to_fin[pre_fin_mask], data["tau_R_over_tau_dyn_core"][pre_fin_mask], lw=2.2, label="tau_R / tau_dyn")
        ax.plot(tau_to_fin[pre_fin_mask], data["tau_ye_over_tau_dyn_core"][pre_fin_mask], lw=2.2, label="tau_ye / tau_dyn")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_yscale("log")
        ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
        ax.set_ylabel("ratio")
        ax.set_title("Timescales Toward t_fin")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    else:
        ax.axis("off")

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=160)
    if show:
        plt.show()
    plt.close(fig)


def run_cpp(
    exe_path: Path,
    csv_path: Path,
    dt_internal: float,
    output_points: int,
    config_path: str | None,
    override_tokens: list[str],
) -> str:
    if not exe_path.exists():
        raise FileNotFoundError(f"C++ executable not found: {exe_path}")

    exe_cmd = str(exe_path.resolve()) if not exe_path.is_absolute() else str(exe_path)
    cmd = [exe_cmd]
    if config_path:
        cmd.extend(["--config", config_path])
    for token in override_tokens:
        cmd.extend(["--set", token])
    cmd.extend([str(dt_internal), str(output_points), str(csv_path)])
    completed = subprocess.run(
        cmd,
        check=True,
        text=True,
        capture_output=True,
    )
    return completed.stdout.strip()


def main() -> int:
    args = parse_args()
    csv_path, figure_path, result_path = resolve_paths(args)

    cpp_stdout = None
    if args.run_cpp:
        cpp_stdout = run_cpp(
            exe_path=Path(args.cpp_exe),
            csv_path=csv_path,
            dt_internal=args.dt_internal,
            output_points=args.output_points,
            config_path=args.config,
            override_tokens=args.set,
        )

    data = load_csv(csv_path)
    result_lines = build_summary_lines(data, csv_path, figure_path)

    if cpp_stdout:
        result_lines.extend(["", "===== Raw C++ Stdout =====", cpp_stdout])

    write_result(result_path, result_lines)
    create_figure(data, figure_path, result_lines, show=args.show)

    print("\n".join(result_lines))
    print()
    print(f"Result file saved to: {result_path}")
    print(f"Figure saved to: {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
