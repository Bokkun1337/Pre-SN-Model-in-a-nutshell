#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

K_B = 1.380649e-16
M_U = 1.66053906660e-24
MEV_TO_ERG = 1.602176634e-6
KB_PER_BARYON = K_B / M_U


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create grouped v5.2 diagnostic figures from a C++ CSV output."
    )
    parser.add_argument("--csv", required=True, help="Path to the v5.2 C++ CSV file.")
    parser.add_argument("--group1-out", default=None, help="Output path for the group-1 figure.")
    parser.add_argument("--group2-out", default=None, help="Output path for the group-2 figure.")
    parser.add_argument("--summary-out", default=None, help="Output path for the text summary.")
    parser.add_argument("--time-floor", type=float, default=1.0e-4, help="Minimum value for t_fin - t [s] on log-x plots.")
    parser.add_argument("--rho-log-min", type=float, default=3.5, help="Lower x-limit for the rho-T panel in log10 rho.")
    parser.add_argument("--rho-log-max", type=float, default=15.0, help="Upper x-limit for the rho-T panel in log10 rho.")
    parser.add_argument("--temp-log-min", type=float, default=8.5, help="Lower y-limit for the rho-T panel in log10 T.")
    parser.add_argument("--temp-log-max", type=float, default=11.5, help="Upper y-limit for the rho-T panel in log10 T.")
    parser.add_argument("--show", action="store_true", help="Show figures interactively.")
    return parser.parse_args()


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"CSV is empty: {path}")
    return {
        key: np.array([float(row[key]) for row in rows], dtype=float)
        for key in (reader.fieldnames or [])
    }


def safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return num / np.maximum(den, 1.0e-99)


def prepare_data(data: dict[str, np.ndarray], time_floor: float) -> dict[str, np.ndarray]:
    prepared = dict(data)
    prepared["tau_to_fin_plot"] = np.maximum(prepared["tau_to_fin_s"], time_floor)
    prepared["s_core_per_baryon"] = prepared["s_core"] / KB_PER_BARYON
    prepared["s_burn_per_baryon"] = prepared["s_burn"] / KB_PER_BARYON
    prepared["eavg_nue"] = safe_ratio(prepared["L_nue_E"], prepared["L_nue_N"]) / MEV_TO_ERG
    prepared["eavg_anue"] = safe_ratio(prepared["L_anue_E"], prepared["L_anue_N"]) / MEV_TO_ERG
    prepared["weak_frac_nue"] = safe_ratio(prepared["L_weak_nue_N"], prepared["L_nue_N"])
    prepared["weak_frac_anue"] = safe_ratio(prepared["L_weak_anue_N"], prepared["L_anue_N"])
    prepared["gamma1m_core"] = np.maximum(np.abs(prepared["gamma1_core"] - 4.0 / 3.0), 1.0e-99)
    prepared["gamma1m_burn"] = np.maximum(np.abs(prepared["gamma1_burn"] - 4.0 / 3.0), 1.0e-99)
    return prepared


def set_time_to_finish_axis(ax, tau_to_fin: np.ndarray, ylabel: str, title: str, yscale: str | None = None) -> None:
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlim(np.max(tau_to_fin), np.min(tau_to_fin))
    if yscale:
        ax.set_yscale(yscale)
    ax.set_xlabel(r"$t_{\rm fin} - t$ [s]")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")


def build_summary_lines(data: dict[str, np.ndarray], csv_path: Path, group1_path: Path, group2_path: Path) -> list[str]:
    peak_idx = int(np.argmax(data["L_nu_total"]))
    final = -1
    return [
        "===== v5.2 C++ Grouped Diagnostic Summary =====",
        f"CSV source          = {csv_path}",
        f"Group-1 figure      = {group1_path}",
        f"Group-2 figure      = {group2_path}",
        f"Samples             = {len(data['t_day'])}",
        f"Duration            = {data['t_day'][final]:.6e} day",
        f"t_fin               = {data['t_fin_s'][final] / 86400.0:.6e} day",
        "",
        f"Final T_core        = {data['T_core'][final]:.4e} K",
        f"Final rho_core      = {data['rho_core'][final]:.4e} g/cm^3",
        f"Final Ye_core       = {data['Ye_core'][final]:.6f}",
        f"Final s_core/kB     = {data['s_core_per_baryon'][final]:.6f}",
        f"Final Xsi_core      = {data['Xsi_core'][final]:.6f}",
        f"Final Xige_core     = {data['Xige_core'][final]:.6f}",
        "",
        f"Final T_burn        = {data['T_burn'][final]:.4e} K",
        f"Final rho_burn      = {data['rho_burn'][final]:.4e} g/cm^3",
        f"Final Ye_burn       = {data['Ye_burn'][final]:.6f}",
        f"Final s_burn/kB     = {data['s_burn_per_baryon'][final]:.6f}",
        "",
        f"Peak L_nu_total     = {data['L_nu_total'][peak_idx]:.4e} erg/s",
        f"Peak time           = {data['t_day'][peak_idx]:.6e} day",
        f"Final L_th_total    = {data['L_th_total'][final]:.4e} erg/s",
        f"Final L_weak_total  = {data['L_weak_total'][final]:.4e} erg/s",
        f"Final Eavg_nue      = {data['eavg_nue'][final]:.4f} MeV",
        f"Final Eavg_anue     = {data['eavg_anue'][final]:.4f} MeV",
        f"Final weak frac nue = {data['weak_frac_nue'][final]:.6f}",
        f"Final weak frac anu = {data['weak_frac_anue'][final]:.6f}",
        "",
        f"Final tau_dyn_core  = {data['tau_dyn_core'][final]:.4e} s",
        f"Final tau_nu_core   = {data['tau_nu_core'][final]:.4e} s",
        f"Final tau_R_core    = {data['tau_R_core'][final]:.4e} s",
        f"Final tau_ye_core   = {data['tau_ye_core'][final]:.4e} s",
        f"Final gamma1_core   = {data['gamma1_core'][final]:.6f}",
        f"Final chi_HSE_core  = {data['chi_HSE_core'][final]:.6f}",
    ]


def save_summary(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def create_group1_figure(data: dict[str, np.ndarray], out_path: Path, show: bool) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tau = data["tau_to_fin_plot"]
    fig, axes = plt.subplots(4, 3, figsize=(19, 20), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(tau, data["T_core"], lw=2.2, label="core")
    ax.plot(tau, data["T_burn"], lw=2.2, label="burn")
    set_time_to_finish_axis(ax, tau, "T [K]", "Temperature", "log")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(tau, data["rho_core"], lw=2.2, label="core")
    ax.plot(tau, data["rho_burn"], lw=2.2, label="burn")
    ax.plot(tau, data["rho_env"], lw=2.2, label="env")
    set_time_to_finish_axis(ax, tau, r"$\rho$ [g/cm$^3$]", "Density", "log")
    ax.legend()

    ax = axes[0, 2]
    ax.plot(tau, data["Ye_core"], lw=2.2, label="core")
    ax.plot(tau, data["Ye_burn"], lw=2.2, label="burn")
    set_time_to_finish_axis(ax, tau, "Ye", "Electron Fraction")
    ax.legend()

    ax = axes[1, 0]
    for key, label in (
        ("Xsi_core", "Si"),
        ("Xfe_core", "Fe"),
        ("Xco_core", "Co55"),
        ("Xni_core", "Ni56"),
        ("Xco56_core", "Co56"),
        ("Xfe55_core", "Fe55"),
    ):
        ax.plot(tau, data[key], lw=2.0, label=label)
    set_time_to_finish_axis(ax, tau, "mass fraction", "Core Composition")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 1]
    for key, label in (
        ("Xsi_burn", "Si"),
        ("Xfe_burn", "Fe"),
        ("Xco_burn", "Co55"),
        ("Xni_burn", "Ni56"),
        ("Xco56_burn", "Co56"),
        ("Xfe55_burn", "Fe55"),
    ):
        ax.plot(tau, data[key], lw=2.0, label=label)
    set_time_to_finish_axis(ax, tau, "mass fraction", "Burn Composition")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[1, 2]
    for key, label, style in (
        ("L_nu_total", "total", dict(color="k", lw=2.6)),
        ("L_th_total", "thermal", dict(lw=2.0)),
        ("L_weak_total", "weak", dict(lw=2.0)),
        ("L_pair_core", "pair", dict(lw=1.5, ls="--")),
        ("L_photo_core", "photo", dict(lw=1.5, ls="--")),
        ("L_plasma_core", "plasma", dict(lw=1.5, ls="--")),
        ("L_ec_core", "EC", dict(lw=1.5, ls=":")),
        ("L_beta_core", "beta", dict(lw=1.5, ls=":")),
    ):
        ax.plot(tau, data[key], label=label, **style)
    set_time_to_finish_axis(ax, tau, "erg/s", "Luminosity", "log")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[2, 0]
    for key, label, style in (
        ("L_nue_N", r"$L^N_{\nu_e}$", dict(lw=2.2)),
        ("L_anue_N", r"$L^N_{\bar{\nu}_e}$", dict(lw=2.2)),
        ("L_weak_nue_N", r"$L^N_{\nu_e,\ weak}$", dict(lw=1.8, ls="--")),
        ("L_weak_anue_N", r"$L^N_{\bar{\nu}_e,\ weak}$", dict(lw=1.8, ls="--")),
        ("L_thermal_nue_N", r"$L^N_{\nu_e,\ th}$", dict(lw=1.4, ls=":")),
        ("L_thermal_anue_N", r"$L^N_{\bar{\nu}_e,\ th}$", dict(lw=1.4, ls=":")),
    ):
        ax.plot(tau, data[key], label=label, **style)
    set_time_to_finish_axis(ax, tau, "1/s", "Number Luminosity", "log")
    ax.legend(ncol=2, fontsize=8)

    ax = axes[2, 1]
    ax.plot(tau, data["eavg_nue"], lw=2.2, label=r"$\langle E_{\nu_e}\rangle$")
    ax.plot(tau, data["eavg_anue"], lw=2.2, label=r"$\langle E_{\bar{\nu}_e}\rangle$")
    set_time_to_finish_axis(ax, tau, "MeV", "Mean Energy")
    ax.legend()

    ax = axes[2, 2]
    ax.plot(tau, data["tau_dyn_core"], lw=2.2, label=r"$\tau_{\rm dyn}$")
    ax.plot(tau, data["tau_nu_core"], lw=2.2, label=r"$\tau_\nu$")
    ax.plot(tau, data["tau_R_core"], lw=2.2, label=r"$\tau_R$")
    ax.plot(tau, data["tau_ye_core"], lw=2.2, label=r"$\tau_{Ye}$")
    set_time_to_finish_axis(ax, tau, "s", "Core Timescales", "log")
    ax.legend(fontsize=8)

    ax = axes[3, 0]
    ax.plot(tau, data["gamma1m_core"], lw=2.2, label=r"$|\Gamma_{1,\ core}-4/3|$")
    ax.plot(tau, data["gamma1m_burn"], lw=2.2, label=r"$|\Gamma_{1,\ burn}-4/3|$")
    ax.plot(tau, np.maximum(data["chi_HSE_core"], 1.0e-99), lw=2.2, ls="--", label=r"$\chi_{\rm HSE,\ core}$")
    ax.plot(tau, np.maximum(data["chi_HSE_burn"], 1.0e-99), lw=2.2, ls="--", label=r"$\chi_{\rm HSE,\ burn}$")
    set_time_to_finish_axis(ax, tau, "proxy", "Stability Proxies", "log")
    ax.legend(fontsize=8)

    ax = axes[3, 1]
    ax.plot(tau, np.maximum(np.abs(data["a_press_core"]), 1.0e-99), lw=2.0, label=r"$|a_{\rm press,\ core}|$")
    ax.plot(tau, np.maximum(np.abs(data["a_grav_core"]), 1.0e-99), lw=2.0, label=r"$|a_{\rm grav,\ core}|$")
    ax.plot(tau, np.maximum(np.abs(data["a_res_core"]), 1.0e-99), lw=2.4, label=r"$|a_{\rm res,\ core}|$")
    ax.plot(tau, np.maximum(np.abs(data["a_res_burn"]), 1.0e-99), lw=2.0, ls="--", label=r"$|a_{\rm res,\ burn}|$")
    set_time_to_finish_axis(ax, tau, r"acceleration [cm s$^{-2}$]", "Acceleration", "log")
    ax.legend(fontsize=8)

    ax = axes[3, 2]
    ax.plot(tau, data["R_core"], lw=2.2, label="R_core")
    ax.plot(tau, data["R_burn"], lw=2.2, label="R_burn")
    ax.plot(tau, data["dR_burn"], lw=2.2, label="dR_burn")
    set_time_to_finish_axis(ax, tau, "cm", "Radius", "log")
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)


def create_group2_figure(data: dict[str, np.ndarray], out_path: Path, show: bool, args: argparse.Namespace) -> None:
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tau = data["tau_to_fin_plot"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)

    ax = axes[0]
    log_rho_core = np.log10(np.maximum(data["rho_core"], 1.0e-99))
    log_rho_burn = np.log10(np.maximum(data["rho_burn"], 1.0e-99))
    log_T_core = np.log10(np.maximum(data["T_core"], 1.0e-99))
    log_T_burn = np.log10(np.maximum(data["T_burn"], 1.0e-99))
    ax.plot(log_rho_core, log_T_core, lw=2.2, label="core")
    ax.plot(log_rho_burn, log_T_burn, lw=2.2, label="burn")
    ax.scatter([log_rho_core[0], log_rho_core[-1]], [log_T_core[0], log_T_core[-1]], s=30)
    ax.scatter([log_rho_burn[0], log_rho_burn[-1]], [log_T_burn[0], log_T_burn[-1]], s=30)
    ax.set_xlim(args.rho_log_min, args.rho_log_max)
    ax.set_ylim(args.temp_log_min, args.temp_log_max)
    ax.set_xlabel(r"$\log_{10}\,\rho_c$ [gcm$^{-3}$]")
    ax.set_ylabel(r"$\log_{10}\,T_c$ [K]")
    ax.set_title(r"$\rho$-T Track")
    ax.grid(alpha=0.3, which="both")
    ax.legend()

    ax = axes[1]
    ax.plot(tau, data["s_core_per_baryon"], lw=2.2, label="core")
    ax.plot(tau, data["s_burn_per_baryon"], lw=2.2, label="burn")
    set_time_to_finish_axis(ax, tau, r"$s/k_B$ per baryon", "Entropy-Time")
    ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> int:
    args = parse_args()
    csv_path = Path(args.csv)
    base = csv_path.with_suffix("")
    group1_path = Path(args.group1_out) if args.group1_out else Path(f"{base}_group1.png")
    group2_path = Path(args.group2_out) if args.group2_out else Path(f"{base}_group2.png")
    summary_path = Path(args.summary_out) if args.summary_out else Path(f"{base}_summary.txt")

    data = prepare_data(load_csv(csv_path), args.time_floor)
    summary_lines = build_summary_lines(data, csv_path, group1_path, group2_path)
    save_summary(summary_path, summary_lines)
    create_group1_figure(data, group1_path, args.show)
    create_group2_figure(data, group2_path, args.show, args)

    print("\n".join(summary_lines))
    print(f"\nSummary saved to: {summary_path}")
    print(f"Group-1 figure saved to: {group1_path}")
    print(f"Group-2 figure saved to: {group2_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
