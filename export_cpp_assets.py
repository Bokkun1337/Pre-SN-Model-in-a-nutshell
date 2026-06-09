#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def export_weak(npz_path: Path, out_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("# weak_table_v1\n")
        for reaction_key in data["reaction_keys"]:
            key = str(reaction_key)
            forward = str(data[f"{key}_forward_name"].item())
            reverse = str(data[f"{key}_reverse_name"].item())
            t9_grid = np.asarray(data[f"{key}_t9_grid"], dtype=float)
            lYeRho = np.asarray(data[f"{key}_lYeRho"], dtype=float)
            f.write(f"[reaction]\n")
            f.write(f"key={key}\n")
            f.write(f"forward_name={forward}\n")
            f.write(f"reverse_name={reverse}\n")
            f.write("t9_grid=" + ",".join(f"{x:.16e}" for x in t9_grid) + "\n")
            f.write("lYeRho=" + ",".join(f"{x:.16e}" for x in lYeRho) + "\n")
            for name in ("lbeta+", "leps-", "lnu", "lbeta-", "leps+", "lnubar"):
                arr = np.asarray(data[f"{key}_{name}"], dtype=float)
                f.write(f"{name}_rows={arr.shape[0]}\n")
                f.write(f"{name}_cols={arr.shape[1]}\n")
                for row in arr:
                    f.write(name + "=" + ",".join(f"{x:.16e}" for x in row) + "\n")
            f.write("[/reaction]\n")


def export_reaclib(npz_path: Path, out_path: Path) -> None:
    data = np.load(npz_path, allow_pickle=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write("reaction_key,reactants,products,coeff_index,a0,a1,a2,a3,a4,a5,a6\n")
        for reaction_key in data["reaction_keys"]:
            key = str(reaction_key)
            reactants = ";".join(str(x) for x in data[f"{key}_reactants"])
            products = ";".join(str(x) for x in data[f"{key}_products"])
            coeffs = np.asarray(data[f"{key}_coeffs"], dtype=float)
            for idx, row in enumerate(coeffs):
                values = ",".join(f"{x:.16e}" for x in row)
                f.write(f"{key},{reactants},{products},{idx},{values}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export C++-friendly table assets from the existing npz files.")
    parser.add_argument("--weak-in", default=str(DATA_DIR / "mesa_weak_minimal_v1.npz"))
    parser.add_argument("--weak-out", default=str(DATA_DIR / "mesa_weak_minimal_v1_cpp.txt"))
    parser.add_argument("--reaclib-in", default=str(DATA_DIR / "reaclib_approx21_minimal_v1.npz"))
    parser.add_argument("--reaclib-out", default=str(DATA_DIR / "reaclib_approx21_minimal_v1_cpp.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_weak(Path(args.weak_in), Path(args.weak_out))
    export_reaclib(Path(args.reaclib_in), Path(args.reaclib_out))


if __name__ == "__main__":
    main()
