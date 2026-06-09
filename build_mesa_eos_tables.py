import os
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path("/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si")
MESA_DIR = Path("/Users/kubo/MESA/mesa-24.08.1")
MESASDK_ROOT = Path("/Applications/mesasdk")
MODULE_DIR = ROOT / "mesa_eos_module"
EXE = MODULE_DIR / "mesa_eos_tablegen"
DATA_DIR = ROOT / "data"
CORE_CSV = DATA_DIR / "mesa_eos_core_table.csv"
BURN_CSV = DATA_DIR / "mesa_eos_burn_table.csv"
NPZ = DATA_DIR / "mesa_eos_tables_v1.npz"


def build_executable():
    env = {
        **os.environ,
        "MESA_DIR": str(MESA_DIR),
        "MESASDK_ROOT": str(MESASDK_ROOT),
        "PATH": f"{MESASDK_ROOT / 'bin'}:{os.environ.get('PATH', '')}",
    }
    subprocess.run(
        ["make", "-C", str(MODULE_DIR / "make")],
        check=True,
        env=env,
    )


def run_generator():
    subprocess.run(
        [str(EXE), str(MESA_DIR), str(CORE_CSV), str(BURN_CSV)],
        check=True,
        cwd=str(ROOT),
    )


def load_csv(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    logRho = np.unique(data["logRho"])
    logT = np.unique(data["logT"])
    Xsi = np.unique(data["Xsi"])
    Ye = np.unique(data["Ye"])
    shape = (len(logRho), len(logT), len(Xsi), len(Ye))

    def reshape(name):
        return np.asarray(data[name], dtype=float).reshape(shape)

    return {
        "logRho": logRho,
        "logT": logT,
        "Xsi": Xsi,
        "Ye": Ye,
        "lnPgas": reshape("lnPgas"),
        "lnE": reshape("lnE"),
        "lnS": reshape("lnS"),
        "Cv": reshape("Cv"),
        "gamma1": reshape("gamma1"),
        "eta": reshape("eta"),
    }


def main():
    DATA_DIR.mkdir(exist_ok=True)
    build_executable()
    run_generator()

    core = load_csv(CORE_CSV)
    burn = load_csv(BURN_CSV)
    np.savez_compressed(
        NPZ,
        logRho=core["logRho"],
        logT=core["logT"],
        Xsi=core["Xsi"],
        Ye=core["Ye"],
        core_lnPgas=core["lnPgas"],
        core_lnE=core["lnE"],
        core_lnS=core["lnS"],
        core_Cv=core["Cv"],
        core_gamma1=core["gamma1"],
        core_eta=core["eta"],
        burn_lnPgas=burn["lnPgas"],
        burn_lnE=burn["lnE"],
        burn_lnS=burn["lnS"],
        burn_Cv=burn["Cv"],
        burn_gamma1=burn["gamma1"],
        burn_eta=burn["eta"],
    )
    print(f"wrote {NPZ}")


if __name__ == "__main__":
    main()
