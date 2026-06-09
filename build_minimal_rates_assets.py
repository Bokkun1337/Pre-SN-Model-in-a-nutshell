from pathlib import Path
import re

import numpy as np


ROOT = Path("/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si")
DATA_DIR = ROOT / "data"
MESA_WEAK_TABLES_PATH = Path("/Users/kubo/MESA/mesa-24.08.1/data/rates_data/weakreactions.tables")
MESA_REACLIB_PATH = Path("/Users/kubo/MESA/mesa-24.08.1/data/rates_data/jina_reaclib_results_v2.2")


WEAK_REACTIONS = {
    "ni56_co56": "ni56 co56   by positron emission and electron capture; LMP",
    "co55_fe55": "co55 fe55   by positron emission and electron capture; LMP",
}

REACLIB_REACTIONS = {
    "he4_si28_to_p_p31": (("he4", "si28"), ("p", "p31")),
    "p_p31_to_s32": (("p", "p31"), ("s32",)),
    "he4_fe52_to_p_co55": (("he4", "fe52"), ("p", "co55")),
    "p_co55_to_ni56": (("p", "co55"), ("ni56",)),
}


def build_weak_asset():
    lines = MESA_WEAK_TABLES_PATH.read_text().splitlines()
    payload = {"reaction_keys": np.array(list(WEAK_REACTIONS.keys()), dtype=object)}
    i = 0
    found = set()
    while i < len(lines):
        header = lines[i].strip()
        if not header:
            i += 1
            continue
        key = None
        for k, name in WEAK_REACTIONS.items():
            if header == name:
                key = k
                break
        if key is None:
            i += 1
            continue
        reverse = lines[i + 1].strip()
        t9_grid = np.array([float(x) for x in lines[i + 3].split()[1:]], dtype=float)
        j = i + 4
        sections = {}
        while len(sections) < 6 and j < len(lines):
            if not lines[j].strip() or lines[j].startswith("="):
                j += 1
                continue
            parts = lines[j].split()
            name = parts[1]
            block = []
            ye_rho = []
            for krow in range(11):
                row = lines[j + 1 + krow].split()
                ye_rho.append(float(row[0]))
                block.append([float(x) for x in row[1:]])
            sections[name] = np.array(block, dtype=float)
            lYeRho = np.array(ye_rho, dtype=float)
            j += 12
        payload[f"{key}_forward_name"] = np.array(WEAK_REACTIONS[key], dtype=object)
        payload[f"{key}_reverse_name"] = np.array(reverse, dtype=object)
        payload[f"{key}_t9_grid"] = t9_grid
        payload[f"{key}_lYeRho"] = lYeRho
        for name in ("lbeta+", "leps-", "lnu", "lbeta-", "leps+", "lnubar"):
            payload[f"{key}_{name}"] = sections[name]
        found.add(key)
        i = j
    missing = set(WEAK_REACTIONS) - found
    if missing:
        raise RuntimeError(f"Missing weak reactions: {sorted(missing)}")
    out = DATA_DIR / "mesa_weak_minimal_v1.npz"
    np.savez(out, **payload)
    return out


def build_reaclib_asset():
    lines = MESA_REACLIB_PATH.read_text().splitlines()
    payload = {"reaction_keys": np.array(list(REACLIB_REACTIONS.keys()), dtype=object)}
    buckets = {k: [] for k in REACLIB_REACTIONS}
    i = 0
    while i + 3 < len(lines):
        chapter_line = lines[i].strip()
        if not chapter_line:
            i += 1
            continue
        try:
            chapter = int(chapter_line)
        except ValueError:
            i += 1
            continue
        meta = lines[i + 1].split()
        species = tuple(meta[:-2])
        if chapter == 4:
            lhs = species[:2]
            rhs = species[2:3]
        elif chapter == 5:
            lhs = species[:2]
            rhs = species[2:4]
        else:
            i += 4
            continue
        coeff_text = lines[i + 2] + " " + lines[i + 3]
        coeff_tokens = re.findall(r"[+-]?\d+\.\d+e[+-]\d+", coeff_text, flags=re.IGNORECASE)
        coeffs = [float(x) for x in coeff_tokens[:7]]
        if len(coeffs) != 7:
            raise RuntimeError(f"Failed to parse coefficients for {meta}")
        for key, (reactants, products) in REACLIB_REACTIONS.items():
            if lhs == tuple(reactants) and rhs == tuple(products):
                buckets[key].append(coeffs)
        i += 4

    for key, (reactants, products) in REACLIB_REACTIONS.items():
        coeffs = np.array(buckets[key], dtype=float)
        if coeffs.size == 0:
            raise RuntimeError(f"Missing ReacLib route for {key}")
        payload[f"{key}_reactants"] = np.array(reactants, dtype=object)
        payload[f"{key}_products"] = np.array(products, dtype=object)
        payload[f"{key}_coeffs"] = coeffs

    out = DATA_DIR / "reaclib_approx21_minimal_v1.npz"
    np.savez(out, **payload)
    return out


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    weak_out = build_weak_asset()
    reaclib_out = build_reaclib_asset()
    print("built", weak_out)
    print("built", reaclib_out)


if __name__ == "__main__":
    main()
