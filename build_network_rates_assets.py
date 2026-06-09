from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np


ROOT = Path("/Users/kubo/Documents/Codex/2026-04-22-google-colab-python-pre-sn-si")
DATA_DIR = ROOT / "data"
MESA_ROOT = Path("/Users/kubo/MESA/mesa-24.08.1")
MESA_WEAK_TABLES_PATH = MESA_ROOT / "data" / "rates_data" / "weakreactions.tables"
MESA_REACLIB_PATH = MESA_ROOT / "data" / "rates_data" / "jina_reaclib_results_v2.2"
MESA_NETS_DIR = MESA_ROOT / "data" / "net_data" / "nets"

NETWORK_PRESETS = {
    "mesa_67": MESA_NETS_DIR / "mesa_67.net",
    "mesa_128": MESA_NETS_DIR / "mesa_128.net",
}

WEAK_SECTION_NAMES = ("lbeta+", "leps-", "lnu", "lbeta-", "leps+", "lnubar")
LIGHT_SPECIES = {"n", "h1", "h2", "he3", "he4", "p"}
WEAK_HEADER_RE = re.compile(r"^\s*([a-z0-9]+)\s+([a-z0-9]+)\s+by\s+", re.IGNORECASE)


def canonical_species(token: str) -> str:
    tok = token.strip().lower()
    if tok == "neut":
        return "n"
    return tok


def parse_mesa_net(path: Path) -> list[str]:
    species: list[str] = []
    inside = False
    for raw_line in path.read_text().splitlines():
        line = raw_line.split("!")[0].strip()
        if not line:
            continue
        if line.startswith("add_isos_and_reactions("):
            inside = True
            continue
        if not inside:
            continue
        if line.startswith(")"):
            break
        parts = line.split()
        if not parts:
            continue
        head = canonical_species(parts[0])
        if len(parts) == 1:
            species.append(head)
            continue
        if len(parts) == 2 and parts[1].isdigit():
            species.append(f"{head}{int(parts[1])}")
            continue
        if len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
            start = int(parts[1])
            stop = int(parts[2])
            for a in range(start, stop + 1):
                species.append(f"{head}{a}")
            continue
        species.append(head)
    unique = sorted(set(species))
    return unique


def iter_weak_reactions(lines: list[str]):
    i = 0
    while i < len(lines):
        header = lines[i].strip()
        match = WEAK_HEADER_RE.match(header)
        if not match:
            i += 1
            continue
        reverse = lines[i + 1].strip()
        t9_grid = np.array([float(x) for x in lines[i + 3].split()[1:]], dtype=float)
        j = i + 4
        sections = {}
        while len(sections) < len(WEAK_SECTION_NAMES) and j < len(lines):
            if not lines[j].strip() or lines[j].startswith("="):
                j += 1
                continue
            parts = lines[j].split()
            if len(parts) < 2:
                j += 1
                continue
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
        yield {
            "forward_name": header,
            "reverse_name": reverse,
            "forward_species": canonical_species(match.group(1)),
            "reverse_species": canonical_species(match.group(2)),
            "t9_grid": t9_grid,
            "lYeRho": lYeRho,
            "sections": sections,
        }
        i = j


def build_weak_asset(network_preset: str, isotopes: set[str], out_path: Path) -> tuple[Path, int]:
    lines = MESA_WEAK_TABLES_PATH.read_text().splitlines()
    payload: dict[str, np.ndarray] = {
        "network_preset": np.array(network_preset, dtype=object),
        "network_isotopes": np.array(sorted(isotopes), dtype=object),
    }
    reaction_keys = []
    count = 0
    for rec in iter_weak_reactions(lines):
        if rec["forward_species"] not in isotopes or rec["reverse_species"] not in isotopes:
            continue
        key = f"rxn_{count:04d}"
        reaction_keys.append(key)
        payload[f"{key}_forward_name"] = np.array(rec["forward_name"], dtype=object)
        payload[f"{key}_reverse_name"] = np.array(rec["reverse_name"], dtype=object)
        payload[f"{key}_t9_grid"] = rec["t9_grid"]
        payload[f"{key}_lYeRho"] = rec["lYeRho"]
        for name in WEAK_SECTION_NAMES:
            payload[f"{key}_{name}"] = rec["sections"][name]
        count += 1
    payload["reaction_keys"] = np.array(reaction_keys, dtype=object)
    np.savez(out_path, **payload)
    return out_path, count


def split_reaclib_species(chapter: int, species: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    if chapter == 1:
        return species[:1], species[1:2]
    if chapter == 2:
        return species[:1], species[1:3]
    if chapter == 3:
        return species[:1], species[1:4]
    if chapter == 4:
        return species[:2], species[2:3]
    if chapter == 5:
        return species[:2], species[2:4]
    if chapter == 6:
        return species[:2], species[2:5]
    return None


def build_reaclib_asset(network_preset: str, isotopes: set[str], out_path: Path) -> tuple[Path, int]:
    allowed = set(isotopes) | LIGHT_SPECIES
    lines = MESA_REACLIB_PATH.read_text().splitlines()
    payload: dict[str, np.ndarray] = {
        "network_preset": np.array(network_preset, dtype=object),
        "network_isotopes": np.array(sorted(isotopes), dtype=object),
    }
    reaction_keys = []
    count = 0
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
        species = tuple(canonical_species(x) for x in meta[:-2])
        split = split_reaclib_species(chapter, species)
        coeff_text = lines[i + 2] + " " + lines[i + 3]
        coeff_tokens = re.findall(r"[+-]?\d+\.\d+e[+-]\d+", coeff_text, flags=re.IGNORECASE)
        coeffs = [float(x) for x in coeff_tokens[:7]]
        i += 4
        if split is None or len(coeffs) != 7:
            continue
        lhs, rhs = split
        if any(sp not in allowed for sp in lhs + rhs):
            continue
        key = f"rxn_{count:05d}"
        reaction_keys.append(key)
        payload[f"{key}_chapter"] = np.array(chapter, dtype=int)
        payload[f"{key}_reactants"] = np.array(lhs, dtype=object)
        payload[f"{key}_products"] = np.array(rhs, dtype=object)
        payload[f"{key}_coeffs"] = np.array([coeffs], dtype=float)
        count += 1
    payload["reaction_keys"] = np.array(reaction_keys, dtype=object)
    np.savez(out_path, **payload)
    return out_path, count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network-preset", choices=sorted(NETWORK_PRESETS), default="mesa_128")
    parser.add_argument("--out-tag", default=None, help="Default: <network_preset>_v1")
    args = parser.parse_args()

    net_path = NETWORK_PRESETS[args.network_preset]
    isotopes = set(parse_mesa_net(net_path))
    out_tag = args.out_tag or f"{args.network_preset}_v1"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    weak_out = DATA_DIR / f"mesa_weak_{out_tag}.npz"
    reaclib_out = DATA_DIR / f"reaclib_{out_tag}.npz"

    weak_path, weak_count = build_weak_asset(args.network_preset, isotopes, weak_out)
    reaclib_path, reaclib_count = build_reaclib_asset(args.network_preset, isotopes, reaclib_out)

    print(f"network preset      = {args.network_preset}")
    print(f"net file            = {net_path}")
    print(f"isotopes            = {len(isotopes)}")
    print(f"weak reactions      = {weak_count}")
    print(f"reaclib entries     = {reaclib_count}")
    print(f"built weak asset    = {weak_path}")
    print(f"built reaclib asset = {reaclib_path}")


if __name__ == "__main__":
    main()
